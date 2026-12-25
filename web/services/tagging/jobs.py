"""In-memory tagging job lifecycle and review/write-back orchestration."""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from web.services.data_cleanup_gate import guard_data_launch
from web.services.gpu_arbiter import GpuArbiter, GpuBusyError, resolve_env_gpu_indices
from . import caption_edit
from .batch_update import update_candidates
from .caption_snapshots import (
    CaptionSnapshotError,
    CaptionSnapshotTooLarge,
    create_snapshot as create_caption_snapshot,
)
from .client import OpenAICompatibleClient, TaggingApiError
from .local_worker_client import (
    LocalTaggingWorkerClient,
    LocalWorkerError,
    build_worker_environment,
    selected_gpu_index,
)
from .memory_log import DEFAULT_LOG_RETENTION_LINES, TaggingMemoryLog
from .profiles import get_effective_settings
from .settings import load_settings
from .storage import (
    CaptionWriteConflict,
    caption_text_suffix,
    resolve_caption_directory,
    resolve_tagging_image,
    write_caption,
)

MAX_ITEMS_PER_JOB = 500
DEFAULT_MAX_RETAINED_JOBS = 40
SHUTDOWN_TIMEOUT_SECONDS = 2.0


def caption_scope_key(dataset_file: str, dataset_index: int, *, source: str = "source") -> str:
    """Return the write-lock key for one dataset row: its caption directory.

    The key is the resolved caption directory as an absolute POSIX path, the
    same value a snapshot manifest records as ``scope_dir``, so two dataset
    rows that point at one physical directory share a single lock.  When the
    directory cannot be resolved (unreadable preset, missing directory) the
    caller still gets a stable row-level key instead of an exception: write-back
    keeps its existing snapshot_error grading instead of failing here.
    """

    try:
        directory = resolve_caption_directory(dataset_file, dataset_index, source=source)
        return directory.resolve().as_posix()
    except (OSError, ValueError, TypeError):
        return f"row:{dataset_file or ''}#{dataset_index}"


class TaggingJobManager:
    """Own short-lived jobs for one WebUI process.

    Jobs are intentionally not mixed with the training queue.  They contain
    review drafts and may be canceled while an external provider is in flight;
    the browser polls the sanitized snapshots returned by this class.
    """

    def __init__(
        self,
        *,
        log_retention_lines: int = DEFAULT_LOG_RETENTION_LINES,
        max_retained_jobs: int = DEFAULT_MAX_RETAINED_JOBS,
        local_worker_factory: Callable[..., LocalTaggingWorkerClient] | None = None,
        gpu_arbiter: GpuArbiter | None = None,
    ):
        self.jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._gpu_arbiter = gpu_arbiter
        self._tasks: dict[str, asyncio.Task] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        # One job-level write lock: write-back and rerun must never overlap, so
        # a rerun cannot replace candidate text while a commit reads it.  The
        # legacy names are aliases of the same mapping on purpose.
        self._job_locks: dict[str, asyncio.Lock] = {}
        self._commit_locks = self._job_locks
        self._rerun_locks = self._job_locks
        # Scope-level write lock: serialises write-back, manual backups and restores
        # for one caption directory (the resolved scope_dir), across dataset rows and
        # jobs.  Lock order is always job lock first, then this scope lock; nothing
        # may take them in the other order, which keeps commit/rerun, backups and
        # restores deadlock free.
        self._dataset_locks: dict[str, asyncio.Lock] = {}
        self._dataset_lock_users: dict[str, int] = {}
        self._local_workers: dict[str, LocalTaggingWorkerClient] = {}
        self._local_worker_factory = local_worker_factory or LocalTaggingWorkerClient
        self.logs = TaggingMemoryLog(log_retention_lines)
        self.max_retained_jobs = _normalize_job_retention(max_retained_jobs)

    @guard_data_launch
    async def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        from web.services.data_cleanup_gate import is_data_cleanup_active

        if is_data_cleanup_active():
            raise RuntimeError("数据清理正在进行中")
        dataset_file = str(payload.get("dataset_file") or payload.get("file") or "").strip()
        if not dataset_file:
            raise ValueError("请先选择数据集预设")
        try:
            dataset_index = int(payload.get("dataset_index", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError("数据集序号无效") from exc
        source = "source" if str(payload.get("source") or "source").lower() == "source" else "training"
        on_existing = caption_edit.normalize_policy(payload.get("on_existing"))
        trigger_word = str(payload.get("trigger_word") or "").strip()[:200]
        profile_id = str(payload.get("profile_id") or "").strip()
        provider_settings = get_effective_settings(profile_id) if profile_id else load_settings()
        provider = str(provider_settings.get("provider") or "openai_compatible").strip().lower()
        prompt = str(payload.get("user_prompt") or payload.get("prompt") or "").strip()
        system_prompt = str(payload.get("system_prompt") or provider_settings.get("system_prompt") or "").strip()
        # Local taggers do not consume prompts.  Keep the fields in the job
        # snapshot for compatibility, but do not force users to fill them.
        if provider == "openai_compatible" and not prompt:
            raise ValueError("请输入打标提示词")
        if provider == "openai_compatible" and not system_prompt:
            raise ValueError("请输入系统提示词")
        if len(system_prompt) > 10_000 or len(prompt) > 10_000:
            raise ValueError("单条提示词最多支持 10000 个字符")
        provider_settings = {**provider_settings, "system_prompt": system_prompt}
        raw_items = payload.get("items")
        if raw_items is None:
            raw_items = payload.get("images")
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError("请至少选择一张图片")
        if len(raw_items) > MAX_ITEMS_PER_JOB:
            raise ValueError(f"单次最多提交 {MAX_ITEMS_PER_JOB} 张图片")

        items: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw in raw_items:
            item = raw if isinstance(raw, dict) else {"file": raw}
            image_file = str(item.get("file") or item.get("image") or "").strip()
            if not image_file or image_file in seen:
                continue
            seen.add(image_file)
            resolved = await asyncio.to_thread(
                resolve_tagging_image,
                dataset_file,
                dataset_index,
                image_file,
                source=source,
            )
            current = resolved["caption"]
            if on_existing == caption_edit.POLICY_SKIP:
                # Same suffix source as write_caption: a custom caption_extension
                # must flip detection and the write target together (BAC-5).
                row_settings = (
                    resolved.get("settings") if isinstance(resolved.get("settings"), dict) else {}
                )
                if await asyncio.to_thread(
                    caption_edit.has_effective_caption,
                    resolved["path"],
                    text_suffix=caption_text_suffix(row_settings),
                ):
                    continue
            items.append(
                {
                    "id": uuid.uuid4().hex[:12],
                    "file": resolved["file"],
                    "name": resolved["name"],
                    "url": str(item.get("url") or resolved.get("url") or ""),
                    "thumbnail_url": str(item.get("thumbnail_url") or resolved.get("thumbnail_url") or ""),
                    "state": "queued",
                    "caption": str(current.get("text") or ""),
                    "proposed_caption": "",
                    "error": "",
                    "commit_error": "",
                    "attempts": 0,
                    "elapsed_ms": None,
                    "_path": resolved["path"],
                }
            )
        if not items:
            if on_existing == caption_edit.POLICY_SKIP:
                raise ValueError("所选图片都已有 caption，按“跳过已有”策略没有可处理的图片")
            raise ValueError("没有可提交的有效图片")

        job_id = uuid.uuid4().hex[:16]
        now = time.time()
        job = {
            "id": job_id,
            "state": "queued",
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "dataset_file": dataset_file,
            "dataset_index": dataset_index,
            "source": source,
            "on_existing": on_existing,
            "trigger_word": trigger_word,
            "profile_id": provider_settings.get("_profile_id", "legacy-openai"),
            "profile_name": provider_settings.get("_profile_name", "默认外部 API"),
            "prompt": prompt[:10000],
            "system_prompt": system_prompt[:10000],
            "total": len(items),
            "completed": 0,
            "failed": 0,
            "canceled": 0,
            "items": items,
            "error": "",
            "settings": _public_job_settings(provider_settings),
            "_provider_settings": provider_settings,
        }
        self.jobs[job_id] = job
        self._cancel_events[job_id] = asyncio.Event()
        self._job_locks[job_id] = asyncio.Lock()
        self._prune()
        self._log(job, f"任务已加入队列，共 {len(items)} 张图片", event="job_queued")
        self._tasks[job_id] = asyncio.create_task(self._run(job), name=f"tagging:{job_id}")
        return self.snapshot(job_id)

    async def rerun(
        self,
        job_id: str,
        *,
        profile_id: str = "",
        item_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        key = str(job_id)
        lock = self._job_locks.setdefault(key, asyncio.Lock())
        if lock.locked():
            # Write-back owns the same lock; rerunning now would replace the
            # candidate text a commit is writing back.
            raise RuntimeError("任务正在写回或重跑，请稍后再重新打标")
        async with lock:
            return await self._rerun_in_place(key, profile_id=profile_id, item_ids=item_ids)

    async def _rerun_in_place(
        self,
        job_id: str,
        *,
        profile_id: str = "",
        item_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        source_job = self._get(job_id)
        if source_job["state"] in {"queued", "running"}:
            raise RuntimeError("任务仍在运行，结束后才能重新打标")
        # A terminal state is recorded before the owning coroutine reaches its
        # cleanup block.  Let that short tail finish before replacing the task
        # reference so the previous run cannot race the in-place rerun.
        previous_task = self._tasks.get(job_id)
        if previous_task is not None and not previous_task.done():
            await asyncio.gather(previous_task, return_exceptions=True)
            source_job = self._get(job_id)
            if source_job["state"] in {"queued", "running"}:
                raise RuntimeError("任务仍在运行，结束后才能重新打标")
        selected_profile = str(profile_id or source_job.get("profile_id") or "").strip()
        provider_settings = get_effective_settings(selected_profile) if selected_profile else dict(source_job.get("_provider_settings") or load_settings())
        provider = str(provider_settings.get("provider") or "openai_compatible").strip().lower()
        prompt = str(source_job.get("prompt") or "").strip()
        system_prompt = str(source_job.get("system_prompt") or provider_settings.get("system_prompt") or "").strip()
        if provider == "openai_compatible" and not prompt:
            raise ValueError("请输入打标提示词")
        if provider == "openai_compatible" and not system_prompt:
            raise ValueError("请输入系统提示词")
        if len(system_prompt) > 10_000 or len(prompt) > 10_000:
            raise ValueError("单条提示词最多支持 10000 个字符")
        provider_settings = {**provider_settings, "system_prompt": system_prompt}
        source_items = list(source_job.get("items") or [])
        requested_ids = [str(item_id).strip() for item_id in (item_ids or []) if str(item_id).strip()]
        if requested_ids:
            source_by_id = {
                str(item.get("id") or ""): item
                for item in source_items
                if str(item.get("id") or "").strip()
            }
            unknown = [item_id for item_id in requested_ids if item_id not in source_by_id]
            if unknown:
                raise ValueError(f"找不到打标图片：{unknown[0]}")
            selected = []
            seen: set[str] = set()
            for item_id in requested_ids:
                if item_id in seen:
                    continue
                seen.add(item_id)
                selected.append(source_by_id[item_id])
        else:
            selected = source_items
        if not selected:
            raise ValueError("没有可重新打标的图片")
        for item in selected:
            if not item.get("_path"):
                resolved = await asyncio.to_thread(
                    resolve_tagging_image,
                    source_job["dataset_file"],
                    source_job["dataset_index"],
                    item["file"],
                    source=source_job["source"],
                )
                item["_path"] = resolved["path"]
            item["state"] = "queued"
            item["proposed_caption"] = ""
            item["error"] = ""
            item["commit_error"] = ""
            item["attempts"] = 0
            item["elapsed_ms"] = None

        job_id = str(source_job["id"])
        source_job["state"] = "queued"
        source_job["started_at"] = None
        source_job["finished_at"] = None
        source_job["error"] = ""
        source_job["profile_id"] = provider_settings.get("_profile_id", selected_profile or "legacy-openai")
        source_job["profile_name"] = provider_settings.get("_profile_name", "默认外部 API")
        source_job["prompt"] = prompt[:10_000]
        source_job["system_prompt"] = system_prompt[:10_000]
        source_job["settings"] = _public_job_settings(provider_settings)
        source_job["_provider_settings"] = provider_settings
        source_job["_run_item_ids"] = [str(item.get("id") or "") for item in selected]
        self._cancel_events[job_id] = asyncio.Event()
        self._refresh_counts(source_job)
        self._log(source_job, f"已在当前任务中重新加入 {len(selected)} 张图片", event="job_rerun")
        self._tasks[job_id] = asyncio.create_task(self._run(source_job), name=f"tagging:{job_id}")
        return self.snapshot(job_id)

    def list(self) -> list[dict[str, Any]]:
        return [self._summary(job) for job in reversed(self.jobs.values())]

    def snapshot(self, job_id: str) -> dict[str, Any]:
        job = self._get(job_id)
        return {"ok": True, "job": self._public_job(job)}

    def clear_finished(self, job_ids: list[str]) -> dict[str, Any]:
        if not isinstance(job_ids, list) or any(not isinstance(key, str) for key in job_ids):
            raise ValueError("job_ids 必须是字符串数组")
        removed, skipped = [], []
        # No await: eligibility checks and removal are atomic on the event loop.
        for key in dict.fromkeys(job_ids):
            job = self.jobs.get(key)
            if job is None:
                continue
            task = self._tasks.get(key)
            locks = (self._commit_locks.get(key), self._rerun_locks.get(key))
            if (
                job["state"] not in {"completed", "partial", "failed", "canceled"}
                or (task is not None and not task.done())
                or any(lock is not None and lock.locked() for lock in locks)
                or key in self._local_workers
            ):
                skipped.append(key)
                continue
            for mapping in (self.jobs, self._tasks, self._cancel_events, self._commit_locks, self._rerun_locks):
                mapping.pop(key, None)
            removed.append(key)
        self._drop_idle_dataset_locks()
        return {"ok": True, "removed": removed, "skipped": skipped}

    def get_logs(self, *, after: Any = 0, limit: Any = None, job_id: str = "") -> dict[str, Any]:
        return self.logs.snapshot(after=after, limit=limit, job_id=job_id)

    def clear_logs(self) -> dict[str, Any]:
        return self.logs.clear()

    def set_log_retention(self, value: Any) -> int:
        return self.logs.set_retention(value)

    def set_job_retention(self, value: Any) -> int:
        self.max_retained_jobs = _normalize_job_retention(value)
        self._prune()
        return self.max_retained_jobs

    async def cancel(self, job_id: str) -> dict[str, Any]:
        job = self._get(job_id)
        if job["state"] not in {"queued", "running"}:
            raise RuntimeError("当前任务已经结束")
        self._cancel_events[job_id].set()
        job["error"] = "用户请求停止"
        self._log(job, "收到停止请求", level="warning", event="job_cancel_requested")
        # Cancel the owning coroutine as well as setting the cooperative flag.
        # The provider client is async, so this interrupts an in-flight HTTP
        # request instead of waiting for its timeout/retry cycle to finish.
        if job["state"] == "queued":
            self._mark_canceled(job)
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            # A queued task may never enter _run. Its ID may already belong
            # to an in-place rerun by the time gather returns.
            if self._tasks.get(job_id) is task:
                self._tasks.pop(job_id)
                self._cancel_events.pop(job_id, None)
        elif job["state"] in {"queued", "running"}:
            self._mark_canceled(job)
        return self.snapshot(job_id)

    def update_item(self, job_id: str, item_id: str, text: str) -> dict[str, Any]:
        job = self._get(job_id)
        if job["state"] in {"queued", "running"}:
            raise RuntimeError("任务运行中，暂不能编辑候选 caption")
        item = next((entry for entry in job["items"] if entry["id"] == item_id), None)
        if item is None:
            raise KeyError("找不到打标条目")
        value = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if len(value) > 100_000:
            raise ValueError("caption 过长，最多支持 100000 个字符")
        item["proposed_caption"] = value
        item["error"] = ""
        item["state"] = "ready" if value else "empty"
        self._refresh_counts(job)
        self._log(
            job,
            f"已更新候选标注：{item['name']}",
            event="item_edited",
            item=item,
        )
        return self.snapshot(job_id)

    @asynccontextmanager
    async def dataset_write_lock(self, scope_key: str):
        """Serialise caption mutations for one caption directory.

        ``scope_key`` is a resolved caption directory (see caption_scope_key), so
        two dataset rows over one physical directory share the lock.  Callers that
        already hold a job lock take this one second (job lock -> scope lock);
        restore takes only this lock.  Nobody may take the scope lock first and
        then wait for a job lock.  Idle entries are dropped as soon as the last
        user leaves, so the table cannot grow with dead scopes.
        """

        key = str(scope_key or "")
        lock = self._dataset_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._dataset_locks[key] = lock
        self._dataset_lock_users[key] = self._dataset_lock_users.get(key, 0) + 1
        try:
            async with lock:
                yield
        finally:
            remaining = self._dataset_lock_users.get(key, 1) - 1
            if remaining > 0:
                self._dataset_lock_users[key] = remaining
            else:
                self._dataset_lock_users.pop(key, None)
                # Released above and no waiters left: the entry is dead weight.
                self._dataset_locks.pop(key, None)

    def _drop_idle_dataset_locks(self) -> None:
        """Forget dataset locks nobody holds or waits for."""

        for key in [
            key
            for key, lock in self._dataset_locks.items()
            if not self._dataset_lock_users.get(key) and not lock.locked()
        ]:
            self._dataset_locks.pop(key, None)

    def update_items(self, job_id: str, updates: Any) -> dict[str, Any]:
        job = self._get(job_id)
        if any(lock is not None and lock.locked() for lock in (self._commit_locks.get(job_id), self._rerun_locks.get(job_id))):
            raise RuntimeError("任务正在写回或重跑，请稍后核对")
        update_candidates(job, updates)
        self._refresh_counts(job)
        return self.snapshot(job_id)

    async def commit(
        self,
        job_id: str,
        *,
        all_items: bool = False,
        item_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        job = self._get(job_id)
        if job["state"] in {"queued", "running"}:
            raise RuntimeError("任务尚未完成，不能写回 caption")
        lock = self._job_locks.setdefault(job_id, asyncio.Lock())
        async with lock:
            # A rerun may have finished while this call waited for the lock.
            job = self._get(job_id)
            if job["state"] in {"queued", "running"}:
                raise RuntimeError("任务正在重新打标，结束前不能写回 caption")
            # Lock order: job lock first, scope lock second (never reversed).
            # The restore point and every sidecar write happen inside this block,
            # so a concurrent snapshot or restore sees either the old or the new
            # caption set, never a half-written mix.
            scope_key = caption_scope_key(
                job["dataset_file"], job["dataset_index"], source=job.get("source", "source")
            )
            async with self.dataset_write_lock(scope_key):
                return await self._commit_locked(job, all_items=all_items, item_ids=item_ids)

    async def _create_commit_snapshot(self, job: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        """Capture a caption restore point before anything is written back."""

        try:
            snapshot = await asyncio.to_thread(
                create_caption_snapshot,
                job["dataset_file"],
                job["dataset_index"],
                source=job["source"],
                reason="commit",
            )
        except CaptionSnapshotTooLarge as exc:
            self._log(job, f"跳过还原点：{exc}", level="warning", event="commit_snapshot_skipped")
            return None, str(exc)
        except CaptionSnapshotError as exc:
            # Any other restore-point fault aborts the write-back: no caption is
            # written without the safety net (spec 2.4).
            self._log(job, f"还原点创建失败，已取消写回：{exc}", level="error", event="commit_snapshot_failed")
            raise
        except (FileNotFoundError, ValueError) as exc:
            self._log(job, f"无法创建还原点：{exc}", level="warning", event="commit_snapshot_skipped")
            return None, str(exc)
        except OSError as exc:
            self._log(job, f"还原点创建失败，已取消写回：{exc}", level="error", event="commit_snapshot_failed")
            raise CaptionSnapshotError(f"还原点创建失败，已取消写回：{exc}") from exc
        self._log(
            job,
            f"已创建还原点 {snapshot['id']}（{snapshot['file_count']} 个 caption 文件）",
            level="info",
            event="commit_snapshot",
        )
        return snapshot, ""

    async def _commit_locked(
        self,
        job: dict[str, Any],
        *,
        all_items: bool,
        item_ids: list[str] | None,
    ) -> dict[str, Any]:
        wanted = set(str(item_id) for item_id in (item_ids or []))
        candidates: list[tuple[dict[str, Any], str]] = []
        errors: list[dict[str, str]] = []
        invalid = 0
        for item in job["items"]:
            if not all_items and item["id"] not in wanted:
                continue
            # Freeze the text here: a later edit or rerun must never change what
            # this write-back actually writes.
            text = str(item.get("proposed_caption") or "").strip()
            if not text:
                continue
            if not (
                item.get("state") in {"ready", "failed"}
                or (
                    item.get("state") == "committed"
                    and str(item.get("caption") or "") != text
                )
            ):
                continue
            if not caption_edit.split_tags(text):
                # Resolved to no tag at all: never clear an existing caption.
                invalid += 1
                item["commit_status"] = "failed"
                item["commit_error"] = "候选 caption 解析后没有有效标签，已跳过写回"
                errors.append(
                    {"item_id": item["id"], "file": item["file"], "error": item["commit_error"]}
                )
                self._log(
                    job,
                    f"写回跳过：{item['name']} - 候选没有有效标签",
                    level="warning",
                    event="commit_failed",
                    item=item,
                )
                continue
            candidates.append((item, text))
        if not candidates:
            if invalid:
                self._refresh_counts(job)
            return {
                "ok": True,
                "written": 0,
                "conflicts": 0,
                "skipped": 0,
                "failed": invalid,
                "errors": errors,
                "snapshot": None,
                "snapshot_error": "",
                "job": self._public_job(job),
            }
        snapshot, snapshot_error = await self._create_commit_snapshot(job)
        written = 0
        conflicts = 0
        skipped = 0
        failed = invalid
        for item, text in candidates:
            try:
                result = await asyncio.to_thread(
                    write_caption,
                    job["dataset_file"],
                    job["dataset_index"],
                    item["file"],
                    text,
                    source=job["source"],
                    policy=job.get("on_existing", "overwrite"),
                    trigger_word=job.get("trigger_word", ""),
                )
            except CaptionWriteConflict as exc:
                conflicts += 1
                item["commit_status"] = "conflict"
                item["commit_error"] = str(exc)
                errors.append({"item_id": item["id"], "file": item["file"], "error": str(exc)})
                self._log(job, f"写回冲突：{item['name']} - {exc}", level="warning", event="commit_conflict", item=item)
            except (OSError, ValueError) as exc:
                failed += 1
                item["commit_status"] = "failed"
                item["commit_error"] = str(exc)
                errors.append({"item_id": item["id"], "file": item["file"], "error": str(exc)})
                self._log(job, f"写回失败：{item['name']} - {exc}", level="error", event="commit_failed", item=item)
            else:
                if result.get("skipped"):
                    skipped += 1
                    item["commit_status"] = "skipped"
                    item["commit_error"] = "已存在有效 caption，按当前策略跳过"
                    self._log(job, f"按策略跳过：{item['name']}", level="info", event="commit_skipped", item=item)
                    continue
                written += 1
                item["commit_status"] = "written"
                item["state"] = "committed"
                item["commit_error"] = ""
                item["caption"] = result["text"]
                item["caption_file"] = result["caption_file"]
                self._log(job, f"已写回：{item['name']}", level="success", event="commit_succeeded", item=item)
        self._refresh_counts(job)
        self._log(
            job,
            f"写回完成：成功 {written}，冲突 {conflicts}，跳过 {skipped}，失败 {failed}",
            level="success" if written and not errors else "warning",
            event="commit_finished",
        )
        return {
            "ok": True,
            "written": written,
            "conflicts": conflicts,
            "skipped": skipped,
            "failed": failed,
            "errors": errors,
            "snapshot": snapshot,
            "snapshot_error": snapshot_error,
            "job": self._public_job(job),
        }

    async def shutdown(self) -> None:
        for event in self._cancel_events.values():
            event.set()
        workers = list(self._local_workers.values())
        if workers:
            await asyncio.gather(*(worker.stop() for worker in workers), return_exceptions=True)
        tasks = list(self._tasks.values())
        if tasks:
            done, pending = await asyncio.wait(tasks, timeout=SHUTDOWN_TIMEOUT_SECONDS)
            for task in pending:
                task.cancel()
            # Retrieve exceptions from already-finished tasks too.  Otherwise
            # a provider failure that races with shutdown is reported as an
            # unhandled Task exception by asyncio.
            await asyncio.gather(*(tuple(done) + tuple(pending)), return_exceptions=True)
        self._tasks.clear()
        self._local_workers.clear()

    async def _run(self, job: dict[str, Any]) -> None:
        job_id = job["id"]
        try:
            await self._run_job(job)
        except asyncio.CancelledError:
            if job["state"] in {"queued", "running"}:
                job["error"] = "任务已停止"
                self._mark_canceled(job)
            raise
        except Exception:
            # Unexpected provider errors can contain credentials. Only publish
            # a local message, and retain completed items from partial reruns.
            job["error"] = "打标任务执行异常"
            for item in self._run_items(job):
                if item["state"] in {"queued", "running"}:
                    item["state"] = "failed"
                    item["error"] = job["error"]
            self._finish(job, "failed")
        finally:
            # Do not remove a newer in-place rerun task that reused this ID.
            current_task = self._tasks.get(job_id)
            if current_task is asyncio.current_task():
                self._tasks.pop(job_id, None)
                self._cancel_events.pop(job_id, None)

    async def _run_job(self, job: dict[str, Any]) -> None:
        job_id = job["id"]
        cancel_event = self._cancel_events[job_id]
        run_items = self._run_items(job)
        if cancel_event.is_set():
            self._mark_canceled(job)
            return
        job["state"] = "running"
        job["started_at"] = time.time()
        self._log(job, "任务开始", event="job_started")
        settings = dict(job.get("_provider_settings") or load_settings())
        provider = str(settings.get("provider") or "openai_compatible").strip().lower()
        if provider in {"wd14", "cltagger"}:
            await self._run_local_job(job, settings, cancel_event, run_items)
            return
        try:
            client = OpenAICompatibleClient(settings)
        except (ValueError, OSError) as exc:
            job["error"] = str(exc)
            self._log(job, f"外部 API 初始化失败：{exc}", level="error", event="provider_failed")
            for item in run_items:
                item["state"] = "failed"
                item["error"] = str(exc)
            self._finish(job, self._final_state(job))
            return

        semaphore = asyncio.Semaphore(int(settings.get("concurrency", 2) or 2))

        async def run_item(item: dict[str, Any]) -> None:
            if cancel_event.is_set():
                item["state"] = "canceled"
                return
            async with semaphore:
                if cancel_event.is_set():
                    item["state"] = "canceled"
                    return
                item["state"] = "running"
                item["attempts"] = 1
                self._log(job, f"开始处理：{item['name']}", level="debug", event="item_started", item=item)
                started = time.perf_counter()
                try:
                    result = await client.describe_image(Path(item["_path"]), job["prompt"])
                except TaggingApiError as exc:
                    item["state"] = "failed"
                    item["error"] = str(exc)
                    item["attempts"] = exc.attempts
                    self._log(job, f"处理失败：{item['name']} - {exc}", level="error", event="item_failed", item=item)
                except (OSError, ValueError):
                    item["state"] = "failed"
                    item["error"] = "读取图片或处理外部 API 响应失败"
                    self._log(job, f"处理失败：{item['name']} - {item['error']}", level="error", event="item_failed", item=item)
                else:
                    item["proposed_caption"] = result["caption"]
                    item["attempts"] = int(result.get("attempts", 1) or 1)
                    item["elapsed_ms"] = result.get("elapsed_ms") or round((time.perf_counter() - started) * 1000)
                    item["state"] = "ready"
                    self._log(
                        job,
                        f"处理完成：{item['name']}（{item['elapsed_ms']} ms）",
                        level="success",
                        event="item_succeeded",
                        item=item,
                    )

        # Drain siblings before publishing a terminal state or allowing reruns.
        async with asyncio.TaskGroup() as group:
            for item in run_items:
                group.create_task(run_item(item))
        if cancel_event.is_set():
            self._mark_canceled(job)
        else:
            self._finish(job, self._final_state(job))

    @staticmethod
    def _accepts_on_spawn(factory: Any) -> bool:
        try:
            sig = inspect.signature(factory)
        except (TypeError, ValueError):
            return False
        params = sig.parameters
        return "on_spawn" in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )

    async def _run_local_job(
        self,
        job: dict[str, Any],
        settings: dict[str, Any],
        cancel_event: asyncio.Event,
        run_items: list[dict[str, Any]] | None = None,
    ) -> None:
        """Run one local provider in a disposable subprocess."""

        provider = str(settings.get("provider") or "").strip().lower()
        job_id = str(job.get("id") or "")
        run_items = run_items if run_items is not None else self._run_items(job)
        if cancel_event.is_set():
            self._mark_local_canceled(job)
            return

        device = str(settings.get("device") or "auto").strip().lower()
        lease = None
        if self._gpu_arbiter is not None and device != "cpu":
            gpu_idx = selected_gpu_index(settings)
            gpu_indices = (
                frozenset({gpu_idx})
                if gpu_idx is not None
                else resolve_env_gpu_indices(build_worker_environment(settings))
            )
            try:
                lease = await self._gpu_arbiter.acquire("tagging", job_id, gpu_indices)
            except GpuBusyError as exc:
                self._fail_local_job(job, provider, exc, phase="initialization", run_items=run_items)
                return

        worker_kwargs: dict[str, Any] = {
            "provider": provider,
            "settings": settings,
            "job_id": job_id,
        }
        if lease is not None and self._accepts_on_spawn(self._local_worker_factory):
            lease_id = lease.lease_id
            worker_kwargs["on_spawn"] = lambda pid, lid=lease_id: self._gpu_arbiter.bind_pid(lid, pid)

        try:
            worker = self._local_worker_factory(**worker_kwargs)
        except Exception as exc:  # noqa: BLE001 - injected factories may vary
            if lease is not None and self._gpu_arbiter is not None:
                await self._gpu_arbiter.release(lease.lease_id)
            self._fail_local_job(job, provider, exc, phase="initialization", run_items=run_items)
            return
        if cancel_event.is_set():
            if lease is not None and self._gpu_arbiter is not None:
                await self._gpu_arbiter.release(lease.lease_id)
            self._mark_local_canceled(job)
            return

        paths = [Path(item["_path"]) for item in run_items]
        for item in run_items:
            item["state"] = "running"
            item["attempts"] = 1
        started = time.perf_counter()
        self._local_workers[job_id] = worker
        try:
            results = await worker.run(paths)
        except asyncio.CancelledError:
            self._mark_local_canceled(job)
            raise
        except LocalWorkerError as exc:
            if cancel_event.is_set():
                self._mark_local_canceled(job)
                return
            phase = "initialization" if exc.phase in {"initialization", "protocol"} else "inference"
            self._fail_local_job(job, provider, exc, phase=phase, run_items=run_items)
            return
        except Exception as exc:  # noqa: BLE001 - normalize inference failures
            if cancel_event.is_set():
                self._mark_local_canceled(job)
                return
            self._fail_local_job(job, provider, exc, phase="inference", run_items=run_items)
            return
        finally:
            self._local_workers.pop(job_id, None)
            if lease is not None and self._gpu_arbiter is not None:
                await self._gpu_arbiter.release(lease.lease_id)
        runtime_warning = str(getattr(worker, "runtime_warning", "") or "").strip()
        if runtime_warning:
            job["settings"]["runtime_warning"] = runtime_warning[:500]
            self._log(job, runtime_warning[:500], level="warning", event="provider_warning")
        elapsed_ms = max(0, round((time.perf_counter() - started) * 1000))

        result_by_path: dict[str, dict[str, Any]] = {}
        for result in results:
            image = result.get("image") if isinstance(result, dict) else None
            if image is not None:
                result_by_path[_path_key(image)] = result
        for index, item in enumerate(run_items):
            if cancel_event.is_set():
                item["state"] = "canceled"
                continue
            item["state"] = "running"
            item["attempts"] = 1
            result = result_by_path.get(_path_key(item["_path"]))
            if result is None and index < len(results):
                # Positional fallback is only safe for providers that omit
                # the image field entirely.  Never reuse an explicitly tagged
                # result for a different file when a path cannot be resolved.
                candidate = results[index]
                if isinstance(candidate, dict) and not candidate.get("image"):
                    result = candidate
            if not result:
                item["state"] = "failed"
                item["error"] = "本地模型没有返回结果"
                self._log(job, f"处理失败：{item['name']} - {item['error']}", level="error", event="item_failed", item=item)
                continue
            error = str(result.get("error") or "").strip()
            if error:
                item["state"] = "failed"
                item["error"] = error[:500]
                self._log(job, f"处理失败：{item['name']} - {item['error']}", level="error", event="item_failed", item=item)
                continue
            caption = str(result.get("caption") or "").strip()
            tags = result.get("tags")
            if not caption and isinstance(tags, list):
                caption = ", ".join(str(tag).strip() for tag in tags if str(tag).strip())
            item["elapsed_ms"] = elapsed_ms
            if not caption:
                item["state"] = "empty"
                item["error"] = "模型未返回标签"
                self._log(job, f"未生成标签：{item['name']}", level="warning", event="item_empty", item=item)
                continue
            item["state"] = "ready"
            item["proposed_caption"] = caption[:100_000]
            item["error"] = ""
            self._log(job, f"处理完成：{item['name']}（{elapsed_ms} ms）", level="success", event="item_succeeded", item=item)

        if cancel_event.is_set():
            self._mark_canceled(job)
            return
        self._finish(job, self._final_state(job))

    def _mark_local_canceled(self, job: dict[str, Any]) -> None:
        job["error"] = "任务已停止"
        self._mark_canceled(job)

    def _fail_local_job(
        self,
        job: dict[str, Any],
        provider: str,
        exc: BaseException,
        *,
        phase: str,
        run_items: list[dict[str, Any]] | None = None,
    ) -> None:
        message = str(exc).strip() or (
            "本地模型初始化失败" if phase == "initialization" else "本地模型推理失败"
        )
        job["error"] = message[:500]
        initializing = phase == "initialization"
        label = "初始化失败" if initializing else "推理失败"
        event = "provider_failed" if initializing else "inference_failed"
        self._log(
            job,
            f"{provider} {label}：{job['error']}",
            level="error",
            event=event,
        )
        targets = run_items if run_items is not None else self._run_items(job)
        for item in targets:
            if item["state"] != "canceled":
                item["state"] = "failed"
                item["error"] = job["error"]
        self._finish(job, self._final_state(job))

    def _run_items(self, job: dict[str, Any]) -> list[dict[str, Any]]:
        item_ids = job.get("_run_item_ids")
        if not isinstance(item_ids, list) or not item_ids:
            return list(job.get("items") or [])
        wanted = {str(item_id) for item_id in item_ids if str(item_id).strip()}
        if not wanted:
            return list(job.get("items") or [])
        return [item for item in job.get("items") or [] if str(item.get("id") or "") in wanted]

    def _final_state(self, job: dict[str, Any]) -> str:
        states = [str(item.get("state") or "") for item in job.get("items") or []]
        successful = {"ready", "committed"}
        if states and all(state in successful for state in states):
            return "completed"
        if any(state in successful for state in states):
            return "partial"
        return "failed"

    def _finish(self, job: dict[str, Any], state: str) -> None:
        job["state"] = state
        job["finished_at"] = time.time()
        self._refresh_counts(job)
        self._log_finished(job, state)
        self._prune()

    def _refresh_counts(self, job: dict[str, Any]) -> None:
        job["completed"] = sum(item["state"] in {"ready", "committed"} for item in job["items"])
        job["failed"] = sum(item["state"] == "failed" for item in job["items"])
        job["canceled"] = sum(item["state"] == "canceled" for item in job["items"])

    def _log_finished(self, job: dict[str, Any], state: str) -> None:
        level = "success" if state == "completed" else "warning" if state in {"partial", "canceled"} else "error"
        self._log(
            job,
            f"任务结束：{state}，完成 {job['completed']}，失败 {job['failed']}，取消 {job['canceled']}",
            level=level,
            event="job_finished",
        )

    def _mark_canceled(self, job: dict[str, Any]) -> None:
        for item in job["items"]:
            if item["state"] in {"queued", "running"}:
                item["state"] = "canceled"
        if job["state"] in {"queued", "running"}:
            self._finish(job, "canceled")

    def _get(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(str(job_id))
        if job is None:
            raise KeyError("打标任务不存在")
        return job

    def _summary(self, job: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": job["id"],
            "state": job["state"],
            "created_at": job["created_at"],
            "created_at_text": _format_timestamp(job["created_at"]),
            "dataset_file": job["dataset_file"],
            "dataset_index": job["dataset_index"],
            "source": job["source"],
            "profile_id": job.get("profile_id", "legacy-openai"),
            "profile_name": job.get("profile_name", "默认外部 API"),
            "total": job["total"],
            "completed": job["completed"],
            "failed": job["failed"],
            "canceled": job["canceled"],
            "model": job["settings"].get("model", ""),
        }

    def _public_job(self, job: dict[str, Any]) -> dict[str, Any]:
        result = {key: value for key, value in job.items() if key != "items" and not key.startswith("_")}
        result["created_at_text"] = _format_timestamp(job["created_at"])
        result["started_at_text"] = _format_timestamp(job.get("started_at"))
        result["finished_at_text"] = _format_timestamp(job.get("finished_at"))
        result["items"] = []
        for item in job["items"]:
            result["items"].append({key: value for key, value in item.items() if not key.startswith("_")})
        return result

    def _prune(self) -> None:
        while len(self.jobs) > self.max_retained_jobs:
            candidate = next(
                (
                    (job_id, job)
                    for job_id, job in self.jobs.items()
                    if job["state"] not in {"queued", "running"}
                    and not self._lock_is_held(job_id)
                ),
                None,
            )
            if candidate is None:
                break
            job_id, _job = candidate
            self.jobs.pop(job_id, None)
            self._cancel_events.pop(job_id, None)
            # Dropping the lock entry of a job that is still writing would let
            # the next mutation create a second lock for the same job.
            self._job_locks.pop(job_id, None)
        self._drop_idle_dataset_locks()

    def _lock_is_held(self, job_id: str) -> bool:
        lock = self._job_locks.get(job_id)
        return lock is not None and lock.locked()

    def _log(
        self,
        job: dict[str, Any],
        message: str,
        *,
        level: str = "info",
        event: str = "",
        item: dict[str, Any] | None = None,
    ) -> None:
        self.logs.append(
            message,
            level=level,
            event=event,
            job_id=job.get("id", ""),
            item_id=item.get("id", "") if item else "",
        )


def _public_job_settings(settings: dict[str, Any]) -> dict[str, Any]:
    result = {
        "provider": settings.get("provider", "openai_compatible"),
        "profile_id": settings.get("_profile_id", "legacy-openai"),
        "profile_name": settings.get("_profile_name", "默认外部 API"),
        "base_url": settings.get("base_url", ""),
        "model": settings.get("model", ""),
        "concurrency": settings.get("concurrency", 1),
    }
    if result["provider"] in {"wd14", "cltagger"}:
        result.update(
            {
                "asset_id": settings.get("asset_id", ""),
                "device": settings.get("device", "auto"),
                "gpu_index": settings.get("gpu_index"),
                "batch_size": settings.get("batch_size", 1),
                "general_threshold": settings.get("general_threshold", 0.35),
                "character_threshold": settings.get("character_threshold", 0.85),
                "blacklist": list(settings.get("blacklist") or []) if isinstance(settings.get("blacklist"), list) else [],
            }
        )
        if result["provider"] == "cltagger":
            result.update(
                {
                    key: bool(settings.get(key, default))
                    for key, default in {
                        "add_copyright_tag": True,
                        "add_artist_tag": False,
                        "add_meta_tag": False,
                        "add_model_tag": False,
                        "add_rating_tag": False,
                        "add_quality_tag": False,
                    }.items()
                }
            )
    return result


def _normalize_job_retention(value: Any) -> int:
    try:
        count = int(value)
    except (TypeError, ValueError):
        count = DEFAULT_MAX_RETAINED_JOBS
    return max(1, min(500, count))


def _path_key(value: Any) -> str:
    try:
        return str(Path(value).resolve())
    except (OSError, TypeError, ValueError):
        return str(value or "")


def _format_timestamp(value: Any) -> str:
    if value is None:
        return ""
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError, OverflowError):
        return ""
