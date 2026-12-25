"""Web orchestration for base-model quantization exports."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import suppress
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any
import uuid

from aiohttp import web

from library.quantization.base_export import (
    build_converter_argv,
    build_hessian_collector_argv,
    estimate_hessian_bytes,
    estimate_output_bytes,
    get_base_quant_catalog,
    suggest_hessian_dirname,
    suggest_output_filename,
    validate_base_quant_request,
)
from web.services import path_safety, settings_service
from web.services.atomic_io import atomic_write_text
from web.services.gpu_arbiter import get_gpu_arbiter, resolve_cuda_device_indices
from web.services.project_python import resolve_web_python_executable

STOP_TIMEOUT_SECONDS = 5


class BaseQuantizeService:
    def __init__(self, app: web.Application):
        self.app = app
        self.root = Path(app.get("root") or Path(__file__).resolve().parents[2]).resolve()
        self.process: asyncio.subprocess.Process | None = None
        self._monitor_task: asyncio.Task | None = None
        self._launch_lock = asyncio.Lock()
        self._gpu_lease_id: str | None = None
        self._stop_requested = False
        self.status = "idle"
        self.running = False
        self.action: str | None = None
        self._history_action: str | None = None
        self.format: str | None = None
        self.family: str | None = None
        self.error: str | None = None
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.logs: deque[str] = deque(maxlen=500)
        self.last_request: dict[str, Any] = {}
        self.plan_report: dict[str, Any] | None = None
        self.result: dict[str, Any] | None = None
        self.verify_result: dict[str, Any] | None = None
        self.history = self._load_history()
        self._job_dir: Path | None = None
        self._report_path: Path | None = None

    def get_status_snapshot(self) -> dict[str, Any]:
        now = time.time()
        elapsed = max(0.0, (self.finished_at or now) - self.started_at) if self.started_at else 0.0
        return {
            "ok": self.status != "failed", "status": self.status, "running": self.running,
            "action": self.action, "format": self.format, "family": self.family,
            "error": self.error, "started_at_text": _format_ts(self.started_at),
            "finished_at_text": _format_ts(self.finished_at), "elapsed_sec": round(elapsed, 3),
            "logs": list(self.logs), "last_request": self.last_request,
            "plan_report": self.plan_report, "result": self.result,
            "verify_result": self.verify_result, "history": self.history,
        }

    def get_catalog(self) -> dict[str, Any]:
        busy, reason = self._gpu_busy_status()
        return {"ok": True, **get_base_quant_catalog(), "gpu_busy": busy, "gpu_busy_reason": reason}

    def suggest_output(self, payload: dict[str, Any]) -> dict[str, Any]:
        fmt, family, source, params, _output = self._normalize_payload(payload, action="plan", need_source=True)
        source_bytes = self._source_size(source)
        filename = suggest_output_filename(source, fmt=fmt, family=family, params=params)
        output = source.parent / filename
        estimated = estimate_output_bytes(source_bytes, fmt=fmt, params=params)
        free = self._free_bytes(output.parent)
        return {"ok": True, "output": str(output), "filename": filename, "source_bytes": source_bytes,
                "estimated_bytes": estimated, "free_bytes": free,
                "enough_space": free >= max(256 * 1024 * 1024, int(estimated * 1.2)), "exists": output.exists()}

    def suggest_hessian_dir(self, payload: dict[str, Any]) -> dict[str, Any]:
        family = str(payload.get("family") or "")
        mode = str(payload.get("mode") or "diag_h")
        if mode not in ("diag_h", "block_ldlq"):
            raise ValueError("Hessian mode 仅支持 diag_h 或 block_ldlq")
        source = self._resolve_input(payload.get("source"), "source", optional=False)
        assert source is not None
        self._validate_source(source, "qtip_1mad", family)
        filtered = bool(str(payload.get("module_filter") or "").strip())
        output_dir = settings_service.resolve_output_root() / "qtip-hessian" / suggest_hessian_dirname(
            source, family=family, mode=mode,
        )
        source_bytes = self._source_size(source)
        estimated = estimate_hessian_bytes(source_bytes, mode=mode, filtered=filtered)
        free = self._free_bytes(output_dir)
        existing_files = len(list(output_dir.glob("*.safetensors"))) if output_dir.is_dir() else 0
        floor = 512 * 1024 * 1024 if mode == "block_ldlq" else 64 * 1024 * 1024
        return {
            "ok": True,
            "output_dir": str(output_dir),
            "dirname": output_dir.name,
            "source_bytes": source_bytes,
            "estimated_bytes": estimated,
            "free_bytes": free,
            "enough_space": free >= max(floor, int(estimated * 1.1)),
            "exists": output_dir.exists(),
            "existing_files": existing_files,
        }

    async def plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._launch(payload, "plan")

    async def start(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._launch(payload, "convert")

    async def verify(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._launch(payload, "verify")

    async def collect_hessian(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.running:
            raise RuntimeError("已有基座量化任务正在运行")
        family = str(payload.get("family") or "")
        source = self._resolve_input(payload.get("source"), "source", optional=False)
        output_dir = self._resolve_input(payload.get("output_dir"), "output_dir", optional=False)
        assert source is not None and output_dir is not None
        self._validate_source(source, "qtip_1mad", family)
        if output_dir == source:
            raise ValueError("Hessian 输出目录不能与源路径相同")
        if output_dir.exists() and not output_dir.is_dir():
            raise ValueError("Hessian 输出路径已存在且不是目录")
        raw_params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
        synthetic = bool(raw_params.get("synthetic", False))
        cache_dir = None if synthetic else self._resolve_input(raw_params.get("cache_dir"), "cache_dir", optional=True)
        if not synthetic and (cache_dir is None or not cache_dir.is_dir()):
            raise ValueError("使用真实缓存采集时必须填写已存在的 cache_dir 目录")
        params = {**raw_params, "cache_dir": str(cache_dir) if cache_dir else None}
        argv = build_hessian_collector_argv(
            family=family, source=str(source), output_dir=str(output_dir), params=params,
        )
        mode = str(params.get("mode") or "diag_h")
        filtered = bool(str(params.get("module_filter") or "").strip())
        estimated = estimate_hessian_bytes(self._source_size(source), mode=mode, filtered=filtered)
        floor = 512 * 1024 * 1024 if mode == "block_ldlq" else 64 * 1024 * 1024
        required = max(floor, estimated)
        if self._free_bytes(output_dir) < required:
            raise ValueError(f"Hessian 目录可用磁盘空间不足，至少建议预留 {required} 字节")
        gpu_index = _parse_gpu_index(payload.get("gpu_index"))
        cpu_priority = _parse_cpu_priority(payload.get("cpu_priority"))
        has_cuda = any(str(params.get(k, "")).strip().lower().startswith("cuda") for k in ("device", "acc_device"))
        proc_env = self._subprocess_env(gpu_index=gpu_index, using_gpu=has_cuda, threads=params.get("threads"))
        using_gpu, gpu_indices = resolve_cuda_device_indices(
            params, ("device", "acc_device"), gpu_index=gpu_index, env=proc_env,
        )
        job_dir = settings_service.resolve_output_root() / ".base-quantize" / "reports" / uuid.uuid4().hex
        job_dir.mkdir(parents=True, exist_ok=True)
        return await self._spawn_tracked_process(
            action="collect_hessian", fmt="qtip_1mad", family=family, argv=argv,
            proc_env=proc_env, using_gpu=using_gpu, gpu_indices=gpu_indices,
            cpu_priority=cpu_priority, job_dir=job_dir, report_path=None,
            last_request={"format": "qtip_1mad", "family": family, "source": str(source),
                          "output": str(output_dir), "params": params, "gpu_index": gpu_index,
                          "cpu_priority": cpu_priority, "auto_verify": False},
        )

    async def _launch(self, payload: dict[str, Any], action: str) -> dict[str, Any]:
        if self.running:
            raise RuntimeError("已有基座量化任务正在运行")
        fmt, family, source, params, output = self._normalize_payload(
            payload, action=action, need_source=action != "verify"
        )
        if action == "convert":
            self._validate_output(source, output, fmt, params)
        elif action == "verify":
            if output is None or output.suffix.lower() != ".safetensors":
                raise ValueError("待校验文件必须以 .safetensors 结尾")
            if not output.is_file():
                raise FileNotFoundError("待校验输出文件不存在")
        gpu_index = _parse_gpu_index(payload.get("gpu_index")) if action != "verify" else None
        cpu_priority = _parse_cpu_priority(payload.get("cpu_priority")) if action != "verify" else "normal"
        has_cuda = any(
            str(params.get(key, "")).strip().lower().startswith("cuda")
            for key in ("score_device", "quantize_device", "device", "acc_device")
        )
        proc_env = self._subprocess_env(
            gpu_index=gpu_index, using_gpu=has_cuda, threads=params.get("threads"),
        )
        using_gpu, gpu_indices = resolve_cuda_device_indices(
            params, ("score_device", "quantize_device", "device", "acc_device"),
            gpu_index=gpu_index, env=proc_env,
        )

        output_root = settings_service.resolve_output_root()
        job_dir = output_root / ".base-quantize" / "reports" / uuid.uuid4().hex
        job_dir.mkdir(parents=True, exist_ok=True)
        report_path = job_dir / "report.json"
        argv = build_converter_argv(fmt=fmt, action=action, family=family,
                                    source=str(source) if source else None,
                                    output=str(output) if output else None,
                                    params=params, report_json=str(report_path) if action == "plan" else None)
        return await self._spawn_tracked_process(
            action=action, fmt=fmt, family=family, argv=argv, proc_env=proc_env,
            using_gpu=using_gpu, gpu_indices=gpu_indices,
            cpu_priority=cpu_priority, job_dir=job_dir,
            report_path=report_path if action == "plan" else None,
            last_request={"format": fmt, "family": family, "source": str(source) if source else None,
                          "output": str(output) if output else None, "params": params,
                          "gpu_index": gpu_index, "cpu_priority": cpu_priority,
                          "auto_verify": bool(payload.get("auto_verify"))},
            auto_verify=bool(payload.get("auto_verify")),
        )

    async def _release_gpu_lease(self) -> None:
        lease_id = self._gpu_lease_id
        if not lease_id:
            return
        await get_gpu_arbiter(self.app).release(lease_id)
        self._gpu_lease_id = None

    async def _spawn_tracked_process(
        self,
        *,
        action: str,
        fmt: str,
        family: str,
        argv: list[str],
        proc_env: dict[str, str],
        using_gpu: bool = False,
        gpu_indices: frozenset[int] | None = None,
        cpu_priority: str,
        job_dir: Path,
        report_path: Path | None,
        last_request: dict[str, Any],
        auto_verify: bool = False,
    ) -> dict[str, Any]:
        exec_kwargs: dict[str, Any] = {
            "cwd": str(self.root), "env": proc_env,
            "stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.STDOUT,
        }
        if os.name == "posix" and cpu_priority == "low":
            exec_kwargs["preexec_fn"] = _lower_process_priority
        arbiter = get_gpu_arbiter(self.app)
        async with self._launch_lock:
            if self.running:
                shutil.rmtree(job_dir, ignore_errors=True)
                raise RuntimeError("已有基座量化任务正在运行")
            if using_gpu:
                lease = await arbiter.acquire("base_quantize", f"{action}:{job_dir.name}", gpu_indices)
                legacy_reason = self._unleased_legacy_busy_reason()
                if legacy_reason is not None:
                    await arbiter.release(lease.lease_id)
                    shutil.rmtree(job_dir, ignore_errors=True)
                    raise RuntimeError(legacy_reason)
            else:
                lease = None
            try:
                self.process = await asyncio.create_subprocess_exec(
                    resolve_web_python_executable(root=self.root), *argv, **exec_kwargs,
                )
                if lease is not None:
                    await arbiter.bind_pid(lease.lease_id, getattr(self.process, "pid", None))
                    self._gpu_lease_id = lease.lease_id
            except BaseException:
                self._gpu_lease_id = None
                if lease is not None:
                    await arbiter.release(lease.lease_id)
                shutil.rmtree(job_dir, ignore_errors=True)
                raise
            self.status, self.running, self.action = "running", True, action
            self._history_action = action
            self.format, self.family = fmt, family
            self.error = None
            self.started_at, self.finished_at = time.time(), None
            self.logs.clear()
            self.plan_report = self.result = self.verify_result = None
            self.last_request = last_request
            self._stop_requested = False
            self._job_dir, self._report_path = job_dir, report_path
            # Install the cleanup handler before callers can cancel the monitor.
            self._monitor_task = asyncio.Task(
                self._monitor(action, argv, last_request.get("params") or {}, auto_verify),
                loop=asyncio.get_running_loop(), eager_start=True,
            )
            return self.get_status_snapshot()

    def _normalize_payload(self, payload: dict[str, Any], *, action: str, need_source: bool) -> tuple[str, str, Path | None, dict[str, Any], Path | None]:
        fmt = str(payload.get("format") or "")
        family = str(payload.get("family") or "")
        params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
        source = self._resolve_input(payload.get("source"), "source", optional=not need_source)
        output = self._resolve_input(payload.get("output"), "output", optional=action == "plan")
        hessian = self._resolve_input(params.get("hessian_dir"), "hessian_dir", optional=True)
        cache = self._resolve_input(params.get("cache_dir"), "cache_dir", optional=True)
        if hessian is not None:
            params = {**params, "hessian_dir": str(hessian)}
        if cache is not None:
            params = {**params, "cache_dir": str(cache)}
        normalized_params = validate_base_quant_request(
            fmt=fmt, action=action, family=family,
            source=str(source) if source else None,
            output=str(output) if output else None, params=params,
        )
        if source is not None:
            self._validate_source(source, fmt, family)
        if action != "verify" and hessian is not None and not hessian.is_dir():
            raise FileNotFoundError("hessian_dir 必须是已存在目录")
        return fmt, family, source, normalized_params, output

    def _resolve_input(self, value: Any, label: str, *, optional: bool) -> Path | None:
        raw = path_safety.normalize_user_path_value(str(value or ""))
        if not raw:
            if optional:
                return None
            raise ValueError(f"{label} 不能为空")
        if path_safety.contains_parent_ref(raw):
            raise ValueError(f"{label} 路径不允许包含 ..")
        path = Path(raw)
        return path.resolve() if path.is_absolute() else (self.root / path).resolve()

    def _validate_source(self, source: Path, fmt: str, family: str) -> None:
        spec = next(item for item in get_base_quant_catalog()["formats"] if item["id"] == fmt)
        kinds = spec["family_capabilities"][family]["source_kinds"]
        if "file" in kinds and source.is_file() and source.suffix.lower() == ".safetensors":
            return
        if "dir" in kinds and source.is_dir():
            roots = [source / "transformer"] if (source / "transformer").is_dir() else [source]
            if any(path.is_file() for root in roots for path in root.glob("*.safetensors")):
                return
            raise ValueError("source 目录中未找到 .safetensors 权重文件")
        raise ValueError("source 必须符合该模型族支持的 safetensors 文件或 Diffusers 目录格式")

    def _validate_output(self, source: Path | None, output: Path | None, fmt: str, params: dict[str, Any]) -> None:
        assert source is not None and output is not None
        if output.suffix.lower() != ".safetensors":
            raise ValueError("输出文件必须以 .safetensors 结尾")
        if output == source:
            raise ValueError("输出路径不能与源路径相同")
        if output.parent.exists() and not output.parent.is_dir():
            raise ValueError("输出路径的父目录不是有效目录")
        if not output.parent.exists():
            raise FileNotFoundError(f"输出目录不存在: {output.parent}")
        if output.exists():
            raise FileExistsError("输出文件已存在，拒绝覆盖")
        estimate = estimate_output_bytes(self._source_size(source), fmt=fmt, params=params)
        required = max(256 * 1024 * 1024, int(estimate * 1.2))
        if self._free_bytes(output.parent) < required:
            raise ValueError(f"输出磁盘空间不足，至少需要 {required} 字节可用空间")

    def _source_size(self, source: Path) -> int:
        if source.is_file():
            return source.stat().st_size
        roots = [source / "transformer"] if (source / "transformer").is_dir() else [source]
        return sum(path.stat().st_size for root in roots for path in root.glob("*.safetensors") if path.is_file())

    @staticmethod
    def _free_bytes(path: Path) -> int:
        ancestor = path
        while not ancestor.exists() and ancestor != ancestor.parent:
            ancestor = ancestor.parent
        return shutil.disk_usage(ancestor).free

    def _unleased_legacy_busy_reason(self) -> str | None:
        training = self.app.get("training_service")
        if training is not None and not getattr(training, "_gpu_lease_id", None):
            status = training.get_status_snapshot() if hasattr(training, "get_status_snapshot") else {}
            if str(getattr(training, "status", "") or "") == "running" or bool(status.get("running")):
                return "当前有训练或预处理任务正在运行"
        image_test = self.app.get("image_test_service")
        if image_test is not None and not getattr(image_test, "_gpu_lease_id", None):
            if image_test.get_status_snapshot().get("running"):
                return "当前有生图测试任务正在运行"
        return None

    def _gpu_busy_status(self) -> tuple[bool, str | None]:
        leases = get_gpu_arbiter(self.app).snapshot_sync()
        if leases:
            lease = leases[0]
            return True, f"当前有 {lease.job_type} 任务正在占用 GPU"
        legacy_reason = self._unleased_legacy_busy_reason()
        if legacy_reason is not None:
            return True, legacy_reason
        return False, None

    async def _monitor(self, action: str, argv: list[str], params: dict[str, Any], auto_verify: bool) -> None:
        try:
            await asyncio.sleep(0)  # Let the launcher record the task before consuming output.
            code = await self._consume_process()
            if self._stop_requested:
                self.status = "stopped"
            elif code != 0:
                self.status, self.error = "failed", f"基座量化异常退出 (code={code})"
            elif action == "plan":
                self.plan_report = self._read_json(self._report_path)
                if self.plan_report is None:
                    self.status, self.error = "failed", "量化计划完成但缺少有效 plan_report JSON"
                else:
                    self.status = "completed"
            else:
                if action == "verify":
                    self.result = self.verify_result
                if self.result is None:
                    self.status, self.error = "failed", "量化进程完成但未输出有效 result JSON"
                    return
                if action == "convert" and auto_verify:
                    if self._stop_requested:
                        self.status = "stopped"
                    else:
                        await self._release_gpu_lease()
                        self.action = "verify"
                        verify_argv = build_converter_argv(
                            fmt=self.format, action="verify", family=self.family,
                            source=self.last_request.get("source"),
                            output=self.last_request.get("output"), params=params,
                        )
                        self.process = await asyncio.create_subprocess_exec(
                            resolve_web_python_executable(root=self.root),
                            *verify_argv, cwd=str(self.root),
                            env=self._subprocess_env(),
                            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                        )
                        verify_code = await self._consume_process()
                        if self._stop_requested:
                            self.status = "stopped"
                        elif verify_code != 0:
                            self.status, self.error = "failed", f"量化结果校验异常退出 (code={verify_code})"
                        elif self.verify_result is None:
                            self.status, self.error = "failed", "量化结果校验完成但未输出有效 result JSON"
                        else:
                            self.status = "completed"
                else:
                    self.status = "completed"
        except asyncio.CancelledError:
            self.status = "stopped" if self._stop_requested else "failed"
            if not self._stop_requested:
                self.error = "基座量化监控已中断"
            raise
        except Exception as exc:
            self.status = "failed"
            self.error = f"基座量化监控异常: {exc}"
            self.logs.append(self.error)
        finally:
            await asyncio.shield(self._finish_monitor())

    async def _finish_monitor(self) -> None:
        if self.process is not None and self.process.returncode is None:
            await self._terminate_process(drain_stdout=True)
        await self._release_gpu_lease()
        self.process = None
        self.running = False
        self.finished_at = time.time()
        self._persist_history()
        if self._job_dir:
            shutil.rmtree(self._job_dir, ignore_errors=True)
        self._job_dir = None
        self._report_path = None
        self._monitor_task = None

    async def _consume_process(self) -> int:
        assert self.process is not None
        # The UI log spans stages and can wrap. Only this child's output is a result source.
        result = None
        if self.process.stdout is not None:
            while line := await self.process.stdout.readline():
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    self.logs.append(text)
                if text.startswith("{"):
                    with suppress(ValueError):
                        result = json.loads(text)
        code = await self.process.wait()
        if code == 0 and not self._stop_requested:
            if self.action == "verify":
                self.verify_result = result if _valid_verify_result(result) else None
            elif self.action != "plan":
                self.result = result
        return code

    @staticmethod
    def _read_json(path: Path | None) -> dict[str, Any] | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path else None
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    async def stop(self) -> dict[str, Any]:
        if not self.running:
            raise RuntimeError("当前没有运行中的基座量化任务")
        self._stop_requested = True
        await self._terminate_process()
        if self._monitor_task:
            await self._monitor_task
        return self.get_status_snapshot()

    async def shutdown(self) -> None:
        if self.process is not None:
            self._stop_requested = True
            await self._terminate_process()
        if self._monitor_task is not None and self._monitor_task is not asyncio.current_task():
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        if self.process is None or self.process.returncode is not None:
            await self._release_gpu_lease()

    async def _terminate_process(self, *, drain_stdout: bool = False) -> None:
        process = self.process
        if process is None or process.returncode is not None:
            return

        async def wait_for_exit() -> None:
            # A failed readline can leave a paused PIPE blocking wait() even after kill.
            if drain_stdout and isinstance(process.stdout, asyncio.StreamReader):
                with suppress(OSError, ValueError, RuntimeError):
                    while await process.stdout.read(65536):
                        pass
            await process.wait()

        with suppress(ProcessLookupError):
            process.terminate()
        try:
            await asyncio.wait_for(wait_for_exit(), timeout=STOP_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            with suppress(ProcessLookupError):
                process.kill()
            await wait_for_exit()

    def _subprocess_env(
        self,
        *,
        gpu_index: int | None = None,
        using_gpu: bool = False,
        threads: int | None = None,
    ) -> dict[str, str]:
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(self.root), env.get("PYTHONPATH", ""))))
        env["PYTHONUNBUFFERED"] = "1"
        if using_gpu and gpu_index is not None:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        if threads is not None:
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env[key] = str(threads)
        return env

    def _load_history(self) -> list[dict[str, Any]]:
        try:
            value = json.loads(self._history_path().read_text(encoding="utf-8"))
            return value[:30] if isinstance(value, list) else []
        except (OSError, ValueError):
            return []

    def _history_path(self) -> Path:
        return settings_service.resolve_output_root() / ".base-quantize" / "history.json"

    def _persist_history(self) -> None:
        entry = {"id": self._job_dir.name if self._job_dir else uuid.uuid4().hex,
                 "action": self._history_action or self.action, "format": self.format, "family": self.family,
                 "source": self.last_request.get("source") or "", "output": self.last_request.get("output") or "",
                 "status": self.status, "verified": self.status == "completed" and self.verify_result is not None,
                 "finished_at_text": _format_ts(self.finished_at), "summary": self.verify_result or self.result or self.plan_report}
        self.history = ([entry] + self.history)[:30]
        try:
            atomic_write_text(self._history_path(), json.dumps(self.history, ensure_ascii=False, indent=2))
        except OSError as exc:
            self.logs.append(f"保存量化历史失败: {exc}")


def _valid_verify_result(result: dict[str, Any] | None) -> bool:
    if not result or result.get("ok", True) is not True or result.get("verified", True) is not True:
        return False
    # Both converter CLIs report the weight count. Also accept explicit success flags.
    if "quantized_weights" in result:
        count = result["quantized_weights"]
        return type(count) is int and count >= 0
    return "ok" in result or "verified" in result


def _parse_gpu_index(value: Any) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("gpu_index 必须为非负整数")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.strip().isascii() and value.strip().isdecimal():
        parsed = int(value.strip())
    else:
        raise ValueError("gpu_index 必须为非负整数")
    if parsed < 0:
        raise ValueError("gpu_index 必须为非负整数")
    return parsed


def _parse_cpu_priority(value: Any) -> str:
    raw = str(value or "normal").strip().lower()
    if raw not in ("normal", "low"):
        raise ValueError("cpu_priority 仅支持 normal 或 low")
    return raw


def _lower_process_priority() -> None:
    os.nice(10)


def _format_ts(value: float | None) -> str:
    return datetime.fromtimestamp(value).astimezone().isoformat(timespec="seconds") if value else ""
