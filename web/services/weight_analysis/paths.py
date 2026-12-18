"""Listing, path resolution and allowed weight directories."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Mapping

from web.services import path_safety, preview_service, settings_service
from web.services.weight_analysis.constants import MAX_ANALYSIS_WEIGHT_LIMIT
from web.services.weight_analysis.constants import WEIGHT_EXTS
from web.services.weight_analysis.context import get

TASK_SCAN_LIMIT = 160
_LAST_HISTORY_ERROR: str | None = None


def _root() -> Path:
    """Prefer facade.ROOT so tests can monkeypatch weight_analysis_service.ROOT."""
    value = get("ROOT")
    return value if isinstance(value, Path) else Path(value)


@dataclass(frozen=True)
class WeightListingContext:
    task: dict[str, Any] | None = None


def list_analysis_weights(
    *,
    task: dict[str, Any] | None = None,
    allow_latest_fallback: bool = True,
    training_service: Any | None = None,
    include_archived: bool = False,
    limit: int = MAX_ANALYSIS_WEIGHT_LIMIT,
) -> dict[str, Any]:
    """Return training weight candidates usable by the analysis page."""

    limit = max(1, min(int(limit or MAX_ANALYSIS_WEIGHT_LIMIT), MAX_ANALYSIS_WEIGHT_LIMIT))
    if task:
        if task.get("output_dir") and not _task_output_dir(task):
            raise ValueError("训练输出目录不合法")
        payload = preview_service.list_training_weights(task, allow_latest_fallback=allow_latest_fallback, include_moe=True)
        weights = [
            _analysis_weight_meta(item, task)
            for item in payload.get("weights", [])[:limit]
            if isinstance(item, dict)
        ]
        return {
            "ok": True,
            "directory": payload.get("directory", ""),
            "directory_exists": bool(payload.get("directory_exists")),
            "count": len(weights),
            "total": payload.get("total", len(weights)),
            "task_count": payload.get("task_count", 0),
            "scanned_task_count": 1,
            "total_tasks_available": 1,
            "truncated": payload.get("total", len(weights)) > len(weights) or bool(payload.get("next_offset")),
            "weights": weights,
            "message": payload.get("message", ""),
            "analysis_note": "只读取 .safetensors 静态权重，不加载模型、不跑图、不占用 GPU。",
        }

    weights_by_path: dict[str, dict[str, Any]] = {}
    directories: list[str] = []
    errors: list[str] = []
    tasks = _analysis_source_tasks(training_service, include_archived=include_archived)
    if _LAST_HISTORY_ERROR:
        errors.append(f"历史任务读取失败: {_LAST_HISTORY_ERROR}")
    scanned = tasks[:TASK_SCAN_LIMIT]
    truncated = len(tasks) >= TASK_SCAN_LIMIT

    def add_listing(payload: Mapping[str, Any], *, source_task: dict[str, Any] | None = None) -> None:
        nonlocal truncated
        directory = str(payload.get("directory") or "")
        if directory and directory not in directories:
            directories.append(directory)
        items = payload.get("weights") or []
        truncated |= bool(payload.get("next_offset")) or payload.get("total", len(items)) > len(items)
        for item in items:
            if not isinstance(item, dict):
                continue
            meta = _analysis_weight_meta(item, source_task)
            key = str(meta.get("abs_path") or meta.get("file") or meta.get("name") or "")
            if not key:
                continue
            prev = weights_by_path.get(key)
            if (prev is None or (meta["task_id"] and not prev["task_id"])
                    or float(meta["mtime"] or 0) > float(prev["mtime"] or 0)):
                weights_by_path[key] = meta

    try:
        add_listing(preview_service.list_training_weights(
            None, allow_latest_fallback=allow_latest_fallback, include_moe=True,
        ))
    except Exception as exc:  # 仅影响下拉候选，不影响手填路径分析。
        errors.append(str(exc))

    for source_task in scanned:
        try:
            add_listing(
                preview_service.list_training_weights(source_task, allow_latest_fallback=False, include_moe=True),
                source_task=source_task,
            )
        except Exception as exc:
            label = _source_task_meta(source_task).get("label") or source_task.get("id") or "历史任务"
            errors.append(f"{label}: {exc}")

    weights = sorted(
        weights_by_path.values(),
        key=lambda item: (float(item.get("mtime") or 0), str(item.get("name") or "")),
        reverse=True,
    )[:limit]
    return {
        "ok": not bool(errors),
        "degraded": bool(errors),
        "directory": " · ".join(directories[:2]) + (" · ..." if len(directories) > 2 else ""),
        "directories": directories,
        "directory_exists": bool(directories),
        "count": len(weights),
        "total": len(weights_by_path),
        "task_count": sum(1 for item in weights if item.get("source_task")),
        "scanned_task_count": len(scanned),
        "total_tasks_available": len(tasks),
        "truncated": truncated or len(weights_by_path) > limit,
        "weights": weights,
        "message": "" if weights else "未找到可分析权重文件",
        "errors": errors[:8],
        "analysis_note": "只读取 .safetensors 静态权重，不加载模型、不跑图、不占用 GPU。",
    }


def _task_relative_weight(value: str, task_dir: Path, allowed: list[Path]) -> Path:
    relative = Path(path_safety.normalize_user_path_value(value))
    candidates = [relative]
    if len(relative.parts) == 1:
        candidates.extend(Path(subdir) / relative for subdir in ("training_output", "output_dir"))
    elif relative.parts[0] == task_dir.name:
        candidates.append(Path(*relative.parts[1:]))
    for candidate in candidates:
        resolved = (task_dir / candidate).resolve()
        if not resolved.is_relative_to(task_dir) or not path_safety.is_under_allowed_dirs(resolved, allowed):
            raise ValueError("路径超出允许范围")
        if resolved.suffix.lower() not in WEIGHT_EXTS:
            raise ValueError("只支持 .safetensors、.pt、.pth、.bin 或 .ckpt 文件")
        if resolved.is_file():
            return resolved
    raise FileNotFoundError("权重文件不存在")


def resolve_analysis_weight(value: str, *, task: dict[str, Any] | None = None, training_service: Any = None) -> Path:
    """Resolve analysis weight path via shared path_safety allowlist policy."""
    raw = path_safety.normalize_user_path_value(value)
    if not raw:
        raise ValueError("请填写权重路径")
    if path_safety.contains_parent_ref(value) or path_safety.contains_parent_ref(raw):
        raise ValueError("权重路径不能包含 ..")
    if Path(raw).suffix.lower() not in WEIGHT_EXTS:
        raise ValueError("只支持 .safetensors、.pt、.pth、.bin 或 .ckpt 权重文件")
    if task or training_service is None:
        allowed = _allowed_weight_dirs(task=task)
    else:
        allowed = _allowed_weight_dirs(training_service=training_service)
    task_dir = _task_output_dir(task) if task and not Path(raw).is_absolute() else None
    try:
        try:
            resolved = path_safety.resolve_allowed_file(
                value, root=_root(), allowed_dirs=allowed, require_suffix=WEIGHT_EXTS,
            )
        except ValueError:
            if task_dir is None:
                raise
            resolved = _task_relative_weight(value, task_dir, allowed)
        else:
            if task_dir is not None and not resolved.is_file():
                resolved = _task_relative_weight(value, task_dir, allowed)
    except ValueError as exc:
        msg = str(exc)
        if "路径为空" in msg:
            raise ValueError("请填写权重路径") from exc
        if ".." in msg:
            raise ValueError("权重路径不能包含 ..") from exc
        if "只支持" in msg:
            raise ValueError("只支持 .safetensors、.pt、.pth、.bin 或 .ckpt 权重文件") from exc
        raise ValueError("权重文件只允许从训练输出目录或全局输出目录读取") from exc
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError("权重文件不存在")
    if not os.access(resolved, os.R_OK):
        raise ValueError("权重文件不可读取")
    return resolved


def _normalize_user_path_value(value: str) -> str:
    return path_safety.normalize_user_path_value(value)


def _analysis_source_tasks(training_service: Any | None, *, include_archived: bool) -> list[dict[str, Any]]:
    global _LAST_HISTORY_ERROR
    _LAST_HISTORY_ERROR = None
    if training_service is None:
        return []
    tasks: list[dict[str, Any]] = []
    current_output_dir = str(getattr(training_service, "current_output_dir", "") or "").strip()
    if current_output_dir and getattr(training_service, "current_job", "training") == "training":
        tasks.append(
            {
                "id": str(getattr(training_service, "current_task_id", "") or "current"),
                "job": "training",
                "name": "当前训练",
                "output_dir": current_output_dir,
                "variant": str(getattr(training_service, "current_variant", "") or ""),
                "state": str(getattr(training_service, "status", "") or ""),
            }
        )
    try:
        history = training_service.list_history_tasks(include_archived=include_archived, limit=0)
    except Exception as exc:
        history = []
        _LAST_HISTORY_ERROR = str(exc)
    for item in history or []:
        if not isinstance(item, dict) or item.get("job") != "training":
            continue
        if not str(item.get("output_dir") or "").strip():
            continue
        tasks.append(item)
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in tasks:
        if not _task_output_dir(item):
            continue
        key = str(item.get("id") or item.get("output_dir") or "")
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _source_task_meta(task: dict[str, Any] | None) -> dict[str, Any]:
    task = task or {}
    return {
        "id": str(task.get("id") or ""),
        "label": str(task.get("name") or task.get("history_run_label") or task.get("variant") or task.get("id") or "训练任务"),
        "state": str(task.get("state") or ""),
        "started_at": task.get("started_at"),
        "started_at_text": str(task.get("started_at_text") or ""),
        "output_dir": str(task.get("output_dir") or ""),
    }


def _analysis_weight_meta(item: Mapping[str, Any], task: dict[str, Any] | None = None) -> dict[str, Any]:
    source = _source_task_meta(task) if task else item.get("source_task") or {}
    return {
        "task_id": str(source.get("id") or ""),
        **({"source_task": source} if source else {}),
        "file": item.get("file", ""),
        "abs_path": item.get("abs_path", ""),
        "name": item.get("name", ""),
        "kind": item.get("kind", ""),
        "scope": item.get("scope", ""),
        "scope_label": item.get("scope_label") or source.get("label", ""),
        "epoch": item.get("epoch"),
        "steps": item.get("steps"),
        "mtime": item.get("mtime"),
        "mtime_text": item.get("mtime_text", ""),
        "size_bytes": item.get("size_bytes", 0),
        "output_name": item.get("output_name", ""),
    }


def _task_output_dir(task: Mapping[str, Any]) -> Path | None:
    value = str(task.get("output_dir") or "").strip()
    if task.get("job", "training") != "training" or not value or path_safety.contains_parent_ref(value):
        return None
    try:
        directory = path_safety.resolve_display_path(value, root=_root())
        if directory and directory != directory.parent and directory != _root().resolve():
            return directory
    except (ValueError, OSError):
        return None
    return None


def _allowed_weight_dirs(task: dict[str, Any] | None = None, *, training_service: Any = None) -> list[Path]:
    try:
        settings = preview_service.get_preview_settings()
    except Exception as exc:
        raise RuntimeError(f"读取预览设置失败，无法校验权重路径: {exc}") from exc
    allowed = path_safety.allowed_weight_dirs(
        root=_root(),
        output_root=settings_service.resolve_output_root(),
        training_dirs=path_safety.training_dirs_from_preview_settings(settings),
    )
    tasks = [task] if task else _analysis_source_tasks(training_service, include_archived=True)
    return path_safety.unique_resolved_dirs([*allowed, *(_task_output_dir(item) for item in tasks)])


def _is_under_allowed_weight_dir(path: Path, *, task: dict[str, Any] | None = None) -> bool:
    return path_safety.is_under_allowed_dirs(path, _allowed_weight_dirs(task))


def _resolve_display_path(value: str) -> Path:
    resolved = path_safety.resolve_display_path(value, root=_root())
    if resolved is None:
        raise ValueError("路径不能为空")
    return resolved


def _display_path(path: Path) -> str:
    return path_safety.display_path(path, root=_root())

