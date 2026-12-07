"""Small bounded caches for immutable pieces of history summaries.

Every cache key is tied to file stat signatures, so atomic metadata replacement
and metric/config edits naturally invalidate derived values.
"""
from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any, TypeVar

T = TypeVar("T")
_MAX_ENTRIES = 2048
_LOCK = Lock()
_CACHES: dict[str, OrderedDict[Any, Any]] = {
    name: OrderedDict() for name in ("meta", "chips", "metrics", "progress", "summary")
}


def file_stat_sig(path: Path) -> tuple[int, int, int] | None:
    try:
        stat = os.stat(path)
        return (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    except OSError:
        return None


def task_dir_file_sigs(task_dir: Path, *, meta_sig: tuple[int, int, int]) -> tuple[tuple[int, int, int] | None, ...]:
    return (meta_sig,) + tuple(file_stat_sig(task_dir / name) for name in
                 ( "config.snapshot.toml", "metrics.jsonl", "progress.jsonl", "logs.jsonl"))


def _copy(value: T) -> T:
    if isinstance(value, dict):
        cloned = dict(value)
        if isinstance(cloned.get("loss_preview"), list):
            cloned["loss_preview"] = list(cloned["loss_preview"])
        if isinstance(cloned.get("absolute_paths"), dict):
            cloned["absolute_paths"] = dict(cloned["absolute_paths"])
        return cloned  # type: ignore[return-value]
    return value


def _get(name: str, key: Any):
    with _LOCK:
        cache = _CACHES[name]
        value = cache.get(key)
        if value is None:
            return None
        cache.move_to_end(key)
        return _copy(value)


def _set(name: str, key: Any, value: Any) -> None:
    with _LOCK:
        cache = _CACHES[name]
        cache[key] = _copy(value)
        cache.move_to_end(key)
        while len(cache) > _MAX_ENTRIES:
            cache.popitem(last=False)


def clear_history_caches() -> None:
    with _LOCK:
        for cache in _CACHES.values():
            cache.clear()


def get_cached_meta_json(path: Path, sig): return _get("meta", (str(path), sig))
def set_cached_meta_json(path: Path, sig, value): _set("meta", (str(path), sig), value)
def get_cached_config_chips(key): return _get("chips", key)
def set_cached_config_chips(key, value): _set("chips", key, value)
def get_cached_metric_summary(key): return _get("metrics", key)
def set_cached_metric_summary(key, value): _set("metrics", key, value)
def get_cached_progress_metric_count(key): return _get("progress", key)
def set_cached_progress_metric_count(key, value): _set("progress", key, value)
def get_cached_history_summary(key): return _get("summary", key)
def set_cached_history_summary(key, value): _set("summary", key, value)
