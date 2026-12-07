"""Dataset library covers with project-local caching and bounded concurrent scans."""

import base64
import json
import os
import tempfile
import time
from collections import OrderedDict
from concurrent.futures import Future
from hashlib import sha256
from pathlib import Path
from threading import BoundedSemaphore, Lock

from library.datasets.subsets import filter_paths_by_glob
from web.services.config.dataset_preview_thumbnail import render_dataset_preview_thumbnail, webui_cache_root

MAX_ENTRIES = 2000
MAX_DECODE_ATTEMPTS = 8
_CACHE_SECONDS = 300
_cache = OrderedDict()
_lock = Lock()
_inflight = {}
_scan_slots = BoundedSemaphore(4)


def clear_cover_cache() -> None:
    with _lock:
        _cache.clear()


def _stamp(path):
    try:
        stat = os.stat(path, follow_symlinks=False)
        return [stat.st_mtime_ns, stat.st_size, stat.st_ino]
    except (OSError, ValueError):
        return None


def _valid(record, signature):
    if not isinstance(record, dict) or record.get("v") != 1 or record.get("signature") != signature:
        return False
    image = record.get("image")
    if image is None:
        ts = record.get("ts")
        if not isinstance(ts, (int, float)) or not 0 <= time.time() - ts < _CACHE_SECONDS:
            return False
    elif not isinstance(image, str) or not image.startswith(("data:image/webp;base64,", "data:image/png;base64,")):
        return False
    deps = record.get("stamps")
    return (isinstance(record.get("reason"), str) and isinstance(deps, dict)
            and all(_stamp(path) == stamp for path, stamp in deps.items()))


def _read_record(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None


def _write_record(path, record):
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            json.dump(record, f, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError:
        pass  # A read-only or full cache must not prevent serving a cover.
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def dataset_cover(file: str) -> dict:
    from web.services.config.dataset_presets_api import (
        _load_dataset_preset_content_rows_defaults, _normalize_dataset_preset_path,
        _resolve_project_path, _safe_resolve,
    )

    normalized = _normalize_dataset_preset_path(file, must_exist=True)
    preset_path = _safe_resolve(normalized)
    if preset_path is None:
        raise ValueError("数据集预设路径不合法")
    # Covers only need subset rows. Loading editor metadata also enumerates file groups.
    _, rows, _, _ = _load_dataset_preset_content_rows_defaults(preset_path)
    inputs = []
    for row in rows:
        subset = {"recursive": row.get("recursive", True), "path_pattern": row.get("path_pattern") or "*"}
        for field in ("source_dir", "image_dir"):
            if row.get(field):
                subset[field] = str(_resolve_project_path(str(row[field])))
        inputs.append(subset)
    signature = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    key = sha256(os.fsencode(preset_path)).hexdigest()[:32]
    path = webui_cache_root() / "webui-covers-v1" / f"{key}.json"
    flight_key = (path, signature)
    with _lock:
        flight = _inflight.get(flight_key)
        owner = flight is None
        if owner:
            flight = _inflight[flight_key] = Future()
        memory = _cache.get(path)
    if not owner:
        return flight.result()
    try:
        record = memory[1] if memory and time.monotonic() - memory[0] < _CACHE_SECONDS else _read_record(path)
        if not _valid(record, signature):
            stamps = {}
            with _scan_slots:
                result = _detect(inputs, os.path.realpath, stamps)
            record = {**result, "v": 1, "signature": signature, "stamps": stamps, "ts": time.time()}
            _write_record(path, record)
        with _lock:
            _cache[path] = (time.monotonic(), record)
            _cache.move_to_end(path)
            while len(_cache) > 128:
                _cache.popitem(last=False)
        result = {"ok": True, "image": record["image"], "reason": record["reason"]}
        flight.set_result(result)
        return result
    except BaseException as exc:
        flight.set_exception(exc)
        raise
    finally:
        with _lock:
            _inflight.pop(flight_key)


def _detect(rows, resolve, stamps=None) -> dict:
    from web.services.config.dataset_media import DATASET_IMAGE_EXTS

    if stamps is None:
        stamps = {}
    remaining = MAX_ENTRIES
    attempts = 0
    reason = "未配置图片目录"
    seen = set()
    for row in rows:
        for field in ("source_dir", "image_dir"):
            raw = row.get(field)
            if not raw:
                continue
            root = Path(resolve(str(raw)))
            identity = (root, str(row.get("path_pattern", "*")), str(row.get("recursive", True)))
            if identity in seen:
                continue
            seen.add(identity)
            stamps[str(root)] = _stamp(root)
            if not root.is_dir():
                reason = "图片目录不存在或无法访问"
                continue
            pending = [root]
            while pending:
                directory = pending.pop()
                stamps[str(directory)] = _stamp(directory)
                try:
                    with os.scandir(directory) as entries:
                        for entry in entries:
                            remaining -= 1
                            if remaining < 0:
                                return _empty("检测达到扫描上限，未找到可用图像")
                            if entry.is_symlink():
                                continue
                            if entry.is_dir(follow_symlinks=False):
                                if row.get("recursive", True) not in (False, "false", "False", 0):
                                    pending.append(Path(resolve(entry.path)))
                                continue
                            if os.path.splitext(entry.name)[1].lower() not in DATASET_IMAGE_EXTS:
                                continue
                            path = Path(resolve(entry.path))
                            if not path.is_relative_to(root):
                                continue
                            pattern = str(row.get("path_pattern") or "*")
                            if pattern not in ("*", "**") and not filter_paths_by_glob([str(path)], str(root), pattern)[0]:
                                continue
                            stamps[str(path)] = _stamp(path)
                            attempts += 1
                            try:
                                thumb = render_dataset_preview_thumbnail(path, size=(96, 96))
                                encoded = base64.b64encode(thumb.content).decode("ascii")
                                return {"ok": True, "image": f"data:{thumb.content_type};base64,{encoded}", "reason": ""}
                            except (OSError, ValueError):
                                reason = "图片读取失败"
                            if attempts >= MAX_DECODE_ATTEMPTS:
                                return _empty("候选图片无法读取，已停止检测")
                except OSError:
                    reason = "图片目录读取失败"
            if reason == "未配置图片目录":
                reason = "未找到符合筛选条件的图像"
    return _empty(reason)


def _empty(reason: str) -> dict:
    return {"ok": True, "image": None, "reason": reason}
