"""Read-only, bounded browsing and locating of server model files and directories."""

from __future__ import annotations

from collections import deque
import logging
import os
from pathlib import Path, PureWindowsPath
from typing import Any

from library.env import anima_home
from web.services.model_config_service import ModelConfigFileError, get_model_configs

logger = logging.getLogger(__name__)

MODEL_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf"})
MODEL_PATH_KEYS = ("pretrained_model_name_or_path", "qwen3", "vae")
MAX_DIRECTORY_ENTRIES = 5000
MAX_LOCATE_DEPTH = 4
MAX_LOCATE_DIRS = 400
MAX_LOCATE_ENTRIES = 20000
MAX_LOCATE_MATCHES = 20
SKIP_LOCATE_DIRS = frozenset({"node_modules", "__pycache__"})


def _strip_wrapping_quotes(value: str) -> str:
    cleaned = value.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
        return cleaned[1:-1].strip()
    return cleaned


def _resolve_path(value: str, *, follow_symlinks: bool = True) -> Path:
    cleaned = _strip_wrapping_quotes(value)
    if not cleaned:
        raise ValueError("模型目录路径不能为空")
    expanded = os.path.expandvars(os.path.expanduser(cleaned))
    path = Path(expanded)
    if ".." in path.parts or ".." in PureWindowsPath(expanded).parts:
        raise ValueError("模型目录路径不能包含 ..")
    if not path.is_absolute():
        path = anima_home() / path
    return path.resolve() if follow_symlinks else path.absolute()


def _is_windows_drive_root(value: str) -> bool:
    win = PureWindowsPath(_strip_wrapping_quotes(value))
    return bool(win.drive) and len(win.parts) == 1


def _model_roots() -> list[Path]:
    # Collect configured model directories as quick-jump shortcuts.
    try:
        items = get_model_configs()["items"]
    except ValueError as exc:
        raise ModelConfigFileError(str(exc)) from exc
    roots: list[Path] = []
    default = _resolve_path(str(anima_home() / "models"))
    candidates = [default]
    for item in items:
        for key in MODEL_PATH_KEYS:
            value = str(item.get(key) or "").strip()
            if not value or _is_windows_drive_root(value):
                continue
            try:
                path = _resolve_path(value)
                candidates.append(path if path.is_dir() else path.parent)
            except (ValueError, OSError, RuntimeError):
                continue
    for path in candidates:
        if path == Path(path.anchor) or path in roots:
            continue
        roots.append(path)
    return roots


def _scan_entries(directory: Path) -> tuple[list[dict[str, Any]], bool]:
    entries: list[dict[str, Any]] = []
    truncated = False
    try:
        scanner = os.scandir(directory)
    except PermissionError as exc:
        raise PermissionError("没有权限读取该目录") from exc
    with scanner as children:
        for index, child in enumerate(children):
            if index >= MAX_DIRECTORY_ENTRIES:
                truncated = True
                break
            if child.name.startswith("."):
                continue
            try:
                path = Path(child.path).resolve()
                if path.is_dir():
                    entries.append({"name": child.name, "path": str(path), "kind": "directory"})
                elif (
                    Path(child.name).suffix.lower() in MODEL_SUFFIXES
                    and path.suffix.lower() in MODEL_SUFFIXES
                    and path.is_file()
                ):
                    entries.append({
                        "name": child.name,
                        "path": str(path),
                        "kind": "file",
                        "size_bytes": path.stat().st_size,
                    })
            except (OSError, RuntimeError):
                continue
    entries.sort(key=lambda entry: (entry["kind"] != "directory", entry["name"].casefold(), entry["name"]))
    return entries, truncated


def list_model_files(
    directory: str | None = None, *, offset: int = 0, limit: int = 100,
) -> dict[str, Any]:
    """List directories and model weights without reading or loading weights."""
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset 必须是非负整数")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
        raise ValueError("limit 必须是 1..200 的整数")
    roots = _model_roots()
    selected_file: str | None = None
    if directory is None:
        path = next((root for root in roots if root.is_dir()), None)
        if path is None:
            home_dir = _resolve_path(str(anima_home()))
            if home_dir.is_dir():
                path = home_dir
    else:
        if not isinstance(directory, str) or not directory.strip():
            raise ValueError("directory 必须是非空目录路径")
        path = _resolve_path(directory)
        if not path.exists():
            raise FileNotFoundError("模型目录不存在")
        if path.is_file():
            selected_file = str(path)
            path = path.parent
        elif not path.is_dir():
            raise NotADirectoryError("不是有效的目录")
    entries, truncated = [], False
    if path is not None:
        if directory is not None or path.exists():
            if not path.is_dir():
                raise FileNotFoundError("模型目录不存在")
            entries, truncated = _scan_entries(path)
    end = min(offset + limit, len(entries))
    parent = path.parent if path is not None and path.parent != path else None
    return {
        "ok": True,
        "roots": [{"name": root.name, "path": str(root)} for root in roots],
        "directory": str(path) if path is not None else "",
        "parent": str(parent) if parent is not None else None,
        "selected_file": selected_file,
        "entries": entries[offset:end],
        "offset": offset,
        "next_offset": end if end < len(entries) else None,
        "total": len(entries),
        "truncated": truncated,
    }


def _is_broad_top_dir(path: Path) -> bool:
    if path == Path(path.anchor):
        return True
    broad_dirs = {Path("/mnt"), Path("/media"), Path("/home")}
    try:
        broad_dirs.add(Path.home().resolve())
    except (OSError, RuntimeError):
        pass
    return path in broad_dirs


def _collect_locate_roots(hint_dir: str | None) -> list[Path]:
    candidates: list[Path] = []
    if isinstance(hint_dir, str) and hint_dir.strip():
        try:
            hint_path = _resolve_path(hint_dir)
            if hint_path.is_file():
                hint_path = hint_path.parent
            if hint_path.is_dir():
                candidates.append(hint_path)
                if hint_path.parent != hint_path and not _is_broad_top_dir(hint_path.parent) and hint_path.parent.is_dir():
                    candidates.append(hint_path.parent)
        except (ValueError, OSError, RuntimeError) as exc:
            logger.debug("Skipping invalid model directory hint (%s)", type(exc).__name__)
    for root in _model_roots():
        if root.is_dir():
            candidates.append(root)
        if root.parent != root and not _is_broad_top_dir(root.parent) and root.parent.is_dir():
            candidates.append(root.parent)
    for fallback in (anima_home() / "models", anima_home()):
        try:
            resolved = fallback.resolve()
            if resolved.is_dir() and not _is_broad_top_dir(resolved):
                candidates.append(resolved)
        except (OSError, RuntimeError):
            continue
    roots: list[Path] = []
    for path in candidates:
        if path not in roots:
            roots.append(path)
    return roots


def locate_model_file(
    filename: str, *, size_bytes: int | None = None, hint_dir: str | None = None,
) -> dict[str, Any]:
    """Locate matching model files across configured/adjacent directories without reading file contents."""
    if not isinstance(filename, str):
        raise ValueError("filename 必须是字符串")
    name = filename.strip()
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError("filename 必须是纯文件名，不能包含路径分隔符")
    if size_bytes is not None:
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
            raise ValueError("size_bytes 必须是非负整数")

    search_roots = _collect_locate_roots(hint_dir)
    queue: deque[tuple[Path, int]] = deque()
    visited_inodes: set[tuple[int, int]] = set()
    for root in search_roots:
        try:
            st = root.stat()
        except OSError:
            continue
        key = (st.st_dev, st.st_ino)
        if key not in visited_inodes:
            visited_inodes.add(key)
            queue.append((root, 0))

    matches: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    dirs_scanned = 0
    entries_scanned = 0
    truncated = False

    while queue and not truncated:
        current_dir, depth = queue.popleft()
        dirs_scanned += 1
        if dirs_scanned > MAX_LOCATE_DIRS:
            truncated = True
            break
        try:
            scanner = os.scandir(current_dir)
        except OSError:
            continue
        with scanner as children:
            for child in children:
                entries_scanned += 1
                if entries_scanned > MAX_LOCATE_ENTRIES:
                    truncated = True
                    break
                if child.name.startswith("."):
                    continue
                if child.name == name:
                    try:
                        resolved = Path(child.path).resolve()
                        if resolved.is_file():
                            file_size = resolved.stat().st_size
                            path_str = str(resolved)
                            if path_str not in seen_paths:
                                seen_paths.add(path_str)
                                matches.append({
                                    "path": path_str,
                                    "size_bytes": file_size,
                                    "exact_size": size_bytes is not None and file_size == size_bytes,
                                })
                                if len(matches) >= MAX_LOCATE_MATCHES:
                                    truncated = True
                                    break
                    except (OSError, RuntimeError):
                        continue
                elif depth < MAX_LOCATE_DEPTH and child.name not in SKIP_LOCATE_DIRS:
                    try:
                        if child.is_dir(follow_symlinks=True):
                            resolved_dir = Path(child.path).resolve()
                            st = resolved_dir.stat()
                            key = (st.st_dev, st.st_ino)
                            if key not in visited_inodes:
                                visited_inodes.add(key)
                                queue.append((resolved_dir, depth + 1))
                    except (OSError, RuntimeError):
                        continue

    if size_bytes is not None:
        exact_matches = [item for item in matches if item["exact_size"]]
        if exact_matches:
            matches = exact_matches

    return {
        "ok": True,
        "matches": matches,
        "searched_roots": [str(root) for root in search_roots],
        "truncated": truncated,
    }
