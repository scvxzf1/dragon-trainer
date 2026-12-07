"""Dataset-scoped manual masks; never accept a client-provided output path."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import RLock
from urllib.parse import quote

import tomlkit
from PIL import Image

from library.models.family_registry import normalize_registered_family
from web.services.config import dataset_presets_api as presets
from web.services.config.common import _bool_value
from web.services.config.dataset_media import _dataset_preview_empty_message, _list_dataset_image_files
from web.services.config.dataset_rows import _normalize_path_pattern
from web.services.config.mask_editor_geometry import check_size, inspect_image_geometry, prepare_image
from web.services.config.revisioned_text import RevisionConflictError, text_revision

_LOCK = RLock()
MAX_PNG_BYTES = 24 * 1024 * 1024
_PREPARED_BASE_CACHE_ITEMS = 64


class MaskConflict(ValueError):
    pass


@dataclass(frozen=True)
class MaskMediaResponse:
    path: Path | None
    content: bytes
    content_type: str
    etag: str


@dataclass(frozen=True)
class _TargetMeta:
    preset: dict
    row: dict
    root: Path
    source_path: Path
    active_path: Path
    target: Path
    settings: dict
    model_family: str
    canvas_size: tuple[int, int]
    mask_bytes: bytes
    revision: str
    actual: bool
    has_alpha: bool
    has_exif_orientation: bool
    stamp_mtime_ns: int
    stamp_size: int


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


@contextmanager
def _write_lock(file: str):
    # Serialize compare-and-replace across local WebUI processes as well as threads.
    key = _digest(str(presets._safe_resolve(file)).encode())
    with _LOCK, (Path(tempfile.gettempdir()) / f"anima-mask-{key}.lock").open("a") as lock:
        if os.name == "nt":
            import msvcrt
            lock.write("0")
            lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


def _context(file: str, index: int, *, light: bool = False):
    preset = presets.load_dataset_preset_light(file) if light else presets.load_dataset_preset(file)
    rows = preset["datasets"]
    if index < 0 or index >= len(rows):
        raise ValueError("数据集序号不在范围内")
    row = rows[index]
    source = presets._resolve_project_path(row["source_dir"])
    training = presets._resolve_project_path(row["image_dir"])
    configured = str(row.get("mask_dir") or "")
    if row["mask_mode"] == "auto" and not configured:
        from library.datasets.mask_mode import LEGACY_AUTO_MASK_DIRS
        configured = next(
            (value for value in LEGACY_AUTO_MASK_DIRS if presets._resolve_project_path(value).is_dir()),
            "",
        )
    if ".." in Path(configured).parts:
        raise ValueError("蒙版目录不能包含 ..")
    key = _digest(f"{preset['file']}:{source}".encode())[:12]
    root = presets._resolve_project_path(configured) if configured else (
        training.parent / f"{training.name}_masks" / key
    )
    root = root.resolve()
    if root.is_relative_to(source) or root.is_relative_to(training):
        raise ValueError("蒙版目录不能位于原图或训练图目录内，请在数据集设置中使用独立目录")
    return preset, row, source, training, root


def _contained(root: Path, relative: Path) -> Path:
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("蒙版路径不合法")
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("蒙版路径越界")
    # Do not overwrite an alias, even when its destination remains inside root.
    if any(p.is_symlink() for p in [path, *path.parents] if p != root and p.is_relative_to(root)):
        raise ValueError("蒙版路径不能包含符号链接")
    return path


def _ensure_unique_stem(path: Path) -> None:
    stem = path.stem
    stem_dot = f"{stem}."
    exts = presets.DATASET_IMAGE_EXTS
    matches = 0
    with os.scandir(path.parent) as it:
        for entry in it:
            name = entry.name
            if not name.startswith(stem_dot):
                continue
            dot = name.rfind(".")
            if dot != len(stem) or name[dot:].lower() not in exts:
                continue
            matches += 1
            if matches > 1:
                raise ValueError("同一目录存在同名不同格式图片，请先消除重名再编辑蒙版")


def _inspect_target(file: str, index: int, image_file: str, model_family: str, *,
                    light: bool = False, read_mask_bytes: bool = True) -> _TargetMeta:
    model_family = normalize_registered_family(model_family, source="蒙版编辑 model_family", allow_aliases=True)
    preset, row, source, training, root = _context(file, index, light=light)
    path = presets.resolve_preview_image_in_root(source, image_file)
    _ensure_unique_stem(path)
    relative = path.relative_to(source)
    target = _contained(root, relative.with_name(f"{relative.stem}_mask.png"))
    flat = _contained(root, Path(target.name))
    existing = target if target.is_file() else flat if flat.is_file() else None
    train_path = _contained(training, relative.with_suffix(".png"))
    if source == training:
        train_path = path
    elif not train_path.is_file():
        train_path = _contained(training, relative)
    actual = train_path.is_file()
    active_path = train_path if actual else path
    settings = row.get("settings") or preset["defaults"]
    canvas_size, has_alpha, has_exif_orientation = inspect_image_geometry(
        active_path, project=not actual, settings=settings, model_family=model_family,
    )
    stamp = active_path.stat()
    if existing and existing.stat().st_size > MAX_PNG_BYTES:
        raise ValueError("现有蒙版文件过大")
    mask_bytes = existing.read_bytes() if read_mask_bytes and existing else b""
    if mask_bytes:
        with Image.open(BytesIO(mask_bytes)) as source_mask:
            check_size(source_mask.size)
    revision = _digest(
        preset["content"].encode()
        + str((model_family, stamp.st_mtime_ns, stamp.st_size, canvas_size, str(existing))).encode()
        + mask_bytes
    ) if read_mask_bytes else ""
    return _TargetMeta(
        preset=preset,
        row=row,
        root=root,
        source_path=path,
        active_path=active_path,
        target=target,
        settings=settings, model_family=model_family,
        canvas_size=canvas_size,
        mask_bytes=mask_bytes,
        revision=revision,
        actual=actual,
        has_alpha=has_alpha,
        has_exif_orientation=has_exif_orientation,
        stamp_mtime_ns=stamp.st_mtime_ns,
        stamp_size=stamp.st_size,
    )


def _target(file: str, index: int, image_file: str, model_family: str):
    meta = _inspect_target(file, index, image_file, model_family)
    prepared = prepare_image(meta.active_path, project=not meta.actual, settings=meta.settings, model_family=meta.model_family)
    return (
        meta.preset,
        meta.row,
        meta.root,
        meta.target,
        prepared,
        meta.mask_bytes,
        meta.revision,
        meta.actual,
    )


def _png_data(image: Image.Image, *, compress_level: int = 6) -> bytes:
    output = BytesIO()
    image.info.clear()
    image.save(output, format="PNG", compress_level=compress_level)
    return output.getvalue()


def _data_url(image: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_data(image)).decode("ascii")


@lru_cache(maxsize=_PREPARED_BASE_CACHE_ITEMS)
def _render_prepared_base_cached(
    active_path: str,
    _mtime_ns: int,
    _size: int,
    project: bool,
    settings_json: str,
    model_family: str,
) -> tuple[bytes, str]:
    settings = json.loads(settings_json)
    prepared = prepare_image(Path(active_path), project=project, settings=settings, model_family=model_family).convert("RGB")
    output = BytesIO()
    try:
        prepared.save(output, format="WEBP", quality=92, method=1)
        return output.getvalue(), "image/webp"
    except OSError:
        output = BytesIO()
        prepared.save(output, format="PNG", compress_level=1)
        return output.getvalue(), "image/png"


def list_masks(file: str, index: int, offset: int = 0) -> dict:
    preset, row, source, _training, root = _context(file, index)
    listing = _list_dataset_image_files(
        source,
        48,
        offset=offset,
        recursive=_bool_value(row.get("recursive"), True),
        path_pattern=_normalize_path_pattern(row.get("path_pattern")),
    )
    images = []
    for path in listing["items"]:
        path = path.resolve()
        if not path.is_relative_to(source) or not path.is_file():
            raise ValueError("图片不属于当前数据集路径")
        if path.suffix.lower() not in presets.DATASET_IMAGE_EXTS:
            raise ValueError("只允许读取数据集图片")
        relative = path.relative_to(source)
        target = _contained(root, relative.with_name(f"{relative.stem}_mask.png"))
        display = presets._display_path(path)
        encoded = f"?file={quote(preset['file'])}&dataset_index={index}&source=source&image={quote(display)}"
        stamp = path.stat()
        images.append({
            "file": display,
            "name": path.name,
            "url": f"/api/config/dataset-presets/image{encoded}",
            "thumbnail_url": (
                f"/api/config/dataset-presets/thumbnail{encoded}"
                f"&w=128&h=128&v={stamp.st_mtime_ns:x}-{stamp.st_size:x}"
            ),
            "has_mask": target.is_file() or _contained(root, Path(target.name)).is_file(),
        })
    return {
        "ok": True,
        "file": preset["file"],
        "dataset_index": index,
        "source": "source",
        "directory": presets._display_path(source),
        "directory_exists": source.is_dir(),
        "images": images,
        "count": len(images),
        **{key: listing[key] for key in ("total", "offset", "limit", "returned", "next_offset", "has_more_before", "has_more_after")},
        "message": "" if images else _dataset_preview_empty_message(source, "source"),
        "mask_dir": presets._display_path(root),
        "mask_mode": row["mask_mode"],
        "readonly": bool(preset["readonly"] or preset.get("meta", {}).get("locked")),
        "config_revision": _digest(preset["content"].encode()),
    }


def read_mask(file: str, index: int, image: str, model_family: str, *, binary: bool = False) -> dict:
    if binary:
        meta = _inspect_target(file, index, image, model_family)
        display_img = presets._display_path(meta.source_path)
        query = f"?file={quote(meta.preset['file'])}&dataset_index={index}&model_family={quote(meta.model_family)}&image={quote(display_img)}"
        w, h = meta.canvas_size
        base_stamp = f"{meta.model_family}-{meta.stamp_mtime_ns:x}-{meta.stamp_size:x}-{w}x{h}-{int(meta.actual)}"
        needs_mask_url = bool(meta.mask_bytes) or (meta.row["mask_mode"] == "embedded" and meta.has_alpha)
        mask_url = f"/api/config/dataset-masks/raw{query}&v={meta.revision[:24]}" if needs_mask_url else ""
        return {
            "ok": True,
            "revision": meta.revision,
            "width": w,
            "height": h,
            "image_url": f"/api/config/dataset-masks/base{query}&v={base_stamp}",
            "mask_url": mask_url,
            "has_mask": bool(meta.mask_bytes),
            "basis": "training" if meta.actual else "projected",
            "mask_dir": presets._display_path(meta.root),
            "mask_file": presets._display_path(meta.target),
            "readonly": bool(meta.preset["readonly"] or meta.preset.get("meta", {}).get("locked")),
        }

    preset, row, root, target, prepared, saved, revision, actual = _target(file, index, image, model_family)
    if saved:
        with Image.open(BytesIO(saved)) as source_mask:
            check_size(source_mask.size)
            mask = source_mask.convert("L").resize(prepared.size, Image.Resampling.NEAREST)
    elif row["mask_mode"] == "embedded":
        mask = prepared.getchannel("A")
    else:
        mask = Image.new("L", prepared.size, 255)
    return {
        "ok": True,
        "revision": revision,
        "width": prepared.width,
        "height": prepared.height,
        "image_url": _data_url(prepared.convert("RGB")),
        "mask_url": _data_url(mask),
        "has_mask": bool(saved),
        "basis": "training" if actual else "projected",
        "mask_dir": presets._display_path(root),
        "mask_file": presets._display_path(target),
        "readonly": bool(preset["readonly"] or preset.get("meta", {}).get("locked")),
    }


def read_mask_base_media(file: str, index: int, image: str, model_family: str) -> MaskMediaResponse:
    meta = _inspect_target(file, index, image, model_family, light=True, read_mask_bytes=False)
    w, h = meta.canvas_size
    etag_seed = f"{meta.model_family}\0{meta.active_path}\0{meta.stamp_mtime_ns}\0{meta.stamp_size}\0{w}x{h}\0{int(meta.actual)}".encode()
    etag = f'"{_digest(etag_seed)[:24]}"'
    if meta.actual and not meta.has_alpha and not meta.has_exif_orientation:
        return MaskMediaResponse(path=meta.active_path, content=b"", content_type="", etag=etag)

    settings_json = json.dumps(meta.settings, sort_keys=True, default=str)
    content, content_type = _render_prepared_base_cached(
        str(meta.active_path),
        meta.stamp_mtime_ns,
        meta.stamp_size,
        not meta.actual,
        settings_json,
        meta.model_family,
    )
    return MaskMediaResponse(path=None, content=content, content_type=content_type, etag=etag)


def read_mask_layer_media(file: str, index: int, image: str, model_family: str) -> MaskMediaResponse:
    meta = _inspect_target(file, index, image, model_family, light=True)
    etag = f'"{meta.revision[:24]}"'
    if meta.mask_bytes:
        with Image.open(BytesIO(meta.mask_bytes)) as source_mask:
            check_size(source_mask.size)
            if source_mask.format == "PNG" and source_mask.mode == "L" and source_mask.size == meta.canvas_size:
                return MaskMediaResponse(path=None, content=meta.mask_bytes, content_type="image/png", etag=etag)
            mask = source_mask.convert("L").resize(meta.canvas_size, Image.Resampling.NEAREST)
    elif meta.row["mask_mode"] == "embedded" and meta.has_alpha:
        prepared = prepare_image(meta.active_path, project=not meta.actual, settings=meta.settings, model_family=meta.model_family)
        mask = prepared.getchannel("A")
    else:
        mask = Image.new("L", meta.canvas_size, 255)
    return MaskMediaResponse(
        path=None,
        content=_png_data(mask, compress_level=1),
        content_type="image/png",
        etag=etag,
    )


def _check_writable(preset: dict) -> None:
    if preset["readonly"] or preset.get("meta", {}).get("locked"):
        raise PermissionError("此数据集已锁定或只读，请复制或解锁后编辑蒙版")


def _atomic_png(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".mask-", suffix=".tmp", delete=False) as tmp:
            name = tmp.name
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(name, path)
        name = None
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)


def save_mask(file: str, index: int, image: str, revision: str, png: bytes, model_family: str) -> dict:
    if len(png) > MAX_PNG_BYTES:
        raise ValueError("蒙版 PNG 过大")
    with _write_lock(file):
        meta = _inspect_target(file, index, image, model_family)
        _check_writable(meta.preset)
        if revision != meta.revision:
            raise MaskConflict("图片、蒙版或数据集配置已变化，请重新加载后编辑")
        with Image.open(BytesIO(png)) as uploaded:
            check_size(uploaded.size)
            if uploaded.format != "PNG" or uploaded.size != meta.canvas_size:
                raise ValueError("蒙版必须是与编辑画布尺寸一致的 PNG")
            if uploaded.mode not in {"1", "L", "RGB", "RGBA"}:
                raise ValueError("不支持的蒙版像素格式")
            mask = uploaded.convert("L")
            if uploaded.mode == "RGBA" and uploaded.getchannel("A").getextrema() != (255, 255):
                raise ValueError("请提交不透明的黑白蒙版")
            _atomic_png(meta.target, _png_data(mask))
        return {"ok": True, "message": "蒙版已保存", "revision": _inspect_target(file, index, image, model_family).revision}


def apply_masks(
    file: str,
    index: int,
    revision: str,
    target_indices: list[int] | None = None,
) -> dict:
    with _write_lock(file):
        preset, _row, _source, _training, root = _context(file, index)
        _check_writable(preset)
        if revision != _digest(preset["content"].encode()):
            raise MaskConflict("数据集配置已变化，请刷新后再应用")
        doc = tomlkit.parse(preset["content"])
        subsets = [subset for dataset in doc.get("datasets", []) for subset in dataset.get("subsets", [])]
        selected = [index] if target_indices is None else target_indices
        if not selected or any(type(item) is not int for item in selected):
            raise ValueError("至少选择一个有效子集")
        if len(set(selected)) != len(selected):
            raise ValueError("子集列表不能重复")
        if any(item < 0 or item >= len(subsets) for item in selected):
            raise ValueError("目标子集序号超出范围")
        for target_index in selected:
            subsets[target_index]["mask_mode"] = "external"
            subsets[target_index]["mask_dir"] = presets._display_path(root)
            subsets[target_index]["alpha_mask"] = True
        try:
            ok, message, _warnings = presets.save_raw_file(
                file,
                tomlkit.dumps(doc),
                overwrite=True,
                expected_revision=text_revision(preset["content"]),
            )
        except RevisionConflictError as exc:
            raise MaskConflict("数据集配置已变化，请刷新后再应用") from exc
        if not ok:
            raise ValueError(message)
        return {
            "ok": True,
            "message": f"已应用到 {len(selected)} 个子集，后续启动的训练生效",
            "indices": selected,
        }
