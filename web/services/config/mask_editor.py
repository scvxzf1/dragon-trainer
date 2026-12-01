"""Dataset-scoped manual masks; never accept a client-provided output path."""

from __future__ import annotations

import base64
import hashlib
import os
import tempfile
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from threading import RLock
from urllib.parse import quote

import tomlkit
from PIL import Image

from web.services.config import dataset_presets_api as presets
from web.services.config.common import _bool_value
from web.services.config.dataset_media import _list_dataset_image_files, _dataset_preview_empty_message
from web.services.config.dataset_rows import _normalize_path_pattern
from web.services.config.mask_editor_geometry import check_size, prepare_image
from web.services.config.revisioned_text import RevisionConflictError, text_revision
from library.models.family_registry import normalize_registered_family

_LOCK = RLock()
MAX_PNG_BYTES = 24 * 1024 * 1024


class MaskConflict(ValueError):
    pass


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


def _context(file: str, index: int):
    preset = presets.load_dataset_preset(file)
    rows = preset["datasets"]
    if index < 0 or index >= len(rows):
        raise ValueError("数据集序号不在范围内")
    row = rows[index]
    source = presets._resolve_project_path(row["source_dir"])
    training = presets._resolve_project_path(row["image_dir"])
    configured = str(row.get("mask_dir") or "")
    if row["mask_mode"] == "auto" and not configured:
        from library.datasets.mask_mode import LEGACY_AUTO_MASK_DIRS
        configured = next((value for value in LEGACY_AUTO_MASK_DIRS
                           if presets._resolve_project_path(value).is_dir()), "")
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


def _target(file: str, index: int, image_file: str, model_family: str):
    model_family = normalize_registered_family(
        model_family, source="蒙版编辑 model_family", allow_aliases=True,
    )
    preset, row, source, training, root = _context(file, index)
    path = presets.resolve_dataset_preview_image(file, index, image_file, source="source")
    duplicates = [p for p in path.parent.iterdir()
                  if p.stem == path.stem and p.suffix.lower() in presets.DATASET_IMAGE_EXTS]
    if len(duplicates) > 1:
        raise ValueError("同一目录存在同名不同格式图片，请先消除重名再编辑蒙版")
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
    prepared = prepare_image(train_path if actual else path, project=not actual,
                             settings=row.get("settings") or preset["defaults"],
                             model_family=model_family)
    stamp = (train_path if actual else path).stat()
    if existing and existing.stat().st_size > MAX_PNG_BYTES:
        raise ValueError("现有蒙版文件过大")
    mask_bytes = existing.read_bytes() if existing else b""
    revision = _digest(preset["content"].encode() + str((stamp.st_mtime_ns, stamp.st_size,
                       prepared.size, str(existing))).encode() + mask_bytes)
    return preset, row, root, target, prepared, mask_bytes, revision, actual


def _png_data(image: Image.Image) -> bytes:
    output = BytesIO()
    image.info.clear()
    image.save(output, format="PNG")
    return output.getvalue()


def _data_url(image: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_data(image)).decode("ascii")


def list_masks(file: str, index: int, offset: int = 0) -> dict:
    preset, row, source, _training, root = _context(file, index)
    listing = _list_dataset_image_files(
        source, 48, offset=offset,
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
        encoded = (f"?file={quote(preset['file'])}&dataset_index={index}"
                   f"&source=source&image={quote(display)}")
        stamp = path.stat()
        images.append({
            "file": display,
            "name": path.name,
            "url": f"/api/config/dataset-presets/image{encoded}",
            "thumbnail_url": (f"/api/config/dataset-presets/thumbnail{encoded}"
                              f"&v={stamp.st_mtime_ns:x}-{stamp.st_size:x}"),
            "has_mask": target.is_file() or _contained(root, Path(target.name)).is_file(),
        })
    return {"ok": True, "file": preset["file"], "dataset_index": index,
            "source": "source", "directory": presets._display_path(source),
            "directory_exists": source.is_dir(),
            "images": images, "count": len(images),
            **{key: listing[key] for key in ("total", "offset", "limit", "returned", "next_offset",
                                               "has_more_before", "has_more_after")},
            "message": "" if images else _dataset_preview_empty_message(source, "source"),
            "mask_dir": presets._display_path(root), "mask_mode": row["mask_mode"],
            "readonly": bool(preset["readonly"] or preset.get("meta", {}).get("locked")),
            "config_revision": _digest(preset["content"].encode())}


def read_mask(file: str, index: int, image: str, model_family: str) -> dict:
    preset, row, root, target, prepared, saved, revision, actual = _target(
        file, index, image, model_family,
    )
    if saved:
        with Image.open(BytesIO(saved)) as source_mask:
            check_size(source_mask.size)
            mask = source_mask.convert("L").resize(prepared.size, Image.Resampling.NEAREST)
    elif row["mask_mode"] == "embedded":
        mask = prepared.getchannel("A")
    else:
        mask = Image.new("L", prepared.size, 255)
    return {"ok": True, "revision": revision, "width": prepared.width, "height": prepared.height,
            "image_url": _data_url(prepared.convert("RGB")), "mask_url": _data_url(mask),
            "has_mask": bool(saved), "basis": "training" if actual else "projected",
            "mask_dir": presets._display_path(root), "mask_file": presets._display_path(target),
            "readonly": bool(preset["readonly"] or preset.get("meta", {}).get("locked"))}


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


def save_mask(
    file: str, index: int, image: str, revision: str, png: bytes,
    model_family: str,
) -> dict:
    if len(png) > MAX_PNG_BYTES:
        raise ValueError("蒙版 PNG 过大")
    with _write_lock(file):
        preset, _row, _root, target, prepared, _saved, current, _actual = _target(
            file, index, image, model_family,
        )
        _check_writable(preset)
        if revision != current:
            raise MaskConflict("图片、蒙版或数据集配置已变化，请重新加载后编辑")
        with Image.open(BytesIO(png)) as uploaded:
            check_size(uploaded.size)
            if uploaded.format != "PNG" or uploaded.size != prepared.size:
                raise ValueError("蒙版必须是与编辑画布尺寸一致的 PNG")
            if uploaded.mode not in {"1", "L", "RGB", "RGBA"}:
                raise ValueError("不支持的蒙版像素格式")
            mask = uploaded.convert("L")
            if uploaded.mode == "RGBA" and uploaded.getchannel("A").getextrema() != (255, 255):
                raise ValueError("请提交不透明的黑白蒙版")
            _atomic_png(target, _png_data(mask))
        return {"ok": True, "message": "蒙版已保存", "revision": _target(
            file, index, image, model_family,
        )[6]}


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
