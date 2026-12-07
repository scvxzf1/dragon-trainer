"""Bounded in-memory + project-local disk thumbnails for dataset preview and mask lists."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

DATASET_PREVIEW_THUMBNAIL_SIZE = (640, 480)
DATASET_PREVIEW_THUMBNAIL_CACHE_ITEMS = 1024
_THUMB_MIN_DIM = 48
_THUMB_MAX_DIM = 1280


@dataclass(frozen=True)
class DatasetPreviewThumbnail:
    content: bytes
    content_type: str
    etag: str


def parse_thumbnail_size(
    raw_width: str | None,
    raw_height: str | None,
    default: tuple[int, int] = DATASET_PREVIEW_THUMBNAIL_SIZE,
) -> tuple[int, int]:
    def _clamp(raw: str | None, fallback: int) -> int:
        if raw is None or raw == "":
            return fallback
        try:
            parsed = int(raw)
        except ValueError:
            return fallback
        return max(_THUMB_MIN_DIM, min(_THUMB_MAX_DIM, parsed))

    return (_clamp(raw_width, default[0]), _clamp(raw_height, default[1]))


def webui_cache_root() -> Path:
    override = os.environ.get("DRAGON_WEBUI_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    from web.services import config_service

    return Path(config_service.ROOT) / ".cache"


def _disk_cache_dir() -> Path:
    return webui_cache_root() / "webui-thumbs-v1"


def _thumb_digest(path: str, mtime_ns: int, size_bytes: int, width: int, height: int) -> str:
    fingerprint = f"{path}\0{mtime_ns}\0{size_bytes}\0{width}x{height}".encode()
    return sha256(fingerprint).hexdigest()[:32]


def render_dataset_preview_thumbnail(
    path: Path, *, size: tuple[int, int] = DATASET_PREVIEW_THUMBNAIL_SIZE,
) -> DatasetPreviewThumbnail:
    resolved = path.resolve()
    stat = resolved.stat()
    width, height = size
    resolved_str = str(resolved)
    content, content_type = _render_thumbnail_cached(
        resolved_str,
        stat.st_mtime_ns,
        stat.st_size,
        width,
        height,
    )
    digest = _thumb_digest(resolved_str, stat.st_mtime_ns, stat.st_size, width, height)
    return DatasetPreviewThumbnail(
        content=content,
        content_type=content_type,
        etag=f'"{digest[:24]}"',
    )


def _read_disk_cached_thumb(digest: str) -> tuple[bytes, str] | None:
    cache_dir = _disk_cache_dir()
    for ext, mime in ((".webp", "image/webp"), (".png", "image/png")):
        candidate = cache_dir / f"{digest}{ext}"
        try:
            if candidate.is_file():
                data = candidate.read_bytes()
                if data:
                    return data, mime
        except OSError:
            continue
    return None


def _write_disk_cached_thumb(digest: str, content: bytes, content_type: str) -> None:
    ext = ".webp" if content_type == "image/webp" else ".png"
    cache_dir = _disk_cache_dir()
    tmp_name: str | None = None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=".th-", suffix=ext, delete=False) as tmp:
            tmp_name = tmp.name
            tmp.write(content)
        os.replace(tmp_name, cache_dir / f"{digest}{ext}")
        tmp_name = None
    except OSError:
        if tmp_name is not None:
            Path(tmp_name).unlink(missing_ok=True)


@lru_cache(maxsize=DATASET_PREVIEW_THUMBNAIL_CACHE_ITEMS)
def _render_thumbnail_cached(
    path: str,
    mtime_ns: int,
    size_bytes: int,
    width: int,
    height: int,
) -> tuple[bytes, str]:
    digest = _thumb_digest(path, mtime_ns, size_bytes, width, height)
    disk_hit = _read_disk_cached_thumb(digest)
    if disk_hit is not None:
        return disk_hit

    try:
        with Image.open(path) as source:
            source.draft("RGB", (width * 2, height * 2))
            image = ImageOps.exif_transpose(source)
            resample = (
                Image.Resampling.BILINEAR
                if max(width, height) <= 160
                else Image.Resampling.HAMMING
            )
            image.thumbnail((width, height), resample)
            if image.mode not in {"RGB", "RGBA"}:
                image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
            output = BytesIO()
            try:
                image.save(output, format="WEBP", quality=80, method=1)
                result = (output.getvalue(), "image/webp")
            except OSError:
                output = BytesIO()
                image.save(output, format="PNG", compress_level=1)
                result = (output.getvalue(), "image/png")
    except (Image.DecompressionBombError, OSError) as exc:
        raise ValueError("无法生成数据集预览缩略图") from exc

    _write_disk_cached_thumb(digest, result[0], result[1])
    return result
