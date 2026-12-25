"""Fast image dimension probing for WebUI preview/dataset listings.

Reads width/height lazily with Pillow for common raster formats and falls back
to ``imagesize`` for less common formats. Results are cached by file metadata,
so WebUI listings do not reopen unchanged files on every page request.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import imagesize
from PIL import Image

logger = logging.getLogger(__name__)


def probe_image_size(path: Path) -> tuple[int | None, int | None]:
    """Return ``(width, height)`` for ``path``, or ``(None, None)`` on failure.

    Both parsers are defensive because one broken file must not abort a listing.
    """
    try:
        stat = path.stat()
    except OSError:
        return None, None
    return _probe_image_size_cached(str(path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=2048)
def _probe_image_size_cached(path: str, _mtime_ns: int, _size: int) -> tuple[int | None, int | None]:
    image_path = Path(path)
    pil_first = image_path.suffix.lower() in {
        ".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp",
    }
    if pil_first:
        dimensions = _pil_image_size(image_path)
        if dimensions[0] is not None:
            return dimensions

    try:
        width, height = imagesize.get(image_path)
    except (OSError, EOFError, ValueError) as exc:
        logger.debug("Image header size probe failed (%s)", type(exc).__name__)
        width, height = -1, -1

    if width and width > 0 and height and height > 0:
        return int(width), int(height)

    return (None, None) if pil_first else _pil_image_size(image_path)


def _pil_image_size(path: Path) -> tuple[int | None, int | None]:
    try:
        with Image.open(path) as img:
            width, height = img.size
    except (OSError, EOFError, ValueError, Image.DecompressionBombError) as exc:
        logger.debug("Pillow image size probe failed (%s)", type(exc).__name__)
        return None, None
    if width and width > 0 and height and height > 0:
        return int(width), int(height)
    return None, None
