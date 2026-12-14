"""Bounded, process-local cache for JSON results, never tensors or uploads."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

from web.services.weight_analysis.context import get
from web.services.weight_analysis.spectral import validate_mode

SCHEMA_VERSION = 2


@lru_cache(maxsize=32)
def _cached_json(path: str, size_bytes: int, mtime_ns: int, root_key: str, schema_version: int, mode: str) -> str:
    from web.services.weight_analysis.inspect import _inspect_file

    del root_key
    return json.dumps(_inspect_file(Path(path), mode), ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def inspect_cached(path: Path, mode: str = "basic") -> dict[str, Any]:
    validate_mode(mode)
    stat = path.stat()
    root_key = str(get("ROOT"))
    return json.loads(_cached_json(str(path), stat.st_size, stat.st_mtime_ns, root_key, SCHEMA_VERSION, mode))
