"""Helpers for turning config values into plain Python containers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSY_STRINGS = frozenset({"0", "false", "no", "off"})
_DISABLED_STRINGS = _FALSY_STRINGS | frozenset({"", "none"})
FP8_BASE_RECIPES = {"w8a8_fp8": "rowwise", "w8a8_mxfp8": "mxfp8_2d"}
JETFIRE_DX_CACHE_DEFAULTS = {
    "jetfire_dx_transpose_cache": True,
    "jetfire_dx_transpose_cache_max_mib": 384,
}


def normalize_jetfire_dx_cache_option(key: str, value: Any) -> bool | int:
    """Validate typed values before TOML coercion or process-wide CUDA settings."""
    if key == "jetfire_dx_transpose_cache":
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be a boolean, got {value!r}")
    elif key == "jetfire_dx_transpose_cache_max_mib":
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 4096:
            raise ValueError(f"{key} must be an integer in 0..4096, got {value!r}")
        return int(value)
    else:
        raise ValueError(f"Unknown Jetfire dX cache option: {key!r}")
    return value


def resolve_jetfire_dx_cache(args: Any) -> tuple[bool, int]:
    """Read the same validated settings for bootstrap and checkpoint metadata."""
    values = {
        key: normalize_jetfire_dx_cache_option(key, getattr(args, key, default))
        for key, default in JETFIRE_DX_CACHE_DEFAULTS.items()
    }
    return values["jetfire_dx_transpose_cache"], values["jetfire_dx_transpose_cache_max_mib"]


def parse_bool(
    value: Any,
    default: bool = False,
    *,
    strict: bool = False,
    field: str = "value",
) -> bool:
    """Canonical boolean coercion across CLI kwargs, TOML, and WebUI patches."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value in (0, 1):
            return bool(value)
        if strict:
            raise ValueError(f"{field} must be a boolean, got {value!r}")
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _TRUTHY_STRINGS:
            return True
        if normalized in _FALSY_STRINGS:
            return False
        if not strict and normalized in {"", "none"}:
            return default
        if strict:
            raise ValueError(f"{field} must be a boolean, got {value!r}")
        return False
    if strict:
        raise ValueError(f"{field} must be a boolean, got {value!r}")
    return bool(value)


def is_flag_enabled(value: Any) -> bool:
    """Fail-closed non-disabled predicate (treats non-empty enum strings as active)."""
    if value is None or value is False:
        return False
    if isinstance(value, (int, float)) and value == 0:
        return False
    return str(value).strip().lower() not in _DISABLED_STRINGS


def normalize_block_int8_alias(value: str) -> str:
    """Map Block INT8 input spellings to the persisted Jetfire recipe only."""
    if value.strip().lower() in {"blockint8", "block_int8", "jetfire", "w8a8_jetfire"}:
        return "w8a8_jetfire"
    return value


def normalize_base_compute(value: Any) -> str:
    """Canonical frozen DiT compute mode, independent of mixed precision."""
    text = normalize_block_int8_alias(str(value or "bf16").strip().lower())
    aliases = {
        "bf16": "bf16",
        "fp16": "bf16",
        "none": "bf16",
        "off": "bf16",
        "w8a16": "w8a16_convrot",
        "w8a16_convrot": "w8a16_convrot",
        "w8a8": "w8a8_convrot",
        "w8a8_convrot": "w8a8_convrot",
        "nf4": "nf4",
        "w8a8_jetfire": "w8a8_jetfire",
        "w8a8_fp8": "w8a8_fp8",
        "fp8": "w8a8_fp8",
        "w8a8_mxfp8": "w8a8_mxfp8",
        "mxfp8": "w8a8_mxfp8",
    }
    if text not in aliases:
        raise ValueError(
            f"unknown base_compute={value!r}; expected bf16 | "
            "w8a16_convrot | w8a8_convrot | nf4 | w8a8_jetfire (blockint8, block_int8, jetfire) | "
            "w8a8_fp8 (fp8) | w8a8_mxfp8 (mxfp8)"
        )
    return aliases[text]


def requires_post_apply_packing(value: Any) -> bool:
    """Whether the frozen base must stay on CPU until adapters are applied."""
    mode = normalize_base_compute(value)
    return mode == "w8a8_jetfire" or mode in FP8_BASE_RECIPES


def to_plain_config(value: Any) -> Any:
    """Recursively convert config mapping/list containers to pickle-safe types."""
    if isinstance(value, Mapping):
        return {key: to_plain_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_plain_config(item) for item in value]
    if isinstance(value, tuple):
        return tuple(to_plain_config(item) for item in value)
    return value
