"""Eager-first process-wide fusion configuration shared by DiT families."""

from __future__ import annotations

import logging
import os
from functools import cache

import torch

from library.runtime.device_backend import is_rocm_backend

DIT_TRITON_FUSION_CHOICES = ("off", "auto", "all", "norm", "act", "rope", "pack")
_SINGLE_TOKENS = {
    "0": "off", "false": "off", "off": "off",
    "1": "auto", "on": "auto", "true": "auto", "auto": "auto",
    "all": "all", "norm": "norm", "act": "act", "rope": "rope", "pack": "pack",
}
_SUBSET_ORDER = ("norm", "act", "rope", "pack")
_RUNTIME_FUSION_MODE: str | None = None
logger = logging.getLogger(__name__)


@cache
def _is_wave64_device(device: torch.device) -> bool:
    # Launchers pass the indexed tensor device, which may differ from the current one.
    props = torch.cuda.get_device_properties(device)
    warp_size = getattr(props, "warp_size", None)
    if warp_size is None:
        arch = getattr(props, "gcnArchName", None)
        return isinstance(arch, str) and arch.partition(":")[0] == "gfx936"
    return warp_size == 64


def _hip_wave64_enabled(device: torch.device) -> bool:
    """Set DRAGON_DIT_TRITON_HIP_WAVE64=0 to restore default activation/RoPE launches."""
    if not is_rocm_backend() or device.type != "cuda":
        return False
    switch = os.environ.get("DRAGON_DIT_TRITON_HIP_WAVE64", "1").strip().lower()
    return switch not in {"0", "false", "off", "no"} and _is_wave64_device(device)


def normalize_dit_triton_fusion(value: str | None) -> str:
    """Normalize aliases and comma-separated fusion subsets."""
    raw = "off" if value is None else str(value).strip().lower()
    if raw in _SINGLE_TOKENS:
        return _SINGLE_TOKENS[raw]
    tokens = [token.strip() for token in raw.split(",")]
    if tokens and all(token in _SUBSET_ORDER for token in tokens):
        return ",".join(token for token in _SUBSET_ORDER if token in tokens)
    raise ValueError(
        f"Unsupported dit_triton_fusion={value!r}; expected "
        "off/auto/all/norm/act/rope/pack or a comma-separated subset"
    )


def set_dit_triton_fusion_mode(mode: str | None) -> None:
    """Pin a normalized runtime mode, or clear it to use the environment."""
    global _RUNTIME_FUSION_MODE
    _RUNTIME_FUSION_MODE = None if mode is None else normalize_dit_triton_fusion(mode)


def dit_triton_fusion_mode() -> str:
    """Return explicit non-off state or the DRAGON_DIT_TRITON_FUSION fallback."""
    if _RUNTIME_FUSION_MODE not in (None, "off"):
        return _RUNTIME_FUSION_MODE
    raw = os.environ.get("DRAGON_DIT_TRITON_FUSION", "off")
    try:
        return normalize_dit_triton_fusion(raw)
    except ValueError as exc:
        raise ValueError(f"Unsupported DRAGON_DIT_TRITON_FUSION={raw!r}") from exc


def configure_dit_triton_fusion(mode: str | None) -> str:
    """Apply a non-off config override while preserving environment fallback."""
    normalized = normalize_dit_triton_fusion(mode)
    set_dit_triton_fusion_mode(normalized if normalized != "off" else None)
    return dit_triton_fusion_mode()


def norm_fusion_enabled() -> bool:
    mode = dit_triton_fusion_mode()
    return mode in {"auto", "all", "norm"} or ("," in mode and "norm" in mode.split(","))


def act_fusion_enabled() -> bool:
    mode = dit_triton_fusion_mode()
    return mode in {"auto", "all", "act"} or ("," in mode and "act" in mode.split(","))


def rope_fusion_enabled() -> bool:
    mode = dit_triton_fusion_mode()
    return mode in {"auto", "all", "rope"} or ("," in mode and "rope" in mode.split(","))


def pack_fusion_enabled() -> bool:
    return dit_triton_fusion_includes_pack(dit_triton_fusion_mode())


def dit_triton_fusion_includes_pack(mode: str | None) -> bool:
    """Return whether a normalized fusion mode enables projection packing."""
    normalized = normalize_dit_triton_fusion(mode)
    return normalized in {"all", "pack"} or (
        "," in normalized and "pack" in normalized.split(",")
    )


def log_dit_triton_fusion_summary(
    family: str,
    *,
    installed: int | None = None,
    packed: int | None = None,
    logger_instance: logging.Logger | None = None,
) -> dict | None:
    """Log and return the effective inference fusion configuration when enabled."""
    mode = dit_triton_fusion_mode()
    if mode == "off":
        return None
    summary = {
        "family": family,
        "mode": mode,
        "norm": norm_fusion_enabled(),
        "act": act_fusion_enabled(),
        "rope": rope_fusion_enabled(),
        "pack": pack_fusion_enabled(),
    }
    if installed is not None:
        summary["installed"] = installed
    if packed is not None:
        summary["packed"] = packed
    (logger_instance or logger).info(
        "[dit_triton_fusion][inference] family=%s mode=%s norm=%s act=%s rope=%s pack=%s%s%s",
        family, mode, summary["norm"], summary["act"], summary["rope"], summary["pack"],
        f" installed={installed}" if installed is not None else "",
        f" packed={packed}" if packed is not None else "",
    )
    return summary


def effective_moss_fusion_flags(moss_mode: str | None = None) -> tuple[bool, bool]:
    """Resolve MOSS flags, inheriting global eager fusion only when MOSS is off."""
    if moss_mode is None:
        moss_mode = os.environ.get("MOSS_TRITON_FUSION", "off")
    raw = str(moss_mode).strip().lower()
    if raw in {"0", "false", "off", ""}:
        return act_fusion_enabled(), norm_fusion_enabled()
    if raw in {"1", "true", "on", "all"}:
        return True, True
    if raw == "situ":
        return True, False
    if raw == "norm":
        return False, True
    raise ValueError(f"Unsupported moss_triton_fusion={moss_mode!r}; expected off/all/situ/norm")
