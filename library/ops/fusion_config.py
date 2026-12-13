"""Eager-first process-wide fusion configuration shared by DiT families."""

from __future__ import annotations

import os

DIT_TRITON_FUSION_CHOICES = ("off", "auto", "all", "norm", "act", "rope", "pack")
_SINGLE_TOKENS = {
    "0": "off", "false": "off", "off": "off",
    "1": "auto", "on": "auto", "true": "auto", "auto": "auto",
    "all": "all", "norm": "norm", "act": "act", "rope": "rope", "pack": "pack",
}
_SUBSET_ORDER = ("norm", "act", "rope", "pack")
_RUNTIME_FUSION_MODE: str | None = None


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
    mode = dit_triton_fusion_mode()
    return mode in {"all", "pack"} or ("," in mode and "pack" in mode.split(","))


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
