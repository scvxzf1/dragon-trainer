"""Shared LoRA target preset names and validation."""

from __future__ import annotations


LORA_TARGET_PRESETS = ("attn", "attn_mlp", "all")
DEFAULT_LORA_TARGET_PRESET = "attn_mlp"


def normalize_lora_target_preset(value: object) -> str:
    """Normalize and validate a family-wide LoRA target preset."""
    if not isinstance(value, str):
        raise ValueError(
            f"lora_target_preset must be one of {LORA_TARGET_PRESETS}, got {value!r}"
        )
    normalized = value.strip().lower()
    if normalized not in LORA_TARGET_PRESETS:
        raise ValueError(
            f"lora_target_preset must be one of {LORA_TARGET_PRESETS}, got {value!r}"
        )
    return normalized
