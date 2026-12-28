"""LoRA target presets for Anima transformer blocks."""

from __future__ import annotations

from library.models.lora_target_presets import (
    DEFAULT_LORA_TARGET_PRESET,
    normalize_lora_target_preset,
)


def anima_target_kwargs(preset: str = DEFAULT_LORA_TARGET_PRESET) -> dict:
    preset = normalize_lora_target_preset(preset)
    if preset == "attn":
        return {"exclude_patterns": [r".*\.mlp\..*"]}
    if preset == "all":
        # _DEFAULT_EXCLUDE covers these semantic modulation layers. Include
        # patterns are the documented exclude-override used to opt them in.
        return {"include_patterns": [r"blocks\.\d+\.adaln_.*"]}
    # Keep the historical Anima defaults byte-for-byte compatible.
    return {}
