"""LoRA target presets for Diffusers Z-Image transformer blocks."""

from __future__ import annotations

from library.models.lora_target_presets import (
    DEFAULT_LORA_TARGET_PRESET,
    normalize_lora_target_preset,
)


def z_image_target_kwargs(preset: str = DEFAULT_LORA_TARGET_PRESET) -> dict:
    preset = normalize_lora_target_preset(preset)
    if preset == "attn":
        exclude_patterns = [r".*\.feed_forward(?:\..*)?", r".*\.adaLN_modulation(?:\..*)?"]
        include_patterns = None
    elif preset == "attn_mlp":
        exclude_patterns = [r".*\.adaLN_modulation(?:\..*)?"]
        include_patterns = None
    else:
        exclude_patterns = []
        include_patterns = [r".*\.adaLN_modulation(?:\..*)?"]
    return {
        "unet_target_replace_modules": ["ZImageTransformerBlock"],
        "text_encoder_target_replace_modules": [],
        "include_patterns": include_patterns,
        "exclude_patterns": exclude_patterns,
        "train_text_encoder": False,
    }


Z_IMAGE_LORA_INJECTION_POINTS = (
    "layers.N.attention.to_q",
    "layers.N.attention.to_k",
    "layers.N.attention.to_v",
    "layers.N.attention.to_out.0",
    "layers.N.feed_forward.w1",
    "layers.N.feed_forward.w2",
    "layers.N.feed_forward.w3",
)
