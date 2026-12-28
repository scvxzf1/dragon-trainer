"""LoRA target presets for MOSS-Image transformer blocks."""

from library.models.lora_target_presets import (
    DEFAULT_LORA_TARGET_PRESET,
    normalize_lora_target_preset,
)


def moss_image_target_kwargs(preset: str = DEFAULT_LORA_TARGET_PRESET) -> dict:
    preset = normalize_lora_target_preset(preset)
    projection_names = (
        r"[qkvo]" if preset == "attn" else r"(?:[qkvo]|ffn_up_gate|ffn_down)"
    )
    return {
        "unet_target_replace_modules": ["_Block"],
        "text_encoder_target_replace_modules": [],
        "include_patterns": None,
        # _Block contains exactly these six Linear projections. all therefore
        # has the same target set as attn_mlp and covers every block Linear.
        "exclude_patterns": [rf"(?!layers\.\d+\.proj\.{projection_names}$).*"],
        "train_text_encoder": False,
    }


MOSS_IMAGE_LORA_INJECTION_POINTS = tuple(
    f"layers.N.proj.{name}"
    for name in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
)
