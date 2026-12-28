"""LoRA target presets for Qwen Image 2.1 transformer blocks."""

from library.models.lora_target_presets import (
    DEFAULT_LORA_TARGET_PRESET,
    normalize_lora_target_preset,
)


def qwen_image_2_1_target_kwargs(preset: str = DEFAULT_LORA_TARGET_PRESET) -> dict:
    preset = normalize_lora_target_preset(preset)
    if preset == "attn":
        exclude_patterns = [r".*\.img_mlp\..*", r".*\.img_mod(?:\..*)?"]
        include_patterns = None
    elif preset == "attn_mlp":
        exclude_patterns = [r".*\.img_mod(?:\..*)?"]
        include_patterns = None
    else:
        exclude_patterns = []
        include_patterns = [r".*\.img_mod(?:\..*)?"]
    return {
        "unet_target_replace_modules": ["QwenImage21TransformerBlock"],
        "text_encoder_target_replace_modules": [],
        "include_patterns": include_patterns,
        "exclude_patterns": exclude_patterns,
        "train_text_encoder": False,
    }
