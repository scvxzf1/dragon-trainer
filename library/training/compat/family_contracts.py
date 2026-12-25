"""Per-family training compatibility contract checks (Krea-2 and Z-Image)."""

from __future__ import annotations

from library.models.family_registry import ModelFamilySpec
from library.training.compat.policy import (
    KREA2_ATTN_MODES,
    KREA2_SELECTIVE_CHECKPOINTS,
    _CompatBuilder,
    _bool_value,
    _float_value,
    _get,
    _nested_caption_dropout_enabled,
)
from library.training.compat.quant_checks import _check_family_base_compute


def _check_krea2_contract(
    out: _CompatBuilder,
    config,
    *,
    compile_dynamic_seq: bool,
    compile_seq_bands: bool,
    compile_inductor_mode: str | None,
    selective_checkpoint: str,
    v100_flash_stability: str,
) -> None:
        krea2_attn_mode = str(_get(config, "attn_mode", "") or "").strip().lower()
        if krea2_attn_mode not in KREA2_ATTN_MODES:
            out.error(
                "krea2_invalid_attn_mode",
                "attn_mode",
                "Krea-2 attn_mode supports torch and flash; sdpa/cudnn/cudnn_sdpa "
                f"are torch aliases; got {krea2_attn_mode!r}.",
            )
        if krea2_attn_mode == "flash" and (
            _float_value(_get(config, "caption_dropout_rate"), 0.0) > 0
            or _nested_caption_dropout_enabled(config)
        ):
            out.error(
                "krea2_flash_caption_dropout",
                "caption_dropout_rate",
                "Krea-2 attn_mode='flash' cannot process empty text sequences from "
                "whole-caption dropout; disable caption_dropout_rate or switch to "
                "attn_mode='torch'.",
            )
        if compile_dynamic_seq:
            message = (
                "Krea-2 compile uses two fixed padded token-family graphs; "
                "compile_dynamic_seq will be disabled."
            )
            out.warning(
                "krea2_compile_dynamic_seq",
                "compile_dynamic_seq",
                message,
            )
            out.mutate(
                "krea2_compile_dynamic_seq",
                "compile_dynamic_seq",
                False,
                message,
            )
        if compile_seq_bands:
            message = (
                "Krea-2 compile uses fixed padded token-family graphs; "
                "compile_seq_bands will be disabled."
            )
            out.warning(
                "krea2_compile_seq_bands",
                "compile_seq_bands",
                message,
            )
            out.mutate(
                "krea2_compile_seq_bands",
                "compile_seq_bands",
                False,
                message,
            )
        normalized_inductor_mode = (
            str(compile_inductor_mode or "default").strip().lower()
        )
        if normalized_inductor_mode != "default":
            out.error(
                "krea2_compile_inductor_mode",
                "compile_inductor_mode",
                "Krea-2 compile supports only compile_inductor_mode=default; "
                f"got {compile_inductor_mode!r}.",
            )
        if selective_checkpoint not in KREA2_SELECTIVE_CHECKPOINTS:
            out.error(
                "krea2_selective_checkpoint",
                "selective_checkpoint",
                "Krea-2 selective_checkpoint supports only off or every_other; "
                f"got {selective_checkpoint!r}.",
            )
        if v100_flash_stability != "off":
            out.error(
                "krea2_v100_flash_stability",
                "v100_flash_stability",
                "v100_flash_stability is Anima-only and must be off for Krea-2.",
            )


def _check_z_image_contract(
    out: _CompatBuilder,
    config,
    family_spec: ModelFamilySpec,
    *,
    base_compute: str | None,
    compile_seq_bands: bool,
    torch_compile: bool,
    blocks_to_swap: int,
    selective_checkpoint: str,
    cpu_offload_checkpointing: bool,
    unsloth_offload_checkpointing: bool,
    v100_flash_stability: str,
) -> None:
        if compile_seq_bands:
            message = (
                "compile_seq_bands is Anima-only; Z-Image does not use "
                "native-flatten dynamic sequence bands, so it will be disabled."
            )
            out.warning(
                "z_image_compile_seq_bands",
                "compile_seq_bands",
                message,
            )
            out.mutate(
                "z_image_compile_seq_bands",
                "compile_seq_bands",
                False,
                message,
            )
        attn_mode = str(_get(config, "attn_mode", "flash") or "flash").strip().lower()
        if attn_mode not in family_spec.attention.accepted_modes or (
            family_spec.attention.forbids_xformers_flag
            and _bool_value(_get(config, "xformers"), False)
        ):
            out.error(
                "z_image_attention_mode",
                "attn_mode",
                "Z-Image supports attn_mode=torch, sdpa and native (sdpa/native "
                "are torch aliases) plus flash; xformers must be disabled.",
            )
        mixed_precision = (
            str(_get(config, "mixed_precision", "bf16") or "bf16").strip().lower()
        )
        from library.training.adaptive_runtime.training_config import islands_enabled
        adaptive_islands = islands_enabled(config)
        if mixed_precision != "bf16" and not (
            (adaptive_islands and mixed_precision == "fp16" or mixed_precision == "no")
            and attn_mode in {"torch", "sdpa", "native"}
        ):
            out.error(
                "z_image_bf16_only",
                "mixed_precision",
                "Z-Image v1 is validated with mixed_precision=bf16; adaptive "
                "FP16/FP32 or pure FP32 paths require torch/sdpa attention.",
            )
        _check_family_base_compute(out, config, family_spec, base_compute)
        if torch_compile:
            out.error(
                "z_image_torch_compile",
                "torch_compile",
                "Z-Image torch.compile has not been validated; keep torch_compile=false.",
            )
        max_z_swap = family_spec.topology.max_blocks_to_swap
        if blocks_to_swap > max_z_swap:
            out.error(
                "z_image_block_swap_range",
                "blocks_to_swap",
                f"Z-Image has {family_spec.topology.default_num_blocks} main layers and "
                "requires at least two resident layers; "
                f"use blocks_to_swap between 0 and {max_z_swap}.",
            )
        if selective_checkpoint != "off":
            out.error(
                "z_image_selective_checkpoint",
                "selective_checkpoint",
                "Z-Image v1 supports full gradient checkpointing only.",
            )
        if cpu_offload_checkpointing or unsloth_offload_checkpointing:
            out.error(
                "z_image_checkpoint_offload",
                "gradient_checkpointing",
                "Z-Image v1 does not support CPU/Unsloth activation offload.",
            )
        if (
            _get(config, "layer_start") is not None
            or _get(config, "layer_end") is not None
        ):
            out.error(
                "z_image_layer_range",
                "layer_start",
                "Z-Image layer_start/layer_end is not implemented for layers.N and "
                "refiner blocks; remove the layer range.",
            )
        if _bool_value(_get(config, "weighted_captions"), False):
            out.error(
                "z_image_weighted_captions",
                "weighted_captions",
                "Z-Image weighted captions are not implemented in v1.",
            )
        loss_type = str(_get(config, "loss_type", "l2") or "l2").strip().lower()
        if loss_type != "l2":
            out.unverified(
                "z_image_loss_type",
                "loss_type",
                "Z-Image official recipe uses the L2 flow-matching loss only.",
            )
        if _get(config, "t_min") is not None or _get(config, "t_max") is not None:
            out.error(
                "z_image_timestep_range",
                "t_min",
                "Z-Image v1 samples the complete official scheduler grid; "
                "t_min/t_max are not supported.",
            )
        sampler = str(_get(config, "sampler", "default") or "default").strip().lower()
        if sampler != "default":
            out.error(
                "z_image_training_sampler",
                "sampler",
                "Z-Image v1 supports only the official default training sampler.",
            )
        if v100_flash_stability != "off":
            out.error(
                "z_image_v100_flash_stability",
                "v100_flash_stability",
                "v100_flash_stability is Anima-only and must be off for Z-Image.",
            )
        flow_shift = _float_value(_get(config, "discrete_flow_shift"), 6.0)
        if abs(flow_shift - 6.0) > 1e-7:
            out.unverified(
                "z_image_flow_shift",
                "discrete_flow_shift",
                "Z-Image official recipe uses discrete_flow_shift=6.0.",
            )
        timestep_sampling = (
            str(_get(config, "timestep_sampling", "uniform") or "uniform")
            .strip()
            .lower()
        )
        if timestep_sampling != "uniform":
            out.error(
                "z_image_timestep_sampling",
                "timestep_sampling",
                "Z-Image v1 uses the official shifted-uniform sigma schedule.",
            )
        weighting_scheme = (
            str(_get(config, "weighting_scheme", "none") or "none").strip().lower()
        )
        if weighting_scheme != "none":
            out.unverified(
                "z_image_weighting_scheme",
                "weighting_scheme",
                "Z-Image official recipe uses weighting_scheme=none.",
            )
        caption_dropout_rate = _float_value(_get(config, "caption_dropout_rate"), 0.0)
        if caption_dropout_rate > 0 or _nested_caption_dropout_enabled(config):
            out.error(
                "z_image_caption_dropout",
                "caption_dropout_rate",
                "Z-Image caption dropout requires cached empty-prompt embeddings and "
                "is not supported in v1.",
            )
