"""Small adapters between the shared trainer and MOSS component APIs."""

import logging

import torch

from library.config.normalize import is_flag_enabled, normalize_base_compute, requires_post_apply_packing
from library.ops.fusion_config import configure_dit_triton_fusion
from .triton_ops import configure_moss_triton_fusion

logger = logging.getLogger(__name__)


def load_text_encoder(args, weight_dtype):
    from .text_encoder_runtime import load_moss_text_encoder

    return load_moss_text_encoder(
        args.qwen3, dtype=torch.bfloat16,
        quantization=getattr(args, "moss_te_quantization", "nf4"),
    )


def load_vae(args, weight_dtype):
    from library.training.precision_policy import resolve_vae_dtype
    from .weights import load_moss_vae

    return load_moss_vae(args.vae, dtype=resolve_vae_dtype(args, weight_dtype))


def load_dit(trainer, args, weight_dtype, accelerator, text_encoders):
    from library.runtime.block_swap_controller import BlockSwapConfig
    from library.training.pp.gate import pipeline_parallel_enabled
    from networks.attention_dispatch import resolve_sm75_sdpa_mode
    from .block_swap import enable_moss_block_swap
    from .weights import load_moss_transformer

    swap = int(getattr(args, "blocks_to_swap", 0) or 0)
    trainer.is_swapping_blocks = bool(swap)
    if hasattr(args, "dit_triton_fusion"):
        configure_dit_triton_fusion(args.dit_triton_fusion)
    configured_fusion = getattr(args, "moss_triton_fusion", "off")
    effective_fusion = configure_moss_triton_fusion(configured_fusion)
    if effective_fusion != "off":
        logger.info("[moss] triton_fusion=%s (config=%s)", effective_fusion, configured_fusion)
    base_compute = getattr(args, "base_compute", "bf16")
    post_apply_packing = requires_post_apply_packing(base_compute)
    swap_or_pp = trainer.is_swapping_blocks or pipeline_parallel_enabled(args)
    loading_device = "cpu" if swap_or_pp or post_apply_packing else accelerator.device
    fast_load_plan = None
    if normalize_base_compute(base_compute) == "composable_int8":
        from library.quantization.composable_int8.training_wiring import (
            maybe_prepare_composable_int8_fast_load,
        )

        fast_load_plan = maybe_prepare_composable_int8_fast_load(
            args, weight_dtype, accelerator, family="moss_image"
        )
    model = load_moss_transformer(
        args.pretrained_model_name_or_path, dtype=weight_dtype,
        device=loading_device,
        composable_int8_fast_load=fast_load_plan,
    )
    raw_attn_mode = getattr(args, "attn_mode", None)
    if raw_attn_mode is None:  # The CLI uses None for the default torch backend.
        raw_attn_mode = "torch"
    attn_mode = raw_attn_mode
    if not swap_or_pp and not is_flag_enabled(getattr(args, "auto_block_swap", False)):
        # Jetfire stages the weights on CPU even when attention runs on CUDA.
        attn_mode = resolve_sm75_sdpa_mode(raw_attn_mode, device=torch.device(accelerator.device))
    promoted = attn_mode != raw_attn_mode
    if promoted:
        logger.info("[moss] SM75 detected: promoting attn_mode=%s -> %s", raw_attn_mode, attn_mode)
    model.set_attn_mode(attn_mode)
    if swap or post_apply_packing or getattr(model, "_qtip_family", None):
        for block in model.layers:
            block._allow_qkv_pack = False
    if getattr(args, "gradient_checkpointing", False):
        model.enable_gradient_checkpointing()
    selective = getattr(args, "selective_checkpoint", "off") or "off"
    if str(selective).strip().lower() != "off":
        model.enable_selective_checkpointing(
            selective,
            blocks=getattr(args, "selective_checkpoint_blocks", ""),
        )
    elif (
        promoted
        and normalize_base_compute(base_compute) == "w8a8_jetfire"
        and is_flag_enabled(getattr(args, "jetfire_fused_nonlinear", False))
        and not is_flag_enabled(getattr(args, "qtip_jetfire", False))
    ):
        # The merged args do not distinguish explicit checkpoint settings from defaults.
        logger.info(
            "[moss] For SM75 FP16 FA2, consider gradient_checkpointing=false, "
            'selective_checkpoint="retain_attention" if VRAM permits.'
        )
    if swap:
        enable_moss_block_swap(
            model,
            swap,
            accelerator.device,
            **BlockSwapConfig.from_args(args).to_offloader_kwargs(),
        )
    trainer._use_unsloth_offload_checkpointing = False
    return model, text_encoders


def encoding_profile(args):
    from library.training.sample_prompt_cache import _path_fingerprint
    from .cache_policy import effective_quantization, resolve_tokenizer_path, text_cache_metadata

    cap = int(getattr(args, "max_token_length", None) or 4096)
    quantization = effective_quantization(args.qwen3, getattr(args, "moss_te_quantization", "nf4"))
    return dict(
        max_length=cap,
        hidden_layer="last",
        tokenizer=_path_fingerprint(resolve_tokenizer_path(args.qwen3)),
        **text_cache_metadata(quantization, cap),
    )


def reject_inference(*args, **kwargs):
    raise RuntimeError("MOSS-Image v1 supports training previews; standalone inference is not registered")
