"""Qwen Image 2.1 training compatibility contract checks."""

from __future__ import annotations

from library.models.family_registry import get_model_family_spec
from library.training.compat.policy import (
    _CompatBuilder,
    _bool_value,
    _float_value,
    _get,
    _int_value,
    _nested_caption_dropout_enabled,
)
from library.training.compat.quant_checks import (
    _check_family_base_compute,
    _loads_mixed_nf4_weights,
)

def _check_qwen_image_2_1_contract(out: _CompatBuilder, config, *,
                                   base_compute: str | None,
                                   selective_checkpoint: str, blocks_to_swap: int,
                                   torch_compile: bool, cpu_offload_checkpointing: bool,
                                   unsloth_offload_checkpointing: bool,
                                   loads_mixed_nf4_fn=None) -> None:
    def forbid(flag: str, active: bool, message: str) -> None:
        if active:
            out.error(f"qwen_image_2_1_{flag}", flag, message)

    def unverified(flag: str, active: bool, message: str) -> None:
        # Audited C1: the qwen path consumes the flag; only real-machine
        # acceptance is missing. Relaxed by compat_unverified_policy.
        if active:
            out.unverified(f"qwen_image_2_1_{flag}", flag, message)

    task = str(_get(config, "qwen_image_2_1_task", "t2i") or "t2i").strip().lower()
    family = "Qwen Image 2.1 Edit adapter" if task == "edit" else "Qwen Image 2.1 T2I adapter"
    mixed_precision = str(_get(config, "mixed_precision", "bf16") or "bf16").lower()
    qwen_attn_mode = str(_get(config, "attn_mode", "torch") or "torch").lower()
    if mixed_precision != "bf16":
        # Two subconditions raise regardless of policy: flash attention is
        # bf16-only (attention_backend raises for any other dtype) and mixed NF4
        # weights require bf16 compute (quantization/training raises). Only the
        # remaining fp16 combinations are C1 (implemented, unvalidated).
        if qwen_attn_mode == "flash":
            forbid("mixed_precision_flash", True,
                   f"{family} attn_mode=flash is validated for bf16 compute only; "
                   "fp16 raises RuntimeError in the attention backend")
        elif (loads_mixed_nf4_fn or _loads_mixed_nf4_weights)(config, "qwen_image_2_1"):
            forbid("mixed_precision_nf4", True,
                   f"{family} pre-quantized mixed-NF4 weights require BF16 compute; "
                   "fp16 raises in the mixed-NF4 loader")
        else:
            unverified("mixed_precision", True,
                       f"{family} requires mixed_precision=bf16")
    qwen_spec = get_model_family_spec("qwen_image_2_1")
    _check_family_base_compute(out, config, qwen_spec, base_compute)
    forbid("adaptive_precision", str(_get(config, "adaptive_precision", "off") or "off").lower() != "off",
           f"{family} does not support adaptive precision")
    mode = str(_get(config, "attn_mode", "torch") or "torch").lower()
    forbid(
        "attn_mode",
        mode not in qwen_spec.attention.accepted_modes
        or (qwen_spec.attention.forbids_xformers_flag and _bool_value(_get(config, "xformers"))),
        f"{family} supports torch, sdpa and native (sdpa/native are torch "
        "aliases) plus bf16 FlashAttention varlen",
    )
    max_qwen_swap = qwen_spec.topology.max_blocks_to_swap
    forbid("blocks_to_swap", blocks_to_swap > max_qwen_swap,
           f"{family} blocks_to_swap must be between 0 and {max_qwen_swap}")
    forbid("block_swap_checkpoint", blocks_to_swap > 0 and not _bool_value(_get(config, "gradient_checkpointing")),
           f"{family} block swap requires full gradient_checkpointing")
    forbid("compile_backend", torch_compile and str(_get(config, "dynamo_backend", "inductor") or "inductor") == "cudagraphs",
           f"{family} block compile does not support CUDA Graphs")
    forbid("compile_mode", torch_compile and _get(config, "compile_inductor_mode") not in (None, "default"),
           f"{family} block compile supports only default Inductor mode")
    forbid("auto_block_swap", _bool_value(_get(config, "auto_block_swap")),
           f"{family} AUTO block swap is not implemented")
    forbid("selective_checkpoint", selective_checkpoint != "off",
           f"{family} supports only full gradient checkpointing")
    forbid("cpu_offload_checkpointing", cpu_offload_checkpointing or unsloth_offload_checkpointing,
           f"{family} checkpoint offload is not implemented")
    forbid("network_train_unet_only", not _bool_value(_get(config, "network_train_unet_only"), True),
           f"{family} cannot train the text encoder")
    forbid("weighted_captions", _bool_value(_get(config, "weighted_captions")),
           f"{family} weighted captions are not implemented")
    forbid("caption_dropout_rate", _float_value(_get(config, "caption_dropout_rate")) > 0
           or _nested_caption_dropout_enabled(config),
           f"{family} requires caption_dropout_rate=0")
    unverified("masked_loss", _bool_value(_get(config, "masked_loss")),
               f"{family} masked loss has no accepted real-machine run")
    unverified("loss_type", str(_get(config, "loss_type", "l2") or "l2").lower() != "l2",
               f"{family} official recipe uses the L2 flow-matching loss only")
    forbid("timestep_sampling", str(_get(config, "timestep_sampling", "uniform") or "uniform").lower() != "uniform",
           f"{family} uses uniformly sampled dynamic-shift sigmas")
    unverified("weighting_scheme", str(_get(config, "weighting_scheme", "none") or "none").lower() != "none",
               f"{family} official recipe uses weighting_scheme=none")
    sampling = any(_bool_value(_get(config, key)) if key == "sample_at_first"
                   else _int_value(_get(config, key)) > 0
                   for key in ("sample_at_first", "sample_every_n_steps", "sample_every_n_epochs"))
    text_cache_enabled = _get(
        config, "use_text_cache", _get(config, "cache_text_encoder_outputs")
    )
    forbid("preview_text_cache", sampling and not _bool_value(text_cache_enabled),
           f"{family} preview requires cached text encoder outputs")
    forbid("layer_start", _get(config, "layer_start") is not None or _get(config, "layer_end") is not None,
           f"{family} layer-range targeting is not implemented")
    forbid("t_min", _get(config, "t_min") is not None or _get(config, "t_max") is not None,
           f"{family} uses the full sigma range")
