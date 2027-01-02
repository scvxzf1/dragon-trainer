"""Model loading helpers extracted from AnimaTrainer.

Keeps DiT / TE / VAE load order and freeze-merge behavior identical to train.py.
Model loaders and cache strategies share training family resolution. Adaptive
precision islands are installed before adapter and offloader setup.
"""

from __future__ import annotations

import torch
from torch import nn

from library.anima import weights as anima_utils
from library.config.normalize import normalize_base_compute, requires_post_apply_packing
from library.env import normalize_model_family, resolve_model_family
from library.models import qwen_vae as qwen_image_autoencoder_kl
from library.models.family_registry import dispatch_model_family, get_model_family_spec
from library.quantization.training import validate_mixed_nf4_training, validate_qtip_training
from library.runtime.block_swap_controller import BlockSwapConfig
from library.training.anima_strategies import resolve_training_family
from library.training.probes import maybe_probe_components as _maybe_probe_components
from library.training.train_bootstrap import resolve_block_swap_profile_jsonl
from library.training.v100_flash import (
    flash_attn_v100_doc,
    resolve_debug_finite_checks,
    resolve_v100_flash_stability,
)
import logging

logger = logging.getLogger(__name__)


def _adaptive_islands_enabled(args) -> bool:
    from library.training.adaptive_runtime.training_config import islands_enabled

    return islands_enabled(args)


def _build_block_swap_config(args) -> BlockSwapConfig:
    return BlockSwapConfig.from_args(
        args, profile_jsonl=resolve_block_swap_profile_jsonl(args)
    )


def _probe_block_swap_enabled(
    trainer, model, device, blocks_to_swap: int, swap_cfg: BlockSwapConfig
) -> None:
    _maybe_probe_components(
        trainer,
        "block_swap_enabled",
        unet=model,
        device=device,
        phase="setup",
        **swap_cfg.probe_fields(blocks_to_swap),
    )


def _install_adaptive_precision(model, args, accelerator, family: str, *, trainer=None) -> None:
    """Install frozen precision islands before adapter/offloader setup."""
    family = normalize_model_family(family, source="adaptive precision model_family")
    if not _adaptive_islands_enabled(args):
        from library.training.adaptive_runtime.native_runtime import NativeStartupRuntime
        from library.training.adaptive_runtime.native_precision import native_enabled

        if not native_enabled(args):
            return
        runtime = getattr(trainer, "_adaptive_training_runtime", None)
        if get_model_family_spec(family).adaptive_runtime.native_guard_policy == "krea2_native_guards":
            from library.training.adaptive_runtime.native_family import install_guards

            install_guards(model, family)
        if type(runtime) is NativeStartupRuntime:
            runtime.capture_model(model)
            runtime.validate_swap_capacity(model, family)
            trainer._native_precision_model = model
        return
    from library.training.adaptive_runtime.training_config import require_training_contract
    from library.training.adaptive_runtime.training_precision import (
        install_training_precision,
        register_precision_checkpoint,
    )

    require_training_contract(args, world_size=accelerator.num_processes)
    manifest = install_training_precision(model, args, model_family=family)
    register_precision_checkpoint(accelerator, manifest)
    if trainer is not None:
        runtime = getattr(trainer, "_adaptive_training_runtime", None)
        if runtime is not None:
            runtime.validate_swap_capacity(model, family)
    # Keep the original base model visible to the adaptive runtime.  The
    # runtime re-hashes these tensors after setup and after accelerator
    # preparation so an offloader dtype drift cannot hide behind the request ID.
    if trainer is not None:
        trainer._adaptive_precision_manifest_model = model
    logger.info(
        "Adaptive precision islands installed: family=%s linear_units=%d",
        family,
        len(manifest["assignments"]),
    )


def _load_anima_text_encoder(args, weight_dtype):
    logger.info("Loading Qwen3 text encoder...")
    model, _ = anima_utils.load_qwen3_text_encoder(
        args.qwen3, dtype=weight_dtype, device="cpu"
    )
    return model


def _load_krea2_text_encoder(args, weight_dtype):
    from library.models.krea2_raw.strategy import load_krea2_text_encoder

    logger.info("Loading Krea-2 Qwen3-VL text encoder...")
    model, _ = load_krea2_text_encoder(
        args.qwen3, dtype=weight_dtype, device="cpu"
    )
    return model


def _load_z_image_text_encoder(args, weight_dtype):
    from library.models.z_image.weights import load_z_image_text_encoder

    logger.info("Loading Z-Image Qwen3 text encoder...")
    return load_z_image_text_encoder(args.qwen3, dtype=weight_dtype, device="cpu")


def _load_moss_text_encoder(*args, **kwargs):
    from library.models.moss_image.integration import load_text_encoder

    return load_text_encoder(*args, **kwargs)


def _load_qwen_image_2_1_text_encoder(args, weight_dtype):
    from library.models.qwen_image_2_1.weights import load_qwen_image_2_1_text_encoder

    return load_qwen_image_2_1_text_encoder(args.qwen3, dtype=weight_dtype, device="cpu")


def _load_qwen_vae(args, weight_dtype):
    from library.models.component_loader_utils import place_loaded_module

    vae = qwen_image_autoencoder_kl.load_vae(
        args.vae,
        device="cpu",
        disable_mmap=True,
        spatial_chunk_size=args.vae_chunk_size,
        disable_cache=args.vae_disable_cache,
    )
    vae = place_loaded_module(vae, device=None, dtype=weight_dtype)
    vae.eval()
    return vae


def _load_z_image_vae(args, weight_dtype):
    from library.models.z_image.weights import load_z_image_vae

    return load_z_image_vae(args.vae, dtype=weight_dtype, device="cpu")


def _load_moss_vae(*args, **kwargs):
    from library.models.moss_image.integration import load_vae

    return load_vae(*args, **kwargs)


def _load_qwen_image_2_1_vae(args, weight_dtype):
    from library.models.qwen_image_2_1.weights import load_qwen_image_2_1_vae

    return load_qwen_image_2_1_vae(args.vae, dtype=weight_dtype, device="cpu")


def load_target_model(trainer, args, weight_dtype, accelerator, load_qwen3=True, load_vae=True):
    family = resolve_training_family(args, resolver=resolve_model_family)
    trainer.is_swapping_blocks = (
        args.blocks_to_swap is not None and args.blocks_to_swap > 0
    )

    # Load text encoder. Anima uses Qwen3 (+T5 adapter downstream); Krea-2 uses
    # Qwen3-VL-4B directly (hidden_dim=2560=DiT txtdim, no adapter). Skipped
    # when every text-encoder output is already cached and no live encoding
    # (sampling / TE training / cache disabled) needs it.
    if load_qwen3:
        from library.models.family_plugins import get_family_plugin

        plugin = get_family_plugin(family, capability="training")
        qwen3_text_encoder = plugin.load_text_encoder(args, weight_dtype)
        qwen3_text_encoder.eval()
    else:
        logger.info(
            "Skipping text encoder load: all text-encoder outputs cached."
        )
        qwen3_text_encoder = None

    # Load VAE. Dispatched through the family's ``training`` plugin capability.
    if load_vae:
        from library.models.family_plugins import get_family_plugin

        spec = get_model_family_spec(family)
        logger.info("Loading %s VAE...", spec.display_name)
        plugin = get_family_plugin(family, capability="training")
        vae = plugin.load_vae(args, weight_dtype)
    else:
        logger.info("Skipping VAE load: all latents cached and no sampling.")
        vae = None

    # Return format: (model_type, text_encoders, vae, unet). model_type is the
    # family name stamped into training metadata.
    return family, [qwen3_text_encoder], vae, None  # unet loaded lazily


def _default_fusion_args(args):
    return args


def resolve_moss_fusion_args(args):
    """Apply MOSS-specific fusion while preserving explicit RoPE (never env fallback or pack)."""
    from copy import copy
    from library.models.moss_image.triton_ops import configure_moss_triton_fusion
    from library.ops.fusion_config import normalize_dit_triton_fusion

    mode = configure_moss_triton_fusion(getattr(args, "moss_triton_fusion", "off"))
    if mode == "off":
        return args
    resolved = copy(args)
    base = {"situ": "act", "norm": "norm", "all": "norm,act"}[mode]
    dit_mode = normalize_dit_triton_fusion(getattr(args, "dit_triton_fusion", "off"))
    keep_rope = dit_mode in {"auto", "all"} or "rope" in dit_mode.split(",")
    resolved.dit_triton_fusion = f"{base},rope" if keep_rope else base
    return resolved


def load_unet_lazily(trainer, args, weight_dtype, accelerator, text_encoders) -> tuple[nn.Module, list[nn.Module]]:
    from library.ops.fusion_config import configure_dit_triton_fusion

    family = resolve_training_family(args, resolver=resolve_model_family)
    resolve_fusion_args, loader = dispatch_model_family(
        family,
        operation="training DiT loading",
        handlers={
            "anima": (_default_fusion_args, _load_anima_dit),
            "krea2_raw": (_default_fusion_args, _load_krea2_dit),
            "z_image": (_default_fusion_args, _load_z_image_dit),
            "qwen_image_2_1": (_default_fusion_args, _load_qwen_image_2_1_dit),
            "moss_image": (resolve_moss_fusion_args, _load_moss_dit),
        },
    )
    args = resolve_fusion_args(args)
    configure_dit_triton_fusion(getattr(args, "dit_triton_fusion", "off"))
    composable_active = normalize_base_compute(getattr(args, "base_compute", "bf16")) == "composable_int8"
    if composable_active:
        from library.quantization.composable_int8.training_wiring import (
            cleanup_composable_int8_precompile,
            maybe_start_composable_int8_precompile,
        )

        maybe_start_composable_int8_precompile(args, weight_dtype, accelerator, family=family)
    try:
        model, loaded_text_encoders = loader(trainer, args, weight_dtype, accelerator, text_encoders)
        validate_qtip_training(model, args)
        if getattr(model, "_qtip_family", None) is not None and (
            (getattr(args, "blocks_to_swap", 0) or 0) > 0 or bool(getattr(args, "auto_block_swap", False))
        ):
            from library.quantization.qtip_linear import enable_qtip_block_swap
            enable_qtip_block_swap(model)
        from library.quantization.training import qtip_jetfire_enabled, resolve_qtip_jetfire_options
        if qtip_jetfire_enabled(args):
            from library.quantization.qtip_jetfire_wiring import apply_qtip_jetfire_to_training_model

            qopts = resolve_qtip_jetfire_options(args)
            apply_qtip_jetfire_to_training_model(
                model,
                family=family,
                scale_format=qopts["scale_format"],
                backward_scale_format=qopts["backward_scale_format"],
                stochastic_rounding=qopts["stochastic_rounding"],
                shared_qkv=qopts["shared_qkv"],
            )
    except BaseException:
        if composable_active:
            cleanup_composable_int8_precompile(args)
        raise
    return model, loaded_text_encoders


def _load_moss_dit(*args, **kwargs):
    from library.models.moss_image.integration import load_dit

    return load_dit(*args, **kwargs)


def _load_qwen_image_2_1_dit(trainer, args, weight_dtype, accelerator, text_encoders):
    from library.models.qwen_image_2_1.attention_backend import prepare_qwen_image_2_1_attention
    from library.models.qwen_image_2_1.block_swap import enable_qwen_image_2_1_block_swap
    from library.models.qwen_image_2_1.weights import load_qwen_image_2_1_transformer

    trainer.is_swapping_blocks = bool(getattr(args, "blocks_to_swap", 0) or 0)
    from library.models.qwen_image_2_1.preview_memory import needs_preview_offloader

    preview_offloader = needs_preview_offloader(args)
    post_apply_packing = requires_post_apply_packing(getattr(args, "base_compute", "bf16"))
    loading_device = "cpu" if trainer.is_swapping_blocks or post_apply_packing else accelerator.device
    model = load_qwen_image_2_1_transformer(
        args.pretrained_model_name_or_path, dtype=weight_dtype, device=loading_device
    )
    validate_mixed_nf4_training(model, args)
    attn_mode = prepare_qwen_image_2_1_attention(
        model,
        getattr(args, "attn_mode", None),
        dtype=weight_dtype,
        device=accelerator.device,
    )
    logger.info(
        "Using Qwen Image 2.1 attention mode: %s%s",
        attn_mode,
        " (FlashAttention varlen for image segments; native SDPA for causal text segments)"
        if attn_mode == "flash" else "",
    )
    if getattr(args, "gradient_checkpointing", False):
        model.enable_gradient_checkpointing()
    if trainer.is_swapping_blocks or preview_offloader:
        swap_cfg = _build_block_swap_config(args)
        enable_qwen_image_2_1_block_swap(
            model,
            getattr(args, "blocks_to_swap", 0) or 0,
            accelerator.device,
            **swap_cfg.to_offloader_kwargs(),
        )
    trainer._use_unsloth_offload_checkpointing = False
    return model, text_encoders


def _load_z_image_dit(trainer, args, weight_dtype, accelerator, text_encoders):
    from library.models.z_image.attention_backend import prepare_z_image_attention
    from library.models.z_image.block_swap import enable_z_image_block_swap
    from library.models.z_image.weights import load_z_image_transformer

    trainer.is_swapping_blocks = bool(
        args.blocks_to_swap is not None and args.blocks_to_swap > 0
    )
    post_apply_packing = requires_post_apply_packing(getattr(args, "base_compute", "bf16"))
    loading_device = "cpu" if trainer.is_swapping_blocks or post_apply_packing else accelerator.device
    logger.info(
        "Loading Z-Image transformer from %s...",
        args.pretrained_model_name_or_path,
    )
    model = load_z_image_transformer(
        args.pretrained_model_name_or_path,
        dtype=weight_dtype,
        device=loading_device,
    )
    validate_mixed_nf4_training(model, args)
    _install_adaptive_precision(model, args, accelerator, "z_image", trainer=trainer)
    attn_mode = prepare_z_image_attention(
        model,
        getattr(args, "attn_mode", None),
        dtype=weight_dtype,
    )
    logger.info(
        "Using Z-Image attention mode: %s%s",
        attn_mode,
        " (Diffusers flash / flash_varlen)" if attn_mode == "flash" else "",
    )
    if getattr(args, "gradient_checkpointing", False):
        model.enable_gradient_checkpointing()
    trainer._use_unsloth_offload_checkpointing = False
    if trainer.is_swapping_blocks:
        swap_cfg = _build_block_swap_config(args)
        enable_z_image_block_swap(
            model,
            args.blocks_to_swap,
            accelerator.device,
            **swap_cfg.to_offloader_kwargs(),
        )
        _probe_block_swap_enabled(
            trainer, model, accelerator.device, args.blocks_to_swap, swap_cfg
        )
    _maybe_probe_components(
        trainer,
        "dit_loaded",
        unet=model,
        device=accelerator.device,
        phase="setup",
        loading_device=loading_device,
        loading_dtype=weight_dtype,
        attn_mode=attn_mode,
    )
    return model, text_encoders


def _load_krea2_dit(trainer, args, weight_dtype, accelerator, text_encoders):
    """Krea-2 single-stream MMDiT loader (stage 6).

    Reuses the anima block-swap / probe / selective-checkpoint / VR-loss
    plumbing where the SingleStreamDiT exposes the same hooks as Anima
    (enable_block_swap / enable_selective_checkpointing / enable_peak_probe —
    added in stage 6 block-swap probe). ``attn_mode=torch`` selects the original
    cuDNN SDPA path; ``attn_mode=flash`` selects packed FlashAttention varlen.
    """
    from library.models.krea2_raw.attention_backend import (
        prepare_krea2_attention,
        validate_krea2_attention_mode,
    )
    from library.models.krea2_raw.weights import load_krea2_dit
    from library.training.adaptive_runtime.training_config import islands_enabled

    from library.training.adaptive_runtime.native_precision import native_enabled
    adaptive = islands_enabled(args)
    if adaptive or native_enabled(args):
        from library.models.krea2_raw.quantize import inspect_nf4_checkpoint
        if inspect_nf4_checkpoint(str(args.pretrained_model_name_or_path)).is_nf4:
            raise ValueError("FP16/FP32 training requires nonquantized base weights, not NF4")
    loading_dtype = torch.bfloat16 if adaptive else weight_dtype
    # PP must slice on CPU: the stage cut keeps 13/15 of the 28 blocks, so the
    # full 25 GB model cannot be materialised on a single 16 GB card.  Loading
    # straight to the accelerator OOM'd inside .to() before the PP dispatch
    # ever ran (measured: 15.18 GiB allocated, 192 MiB short).
    from library.training.pp.gate import pipeline_parallel_enabled

    base_compute = str(getattr(args, "base_compute", "bf16") or "bf16").strip().lower()
    loading_device = (
        "cpu"
        if (
            trainer.is_swapping_blocks
            or pipeline_parallel_enabled(args)
            or requires_post_apply_packing(getattr(args, "base_compute", "bf16"))
        )
        else accelerator.device
    )
    # NF4 (Krea-2 QLoRA): compat_matrix 对 nf4×block_swap 已降级 warning (方向 A
    # 端到端探针验证通过). NF4 v1 通过 nf4_prequantized_path 覆盖 BF16;
    # 自包含 v2 可用同一参数，也可直接作为 pretrained_model_name_or_path，
    # 两者都跳过在线量化。未给磁盘 NF4 时才回退 quantize_dit_to_nf4。
    nf4_active = base_compute == "nf4"
    nf4_path = getattr(args, "nf4_prequantized_path", None)
    requested_attn_mode = validate_krea2_attention_mode(
        getattr(args, "attn_mode", None),
        dtype=loading_dtype,
        compile_enabled=bool(getattr(args, "torch_compile", False)),
        device=accelerator.device,
    )
    if nf4_active and nf4_path:
        import os as _os

        if not _os.path.exists(str(nf4_path)):
            raise FileNotFoundError(
                f"--nf4_prequantized_path 不存在: {nf4_path}. "
                f"先用 scripts/krea2/probe_nf4_save.py 生成, 或去掉该参数走在线量化."
            )
        logger.info(f"  [NF4 磁盘加载] {nf4_path} (跳过在线量化)")
    logger.info(
        f"Loading Krea-2 DiT (family=krea2_raw) from "
        f"{args.pretrained_model_name_or_path}..."
        + (" [NF4]" if nf4_active else "")
    )
    fast_load_plan = None
    if normalize_base_compute(base_compute) == "composable_int8":
        from library.quantization.composable_int8.training_wiring import (
            maybe_prepare_composable_int8_fast_load,
        )

        fast_load_plan = maybe_prepare_composable_int8_fast_load(
            args, loading_dtype, accelerator, family="krea2_raw"
        )
    model = load_krea2_dit(
        args.pretrained_model_name_or_path,
        device=loading_device,
        dtype=loading_dtype,
        eval=False,
        nf4=nf4_active,
        nf4_path=nf4_path if nf4_active else None,
        composable_int8_fast_load=fast_load_plan,
    )
    validate_mixed_nf4_training(model, args)
    validate_qtip_training(model, args)
    _install_adaptive_precision(model, args, accelerator, "krea2_raw", trainer=trainer)
    attn_mode = prepare_krea2_attention(
        model,
        requested_attn_mode,
        dtype=weight_dtype if adaptive else loading_dtype,
        compile_enabled=bool(getattr(args, "torch_compile", False)),
        device=accelerator.device,
    )
    logger.info("Krea-2 attention mode: %s", attn_mode)
    _maybe_probe_components(
        trainer,
        "dit_loaded",
        unet=model,
        device=accelerator.device,
        phase="setup",
        loading_device=loading_device,
        loading_dtype=loading_dtype,
        attn_mode=attn_mode,
    )
    if trainer.peak_probe is not None and hasattr(model, "enable_peak_probe"):
        model.enable_peak_probe(trainer.peak_probe)
        trainer.peak_probe.write(
            {
                "ev": "peak_probe_config",
                "label": "dit_peak_probe_attached",
                "phase": "setup",
                "block_count": len(getattr(model, "blocks", []) or []),
            }
        )

    trainer._use_unsloth_offload_checkpointing = args.unsloth_offload_checkpointing
    selective_checkpoint = getattr(args, "selective_checkpoint", "off") or "off"
    if selective_checkpoint != "off":
        selective_checkpoint_blocks = getattr(
            args, "selective_checkpoint_blocks", ""
        )
        logger.info(
            "enable selective checkpoint: "
            f"{selective_checkpoint}"
            + (
                f" blocks={selective_checkpoint_blocks or 'auto'}"
                if str(selective_checkpoint).startswith("peak_blocks_")
                else ""
            )
        )
        model.enable_selective_checkpointing(
            selective_checkpoint,
            blocks=selective_checkpoint_blocks,
        )

    # Block swap (reuses anima ModelOffloader; SingleStreamBlock forward is
    # transparent to the offloader — stage 6 block-swap probe verified).
    trainer.is_swapping_blocks = (
        args.blocks_to_swap is not None and args.blocks_to_swap > 0
    )
    if trainer.is_swapping_blocks:
        swap_cfg = _build_block_swap_config(args)
        logger.info(
            "enable block swap: "
            f"blocks_to_swap={args.blocks_to_swap}, "
            f"transfer_dtype={swap_cfg.transfer_dtype}, "
            f"restore_mode={swap_cfg.restore_mode}, "
            f"profile_jsonl={swap_cfg.profile_jsonl or 'off'}"
        )
        model.enable_block_swap(
            args.blocks_to_swap,
            accelerator.device,
            **swap_cfg.to_offloader_kwargs(),
        )
        _probe_block_swap_enabled(
            trainer, model, accelerator.device, args.blocks_to_swap, swap_cfg
        )

    if float(getattr(args, "vr_loss_weight", 0.0) or 0.0) > 0.0:
        logger.info(
            f"VR loss enabled (vr_loss_weight={args.vr_loss_weight}); "
            f"using trainable DiT with multiplier=0 as the control variate"
        )

    return model, text_encoders


def _load_anima_dit(trainer, args, weight_dtype, accelerator, text_encoders):
    base_compute = str(getattr(args, "base_compute", "bf16") or "bf16").strip().lower()
    if base_compute == "nf4":
        raise ValueError(
            "Anima does not support generic base_compute='nf4'; "
            "pre-quantized mixed-NF4 weights load under base_compute='bf16'"
        )

    from library.anima.checkpoint import (
        anima_checkpoint_sha256,
        apply_layout_to_args,
        inspect_anima_checkpoint,
    )
    from library.anima.compat import (
        ANIMA29_PREVIEW_V1_SHA256,
        require_training_compatibility,
    )

    from library.training.pp.gate import pipeline_parallel_enabled

    loading_dtype = weight_dtype
    loading_device = (
        "cpu"
        if (
            trainer.is_swapping_blocks
            or pipeline_parallel_enabled(args)
            or requires_post_apply_packing(getattr(args, "base_compute", "bf16"))
        )
        else accelerator.device
    )

    attn_mode = "flash"
    if args.xformers:
        attn_mode = "xformers"
    if args.attn_mode is not None:
        attn_mode = args.attn_mode

    if attn_mode == "flash" and not pipeline_parallel_enabled(args):
        from networks.attention_dispatch import _is_sm75_fa2_device, resolve_sm75_sdpa_mode

        target_device = torch.device(accelerator.device)
        if target_device.type == "cuda" and _is_sm75_fa2_device(target_device):
            promoted_attn = resolve_sm75_sdpa_mode("torch", device=target_device)
            if promoted_attn != "torch":
                logger.info(
                    "[anima] SM75 detected: promoting attn_mode=%s -> %s "
                    "for native SM75 FA2 self-attention and efficient SDPA cross-attention",
                    attn_mode,
                    promoted_attn,
                )
                attn_mode = promoted_attn

    v100_flash_stability = resolve_v100_flash_stability(args)
    debug_finite_checks = resolve_debug_finite_checks(
        args, v100_flash_stability
    )

    if attn_mode == "flash4":
        # Flash Attention 4 (flash-attention-sm120) is not supported yet.
        raise RuntimeError(
            "attn_mode='flash4' is not supported yet -- the flash-attention-sm120 "
            "kernel is disabled in this build. Use 'flash', 'torch', 'flex', "
            "'sageattn', or 'xformers' instead."
        )
    elif attn_mode == "flash":
        from networks.attention_dispatch import (
            flash_attn,
            flash_attn_func,
            flash_attn_v100_provider,
        )

        if flash_attn_func is None:
            raise RuntimeError(
                "attn_mode='flash' requested but flash_attn is not available."
            )
        flash_doc, doc_reports_v100 = flash_attn_v100_doc(flash_attn)
        is_v100_fork = flash_attn_v100_provider or doc_reports_v100
        from library.runtime.device_backend import format_device_tag, is_rocm_backend

        is_hip = is_rocm_backend()
        try:
            major, minor = torch.cuda.get_device_capability(accelerator.device)
        except Exception as exc:
            raise RuntimeError(
                "Unable to determine GPU compute capability while configuring "
                "attn_mode='flash'; refusing to skip the Volta/V100 safety check."
            ) from exc
        logger.info(
            "Using Flash Attention 2 (flash_attn %s), gpu=%s, "
            "v100_fork=%s, v100_flash_stability=%s, debug_finite_checks=%s%s",
            getattr(flash_attn, "__version__", "unknown"),
            format_device_tag(accelerator.device, is_hip=is_hip, capability=(major, minor)),
            is_v100_fork,
            v100_flash_stability,
            debug_finite_checks,
            f", doc={flash_doc}" if flash_doc else "",
        )
        if (not is_hip) and major == 7 and minor == 0 and is_v100_fork:
            if loading_dtype != torch.float16:
                raise RuntimeError(
                    "flash-attention-v100 only supports FP16 inputs; use "
                    "mixed_precision='fp16' or attn_mode='torch'."
                )
            logger.warning(
                "Detected flash-attention-v100 on Volta/V100. Its strict "
                "production validation is not approved; use attn_mode='torch' "
                "for production and Flash only for diagnostics."
            )
    else:
        logger.info(f"Using attention mode: {attn_mode}")

    # Frozen LoRA: merged into DiT weights at load time (no runtime hooks).
    # Used by postfix runs that train on top of a fixed LoRA.
    lora_weights_list = None
    lora_multipliers = None
    if getattr(args, "lora_path", None):
        from safetensors.torch import load_file

        logger.info(
            f"merging frozen LoRA from {args.lora_path} into DiT weights "
            f"(multiplier={args.lora_multiplier})"
        )
        lora_sd = load_file(args.lora_path)
        lora_sd = {k: v for k, v in lora_sd.items() if k.startswith("lora_unet_")}
        lora_weights_list = [lora_sd]
        lora_multipliers = [args.lora_multiplier]

    layout = inspect_anima_checkpoint(args.pretrained_model_name_or_path)
    base_sha256 = None
    certified_base: bool | None = None
    if layout.num_blocks == 40:
        base_sha256 = anima_checkpoint_sha256(args.pretrained_model_name_or_path)
        certified_base = base_sha256.lower() == ANIMA29_PREVIEW_V1_SHA256
        if not certified_base:
            logger.warning(
                "40-block Anima checkpoint is structurally valid but not the "
                "certified Anima-2.9B-preview-v1 base (sha256=%s...); proceeding "
                "with structural admission and uncertified base status",
                base_sha256[:12],
            )
    args._anima_base_certified = certified_base
    apply_layout_to_args(args, layout, base_sha256)
    profile = require_training_compatibility(args, layout)
    logger.info(
        "Detected Anima checkpoint: variant=%s, blocks=%s, profile=%s, certified=%s",
        layout.variant,
        layout.num_blocks,
        profile,
        certified_base,
    )

    # Load DiT
    attn_softmax_scale = getattr(args, "attn_softmax_scale", None)
    logger.info(
        f"Loading Anima DiT model with attn_softmax_scale: {attn_softmax_scale}..."
    )
    model = anima_utils.load_anima_model(
        accelerator.device,
        args.pretrained_model_name_or_path,
        attn_mode,
        loading_device,
        loading_dtype,
        lora_weights_list=lora_weights_list,
        lora_multipliers=lora_multipliers,
        attn_softmax_scale=attn_softmax_scale,
        v100_flash_stability=v100_flash_stability,
        debug_finite_checks=debug_finite_checks,
        checkpoint_layout=layout,
        anima_base_sha256=base_sha256,
    )
    validate_mixed_nf4_training(model, args)
    _install_adaptive_precision(model, args, accelerator, "anima", trainer=trainer)
    _maybe_probe_components(
        trainer,
        "dit_loaded",
        unet=model,
        device=accelerator.device,
        phase="setup",
        attn_mode=attn_mode,
        loading_device=loading_device,
        loading_dtype=loading_dtype,
    )
    if trainer.peak_probe is not None and hasattr(model, "enable_peak_probe"):
        model.enable_peak_probe(trainer.peak_probe)
        trainer.peak_probe.write(
            {
                "ev": "peak_probe_config",
                "label": "dit_peak_probe_attached",
                "phase": "setup",
                "block_count": len(getattr(model, "blocks", []) or []),
            }
        )

    # Store unsloth preference so that when the base trainer calls
    # dit.enable_gradient_checkpointing(cpu_offload=...), we can override to use unsloth.
    trainer._use_unsloth_offload_checkpointing = args.unsloth_offload_checkpointing

    selective_checkpoint = getattr(args, "selective_checkpoint", "off") or "off"
    if selective_checkpoint != "off":
        selective_checkpoint_blocks = getattr(
            args, "selective_checkpoint_blocks", ""
        )
        logger.info(
            "enable selective checkpoint: "
            f"{selective_checkpoint}"
            + (
                f" blocks={selective_checkpoint_blocks or 'auto'}"
                if str(selective_checkpoint).startswith("peak_blocks_")
                else ""
            )
        )
        model.enable_selective_checkpointing(
            selective_checkpoint,
            blocks=selective_checkpoint_blocks,
        )

    # torch.compile is intentionally delayed until after
    # network.apply_to/load_weights and gradient-checkpoint setup. Otherwise
    # Dynamo can trace the bare DiT path instead of the adapter-patched
    # Linear forwards, and checkpoint recompute may not match the original
    # forward graph. See library.runtime.harness.compile_blocks_for_training.

    # Block swap
    trainer.is_swapping_blocks = (
        args.blocks_to_swap is not None and args.blocks_to_swap > 0
    )
    if trainer.is_swapping_blocks:
        swap_cfg = _build_block_swap_config(args)
        logger.info(
            "enable block swap: "
            f"blocks_to_swap={args.blocks_to_swap}, "
            f"transfer_dtype={swap_cfg.transfer_dtype}, "
            f"restore_mode={swap_cfg.restore_mode}, "
            f"profile_jsonl={swap_cfg.profile_jsonl or 'off'}"
        )
        model.enable_block_swap(
            args.blocks_to_swap,
            accelerator.device,
            **swap_cfg.to_offloader_kwargs(),
        )
        _probe_block_swap_enabled(
            trainer, model, accelerator.device, args.blocks_to_swap, swap_cfg
        )

    # Variance-reduced FM loss: the "frozen reference" is the trainable
    # DiT itself with ``network.set_multiplier(0)`` during the no-grad
    # forward — works because base weights are frozen and LoRA-family
    # adapters are additive. See ``get_noise_pred_and_target`` for the
    # bypass. Saves ~5 GB VRAM vs holding a second DiT copy.
    if float(getattr(args, "vr_loss_weight", 0.0) or 0.0) > 0.0:
        logger.info(
            f"VR loss enabled (vr_loss_weight={args.vr_loss_weight}); "
            f"using trainable DiT with multiplier=0 as the control variate"
        )

    return model, text_encoders
