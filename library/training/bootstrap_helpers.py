"""搬迁自 training.bootstrap 的无状态训练启动辅助函数。

类级入口仍由 ``TrainingBootstrap`` 提供。本模块不反向导入 bootstrap，避免
循环依赖，并让这些纯辅助逻辑可以独立做契约测试。
"""

from __future__ import annotations

import ast
import logging
import os
import re
from collections.abc import Mapping, MutableMapping

import torch

from library.config.normalize import FP8_BASE_RECIPES, normalize_base_compute, resolve_jetfire_dx_cache
from library.models.lora_target_presets import DEFAULT_LORA_TARGET_PRESET
from library.runtime.device_backend import is_rocm_backend
from networks import all_network_kwargs

# Keep the original bootstrap logger identity so logging configuration and
# logger-level monkeypatches remain shared across the delegation boundary.
logger = logging.getLogger("library.training.bootstrap")


def _filter_hip_allocator_config(environ: MutableMapping[str, str]) -> None:
    """Drop unsupported expandable segments for lazy allocator init and child processes."""
    if not is_rocm_backend():
        return
    for name in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        config = environ.get(name)
        if not config:
            continue
        filtered = ",".join(
            option for option in config.split(",")
            if not re.fullmatch(r"\s*expandable_segments\s*:\s*true\s*", option, re.IGNORECASE)
        )
        if filtered != config:
            if filtered.strip():
                environ[name] = filtered.strip()
            else:
                del environ[name]


# train.py sets its allocator default before importing torch. Filter as soon
# as training bootstrap knows the build backend, without probing a device.
_filter_hip_allocator_config(os.environ)

_ANIMA_DEFAULT_TARGET_FAMILIES = frozenset({"anima"})
NETWORK_KWARG_ALLOWLIST: tuple[str, ...] = all_network_kwargs()
EXTRA_FORWARDED_TOP_LEVEL_ARGS: tuple[str, ...] = (
    "gradient_accumulation_steps",
)

def _anima_lora_target_kwargs(preset: str = DEFAULT_LORA_TARGET_PRESET) -> dict:
    from library.anima.lora_targets import anima_target_kwargs

    return anima_target_kwargs(preset=preset)

def _krea2_lora_target_kwargs(preset: str = DEFAULT_LORA_TARGET_PRESET) -> dict:
    from library.models.krea2_raw.lora_targets import krea2_target_kwargs

    return krea2_target_kwargs(preset=preset)

def _z_image_lora_target_kwargs(preset: str = DEFAULT_LORA_TARGET_PRESET) -> dict:
    from library.models.z_image.lora_targets import z_image_target_kwargs

    return z_image_target_kwargs(preset=preset)

def _moss_lora_target_kwargs(preset: str = DEFAULT_LORA_TARGET_PRESET) -> dict:
    from library.models.moss_image.lora_targets import moss_image_target_kwargs

    return moss_image_target_kwargs(preset=preset)

def _qwen_image_2_1_lora_target_kwargs(preset: str = DEFAULT_LORA_TARGET_PRESET) -> dict:
    from library.models.qwen_image_2_1.lora_targets import qwen_image_2_1_target_kwargs

    return qwen_image_2_1_target_kwargs(preset=preset)

def _validate_lora_target_defaults(model_family: str, defaults: object) -> None:
    if model_family in _ANIMA_DEFAULT_TARGET_FAMILIES:
        return

    targets = defaults.get("unet_target_replace_modules") if isinstance(defaults, Mapping) else None
    if isinstance(targets, str):
        # LoRANetworkCfg parses list literals, so "[]" also triggers the fallback.
        targets = targets.strip()
        try:
            targets = ast.literal_eval(targets)
        except (ValueError, SyntaxError):
            pass  # A bare class name is valid.
    if not isinstance(targets, (list, tuple, str)) or not targets:
        raise ValueError(
            f"LoRA target factory for {model_family!r} must provide non-empty "
            "unet_target_replace_modules. Refusing to fall back to Anima default targets."
        )


def maybe_enable_qtip_block_swap(args, *, unet=None) -> int:
    if (
        unet is None or getattr(unet, "_qtip_family", None) is None
        or not ((getattr(args, "blocks_to_swap", 0) or 0) > 0 or bool(getattr(args, "auto_block_swap", False)))
    ):
        return 0
    from library.quantization.qtip_linear import enable_qtip_block_swap
    return enable_qtip_block_swap(unet)


def apply_train_batch_size_to_user_config(user_config: dict, args) -> None:
    train_batch_size = getattr(args, "train_batch_size", None)
    try:
        train_batch_size = int(train_batch_size)
    except (TypeError, ValueError):
        return
    if train_batch_size < 1:
        return

    changed = 0
    for dataset_config in user_config.get("datasets", []):
        if not isinstance(dataset_config, dict):
            continue
        if dataset_config.get("batch_size") != train_batch_size:
            dataset_config["batch_size"] = train_batch_size
            changed += 1

    if changed:
        logger.info(
            "Applied train_batch_size=%s to %s dataset batch_size setting(s)",
            train_batch_size,
            changed,
        )


def validate_qwen_dataset_config(args, user_config: dict) -> None:
    """Legacy hook name; validate loaded datasets for every model family."""
    from library.training.compat_matrix import check_training_compat
    from library.training.multigpu.admission import resolve_world_size

    result = check_training_compat(
        {
            **vars(args),
            "general": user_config.get("general", {}),
            "datasets": user_config.get("datasets", []),
        },
        # The real worker count, not a ``1`` placeholder: multi-process
        # incompatibilities must be evaluated against the topology this
        # process actually runs in (contract §7 P0-4). ``WORLD_SIZE`` is
        # authoritative once a launcher started the worker.
        world_size=resolve_world_size(env=os.environ),
    )
    if result.errors:
        raise ValueError(result.errors[0].message)


def maybe_enable_fp32_residual(args, unet, *, anima_cls) -> bool:
    """Enable native FP16 family guards for fp16 mixed precision runs.

    Anima installs its residual flag here. Other admitted native families are
    validated by the registry-backed native-family guard dispatcher.
    Must run after adapter apply/load/grad-ckpt and before compile_blocks,
    because dynamo specializes block._forward on the per-module flag.
    """
    if getattr(args, "mixed_precision", None) != "fp16":
        return False
    from library.training.adaptive_runtime.native_precision import native_enabled
    if native_enabled(args):
        from library.env import resolve_model_family
        from library.training.adaptive_runtime.native_family import native_family, execution_guards

        family = native_family(resolve_model_family(args))
        # Anima keeps its bootstrap-time residual install below. Other
        # admitted native families use the registry-backed guard dispatcher.
        if family != "anima":  # guard-ok: Anima owns the bootstrap-time install below.
            execution_guards(unet, family)
            return True
    if not isinstance(unet, anima_cls):
        return False
    unet.enable_fp32_residual()
    return True


def maybe_enable_nf4_dir1(args, *, device=None) -> bool:
    """Enable NF4 dir1 (inner fp16 GEMM) when ``--nf4_dir1`` is set.

    Must run after the DiT is loaded and before any forward / ``compile_blocks``:
    ``torch.compile`` specializes ``BF16AutocastLinear4bit.forward`` on the
    module-level ``_DIR1_ENABLED`` flag, so the flag has to be final before
    tracing. ``compute_dtype`` stays bfloat16 — the 22 BF16 fail-closed
    contracts in ``weights.py`` / ``quantize.py`` are untouched.

    Evidence: docs/proposal/krea2_nf4_fp16_layer_scaling.md
    """
    if not getattr(args, "nf4_dir1", False):
        return False
    from library.quantization.nf4 import set_dir1_enabled

    set_dir1_enabled(True, device=device)
    logger.info(
        "NF4 dir1 enabled: inner GEMM runs fp16 with per-layer frexp/ldexp "
        "scaling; compute_dtype stays bfloat16. Only beneficial on sm<80."
    )
    return True


def maybe_enable_krea2_attn_fp16(args, *, device=None) -> bool:
    """Enable Krea-2 attention fp16 inner path + GQA expansion.

    Only meaningful on sm<80: sm70 has no usable bf16 SDPA kernel at all, and
    fp16 falls back to MATH under the production GQA shape. Expanding kv to
    match q turns it into MHA, which lets fp16 take the EFFICIENT kernel
    (4096 tokens: 7424 MiB -> 224 MiB). The backward rescales dO with
    frexp/ldexp because deep-layer dO is ~1e-8 and would underflow fp16.
    """
    if not getattr(args, "krea2_attn_fp16", False):
        return False
    from library.models.krea2_raw.attention_backend import set_krea2_attn_fp16

    set_krea2_attn_fp16(True, device=device)
    logger.info(
        "Krea-2 attention fp16 enabled: GQA expanded to MHA, inner SDPA runs "
        "fp16 with frexp/ldexp backward rescaling; compute_dtype stays bfloat16."
    )
    return True


def maybe_apply_convrot_base(args, network, *, unet=None) -> bool:  # guard-ok: 纯搬家保留 ConvRot 的既有应用顺序与错误文案
    """Optionally patch LoRA org_forward with ConvRot W8A* base path.

    Runs only when ``base_compute`` is ``w8a16_convrot`` / ``w8a8_convrot``.
    Must execute after ``network.apply_to`` (org_forward capture) and before
    ``compile_blocks``. Default ``base_compute=bf16`` is a pure no-op.
    """
    from library.runtime.convrot.checks import (
        assert_convrot_block_swap_mutex,
        convrot_mode_from_base_compute,
        normalize_base_compute,
        warn_convrot_blocks_to_swap,
    )
    from library.runtime.convrot.apply import apply_convrot_to_lora_network

    base_compute = normalize_base_compute(
        getattr(args, "base_compute", "bf16")
    )
    # Keep normalized value on args for metadata / logging.
    args.base_compute = base_compute
    mode = convrot_mode_from_base_compute(base_compute)
    if mode is None:
        return False

    assert_convrot_block_swap_mutex(
        base_compute=base_compute,
        block_swap_transfer_dtype=getattr(
            args, "block_swap_transfer_dtype", "bf16"
        ),
    )
    swap_warn = warn_convrot_blocks_to_swap(
        base_compute=base_compute,
        blocks_to_swap=getattr(args, "blocks_to_swap", 0),
    )
    if swap_warn:
        logger.warning("[convrot] %s", swap_warn)

    # Phase 1: refuse DoRA / dora_wd network args early with a clear error.
    net_args = getattr(args, "network_args", None) or []
    dora_enabled = bool(getattr(args, "dora_wd", False) or getattr(args, "use_dora", False))
    for item in net_args:
        key, sep, value = str(item).partition("=")
        if sep and key.strip().lower() in {"dora_wd", "use_dora", "dora"}:
            dora_enabled = dora_enabled or value.strip().lower() in {"1", "true", "yes", "on"}
    if dora_enabled:
        raise ValueError(
            "base_compute ConvRot is not supported with DoRA "
            "(dora_wd / use_dora). Use plain LoRA or disable ConvRot."
        )

    group_size = int(getattr(args, "convrot_group_size", 256) or 256)
    scope = str(getattr(args, "convrot_scope", "mlp") or "mlp")
    hadamard = str(getattr(args, "convrot_hadamard", "sylvester") or "sylvester")
    weight_source = str(
        getattr(args, "convrot_weight_source", "online_from_bf16")
        or "online_from_bf16"
    )
    prequant_path = getattr(args, "convrot_prequant_path", None) or None
    min_in_features = int(getattr(args, "convrot_min_in_features", 0) or 0)
    largest_only = bool(
        getattr(args, "convrot_largest_in_features_only", False)
    )
    large_layer_mode = getattr(args, "convrot_large_layer_mode", None) or None
    large_min_raw = getattr(args, "convrot_large_min_in_features", None)
    large_min_in_features = (
        int(large_min_raw) if large_min_raw not in (None, "", 0, "0") else None
    )

    # Wire Hadamard kind into the process env so rht/quant/apply share one
    # source of truth (ANIMA_CONVROT_HADAMARD). CLI/WebUI wins over bare env.
    kind = hadamard.strip().lower()
    if kind in {"regular", "reg", "paper", "convrot"}:
        os.environ["ANIMA_CONVROT_HADAMARD"] = "regular"
        kind_resolved = "regular"
    else:
        os.environ["ANIMA_CONVROT_HADAMARD"] = "sylvester"
        kind_resolved = "sylvester"

    # ConvRot quantizes frozen base weights only. In the normal training
    # bootstrap, unet.requires_grad_(False) runs later in
    # prepare_models_for_accelerator — after this hook. Freeze base here so
    # online quant does not skip every Linear with requires_grad=True.
    # (LoRA params live on ``network`` and are re-enabled later.)
    if unet is not None:
        unet.requires_grad_(False)
    else:
        # Fallback when callers omit unet: freeze org_module_ref bases.
        for lora in getattr(network, "unet_loras", None) or []:
            refs = getattr(lora, "org_module_ref", None) or []
            for base in refs:
                weight = getattr(base, "weight", None)
                if weight is not None and bool(getattr(weight, "requires_grad", False)):
                    weight.requires_grad_(False)

    result = apply_convrot_to_lora_network(
        network,
        mode=mode,  # type: ignore[arg-type]
        scope=scope,
        group_size=group_size,
        weight_source=weight_source,
        prequant_path=prequant_path,
        unet=unet,
        min_in_features=min_in_features,
        largest_in_features_only=largest_only,
        large_layer_mode=large_layer_mode,
        large_min_in_features=large_min_in_features,
    )
    # Stash for optional metadata consumers.
    args._convrot_apply_result = result
    logger.info(
        "[convrot] applied mode=%s scope=%s group=%s hadamard=%s source=%s "
        "patched=%d skipped=%d min_in=%d largest_only=%s large_mode=%s "
        "prequant=%s",
        mode,
        scope,
        result.group_size,
        kind_resolved,
        weight_source,
        result.patched_count,
        result.skipped_count,
        result.min_in_features,
        result.largest_in_features_only,
        result.large_layer_mode,
        prequant_path,
    )
    return True


def _configure_jetfire_dx_cache(args) -> None:
    # As for ConvRot, merged CLI/WebUI settings (including defaults) win over
    # inherited env. A zero byte limit disables the cache independently of the flag.
    enabled, max_mib = resolve_jetfire_dx_cache(args)
    os.environ["JETFIRE_DX_TRANSPOSE_CACHE"] = "1" if enabled else "0"
    os.environ["JETFIRE_DX_TRANSPOSE_CACHE_MAX_BYTES"] = str(max_mib * 1024 * 1024)


def maybe_apply_jetfire_base(args, network, *, unet=None, accelerator=None) -> bool:
    """Attach Jetfire after adapter apply/load, before offloader master capture.

    The accelerator device is temporary packing workspace. Packed weights
    return to the source device until accelerator preparation places blocks.
    """
    base_compute = normalize_base_compute(getattr(args, "base_compute", "bf16"))
    if base_compute != "w8a8_jetfire":
        from library.quantization.training import qtip_jetfire_enabled

        # QTIP Jetfire linears are already installed by the BF16 model loader.
        if base_compute == "bf16" and qtip_jetfire_enabled(args):
            _configure_jetfire_dx_cache(args)
        return False

    from library.env import resolve_model_family
    from library.models.family_registry import get_model_family_spec

    family = get_model_family_spec(resolve_model_family(args))
    if "w8a8_jetfire" not in family.quantization.runtime_base_compute:
        raise ValueError(
            f"w8a8_jetfire is not supported for model_family={family.name!r} "
            f"(supported: {sorted(family.quantization.runtime_base_compute)})."
        )
    if unet is None:
        raise ValueError("Jetfire requires the DiT module to pack frozen base weights.")

    mode = getattr(args, "jetfire_mode", "bidirectional_int8")
    device = getattr(accelerator, "device", None)
    is_hip = is_rocm_backend()
    if getattr(device, "type", None) == "cuda" and not is_hip:
        from library.training.compat.quant_checks import (
            jetfire_arch_warning,
            jetfire_backward_error,
        )

        try:
            capability = torch.cuda.get_device_capability(device)
        except Exception:  # noqa: BLE001 - only the optional architecture hint can be skipped
            if mode == "forward_int8_backward_bf16":
                raise
            capability = None
        warning = jetfire_arch_warning(capability)
        if warning:
            _, msg = warning
            logger.warning("[jetfire] %s", msg)
        error = jetfire_backward_error(mode, capability)
        if error:
            raise ValueError(error)

    _configure_jetfire_dx_cache(args)

    from library.quantization import apply_jetfire_to_training_model
    from library.quantization._jetfire_cuda_ops import is_jetfire_cuda_loaded
    from library.quantization.jetfire_wiring import _k128_down_names

    k128_names = _k128_down_names(family.name, os.getenv("DRAGON_JETFIRE_K128_BLOCKS", ""))

    unet.requires_grad_(False)
    summary = apply_jetfire_to_training_model(
        unet, network,
        mode=mode,
        scope=getattr(args, "jetfire_scope", "main_blocks"),
        backward_scale_format=getattr(args, "jetfire_backward_scale", "fp32"),
        stochastic_rounding=bool(getattr(args, "jetfire_stochastic_rounding", False)),
        fused_nonlinear=bool(getattr(args, "jetfire_fused_nonlinear", False)),
        _k128_names=k128_names,
        pack_device=device,
    )
    args.base_compute = base_compute
    args._jetfire_k128_names = sorted(k128_names)
    if k128_names:
        logger.info("[jetfire] K128 forward, K32 dY, projections=%d names=%s",
                    summary.k128_projections, args._jetfire_k128_names)
    if summary.mode.startswith("bw_"):
        args._jetfire_backend = summary.mode
    else:
        args._jetfire_backend = "cuda" if not is_hip and is_jetfire_cuda_loaded() else "triton"
    logger.info(
        "[jetfire] mode=%s scope=%s scale_format=%s backward_scale_format=%s "
        "lora_patched=%d module_replaced=%d skipped=%d freed_base_bytes=%d packed_bytes=%d "
        "stochastic_rounding=%s fused_nonlinear=%s fused_modules=%d fused_producers=%d fused_write_fp=%d "
        "backend=%s",
        summary.mode, summary.scope, summary.scale_format, summary.backward_scale_format,
        summary.lora_patched, summary.module_replaced, summary.skipped,
        summary.freed_base_bytes, summary.packed_bytes,
        bool(getattr(args, "jetfire_stochastic_rounding", False)),
        bool(getattr(args, "jetfire_fused_nonlinear", False)),
        summary.fused_nonlinear_modules, summary.fused_nonlinear_producers, summary.fused_nonlinear_write_fp,
        args._jetfire_backend,
    )
    return True


def maybe_apply_composable_int8_base(args, network, *, unet=None, accelerator=None) -> bool:
    if normalize_base_compute(getattr(args, "base_compute", "bf16")) != "composable_int8":
        return False
    from library.quantization.composable_int8.training_wiring import (
        maybe_apply_composable_int8_base as _apply,
    )

    return _apply(args, network, unet=unet, accelerator=accelerator)


def maybe_apply_fp8_base(args, network, *, unet=None, accelerator=None) -> bool:
    base_compute = normalize_base_compute(getattr(args, "base_compute", "bf16"))
    recipe = FP8_BASE_RECIPES.get(base_compute)
    if recipe is None:
        return False

    from library.env import resolve_model_family
    from library.models.family_registry import get_model_family_spec
    from library.quantization import Fp8Linear, apply_fp8_to_training_model

    family = get_model_family_spec(resolve_model_family(args))
    if base_compute not in family.quantization.runtime_base_compute or unet is None:
        raise ValueError(f"{base_compute} requires a supported DiT module for {family.name}")
    if getattr(unet, "_qtip_family", None) or getattr(unet, "_mixed_nf4_family", None):
        raise ValueError("FP8 cannot pack QTIP or mixed-NF4 weights")
    unet.requires_grad_(False)
    summary = apply_fp8_to_training_model(
        unet, network, recipe=recipe, pack_device=getattr(accelerator, "device", None),
    )
    packed_layers = sum(isinstance(module, Fp8Linear) for module in unet.modules())
    if not packed_layers:
        raise ValueError(f"{base_compute} found no packable frozen DiT projections")
    stats = {
        "recipe": summary.recipe, "weights_dtype": "float8_e4m3fn", "scope": summary.scope,
        "packed_layers": packed_layers, "lora_patched": summary.lora_patched,
        "module_replaced": summary.module_replaced, "skipped": summary.skipped,
        "freed_base_bytes": summary.freed_base_bytes, "packed_bytes": summary.packed_bytes,
        "saved_bytes": summary.freed_base_bytes - summary.packed_bytes,
    }
    args.base_compute = base_compute
    args._fp8_metadata = {f"ss_fp8_{key}": str(value) for key, value in stats.items()}
    logger.info("[fp8] %s", " ".join(f"{key}={value}" for key, value in stats.items()))
    return True


def should_auto_enable_lora_fp32_compute(args, accelerator, net_kwargs: dict) -> bool:
    if "lora_fp32_compute" in net_kwargs:
        return False
    if getattr(args, "mixed_precision", None) != "fp16":
        return False
    if not torch.cuda.is_available():
        return False

    if is_rocm_backend():
        return False
    device = getattr(accelerator, "device", None)
    try:
        if device is not None and getattr(device, "type", None) == "cuda":
            capability = torch.cuda.get_device_capability(device)
        else:
            capability = torch.cuda.get_device_capability()
    except Exception:
        logger.warning(
            "could not read GPU compute capability; not auto-enabling "
            "lora_fp32_compute."
        )
        return False
    return capability == (7, 0)

__all__ = [
    "EXTRA_FORWARDED_TOP_LEVEL_ARGS",
    "NETWORK_KWARG_ALLOWLIST",
    "_ANIMA_DEFAULT_TARGET_FAMILIES",
    "_anima_lora_target_kwargs",
    "_krea2_lora_target_kwargs",
    "_z_image_lora_target_kwargs",
    "_moss_lora_target_kwargs",
    "_qwen_image_2_1_lora_target_kwargs",
    "_validate_lora_target_defaults",
    "maybe_enable_qtip_block_swap",
    "apply_train_batch_size_to_user_config",
    "validate_qwen_dataset_config",
    "maybe_enable_fp32_residual",
    "maybe_enable_nf4_dir1",
    "maybe_enable_krea2_attn_fp16",
    "maybe_apply_convrot_base",
    "maybe_apply_jetfire_base",
    "maybe_apply_composable_int8_base",
    "maybe_apply_fp8_base",
    "should_auto_enable_lora_fp32_compute",
]
