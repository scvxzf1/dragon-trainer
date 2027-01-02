"""Thin training-lifecycle wiring for opt-in Composable INT8."""
from __future__ import annotations

import logging
from typing import Any

import torch

from library.config.normalize import (
    COMPOSABLE_INT8_DEFAULTS,
    normalize_base_compute,
    parse_bool,
    resolve_composable_int8_weight_cache_dir,
)
from library.env import resolve_model_family
from library.models.family_registry import get_model_family_spec
from library.runtime.device_backend import is_rocm_backend

logger = logging.getLogger("library.training.bootstrap")

_PRECOMPILE_HANDLE_ATTR = "_composable_int8_precompile_handle"
_TRITON_GEMM_BACKENDS = frozenset({"triton_rowwise", "triton_groupwise"})


def _opt_str(args: Any, key: str) -> str:
    return str(getattr(args, key, COMPOSABLE_INT8_DEFAULTS[key]) or COMPOSABLE_INT8_DEFAULTS[key]).strip().lower()


def _opt_int(args: Any, key: str) -> int:
    raw = getattr(args, key, COMPOSABLE_INT8_DEFAULTS[key])
    if raw is None:
        return int(COMPOSABLE_INT8_DEFAULTS[key])
    return int(raw)


def _opt_bool(args: Any, key: str) -> bool:
    return parse_bool(getattr(args, key, COMPOSABLE_INT8_DEFAULTS[key]), bool(COMPOSABLE_INT8_DEFAULTS[key]))


def _infer_precompile_lora_spec(args: Any, *, fuse_lora: bool) -> tuple[int, bool]:
    if not fuse_lora:
        return 0, True
    if (
        parse_bool(getattr(args, "use_lokr", False), False)
        or parse_bool(getattr(args, "use_loha", False), False)
        or parse_bool(getattr(args, "dim_from_weights", False), False)
    ):
        return 0, True
    raw_dim = getattr(args, "network_dim", 16)
    try:
        lora_rank = int(16 if raw_dim is None else raw_dim)
    except (TypeError, ValueError):
        return 0, True
    if not 1 <= lora_rank <= 64:
        return 0, True
    raw_alpha = getattr(args, "network_alpha", None)
    try:
        alpha = float(lora_rank if raw_alpha is None else raw_alpha)
    except (TypeError, ValueError):
        return lora_rank, True
    return lora_rank, alpha == float(lora_rank)


def maybe_start_composable_int8_precompile(
    args: Any,
    weight_dtype: torch.dtype,
    accelerator: Any,
    *,
    family: str,
):
    """Kick off async Triton warmup during DiT loading when eligible."""
    if normalize_base_compute(getattr(args, "base_compute", "bf16")) != "composable_int8":
        return None
    if not _opt_bool(args, "composable_int8_async_precompile"):
        return None
    if parse_bool(getattr(args, "torch_compile", False), False) or is_rocm_backend():
        return None
    raw_device = getattr(accelerator, "device", None)
    if raw_device is None:
        return None
    device = torch.device(raw_device)
    if device.type != "cuda":
        return None

    from . import resolve_backend
    from ._precompile import moss_sm86_precompile_tasks, start_precompile_async

    backend = _opt_str(args, "composable_int8_backend")
    try:
        resolved = resolve_backend(backend, device)
    except (ValueError, RuntimeError, OSError):
        return None
    if resolved != "triton_rowwise" or family != "moss_image":
        return None
    try:
        capability = torch.cuda.get_device_capability(device)
    except Exception:  # noqa: BLE001 - leave hardware rejection to apply/compat checks
        return None
    if capability < (8, 0):
        return None

    lora_rank, scale_is_one = _infer_precompile_lora_spec(
        args,
        fuse_lora=_opt_bool(args, "composable_int8_fuse_lora"),
    )
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    tasks = moss_sm86_precompile_tasks(
        lora_rank=lora_rank,
        hadamard_group=_opt_int(args, "composable_int8_hadamard_group"),
        wt_mode=_opt_str(args, "composable_int8_wt_mode"),
        stochastic_dy=_opt_bool(args, "composable_int8_stochastic_dy"),
        sr_mode=_opt_str(args, "composable_int8_sr_mode"),
        dtype=weight_dtype,
        scale_is_one=scale_is_one,
        has_bias=False,
        device_idx=device_idx,
    )
    handle = start_precompile_async(tasks, max_workers=2)
    setattr(args, _PRECOMPILE_HANDLE_ATTR, handle)
    logger.info(
        "[composable_int8] async precompile started: family=%s tasks=%d lora_rank=%d scale_is_one=%s",
        family,
        len(tasks),
        lora_rank,
        scale_is_one,
    )
    return handle


_FAST_LOAD_FAMILIES = frozenset({"krea2_raw", "moss_image"})
_DENSE_INIT_NETWORK_ARG_KEYS = frozenset({"pissa", "corda", "energy_eq", "train_base", "unfreeze_base", "unfrozen"})


def _uses_dense_weight_adapter_init(args: Any) -> bool:
    if (
        parse_bool(getattr(args, "use_lokr", False), False)
        or parse_bool(getattr(args, "use_loha", False), False)
        or parse_bool(getattr(args, "energy_eq_enabled", False), False)
        or parse_bool(getattr(args, "train_base", False), False)
    ):
        return True
    if str(getattr(args, "down_init", "") or "").strip().lower() == "weight_svd":
        return True
    net_args = getattr(args, "network_args", None) or ()
    items = net_args.items() if isinstance(net_args, dict) else (
        (str(item).partition("=")[0], str(item).partition("=")[2]) for item in net_args
    )
    for raw_k, raw_v in items:
        k = str(raw_k).strip().lower()
        v = str(raw_v).strip().lower()
        if k == "down_init" and v == "weight_svd":
            return True
        if k in _DENSE_INIT_NETWORK_ARG_KEYS and parse_bool(v, False):
            return True
    return False


def maybe_prepare_composable_int8_fast_load(
    args: Any,
    weight_dtype: torch.dtype,
    accelerator: Any,
    *,
    family: str,
):
    """Prepare a verified zero-full-float-load plan on warm weight-cache hits."""
    if normalize_base_compute(getattr(args, "base_compute", "bf16")) != "composable_int8":
        return None
    if family not in _FAST_LOAD_FAMILIES:
        return None
    if parse_bool(getattr(args, "torch_compile", False), False) or is_rocm_backend():
        return None
    if _uses_dense_weight_adapter_init(args):
        return None
    try:
        cache_dir = resolve_composable_int8_weight_cache_dir(
            getattr(args, "composable_int8_weight_cache_dir", "")
        )
    except ValueError:
        return None
    if not cache_dir:
        return None
    source_path = getattr(args, "pretrained_model_name_or_path", None)
    if not source_path:
        return None
    raw_device = getattr(accelerator, "device", None)
    device = torch.device(raw_device) if raw_device is not None else torch.device("cpu")
    from . import resolve_backend
    from ._fast_load import prepare_fast_load_plan

    try:
        backend = resolve_backend(_opt_str(args, "composable_int8_backend"), device)
    except (ValueError, RuntimeError, OSError):
        return None
    group = _opt_int(args, "composable_int8_group_size") if backend == "triton_groupwise" else 0
    square = backend == "tilelang_k32"
    hadamard_group = _opt_int(args, "composable_int8_hadamard_group")
    plan = prepare_fast_load_plan(
        cache_dir,
        source_path,
        weight_dtype=weight_dtype,
        hadamard_group=hadamard_group,
        group=group,
        square=square,
    )
    if plan is not None:
        logger.info(
            "[composable_int8] fast-load cache hit: family=%s slot=%s/%s skipped_layers=%d",
            family,
            plan.key.model_id[:12],
            plan.key.spec_slug,
            len(plan.layer_specs),
        )
    return plan


def cleanup_composable_int8_precompile(args: Any) -> float:
    """Wait for and clear any attached async precompile handle."""
    handle = getattr(args, _PRECOMPILE_HANDLE_ATTR, None)
    if handle is None:
        return 0.0
    setattr(args, _PRECOMPILE_HANDLE_ATTR, None)
    return float(handle.wait(ignore_errors=True))


def _validate_cuda_backend(backend: str, wt_mode: str, device: torch.device) -> str:
    from . import resolve_backend

    cap = torch.cuda.get_device_capability(device)
    if cap < (7, 5):
        raise ValueError(f"Composable INT8 requires SM75+ CUDA (got SM{cap[0]}{cap[1]})")
    if cap < (8, 0) and backend in _TRITON_GEMM_BACKENDS:
        raise ValueError(
            f"backend={backend!r} requires SM80+ CUDA (got SM{cap[0]}{cap[1]}); "
            "use 'auto', 'cublaslt_int8', or 'int_mm' on SM75"
        )
    resolved = resolve_backend(backend, device)
    if resolved == "cublaslt_int8" and wt_mode == "none":
        raise ValueError("cublaslt_int8 requires wt_mode='scratch' or 'prepacked'")
    return resolved


def maybe_apply_composable_int8_base(args: Any, network: Any, *, unet: Any = None, accelerator: Any = None) -> bool:
    """Pack frozen main-block Linears with Composable INT8 after adapter apply_to."""
    base_compute = normalize_base_compute(getattr(args, "base_compute", "bf16"))
    if base_compute != "composable_int8":
        cleanup_composable_int8_precompile(args)
        return False

    wait_ms = 0.0
    try:
        family = get_model_family_spec(resolve_model_family(args))
        if "composable_int8" not in family.quantization.runtime_base_compute:
            raise ValueError(
                f"composable_int8 is not supported for model_family={family.name!r} "
                f"(supported: {sorted(family.quantization.runtime_base_compute)})."
            )
        if unet is None:
            raise ValueError("Composable INT8 requires the DiT module to pack frozen base weights.")
        if getattr(unet, "_qtip_family", None) or getattr(unet, "_mixed_nf4_family", None):
            raise ValueError("Composable INT8 cannot pack QTIP or mixed-NF4 weights")
        if is_rocm_backend():
            raise ValueError("ROCm/HIP support for base_compute=composable_int8 is not yet validated")

        backend = _opt_str(args, "composable_int8_backend")
        wt_mode = _opt_str(args, "composable_int8_wt_mode")
        hadamard_group = _opt_int(args, "composable_int8_hadamard_group")
        group_size = _opt_int(args, "composable_int8_group_size")
        stochastic_dy = _opt_bool(args, "composable_int8_stochastic_dy")
        sr_mode = _opt_str(args, "composable_int8_sr_mode")
        fuse_producers = _opt_bool(args, "composable_int8_fuse_producers")
        fuse_lora = _opt_bool(args, "composable_int8_fuse_lora")
        weight_cache_dir = resolve_composable_int8_weight_cache_dir(
            getattr(args, "composable_int8_weight_cache_dir", "")
        )

        raw_device = getattr(accelerator, "device", None)
        pack_device = torch.device(raw_device) if raw_device is not None else torch.device("cpu")
        if pack_device.type == "cuda":
            _validate_cuda_backend(backend, wt_mode, pack_device)
        elif backend == "cublaslt_int8" and wt_mode == "none":
            raise ValueError("cublaslt_int8 requires wt_mode='scratch' or 'prepacked'")

        from . import apply_composable_int8_to_model

        unet.requires_grad_(False)
        summary = apply_composable_int8_to_model(
            unet,
            network,
            backend=backend,
            wt_mode=wt_mode,
            stochastic_dy=stochastic_dy,
            group_size=group_size,
            hadamard_group=hadamard_group,
            fuse_producers=fuse_producers,
            pack_device=pack_device,
            fuse_lora=fuse_lora,
            sr_mode=sr_mode,
            weight_cache_dir=weight_cache_dir,
            source_path=getattr(args, "pretrained_model_name_or_path", None),
        )
    finally:
        wait_ms = cleanup_composable_int8_precompile(args)

    args.base_compute = "composable_int8"
    args._composable_int8_metadata = {
        "ss_composable_int8_backend": summary.backend,
        "ss_composable_int8_wt_mode": summary.wt_mode,
        "ss_composable_int8_hadamard_group": str(hadamard_group),
        "ss_composable_int8_group_size": str(group_size),
        "ss_composable_int8_stochastic_dy": str(stochastic_dy).lower(),
        "ss_composable_int8_sr_mode": sr_mode,
        "ss_composable_int8_fuse_producers": str(fuse_producers).lower(),
        "ss_composable_int8_fuse_lora": str(fuse_lora).lower(),
        "ss_composable_int8_packed_layers": str(summary.layer_count),
        "ss_composable_int8_producers_fused": str(summary.producers_fused),
        "ss_composable_int8_weight_bytes": str(summary.weight_bytes),
        "ss_composable_int8_weight_cache_hit": str(summary.weight_cache_hit).lower(),
        "ss_composable_int8_block_swap": str(summary.block_swap).lower(),
        "ss_composable_int8_fast_load": str(summary.fast_load).lower(),
    }
    logger.info(
        "[composable_int8] backend=%s wt_mode=%s h=%d group=%d sr=%s(%s) "
        "fuse_producers=%s(%d/%d) fuse_lora=%s block_swap=%s fast_load=%s layers=%d weight_bytes=%d "
        "wt_bytes=%d scratch_bytes=%d cache_hit=%s pack_ms=%.1f precompile_wait_ms=%.1f",
        summary.backend,
        summary.wt_mode,
        hadamard_group,
        group_size,
        stochastic_dy,
        sr_mode,
        fuse_producers,
        summary.producers_fused,
        summary.producers_skipped,
        fuse_lora,
        summary.block_swap,
        summary.fast_load,
        summary.layer_count,
        summary.weight_bytes,
        summary.wt_bytes,
        summary.scratch_bytes,
        summary.weight_cache_hit,
        summary.pack_ms,
        wait_ms,
    )
    return True
