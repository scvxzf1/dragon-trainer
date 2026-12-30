"""Training mixed-precision / VAE dtype policy helpers."""

from __future__ import annotations

import logging
from typing import Callable, Optional

import torch

logger = logging.getLogger(__name__)

CapabilityFn = Callable[[], tuple[int, int]]


def _default_get_capability() -> tuple[int, int]:
    return torch.cuda.get_device_capability()


def resolve_mixed_precision(
    args,
    *,
    get_capability: Optional[CapabilityFn] = None,
) -> None:
    """Back-write ``args.mixed_precision`` for pre-Ampere GPUs in place.

    Only acts when current value is ``bf16`` and GPU major < 8.
    Capability probe failure is fail-closed: keep bf16 and warn.

    Krea-2 with ``base_compute=nf4`` is exempt: its loader requires a bf16
    ``compute_dtype``, so rewriting to fp16 would make the NF4 base fail to
    load. The bf16 outer dtype carries the tiny gradients across layers;
    ``--nf4_dir1`` recovers fp16 tensor cores in the inner GEMM without
    touching ``compute_dtype``.
    """
    if getattr(args, "mixed_precision", None) != "bf16":
        return
    if not torch.cuda.is_available():
        return
    base_compute = str(getattr(args, "base_compute", "bf16") or "bf16").strip().lower()
    if base_compute == "nf4":
        from library.env import resolve_model_family
        from library.models.family_registry import get_model_family_spec

        spec = get_model_family_spec(resolve_model_family(args))
        if spec.vram_planner is not None and spec.vram_planner.supports_sm7x_nf4_dir1:
            logger.info(
                "Krea-2 base_compute=nf4 requires bf16 compute_dtype; skipping the "
                "sm<8 bf16->fp16 rewrite. Pass --nf4_dir1 to run the inner GEMM "
                "in fp16 tensor cores."
            )
            return

    probe = get_capability or _default_get_capability
    try:
        major, _minor = probe()
    except Exception:
        logger.warning(
            "could not read GPU compute capability; keeping --mixed_precision bf16."
        )
        return

    from library.runtime.device_backend import (
        device_supports_native_bf16,
        format_device_tag,
        is_rocm_backend,
    )

    if get_capability is None and is_rocm_backend():
        if device_supports_native_bf16():
            return
        args.mixed_precision = "fp16"
        tag = format_device_tag(capability=(major, _minor))
        try:
            setattr(
                args,
                "_mixed_precision_source",
                f"precision_policy:{tag} has no native bf16 (rewritten from bf16)",
            )
        except (AttributeError, TypeError) as exc:
            logger.warning(
                "could not write _mixed_precision_source on %s (%s: %s)",
                type(args).__name__,
                type(exc).__name__,
                exc,
            )
        logger.warning(
            "ROCm/HIP GPU %s has no native bf16 — auto-switching "
            "--mixed_precision from bf16 to fp16.",
            tag,
        )
        return

    if major < 8:
        args.mixed_precision = "fp16"
        # Remember *why* the value changed: the runtime identity record must not
        # present the launcher hint as the precision that was actually used.
        try:
            setattr(
                args,
                "_mixed_precision_source",
                f"precision_policy:sm_{major}{_minor}<8 has no native bf16 "
                "(rewritten from bf16)",
            )
        except (AttributeError, TypeError) as exc:
            logger.warning(
                "could not write _mixed_precision_source on %s (%s: %s)",
                type(args).__name__,
                type(exc).__name__,
                exc,
            )
        logger.warning(
            "GPU sm_%d%d has no native bf16 (bf16 autocast runs the slower "
            "fp32 emulation) — auto-switching --mixed_precision from bf16 to "
            "fp16. On pre-Ampere GPUs this switch applies whenever the value is "
            "bf16 (default or explicit); Ampere+ keeps bf16 natively.",
            major,
            _minor,
        )


def resolve_vae_dtype(
    args,
    weight_dtype: torch.dtype,
    *,
    get_capability: Optional[CapabilityFn] = None,
) -> torch.dtype:
    """Derive VAE dtype, forcing fp32 where fp16 decode is unsafe."""
    if getattr(args, "no_half_vae", False):
        return torch.float32
    if getattr(args, "half_vae", False):
        return weight_dtype
    if getattr(args, "mixed_precision", None) != "fp16":
        return weight_dtype
    if not torch.cuda.is_available():
        return weight_dtype

    probe = get_capability or _default_get_capability
    try:
        major, minor = probe()
    except Exception as exc:
        logger.warning(
            "could not read GPU compute capability while selecting the VAE dtype "
            "(%s); falling back to float32 for safe fp16 decoding.",
            exc,
        )
        return torch.float32

    from library.runtime.device_backend import (
        device_supports_native_bf16,
        is_rocm_backend,
    )

    if get_capability is None and is_rocm_backend():
        if device_supports_native_bf16():
            return weight_dtype
        logger.info(
            "ROCm/HIP GPU without native bf16 under fp16: forcing VAE to fp32 "
            "to avoid decode artifacts. Pass --half_vae to override."
        )
        return torch.float32

    if major < 8:
        logger.info(
            "pre-Ampere GPU (sm_%d%d) under fp16: forcing VAE to fp32 to avoid "
            "decode artifacts (花图/糊图). Pass --half_vae to allow half-precision "
            "VAE (not recommended).",
            major,
            minor,
        )
        return torch.float32
    return weight_dtype
