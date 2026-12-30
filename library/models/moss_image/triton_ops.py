"""MOSS-Image fusion configuration and compatibility wrappers for shared ops.

On HIP with Triton 3.3.x, DRAGON_MOSS_HIP_TRITON_FUSION=1 permits the
requested SiTU/norm kernels. For an off/all comparison, disable global DiT
fusion and clear MOSS_TRITON_FUSION so 'off' inherits no fused operations.
"""

from __future__ import annotations

from functools import cache
import logging
import os
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import triton

from library.ops import activations, norm_mod
from library.ops.fusion_config import effective_moss_fusion_flags
from library.runtime.device_backend import is_rocm_backend

logger = logging.getLogger(__name__)
MOSS_TRITON_FUSION_CHOICES = ("off", "all", "situ", "norm")
_OFF_ALIASES = frozenset({"0", "off", "false", ""})
_ALL_ALIASES = frozenset({"1", "on", "true", "all"})
_RUNTIME_FUSION_MODE: str | None = None


def normalize_moss_triton_fusion(value: str | bool | None) -> str:
    """Normalize config/env values into canonical ``off|all|situ|norm``."""
    if value is None or value is False:
        return "off"
    if value is True:
        return "all"
    raw = str(value).strip().lower()
    if raw in _OFF_ALIASES:
        return "off"
    if raw in _ALL_ALIASES:
        return "all"
    if raw in {"situ", "norm"}:
        return raw
    raise ValueError(f"Unsupported moss_triton_fusion={value!r}; expected off/all/situ/norm")


def set_moss_triton_fusion_mode(mode: str | bool | None) -> str | None:
    """Pin or clear the process-wide runtime override for MOSS Triton fusion."""
    global _RUNTIME_FUSION_MODE
    _RUNTIME_FUSION_MODE = None if mode is None else normalize_moss_triton_fusion(mode)
    return _RUNTIME_FUSION_MODE


def configure_moss_triton_fusion(config_mode: str | bool | None) -> str:
    """Apply configured ``moss_triton_fusion`` while keeping env fallback when ``off``."""
    normalized = normalize_moss_triton_fusion(config_mode)
    set_moss_triton_fusion_mode(normalized if normalized != "off" else None)
    return moss_triton_fusion_mode()


def _requested_fusion_mode() -> str:
    if _RUNTIME_FUSION_MODE is not None:
        return _RUNTIME_FUSION_MODE
    raw = os.environ.get("MOSS_TRITON_FUSION", "0")
    try:
        return normalize_moss_triton_fusion(raw)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported MOSS_TRITON_FUSION={raw!r}; expected 0/1/off/all/situ/norm"
        ) from exc


@cache
def _log_hip_fusion(mode: str, situ: bool, norm: bool, experimental: bool) -> None:
    # The flags are queried inside every block and during checkpoint replay.
    if experimental:
        logger.info(
            "[moss] HIP Triton %s: experimental DRAGON_MOSS_HIP_TRITON_FUSION=1, "
            "moss_triton_fusion=%s, effective situ=%s norm=%s.",
            triton.__version__, mode, situ, norm,
        )
        return
    logger.warning(
        "[moss] HIP Triton %s: moss_triton_fusion=%s, requested situ=%s norm=%s, effective=off. "
        "Using eager SiTU/norm to avoid CUDA libdevice.tanh and 8-warp reductions. "
        "DRAGON_MOSS_HIP_TRITON_FUSION=1 allows experimental kernels. "
        "Jetfire and global RoPE fusion are independent.",
        triton.__version__, mode, situ, norm,
    )


def _resolve_fusion() -> tuple[str, bool, bool]:
    mode = _requested_fusion_mode()
    # Apply the DTK guard after inheritance: local 'off' can enable global act/norm.
    situ, norm = effective_moss_fusion_flags(mode)
    if (situ or norm) and is_rocm_backend() and triton.__version__.startswith("3.3."):
        experimental = os.environ.get("DRAGON_MOSS_HIP_TRITON_FUSION", "").strip() == "1"
        _log_hip_fusion(mode, situ, norm, experimental)
        if not experimental:
            return "off", False, False
    return mode, situ, norm


def moss_triton_fusion_mode() -> str:
    """Return the local config/env mode after backend safety checks."""
    return _resolve_fusion()[0]


def situ_fusion_enabled() -> bool:
    """Whether fused SiTU-GLU is enabled."""
    return _resolve_fusion()[1]


def norm_fusion_enabled() -> bool:
    """Whether fused RMSNorm / RMSNorm+AdaLN modulation is enabled."""
    return _resolve_fusion()[2]


def build_span_sample_ids(spans: Sequence[Tuple[int, int]], device: torch.device) -> torch.Tensor:
    """Build a 1D int32 sample-index lookup for packed sequence tokens."""
    total_len = int(spans[-1][1]) if spans else 0
    sample_ids = torch.empty((total_len,), dtype=torch.int32, device=device)
    for sample_idx, (start, end) in enumerate(spans):
        sample_ids[start:end] = sample_idx
    return sample_ids


def fused_situ_glu(up_gate: torch.Tensor) -> torch.Tensor:
    """Compute MOSS SiTU-GLU directly on concatenated ``[hidden, gate]`` tensor."""
    if up_gate.shape[-1] % 2 != 0:
        raise ValueError(f"Expected even last dim for up_gate, got {up_gate.shape[-1]}")
    return activations.fused_situ_glu(up_gate)


def fused_rms_norm_mod(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    out_dtype: torch.dtype,
    sample_ids: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute fused ``RMSNorm(x) * (1 + scale) + shift`` and cast to ``out_dtype``."""
    return norm_mod.fused_rmsnorm_mod(
        x, weight, scale, shift, eps=eps, out_dtype=out_dtype, sample_ids=sample_ids
    )


def fast_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute RMSNorm via PyTorch native ``F.rms_norm`` on CUDA."""
    w = weight.to(x.dtype) if weight.dtype != x.dtype else weight
    return F.rms_norm(x, (x.shape[-1],), w, eps)
