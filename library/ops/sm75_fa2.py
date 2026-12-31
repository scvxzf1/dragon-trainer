"""Eager autograd bridge for the SM75 FP16 BSHD self-attention kernels."""
from __future__ import annotations

import math
import os

import torch

from library.anima.selective_checkpoint import _self_sdpa_mode
from library.models.moss_image import sm75_fa2_bwd as _bwd
from library.models.moss_image import sm75_fa2_fwd as _fwd


def can_use_sm75_fa2_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    qkv_format: str = "bshd",
    attn_mask: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    causal: bool = False,
    scale: float | None = None,
) -> bool:
    """Check metadata and kernel availability before materializing fused QKV views."""
    if (
        not q.is_cuda or qkv_format != "bshd" or causal is not False
        or attn_mask is not None or bias is not None
        or not isinstance(dropout_p, (float, int)) or dropout_p != 0
        or _self_sdpa_mode.get() is not None  # SAC must intercept PyTorch SDPA.
        or os.environ.get("DRAGON_SM75_FA2_FWD") == "0"
    ):
        return False
    if scale is not None and (
        not isinstance(scale, (float, int)) or not math.isclose(scale, 1 / math.sqrt(128))
    ):
        return False
    if q.ndim != 4 or q.is_nested:
        return False
    batch, seq, heads, dim = q.shape
    if dim != 128 or not 0 < batch * heads <= 65535 or not 0 < seq <= 2**31 - 65:
        return False
    for tensor in (q, k, v):
        if (
            tensor.device != q.device or tensor.dtype != torch.float16
            or tensor.layout != torch.strided or tensor.is_nested
            or tensor.shape != q.shape or tensor.is_neg()
        ):
            return False
    needs_grad = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
    if needs_grad and os.environ.get("DRAGON_SM75_FA2_BWD") == "0":
        return False
    try:
        if torch.cuda.get_device_capability(q.device) != (7, 5):
            return False
    except (AssertionError, RuntimeError, ValueError):
        return False
    # contiguous() realigns strided views, but returns an offset contiguous view as-is.
    if any(t.is_contiguous() and t.data_ptr() % 16 for t in (q, k, v)):
        return False
    # The public kernel predicates require packed inputs and (for backward) LSE.
    # Probe the same lazy loaders here so a missing toolchain still permits SDPA.
    return _fwd._build_or_load_lib() is not None and (
        not needs_grad or _bwd._build_or_load_lib() is not None
    )


class _Sm75FA2Op(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_bshd, k_bshd, v_bshd):
        q, k, v = q_bshd.contiguous(), k_bshd.contiguous(), v_bshd.contiguous()
        out, lse = _fwd.sm75_fa2_fwd(q, k, v)
        ctx.save_for_backward(q, k, v, out, lse)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        q, k, v, out, lse = ctx.saved_tensors
        if grad_out.is_neg() or (grad_out.is_contiguous() and grad_out.data_ptr() % 16):
            grad_out = grad_out.clone(memory_format=torch.contiguous_format)
        else:
            grad_out = grad_out.contiguous()
        if not _bwd.can_use_sm75_fa2_bwd(q, k, v, out, lse, grad_out):
            raise RuntimeError(
                "SM75 FA2 backward unavailable after SM75 FA2 forward. "
                "Keep DRAGON_SM75_FA2_BWD=1 through backward or set DRAGON_SM75_FA2_FWD=0 before forward."
            )
        dq, dk, dv = _bwd.sm75_fa2_bwd(grad_out, q, k, v, out, lse)
        need_q, need_k, need_v = ctx.needs_input_grad
        return dq if need_q else None, dk if need_k else None, dv if need_v else None


def sm75_fa2_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Run an eligible non-causal self-attention call, preserving BSHD layout."""
    return _Sm75FA2Op.apply(q, k, v)
