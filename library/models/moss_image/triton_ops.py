"""Opt-in Triton elementwise fusion kernels for MOSS-Image DiT blocks."""

from __future__ import annotations

import os
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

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
    if normalized != "off":
        set_moss_triton_fusion_mode(normalized)
        return normalized
    set_moss_triton_fusion_mode(None)
    return moss_triton_fusion_mode()


def moss_triton_fusion_mode() -> str:
    """Return active MOSS Triton fusion mode from runtime config or ``MOSS_TRITON_FUSION``."""
    if _RUNTIME_FUSION_MODE is not None:
        return _RUNTIME_FUSION_MODE
    raw = os.environ.get("MOSS_TRITON_FUSION", "0")
    try:
        return normalize_moss_triton_fusion(raw)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported MOSS_TRITON_FUSION={raw!r}; expected 0/1/off/all/situ/norm"
        ) from exc


def situ_fusion_enabled() -> bool:
    """Whether fused SiTU-GLU is enabled."""
    return moss_triton_fusion_mode() in {"all", "situ"}


def norm_fusion_enabled() -> bool:
    """Whether fused RMSNorm / RMSNorm+AdaLN modulation is enabled."""
    return moss_triton_fusion_mode() in {"all", "norm"}


def build_span_sample_ids(spans: Sequence[Tuple[int, int]], device: torch.device) -> torch.Tensor:
    """Build a 1D int32 sample-index lookup for packed sequence tokens."""
    total_len = int(spans[-1][1]) if spans else 0
    sample_ids = torch.empty((total_len,), dtype=torch.int32, device=device)
    for sample_idx, (start, end) in enumerate(spans):
        sample_ids[start:end] = sample_idx
    return sample_ids


@triton.jit
def _situ_glu_fwd_kernel(
    in_ptr,
    out_ptr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    offs = col_blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    in_base = row * (2 * D) + offs
    h = tl.load(in_ptr + in_base, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(in_ptr + in_base + D, mask=mask, other=0.0).to(tl.float32)
    a = 4.0 * libdevice.tanh(g / 4.0) * tl.sigmoid(g)
    b = 25.0 * libdevice.tanh(h / 25.0)
    out = a * b
    tl.store(out_ptr + row * D + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _situ_glu_bwd_kernel(
    dy_ptr,
    in_ptr,
    din_ptr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    offs = col_blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    in_base = row * (2 * D) + offs
    dy = tl.load(dy_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(in_ptr + in_base, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(in_ptr + in_base + D, mask=mask, other=0.0).to(tl.float32)
    t_g = libdevice.tanh(g / 4.0)
    s_g = tl.sigmoid(g)
    a = 4.0 * t_g * s_g
    t_h = libdevice.tanh(h / 25.0)
    b = 25.0 * t_h
    dh = dy * a * (1.0 - t_h * t_h)
    dg = dy * b * s_g * ((1.0 - t_g * t_g) + 4.0 * t_g * (1.0 - s_g))
    tl.store(din_ptr + in_base, dh.to(din_ptr.dtype.element_ty), mask=mask)
    tl.store(din_ptr + in_base + D, dg.to(din_ptr.dtype.element_ty), mask=mask)


class _FusedSituGlu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, up_gate: torch.Tensor) -> torch.Tensor:
        if up_gate.shape[-1] % 2 != 0:
            raise ValueError(f"Expected even last dim for up_gate, got {up_gate.shape[-1]}")
        up_gate = up_gate.contiguous()
        half = up_gate.shape[-1] // 2
        rows = up_gate.numel() // (2 * half)
        out = torch.empty((*up_gate.shape[:-1], half), dtype=up_gate.dtype, device=up_gate.device)
        block_size = 1024
        grid = (rows, triton.cdiv(half, block_size))
        _situ_glu_fwd_kernel[grid](up_gate, out, D=half, BLOCK_SIZE=block_size)
        ctx.save_for_backward(up_gate)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (up_gate,) = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        half = up_gate.shape[-1] // 2
        rows = up_gate.numel() // (2 * half)
        grad_in = torch.empty_like(up_gate)
        block_size = 1024
        grid = (rows, triton.cdiv(half, block_size))
        _situ_glu_bwd_kernel[grid](grad_out, up_gate, grad_in, D=half, BLOCK_SIZE=block_size)
        return grad_in


def fused_situ_glu(up_gate: torch.Tensor) -> torch.Tensor:
    """Compute MOSS SiTU-GLU directly on concatenated ``[hidden, gate]`` tensor."""
    return _FusedSituGlu.apply(up_gate)


@triton.jit
def _rms_norm_mod_fwd_kernel(
    x_ptr,
    w_ptr,
    scale_ptr,
    shift_ptr,
    sample_ids_ptr,
    y_ptr,
    rstd_ptr,
    L: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SAMPLE_IDS: tl.constexpr,
    eps: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x_row = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    w_row = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SAMPLE_IDS:
        sample_idx = tl.load(sample_ids_ptr + row).to(tl.int64)
    else:
        sample_idx = row // L
    sc_row = tl.load(scale_ptr + sample_idx * D + offs, mask=mask, other=0.0).to(tl.float32)
    sh_row = tl.load(shift_ptr + sample_idx * D + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x_row * x_row, axis=0) / D
    rstd = tl.rsqrt(mean_sq + eps)
    y_row = (x_row * rstd * w_row) * (1.0 + sc_row) + sh_row
    tl.store(y_ptr + row * D + offs, y_row.to(y_ptr.dtype.element_ty), mask=mask)
    tl.store(rstd_ptr + row, rstd)


@triton.jit
def _rms_norm_mod_bwd_dx_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    scale_ptr,
    sample_ids_ptr,
    rstd_ptr,
    dx_ptr,
    L: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SAMPLE_IDS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    dy_row = tl.load(dy_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    x_row = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    w_row = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    if HAS_SAMPLE_IDS:
        sample_idx = tl.load(sample_ids_ptr + row).to(tl.int64)
    else:
        sample_idx = row // L
    sc_row = tl.load(scale_ptr + sample_idx * D + offs, mask=mask, other=0.0).to(tl.float32)
    u = x_row * rstd
    g = dy_row * (w_row * (1.0 + sc_row))
    dot = tl.sum(g * u, axis=0) / D
    dx_row = rstd * (g - u * dot)
    tl.store(dx_ptr + row * D + offs, dx_row.to(dx_ptr.dtype.element_ty), mask=mask)


def _param_grads_rms_norm_mod(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift_dtype: torch.dtype,
    rstd: torch.Tensor,
    sample_ids: Optional[torch.Tensor],
    needs_grad: tuple[bool, bool, bool],
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    need_w, need_sc, need_sh = needs_grad
    bsz, seq_len, dim = x.shape
    rows = bsz * seq_len
    dy_2d = dy.reshape(rows, dim).float()
    u = x.reshape(rows, dim).float() * rstd[:, None]
    if sample_ids is None:
        s_ids = torch.arange(bsz, device=x.device, dtype=torch.int64).repeat_interleave(seq_len)
    else:
        s_ids = sample_ids.to(torch.int64)
    batch_mods = scale.shape[0]
    d_w = d_sc = d_sh = None
    if need_w:
        sc_rows = scale[s_ids].float()
        d_w = (dy_2d * u * (1.0 + sc_rows)).sum(dim=0).to(weight.dtype)
    if need_sc:
        term = dy_2d * u * weight.float()[None, :]
        d_sc = torch.zeros((batch_mods, dim), dtype=torch.float32, device=x.device)
        d_sc.index_add_(0, s_ids, term)
        d_sc = d_sc.to(scale.dtype)
    if need_sh:
        d_sh = torch.zeros((batch_mods, dim), dtype=torch.float32, device=x.device)
        d_sh.index_add_(0, s_ids, dy_2d)
        d_sh = d_sh.to(shift_dtype)
    return d_w, d_sc, d_sh


class _FusedRmsNormMod(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        out_dtype: torch.dtype,
        sample_ids: Optional[torch.Tensor],
        eps: float,
    ) -> torch.Tensor:
        x = x.contiguous()
        weight = weight.contiguous()
        scale = scale.contiguous()
        shift = shift.contiguous()
        if sample_ids is not None:
            sample_ids = sample_ids.contiguous()
        _, seq_len, dim = x.shape
        rows = x.numel() // dim
        block_d = triton.next_power_of_2(dim)
        y = torch.empty_like(x, dtype=out_dtype)
        rstd = torch.empty((rows,), dtype=torch.float32, device=x.device)
        dummy_ids = sample_ids if sample_ids is not None else x
        _rms_norm_mod_fwd_kernel[(rows,)](
            x, weight, scale, shift, dummy_ids, y, rstd,
            L=seq_len, D=dim, BLOCK_D=block_d,
            HAS_SAMPLE_IDS=sample_ids is not None, eps=eps,
        )
        ctx.eps = eps
        ctx.shift_dtype = shift.dtype
        ctx.save_for_backward(x, weight, scale, rstd, sample_ids)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, scale, rstd, sample_ids = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        _, seq_len, dim = x.shape
        rows = x.numel() // dim
        block_d = triton.next_power_of_2(dim)
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x)
            dummy_ids = sample_ids if sample_ids is not None else x
            _rms_norm_mod_bwd_dx_kernel[(rows,)](
                grad_out, x, weight, scale, dummy_ids, rstd, dx,
                L=seq_len, D=dim, BLOCK_D=block_d,
                HAS_SAMPLE_IDS=sample_ids is not None,
            )
        d_w = d_sc = d_sh = None
        if any(ctx.needs_input_grad[1:4]):
            d_w, d_sc, d_sh = _param_grads_rms_norm_mod(
                grad_out, x, weight, scale, ctx.shift_dtype, rstd, sample_ids, ctx.needs_input_grad[1:4]
            )
        return dx, d_w, d_sc, d_sh, None, None, None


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
    return _FusedRmsNormMod.apply(x, weight, scale, shift, out_dtype, sample_ids, eps)


def fast_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute RMSNorm via PyTorch native ``F.rms_norm`` on CUDA."""
    w = weight.to(x.dtype) if weight.dtype != x.dtype else weight
    return F.rms_norm(x, (x.shape[-1],), w, eps)
