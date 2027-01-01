"""Fused normalization, modulation, and residual operators."""

from __future__ import annotations

import os
import subprocess
import warnings
from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from library.runtime.device_backend import is_rocm_backend

_BW_ERRORS = (ImportError, OSError, RuntimeError, ValueError, AttributeError, subprocess.SubprocessError)


@triton.jit
def _sample(IDS, row, TOKENS: tl.constexpr):
    if IDS is not None:
        return tl.load(IDS + row).to(tl.int32)
    return row // TOKENS


@triton.jit
def _gate(GATE, offsets, mask, TANH_GATE: tl.constexpr):
    gate = tl.load(GATE + offsets, mask, other=0).to(tl.float32)
    if TANH_GATE:
        gate = 2.0 * tl.sigmoid(2.0 * gate) - 1.0
    return gate


@triton.jit
def _norm_mod_fwd(X, W, BIAS, SCALE, SHIFT, IDS, Y, STATS, OUT, GATE, X_NEXT,
                  D: tl.constexpr, BLOCK_D: tl.constexpr, TOKENS: tl.constexpr,
                  RMS: tl.constexpr, EPS: tl.constexpr, WEIGHT_OFFSET: tl.constexpr,
                  SCALE_OFFSET: tl.constexpr, TOKEN_GATE: tl.constexpr, TANH_GATE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    offsets = row * D + col
    mods = _sample(IDS, row, TOKENS) * D + col
    x = tl.load(X + offsets, mask, other=0).to(tl.float32)
    if OUT is not None:
        gate = _gate(GATE, offsets if TOKEN_GATE else mods, mask, TANH_GATE)
        out = tl.load(OUT + offsets, mask, other=0).to(tl.float32)
        residual = (x + gate * out).to(X_NEXT.dtype.element_ty)
        tl.store(X_NEXT + offsets, residual, mask=mask)
        x = residual.to(tl.float32)
    if RMS:
        centered = x
    else:
        mean = tl.sum(x, 0) / D
        centered = tl.where(mask, x - mean, 0.0)
        tl.store(STATS + row * 2 + 1, mean)
    inv = tl.rsqrt(tl.sum(centered * centered, 0) / D + EPS)
    tl.store(STATS + row * (1 if RMS else 2), inv)
    z = centered * inv
    if W is not None:
        z *= tl.load(W + col, mask, other=0).to(tl.float32) + WEIGHT_OFFSET
    if BIAS is not None:
        z += tl.load(BIAS + col, mask, other=0).to(tl.float32)
    if SCALE is not None:
        z *= SCALE_OFFSET + tl.load(SCALE + mods, mask, other=0).to(tl.float32)
    if SHIFT is not None:
        z += tl.load(SHIFT + mods, mask, other=0).to(tl.float32)
    tl.store(Y + offsets, z.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _norm_grad(grad, z, inv, D: tl.constexpr, RMS: tl.constexpr):
    projection = tl.sum(grad * z, 0) / D
    if not RMS:
        grad -= tl.sum(grad, 0) / D
    return inv * (grad - z * projection)


@triton.jit
def _gate_grad(DG, offsets, mask, local, gate, TANH_GATE: tl.constexpr):
    if TANH_GATE:
        local *= 1.0 - gate * gate
    tl.store(DG + offsets, local, mask=mask)


@triton.jit
def _norm_mod_bwd_dx(X, W, BIAS, SCALE, IDS, STATS, DY, DX, DW, DB, DS,
                     OUT, GATE, DX_NEXT, DOUT, DG, D: tl.constexpr, BLOCK_D: tl.constexpr,
                     TOKENS: tl.constexpr, RMS: tl.constexpr, WEIGHT_OFFSET: tl.constexpr,
                     SCALE_OFFSET: tl.constexpr, TOKEN_GATE: tl.constexpr, TANH_GATE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    offsets = row * D + col
    mods = _sample(IDS, row, TOKENS) * D + col
    x = tl.load(X + offsets, mask, other=0).to(tl.float32)
    inv = tl.load(STATS + row * (1 if RMS else 2))
    if not RMS:
        mean = tl.load(STATS + row * 2 + 1)
        x = tl.where(mask, x - mean, 0.0)
    z = x * inv
    dy = tl.load(DY + offsets, mask, other=0).to(tl.float32)
    if W is not None:
        weight = tl.load(W + col, mask, other=0).to(tl.float32) + WEIGHT_OFFSET
    else:
        weight = 1.0
    if DS is not None:
        weighted = z * weight
        if BIAS is not None:
            weighted += tl.load(BIAS + col, mask, other=0).to(tl.float32)
        tl.store(DS + offsets, dy * weighted, mask=mask)
    if SCALE is not None:
        dy *= SCALE_OFFSET + tl.load(SCALE + mods, mask, other=0).to(tl.float32)
    if DW is not None:
        tl.store(DW + offsets, dy * z, mask=mask)
    if DB is not None:
        tl.store(DB + offsets, dy, mask=mask)
    grad = _norm_grad(dy * weight, z, inv, D, RMS)
    if DX_NEXT is not None:
        grad += tl.load(DX_NEXT + offsets, mask, other=0).to(tl.float32)
    if DX is not None:
        tl.store(DX + offsets, grad.to(DX.dtype.element_ty), mask=mask)
    if GATE is not None:
        gate = _gate(GATE, offsets if TOKEN_GATE else mods, mask, TANH_GATE)
        if DOUT is not None:
            tl.store(DOUT + offsets, (grad * gate).to(DOUT.dtype.element_ty), mask=mask)
        if DG is not None:
            out = tl.load(OUT + offsets, mask, other=0).to(tl.float32)
            _gate_grad(DG, offsets, mask, grad * out, gate, TANH_GATE)


@triton.jit
def _residual_fwd(X, OUT, W, GATE, IDS, Y, INV, D: tl.constexpr, BLOCK_D: tl.constexpr,
                  TOKENS: tl.constexpr, TOKEN_GATE: tl.constexpr, TANH_GATE: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    offsets = row * D + col
    sample = row if TOKEN_GATE else _sample(IDS, row, TOKENS)
    gate = _gate(GATE, sample * D + col, mask, TANH_GATE)
    x = tl.load(X + offsets, mask, other=0).to(tl.float32)
    out = tl.load(OUT + offsets, mask, other=0).to(tl.float32)
    if INV is not None:
        inv = tl.rsqrt(tl.sum(out * out, 0) / D + EPS)
        tl.store(INV + row, inv)
        out *= inv
        if W is not None:
            out *= tl.load(W + col, mask, other=0).to(tl.float32)
    tl.store(Y + offsets, (x + gate * out).to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _residual_bwd(DY, OUT, W, GATE, IDS, INV, DOUT, DW, DG, D: tl.constexpr,
                  BLOCK_D: tl.constexpr, TOKENS: tl.constexpr, TOKEN_GATE: tl.constexpr, TANH_GATE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    offsets = row * D + col
    sample = row if TOKEN_GATE else _sample(IDS, row, TOKENS)
    gate = _gate(GATE, sample * D + col, mask, TANH_GATE)
    dy = tl.load(DY + offsets, mask, other=0).to(tl.float32)
    grad = dy * gate
    if INV is not None:
        inv = tl.load(INV + row)
        normalized = tl.load(OUT + offsets, mask, other=0).to(tl.float32) * inv
        if DW is not None:
            tl.store(DW + offsets, grad * normalized, mask=mask)
        branch = normalized
        if W is not None:
            weight = tl.load(W + col, mask, other=0).to(tl.float32)
            grad *= weight
            branch *= weight
        grad = _norm_grad(grad, normalized, inv, D, True)
    elif DG is not None:
        branch = tl.load(OUT + offsets, mask, other=0).to(tl.float32)
    if DOUT is not None:
        tl.store(DOUT + offsets, grad.to(DOUT.dtype.element_ty), mask=mask)
    if DG is not None:
        _gate_grad(DG, offsets, mask, dy * branch, gate, TANH_GATE)


def _rows(x: torch.Tensor) -> tuple[int, int, int]:
    if x.ndim < 2:
        raise ValueError("x must have at least two dimensions")
    return x.numel() // x.shape[-1], x.shape[-1], x.numel() // (x.shape[0] * x.shape[-1])


def _mod_shape(x: torch.Tensor, mod: torch.Tensor, sample_ids: Optional[torch.Tensor]) -> None:
    rows, dim, _ = _rows(x)
    if mod.shape[-1] != dim or mod.ndim not in (2, 3) or (mod.ndim == 3 and mod.shape[1] != 1):
        raise ValueError("modulation must have shape [B, D] or [B, 1, D]")
    if sample_ids is None:
        if mod.shape[0] != x.shape[0]:
            raise ValueError("modulation batch must match x batch")
    elif sample_ids.numel() != rows:
        raise ValueError("sample_ids must have one entry per flattened token")


def _rmsnorm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float, weight_offset: float) -> torch.Tensor:
    x_fp32 = x.float()
    y = x_fp32 * torch.rsqrt(x_fp32.square().mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * (weight.float() + weight_offset)
    return y.to(x.dtype)


def _modulation_rows(x: torch.Tensor, value: torch.Tensor, sample_ids: Optional[torch.Tensor]) -> torch.Tensor:
    flat = value.reshape(value.shape[0], value.shape[-1])
    if sample_ids is not None:
        return flat.index_select(0, sample_ids.reshape(-1).long()).reshape_as(x)
    return flat.reshape(x.shape[0], *([1] * (x.ndim - 2)), x.shape[-1])


def _contiguous(value):
    return None if value is None else value.contiguous()


def _num_warps(device: torch.device, width: int, *, reduction: bool = True) -> int:
    # Preserve the original cutoff: forward passes padded BLOCK_D, backward passes D.
    default = 8 if width >= 2048 else 4
    if not reduction or not is_rocm_backend() or device.type != "cuda" or width > 8192:
        return default
    if os.getenv("DRAGON_HIP_WARP_TUNE") == "0":
        return default
    try:
        props = torch.cuda.get_device_properties(device)
    except (AssertionError, RuntimeError):
        return default
    if getattr(props, "warp_size", None) != 64:
        return default
    # Use one wave for short rows and four for wider blocks up to 8192 (D=6144 padded).
    return 1 if width <= 2048 else 4


def _launch_args(x, *, reduction=True, has_ids: bool = False):
    rows, dim, tokens = _rows(x)
    # Single-sample batches (rows == tokens) always map every row to sample 0, and packed batches read IDS.
    # Pin TOKENS to a constant power-of-two so multi-resolution datasets do not recompile per resolution.
    if (has_ids or rows == tokens) and rows < (1 << 30):
        tokens = 1 << 30
    block_d = triton.next_power_of_2(dim)
    warps = _num_warps(x.device, block_d, reduction=reduction)
    return rows, dict(D=dim, BLOCK_D=block_d, TOKENS=tokens, num_warps=warps)


def _partial(x, needed):
    return torch.empty(x.shape, dtype=torch.float32, device=x.device) if needed else None


def _sum_weight(local, param):
    if local is None:
        return None
    return local.view(-1, local.shape[-1]).sum(0).view_as(param).to(param.dtype)


def _sum_mod(local, shape, dtype, ids):
    if local is None:
        return None
    dim = shape[-1]
    if ids is None:
        result = local.reshape(shape[0], -1, dim).sum(dim=1, dtype=torch.float32)
    else:
        result = torch.zeros((shape[0], dim), device=local.device, dtype=torch.float32)
        result.index_add_(0, ids.reshape(-1).long(), local.reshape(-1, dim).float())
    return result.view(shape).to(dtype)


def _sum_gate(local, gate, ids, token_gate):
    if local is None:
        return None
    if token_gate:
        return local.to(gate.dtype)
    return _sum_mod(local, gate.shape, gate.dtype, ids)


class _NormMod(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, scale, shift, eps, out_dtype, rms,
                weight_offset, scale_offset, sample_ids):
        x2 = x.contiguous()
        rows, args = _launch_args(x2, has_ids=sample_ids is not None)
        ids = _contiguous(sample_ids)
        dummy = x2
        stats = torch.empty((rows, 1 if rms else 2), device=x.device, dtype=torch.float32)
        output = torch.empty(x.shape, device=x.device, dtype=out_dtype or x.dtype)
        weight_arg = _contiguous(weight)
        bias_arg = _contiguous(bias)
        scale_arg = scale.reshape(-1, args["D"]).contiguous() if scale is not None else None
        shift_arg = shift.reshape(-1, args["D"]).contiguous() if shift is not None else None
        _norm_mod_fwd[(rows,)](x2.view(rows, args["D"]), weight_arg, bias_arg, scale_arg, shift_arg,
            ids, output.view(rows, args["D"]), stats,
            None, None, None, **args, RMS=rms, EPS=eps, WEIGHT_OFFSET=weight_offset,
            SCALE_OFFSET=scale_offset, TOKEN_GATE=False, TANH_GATE=False)
        ctx.save_for_backward(x2, weight_arg if weight is not None else dummy,
            bias_arg if bias is not None else dummy, scale_arg if scale is not None else dummy,
            shift_arg if shift is not None else dummy,
            ids if ids is not None else dummy, stats)
        ctx.has_weight, ctx.has_bias, ctx.has_scale = weight is not None, bias is not None, scale is not None
        ctx.rms, ctx.weight_offset, ctx.scale_offset = rms, weight_offset, scale_offset
        ctx.weight_shape = None if weight is None else weight.shape
        ctx.bias_shape = None if bias is None else bias.shape
        ctx.scale_shape = None if scale is None else scale.shape
        ctx.shift_shape = None if shift is None else shift.shape
        ctx.has_shift, ctx.has_ids, ctx.tokens = shift is not None, ids is not None, args["TOKENS"]
        ctx.dim, ctx.input_shape = args["D"], x.shape
        return output

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, bias, scale, shift, ids, stats = ctx.saved_tensors
        rows, dim = _rows(x)[:2]
        ids_arg = ids if ctx.has_ids else None
        dy = grad_out.contiguous()
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        dw_local = _partial(x, ctx.has_weight and ctx.needs_input_grad[1])
        db_local = _partial(x, ctx.has_bias and ctx.needs_input_grad[2])
        ds_local = _partial(x, ctx.has_scale and ctx.needs_input_grad[3])
        dh_local = _partial(x, ctx.has_shift and ctx.needs_input_grad[4])
        _norm_mod_bwd_dx[(rows,)](x.view(rows, dim), weight if ctx.has_weight else None,
            bias if ctx.has_bias else None, scale if ctx.has_scale else None, ids_arg, stats,
            dy.view(rows, dim), dx, dw_local, db_local, ds_local,
            None, None, None, None, None, dim, triton.next_power_of_2(dim), ctx.tokens, ctx.rms,
            ctx.weight_offset if ctx.rms else 0.0, ctx.scale_offset,
            False, False, num_warps=_num_warps(x.device, dim))
        dw = _sum_weight(dw_local, weight) if dw_local is not None else None
        db = _sum_weight(db_local, bias) if db_local is not None else None
        ds = _sum_mod(ds_local, ctx.scale_shape, scale.dtype, ids if ctx.has_ids else None) if ds_local is not None else None
        dh = _sum_mod(dy, ctx.shift_shape, shift.dtype, ids if ctx.has_ids else None) if ctx.has_shift and ctx.needs_input_grad[4] else None
        return dx, dw, db, ds, dh, None, None, None, None, None, None


class _BWNormModQuant(torch.autograd.Function):
    """Frozen MOSS RMSNorm + modulation, optionally after a gated residual."""

    @staticmethod
    def forward(ctx, x, out, gate, weight, scale, shift, sample_ids):
        from . import bw_hip_norm_quant as bw

        x = x.contiguous()
        weight, scale, shift = weight.contiguous(), scale.contiguous(), shift.contiguous()
        ids = _contiguous(sample_ids)
        x_next = None
        if out is None:
            result = bw.bw_norm_mod_quant_rw_bf16(x, weight, scale, shift, sample_ids=ids, emit_y=True)
        else:
            gate = gate.contiguous()
            result = bw.bw_res_gate_norm_mod_quant_rw_bf16(
                x, out.contiguous(), gate, weight, scale, shift, sample_ids=ids, emit_y=True,
            )
            x_next = result.x_next
        # Only the BF16 activation carries gradients. No quantized buffers or
        # residual branch are needed for the frozen-parameter Triton backward.
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(result.q_y, result.s_y)
        ctx.save_for_backward(x if x_next is None else x_next, weight, scale, gate, ids, result.stats)
        return x_next, result.y_bf16, result.q_y, result.s_y

    @staticmethod
    def backward(ctx, dx_next, dy, _dq, _ds):
        x, weight, scale, gate, ids, stats = ctx.saved_tensors
        rows, dim, tokens = _rows(x)
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        dout = torch.empty_like(x) if ctx.needs_input_grad[1] else None
        dy = torch.zeros_like(x) if dy is None else dy.contiguous()
        _norm_mod_bwd_dx[(rows,)](
            x, weight, None, scale, ids, stats, dy, dx, None, None, None,
            None, gate, _contiguous(dx_next), dout, None,
            dim, triton.next_power_of_2(dim), tokens, True, 0.0, 1.0, False, False,
            num_warps=_num_warps(x.device, dim),
        )
        return dx, dout, None, None, None, None, None


def bw_frozen_norm_mod_quant(x, weight, scale, shift, *, out=None, gate=None, sample_ids=None):
    """Return (optional residual, Y, Q, S) or None to keep the caller's original path."""
    if (not x.is_cuda or not is_rocm_backend() or x.dtype != torch.bfloat16
            or (out is None) != (gate is None) or (out is not None and out.dtype != x.dtype)
            or any(t.requires_grad or t.dtype != x.dtype for t in (weight, scale, shift, gate) if t is not None)):
        return None
    try:
        return _BWNormModQuant.apply(x, out, gate, weight, scale, shift, sample_ids)
    except _BW_ERRORS as exc:
        warnings.warn(f"BW norm quant unavailable, using original modulation: {exc}", RuntimeWarning)
        return None


class _ResidualGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, out, gate, sample_ids, tanh_gate, token_gate):
        rows, args = _launch_args(x, reduction=False, has_ids=sample_ids is not None)
        out2 = out.contiguous()
        gate2 = gate.contiguous() if token_gate else gate.reshape(-1, args["D"]).contiguous()
        ids = _contiguous(sample_ids)
        y = None
        if (not tanh_gate and not token_gate and x.dtype == out.dtype == gate.dtype == torch.bfloat16
                and x.is_cuda and is_rocm_backend() and os.environ.get("DRAGON_BW_HIP_FUSE_RESIDUAL", "0") == "1"):
            try:
                from .bw_hip_norm_quant import bw_res_gate_fwd_bf16

                y = bw_res_gate_fwd_bf16(x.contiguous(), out2, gate2, sample_ids=ids)
            except _BW_ERRORS as exc:
                warnings.warn(f"BW residual unavailable, falling back to Triton: {exc}", RuntimeWarning)
        ctx.bw_residual = y is not None
        if y is None:
            y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
            _residual_fwd[(rows,)](x.contiguous().view(rows, args["D"]), out2.view(rows, args["D"]),
                None, gate2.view(-1, args["D"]), ids, y.view(rows, args["D"]), None,
                args["D"], args["BLOCK_D"], args["TOKENS"], token_gate, tanh_gate, 1e-6,
                num_warps=args["num_warps"])
        # Only dgate reads the branch. Frozen gates need just its output metadata.
        ctx.save_for_backward(out2 if ctx.needs_input_grad[2] else None, gate2, ids)
        ctx.rows, ctx.dim, ctx.tokens = rows, args["D"], args["TOKENS"]
        ctx.tanh_gate, ctx.token_gate = tanh_gate, token_gate
        ctx.x_dtype = x.dtype
        ctx.out_shape, ctx.out_dtype = out.shape, out.dtype
        ctx.gate_shape, ctx.gate_dtype = gate.shape, gate.dtype
        return y

    @staticmethod
    def backward(ctx, grad_out):
        out, gate, ids = ctx.saved_tensors
        rows, dim = ctx.rows, ctx.dim
        dx = grad_out if ctx.needs_input_grad[0] and grad_out.dtype == ctx.x_dtype else (
            grad_out.to(ctx.x_dtype) if ctx.needs_input_grad[0] else None)
        if ctx.bw_residual:
            if not (ctx.needs_input_grad[1] or ctx.needs_input_grad[2]):
                return dx, None, None, None, None, None
            try:
                from .bw_hip_norm_quant import bw_res_gate_bwd_bf16

                grad = bw_res_gate_bwd_bf16(
                    grad_out.contiguous(), gate, out, sample_ids=ids, need_gate_grad=ctx.needs_input_grad[2],
                )
                dg = grad.dgate.view(ctx.gate_shape).to(ctx.gate_dtype) if grad.dgate is not None else None
                return dx, grad.dout if ctx.needs_input_grad[1] else None, dg, None, None, None
            except _BW_ERRORS as exc:
                warnings.warn(f"BW residual backward unavailable, falling back to Triton: {exc}", RuntimeWarning)
        dout = grad_out.new_empty(ctx.out_shape, dtype=ctx.out_dtype) if ctx.needs_input_grad[1] else None
        dg_local = _partial(out, ctx.needs_input_grad[2] and not ctx.token_gate)
        dg = torch.empty(ctx.gate_shape, device=out.device, dtype=ctx.gate_dtype) if ctx.needs_input_grad[2] and ctx.token_gate else None
        _residual_bwd[(rows,)](grad_out.contiguous().view(rows, dim), out.view(rows, dim) if out is not None else None,
            None, gate, ids, None, dout.view(rows, dim) if dout is not None else None,
            None, dg_local if dg_local is not None else dg, dim,
            triton.next_power_of_2(dim), ctx.tokens, ctx.token_gate, ctx.tanh_gate,
            num_warps=_num_warps(grad_out.device, dim, reduction=False))
        if dg_local is not None:
            dg = _sum_mod(dg_local, ctx.gate_shape, ctx.gate_dtype, ids)
        return dx, dout, dg, None, None, None


class _ResidualGateRmsNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, out, weight, gate, eps, tanh_gate):
        rows, args = _launch_args(x)
        out2 = out.contiguous()
        weight_arg = _contiguous(weight)
        gate2 = gate.reshape(-1, args["D"]).contiguous()
        y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        inv = torch.empty((rows,), device=x.device, dtype=torch.float32)
        _residual_fwd[(rows,)](x.contiguous().view(rows, args["D"]), out2.view(rows, args["D"]),
            weight_arg, gate2, None, y.view(rows, args["D"]), inv,
            args["D"], args["BLOCK_D"], args["TOKENS"], False, tanh_gate, eps,
            num_warps=args["num_warps"])
        ctx.save_for_backward(out2, weight_arg if weight is not None else out2, gate2, inv)
        ctx.has_weight, ctx.tanh_gate, ctx.tokens = weight is not None, tanh_gate, args["TOKENS"]
        ctx.rows, ctx.dim, ctx.x_shape, ctx.x_dtype = rows, args["D"], x.shape, x.dtype
        ctx.gate_shape, ctx.gate_dtype = gate.shape, gate.dtype
        ctx.weight_shape = None if weight is None else weight.shape
        return y

    @staticmethod
    def backward(ctx, grad_out):
        out, weight, gate, inv = ctx.saved_tensors
        rows, dim = ctx.rows, ctx.dim
        dx = grad_out if ctx.needs_input_grad[0] and grad_out.dtype == ctx.x_dtype else (
            grad_out.to(ctx.x_dtype) if ctx.needs_input_grad[0] else None)
        dout = torch.empty(out.shape, device=out.device, dtype=out.dtype) if ctx.needs_input_grad[1] else None
        dw_local = _partial(out, ctx.has_weight and ctx.needs_input_grad[2])
        dg_local = _partial(out, ctx.needs_input_grad[3])
        if dout is not None or dw_local is not None or dg_local is not None:
            _residual_bwd[(rows,)](grad_out.contiguous().view(rows, dim), out.view(rows, dim),
                weight if ctx.has_weight else None, gate, None, inv, dout.view(rows, dim) if dout is not None else None,
                dw_local, dg_local,
                dim, triton.next_power_of_2(dim), ctx.tokens, False, ctx.tanh_gate,
                num_warps=_num_warps(out.device, dim))
        return dx, dout, _sum_weight(dw_local, weight), _sum_mod(dg_local, ctx.gate_shape, ctx.gate_dtype, None), None, None


class _ResidualGateNormMod(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, out, gate, weight, scale, shift, bias, eps, is_rms,
                weight_offset, scale_offset, out_dtype, sample_ids, tanh_gate):
        rows, args = _launch_args(x, has_ids=sample_ids is not None)
        ids = _contiguous(sample_ids)
        out2 = out.contiguous()
        weight_arg = _contiguous(weight)
        bias_arg = _contiguous(bias)
        scale_arg = scale.reshape(-1, args["D"]).contiguous()
        shift_arg = shift.reshape(-1, args["D"]).contiguous() if shift is not None else None
        token_gate = gate.shape == x.shape
        gate_arg = gate.contiguous() if token_gate else gate.reshape(-1, args["D"]).contiguous()
        dummy = x
        x_next = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        y_next = torch.empty(x.shape, device=x.device, dtype=out_dtype or x.dtype)
        stats = torch.empty((rows, 1 if is_rms else 2), device=x.device, dtype=torch.float32)
        _norm_mod_fwd[(rows,)](x.contiguous().view(rows, args["D"]), weight_arg, bias_arg,
            scale_arg, shift_arg, ids, y_next.view(rows, args["D"]), stats, out2.view(rows, args["D"]),
            gate_arg.view(-1, args["D"]), x_next.view(rows, args["D"]),
            **args, RMS=is_rms, EPS=eps, WEIGHT_OFFSET=weight_offset, SCALE_OFFSET=scale_offset,
            TOKEN_GATE=token_gate, TANH_GATE=tanh_gate)
        ctx.save_for_backward(x_next, out2, gate_arg, weight_arg if weight is not None else dummy,
            scale_arg, shift_arg if shift is not None else dummy,
            bias_arg if bias is not None else dummy, ids if ids is not None else dummy, stats)
        ctx.has_weight, ctx.has_shift, ctx.has_bias = weight is not None, shift is not None, bias is not None
        ctx.has_ids, ctx.is_rms, ctx.tanh_gate, ctx.token_gate = ids is not None, is_rms, tanh_gate, token_gate
        ctx.weight_offset, ctx.scale_offset = weight_offset, scale_offset
        ctx.weight_shape, ctx.scale_shape = None if weight is None else weight.shape, scale.shape
        ctx.shift_shape, ctx.bias_shape = None if shift is None else shift.shape, None if bias is None else bias.shape
        ctx.gate_shape, ctx.gate_dtype = gate.shape, gate.dtype
        ctx.tokens, ctx.dim, ctx.x_shape = args["TOKENS"], args["D"], x.shape
        return x_next, y_next

    @staticmethod
    def backward(ctx, dx_next, dy_next):
        x_next, out, gate, weight, scale, shift, bias, ids, stats = ctx.saved_tensors
        rows, dim = _rows(x_next)[:2]
        dy = torch.zeros(x_next.shape, device=x_next.device, dtype=x_next.dtype) if dy_next is None else dy_next.contiguous()
        upstream = torch.zeros(x_next.shape, device=x_next.device, dtype=x_next.dtype) if dx_next is None else dx_next.contiguous()
        needs = ctx.needs_input_grad
        dx = torch.empty(x_next.shape, device=x_next.device, dtype=x_next.dtype) if needs[0] else None
        dout = torch.empty(out.shape, device=out.device, dtype=out.dtype) if needs[1] else None
        dg_local = _partial(out, needs[2] and not ctx.token_gate)
        dg = torch.empty(ctx.gate_shape, device=out.device, dtype=ctx.gate_dtype) if needs[2] and ctx.token_gate else None
        dw_local = _partial(out, ctx.has_weight and needs[3])
        ds_local = _partial(out, needs[4])
        db_local = _partial(out, ctx.has_bias and needs[6])
        _norm_mod_bwd_dx[(rows,)](x_next.view(rows, dim), weight if ctx.has_weight else None,
            bias if ctx.has_bias else None, scale, ids if ctx.has_ids else None, stats,
            dy.view(rows, dim), dx, dw_local, db_local, ds_local, out.view(rows, dim), gate,
            upstream.view(rows, dim), dout.view(rows, dim) if dout is not None else None, dg_local if dg_local is not None else dg,
            dim, triton.next_power_of_2(dim), ctx.tokens, ctx.is_rms,
            ctx.weight_offset if ctx.is_rms else 0.0, ctx.scale_offset, ctx.token_gate,
            ctx.tanh_gate, num_warps=_num_warps(x_next.device, dim))
        dweight = _sum_weight(dw_local, weight) if dw_local is not None else None
        dbias = _sum_weight(db_local, bias) if db_local is not None else None
        dscale = _sum_mod(ds_local, ctx.scale_shape, scale.dtype, ids if ctx.has_ids else None) if ds_local is not None else None
        dshift = _sum_mod(dy, ctx.shift_shape, shift.dtype, ids if ctx.has_ids else None) if ctx.has_shift and needs[5] else None
        dgate = _sum_mod(dg_local, ctx.gate_shape, ctx.gate_dtype, ids if ctx.has_ids else None) if dg_local is not None else dg
        return dx, dout, dgate, dweight, dscale, dshift, dbias, None, None, None, None, None, None, None


def fused_rmsnorm(x: torch.Tensor, weight: Optional[torch.Tensor] = None, eps: float = 1e-6,
                  weight_offset: float = 0.0) -> torch.Tensor:
    if not x.is_cuda:
        return _rmsnorm(x, weight, eps, weight_offset)
    return _NormMod.apply(x, weight, None, None, None, eps, None, True, weight_offset, 1.0, None)


def fused_rmsnorm_mod(x: torch.Tensor, weight: Optional[torch.Tensor], scale: torch.Tensor,
                      shift: Optional[torch.Tensor] = None, eps: float = 1e-6,
                      out_dtype: Optional[torch.dtype] = None, sample_ids: Optional[torch.Tensor] = None,
                      scale_offset: float = 1.0, weight_offset: float = 0.0) -> torch.Tensor:
    if not x.is_cuda:
        y = _rmsnorm(x, weight, eps, weight_offset) * (scale_offset + _modulation_rows(x, scale, sample_ids).to(x.dtype))
        return (y + _modulation_rows(x, shift, sample_ids).to(x.dtype) if shift is not None else y).to(out_dtype or x.dtype)
    _mod_shape(x, scale, sample_ids)
    return _NormMod.apply(x, weight, None, scale, shift, eps, out_dtype, True, weight_offset, scale_offset, sample_ids)


def fused_layernorm_mod(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor,
                        weight: Optional[torch.Tensor] = None, bias: Optional[torch.Tensor] = None,
                        eps: float = 1e-6, out_dtype: Optional[torch.dtype] = None,
                        scale_offset: float = 1.0) -> torch.Tensor:
    if not x.is_cuda:
        y = F.layer_norm(x, (x.shape[-1],), weight, bias, eps)
        return (y * (scale_offset + _modulation_rows(x, scale, None)) + _modulation_rows(x, shift, None)).to(out_dtype or x.dtype)
    _mod_shape(x, scale, None)
    return _NormMod.apply(x, weight, bias, scale, shift, eps, out_dtype, False, 0.0, scale_offset, None)


def fused_residual_gate(x: torch.Tensor, out: torch.Tensor, gate: torch.Tensor,
                        sample_ids: Optional[torch.Tensor] = None, tanh_gate: bool = False) -> torch.Tensor:
    token_gate = gate.shape == x.shape
    if not x.is_cuda:
        g = gate if token_gate else _modulation_rows(x, gate, sample_ids)
        return x + (g.tanh() if tanh_gate else g) * out
    return _ResidualGate.apply(x, out, gate, sample_ids, tanh_gate, token_gate)


def fused_residual_gate_rmsnorm(x: torch.Tensor, out: torch.Tensor, weight: Optional[torch.Tensor],
                                gate: torch.Tensor, eps: float = 1e-6,
                                tanh_gate: bool = True) -> torch.Tensor:
    if not x.is_cuda:
        return fused_residual_gate(x, _rmsnorm(out, weight, eps, 0.0), gate, tanh_gate=tanh_gate)
    return _ResidualGateRmsNorm.apply(x, out, weight, gate, eps, tanh_gate)


def fused_residual_gate_norm_mod(x: torch.Tensor, out: torch.Tensor, gate: torch.Tensor,
                                 norm_weight: Optional[torch.Tensor], scale: torch.Tensor,
                                 shift: Optional[torch.Tensor] = None, *, eps: float = 1e-6,
                                 is_rms: bool = True, norm_bias: Optional[torch.Tensor] = None,
                                 weight_offset: float = 0.0, scale_offset: float = 1.0,
                                 out_dtype: Optional[torch.dtype] = None,
                                 sample_ids: Optional[torch.Tensor] = None,
                                 tanh_gate: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.is_cuda:
        activated = gate.tanh() if tanh_gate else gate
        x_next = x + _modulation_rows(x, activated, sample_ids) * out if gate.shape != x.shape else x + activated * out
        if is_rms:
            normalized = _rmsnorm(x_next, norm_weight, eps, weight_offset)
        else:
            normalized = F.layer_norm(x_next, (x.shape[-1],), norm_weight, norm_bias, eps)
        y_next = normalized * (scale_offset + _modulation_rows(x, scale, sample_ids))
        if shift is not None:
            y_next = y_next + _modulation_rows(x, shift, sample_ids)
        return x_next, y_next.to(out_dtype or x.dtype)
    _mod_shape(x, scale, sample_ids)
    if shift is not None:
        _mod_shape(x, shift, sample_ids)
    return _ResidualGateNormMod.apply(x, out, gate, norm_weight, scale, shift, norm_bias,
        eps, is_rms, weight_offset, scale_offset, out_dtype, sample_ids, tanh_gate)
