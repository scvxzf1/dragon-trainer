"""Fused normalization, modulation, and residual operators."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _norm_mod_fwd(X, W, BIAS, SCALE, SHIFT, IDS, Y, STATS, ROWS: tl.constexpr,
                  D: tl.constexpr, BLOCK_D: tl.constexpr, TOKENS: tl.constexpr,
                  RMS: tl.constexpr, HAS_WEIGHT: tl.constexpr, HAS_BIAS: tl.constexpr,
                  HAS_SCALE: tl.constexpr, HAS_SHIFT: tl.constexpr,
                  HAS_IDS: tl.constexpr, EPS: tl.constexpr, WEIGHT_OFFSET: tl.constexpr,
                  SCALE_OFFSET: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    x = tl.load(X + row * D + col, mask, other=0).to(tl.float32)
    if RMS:
        mean = tl.sum(x * x, 0) / D
        inv = tl.rsqrt(mean + EPS)
        z = x * inv
    else:
        mean = tl.sum(x, 0) / D
        centered = x - mean
        inv = tl.rsqrt(tl.sum(centered * centered, 0) / D + EPS)
        z = centered * inv
    if HAS_WEIGHT:
        w = tl.load(W + col, mask, other=0).to(tl.float32)
        if RMS:
            z = z * (w + WEIGHT_OFFSET)
        else:
            z = z * w
    if HAS_BIAS:
        z += tl.load(BIAS + col, mask, other=0).to(tl.float32)
    if HAS_SCALE:
        if HAS_IDS:
            sample = tl.load(IDS + row).to(tl.int32)
        else:
            sample = row // TOKENS
        s = tl.load(SCALE + sample * D + col, mask, other=0).to(tl.float32)
        z = z * (SCALE_OFFSET + s)
    if HAS_SHIFT:
        if HAS_IDS:
            sample = tl.load(IDS + row).to(tl.int32)
        else:
            sample = row // TOKENS
        z += tl.load(SHIFT + sample * D + col, mask, other=0).to(tl.float32)
    tl.store(Y + row * D + col, z, mask=mask)
    tl.store(STATS + row * 2, mean if not RMS else 0.0)
    tl.store(STATS + row * 2 + 1, inv)


@triton.jit
def _residual_fwd(X, OUT, GATE, IDS, Y, ROWS: tl.constexpr, D: tl.constexpr,
                  BLOCK_D: tl.constexpr, TOKENS: tl.constexpr, GATE_MODE: tl.constexpr,
                  HAS_IDS: tl.constexpr, TANH_GATE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    if GATE_MODE == 2:
        gate = tl.load(GATE + row * D + col, mask, other=0).to(tl.float32)
    else:
        if HAS_IDS:
            sample = tl.load(IDS + row).to(tl.int32)
        else:
            sample = row // TOKENS
        gate = tl.load(GATE + sample * D + col, mask, other=0).to(tl.float32)
    if TANH_GATE:
        gate = 2.0 * tl.sigmoid(2.0 * gate) - 1.0
    x = tl.load(X + row * D + col, mask, other=0).to(tl.float32)
    out = tl.load(OUT + row * D + col, mask, other=0).to(tl.float32)
    tl.store(Y + row * D + col, x + gate * out, mask=mask)


@triton.jit
def _residual_rms_fwd(X, OUT, W, GATE, Y, INV, ROWS: tl.constexpr, D: tl.constexpr,
                      BLOCK_D: tl.constexpr, TOKENS: tl.constexpr, HAS_WEIGHT: tl.constexpr,
                      TANH_GATE: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    x = tl.load(X + row * D + col, mask, other=0).to(tl.float32)
    out = tl.load(OUT + row * D + col, mask, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(out * out, 0) / D + EPS)
    normalized = out * inv
    if HAS_WEIGHT:
        normalized *= tl.load(W + col, mask, other=0).to(tl.float32)
    gate = tl.load(GATE + (row // TOKENS) * D + col, mask, other=0).to(tl.float32)
    if TANH_GATE:
        gate = 2.0 * tl.sigmoid(2.0 * gate) - 1.0
    tl.store(Y + row * D + col, (x + gate * normalized).to(Y.dtype.element_ty), mask=mask)
    tl.store(INV + row, inv)


def _rows(x: torch.Tensor) -> tuple[int, int, int]:
    if x.ndim < 2:
        raise ValueError("x must have at least two dimensions")
    return x.numel() // x.shape[-1], x.shape[-1], x.numel() // (x.shape[0] * x.shape[-1])


def _mod_shape(x: torch.Tensor, mod: torch.Tensor, sample_ids: Optional[torch.Tensor]) -> tuple[int, int, int]:
    rows, dim, tokens = _rows(x)
    if mod.shape[-1] != dim or mod.ndim not in (2, 3) or (mod.ndim == 3 and mod.shape[1] != 1):
        raise ValueError("modulation must have shape [B, D] or [B, 1, D]")
    if sample_ids is None:
        if mod.shape[0] != x.shape[0]:
            raise ValueError("modulation batch must match x batch")
    elif sample_ids.numel() != rows:
        raise ValueError("sample_ids must have one entry per flattened token")
    return rows, dim, tokens


def _rmsnorm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float, weight_offset: float) -> torch.Tensor:
    y = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * (weight.float() + weight_offset)
    return y.to(x.dtype)


def _modulation_rows(x: torch.Tensor, value: torch.Tensor, sample_ids: Optional[torch.Tensor]) -> torch.Tensor:
    flat = value.reshape(value.shape[0], value.shape[-1])
    if sample_ids is not None:
        return flat.index_select(0, sample_ids.long()).reshape(*x.shape[:-1], x.shape[-1])
    return flat.reshape(x.shape[0], *([1] * (x.ndim - 2)), x.shape[-1])


class _FusedNormMod(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, scale, shift, eps, out_dtype, rms, weight_offset, scale_offset, sample_ids):
        rows, dim, tokens = _rows(x)
        if scale is not None:
            _mod_shape(x, scale, sample_ids)
        x_flat = x.contiguous().view(rows, dim)
        dummy = x
        ids = sample_ids.contiguous() if sample_ids is not None else dummy
        weight_arg = weight.contiguous() if weight is not None else dummy
        bias_arg = bias.contiguous() if bias is not None else dummy
        scale_arg = scale.reshape(-1, dim).contiguous() if scale is not None else dummy
        shift_arg = shift.reshape(-1, dim).contiguous() if shift is not None else dummy
        y = torch.empty((rows, dim), device=x.device, dtype=torch.float32)
        stats = torch.empty((rows, 2), device=x.device, dtype=torch.float32)
        _norm_mod_fwd[(rows,)](x_flat, weight_arg, bias_arg, scale_arg, shift_arg, ids,
            y, stats, rows, dim, triton.next_power_of_2(dim), tokens, rms,
            weight is not None, bias is not None, scale is not None, shift is not None,
            sample_ids is not None, eps, weight_offset, scale_offset)
        output = y.to(out_dtype or x.dtype).view_as(x)
        ctx.save_for_backward(x, weight_arg, bias_arg, scale_arg, shift_arg, ids, stats)
        ctx.has_weight, ctx.has_bias = weight is not None, bias is not None
        ctx.has_scale, ctx.has_shift = scale is not None, shift is not None
        ctx.has_ids, ctx.rms, ctx.eps = sample_ids is not None, rms, eps
        ctx.weight_offset, ctx.scale_offset = weight_offset, scale_offset
        ctx.weight_shape = None if weight is None else weight.shape
        ctx.bias_shape = None if bias is None else bias.shape
        ctx.scale_shape = None if scale is None else scale.shape
        ctx.shift_shape = None if shift is None else shift.shape
        ctx.tokens, ctx.dim, ctx.input_shape = tokens, dim, x.shape
        return output

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, bias, scale, shift, ids, stats = ctx.saved_tensors
        rows, dim = x.numel() // ctx.dim, ctx.dim
        x2, dy = x.reshape(rows, dim).float(), grad_out.reshape(rows, dim).float()
        mean, inv = stats[:, :1], stats[:, 1:2]
        z = (x2 - mean) * inv if not ctx.rms else x2 * inv
        if ctx.has_weight:
            w = weight.float() + (ctx.weight_offset if ctx.rms else 0.0)
            z_weighted = z * w
        else:
            w, z_weighted = 1.0, z
        if ctx.has_bias:
            z_weighted = z_weighted + bias.float()
        if ctx.has_scale:
            mod_ids = ids.long() if ctx.has_ids else torch.arange(rows, device=x.device) // ctx.tokens
            sc = scale.float().index_select(0, mod_ids)
            factor = ctx.scale_offset + sc
            dy_norm = dy * factor
        else:
            mod_ids, factor, dy_norm = None, 1.0, dy
        dx = None
        if ctx.needs_input_grad[0]:
            g = dy_norm * w
            if ctx.rms:
                dx2 = inv * (g - z * (g * z).mean(dim=-1, keepdim=True))
            else:
                dx2 = inv * (g - g.mean(dim=-1, keepdim=True) - z * (g * z).mean(dim=-1, keepdim=True))
            dx = dx2.reshape(ctx.input_shape).to(x.dtype)
        dw = db = ds = dh = None
        if ctx.has_weight and ctx.needs_input_grad[1]:
            dw = (dy_norm * z).sum(0).reshape(ctx.weight_shape).to(weight.dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = (dy_norm).sum(0).reshape(ctx.bias_shape).to(bias.dtype)
        if ctx.has_scale and ctx.needs_input_grad[3]:
            ds = torch.zeros_like(scale, dtype=torch.float32).reshape(-1, dim)
            ds.index_add_(0, mod_ids, dy * z_weighted)
            ds = ds.reshape(ctx.scale_shape).to(scale.dtype)
        if ctx.has_shift and ctx.needs_input_grad[4]:
            dh = torch.zeros_like(shift, dtype=torch.float32).reshape(-1, dim)
            dh.index_add_(0, mod_ids, dy)
            dh = dh.reshape(ctx.shift_shape).to(shift.dtype)
        return dx, dw, db, ds, dh, None, None, None, None, None, None


class _FusedResidualGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, out, gate, sample_ids, tanh_gate, gate_mode):
        rows, dim, tokens = _rows(x)
        ids = sample_ids.contiguous() if sample_ids is not None else out
        y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        _residual_fwd[(rows,)](x.contiguous().view(rows, dim), out.contiguous().view(rows, dim),
            gate.contiguous().view(-1, dim), ids, y.view(rows, dim), rows, dim,
            triton.next_power_of_2(dim), tokens, gate_mode, sample_ids is not None, tanh_gate)
        ctx.save_for_backward(out, gate, ids)
        ctx.has_ids, ctx.tanh_gate, ctx.gate_mode = sample_ids is not None, tanh_gate, gate_mode
        ctx.tokens, ctx.rows, ctx.dim = tokens, rows, dim
        ctx.x_shape, ctx.x_dtype = x.shape, x.dtype
        return y

    @staticmethod
    def backward(ctx, grad_out):
        out, gate, ids = ctx.saved_tensors
        rows, dim = ctx.rows, ctx.dim
        dy, out2 = grad_out.reshape(rows, dim).float(), out.reshape(rows, dim).float()
        if ctx.gate_mode == 2:
            g = gate.reshape(rows, dim).float()
            index = None
        else:
            index = ids.long() if ctx.has_ids else torch.arange(rows, device=out.device) // ctx.tokens
            g = gate.reshape(-1, dim).float().index_select(0, index)
        activated = g.tanh() if ctx.tanh_gate else g
        dx = dy.reshape(ctx.x_shape).to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
        dout = (dy * activated).reshape_as(out).to(out.dtype) if ctx.needs_input_grad[1] else None
        dg = None
        if ctx.needs_input_grad[2]:
            local = dy * out2
            if ctx.tanh_gate:
                local = local * (1 - activated.square())
            if index is None:
                dg = local.reshape_as(gate)
            else:
                dg = torch.zeros_like(gate, dtype=torch.float32).reshape(-1, dim)
                dg.index_add_(0, index, local)
                dg = dg.reshape_as(gate)
            dg = dg.to(gate.dtype)
        return dx, dout, dg, None, None, None


class _FusedResidualGateRmsNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, out, weight, gate, eps, tanh_gate):
        rows, dim, tokens = _rows(x)
        weight_arg = weight.contiguous() if weight is not None else out
        y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        inv = torch.empty((rows,), device=x.device, dtype=torch.float32)
        _residual_rms_fwd[(rows,)](x.contiguous().view(rows, dim), out.contiguous().view(rows, dim),
            weight_arg, gate.contiguous().view(-1, dim), y.view(rows, dim), inv,
            rows, dim, triton.next_power_of_2(dim), tokens, weight is not None, tanh_gate, eps)
        ctx.save_for_backward(out, weight_arg, gate, inv)
        ctx.has_weight, ctx.tanh_gate, ctx.tokens = weight is not None, tanh_gate, tokens
        ctx.rows, ctx.dim = rows, dim
        ctx.x_shape, ctx.x_dtype = x.shape, x.dtype
        ctx.weight_shape = None if weight is None else weight.shape
        return y

    @staticmethod
    def backward(ctx, grad_out):
        out, weight, gate, inv = ctx.saved_tensors
        rows, dim = ctx.rows, ctx.dim
        dy, out2 = grad_out.reshape(rows, dim).float(), out.reshape(rows, dim).float()
        normalized = out2 * inv[:, None]
        w = weight.float() if ctx.has_weight else 1.0
        z = normalized * w
        gate2 = gate.reshape(-1, dim).float()
        index = torch.arange(rows, device=out.device) // ctx.tokens
        raw_gate = gate2.index_select(0, index)
        activated = raw_gate.tanh() if ctx.tanh_gate else raw_gate
        dx = dy.reshape(ctx.x_shape).to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
        dout = None
        if ctx.needs_input_grad[1]:
            g = dy * activated * w
            dout = (inv[:, None] * (g - normalized * (g * normalized).mean(-1, keepdim=True))).reshape_as(out).to(out.dtype)
        dw = None
        if ctx.has_weight and ctx.needs_input_grad[2]:
            dw = (dy * activated * normalized).sum(0).reshape(ctx.weight_shape).to(weight.dtype)
        dg = None
        if ctx.needs_input_grad[3]:
            local = dy * z
            if ctx.tanh_gate:
                local *= 1 - activated.square()
            dg = torch.zeros_like(gate, dtype=torch.float32).reshape(-1, dim)
            dg.index_add_(0, index, local)
            dg = dg.reshape_as(gate).to(gate.dtype)
        return dx, dout, dw, dg, None, None


def fused_rmsnorm(x: torch.Tensor, weight: Optional[torch.Tensor] = None, eps: float = 1e-6,
                  weight_offset: float = 0.0) -> torch.Tensor:
    if not x.is_cuda:
        return _rmsnorm(x, weight, eps, weight_offset)
    return _FusedNormMod.apply(x, weight, None, None, None, eps, None, True, weight_offset, 1.0, None)


def fused_rmsnorm_mod(x: torch.Tensor, weight: Optional[torch.Tensor], scale: torch.Tensor,
                      shift: Optional[torch.Tensor] = None, eps: float = 1e-6,
                      out_dtype: Optional[torch.dtype] = None, sample_ids: Optional[torch.Tensor] = None,
                      scale_offset: float = 1.0, weight_offset: float = 0.0) -> torch.Tensor:
    if not x.is_cuda:
        y = _rmsnorm(x, weight, eps, weight_offset) * (scale_offset + _modulation_rows(x, scale, sample_ids).to(x.dtype))
        if shift is not None:
            y = y + _modulation_rows(x, shift, sample_ids).to(x.dtype)
        return y.to(out_dtype or x.dtype)
    return _FusedNormMod.apply(x, weight, None, scale, shift, eps, out_dtype, True, weight_offset, scale_offset, sample_ids)


def fused_layernorm_mod(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor,
                        weight: Optional[torch.Tensor] = None, bias: Optional[torch.Tensor] = None,
                        eps: float = 1e-6, out_dtype: Optional[torch.dtype] = None,
                        scale_offset: float = 1.0) -> torch.Tensor:
    if not x.is_cuda:
        y = F.layer_norm(x, (x.shape[-1],), weight, bias, eps)
        return (y * (scale_offset + _modulation_rows(x, scale, None)) + _modulation_rows(x, shift, None)).to(out_dtype or x.dtype)
    return _FusedNormMod.apply(x, weight, bias, scale, shift, eps, out_dtype, False, 0.0, scale_offset, None)


def fused_residual_gate(x: torch.Tensor, out: torch.Tensor, gate: torch.Tensor,
                        sample_ids: Optional[torch.Tensor] = None, tanh_gate: bool = False) -> torch.Tensor:
    if not x.is_cuda:
        g = gate if gate.shape == x.shape else _modulation_rows(x, gate, sample_ids)
        if tanh_gate:
            g = g.tanh()
        return x + g * out
    mode = 2 if gate.shape == x.shape else 1
    return _FusedResidualGate.apply(x, out, gate, sample_ids, tanh_gate, mode)


def fused_residual_gate_rmsnorm(x: torch.Tensor, out: torch.Tensor, weight: Optional[torch.Tensor],
                                gate: torch.Tensor, eps: float = 1e-6,
                                tanh_gate: bool = True) -> torch.Tensor:
    if not x.is_cuda:
        normed = _rmsnorm(out, weight, eps, 0.0)
        return fused_residual_gate(x, normed, gate, tanh_gate=tanh_gate)
    return _FusedResidualGateRmsNorm.apply(x, out, weight, gate, eps, tanh_gate)
