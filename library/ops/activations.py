"""Fused activation operations with eager fallbacks."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


def _check_pair(left: torch.Tensor, right: torch.Tensor) -> None:
    if left.shape != right.shape:
        raise ValueError("activation inputs must have identical shapes")
    if left.device != right.device or left.dtype != right.dtype:
        raise ValueError("activation inputs must have identical devices and dtypes")
    _check_dtype(left)


def _check_dtype(value: torch.Tensor) -> None:
    if value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("activation inputs must use float16, bfloat16, or float32")


@triton.jit
def _swiglu_fwd(x_ptr, u_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    x = tl.load(x_ptr + i, mask, 0).to(tl.float32)
    u = tl.load(u_ptr + i, mask, 0).to(tl.float32)
    y = x * tl.sigmoid(x) * u
    tl.store(y_ptr + i, y.to(y_ptr.dtype.element_ty), mask)


@triton.jit
def _swiglu_bwd(dy_ptr, x_ptr, u_ptr, dx_ptr, du_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    dy = tl.load(dy_ptr + i, mask, 0).to(tl.float32)
    x = tl.load(x_ptr + i, mask, 0).to(tl.float32)
    s = tl.sigmoid(x)
    if dx_ptr is not None:
        up = tl.load(u_ptr + i, mask, 0).to(tl.float32)
        tl.store(dx_ptr + i, dy * up * s * (1.0 + x * (1.0 - s)), mask)
    if du_ptr is not None:
        tl.store(du_ptr + i, dy * x * s, mask)


class _FusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        _check_pair(gate, up)
        gate_c, up_c = gate.contiguous(), up.contiguous()
        ctx.save_for_backward(gate_c, up_c if ctx.needs_input_grad[0] else None)
        if not gate.is_cuda or gate.numel() == 0:
            return (F.silu(gate_c.float()) * up_c.float()).to(gate.dtype)
        out = torch.empty_like(gate_c)
        _swiglu_fwd[(triton.cdiv(gate.numel(), 1024),)](gate_c, up_c, out, gate.numel(), 1024)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        need_gate, need_up = ctx.needs_input_grad
        grad_out = grad_out.contiguous()
        if not gate.is_cuda or gate.numel() == 0:
            gate32, grad32 = gate.float(), grad_out.float()
            sigmoid = gate32.sigmoid()
            grad_gate = (grad32 * up.float() * sigmoid * (1 + gate32 * (1 - sigmoid))).to(gate.dtype) if need_gate else None
            grad_up = (grad32 * gate32 * sigmoid).to(gate.dtype) if need_up else None
            return grad_gate, grad_up
        grad_gate = torch.empty_like(gate) if need_gate else None
        grad_up = torch.empty_like(gate) if need_up else None
        _swiglu_bwd[(triton.cdiv(gate.numel(), 1024),)](grad_out, gate, up, grad_gate, grad_up, gate.numel(), 1024)
        return grad_gate, grad_up


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute ``silu(gate) * up`` with a fused CUDA kernel when available."""
    return _FusedSwiGLU.apply(gate, up)


@triton.jit
def _packed_swiglu_fwd(x_ptr, y_ptr, D: tl.constexpr, GATE_FIRST: tl.constexpr, BLOCK: tl.constexpr):
    row, col_block = tl.program_id(0), tl.program_id(1)
    col = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = col < D
    gate_col = col if GATE_FIRST else col + D
    up_col = col + D if GATE_FIRST else col
    base = row * (2 * D)
    gate = tl.load(x_ptr + base + gate_col, mask, 0).to(tl.float32)
    up = tl.load(x_ptr + base + up_col, mask, 0).to(tl.float32)
    tl.store(y_ptr + row * D + col, (gate * tl.sigmoid(gate) * up).to(y_ptr.dtype.element_ty), mask)


@triton.jit
def _packed_swiglu_bwd(dy_ptr, x_ptr, dx_ptr, D: tl.constexpr, GATE_FIRST: tl.constexpr, BLOCK: tl.constexpr):
    row, col_block = tl.program_id(0), tl.program_id(1)
    col = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = col < D
    gate_col = col if GATE_FIRST else col + D
    up_col = col + D if GATE_FIRST else col
    base = row * (2 * D)
    dy = tl.load(dy_ptr + row * D + col, mask, 0).to(tl.float32)
    gate = tl.load(x_ptr + base + gate_col, mask, 0).to(tl.float32)
    up = tl.load(x_ptr + base + up_col, mask, 0).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    dg = dy * up * sigmoid * (1.0 + gate * (1.0 - sigmoid))
    du = dy * gate * sigmoid
    tl.store(dx_ptr + base + gate_col, dg.to(dx_ptr.dtype.element_ty), mask)
    tl.store(dx_ptr + base + up_col, du.to(dx_ptr.dtype.element_ty), mask)


class _FusedPackedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, gate_first: bool) -> torch.Tensor:
        if gate_up.shape[-1] == 0 or gate_up.shape[-1] % 2:
            raise ValueError("packed SwiGLU requires a non-empty even last dimension")
        _check_dtype(gate_up)
        x = gate_up.contiguous()
        half = x.shape[-1] // 2
        if not x.is_cuda or x.numel() == 0:
            first, second = x[..., :half].float(), x[..., half:].float()
            gate, up = (first, second) if gate_first else (second, first)
            out = (F.silu(gate) * up).to(x.dtype)
        else:
            out = torch.empty((*x.shape[:-1], half), device=x.device, dtype=x.dtype)
            rows = x.numel() // (2 * half)
            block = 1024
            _packed_swiglu_fwd[(rows, triton.cdiv(half, block))](x, out, half, gate_first, block)
        ctx.save_for_backward(x)
        ctx.gate_first = gate_first
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        half = x.shape[-1] // 2
        grad_out = grad_out.contiguous()
        if not x.is_cuda or x.numel() == 0:
            first, second = x[..., :half].float(), x[..., half:].float()
            gate, up = (first, second) if ctx.gate_first else (second, first)
            dy, sigmoid = grad_out.float(), gate.sigmoid()
            dg = dy * up * sigmoid * (1 + gate * (1 - sigmoid))
            du = dy * gate * sigmoid
            grad_x = torch.cat((dg, du) if ctx.gate_first else (du, dg), dim=-1).to(x.dtype)
        else:
            grad_x = torch.empty_like(x)
            block = 1024
            rows = x.numel() // (2 * half)
            _packed_swiglu_bwd[(rows, triton.cdiv(half, block))](grad_out, x, grad_x, half, ctx.gate_first, block)
        return grad_x, None


def fused_swiglu_packed(gate_up: torch.Tensor, gate_first: bool = True) -> torch.Tensor:
    """Compute SwiGLU from packed gate/up values without materializing chunks."""
    return _FusedPackedSwiGLU.apply(gate_up, gate_first)


@triton.jit
def _situ_fwd(x_ptr, y_ptr, D: tl.constexpr, BLOCK: tl.constexpr):
    row, col_block = tl.program_id(0), tl.program_id(1)
    col = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = col < D
    base = row * (2 * D) + col
    h = tl.load(x_ptr + base, mask, 0).to(tl.float32)
    g = tl.load(x_ptr + base + D, mask, 0).to(tl.float32)
    a = 4.0 * libdevice.tanh(g / 4.0) * tl.sigmoid(g)
    b = 25.0 * libdevice.tanh(h / 25.0)
    tl.store(y_ptr + row * D + col, (a * b).to(y_ptr.dtype.element_ty), mask)


@triton.jit
def _situ_bwd(dy_ptr, x_ptr, dx_ptr, D: tl.constexpr, BLOCK: tl.constexpr):
    row, col_block = tl.program_id(0), tl.program_id(1)
    col = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = col < D
    base = row * (2 * D) + col
    dy = tl.load(dy_ptr + row * D + col, mask, 0).to(tl.float32)
    h = tl.load(x_ptr + base, mask, 0).to(tl.float32)
    g = tl.load(x_ptr + base + D, mask, 0).to(tl.float32)
    tg, sg = libdevice.tanh(g / 4.0), tl.sigmoid(g)
    th = libdevice.tanh(h / 25.0)
    dh = dy * (4.0 * tg * sg) * (1.0 - th * th)
    dg = dy * (25.0 * th) * sg * ((1.0 - tg * tg) + 4.0 * tg * (1.0 - sg))
    tl.store(dx_ptr + base, dh.to(dx_ptr.dtype.element_ty), mask)
    tl.store(dx_ptr + base + D, dg.to(dx_ptr.dtype.element_ty), mask)


class _FusedSituGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, up_gate: torch.Tensor) -> torch.Tensor:
        if up_gate.shape[-1] == 0 or up_gate.shape[-1] % 2:
            raise ValueError("SiTU-GLU requires a non-empty even last dimension")
        _check_dtype(up_gate)
        x = up_gate.contiguous()
        half = x.shape[-1] // 2
        if not x.is_cuda or x.numel() == 0:
            h, g = x[..., :half].float(), x[..., half:].float()
            out = (4 * torch.tanh(g / 4) * g.sigmoid() * (25 * torch.tanh(h / 25))).to(x.dtype)
        else:
            out = torch.empty((*x.shape[:-1], half), device=x.device, dtype=x.dtype)
            block, rows = 1024, x.numel() // (2 * half)
            _situ_fwd[(rows, triton.cdiv(half, block))](x, out, half, block)
        ctx.save_for_backward(x)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        half = x.shape[-1] // 2
        grad_out = grad_out.contiguous()
        if not x.is_cuda or x.numel() == 0:
            h, g, dy = x[..., :half].float(), x[..., half:].float(), grad_out.float()
            tg, sg, th = torch.tanh(g / 4), g.sigmoid(), torch.tanh(h / 25)
            dh = dy * (4 * tg * sg) * (1 - th.square())
            dg = dy * (25 * th) * sg * ((1 - tg.square()) + 4 * tg * (1 - sg))
            grad_x = torch.cat((dh, dg), dim=-1).to(x.dtype)
        else:
            grad_x = torch.empty_like(x)
            block, rows = 1024, x.numel() // (2 * half)
            _situ_bwd[(rows, triton.cdiv(half, block))](grad_out, x, grad_x, half, block)
        return grad_x


def fused_situ_glu(up_gate: torch.Tensor) -> torch.Tensor:
    """Compute MOSS SiTU-GLU from concatenated ``[hidden, gate]`` values."""
    return _FusedSituGLU.apply(up_gate)


@triton.jit
def _sigmoid_gate_fwd(x_ptr, g_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    x = tl.load(x_ptr + i, mask, 0).to(tl.float32)
    gate = tl.load(g_ptr + i, mask, 0).to(tl.float32)
    tl.store(y_ptr + i, (x * tl.sigmoid(gate)).to(y_ptr.dtype.element_ty), mask)


@triton.jit
def _sigmoid_gate_bwd(dy_ptr, x_ptr, g_ptr, dx_ptr, dg_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    dy = tl.load(dy_ptr + i, mask, 0).to(tl.float32)
    gate = tl.load(g_ptr + i, mask, 0).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    if dx_ptr is not None:
        tl.store(dx_ptr + i, dy * sigmoid, mask)
    if dg_ptr is not None:
        values = tl.load(x_ptr + i, mask, 0).to(tl.float32)
        tl.store(dg_ptr + i, dy * values * sigmoid * (1 - sigmoid), mask)


class _FusedSigmoidGateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        _check_pair(x, gate)
        x_c, gate_c = x.contiguous(), gate.contiguous()
        if not x.is_cuda or x.numel() == 0:
            out = (x_c.float() * gate_c.float().sigmoid()).to(x.dtype)
        else:
            out = torch.empty_like(x_c)
            _sigmoid_gate_fwd[(triton.cdiv(x.numel(), 1024),)](x_c, gate_c, out, x.numel(), 1024)
        ctx.save_for_backward(x_c if ctx.needs_input_grad[1] else None, gate_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, gate = ctx.saved_tensors
        need_input, need_gate = ctx.needs_input_grad
        dy = grad_out.contiguous()
        if not gate.is_cuda or gate.numel() == 0:
            sigmoid = gate.float().sigmoid()
            dx = (dy.float() * sigmoid).to(gate.dtype) if need_input else None
            dg = (dy.float() * x.float() * sigmoid * (1 - sigmoid)).to(gate.dtype) if need_gate else None
            return dx, dg
        dx = torch.empty_like(gate) if need_input else None
        dg = torch.empty_like(gate) if need_gate else None
        _sigmoid_gate_bwd[(triton.cdiv(gate.numel(), 1024),)](dy, x, gate, dx, dg, gate.numel(), 1024)
        return dx, dg


def fused_sigmoid_gate_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Compute ``x * sigmoid(gate)`` without storing sigmoid intermediates."""
    return _FusedSigmoidGateMul.apply(x, gate)
