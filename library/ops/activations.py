"""Fused activation operations with eager fallbacks."""

from __future__ import annotations

import logging
import os
from importlib import import_module

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from library.runtime.device_backend import is_rocm_backend

from .fusion_config import _hip_wave64_enabled


def _situ_libdevice():
    """Resolve a concrete tanh without initializing the GPU or mixing device ABIs."""
    backend = "hip" if is_rocm_backend() else "cuda"
    for name in (f"triton.language.extra.{backend}.libdevice", "triton.language.extra.libdevice"):
        try:
            module = import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name and not name.startswith(f"{exc.name}."):
                raise
            continue
        # In upstream 3.3 the generic tanh is a Python stub until backend remapping.
        # A callable alone cannot guarantee that a vendor build supplies that mapping.
        tanh = getattr(module, "tanh", None)
        if callable(tanh) and getattr(tanh, "__triton_builtin__", False):
            return module
    return None


libdevice = _situ_libdevice()
_bw_situ_warned = False


def _activation_launch(device: torch.device, width: int) -> tuple[int, dict[str, int]]:
    if not _hip_wave64_enabled(device):
        return 1024, {}
    # Match the 128 threads of a four-warp CUDA block, using one wave for small rows.
    block = max(64, triton.next_power_of_2(min(width, 1024)))
    return block, {"num_warps": 2 if block == 1024 else 1}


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
        block, launch = _activation_launch(gate.device, gate.numel())
        _swiglu_fwd[(triton.cdiv(gate.numel(), block),)](gate_c, up_c, out, gate.numel(), block, **launch)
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
        block, launch = _activation_launch(gate.device, gate.numel())
        _swiglu_bwd[(triton.cdiv(gate.numel(), block),)](
            grad_out, gate, up, grad_gate, grad_up, gate.numel(), block, **launch
        )
        return grad_gate, grad_up


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute ``silu(gate) * up`` with a fused Triton kernel when available."""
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
            block, launch = _activation_launch(x.device, half)
            _packed_swiglu_fwd[(rows, triton.cdiv(half, block))](x, out, half, gate_first, block, **launch)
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
            block, launch = _activation_launch(x.device, half)
            rows = x.numel() // (2 * half)
            _packed_swiglu_bwd[(rows, triton.cdiv(half, block))](
                grad_out, x, grad_x, half, ctx.gate_first, block, **launch
            )
        return grad_x, None


def fused_swiglu_packed(gate_up: torch.Tensor, gate_first: bool = True) -> torch.Tensor:
    """Compute SwiGLU from packed gate/up values without materializing chunks."""
    return _FusedPackedSwiGLU.apply(gate_up, gate_first)


# gfx936 / DTK 26.04 suite_v2 B4_gelu_tanh measured tanh slightly faster than erf
# (606.9 -> 599.2 ms, Triton -0.5 pp). This GELU result does not change SiTU's formula.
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
        if not x.is_cuda or x.numel() == 0 or libdevice is None:
            h, g = x[..., :half].float(), x[..., half:].float()
            out = (4 * torch.tanh(g / 4) * g.sigmoid() * (25 * torch.tanh(h / 25))).to(x.dtype)
        else:
            out = torch.empty((*x.shape[:-1], half), device=x.device, dtype=x.dtype)
            block, launch = _activation_launch(x.device, half)
            rows = x.numel() // (2 * half)
            _situ_fwd[(rows, triton.cdiv(half, block))](x, out, half, block, **launch)
        ctx.save_for_backward(x)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        half = x.shape[-1] // 2
        grad_out = grad_out.contiguous()
        if not x.is_cuda or x.numel() == 0 or libdevice is None:
            h, g, dy = x[..., :half].float(), x[..., half:].float(), grad_out.float()
            tg, sg, th = torch.tanh(g / 4), g.sigmoid(), torch.tanh(h / 25)
            dh = dy * (4 * tg * sg) * (1 - th.square())
            dg = dy * (25 * th) * sg * ((1 - tg.square()) + 4 * tg * (1 - sg))
            grad_x = torch.cat((dh, dg), dim=-1).to(x.dtype)
        else:
            grad_x = torch.empty_like(x)
            block, launch = _activation_launch(x.device, half)
            rows = x.numel() // (2 * half)
            _situ_bwd[(rows, triton.cdiv(half, block))](grad_out, x, grad_x, half, block, **launch)
        return grad_x


def fused_situ_glu(up_gate: torch.Tensor) -> torch.Tensor:
    """Compute MOSS SiTU-GLU from concatenated ``[hidden, gate]`` values."""
    global _bw_situ_warned
    if (up_gate.is_cuda and up_gate.dtype == torch.bfloat16 and is_rocm_backend()
            and os.environ.get("DRAGON_BW_HIP_FUSE_SITU", "0") == "1"):
        variant = os.environ.get("DRAGON_BW_HIP_SITU_VARIANT", "v2")
        try:
            from .bw_hip_situ import bw_fused_situ_glu

            if variant not in ("v2", "v3", "v4"):
                raise ValueError(f"Unsupported BW SiTU variant {variant!r}")
            return bw_fused_situ_glu(up_gate, variant=variant)
        except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
            if not _bw_situ_warned:
                logging.getLogger(__name__).warning("BW SiTU %s unavailable, falling back to Triton: %s", variant, exc)
                _bw_situ_warned = True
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
            block, launch = _activation_launch(x.device, x.numel())
            _sigmoid_gate_fwd[(triton.cdiv(x.numel(), block),)](x_c, gate_c, out, x.numel(), block, **launch)
        ctx.save_for_backward(x_c if ctx.needs_input_grad[1] else None, gate_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, gate = ctx.saved_tensors
        need_input, need_gate = ctx.needs_input_grad
        dy = grad_out.contiguous()
        if not gate.is_cuda or gate.numel() == 0:
            dy32 = dy.float()
            sigmoid = gate.float().sigmoid()
            dx = (dy32 * sigmoid).to(gate.dtype) if need_input else None
            dg = (dy32 * x.float() * sigmoid * (1 - sigmoid)).to(gate.dtype) if need_gate else None
            return dx, dg
        dx = torch.empty_like(gate) if need_input else None
        dg = torch.empty_like(gate) if need_gate else None
        block, launch = _activation_launch(gate.device, gate.numel())
        _sigmoid_gate_bwd[(triton.cdiv(gate.numel(), block),)](
            dy, x, gate, dx, dg, gate.numel(), block, **launch
        )
        return dx, dg


def fused_sigmoid_gate_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Compute ``x * sigmoid(gate)`` without storing sigmoid intermediates."""
    return _FusedSigmoidGateMul.apply(x, gate)
