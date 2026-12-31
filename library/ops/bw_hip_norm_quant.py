"""Explicit forward/backward primitives for Hygon BW (gfx936), without autograd wiring.

X is contiguous BF16 [M,D] or [B,T,D]. Q is always [M,D], S and stats
are FP32 [M]. Other activations retain X's shape. BF16 weights are [D],
modulations [B,D] or [B,1,D]. Use contiguous 16-byte-aligned tensors.
Optional contiguous int32 sample_ids[M] must be in [0,B) (device trap
on violation), otherwise rows are split evenly. Pass the returned X_NEXT
as X for norm2 backward. Parameter gradients are FP32 atomic sums (order
can vary), with no cast or full-size partials. Omit OUT for frozen gates.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import subprocess
import tempfile
from functools import cache
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

_SRC = Path(__file__).resolve().parents[1] / "quantization/csrc/hip/bw_norm_quant_kernels.hip"
_FLAGS = ("-O3", "--offload-arch=gfx936", "-std=c++17", "-shared", "-fPIC")
# Pointer arguments, then (rows, dim, tokens, batch), scalar floats, stream.
_SIGNATURES = {
    "bw_norm_mod_quant_rw_bf16": (9, 2),
    "bw_res_gate_norm_mod_quant_rw_bf16": (12, 2),
    "bw_norm_mod_bwd_fast_bf16": (15, 1),
    "bw_res_gate_fwd_bf16": (5, 0),
    "bw_res_gate_bwd_bf16": (6, 0),
}


class NormQuant(NamedTuple):
    q_y: Tensor
    s_y: Tensor
    stats: Tensor
    y_bf16: Tensor | None


class ResidualNormQuant(NamedTuple):
    x_next: Tensor
    q_y: Tensor
    s_y: Tensor
    stats: Tensor
    y_bf16: Tensor | None


class NormGrad(NamedTuple):
    dx: Tensor
    dout: Tensor | None
    dweight: Tensor | None
    dscale: Tensor | None
    dshift: Tensor | None
    dgate: Tensor | None


class ResidualGrad(NamedTuple):
    dx: Tensor
    dout: Tensor
    dgate: Tensor | None


@cache
def ensure_bw_hip_norm_quant_loaded(device: torch.device) -> ctypes.CDLL:
    """Compile once per source/toolchain and load only on an explicit BW device."""
    if not torch.version.hip or device.type != "cuda" or device.index is None:
        raise RuntimeError("BW norm quant requires a ROCm build and an indexed cuda device")
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    if arch != "gfx936" or getattr(props, "warp_size", None) != 64:
        raise RuntimeError(f"Expected gfx936 Wave64, got {props}")

    from library.quantization._jetfire_hip_ops import _cache_dir, _find_hipcc

    hipcc = _find_hipcc()
    if not hipcc:
        raise RuntimeError("Could not find DTK hipcc")
    key = hashlib.sha256(_SRC.read_bytes())
    key.update(repr((_FLAGS, hipcc, Path(hipcc).stat().st_mtime_ns, torch.version.hip)).encode())
    so = _cache_dir() / f"bw_norm_quant_gfx936_{key.hexdigest()[:20]}.so"
    if not so.is_file():
        # Publish atomically, including when several ranks compile concurrently.
        with tempfile.TemporaryDirectory(dir=so.parent) as tmp:
            target = Path(tmp) / so.name
            subprocess.run([hipcc, *_FLAGS, str(_SRC), "-o", str(target)], check=True)
            target.replace(so)
    lib = ctypes.CDLL(str(so))
    p = ctypes.c_void_p
    for name, (pointers, floats) in _SIGNATURES.items():
        fn = getattr(lib, name)
        fn.argtypes = [p] * pointers + [ctypes.c_int] * 4 + [ctypes.c_float] * floats + [p]
        fn.restype = ctypes.c_int
    return lib


def _launch(name, x, layout, tensors, *floats):
    with torch.cuda.device(x.device):
        fn = getattr(ensure_bw_hip_norm_quant_loaded(x.device), name)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        pointers = [t.data_ptr() if t is not None else None for t in tensors]
        rc = fn(*pointers, *layout, *floats, stream)
        if rc:
            raise RuntimeError(f"{name} failed with HIP error {rc}")


def _check(name, t, x, shape, dtype=torch.bfloat16):
    if (t.device != x.device or t.dtype != dtype or t.shape != shape or not t.is_contiguous()
            or t.is_neg()):
        raise ValueError(f"{name} must be contiguous {dtype} {tuple(shape)} on {x.device}")
    if dtype == torch.bfloat16 and x.shape[-1] % 8 == 0 and t.data_ptr() % 16:
        raise ValueError(f"{name} must be 16-byte aligned for uint4 access")


def _mod(name, t, x, batch):
    d = x.shape[-1]
    _check(name, t, x, (batch, 1, d) if t.ndim == 3 else (batch, d))


def _layout(x, mod, ids):
    if not x.is_cuda or x.ndim not in (2, 3) or not x.numel() or x.shape[-1] > 8192:
        raise ValueError("Expected nonempty GPU X [M,D] or [B,T,D] with D <= 8192")
    _check("x", x, x, x.shape)
    dim = x.shape[-1]
    rows = x.numel() // dim
    if mod.ndim not in (2, 3) or not 0 < mod.shape[0] < 2**31 or rows >= 2**31:
        raise ValueError("Invalid modulation shape or row count")
    batch = mod.shape[0]
    _mod("scale/gate", mod, x, batch)
    if ids is None:
        if rows % batch or (x.ndim == 3 and batch != x.shape[0]):
            raise ValueError("Without sample_ids, rows must form equal-length samples")
    else:
        # MOSS build_span_sample_ids returns int32. Values in [0,B) are
        # checked on device to avoid synchronizing or launching a validation op.
        _check("sample_ids", ids, x, (rows,), torch.int32)
    return rows, dim, rows // batch, batch


def _norm_layout(x, weight, scale, shift, ids, weight_offset):
    layout = _layout(x, scale, ids)
    if weight is not None:
        _check("weight", weight, x, (layout[1],))
    if shift is not None:
        _mod("shift", shift, x, layout[3])
    if not math.isfinite(weight_offset):
        raise ValueError("weight_offset must be finite")
    return layout


def _outputs(x, layout, eps, emit_y):
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    rows, dim = layout[:2]
    return NormQuant(
        torch.empty((rows, dim), dtype=torch.int8, device=x.device),
        torch.empty(rows, dtype=torch.float32, device=x.device),
        torch.empty(rows, dtype=torch.float32, device=x.device),
        torch.empty_like(x) if emit_y else None,
    )


def bw_norm_mod_quant_rw_bf16(
    x: Tensor, weight: Tensor | None, scale: Tensor, shift: Tensor | None = None, *,
    eps: float = 1e-6, weight_offset: float = 0.0, sample_ids: Tensor | None = None,
    emit_y: bool = True,
) -> NormQuant:
    """RMSNorm + modulation + rowwise INT8. W=None means unit gain."""
    layout = _norm_layout(x, weight, scale, shift, sample_ids, weight_offset)
    result = _outputs(x, layout, eps, emit_y)
    _launch("bw_norm_mod_quant_rw_bf16", x, layout,
            (x, weight, scale, shift, sample_ids, *result), eps, weight_offset)
    return result


def bw_res_gate_norm_mod_quant_rw_bf16(
    x: Tensor, out: Tensor, gate: Tensor, weight: Tensor | None, scale: Tensor,
    shift: Tensor | None = None, *, eps: float = 1e-6, weight_offset: float = 0.0,
    sample_ids: Tensor | None = None, emit_y: bool = True,
) -> ResidualNormQuant:
    """Return BF16 X_NEXT = X + gate * OUT and the quantized norm2 result."""
    layout = _norm_layout(x, weight, scale, shift, sample_ids, weight_offset)
    _check("out", out, x, x.shape)
    _mod("gate", gate, x, layout[3])
    result = ResidualNormQuant(torch.empty_like(x), *_outputs(x, layout, eps, emit_y))
    _launch("bw_res_gate_norm_mod_quant_rw_bf16", x, layout,
            (x, out, gate, weight, scale, shift, sample_ids, *result), eps, weight_offset)
    return result


def _accumulator(name, param, need):
    if need is None:
        need = param is not None and param.requires_grad
    if not need:
        return None
    if param is None:
        raise ValueError(f"{name} is required for its gradient")
    return torch.zeros_like(param, dtype=torch.float32)


def bw_norm_mod_bwd_fast_bf16(
    x: Tensor, dy: Tensor, stats: Tensor, weight: Tensor | None, scale: Tensor,
    shift: Tensor | None = None, *, dx_next: Tensor | None = None,
    gate: Tensor | None = None, out: Tensor | None = None, weight_offset: float = 0.0,
    sample_ids: Tensor | None = None, need_weight_grad: bool | None = None,
    need_scale_grad: bool | None = None, need_shift_grad: bool | None = None,
    need_gate_grad: bool | None = None,
) -> NormGrad:
    """Use saved X or X_NEXT and stats. Gradient flags default to requires_grad.

    DY is the total BF16 gradient of modulated Y. GATE requests DOUT.
    SHIFT is only needed as gradient metadata, OUT only for DGATE.
    """
    layout = _norm_layout(x, weight, scale, shift, sample_ids, weight_offset)
    _check("dy", dy, x, x.shape)
    _check("stats", stats, x, (layout[0],), torch.float32)
    if dx_next is not None:
        _check("dx_next", dx_next, x, x.shape)
    if gate is not None:
        _mod("gate", gate, x, layout[3])
    if out is not None:
        _check("out", out, x, x.shape)
    dg = _accumulator("gate", gate, need_gate_grad)
    if dg is not None and out is None:
        raise ValueError("out is required for dgate")
    result = NormGrad(
        torch.empty_like(x), torch.empty_like(x) if gate is not None else None,
        _accumulator("weight", weight, need_weight_grad),
        _accumulator("scale", scale, need_scale_grad),
        _accumulator("shift", shift, need_shift_grad), dg,
    )
    _launch("bw_norm_mod_bwd_fast_bf16", x, layout,
            (x, dy, weight, scale, stats, dx_next, gate, out, sample_ids, *result), weight_offset)
    return result


def bw_res_gate_fwd_bf16(
    x: Tensor, out: Tensor, gate: Tensor, *, sample_ids: Tensor | None = None,
) -> Tensor:
    """Standalone BF16 residual with a per-sample gate."""
    layout = _layout(x, gate, sample_ids)
    _check("out", out, x, x.shape)
    y = torch.empty_like(x)
    _launch("bw_res_gate_fwd_bf16", x, layout, (x, out, gate, sample_ids, y))
    return y


def bw_res_gate_bwd_bf16(
    dy: Tensor, gate: Tensor, out: Tensor | None = None, *,
    sample_ids: Tensor | None = None, need_gate_grad: bool | None = None,
) -> ResidualGrad:
    """DX aliases DY. OUT is optional when the gate is frozen."""
    layout = _layout(dy, gate, sample_ids)
    if out is not None:
        _check("out", out, dy, dy.shape)
    dg = _accumulator("gate", gate, need_gate_grad)
    if dg is not None and out is None:
        raise ValueError("out is required for dgate")
    dout = torch.empty_like(dy)
    _launch("bw_res_gate_bwd_bf16", dy, layout, (dy, out, gate, sample_ids, dout, dg))
    return ResidualGrad(dy, dout, dg)
