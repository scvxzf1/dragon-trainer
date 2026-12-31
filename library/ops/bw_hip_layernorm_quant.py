"""Anima centered LayerNorm + AdaLN + Jetfire rowwise INT8 on gfx936 Wave64.

Activations are contiguous BF16 [M,D], [B,T,D] or [B,1,H,W,D]. Modulations
are [B,D], [B,1,D] or [B,1,1,1,D]. For flat X, M/B determines tokens per
sample. Q is always [M,D], S, mean and rstd are separate FP32 [M] vectors.
Triton norm_mod._norm_mod_bwd_dx expects torch.stack((rstd, mean), dim=1)
for LayerNorm (column 0 is rstd, column 1 is mean).

No library is compiled at import. Low-level calls do not create autograd
edges. Use bw_fused_* for differentiable BF16 outputs, with detached Q/S.
"""
from __future__ import annotations

import ctypes
import hashlib
import subprocess
import tempfile
from functools import cache
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

_SRC = Path(__file__).resolve().parents[1] / "quantization/csrc/hip/bw_layernorm_quant_kernels.hip"
_FLAGS = ("-O3", "--offload-arch=gfx936", "-std=c++17", "-shared", "-fPIC")
# Pointers, four signed ints (rows, dim, tokens, batch), optional eps, stream.
_SIGNATURES = {
    "bw_ln_mod_quant_rw_bf16": (8, 1),
    "bw_res_gate_ln_mod_quant_rw_bf16": (11, 1),
    "bw_ln_mod_bwd_bf16": (13, 0),
}


class LayerNormQuant(NamedTuple):
    q_y: Tensor
    s_y: Tensor
    mean: Tensor | None
    rstd: Tensor | None
    y_bf16: Tensor | None


class ResidualLayerNormQuant(NamedTuple):
    x_next: Tensor
    q_y: Tensor
    s_y: Tensor
    mean: Tensor | None
    rstd: Tensor | None
    y_bf16: Tensor | None


class LayerNormGrad(NamedTuple):
    dx: Tensor
    dbranch: Tensor | None
    dscale: Tensor | None
    dshift: Tensor | None
    dgate: Tensor | None


def _device(device):
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("BW LayerNorm requires a ROCm build and a visible device")
    if isinstance(device, int):
        device = torch.device("cuda", device)
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        raise RuntimeError("BW LayerNorm requires a cuda device on ROCm")
    return dev if dev.index is not None else torch.device("cuda", torch.cuda.current_device())


def _supported(dev):
    props = torch.cuda.get_device_properties(dev)
    arch = str(getattr(props, "gcnArchName", "")).split(":", 1)[0]
    return arch == "gfx936" and getattr(props, "warp_size", None) == 64


def bw_ln_quant_enabled(device=None) -> bool:
    """Check hardware eligibility without compiling or loading a library."""
    try:
        return _supported(_device(device))
    except (AssertionError, IndexError, RuntimeError, TypeError, ValueError):
        return False


def ensure_bw_ln_quant_loaded(device=None) -> ctypes.CDLL:
    """Resolve the current device before caching, including under device guards."""
    return _load(_device(device))


@cache
def _load(dev: torch.device) -> ctypes.CDLL:
    if not _supported(dev):
        raise RuntimeError(f"BW LayerNorm requires gfx936 Wave64 on {dev}")
    from library.quantization._jetfire_hip_ops import _cache_dir, _find_hipcc

    hipcc = _find_hipcc()
    if not hipcc:
        raise RuntimeError("Could not find DTK hipcc")
    digest = hashlib.sha256(_SRC.read_bytes())
    digest.update(repr((_FLAGS, hipcc, Path(hipcc).stat().st_mtime_ns, torch.version.hip)).encode())
    so = _cache_dir() / f"bw_layernorm_quant_gfx936_{digest.hexdigest()[:20]}.so"
    if not so.is_file():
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


def _launch(name, layout, tensors, *floats):
    dev = tensors[0].device
    with torch.cuda.device(dev):
        fn = getattr(ensure_bw_ln_quant_loaded(dev), name)
        stream = torch.cuda.current_stream(dev).cuda_stream
        pointers = [None if t is None else t.data_ptr() for t in tensors]
        rc = fn(*pointers, *layout, *floats, stream)
        if rc:
            raise RuntimeError(f"{name} failed with HIP error {rc}")


def _check(name, t, x, shape, dtype=torch.bfloat16):
    if (not isinstance(t, Tensor) or t.device != x.device or t.dtype != dtype or t.shape != shape
            or t.layout != torch.strided or not t.is_contiguous() or t.is_neg()):
        raise ValueError(f"{name} must be contiguous {dtype} {tuple(shape)} on {x.device} without a neg view")
    alignment = 16 if dtype == torch.bfloat16 and x.shape[-1] % 8 == 0 else t.element_size()
    if t.data_ptr() % alignment:
        raise ValueError(f"{name} must be {alignment}-byte aligned")


def _mod(name, t, x, batch):
    if not isinstance(t, Tensor) or t.ndim not in (2, 3, 5):
        raise ValueError(f"{name} must be [B,D], [B,1,D] or [B,1,1,1,D]")
    _check(name, t, x, (batch, *(1,) * (t.ndim - 2), x.shape[-1]))


def _layout(x, scale, shift):
    if (not isinstance(x, Tensor) or x.ndim not in (2, 3, 5) or not x.numel()
            or (x.ndim == 5 and x.shape[1] != 1) or x.shape[-1] > 8192):
        raise ValueError("Expected nonempty x [M,D], [B,T,D] or [B,1,H,W,D] with D <= 8192")
    if not isinstance(scale, Tensor) or scale.ndim not in (2, 3, 5):
        raise ValueError("scale must be [B,D], [B,1,D] or [B,1,1,1,D]")
    dim, batch = x.shape[-1], scale.shape[0]
    rows = x.numel() // dim
    if not (0 < batch < 2**31 and 0 < rows < 2**31):
        raise ValueError("rows and batch must fit positive int32")
    if rows % batch or (x.ndim != 2 and batch != x.shape[0]):
        raise ValueError("modulation batch must match equal-length samples in x")
    if not x.is_cuda:
        raise ValueError("x must be a GPU tensor")
    _check("x", x, x, x.shape)
    _mod("scale", scale, x, batch)
    if shift is not None:
        _mod("shift", shift, x, batch)
    return rows, dim, rows // batch, batch


def _outputs(x, layout, eps, emit_y, save_stats):
    if not isinstance(emit_y, bool) or not isinstance(save_stats, bool):
        raise ValueError("emit_y and save_stats must be bool")
    if (isinstance(eps, bool) or not isinstance(eps, (int, float))
            or not 0 < eps <= torch.finfo(torch.float32).max or ctypes.c_float(eps).value == 0):
        raise ValueError("eps must be finite and positive in float32")
    rows, dim = layout[:2]
    q = torch.empty((rows, dim), dtype=torch.int8, device=x.device)
    if dim % 8 == 0 and q.data_ptr() % 8:
        raise ValueError("q_y must be 8-byte aligned")
    return LayerNormQuant(
        q, torch.empty(rows, device=x.device, dtype=torch.float32),
        torch.empty(rows, device=x.device, dtype=torch.float32) if save_stats else None,
        torch.empty(rows, device=x.device, dtype=torch.float32) if save_stats else None,
        torch.empty_like(x) if emit_y else None,
    )


def bw_ln_mod_quant_rw_bf16(
    x: Tensor, scale: Tensor, shift: Tensor | None = None, *,
    eps: float = 1e-6, emit_y: bool = True, save_stats: bool = True,
) -> LayerNormQuant:
    """Quantize rounded BF16 Y even when emit_y=False."""
    layout = _layout(x, scale, shift)
    result = _outputs(x, layout, eps, emit_y, save_stats)
    _launch("bw_ln_mod_quant_rw_bf16", layout, (x, scale, shift, *result), eps)
    return result


def bw_res_gate_ln_mod_quant_rw_bf16(
    x: Tensor, branch: Tensor, gate: Tensor, scale: Tensor, shift: Tensor | None = None, *,
    eps: float = 1e-6, emit_y: bool = True, save_stats: bool = True,
) -> ResidualLayerNormQuant:
    """The saved and normalized residual is BF16(x + gate * branch)."""
    layout = _layout(x, scale, shift)
    _check("branch", branch, x, x.shape)
    _mod("gate", gate, x, layout[3])
    outputs = _outputs(x, layout, eps, emit_y, save_stats)
    result = ResidualLayerNormQuant(torch.empty_like(x), *outputs)
    _launch("bw_res_gate_ln_mod_quant_rw_bf16", layout, (x, branch, gate, scale, shift, *result), eps)
    return result


def _accumulator(name, param, need):
    if need is None:
        need = param is not None and param.requires_grad
    if not isinstance(need, bool):
        raise ValueError(f"need_{name}_grad must be bool or None")
    if need and param is None:
        raise ValueError(f"{name} is required for its gradient")
    return torch.zeros_like(param, dtype=torch.float32) if need else None


def bw_ln_mod_bwd_bf16(
    x: Tensor, dy: Tensor, scale: Tensor, mean: Tensor, rstd: Tensor, shift: Tensor | None = None, *,
    dx_next: Tensor | None = None, gate: Tensor | None = None, branch: Tensor | None = None,
    need_branch_grad: bool | None = None, need_scale_grad: bool | None = None,
    need_shift_grad: bool | None = None, need_gate_grad: bool | None = None,
) -> LayerNormGrad:
    """Pass X_NEXT as x for the fused case. Gate requests dbranch by default.

    Parameter gradients are FP32 atomic sums and default to requires_grad.
    Shift only supplies gradient metadata. Only dgate needs the saved branch.
    """
    layout = _layout(x, scale, shift)
    _check("dy", dy, x, x.shape)
    _check("mean", mean, x, (layout[0],), torch.float32)
    _check("rstd", rstd, x, (layout[0],), torch.float32)
    if dx_next is not None:
        _check("dx_next", dx_next, x, x.shape)
    if gate is not None:
        _mod("gate", gate, x, layout[3])
    if branch is not None:
        _check("branch", branch, x, x.shape)
        if gate is None:
            raise ValueError("branch requires gate")
    if need_branch_grad is None:
        need_branch_grad = gate is not None
    if not isinstance(need_branch_grad, bool) or (need_branch_grad and gate is None):
        raise ValueError("need_branch_grad must be bool and requires gate if true")
    dg = _accumulator("gate", gate, need_gate_grad)
    if dg is not None and branch is None:
        raise ValueError("branch is required for dgate")
    result = LayerNormGrad(
        torch.empty_like(x), torch.empty_like(x) if need_branch_grad else None,
        _accumulator("scale", scale, need_scale_grad), _accumulator("shift", shift, need_shift_grad), dg,
    )
    _launch("bw_ln_mod_bwd_bf16", layout, (x, dy, scale, mean, rstd, dx_next, gate, branch, *result))
    return result


def _dense_grad(grad):
    if grad is None:
        return None
    grad = grad.resolve_neg().contiguous()
    if grad.shape[-1] % 8 == 0 and grad.data_ptr() % 16:
        return grad.clone()
    return grad


def _bf16(grad):
    return None if grad is None else grad.to(torch.bfloat16)


def _triton_ln_mod_bwd(
    x: Tensor, dy: Tensor, scale: Tensor, mean: Tensor, rstd: Tensor, shift: Tensor | None, *,
    dx_next: Tensor | None = None, gate: Tensor | None = None, branch: Tensor | None = None,
    need_branch_grad: bool = False, need_scale_grad: bool, need_shift_grad: bool, need_gate_grad: bool = False,
) -> LayerNormGrad:
    """Use the saved BF16 residual (or plain input) and HIP's separate FP32 statistics."""
    import triton
    from . import norm_mod

    rows, dim = mean.numel(), x.shape[-1]
    # Flat [M,D] inputs still have B samples, each with M/B tokens.
    tokens = rows // scale.shape[0]
    stats = torch.stack((rstd, mean), dim=-1)
    dx = torch.empty_like(x)
    dbranch = torch.empty_like(x) if need_branch_grad else None
    ds = norm_mod._partial(x, need_scale_grad)
    dg = norm_mod._partial(x, need_gate_grad)
    norm_mod._norm_mod_bwd_dx[(rows,)](
        x, None, None, scale, None, stats, dy, dx, None, None, ds,
        branch, gate, dx_next, dbranch, dg,
        D=dim, BLOCK_D=triton.next_power_of_2(dim), TOKENS=tokens, RMS=False,
        WEIGHT_OFFSET=0.0, SCALE_OFFSET=1.0, TOKEN_GATE=False, TANH_GATE=False,
        num_warps=norm_mod._num_warps(x.device, dim),
    )
    return LayerNormGrad(
        dx, dbranch,
        norm_mod._sum_mod(ds, scale.shape, scale.dtype, None),
        norm_mod._sum_mod(dy, shift.shape, shift.dtype, None) if need_shift_grad else None,
        norm_mod._sum_mod(dg, gate.shape, gate.dtype, None) if need_gate_grad else None,
    )


def _select_ln_mod_bwd(rows, need_scale_grad, need_shift_grad, need_gate_grad=False):
    # gfx936 favors HIP for short frozen batches. Trainable modulation contends on atomicAdd.
    if rows > 4224 or need_scale_grad or need_shift_grad or need_gate_grad:
        return _triton_ln_mod_bwd
    return bw_ln_mod_bwd_bf16


class _LayerNormQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, shift, eps):
        result = bw_ln_mod_quant_rw_bf16(x, scale, shift, eps=eps)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(result.q_y, result.s_y)
        ctx.save_for_backward(x, scale, shift if ctx.needs_input_grad[2] else None, result.mean, result.rstd)
        return result.y_bf16, result.q_y, result.s_y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _dq, _ds):
        x, scale, shift, mean, rstd = ctx.saved_tensors
        if dy is None:
            return None, None, None, None
        needs = ctx.needs_input_grad
        bwd = _select_ln_mod_bwd(mean.numel(), needs[1], needs[2])
        grad = bwd(x, _dense_grad(dy), scale, mean, rstd, shift,
                   need_scale_grad=needs[1], need_shift_grad=needs[2])
        return grad.dx if needs[0] else None, _bf16(grad.dscale), _bf16(grad.dshift), None


class _ResidualLayerNormQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, branch, gate, scale, shift, eps):
        result = bw_res_gate_ln_mod_quant_rw_bf16(x, branch, gate, scale, shift, eps=eps)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(result.q_y, result.s_y)
        needs = ctx.needs_input_grad
        ctx.save_for_backward(result.x_next, scale, shift if needs[4] else None, result.mean, result.rstd,
                              gate, branch if needs[2] else None)
        return result.x_next, result.y_bf16, result.q_y, result.s_y

    @staticmethod
    @once_differentiable
    def backward(ctx, dx_next, dy, _dq, _ds):
        x_next, scale, shift, mean, rstd, gate, branch = ctx.saved_tensors
        needs = ctx.needs_input_grad
        bwd = _select_ln_mod_bwd(mean.numel(), needs[3], needs[4], needs[2])
        grad = bwd(
            x_next, torch.zeros_like(x_next) if dy is None else _dense_grad(dy), scale, mean, rstd, shift,
            dx_next=_dense_grad(dx_next), gate=gate, branch=branch, need_branch_grad=needs[1],
            need_gate_grad=needs[2], need_scale_grad=needs[3], need_shift_grad=needs[4],
        )
        return (grad.dx if needs[0] else None, grad.dbranch, _bf16(grad.dgate),
                _bf16(grad.dscale), _bf16(grad.dshift), None)


def bw_fused_ln_mod_quant(x: Tensor, scale: Tensor, shift: Tensor | None = None, *, eps: float = 1e-6):
    """Return (y, q_y, s_y). Only y carries gradients."""
    return _LayerNormQuant.apply(x, scale, shift, eps)


def bw_fused_res_gate_ln_mod_quant(
    x: Tensor, branch: Tensor, gate: Tensor, scale: Tensor, shift: Tensor | None = None, *, eps: float = 1e-6,
):
    """Return (x_next, y, q_y, s_y). Both BF16 outputs carry gradients."""
    return _ResidualLayerNormQuant.apply(x, branch, gate, scale, shift, eps)
