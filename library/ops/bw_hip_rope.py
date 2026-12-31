"""Opt-in gfx936 Q/K RMSNorm + split-half RoPE. No compilation at import.

DRAGON_BW_ROPE=off (default), v1, v2 or v3 controls the integration gate. Calling
the operator directly opts in, so benchmarks can compare variants without
changing process state. The operator never silently substitutes another backend.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from library.runtime.device_backend import get_gcn_arch_name, is_rocm_backend

_SOURCE = Path(__file__).resolve().parents[1] / "quantization/csrc/hip/bw_rope_kernels.hip"
_FLAGS = ("-O3", "--offload-arch=gfx936", "-std=c++17", "-shared", "-fPIC")
_PTR = ctypes.c_void_p
_SUFFIX = {"v1": "", "v2": "_v2", "v3": "_v3"}


class _Side(ctypes.Structure):
    _fields_ = [
        ("x", _PTR), ("weight", _PTR), ("inv", _PTR), ("dy", _PTR), ("out", _PTR), ("dw", _PTR),
        ("token_stride", ctypes.c_uint64), ("weight_fp32", ctypes.c_int),
    ]


class _Args(ctypes.Structure):
    _fields_ = [
        ("q", _Side), ("k", _Side), ("cos", _PTR), ("sin", _PTR),
        ("batch", ctypes.c_int), ("length", ctypes.c_int), ("heads", ctypes.c_int),
        ("table_batch", ctypes.c_int), ("width", ctypes.c_int), ("table_fp32", ctypes.c_int),
        ("out_bhsd", ctypes.c_int), ("eps", ctypes.c_float), ("weight_offset", ctypes.c_float),
    ]


def _mode() -> str:
    value = os.environ.get("DRAGON_BW_ROPE", "off").strip().lower()
    if value in {"1", "on", "true"}:
        return "v1"
    return value if value in _SUFFIX else "off"


@cache
def _is_bw(index: int) -> bool:
    if (get_gcn_arch_name(index) or "").partition(":")[0] != "gfx936":
        return False
    warp = getattr(torch.cuda.get_device_properties(index), "warp_size", None)
    return warp is None or warp == 64


def _supported(device: torch.device | int | None) -> bool:
    if not is_rocm_backend() or not torch.cuda.is_available():
        return False
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return False
        device = device.index
    return _is_bw(torch.cuda.current_device() if device is None else device)


def bw_rope_enabled(device: torch.device | int | None = None) -> bool:
    """Check the opt-in switch and target device without compiling."""
    return _mode() != "off" and _supported(device)


@cache
def _load_library() -> ctypes.CDLL:
    candidates = ("/opt/dtk/bin/hipcc", "/opt/rocm/bin/hipcc", "hipcc")
    hipcc = next((path for name in candidates if (path := shutil.which(name))), None)
    if not hipcc:
        raise RuntimeError("BW RoPE requires hipcc (DTK/ROCm)")
    stamp = (hipcc, os.stat(hipcc).st_mtime_ns, torch.version.hip, _FLAGS)
    digest = hashlib.sha256(repr(stamp).encode() + _SOURCE.read_bytes()).hexdigest()
    directory = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "dragon_trainer/hip"
    path = directory / f"bw_rope_gfx936_{digest}.so"
    if not path.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        # Only publish a complete library, even on concurrent first loads.
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            output = Path(tmp) / path.name
            cmd = [hipcc, *_FLAGS, str(_SOURCE), "-o", str(output)]
            subprocess.run(cmd, check=True)
            output.replace(path)
    library = ctypes.CDLL(str(path))
    for direction in ("fwd", "bwd"):
        for suffix in _SUFFIX.values():
            fn = getattr(library, f"bw_qknorm_rope_{direction}{suffix}_bf16")
            fn.argtypes = (ctypes.POINTER(_Args), _PTR)
            fn.restype = ctypes.c_int
    return library


def ensure_bw_rope_loaded(device: torch.device | int | None = None) -> ctypes.CDLL | None:
    """Return None on unsupported devices. Surface compiler/loader failures on BW."""
    return _load_library() if _supported(device) else None


def _token_stride(x: torch.Tensor) -> int:
    # unflatten may change singleton strides even on a packed QKV view.
    if x.size(1) > 1:
        return x.stride(1)
    return x.stride(0) if x.size(0) > 1 else x.size(2) * 128


def _aligned(t: torch.Tensor, width: int = 2, *, packed: bool = False) -> torch.Tensor:
    # contiguous() alone can preserve an unaligned storage offset. Packed
    # projection strides must preserve alignment for every token (v3 uses 4).
    if t.data_ptr() % (width * t.element_size()) == 0:
        if t.is_contiguous():
            return t
        if packed:
            b, s, h, d = t.shape
            stride = _token_stride(t)
            flat = b == 1 or s == 1 or t.stride(0) == s * stride
            if flat and t.stride()[2:] == (d, 1) and stride >= h * d and stride % width == 0:
                return t
    return t.clone(memory_format=torch.contiguous_format)


def _tables(cos, sin, q, width=2):
    b, s = q.shape[:2]
    if cos.shape != sin.shape or cos.ndim != 3 or cos.size(0) not in (1, b) or cos.size(1) != s:
        raise ValueError("expected matching cos/sin [1 or B, S, 64 or 128]")
    if cos.size(2) not in (64, 128):
        raise ValueError("expected compact or duplicated split-half tables of width 64 or 128")
    if any(t.device != q.device or not t.is_floating_point() for t in (cos, sin)):
        raise ValueError("cos/sin must be floating-point tensors on the Q/K device")
    dtype = torch.bfloat16 if cos.dtype == sin.dtype == torch.bfloat16 else torch.float32
    if cos.stride(0) == sin.stride(0) == 0:
        cos, sin = cos[:1], sin[:1]
    return tuple(_aligned(t.detach().to(dtype), width) for t in (cos, sin))


def _weight(w, q, width=2):
    if w is None:
        return None
    if w.shape != (128,) or w.device != q.device or not w.is_floating_point():
        raise ValueError("norm weights must be floating-point [128] on the Q/K device")
    return _aligned(w if w.dtype == torch.bfloat16 else w.float(), width)


def _ptr(t):
    return None if t is None else t.data_ptr()


def _side(x, w, inv, out, dy=None, dw=None):
    return _Side(
        x.data_ptr(), _ptr(w), _ptr(inv), _ptr(dy), _ptr(out), _ptr(dw),
        _token_stride(x), w is not None and w.dtype == torch.float32,
    )


def _launch(ctx, direction, q_side, k_side, cos, sin):
    b, s, h = ctx.shape[:3]
    args = _Args(
        q_side, k_side, cos.data_ptr(), sin.data_ptr(), b, s, h, cos.size(0), cos.size(2),
        cos.dtype == torch.float32, ctx.bhsd, ctx.eps, ctx.offset,
    )
    name = f"bw_qknorm_rope_{direction}{ctx.suffix}_bf16"
    with torch.cuda.device(cos.device):
        stream = torch.cuda.current_stream(cos.device).cuda_stream
        rc = getattr(ctx.library, name)(ctypes.byref(args), stream)
    if rc:
        raise RuntimeError(f"{name} failed with HIP error {rc}")


class _BWRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, qw, kw, options):
        ctx.library, ctx.suffix, ctx.bhsd, ctx.eps, ctx.offset, save_inv, ctx.width = options
        ctx.shape = q.shape
        ctx.set_materialize_grads(False)
        b, s, h, d = q.shape
        shape = (b, h, s, d) if ctx.bhsd else q.shape
        yq, yk = q.new_empty(shape), k.new_empty(shape)

        def cache_inv(w, i):
            if save_inv and w is not None and (ctx.needs_input_grad[i] or ctx.needs_input_grad[4 + i]):
                return torch.empty(b * s * h, device=q.device, dtype=torch.float32)
            return None

        iq, ik = cache_inv(qw, 0), cache_inv(kw, 1)
        _launch(ctx, "fwd", _side(q, qw, iq, yq), _side(k, kw, ik, yk), cos, sin)
        ctx.save_for_backward(q, k, cos, sin, qw, kw, iq, ik)
        return yq, yk

    @staticmethod
    @once_differentiable
    def backward(ctx, dyq, dyk):
        q, k, cos, sin, qw, kw, iq, ik = ctx.saved_tensors

        def buffers(dy, i):
            if dy is None:
                return None, None, None
            dx = q.new_empty(ctx.shape) if ctx.needs_input_grad[i] else None
            dw = q.new_zeros(128, dtype=torch.float32) if ctx.needs_input_grad[4 + i] else None
            return _aligned(dy, ctx.width), dx, dw

        dyq, dq, dqw = buffers(dyq, 0)
        dyk, dk, dkw = buffers(dyk, 1)
        _launch(ctx, "bwd", _side(q, qw, iq, dq, dyq, dqw), _side(k, kw, ik, dk, dyk, dkw), cos, sin)
        return (
            dq, dk, None, None, dqw.to(qw.dtype) if dqw is not None else None,
            dkw.to(kw.dtype) if dkw is not None else None, None,
        )


def bw_fused_qknorm_rope_cos_sin(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_weight: torch.Tensor | None = None,
    k_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    interleaved: bool = False,
    layout: str = "bshd",
    out_layout: str = "bshd",
    weight_offset: float = 0.0,
    *,
    variant: str | None = None,
    save_inv: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate matching BF16 [B,S,H,128] Q/K into contiguous BSHD or BHSD.

    Each optional weight enables FP32 RMSNorm on its side. Constant [1 or B,S,64]
    tables describe all 64 pairs. Width 128 must be two identical halves as in
    MOSS (only the first is read). Set save_inv=False to recompute in backward.
    """
    if layout != "bshd" or interleaved or out_layout not in ("bshd", "bhsd"):
        raise ValueError("BW RoPE requires split-half BSHD inputs and BSHD or BHSD output")
    if q.ndim != 4 or q.shape != k.shape or q.size(-1) != 128 or not q.numel():
        raise ValueError("BW RoPE requires matching nonempty [B, S, H, 128] Q and K")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or q.device != k.device:
        raise ValueError("Q and K must be BF16 on the same device")
    if variant is None:
        mode = _mode()
        variant = "v1" if mode == "off" else mode
    if variant not in _SUFFIX:
        raise ValueError("expected variant='v1', 'v2' or 'v3'")
    b, s, h, _ = q.shape
    if variant == "v3":
        blocks = (b * s + 3) // 4
    else:
        blocks = b * s * h if variant == "v1" else b * s * ((h + 7) // 8)
    if b * s * h >= 2**31 or blocks * (64 if variant == "v1" else 256) >= 2**32:
        raise OverflowError("BW RoPE launch exceeds the HIP grid limit")
    if not math.isfinite(eps) or eps < 0 or not math.isfinite(weight_offset):
        raise ValueError("expected finite nonnegative eps and finite weight_offset")
    library = ensure_bw_rope_loaded(q.device)
    if library is None:
        raise RuntimeError("BW RoPE requires a Hygon gfx936 wave64 HIP device")
    width = 4 if variant == "v3" else 2
    cos, sin = _tables(cos, sin, q, width)
    qw, kw = _weight(q_weight, q, width), _weight(k_weight, q, width)
    options = (
        library, _SUFFIX[variant], out_layout == "bhsd",
        eps, weight_offset, save_inv and torch.is_grad_enabled(), width,
    )
    return _BWRoPE.apply(_aligned(q, width, packed=True), _aligned(k, width, packed=True), cos, sin, qw, kw, options)
