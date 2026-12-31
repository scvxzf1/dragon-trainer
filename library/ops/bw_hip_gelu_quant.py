"""Lazy exact GELU + rowwise INT8 for the Anima MLP on Hygon BW Wave64."""
from __future__ import annotations

import ctypes
import hashlib
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from library.runtime.device_backend import get_gcn_arch_name, is_rocm_backend, is_wavefront64

_SRC = Path(__file__).resolve().parents[1] / "quantization/csrc/hip/bw_gelu_quant_kernels.hip"
_FLAGS = ("-O3", "--offload-arch=gfx936", "-std=c++17", "-shared", "-fPIC")
_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None


class GeluQuant(NamedTuple):
    q_y: Tensor
    s_y: Tensor
    y_bf16: Tensor | None


def bw_gelu_quant_enabled(device: torch.device | int | None = None) -> bool:
    """Check the current or requested device without loading a shared library."""
    if sys.platform != "linux" or not is_rocm_backend():
        return False
    if isinstance(device, torch.device) and device.type != "cuda":
        return False
    arch = get_gcn_arch_name(device)
    return bool(arch and arch.partition(":")[0] == "gfx936" and is_wavefront64(device))


def _load_library() -> ctypes.CDLL:
    from library.quantization._jetfire_hip_ops import _cache_dir, _find_hipcc

    hipcc = _find_hipcc()
    if not hipcc:
        raise RuntimeError("BW GELU quant requires hipcc from DTK/ROCm or PATH")
    digest = hashlib.sha256(_SRC.read_bytes())
    digest.update(repr((_FLAGS, hipcc, Path(hipcc).stat().st_mtime_ns, torch.version.hip)).encode())
    path = _cache_dir() / f"bw_gelu_quant_gfx936_{digest.hexdigest()[:20]}.so"
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            output = Path(tmp) / path.name
            cmd = [hipcc, *_FLAGS, str(_SRC), "-o", str(output)]
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as exc:
                details = exc.stderr or exc.stdout or str(exc)
                raise RuntimeError(f"BW GELU quant hipcc failed ({exc.returncode})\n{details}") from exc
            output.replace(path)

    lib = ctypes.CDLL(str(path))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.bw_gelu_quant_rw_bf16.argtypes = [ptr] * 4 + [integer] * 3 + [ptr]
    lib.bw_gelu_quant_rw_bf16.restype = integer
    lib.bw_gelu_bwd_bf16.argtypes = [ptr] * 3 + [integer] * 2 + [ptr]
    lib.bw_gelu_bwd_bf16.restype = integer
    return lib


def ensure_bw_gelu_quant_loaded(device: torch.device | int | None = None) -> ctypes.CDLL:
    """Build on first use and check device eligibility even on a cache hit."""
    global _LIB
    if not bw_gelu_quant_enabled(device):
        raise RuntimeError(f"BW GELU quant requires Linux ROCm/DTK gfx936 Wave64, got {device!r}")
    if _LIB is None:
        with _LOCK:
            if _LIB is None:
                try:
                    _LIB = _load_library()
                except (OSError, AttributeError, ImportError) as exc:
                    raise RuntimeError(f"Could not build/load BW GELU quant for gfx936: {exc}") from exc
    return _LIB


def _check_tensor(t: Tensor, name: str) -> None:
    if not isinstance(t, Tensor) or t.dtype != torch.bfloat16:
        raise TypeError(f"BW GELU requires a bfloat16 tensor for {name}")
    if not t.is_contiguous() or t.is_neg():
        raise ValueError(f"BW GELU requires contiguous {name} without a negative view bit")


def _matrix_shape(x: Tensor) -> tuple[int, int]:
    _check_tensor(x, "x")
    if x.ndim < 2 or x.shape[-1] <= 0:
        raise ValueError("Expected [..., K] with ndim >= 2 and K > 0")
    k = x.shape[-1]
    rows = x.numel() // k
    if max(rows, k) > 2**31 - 1:
        raise ValueError("BW GELU rows and K must fit signed int32")
    return rows, k


def bw_gelu_quant_rw_bf16(x: Tensor, *, emit_y: bool = True, threads: int = 256) -> GeluQuant:
    """Return INT8 [rows,K], FP32 [rows] and optional BF16 Y shaped like X.

    All leading dimensions flatten into rows. Quantization always consumes the
    BF16-rounded GELU, including when emit_y=False. Zero rows have zero scale.
    """
    rows, k = _matrix_shape(x)
    if not isinstance(emit_y, bool) or not isinstance(threads, int) or threads not in (256, 512):
        raise ValueError("Expected boolean emit_y and threads=256 or 512")
    if torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError("BW GELU quant is forward-only. Use bw_fused_gelu_quant or torch.no_grad()")
    if not x.is_cuda:
        raise RuntimeError("BW GELU quant requires a ROCm/DTK device tensor")
    with torch.cuda.device(x.device):
        lib = ensure_bw_gelu_quant_loaded(x.device)
        q = x.new_empty((rows, k), dtype=torch.int8)
        s = x.new_empty((rows,), dtype=torch.float32)
        y = torch.empty_like(x) if emit_y else None
        if rows:
            rc = lib.bw_gelu_quant_rw_bf16(
                x.data_ptr(), q.data_ptr(), s.data_ptr(), y.data_ptr() if y is not None else None,
                rows, k, threads, torch.cuda.current_stream().cuda_stream,
            )
            if rc:
                raise RuntimeError(f"bw_gelu_quant_rw_bf16 failed with HIP error {rc} ({rows=}, {k=}, {threads=})")
    return GeluQuant(q, s, y)


def bw_gelu_bwd_bf16(x: Tensor, dy: Tensor) -> Tensor:
    """Apply the exact GELU derivative to a contiguous BF16 cotangent."""
    rows, k = _matrix_shape(x)
    _check_tensor(dy, "dy")
    if dy.shape != x.shape or dy.device != x.device:
        raise ValueError("BW GELU dy must match the shape and device of x")
    if not x.is_cuda:
        raise RuntimeError("BW GELU backward requires a ROCm/DTK device tensor")
    with torch.cuda.device(x.device):
        lib = ensure_bw_gelu_quant_loaded(x.device)
        dx = torch.empty_like(x)
        if rows:
            rc = lib.bw_gelu_bwd_bf16(
                x.data_ptr(), dy.data_ptr(), dx.data_ptr(), rows, k, torch.cuda.current_stream().cuda_stream,
            )
            if rc:
                raise RuntimeError(f"bw_gelu_bwd_bf16 failed with HIP error {rc} ({rows=}, {k=})")
    return dx


class _BWGeluQuantFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor):
        q_y, s_y, y = bw_gelu_quant_rw_bf16(x, emit_y=True)
        if y is None:
            raise RuntimeError("BW GELU quant did not emit the BF16 activation")
        ctx.save_for_backward(x)
        ctx.mark_non_differentiable(q_y, s_y)
        ctx.set_materialize_grads(False)
        return y, q_y, s_y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _dq, _ds):
        if dy is None:
            return None
        (x,) = ctx.saved_tensors
        return torch.ops.aten.gelu_backward.default(dy, x, approximate="none")


def bw_fused_gelu_quant(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return differentiable exact BF16 GELU and non-differentiable row codes and scales."""
    return _BWGeluQuantFn.apply(x)
