"""v4 SiTU-GLU + activation quantization for Hygon BW Wave64.

No HIP build on import. The training wrapper uses the existing v4 backward
and keeps the BF16 activation for the ffn_down LoRA projection.
"""
from __future__ import annotations

import ctypes
import hashlib
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from library.ops.bw_hip_situ import _FLAGS, _SUFFIXES, _launch, bw_situ_enabled, ensure_bw_situ_loaded
from library.runtime.device_backend import is_wavefront64

_SRC = Path(__file__).resolve().parents[1] / "quantization/csrc/hip/bw_situ_quant_kernels.hip"
_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None


class SituQuant(NamedTuple):
    q_y: Tensor
    s_y: Tensor
    y_bf16: Tensor | None


def _load_library() -> ctypes.CDLL:
    from library.quantization._jetfire_hip_ops import _cache_dir, _find_hipcc

    hipcc = _find_hipcc()
    if not hipcc:
        raise RuntimeError("BW SiTU quant requires hipcc from DTK/ROCm or PATH")
    key = hashlib.sha256(_SRC.read_bytes())
    key.update(repr((_FLAGS, hipcc, Path(hipcc).stat().st_mtime_ns, torch.version.hip)).encode())
    path = _cache_dir() / f"bw_situ_quant_gfx936_{key.hexdigest()[:20]}.so"
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            output = Path(tmp) / path.name
            cmd = [hipcc, *_FLAGS, str(_SRC), "-o", str(output)]
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as exc:
                details = exc.stderr or exc.stdout or str(exc)
                raise RuntimeError(f"BW SiTU quant hipcc failed ({exc.returncode})\n{details}") from exc
            output.replace(path)

    lib = ctypes.CDLL(str(path))
    fn = lib.bw_situ_glu_quant_rw_bf16
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return lib


def ensure_bw_situ_quant_loaded(device: torch.device | int | None = None) -> ctypes.CDLL:
    """Use the SiTU gfx936 probe and additionally require Wave64."""
    global _LIB
    if not bw_situ_enabled(device) or not is_wavefront64(device):
        raise RuntimeError(f"BW SiTU quant requires a Linux ROCm/DTK gfx936 Wave64 device, got {device!r}")
    if _LIB is None:
        with _LOCK:
            if _LIB is None:
                _LIB = _load_library()
    return _LIB


def bw_situ_glu_quant_rw_bf16(
    combined: Tensor, *, emit_y: bool = True, threads: int = 512,
) -> SituQuant:
    """Quantize contiguous BF16 [M,2K] or [B,T,2K] with M = B*T.

    Returns INT8 [M,K], FP32 [M] and optionally BF16 [M,K] or [B,T,K].
    Use emit_y=False only if the caller can consume Q and S alone. There is
    no column scale in this forward op. Zero rows have zero codes and scale.
    """
    if not combined.is_cuda:
        raise RuntimeError("BW SiTU quant requires a ROCm/DTK device tensor")
    if combined.dtype != torch.bfloat16:
        raise TypeError("BW SiTU quant requires bfloat16 input")
    if combined.ndim not in (2, 3) or not combined.shape[-1] or combined.shape[-1] % 2:
        raise ValueError("Expected combined [M,2K] or [B,T,2K] with K > 0")
    if not combined.is_contiguous() or combined.is_neg():
        raise ValueError("BW SiTU quant requires contiguous input without a negative view bit")
    if not isinstance(emit_y, bool) or not isinstance(threads, int) or threads not in (256, 512):
        raise ValueError("Expected boolean emit_y and threads=256 or 512")
    if torch.is_grad_enabled() and combined.requires_grad:
        raise RuntimeError("BW SiTU quant is forward-only. Call from a custom autograd forward or under no_grad")

    k = combined.shape[-1] // 2
    rows = combined.numel() // (2 * k)
    if max(rows, k) > 2**31 - 1:
        raise ValueError("BW SiTU quant rows and K must fit signed 32-bit integers")
    with torch.cuda.device(combined.device):
        lib = ensure_bw_situ_quant_loaded(combined.device)
        q = combined.new_empty((rows, k), dtype=torch.int8)
        s = combined.new_empty((rows,), dtype=torch.float32)
        y = combined.new_empty((*combined.shape[:-1], k)) if emit_y else None
        if rows:
            rc = lib.bw_situ_glu_quant_rw_bf16(
                combined.data_ptr(), q.data_ptr(), s.data_ptr(), y.data_ptr() if y is not None else None,
                rows, k, threads, torch.cuda.current_stream().cuda_stream,
            )
            if rc:
                raise RuntimeError(f"bw_situ_glu_quant_rw_bf16 failed with HIP error {rc} ({rows=}, {k=}, {threads=})")
    return SituQuant(q, s, y)


class _BWSituGLUQuantFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, combined: Tensor):
        # Resolve the backward kernel while the caller can still fall back.
        if ctx.needs_input_grad[0]:
            ctx.lib = ensure_bw_situ_loaded(combined.device)
        q_y, s_y, y = bw_situ_glu_quant_rw_bf16(combined, emit_y=True, threads=256)
        if y is None:
            raise RuntimeError("BW SiTU quant did not emit the BF16 activation")
        ctx.save_for_backward(combined)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(q_y, s_y)
        return y, q_y, s_y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _dq, _ds):
        if dy is None:
            return None
        (combined,) = ctx.saved_tensors
        if dy.device != combined.device or dy.dtype != combined.dtype:
            raise RuntimeError("BW SiTU-GLU gradient must match the input device and dtype")
        dx = torch.empty_like(combined)
        _launch(ctx.lib, _SUFFIXES["v4"], combined, dx, dy.resolve_neg().contiguous())
        return dx


def bw_fused_situ_glu_quant(combined: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return differentiable BF16 Y and its non-differentiable rowwise Q, S."""
    return _BWSituGLUQuantFn.apply(combined)
