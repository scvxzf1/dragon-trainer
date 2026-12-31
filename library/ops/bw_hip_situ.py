"""Lazy BF16 SiTU-GLU kernels for Hygon BW. Importing this module does not build HIP."""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
import sys
import tempfile
import threading
from functools import cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from library.runtime.device_backend import get_gcn_arch_name, is_rocm_backend

_HIP_SRC = Path(__file__).resolve().parents[1] / "quantization" / "csrc" / "hip" / "bw_situ_kernels.hip"
_FLAGS = ("-O3", "--offload-arch=gfx936", "-std=c++17", "-shared", "-fPIC")
_SUFFIXES = {"v1": "", "v2": "_v2", "v3": "_v3", "v4": "_v4"}
_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None


@cache
def _is_bw_device(index: int) -> bool:
    arch = get_gcn_arch_name(index)
    return bool(arch and arch.partition(":")[0] == "gfx936")


def bw_situ_enabled(device: torch.device | int | None = None) -> bool:
    """Probe device eligibility without compiling or changing the activation dispatch."""
    if sys.platform != "linux" or not is_rocm_backend():
        return False
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return False
        device = device.index
    if device is None:
        if not torch.cuda.is_available():
            return False
        device = torch.cuda.current_device()
    return _is_bw_device(device)


def _load_library() -> ctypes.CDLL:
    # Share the DTK/ROCm toolchain search and XDG cache with native Jetfire.
    from library.quantization._jetfire_hip_ops import _cache_dir, _find_hipcc

    digest = hashlib.sha256(_HIP_SRC.read_bytes())
    digest.update(repr((_FLAGS, torch.version.hip)).encode())
    path = _cache_dir() / f"bw_situ_gfx936_{digest.hexdigest()[:16]}.so"
    if not path.is_file():
        hipcc = _find_hipcc()
        if not hipcc:
            raise RuntimeError("BW SiTU-GLU requires hipcc from DTK/ROCm or PATH")
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            output = Path(tmp) / path.name
            cmd = [hipcc, *_FLAGS, str(_HIP_SRC), "-o", str(output)]
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as exc:
                details = exc.stderr or exc.stdout or str(exc)
                raise RuntimeError(f"BW SiTU-GLU hipcc failed ({exc.returncode})\n{details}") from exc
            output.replace(path)

    lib = ctypes.CDLL(str(path))
    for suffix in _SUFFIXES.values():
        for direction, pointers in (("fwd", 2), ("bwd", 3)):
            fn = getattr(lib, f"bw_situ_glu_{direction}_bf16{suffix}")
            fn.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            fn.restype = ctypes.c_int
    return lib


def ensure_bw_situ_loaded(device: torch.device | int | None = None) -> ctypes.CDLL:
    """Load all variants on first use. A cached library does not bypass the device check."""
    global _LIB
    if not bw_situ_enabled(device):
        raise RuntimeError(f"BW SiTU-GLU requires a Linux ROCm/DTK gfx936 device, got {device!r}")
    if _LIB is None:
        with _LOCK:
            if _LIB is None:
                try:
                    _LIB = _load_library()
                except (OSError, AttributeError, ImportError) as exc:
                    raise RuntimeError(f"Could not build/load BW SiTU-GLU for gfx936: {exc}") from exc
    return _LIB


def _launch(
    lib: ctypes.CDLL, suffix: str, x: torch.Tensor, dst: torch.Tensor, dy: torch.Tensor | None = None,
) -> None:
    half = x.shape[-1] // 2
    rows = x.numel() // (2 * half)
    if not rows:
        return
    if max(rows, half) > 2**31 - 1:
        raise ValueError("BW SiTU-GLU rows and half must fit signed 32-bit integers")
    direction = "fwd" if dy is None else "bwd"
    name = f"bw_situ_glu_{direction}_bf16{suffix}"
    args = () if dy is None else (dy.data_ptr(),)
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream().cuda_stream
        rc = getattr(lib, name)(*args, x.data_ptr(), dst.data_ptr(), rows, half, stream)
    if rc:
        raise RuntimeError(f"{name} failed with HIP error {rc} (rows={rows}, half={half})")


class _BWSituGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, up_gate: torch.Tensor, suffix: str) -> torch.Tensor:
        ctx.lib = ensure_bw_situ_loaded(up_gate.device)
        ctx.suffix = suffix
        x = up_gate.contiguous()
        ctx.save_for_backward(x)
        out = x.new_empty((*x.shape[:-1], x.shape[-1] // 2))
        _launch(ctx.lib, suffix, x, out)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        if grad_out.device != x.device or grad_out.dtype != x.dtype:
            raise RuntimeError("BW SiTU-GLU gradient must match the input device and dtype")
        dx = torch.empty_like(x)
        _launch(ctx.lib, ctx.suffix, x, dx, grad_out.contiguous())
        return dx, None


def bw_fused_situ_glu(up_gate: torch.Tensor, *, variant: str = "v1") -> torch.Tensor:
    """Apply SiTU-GLU to BF16 [..., hidden | gate].

    v1/v2 are the original exponential variants. v3 uses a rational tanh
    and v4 combines two exponentials with paired 256-thread tiles.
    """
    if not up_gate.is_cuda:
        raise RuntimeError("BW SiTU-GLU requires a ROCm/DTK device tensor")
    if up_gate.dtype != torch.bfloat16:
        raise TypeError("BW SiTU-GLU requires bfloat16 input")
    if not up_gate.ndim or not up_gate.shape[-1] or up_gate.shape[-1] % 2:
        raise ValueError("SiTU-GLU requires a non-empty even last dimension")
    if variant not in _SUFFIXES:
        raise ValueError(f"BW SiTU-GLU variant must be one of {tuple(_SUFFIXES)}")
    return _BWSituGLU.apply(up_gate, _SUFFIXES[variant])
