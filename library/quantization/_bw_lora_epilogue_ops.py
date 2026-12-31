"""Standalone gfx936 rank-16 HIP epilogues. Backward takes pre-scaled d_lx and DW[16, K]."""
from __future__ import annotations

import ctypes
import hashlib
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import torch

from library.runtime.device_backend import is_rocm_backend

from ._jetfire_hip_ops import (
    _cache_dir,
    _current_stream_ptr,
    _detect_offload_arch,
    _find_hipcc,
)

_SRC = Path(__file__).resolve().parent / "csrc" / "hip" / "bw_lora_epilogue_kernels.hip"
_FLAGS = ("-O3", "--offload-arch=gfx936", "-std=c++17", "-shared", "-fPIC")
_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    tail = [ptr, integer, integer, ptr]  # output, M, N/K, current stream
    for version in ("v2", "v3", "v4"):
        forward = getattr(lib, f"bw_epilogue_i32_bf16_lora16_{version}")
        forward.argtypes = [ptr] * 6 + [ctypes.c_float] + tail
        forward.restype = integer
        backward = getattr(lib, f"bw_epilogue_i32_bf16_lora16_bwd_{version}")
        backward.argtypes = [ptr] * 4 + tail
        backward.restype = integer
    lib.bw_lora16_v4_resources.argtypes = [integer, ctypes.POINTER(integer)]
    lib.bw_lora16_v4_resources.restype = integer
    return lib


def bw_lora16_v4_resources(lib: ctypes.CDLL) -> dict[str, dict[str, int]]:
    """Read compiled HIP attributes for each specialization on the current device."""
    modes = ("fwd", "fwd_sb", "fwd_bias", "fwd_sb_bias", "bwd")
    result = {}
    for mode, name in enumerate(modes):
        values = (ctypes.c_int * 3)()
        rc = lib.bw_lora16_v4_resources(mode, values)
        if rc:
            raise RuntimeError(f"hipFuncGetAttributes for v4 {name} failed with HIP error {rc}")
        result[name] = {"num_regs": values[0], "lds_bytes": values[1], "local_bytes_per_thread": values[2]}
    return result


def ensure_bw_lora_epilogue_loaded(device: torch.device | int | None = None) -> ctypes.CDLL:
    """Build on first use, rejecting non-BW devices even if a library is cached."""
    global _LIB
    if sys.platform != "linux" or not is_rocm_backend() or not torch.cuda.is_available():
        raise RuntimeError("BW LoRA16 epilogues require a Linux HIP build of PyTorch")
    if isinstance(device, torch.device) and device.type != "cuda":
        raise ValueError(f"Expected a HIP device, got {device}")
    arch = _detect_offload_arch(device)
    if arch != "gfx936" or getattr(torch.cuda.get_device_properties(device), "warp_size", 64) != 64:
        raise RuntimeError(f"BW LoRA16 epilogues require gfx936 wave64, got {arch}")
    if _LIB is not None:
        return _LIB
    with _LOCK:
        if _LIB is None:
            digest = hashlib.sha256(_SRC.read_bytes())
            digest.update(repr((_FLAGS, torch.version.hip)).encode())
            path = _cache_dir() / f"bw_lora_epilogue_gfx936_{digest.hexdigest()[:16]}.so"
            if not path.is_file():
                hipcc = _find_hipcc()
                if not hipcc:
                    raise RuntimeError("hipcc not found for BW LoRA16 epilogues")
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    tmp_so = Path(tmp) / path.name
                    subprocess.run([hipcc, *_FLAGS, str(_SRC), "-o", str(tmp_so)], check=True)
                    tmp_so.replace(path)
            _LIB = _bind(ctypes.CDLL(str(path)))
        return _LIB


def _check(
    name: str, x: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype,
    device: torch.device, alignment: int,
) -> None:
    if x.device != device or x.shape != shape or x.dtype != dtype or not x.is_contiguous():
        raise ValueError(f"{name} must be contiguous {dtype} {shape} on {device}")
    if x.data_ptr() % alignment:
        raise ValueError(f"{name} must be {alignment}-byte aligned")


def _run(
    version: str, c: torch.Tensor, sa: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
    *, backward: bool, sb: torch.Tensor | None = None, bias: torch.Tensor | None = None,
    scale: float = 1.0,
) -> torch.Tensor:
    if c.ndim != 2 or c.device.type != "cuda":
        raise ValueError("C must be a 2-D HIP tensor")
    m, n = c.shape
    if max(m, n) > 2**31 - 1:
        raise ValueError("BW LoRA16 dimensions must fit in int32")
    dev = c.device
    vector = version in ("v3", "v4") and n % 4 == 0
    _check("C", c, (m, n), torch.int32, dev, 16 if vector else 4)
    _check("SA", sa, (m,), torch.float32, dev, 4)
    _check("d_lx" if backward else "LX", a, (m, 16), torch.bfloat16, dev, 8)
    if backward:
        _check("DW", b, (16, n), torch.bfloat16, dev, 2)
    else:
        _check("UP", b, (n, 16), torch.bfloat16, dev, 8)
        if sb is not None:
            _check("SB", sb, (n,), torch.float32, dev, 16 if vector else 4)
        if bias is not None:
            _check("bias", bias, (n,), torch.bfloat16, dev, 8 if vector else 2)

    with torch.cuda.device(dev):
        lib = ensure_bw_lora_epilogue_loaded(dev)
        y = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
        head = (c.data_ptr(), sa.data_ptr())
        tail = (y.data_ptr(), m, n, _current_stream_ptr(dev))
        if backward:
            fn = getattr(lib, f"bw_epilogue_i32_bf16_lora16_bwd_{version}")
            rc = fn(*head, a.data_ptr(), b.data_ptr(), *tail)
        else:
            fn = getattr(lib, f"bw_epilogue_i32_bf16_lora16_{version}")
            rc = fn(*head, sb.data_ptr() if sb is not None else None,
                    bias.data_ptr() if bias is not None else None,
                    a.data_ptr(), b.data_ptr(), float(scale), *tail)
        if rc:
            raise RuntimeError(f"{fn.__name__} failed with HIP error {rc}")
        return y


def bw_epilogue_i32_bf16_lora16_v2(
    c: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor | None, bias: torch.Tensor | None,
    lx: torch.Tensor, up: torch.Tensor, lora_scale: float,
) -> torch.Tensor:
    """Register-only forward, with optional SB and bias. UP has shape [N, 16]."""
    return _run("v2", c, sa, lx, up, backward=False, sb=sb, bias=bias, scale=lora_scale)


def bw_epilogue_i32_bf16_lora16_v3(
    c: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor | None, bias: torch.Tensor | None,
    lx: torch.Tensor, up: torch.Tensor, lora_scale: float,
) -> torch.Tensor:
    """Vectorized forward with a BF16 delta staged through 8 KiB of LDS."""
    return _run("v3", c, sa, lx, up, backward=False, sb=sb, bias=bias, scale=lora_scale)


def bw_epilogue_i32_bf16_lora16_bwd_v2(
    c: torch.Tensor, sa: torch.Tensor, d_lx: torch.Tensor, dw: torch.Tensor,
) -> torch.Tensor:
    """Register-only dX = C * SA[:, None] + d_lx @ DW."""
    return _run("v2", c, sa, d_lx, dw, backward=True)


def bw_epilogue_i32_bf16_lora16_bwd_v3(
    c: torch.Tensor, sa: torch.Tensor, d_lx: torch.Tensor, dw: torch.Tensor,
) -> torch.Tensor:
    """Vectorized dX using a BF16 delta and the original row-major DW."""
    return _run("v3", c, sa, d_lx, dw, backward=True)


def bw_epilogue_i32_bf16_lora16_v4(
    c: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor | None, bias: torch.Tensor | None,
    lx: torch.Tensor, up: torch.Tensor, lora_scale: float,
) -> torch.Tensor:
    """Two 64-column passes sharing LX, UP and optional SB. Uses v3 for N % 8 != 0."""
    return _run("v4", c, sa, lx, up, backward=False, sb=sb, bias=bias, scale=lora_scale)


def bw_epilogue_i32_bf16_lora16_bwd_v4(
    c: torch.Tensor, sa: torch.Tensor, d_lx: torch.Tensor, dw: torch.Tensor,
) -> torch.Tensor:
    """Two-pass dX using staged DW[16, K] and pre-scaled d_lx. Uses v3 for K % 8 != 0."""
    return _run("v4", c, sa, d_lx, dw, backward=True)


@torch.no_grad()
def check_bw_lora16_lane_mapping(device: torch.device) -> None:
    """Exact basis probe for the jetfire_bw_kernels.hip wave64 fragment convention.

    A/B use row or column lane & 15 and rank 4*(lane >> 4) + [0,3].
    Each result lane writes columns (lane >> 4) + {0,4,8,12} within its tile.
    One-hot rows select a distinct rank value at each column, including both tails.
    """
    m, n = 81, 200  # Full tile plus 64+8 columns in v4, including the second pass.
    rows = torch.arange(m, device=device) % 16
    a = torch.eye(16, device=device)[rows].bfloat16()
    up = ((torch.arange(n * 16, device=device).reshape(n, 16) % 251) - 125).bfloat16()
    expected = up.T[rows]
    c = torch.zeros((m, n), device=device, dtype=torch.int32)
    sa = torch.ones(m, device=device, dtype=torch.float32)
    sb = torch.ones(n, device=device, dtype=torch.float32)
    dw = up.T.contiguous()
    for fn in (bw_epilogue_i32_bf16_lora16_v2, bw_epilogue_i32_bf16_lora16_v3, bw_epilogue_i32_bf16_lora16_v4):
        torch.testing.assert_close(fn(c, sa, sb, None, a, up, 1.0), expected, rtol=0, atol=0)
    for fn in (
        bw_epilogue_i32_bf16_lora16_bwd_v2,
        bw_epilogue_i32_bf16_lora16_bwd_v3,
        bw_epilogue_i32_bf16_lora16_bwd_v4,
    ):
        torch.testing.assert_close(fn(c, sa, a, dw), expected, rtol=0, atol=0)
