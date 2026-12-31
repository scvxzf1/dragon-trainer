"""Lazy ctypes wrapper for the SM75 FP16 FlashAttention-2 backward PTX kernel."""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_SOURCE = Path(__file__).resolve().parent / "csrc" / "sm75_fa2_bwd.cu"
_HEAD_DIM = 128
_CONDA_CUDA128 = Path("/opt/conda-envs/cuda128/bin")
_LIB_CACHE: dict[str, ctypes.CDLL | None] = {}
_LOGGED_DISABLED = False


def _find_nvcc_and_ccbin() -> tuple[str, str | None] | None:
    conda_nvcc = _CONDA_CUDA128 / "nvcc"
    conda_gxx = _CONDA_CUDA128 / "x86_64-conda-linux-gnu-g++"
    if conda_nvcc.is_file() and os.access(conda_nvcc, os.X_OK):
        return str(conda_nvcc), (str(conda_gxx) if conda_gxx.is_file() else None)
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc, (str(conda_gxx) if conda_gxx.is_file() else None)
    return None


def _build_or_load_lib() -> ctypes.CDLL | None:
    global _LOGGED_DISABLED
    if not _SOURCE.is_file():
        return None
    digest = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:12]
    if digest in _LIB_CACHE:
        return _LIB_CACHE[digest]
    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "dragon_trainer"
    so_path = cache_dir / f"sm75_fa2_bwd_{digest}.so"
    if not so_path.is_file():
        found = _find_nvcc_and_ccbin()
        if found is None:
            if not _LOGGED_DISABLED:
                logger.warning("SM75 FA2 bwd disabled: nvcc not found; falling back to PyTorch SDPA.")
                _LOGGED_DISABLED = True
            _LIB_CACHE[digest] = None
            return None
        nvcc, ccbin = found
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_so = cache_dir / f"sm75_fa2_bwd_{digest}.{os.getpid()}.tmp.so"
        cmd = [nvcc]
        if ccbin:
            cmd.append(f"-ccbin={ccbin}")
        cmd.extend([
            "-O3", "-std=c++17", "-arch=sm_75",
            "-shared", "-Xcompiler", "-fPIC",
            str(_SOURCE), "-o", str(tmp_so),
        ])
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)
            os.replace(tmp_so, so_path)
        except Exception as exc:
            tmp_so.unlink(missing_ok=True)
            if not _LOGGED_DISABLED:
                logger.warning("SM75 FA2 bwd compile failed (%s); falling back to PyTorch SDPA.", exc)
                _LOGGED_DISABLED = True
            _LIB_CACHE[digest] = None
            return None
    try:
        lib = ctypes.CDLL(str(so_path))
        fn = lib.sm75_fa2_bwd_launch
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p,
        ]
        fn.restype = ctypes.c_int
    except Exception as exc:
        if not _LOGGED_DISABLED:
            logger.warning("SM75 FA2 bwd load failed (%s); falling back to PyTorch SDPA.", exc)
            _LOGGED_DISABLED = True
        _LIB_CACHE[digest] = None
        return None
    _LIB_CACHE[digest] = lib
    return lib


def can_use_sm75_fa2_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
) -> bool:
    """Return True when inputs match the SM75 FP16 D=128 non-causal BSHD contract."""
    if os.environ.get("DRAGON_SM75_FA2_BWD", "1") == "0":
        return False
    if not q.is_cuda or q.dtype != torch.float16 or q.ndim != 4:
        return False
    if torch.cuda.get_device_capability(q.device) != (7, 5):
        return False
    batch, seq, heads, dim = q.shape
    if dim != _HEAD_DIM or batch <= 0 or heads <= 0 or batch * heads > 65535 or seq <= 0 or seq > (2**31 - 65):
        return False
    tensors = (q, k, v, out, dout)
    if any(
        t.shape != q.shape
        or t.device != q.device
        or t.dtype != torch.float16
        or not t.is_contiguous()
        or (t.data_ptr() & 15) != 0
        for t in tensors
    ):
        return False
    if (
        lse.device != q.device
        or lse.dtype != torch.float32
        or lse.ndim != 3
        or lse.shape[:2] != (batch, heads)
        or lse.shape[2] < seq
        or not lse.is_contiguous()
    ):
        return False
    return _build_or_load_lib() is not None


def sm75_fa2_bwd(
    dout_bshd: torch.Tensor,
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    out_bshd: torch.Tensor,
    lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(dq, dk, dv)`` in contiguous ``[B, S, H, 128]`` FP16 on SM75."""
    lib = _build_or_load_lib()
    if lib is None:
        raise RuntimeError("SM75 FA2 backward library is unavailable.")
    batch, seq, heads, _ = q_bshd.shape
    delta = torch.empty((batch, heads, seq), device=q_bshd.device, dtype=torch.float32)
    dq = torch.empty_like(q_bshd)
    dk = torch.empty_like(k_bshd)
    dv = torch.empty_like(v_bshd)
    stream = torch.cuda.current_stream(q_bshd.device).cuda_stream
    status = int(lib.sm75_fa2_bwd_launch(
        q_bshd.data_ptr(), k_bshd.data_ptr(), v_bshd.data_ptr(), out_bshd.data_ptr(), dout_bshd.data_ptr(),
        lse.data_ptr(), delta.data_ptr(), dq.data_ptr(), dk.data_ptr(), dv.data_ptr(),
        batch, seq, heads, int(lse.stride(1)), stream,
    ))
    if status != 0:
        raise RuntimeError(f"sm75_fa2_bwd_launch failed with CUDA error {status}")
    return dq, dk, dv
