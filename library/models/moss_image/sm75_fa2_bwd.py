"""Lazy ctypes wrapper for the SM75 FP16 FlashAttention-2 backward PTX kernel."""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_SOURCE = Path(__file__).resolve().parent / "csrc" / "sm75_fa2_bwd.cu"
_HEAD_DIM = 128
_CONDA_CUDA128 = Path("/opt/conda-envs/cuda128/bin")
_FLAGS = ("-O3", "-std=c++17", "-arch=sm_75", "-shared", "-Xcompiler", "-fPIC")
_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_BUILD_LOCKS: dict[Path, threading.Lock] = {}
_RETRY_AFTER: dict[Path, float] = {}
_LOGGED_DISABLED = False


def _find_nvcc_and_ccbin() -> tuple[str, str | None] | None:
    conda_nvcc = _CONDA_CUDA128 / "nvcc"
    conda_gxx = _CONDA_CUDA128 / "x86_64-conda-linux-gnu-g++"
    nvcc = shutil.which(str(conda_nvcc)) or shutil.which("nvcc")
    if not nvcc:
        return None
    return os.path.abspath(nvcc), shutil.which(str(conda_gxx))


def _stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=4)
def _source_digest(source: Path, stamp: tuple[int, int]) -> str:
    return hashlib.sha256(source.read_bytes()).hexdigest()


@lru_cache(maxsize=4)
def _nvcc_version(nvcc: str, stamp: tuple[int, int]) -> str:
    result = subprocess.run([nvcc, "--version"], check=True, capture_output=True, text=True, timeout=10)
    return result.stdout.strip()


def _build_key(nvcc: str, ccbin: str | None) -> str:
    source = _source_digest(_SOURCE, _stamp(_SOURCE))
    version = _nvcc_version(nvcc, _stamp(Path(nvcc)))
    host = (ccbin, _stamp(Path(ccbin))) if ccbin else None
    return hashlib.sha256(repr((source, nvcc, version, host, _FLAGS)).encode()).hexdigest()[:20]


def _compile(nvcc: str, ccbin: str | None, so_path: Path) -> None:
    so_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=so_path.parent, prefix=so_path.stem, suffix=".tmp.so", delete=False) as tmp:
        tmp_so = Path(tmp.name)
    try:
        cmd = [nvcc]
        if ccbin:
            cmd.append(f"-ccbin={ccbin}")
        cmd.extend([*_FLAGS, str(_SOURCE), "-o", str(tmp_so)])
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)
        if result.stderr:
            logger.warning("SM75 FA2 bwd nvcc: %s", result.stderr.strip())
        os.replace(tmp_so, so_path)
    finally:
        tmp_so.unlink(missing_ok=True)


def _load_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    fn = lib.sm75_fa2_bwd_launch
    fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    return lib


def _build_or_load_lib() -> ctypes.CDLL | None:
    global _LOGGED_DISABLED
    found = _find_nvcc_and_ccbin()
    if found is None:
        if not _LOGGED_DISABLED:
            logger.warning("SM75 FA2 bwd disabled: nvcc not found; falling back to PyTorch SDPA.")
            _LOGGED_DISABLED = True
        return None
    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "dragon_trainer"
    try:
        so_path = cache_dir / f"sm75_fa2_bwd_{_build_key(*found)}.so"
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("SM75 FA2 bwd build key failed (%s): %s", exc, getattr(exc, "stderr", ""))
        return None

    with _BUILD_LOCKS.setdefault(so_path, threading.Lock()):
        if so_path in _LIB_CACHE:
            return _LIB_CACHE[so_path]
        retry = _RETRY_AFTER.get(so_path)
        if retry is not None and time.monotonic() < retry:
            return None
        try:
            if retry is not None or not so_path.is_file():
                _compile(*found, so_path)
            lib = _load_lib(so_path)
        except (OSError, subprocess.SubprocessError, AttributeError) as exc:
            # Allow one immediate retry, then bound repeated failures across layers.
            delay = 0 if retry is None else 30
            _RETRY_AFTER[so_path] = time.monotonic() + delay
            logger.warning(
                "SM75 FA2 bwd build/load failed (%s): %s; using PyTorch SDPA, retry in %ds.",
                exc, getattr(exc, "stderr", ""), delay,
            )
            return None
        _RETRY_AFTER.pop(so_path, None)
        _LIB_CACHE[so_path] = lib
        return lib


def _validate_sm75_fa2_bwd_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
) -> None:
    if not q.is_cuda or q.ndim != 4:
        raise ValueError("SM75 FA2 backward requires CUDA BSHD inputs")
    batch, seq, heads, dim = q.shape
    if dim != _HEAD_DIM or batch <= 0 or heads <= 0 or batch * heads > 65535 or not 0 < seq <= 2**31 - 65:
        raise ValueError(f"Invalid SM75 FA2 backward BSHD shape: {q.shape}")
    for name, tensor in (("q", q), ("k", k), ("v", v), ("out", out), ("dout", dout)):
        alignment = 4 if name == "out" else 16
        if (
            tensor.shape != q.shape or tensor.device != q.device or tensor.dtype != torch.float16
            or not tensor.is_contiguous() or tensor.data_ptr() % alignment
        ):
            raise ValueError(
                f"{name} must be contiguous FP16 {tuple(q.shape)} on {q.device}, {alignment}-byte aligned"
            )
    if (
        lse.device != q.device or lse.dtype != torch.float32 or lse.ndim != 3
        or lse.shape[:2] != (batch, heads) or lse.size(2) < seq or not lse.is_contiguous()
        or lse.data_ptr() % 4 or batch * heads * lse.size(2) * 4 > 2**63 - 1
    ):
        raise ValueError("lse must be contiguous FP32 [B, H, width >= S] on the input device")
    if torch.cuda.get_device_capability(q.device) != (7, 5):
        raise ValueError("SM75 FA2 backward requires compute capability 7.5")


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
    try:
        _validate_sm75_fa2_bwd_inputs(q, k, v, out, lse, dout)
    except ValueError:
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
    _validate_sm75_fa2_bwd_inputs(q_bshd, k_bshd, v_bshd, out_bshd, lse, dout_bshd)
    lib = _build_or_load_lib()
    if lib is None:
        raise RuntimeError("SM75 FA2 backward library is unavailable.")
    batch, seq, heads, _ = q_bshd.shape
    delta = torch.empty((batch, heads, seq), device=q_bshd.device, dtype=torch.float32)
    dq = torch.empty_like(q_bshd)
    dk = torch.empty_like(k_bshd)
    dv = torch.empty_like(v_bshd)
    # Contiguous singleton heads can have arbitrary stride(1). The kernel flattens B*H.
    with torch.cuda.device(q_bshd.device):
        stream = torch.cuda.current_stream(q_bshd.device).cuda_stream
        status = int(lib.sm75_fa2_bwd_launch(
            q_bshd.data_ptr(), k_bshd.data_ptr(), v_bshd.data_ptr(), out_bshd.data_ptr(), dout_bshd.data_ptr(),
            lse.data_ptr(), delta.data_ptr(), dq.data_ptr(), dk.data_ptr(), dv.data_ptr(),
            batch, seq, heads, int(lse.size(2)), stream,
        ))
    if status != 0:
        raise RuntimeError(f"sm75_fa2_bwd_launch failed with CUDA error {status}")
    return dq, dk, dv
