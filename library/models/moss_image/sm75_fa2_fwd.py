"""Lazy ctypes entry points for SM75 FP16 FlashAttention-2 forward."""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import torch

from .sm75_fa2_bwd import _find_nvcc_and_ccbin, _nvcc_version, _source_digest, _stamp

logger = logging.getLogger(__name__)

_SOURCE = Path(__file__).resolve().parent / "csrc" / "sm75_fa2_fwd.cu"
_FLAGS = ("-O3", "-std=c++17", "-arch=sm_75", "-shared", "-Xcompiler", "-fPIC")
_VARIANTS = ("64x64_4w", "64x64_8w", "128x64_8w", "64x64_pref_4w")
_DEFAULT_VARIANT = 3
_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_BUILD_LOCKS: dict[Path, threading.Lock] = {}
_RETRY_AFTER: dict[Path, float] = {}
_LOGGED_DISABLED = False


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
            logger.warning("SM75 FA2 fwd nvcc: %s", result.stderr.strip())
        os.replace(tmp_so, so_path)
    finally:
        tmp_so.unlink(missing_ok=True)


def _load_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    fn = lib.sm75_fa2_fwd_launch
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return lib


def _build_or_load_lib() -> ctypes.CDLL | None:
    global _LOGGED_DISABLED
    found = _find_nvcc_and_ccbin()
    if found is None:
        if not _LOGGED_DISABLED:
            logger.warning("SM75 FA2 fwd disabled: nvcc not found.")
            _LOGGED_DISABLED = True
        return None
    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "dragon_trainer"
    try:
        so_path = cache_dir / f"sm75_fa2_fwd_{_build_key(*found)}.so"
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("SM75 FA2 fwd build key failed (%s): %s", exc, getattr(exc, "stderr", ""))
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
            # Retry once immediately (including a stale .so), then bound repeated failures.
            delay = 0 if retry is None else 30
            _RETRY_AFTER[so_path] = time.monotonic() + delay
            logger.warning(
                "SM75 FA2 fwd build/load failed (%s): %s; retry in %ds.",
                exc, getattr(exc, "stderr", ""), delay,
            )
            return None
        _RETRY_AFTER.pop(so_path, None)
        _LIB_CACHE[so_path] = lib
        return lib


def _validate_sm75_fa2_fwd_inputs(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, variant: int = _DEFAULT_VARIANT,
) -> None:
    if type(variant) is not int or not 0 <= variant < len(_VARIANTS):
        raise ValueError(f"Invalid SM75 FA2 forward variant: {variant!r}")
    if not q.is_cuda or q.ndim != 4:
        raise ValueError("SM75 FA2 forward requires CUDA BSHD inputs")
    batch, seq, heads, dim = q.shape
    if dim != 128 or batch <= 0 or heads <= 0 or batch * heads > 65535 or not 0 < seq <= 2**31 - 65:
        raise ValueError(f"Invalid SM75 FA2 forward BSHD shape: {q.shape}")
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if (
            tensor.shape != q.shape or tensor.device != q.device or tensor.dtype != torch.float16
            or not tensor.is_contiguous() or tensor.is_neg() or tensor.data_ptr() % 16
        ):
            raise ValueError(f"{name} must be contiguous FP16 {tuple(q.shape)} on {q.device}, 16-byte aligned")
    if torch.cuda.get_device_capability(q.device) != (7, 5):
        raise ValueError("SM75 FA2 forward requires compute capability 7.5")


def can_use_sm75_fa2_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, variant: int = _DEFAULT_VARIANT,
) -> bool:
    """Check the non-causal, dropout-free input contract and local kernel availability."""
    if os.environ.get("DRAGON_SM75_FA2_FWD", "1") == "0":
        return False
    try:
        _validate_sm75_fa2_fwd_inputs(q, k, v, variant)
    except ValueError:
        return False
    return _build_or_load_lib() is not None


def sm75_fa2_fwd(
    q_bshd: torch.Tensor, k_bshd: torch.Tensor, v_bshd: torch.Tensor, variant: int = _DEFAULT_VARIANT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP16 BSHD output and natural-log FP32 [B,H,S] LSE for sm75_fa2_bwd.

    Non-causal, no dropout, fixed scale 1/sqrt(128). Variant IDs 0..3 select
    64x64_4w, 64x64_8w, 128x64_8w, and 64x64_pref_4w (default).
    """
    if os.environ.get("DRAGON_SM75_FA2_FWD", "1") == "0":
        raise RuntimeError("SM75 FA2 forward disabled by DRAGON_SM75_FA2_FWD=0")
    _validate_sm75_fa2_fwd_inputs(q_bshd, k_bshd, v_bshd, variant)
    lib = _build_or_load_lib()
    if lib is None:
        raise RuntimeError("SM75 FA2 forward library is unavailable.")
    batch, seq, heads, _ = q_bshd.shape
    with torch.cuda.device(q_bshd.device):
        out = torch.empty_like(q_bshd, memory_format=torch.contiguous_format)
        lse = torch.empty((batch, heads, seq), device=q_bshd.device, dtype=torch.float32)
        stream = torch.cuda.current_stream(q_bshd.device).cuda_stream
        status = int(lib.sm75_fa2_fwd_launch(
            q_bshd.data_ptr(), k_bshd.data_ptr(), v_bshd.data_ptr(), out.data_ptr(), lse.data_ptr(),
            batch, seq, heads, variant, stream,
        ))
    if status != 0:
        raise RuntimeError(f"sm75_fa2_fwd_launch failed with CUDA error {status}")
    return out, lse
