"""Lazy native CUDA C++/CUBIN backend for Jetfire INT8 and fused nonlinear ops."""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
from pathlib import Path
from typing import Any

import torch

from library.runtime.device_backend import is_rocm_backend

logger = logging.getLogger(__name__)

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_KERNEL_CU = _CSRC_DIR / "jetfire_cuda_kernels.cu"
_SM86_GEMM = _CSRC_DIR / "jetfire_sm86_gemm.cuh"
_HOST_CPP = _CSRC_DIR / "jetfire_cuda_host.cpp"
_DISABLE_ENV = "DRAGON_JETFIRE_DISABLE_CUDA_EXT"

_LOCK = threading.RLock()
_INITIALIZED = False
_EXT_MODULE: Any = None
_FAILED_REASON: str | None = None


def _cuda_ext_disabled() -> bool:
    return os.environ.get(_DISABLE_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def is_jetfire_cuda_loaded() -> bool:
    return _EXT_MODULE is not None


def _source_digest() -> str:
    h = hashlib.sha256()
    for path in (_KERNEL_CU, _SM86_GEMM, _HOST_CPP):
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def _find_nvcc() -> str | None:
    candidates: list[str] = []
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        base = os.environ.get(env_key)
        if base:
            candidates.append(str(Path(base) / "bin" / "nvcc"))
    which = shutil.which("nvcc")
    if which:
        candidates.append(which)
    candidates.extend([
        "/opt/conda-envs/cuda128/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
    ])
    for item in candidates:
        if item and os.path.isfile(item) and os.access(item, os.X_OK):
            return item
    return None


def _find_ptxas() -> str | None:
    purelib = Path(sysconfig.get_path("purelib") or "")
    platlib = Path(sysconfig.get_path("platlib") or "")
    venv_ptxas_candidates = [
        base / "triton" / "backends" / "nvidia" / "bin" / "ptxas"
        for base in (platlib, purelib)
        if str(base)
    ]
    for p in venv_ptxas_candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    for item in (shutil.which("ptxas"), "/opt/conda-envs/cuda128/bin/ptxas", "/usr/local/cuda/bin/ptxas"):
        if item and os.path.isfile(item) and os.access(item, os.X_OK):
            return item
    return None


def _find_cuda_header_dirs() -> list[str]:
    dirs: list[str] = []
    platlib = Path(sysconfig.get_path("platlib") or "")
    purelib = Path(sysconfig.get_path("purelib") or "")
    for site in (platlib, purelib):
        nv_dir = site / "nvidia"
        if nv_dir.is_dir():
            for child in sorted(nv_dir.iterdir()):
                inc = child / "include"
                if (inc / "cuda.h").is_file() or (inc / "cuda_runtime.h").is_file():
                    dirs.append(str(inc))
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        base = os.environ.get(env_key)
        if base:
            inc = Path(base) / "include"
            if inc.is_dir():
                dirs.append(str(inc))
    for extra in (
        "/opt/conda-envs/cuda128/targets/x86_64-linux/include",
        "/usr/local/cuda/include",
    ):
        if Path(extra).is_dir():
            dirs.append(extra)
    seen: set[str] = set()
    unique: list[str] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    return unique


def _has_cuda_driver_lib() -> bool:
    for p in ("/usr/lib/libcuda.so", "/usr/lib64/libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so"):
        if os.path.exists(p):
            return True
    return shutil.which("ldconfig") is not None


def _compile_to(cmd: list[str], destination: Path) -> None:
    # Other training ranks may load the same cache before cpp_extension's build lock.
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        artifact = Path(tmp) / destination.name
        subprocess.run([*cmd, "-o", str(artifact)], check=True, capture_output=True, text=True)
        artifact.replace(destination)


def _compile_cubin(cache_dir: Path, digest: str, major: int, minor: int) -> Path:
    cap = f"{major}{minor}"
    cubin_path = cache_dir / f"jetfire_kernels_{digest}_sm{cap}.cubin"
    if cubin_path.is_file():
        return cubin_path

    ptxas = _find_ptxas()
    if not ptxas:
        raise RuntimeError("No ptxas binary found for Jetfire CUDA cubin generation")

    ptx_path = cache_dir / f"jetfire_kernels_{digest}.ptx"
    if not ptx_path.is_file():
        nvcc = _find_nvcc()
        if not nvcc:
            raise RuntimeError("No nvcc binary found to compile jetfire_cuda_kernels.cu")
        cmd = [nvcc]
        sibling_gxx = Path(nvcc).parent / "x86_64-conda-linux-gnu-g++"
        if sibling_gxx.is_file() and os.access(sibling_gxx, os.X_OK):
            cmd.extend(["-ccbin", str(sibling_gxx)])
        cmd.extend(["-O3", "-arch=compute_80", "-code=compute_80", "-ptx", str(_KERNEL_CU)])
        _compile_to(cmd, ptx_path)

    _compile_to([ptxas, f"-arch=sm_{cap}", "-O3", str(ptx_path)], cubin_path)
    return cubin_path


def ensure_jetfire_cuda_loaded() -> Any | None:
    """Lazily build/load the SM80+ CUDA extension once and register C++ dispatch."""
    global _INITIALIZED, _EXT_MODULE, _FAILED_REASON
    if _EXT_MODULE is not None:
        return _EXT_MODULE
    if _FAILED_REASON is not None or torch.compiler.is_compiling() or _cuda_ext_disabled():
        return None
    if is_rocm_backend() or not torch.cuda.is_available() or sys.platform != "linux":
        return None
    with _LOCK:
        if _EXT_MODULE is not None:
            return _EXT_MODULE
        if _INITIALIZED:
            return None
        _INITIALIZED = True
        try:
            if not (_KERNEL_CU.is_file() and _SM86_GEMM.is_file() and _HOST_CPP.is_file()):
                _FAILED_REASON = "Missing csrc sources"
                return None
            major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
            if (major, minor) < (8, 0):
                _FAILED_REASON = f"Compute capability {major}.{minor} < 8.0"
                return None
            if not _has_cuda_driver_lib():
                _FAILED_REASON = "libcuda.so unavailable"
                return None

            from torch.utils.cpp_extension import _get_build_directory, load as cpp_load

            # Define the custom_op schemas before init_cubin attaches CUDA kernels.
            from . import jetfire_fused_nonlinear as _nl  # noqa: F401
            from . import jetfire_triton as _jt  # noqa: F401

            digest = _source_digest()
            build_dir = Path(_get_build_directory(f"dragon_jetfire_cuda_{digest}", verbose=False))
            build_dir.mkdir(parents=True, exist_ok=True)
            cubin_path = _compile_cubin(build_dir, digest, major, minor)
            includes = _find_cuda_header_dirs()
            ext = cpp_load(
                name=f"dragon_jetfire_cuda_{digest}",
                sources=[str(_HOST_CPP)],
                extra_cflags=["-O3"],
                extra_ldflags=["-lcuda"],
                extra_include_paths=includes,
                build_directory=str(build_dir),
                verbose=False,
            )
            ext.init_cubin(str(cubin_path))
            _EXT_MODULE = ext
            return ext
        except Exception as exc:
            _FAILED_REASON = str(exc)
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                _FAILED_REASON += "\n" + exc.stderr.strip()
            logger.warning("Jetfire native CUDA extension unavailable, keeping Triton fallback: %s", _FAILED_REASON)
            return None
