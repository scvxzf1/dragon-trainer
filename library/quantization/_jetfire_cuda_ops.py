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
from contextlib import nullcontext
from pathlib import Path
from time import monotonic
from typing import Any

import torch

from library.runtime.device_backend import is_rocm_backend

from .jetfire_adaptive_policy import AdaptiveCircuitBreaker, Capability, DeviceProfile

logger = logging.getLogger(__name__)

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_KERNEL_CU = _CSRC_DIR / "jetfire_cuda_kernels.cu"
_ARCH_TRAITS = _CSRC_DIR / "jetfire_arch_traits.cuh"
_SM75_GEMM = _CSRC_DIR / "jetfire_sm75_gemm.cuh"
_SM75_LORA = _CSRC_DIR / "jetfire_sm75_lora.cuh"
_SM75_SMALL_M = _CSRC_DIR / "jetfire_sm75_small_m.cuh"
_SM86_GEMM = _CSRC_DIR / "jetfire_sm86_gemm.cuh"
_SM86_TAIL_EXP = _CSRC_DIR / "jetfire_sm86_tail_exp.cuh"
_DX_TRANSPOSE_CACHE = _CSRC_DIR / "jetfire_transpose_cache.cuh"
_HOST_CPP = _CSRC_DIR / "jetfire_cuda_host.cpp"
_DISABLE_ENV = "DRAGON_JETFIRE_DISABLE_CUDA_EXT"

_LOCK = threading.RLock()
_LOADING = False
_EXT_MODULE: Any = None
_BREAKER = AdaptiveCircuitBreaker()
_LOADED_PROFILES: dict[int, DeviceProfile] = {}
_FAILED_DEVICES: dict[tuple[int, Capability], tuple[str, float]] = {}
_UNAVAILABLE = DeviceProfile((0, 0))
# Legacy capability summaries are diagnostic only. CUDA contexts can fail independently.
_LOADED_CAPS: set[Capability] = set()
_FAILED_CAPS: dict[Capability, str] = {}
_FAILED_REASON: str | None = None


def _cuda_ext_disabled() -> bool:
    return os.environ.get(_DISABLE_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _cuda_device_index(device: torch.device | int | None) -> int | None:
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        device = device.index
    return torch.cuda.current_device() if device is None else device


def is_jetfire_cuda_loaded(device: torch.device | int | None = None) -> bool:
    """Without a device, retain the legacy process-wide host extension check."""
    if device is None or _EXT_MODULE is None:
        return _EXT_MODULE is not None
    idx = _cuda_device_index(device)
    if idx is None or _cuda_ext_disabled():
        return False
    profile = _LOADED_PROFILES.get(idx)
    return profile is not None and profile.cap == torch.cuda.get_device_capability(idx)


def get_native_dispatch_stats(device: int = -1) -> dict[str, int] | None:
    """Read host counters from an already loaded extension, if supported."""
    try:
        ext = _EXT_MODULE
        if ext is None or not hasattr(ext, "jf_dispatch_stats"):
            return None
        raw = ext.jf_dispatch_stats(device)
        if type(raw) is not dict:
            return None
        counts = {}
        for key, value in raw.items():
            # Never coerce device scalars or other arbitrary objects.
            if type(key) is not str or type(value) not in (int, float, str):
                continue
            try:
                counts[key] = max(0, int(value))
            except (ValueError, OverflowError):
                continue
        return counts
    except Exception:
        logger.debug("Jetfire native dispatch counters unavailable", exc_info=True)
        return None


def _probe_sm_count(idx: int) -> int:
    """An unknown SM count disables tail hints without affecting the loader."""
    try:
        # Capability discovery normally initializes CUDA before the loader lock.
        # Never start lazy initialization under that lock for an optional hint.
        if _LOADING and not torch.cuda.is_initialized():
            return 0
        props = torch.cuda.get_device_properties(idx)
        count = getattr(props, "multiProcessorCount", None)
        if count is None:
            count = props.multi_processor_count
        return max(0, int(count))
    except Exception:
        logger.debug("Jetfire SM count unavailable for device %s", idx, exc_info=True)
        return 0


def _dispatch_profile(device: torch.device, native_loaded: bool) -> tuple[DeviceProfile, bool]:
    """Snapshot the tensor's device without consulting another device's last error."""
    if not native_loaded and (torch.compiler.is_compiling() or _cuda_ext_disabled() or not _FAILED_DEVICES):
        return _UNAVAILABLE, False
    idx = _cuda_device_index(device)
    if native_loaded and (profile := _LOADED_PROFILES.get(idx)) is not None:
        return profile, False
    try:
        cap = torch.cuda.get_device_capability(idx)
    except (RuntimeError, AssertionError):
        # A failed capability probe must not turn a loader skip into a GEMM failure.
        return _UNAVAILABLE, False
    if native_loaded:
        return DeviceProfile(cap, sm_count=_probe_sm_count(idx), native_loaded=True), False
    # Keep compiler output out of dispatch cache keys.
    failed = (idx, cap) in _FAILED_DEVICES
    return DeviceProfile(cap, failed_reason="load_failed" if failed else None), _BREAKER.is_open(idx, cap)


def _source_files() -> tuple[Path, ...]:
    # Track the experimental tail header in the digest only. It exports no production kernels.
    return (
        _KERNEL_CU, _ARCH_TRAITS, _SM75_GEMM, _SM75_LORA, _SM75_SMALL_M,
        _SM86_GEMM, _SM86_TAIL_EXP, _DX_TRANSPOSE_CACHE, _HOST_CPP,
    )


def _source_digest() -> str:
    h = hashlib.sha256()
    for path in _source_files():
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def _ptx_target_for_capability(major: int, minor: int) -> str | None:
    if (major, minor) == (7, 5):
        return "75"
    if (major, minor) >= (8, 0):
        return "80"
    return None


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
    compute = _ptx_target_for_capability(major, minor)
    if compute is None:
        raise RuntimeError(f"Unsupported Jetfire CUDA compute capability {major}.{minor}")
    cap = f"{major}{minor}"
    cubin_path = cache_dir / f"jetfire_kernels_{digest}_sm{cap}.cubin"
    if cubin_path.is_file():
        return cubin_path

    ptxas = _find_ptxas()
    if not ptxas:
        raise RuntimeError("No ptxas binary found for Jetfire CUDA cubin generation")

    ptx_path = cache_dir / f"jetfire_kernels_{digest}_compute{compute}.ptx"
    if not ptx_path.is_file():
        nvcc = _find_nvcc()
        if not nvcc:
            raise RuntimeError("No nvcc binary found to compile jetfire_cuda_kernels.cu")
        cmd = [nvcc]
        sibling_gxx = Path(nvcc).parent / "x86_64-conda-linux-gnu-g++"
        if sibling_gxx.is_file() and os.access(sibling_gxx, os.X_OK):
            cmd.extend(["-ccbin", str(sibling_gxx)])
        cmd.extend([
            "-O3", f"-arch=compute_{compute}", f"-code=compute_{compute}", "-ptx",
            "-I", str(_CSRC_DIR), str(_KERNEL_CU),
        ])
        _compile_to(cmd, ptx_path)

    _compile_to([ptxas, f"-arch=sm_{cap}", "-O3", str(ptx_path)], cubin_path)
    return cubin_path


def _init_cubin(major: int, minor: int) -> Any:
    if _ptx_target_for_capability(major, minor) is None:
        raise RuntimeError(f"Unsupported Jetfire CUDA compute capability {major}.{minor}")
    if not all(path.is_file() for path in _source_files()):
        raise RuntimeError("Missing csrc sources")
    if not _has_cuda_driver_lib():
        raise RuntimeError("libcuda.so unavailable")

    from torch.utils.cpp_extension import _get_build_directory
    from torch.utils.cpp_extension import load as cpp_load

    # Define the custom_op schemas before init_cubin attaches CUDA kernels.
    from . import jetfire_fused_nonlinear as _nl  # noqa: F401
    from . import jetfire_triton as _jt  # noqa: F401

    digest = _source_digest()
    build_dir = Path(_get_build_directory(f"dragon_jetfire_cuda_{digest}", verbose=False))
    build_dir.mkdir(parents=True, exist_ok=True)
    cubin_path = _compile_cubin(build_dir, digest, major, minor)
    ext = _EXT_MODULE
    if ext is None:
        ext = cpp_load(
            name=f"dragon_jetfire_cuda_{digest}",
            sources=[str(_HOST_CPP)],
            extra_cflags=["-O3"],
            extra_ldflags=["-lcuda"],
            extra_include_paths=_find_cuda_header_dirs(),
            build_directory=str(build_dir),
            verbose=False,
        )
    ext.init_cubin(str(cubin_path))
    return ext


def _mark_device_loaded(idx: int, cap: Capability) -> None:
    """Update the per-device and legacy views together under the loader lock."""
    _BREAKER.reset(idx, cap)
    _LOADED_PROFILES[idx] = DeviceProfile(cap, sm_count=_probe_sm_count(idx), native_loaded=True)
    _LOADED_CAPS.add(cap)
    if _FAILED_DEVICES.pop((idx, cap), None) is None:
        return
    _FAILED_CAPS.pop(cap, None)
    for (_, other_cap), (reason, _) in _FAILED_DEVICES.items():
        if other_cap == cap:
            _FAILED_CAPS[cap] = reason


def ensure_jetfire_cuda_loaded(device: torch.device | int | None = None) -> Any | None:
    """Share the host extension and cached cubins, initializing each device independently."""
    global _LOADING, _EXT_MODULE, _FAILED_REASON
    if is_rocm_backend() or torch.compiler.is_compiling() or _cuda_ext_disabled():
        return None
    if _EXT_MODULE is None and (sys.platform != "linux" or not torch.cuda.is_available()):
        return None
    try:
        idx = _cuda_device_index(device)
        if idx is None:
            return None
        cap = torch.cuda.get_device_capability(idx)
    except Exception as exc:
        _FAILED_REASON = str(exc)
        logger.debug("Jetfire CUDA device probe failed for %s", device, exc_info=True)
        return None
    # Warm calls must not wait for another device's compiler or switch CUDA contexts.
    profile = _LOADED_PROFILES.get(idx)
    if _EXT_MODULE is not None and profile is not None and profile.cap == cap:
        _FAILED_REASON = None
        return _EXT_MODULE
    if _ptx_target_for_capability(*cap) is None:
        return None
    key = idx, cap
    with _LOCK:
        if _LOADING:
            return None
        # A concurrent first load may have finished while we waited.
        profile = _LOADED_PROFILES.get(idx)
        if _EXT_MODULE is not None and profile is not None and profile.cap == cap:
            _FAILED_REASON = None
            return _EXT_MODULE
        failure = _FAILED_DEVICES.get(key)
        # Coalesce immediate no-argument probes after an explicit device miss.
        # Tensor dispatch always retries until the device breaker opens.
        if _BREAKER.is_open(idx, cap) or (device is None and failure and monotonic() < failure[1]):
            _FAILED_REASON = failure[0] if failure else None
            return None
        initializing = False
        _LOADING = True
        try:
            with torch.cuda.device(idx) if device is not None else nullcontext():
                initializing = True
                ext = _init_cubin(*cap)
                initializing = False
                if ext is None:
                    return None
                _EXT_MODULE = ext
                _mark_device_loaded(idx, cap)
                _FAILED_REASON = None
                return _EXT_MODULE
        except Exception as exc:
            logger.debug("Jetfire CUDA initialization failed for device %s", device, exc_info=True)
            # Warm hits on another device can clear the process-wide diagnostic.
            reason = str(exc)
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                reason += "\n" + exc.stderr.strip()
            if initializing:
                _BREAKER.record_failure(idx, cap)
                _FAILED_DEVICES[key] = (reason, monotonic() + 1.0 if device is not None else 0.0)
                _FAILED_CAPS[cap] = reason
            _FAILED_REASON = reason
            if _EXT_MODULE is None:
                logger.warning("Jetfire native CUDA extension unavailable, keeping Triton fallback: %s", reason)
            else:
                logger.warning("Jetfire CUDA cubin unavailable for capability %s: %s", cap, reason)
            return None
        finally:
            _LOADING = False
