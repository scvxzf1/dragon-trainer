"""CUDA allocator defaults that must land before torch import."""

from __future__ import annotations

import os
import re
import sys
from importlib.util import find_spec
from pathlib import Path


_ALLOC_CONF_KEYS = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")
_HIP_HINTS = (
    "DTK_HOME", "DTK_ROOT", "DTK_PATH", "ROCM_HOME", "ROCM_PATH",
    "HIP_HOME", "HIP_PATH", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
)


def _torch_build_versions() -> dict[str, str | None]:
    """Read generated build markers without importing torch or executing version.py."""
    version = getattr(sys.modules.get("torch"), "version", None) or sys.modules.get("torch.version")
    if version is not None:
        return {key: getattr(version, key, None) for key in ("hip", "rocm", "cuda")}

    # Looking up "torch.version" directly would import its parent package.
    try:
        spec = find_spec("torch")
        if not spec or not spec.origin:
            return {}
        source = Path(spec.origin).with_name("version.py").read_text(encoding="utf-8")
    except (ImportError, OSError, ValueError):
        return {}

    # Generated assignments can be annotated (hip: Optional[str] = '...').
    return dict(re.findall(r"""^(hip|rocm|cuda)\s*(?::[^=\n]+)?=\s*['"]([^'"\n]+)['"]""", source, re.M))


def _is_hip_runtime() -> bool:
    versions = _torch_build_versions()
    if versions.get("hip") or versions.get("rocm"):
        return True
    if versions.get("cuda"):
        return False
    # With unknown build metadata, prefer an NVIDIA driver device over
    # toolkit hints left by a co-installed ROCm/DTK SDK.
    if os.path.exists("/dev/nvidiactl") or os.path.exists("/dev/nvidia0"):
        return False
    return (
        any(os.environ.get(key) for key in _HIP_HINTS)
        or os.path.isdir("/opt/dtk")
        or os.path.isdir("/opt/rocm")
    )


def default_expandable_segments() -> bool:
    """Apply the Linux CUDA default only when no allocator override is present."""
    if sys.platform != "linux":
        return False
    if os.environ.get("ANIMA_EXPANDABLE_SEGMENTS", "1").strip().lower() in ("0", "false"):
        return False
    if any(key in os.environ for key in _ALLOC_CONF_KEYS) or _is_hip_runtime():
        return False
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    return True
