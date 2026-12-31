"""Unified CUDA vs ROCm/HIP backend capability helpers.

PyTorch on ROCm/DTK exposes accelerators under ``device.type == "cuda"`` with
``torch.cuda.is_available() == True``, while ``torch.version.hip`` is non-empty
and ``torch.cuda.get_device_capability()`` returns GCN ISA numbers (for example
``(9, 3)`` on Hygon BW ``gfx936``).  Checking ``major >= 8`` directly would
conflate GCN/CDNA with NVIDIA Ampere+ and mis-enable CUDA-only paths such as
cuDNN attention, TF32, or ``sm<80`` workarounds.

All helpers here accept optional overrides so unit tests can exercise HIP,
CUDA, and CPU policies deterministically without accelerator hardware.
"""

from __future__ import annotations

from typing import Optional

import torch


def is_rocm_backend() -> bool:
    """Return True when the active PyTorch build targets ROCm / HIP / DTK."""
    return bool(getattr(getattr(torch, "version", None), "hip", None))


def get_device_backend(
    device: torch.device | int | str | None = None,
) -> str:
    """Return ``'hip'``, ``'cuda'``, or ``'cpu'`` for ``device``."""
    if device is not None:
        dev = torch.device(device) if not isinstance(device, torch.device) else device
        if dev.type != "cuda":
            return dev.type
    if not torch.cuda.is_available():
        return "cpu"
    return "hip" if is_rocm_backend() else "cuda"


def device_warp_size(device: torch.device | int | str | None = None) -> int:
    """Use the HIP device's wave size, defaulting to 32 on CUDA or without a probe."""
    if not is_rocm_backend():
        return 32
    if isinstance(device, (str, torch.device)) and torch.device(device).type != "cuda":
        return 32
    try:
        if not torch.cuda.is_available():
            return 32
        return int(torch.cuda.get_device_properties(device).warp_size)
    except (AttributeError, AssertionError, OSError, RuntimeError, TypeError, ValueError):
        return 32


def is_wavefront64(device: torch.device | int | str | None = None) -> bool:
    """Return True only for devices reporting a 64-lane wavefront."""
    return device_warp_size(device) == 64


def get_gcn_arch_name(
    device: torch.device | int | str | None = None,
) -> Optional[str]:
    """Return the ROCm/HIP ``gcnArchName`` string when available."""
    if not is_rocm_backend() or not torch.cuda.is_available():
        return None
    try:
        idx = _resolve_device_index(device)
        props = torch.cuda.get_device_properties(idx)
        arch = getattr(props, "gcnArchName", None)
        return str(arch) if arch else None
    except Exception:
        return None


def _resolve_device_index(device: torch.device | int | str | None) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.index is not None:
        return int(dev.index)
    return torch.cuda.current_device()


def _probe_capability(
    device: torch.device | int | str | None = None,
) -> Optional[tuple[int, int]]:
    if not torch.cuda.is_available():
        return None
    if device is not None:
        dev = torch.device(device) if not isinstance(device, torch.device) else device
        if dev.type != "cuda":
            return None
        major, minor = torch.cuda.get_device_capability(dev)
    else:
        major, minor = torch.cuda.get_device_capability()
    return (int(major), int(minor))


def device_supports_native_bf16(
    device: torch.device | int | str | None = None,
    *,
    is_hip: Optional[bool] = None,
    capability: Optional[tuple[int, int]] = None,
) -> bool:
    """Return whether ``device`` supports hardware (non-emulated) BF16.

    On ROCm/HIP/DTK we trust ``torch.cuda.is_bf16_supported(including_emulation=False)``
    so GCN/CDNA cards without native BF16 (e.g. ``gfx906`` reporting ``(9, 0)``)
    are not mistaken for Ampere+.  On NVIDIA CUDA we keep the ``major >= 8`` rule.
    """
    hip = is_rocm_backend() if is_hip is None else bool(is_hip)
    if hip:
        if not torch.cuda.is_available():
            return False
        fn = getattr(torch.cuda, "is_bf16_supported", None)
        if fn is None:
            return False
        try:
            return bool(fn(including_emulation=False))
        except TypeError:
            return bool(fn())
        except Exception:
            return False
    cap = capability if capability is not None else _probe_capability(device)
    if cap is None:
        return False
    return int(cap[0]) >= 8


def device_is_pre_ampere_cuda(
    device: torch.device | int | str | None = None,
    *,
    is_hip: Optional[bool] = None,
) -> bool:
    """Return True only for NVIDIA CUDA devices older than Ampere (``sm<80``)."""
    hip = is_rocm_backend() if is_hip is None else bool(is_hip)
    if hip:
        return False
    cap = _probe_capability(device)
    return cap is not None and cap[0] < 8


def device_supports_cudnn_attention(
    device: torch.device | int | str | None = None,
    *,
    is_hip: Optional[bool] = None,
) -> bool:
    """Return True when ``SDPBackend.CUDNN_ATTENTION`` is genuinely supported.

    Some DTK/ROCm PyTorch builds report ``torch.backends.cuda.cudnn_sdp_enabled() == True``
    while failing at execution time with "Torch was not compiled with cuDNN attention."
    """
    hip = is_rocm_backend() if is_hip is None else bool(is_hip)
    if hip:
        return False
    cap = _probe_capability(device)
    return cap is not None and cap[0] >= 8


def device_supports_tf32(
    device: torch.device | int | str | None = None,
    *,
    is_hip: Optional[bool] = None,
) -> bool:
    """Return True when NVIDIA TF32 tensor cores exist on ``device``."""
    hip = is_rocm_backend() if is_hip is None else bool(is_hip)
    if hip:
        return False
    cap = _probe_capability(device)
    return cap is not None and cap[0] >= 8


def format_device_tag(
    device: torch.device | int | str | None = None,
    *,
    is_hip: Optional[bool] = None,
    capability: Optional[tuple[int, int]] = None,
) -> str:
    """Human-readable device architecture tag for logs and diagnostics."""
    hip = is_rocm_backend() if is_hip is None else bool(is_hip)
    cap = capability if capability is not None else _probe_capability(device)
    if hip:
        arch = get_gcn_arch_name(device)
        cap_s = f"{cap[0]}.{cap[1]}" if cap is not None else "unknown"
        return f"hip/{arch or cap_s}"
    if cap is not None:
        return f"sm_{cap[0]}{cap[1]}"
    return "cpu"
