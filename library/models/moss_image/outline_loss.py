"""Pure mathematical helpers for the opt-in MOSS outline loss.

The calibration directions are four orthonormal vectors in the 128-channel
latent space.  This module intentionally has no training-loop or CLI wiring.
"""

from __future__ import annotations

import math
from functools import lru_cache
from numbers import Real
from pathlib import Path

import torch
from safetensors.torch import load_file


_DEFAULT_OUTLINE_DIRS_PATH = (
    Path(__file__).with_name("calibration") / "outline_dirs.safetensors"
)
_OUTLINE_CHANNELS = 128
_OUTLINE_RANK = 4


def _validate_weight(weight) -> float:
    if isinstance(weight, bool) or not isinstance(weight, Real):
        raise ValueError("outline loss weight must be a finite number in (0, 1].")
    try:
        value = float(weight)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "outline loss weight must be a finite number in (0, 1]."
        ) from exc
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise ValueError("outline loss weight must be a finite number in (0, 1].")
    return value


def _validate_outline_dirs(dirs: torch.Tensor) -> torch.Tensor:
    if not isinstance(dirs, torch.Tensor):
        raise TypeError("outline dirs must be a torch.Tensor.")
    if tuple(dirs.shape) != (_OUTLINE_CHANNELS, _OUTLINE_RANK):
        raise ValueError(
            f"outline dirs must have shape ({_OUTLINE_CHANNELS}, {_OUTLINE_RANK}), "
            f"got {tuple(dirs.shape)}."
        )
    if not dirs.is_floating_point():
        raise TypeError("outline dirs must use a floating-point dtype.")
    try:
        finite = bool(torch.isfinite(dirs).all().item())
        dirs64 = dirs.detach().to(dtype=torch.float64)
        gram = dirs64.transpose(0, 1) @ dirs64
        identity = torch.eye(_OUTLINE_RANK, dtype=torch.float64, device=dirs.device)
        orthogonal = bool(torch.allclose(gram, identity, rtol=1e-5, atol=1e-5))
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError("outline dirs could not be validated.") from exc
    if not finite:
        raise ValueError("outline dirs must contain only finite values.")
    if not orthogonal:
        raise ValueError("outline dirs must have orthonormal columns.")
    return dirs


@lru_cache(maxsize=8)
def _load_outline_dirs_cached(resolved_path: str, target_device: str) -> torch.Tensor:
    try:
        tensors = load_file(str(resolved_path), device="cpu")
        if "dirs" not in tensors:
            raise ValueError("missing 'dirs' tensor")
        dirs = _validate_outline_dirs(tensors["dirs"])
        dirs = dirs.to(device=torch.device(target_device))
    except Exception as exc:
        raise ValueError(f"failed to load outline dirs from {resolved_path}") from exc
    return dirs


def load_outline_dirs(device, *, path=_DEFAULT_OUTLINE_DIRS_PATH) -> torch.Tensor:
    """Load and cache the validated outline basis on ``device``."""

    target_device = torch.device(device)
    resolved_path = Path(path).expanduser().resolve()
    return _load_outline_dirs_cached(str(resolved_path), str(target_device))


def outline_weight(weight, schedule, progress) -> float:
    """Return the scheduled outline-loss weight for normalized progress."""

    value = _validate_weight(weight)
    if not isinstance(schedule, str) or schedule not in {"cosine", "constant"}:
        raise ValueError("outline loss schedule must be 'cosine' or 'constant'.")
    if isinstance(progress, bool) or not isinstance(progress, Real):
        raise ValueError("outline loss progress must be a finite number.")
    try:
        progress_value = float(progress)
    except (TypeError, ValueError) as exc:
        raise ValueError("outline loss progress must be a finite number.") from exc
    if not math.isfinite(progress_value):
        raise ValueError("outline loss progress must be a finite number.")
    progress_value = min(max(progress_value, 0.0), 1.0)
    if schedule == "constant":
        return value
    return value + (1.0 - value) * 0.5 * (1.0 - math.cos(math.pi * progress_value))


def _validate_error(error: torch.Tensor) -> torch.Tensor:
    if not isinstance(error, torch.Tensor):
        raise TypeError("outline error must be a torch.Tensor.")
    if error.ndim != 4 or error.shape[1] != _OUTLINE_CHANNELS:
        raise ValueError(
            f"outline error must have shape (B, 128, H, W), got {tuple(error.shape)}."
        )
    if not error.is_floating_point():
        raise TypeError("outline error must use a floating-point dtype.")
    return error


def _prepare_outline_dirs(error: torch.Tensor, dirs) -> torch.Tensor:
    if dirs is None:
        return load_outline_dirs(error.device)
    return _validate_outline_dirs(dirs).to(device=error.device)


def damp_outline(error: torch.Tensor, weight, *, dirs=None) -> torch.Tensor:
    """Dampen the four calibrated outline components of ``error``."""

    error = _validate_error(error)
    value = _validate_weight(weight)
    if value == 1.0:
        if dirs is not None:
            _validate_outline_dirs(dirs)
        return error

    basis = _prepare_outline_dirs(error, dirs).to(dtype=torch.float32)
    work = error.float()
    # Autocast can downcast einsum even with two explicit FP32 operands.
    with torch.autocast(device_type=work.device.type, enabled=False):
        coefficients = torch.einsum("bchw,cd->bdhw", work, basis)
        projection = torch.einsum("bdhw,cd->bchw", coefficients, basis)
    damped = work - (1.0 - math.sqrt(value)) * projection
    return damped.to(dtype=error.dtype)


def outline_weighted_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight,
    *,
    dirs=None,
    return_plain_mse: bool = False,
):
    """Compute the FP32 MSE after damping the calibrated outline components.

    With ``return_plain_mse=True``, return ``(weighted_mse, plain_mse)``.
    """

    value = _validate_weight(weight)
    if not isinstance(pred, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("pred and target must be torch.Tensor instances.")
    if pred.shape != target.shape:
        raise ValueError(
            f"pred and target must have the same shape, got {tuple(pred.shape)} "
            f"and {tuple(target.shape)}."
        )
    if pred.device != target.device:
        raise ValueError("pred and target must be on the same device.")
    if not pred.is_floating_point() or not target.is_floating_point():
        raise TypeError("pred and target must use floating-point dtypes.")
    error = _validate_error(pred.float() - target.float())
    plain_mse = error.square().mean()
    if value == 1.0:
        if dirs is not None:
            _validate_outline_dirs(dirs)
        return (plain_mse, plain_mse) if return_plain_mse else plain_mse

    weighted_mse = damp_outline(error, value, dirs=dirs).square().mean()
    return (weighted_mse, plain_mse) if return_plain_mse else weighted_mse
