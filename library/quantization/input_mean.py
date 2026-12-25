"""Calibration helpers for input-mean centered linear layers."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from os import PathLike
from typing import TypeAlias

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional as F


TensorLikeScale: TypeAlias = float | Tensor


@dataclass
class InputMeanLoadResult:
    """Validated calibration means and the requested keys absent from the file."""

    means: dict[str, Tensor]
    missing_keys: list[str]


def _validate_mean(key: str, mean: Tensor) -> None:
    if mean.ndim != 1:
        raise ValueError(f"Input mean {key!r} must be 1D, got shape {tuple(mean.shape)}")
    if not torch.is_floating_point(mean):
        raise ValueError(f"Input mean {key!r} must have a floating-point dtype")
    if mean.numel() == 0:
        raise ValueError(f"Input mean {key!r} must not be empty")
    if not bool(torch.isfinite(mean).all()):
        raise ValueError(f"Input mean {key!r} contains NaN or Inf")


def load_input_means(
    path: str | PathLike[str], keys: Iterable[str], *, strict: bool = False
) -> InputMeanLoadResult:
    """Load and validate selected 1D finite floating-point means from safetensors."""
    try:
        tensors = load_file(str(path), device="cpu")
    except FileNotFoundError:
        raise
    except SafetensorError as exc:
        raise ValueError(f"Unable to load input means from {path}") from exc

    requested_keys = list(dict.fromkeys(keys))
    missing_keys = [key for key in requested_keys if key not in tensors]
    if missing_keys and strict:
        raise KeyError(f"Missing input mean keys: {missing_keys}")

    means = {}
    for key in requested_keys:
        if key in missing_keys:
            continue
        mean = tensors[key]
        _validate_mean(key, mean)
        means[key] = mean
    return InputMeanLoadResult(means=means, missing_keys=missing_keys)


def _validate_linear_shapes(weight: Tensor, mean: Tensor) -> tuple[int, int]:
    if not isinstance(weight, Tensor) or not isinstance(mean, Tensor):
        raise ValueError("weight and mean must be torch.Tensor instances")
    if not torch.is_floating_point(weight):
        raise ValueError("weight must have a floating-point dtype")
    if not torch.is_floating_point(mean):
        raise ValueError("mean must have a floating-point dtype")
    if weight.device != mean.device:
        raise ValueError("weight and mean must be on the same device")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D, got shape {tuple(weight.shape)}")
    if mean.ndim != 1:
        raise ValueError(f"mean must be 1D, got shape {tuple(mean.shape)}")
    out_features, in_features = weight.shape
    if mean.shape[0] != in_features:
        raise ValueError(
            "mean channel count must match weight in_features "
            f"({mean.shape[0]} != {in_features})"
        )
    return out_features, in_features


def compute_mean_bias(weight: Tensor, mean: Tensor, *, dtype=torch.float32) -> Tensor:
    """Compute the output correction ``W @ mean`` for centered input."""
    _validate_linear_shapes(weight, mean)
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError("dtype must be a floating-point torch.dtype")
    return weight.to(dtype=dtype) @ mean.to(dtype=dtype)


def _validate_output_bias(
    name: str,
    value: Tensor | None,
    out_features: int,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> None:
    if value is None:
        return
    if not isinstance(value, Tensor):
        raise ValueError(f"{name} must be a torch.Tensor or None")
    if not torch.is_floating_point(value):
        raise ValueError(f"{name} must have a floating-point dtype")
    if value.device != device:
        raise ValueError(f"{name} must be on device {device}")
    if dtype is not None and value.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}")
    if value.ndim != 1 or value.shape[0] != out_features:
        raise ValueError(f"{name} must have shape ({out_features},), got {tuple(value.shape)}")


def apply_centered_linear(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    mean: Tensor,
    *,
    weight_bias: Tensor | None = None,
) -> Tensor:
    """Apply ``W (x - mean) + weight_bias + bias`` with last-dimension checks."""
    out_features, in_features = _validate_linear_shapes(weight, mean)
    if not isinstance(x, Tensor) or not torch.is_floating_point(x):
        raise ValueError("x must be a floating-point torch.Tensor")
    if x.device != weight.device:
        raise ValueError("x and weight must be on the same device")
    if x.dtype != weight.dtype:
        raise ValueError("x and weight must have the same dtype")
    if x.ndim < 1 or x.shape[-1] != in_features:
        got = tuple(x.shape)
        raise ValueError(f"x last dimension must be {in_features}, got shape {got}")
    _validate_output_bias("bias", bias, out_features, weight.device, weight.dtype)
    _validate_output_bias("weight_bias", weight_bias, out_features, weight.device)

    centered = x - mean.to(device=x.device, dtype=x.dtype)
    output = F.linear(centered, weight, bias)
    correction = (
        compute_mean_bias(weight, mean, dtype=output.dtype)
        if weight_bias is None
        else weight_bias
    )
    return output + correction.to(device=output.device, dtype=output.dtype)


def _dequantize_symmetric_int8(values: Tensor, q_scale: TensorLikeScale | None) -> Tensor:
    values = values.float()
    if q_scale is None:
        scale = values.abs().amax(dim=-1, keepdim=True).div(127.0)
        scale = scale.clamp_min(torch.finfo(values.dtype).tiny)
    else:
        if isinstance(q_scale, Tensor) and q_scale.device != values.device:
            raise ValueError("q_scale and x must be on the same device")
        scale = torch.as_tensor(q_scale, dtype=values.dtype, device=values.device)
        prefix_shape = values.shape[:-1]
        if scale.ndim == 0:
            scale = scale.reshape(1)
        elif scale.shape == prefix_shape:
            scale = scale.unsqueeze(-1)
        elif scale.shape != prefix_shape + (1,):
            raise ValueError(
                "q_scale must be scalar or match x's leading dimensions, "
                f"got {tuple(scale.shape)} for x shape {tuple(values.shape)}"
            )
    if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
        raise ValueError("q_scale must contain finite positive values")
    return torch.round(values / scale).clamp(-127, 127) * scale


def summarize_centering_error(
    x: Tensor,
    weight: Tensor,
    mean: Tensor,
    *,
    q_scale: TensorLikeScale | None = None,
) -> dict[str, float]:
    """Compare symmetric int8 activation error before and after mean centering.

    The reported output MSE is measured after applying ``weight``. With ``q_scale``
    omitted, each leading-dimension row gets its own absmax-derived scale.
    """
    _, in_features = _validate_linear_shapes(weight, mean)
    if not isinstance(x, Tensor) or not torch.is_floating_point(x):
        raise ValueError("x must be a floating-point torch.Tensor")
    if x.device != weight.device:
        raise ValueError("x and weight must be on the same device")
    if x.dtype != weight.dtype:
        raise ValueError("x and weight must have the same dtype")
    if x.ndim < 1 or x.shape[-1] != in_features:
        raise ValueError(f"x last dimension must be {in_features}, got shape {tuple(x.shape)}")
    if x.numel() == 0:
        raise ValueError("x must contain at least one value")

    x_float = x.float()
    weight_float = weight.float()
    mean_float = mean.to(device=x.device, dtype=x_float.dtype)
    reference = F.linear(x_float, weight_float)

    uncentered_x = _dequantize_symmetric_int8(x_float, q_scale)
    centered_x = _dequantize_symmetric_int8(x_float - mean_float, q_scale) + mean_float
    uncentered_output = F.linear(uncentered_x, weight_float)
    centered_output = F.linear(centered_x, weight_float)

    uncentered_activation_mse = torch.mean((uncentered_x - x_float) ** 2).item()
    centered_activation_mse = torch.mean((centered_x - x_float) ** 2).item()
    uncentered_mse = torch.mean((uncentered_output - reference) ** 2).item()
    centered_mse = torch.mean((centered_output - reference) ** 2).item()
    denominator = max(uncentered_mse, torch.finfo(torch.float32).tiny)
    return {
        "uncentered_activation_mse": float(uncentered_activation_mse),
        "centered_activation_mse": float(centered_activation_mse),
        "uncentered_mse": float(uncentered_mse),
        "centered_mse": float(centered_mse),
        "improvement_ratio": float((uncentered_mse - centered_mse) / denominator),
    }
