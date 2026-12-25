"""R38 MOSS 残差旋转的 CPU 静态验证。"""

from __future__ import annotations

import inspect

import pytest
import torch

from library.models.moss_image.dit import MOSSImageTransformer
from library.models.moss_image.residual_rotation import (
    apply_residual_rotation,
    normalize_residual_rotation_mode,
    validate_residual_rotation_dim,
)


def test_modes_are_normalized_and_none_is_identity() -> None:
    assert normalize_residual_rotation_mode(None) == "none"
    assert normalize_residual_rotation_mode(" HADAMARD ") == "hadamard"
    x = torch.randn(2, 5, dtype=torch.float32, requires_grad=True)
    result = apply_residual_rotation(x, mode="none")
    assert result is x
    with pytest.raises(ValueError, match="未知残差旋转模式"):
        normalize_residual_rotation_mode("unsupported")
    with pytest.raises(ValueError, match="未知残差旋转模式"):
        apply_residual_rotation(x, mode="unsupported")
    for invalid_mode in ("", False, 0):
        with pytest.raises(ValueError, match="未知残差旋转模式"):
            normalize_residual_rotation_mode(invalid_mode)
    with pytest.raises(ValueError, match="inverse 必须是 bool"):
        apply_residual_rotation(x, inverse=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("dim", [2, 8, 128, 3, 12, 3072])
def test_forward_inverse_are_orthogonal_and_preserve_l2(dim: int) -> None:
    x = torch.randn(2, 3, dim, dtype=torch.float32)
    rotated = apply_residual_rotation(x)
    restored = apply_residual_rotation(rotated, inverse=True)
    torch.testing.assert_close(restored, x, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(rotated.square().sum(), x.square().sum(), atol=2e-4, rtol=2e-6)


def test_autograd_gradient_matches_transpose_rotation() -> None:
    x = torch.randn(2, 12, dtype=torch.float32, requires_grad=True)
    upstream = torch.randn_like(x)
    actual = (apply_residual_rotation(x) * upstream).sum()
    (gradient,) = torch.autograd.grad(actual, x)
    expected = apply_residual_rotation(upstream, inverse=True)
    torch.testing.assert_close(gradient, expected, atol=2e-6, rtol=2e-6)


def test_single_channel_spike_is_flattened() -> None:
    x = torch.zeros(1, 3072, dtype=torch.float32)
    x[0, 17] = 50.0
    rotated = apply_residual_rotation(x)
    original_ratio = x.abs().amax() / x.abs().mean()
    rotated_ratio = rotated.abs().amax() / rotated.abs().mean()
    assert rotated.abs().amax() < x.abs().amax()
    assert rotated_ratio < original_ratio / 10


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_supported_cpu_dtypes_restore_dtype_and_round_trip(dtype: torch.dtype) -> None:
    x = torch.randn(2, 12, dtype=dtype)
    rotated = apply_residual_rotation(x)
    restored = apply_residual_rotation(rotated, inverse=True)
    assert rotated.dtype == dtype
    assert restored.dtype == dtype
    atol = 0.03 if dtype is torch.bfloat16 else 0.004 if dtype is torch.float16 else 2e-6
    rtol = 0.03 if dtype is torch.bfloat16 else 0.004 if dtype is torch.float16 else 2e-6
    torch.testing.assert_close(restored, x, atol=atol, rtol=rtol)


def test_noncontiguous_input_preserves_shape_device_and_values() -> None:
    base = torch.randn(2, 3, 12, dtype=torch.float32)
    x = base.transpose(1, 2)
    original = x.clone()
    rotated = apply_residual_rotation(x)
    restored = apply_residual_rotation(rotated, inverse=True)
    assert not x.is_contiguous()
    assert rotated.shape == x.shape
    assert rotated.device == x.device
    torch.testing.assert_close(x, original, atol=0, rtol=0)
    torch.testing.assert_close(restored, x, atol=2e-6, rtol=2e-6)


def test_invalid_dtype_shape_and_dimension_fail_closed() -> None:
    with pytest.raises(ValueError, match="dtype"):
        apply_residual_rotation(torch.ones(1, 8, dtype=torch.int64))
    with pytest.raises(ValueError, match="至少有一维"):
        apply_residual_rotation(torch.tensor(1.0))
    with pytest.raises(ValueError, match="正通道数"):
        apply_residual_rotation(torch.empty(2, 0))
    with pytest.raises(ValueError, match="仅支持"):
        apply_residual_rotation(torch.randn(2, 10))
    with pytest.raises(ValueError, match="整数"):
        validate_residual_rotation_dim(3.5)  # type: ignore[arg-type]


def test_moss_default_hidden_dim_is_supported() -> None:
    default_dim = inspect.signature(MOSSImageTransformer.__init__).parameters["dim"].default
    assert default_dim == 3072
    validate_residual_rotation_dim(default_dim)
    x = torch.randn(1, default_dim, dtype=torch.float32)
    assert apply_residual_rotation(x).shape == x.shape
