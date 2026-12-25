"""CPU contracts for the R36 MOSS outline-loss math helpers."""

import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from library.models.moss_image.outline_loss import (
    damp_outline,
    load_outline_dirs,
    outline_weight,
    outline_weighted_mse,
)


CALIBRATION_PATH = Path(__file__).parents[1] / (
    "library/models/moss_image/calibration/outline_dirs.safetensors"
)


def _projection(error, dirs):
    coefficients = torch.einsum("bchw,cd->bdhw", error, dirs)
    return torch.einsum("bdhw,cd->bchw", coefficients, dirs)


def test_load_real_outline_dirs_and_validate_orthogonality():
    dirs = load_outline_dirs("cpu", path=CALIBRATION_PATH)

    assert dirs.shape == (128, 4)
    assert dirs.dtype == torch.float32
    assert dirs.device.type == "cpu"
    assert torch.isfinite(dirs).all()
    torch.testing.assert_close(dirs.T @ dirs, torch.eye(4), rtol=1e-5, atol=1e-5)
    assert load_outline_dirs(torch.device("cpu"), path=CALIBRATION_PATH) is dirs


def test_damp_outline_preserves_squared_error_identity():
    torch.manual_seed(36)
    dirs = load_outline_dirs("cpu", path=CALIBRATION_PATH)
    error = torch.randn(2, 128, 3, 4, dtype=torch.float32)
    weight = 0.37

    damped = damp_outline(error, weight, dirs=dirs)
    projection = _projection(error, dirs)
    lhs = damped.square().sum()
    rhs = error.square().sum() - (1.0 - weight) * projection.square().sum()
    torch.testing.assert_close(lhs, rhs, rtol=2e-5, atol=2e-4)


def test_outline_weighted_mse_has_finite_gradient():
    torch.manual_seed(37)
    dirs = load_outline_dirs("cpu", path=CALIBRATION_PATH)
    pred = torch.randn(2, 128, 2, 3, requires_grad=True)
    target = torch.randn_like(pred)

    weighted, plain = outline_weighted_mse(
        pred, target, 0.4, dirs=dirs, return_plain_mse=True
    )
    assert weighted.dtype == torch.float32
    assert plain.dtype == torch.float32
    assert torch.isfinite(weighted)
    weighted.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_weight_one_is_exactly_unchanged_and_plain_fp32_mse():
    dirs = load_outline_dirs("cpu", path=CALIBRATION_PATH)
    error = torch.randn(1, 128, 2, 2, dtype=torch.float32)
    assert damp_outline(error, 1.0, dirs=dirs) is error

    pred = torch.randn(1, 128, 2, 2, dtype=torch.float16)
    target = torch.randn_like(pred)
    actual = outline_weighted_mse(pred, target, 1.0, dirs=dirs)
    expected = (pred.float() - target.float()).square().mean()
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_default_dirs_path_preserves_cpu_dtype(dtype):
    error = torch.randn(1, 128, 2, 2, dtype=dtype)

    damped = damp_outline(error, 0.5)

    assert damped.device == error.device
    assert damped.dtype == error.dtype
    assert torch.isfinite(damped).all()


@pytest.mark.parametrize(
    ("schedule", "progress", "expected"),
    [
        ("constant", -2.0, 0.25),
        ("constant", 2.0, 0.25),
        ("cosine", -1.0, 0.25),
        ("cosine", 0.0, 0.25),
        ("cosine", 0.5, 0.625),
        ("cosine", 1.0, 1.0),
        ("cosine", 2.0, 1.0),
    ],
)
def test_outline_weight_schedules_clamp_progress(schedule, progress, expected):
    assert outline_weight(0.25, schedule, progress) == pytest.approx(expected)


@pytest.mark.parametrize("weight", [0.0, -0.1, 1.01, math.nan, math.inf, "0.5", True])
def test_invalid_outline_weight_fails_closed(weight):
    with pytest.raises(ValueError, match="weight"):
        outline_weight(weight, "constant", 0.5)


def test_invalid_outline_schedule_fails_closed():
    with pytest.raises(ValueError, match="schedule"):
        outline_weight(0.5, "linear", 0.5)


@pytest.mark.parametrize("progress", [math.nan, math.inf, "bad"])
def test_invalid_outline_progress_fails_closed(progress):
    with pytest.raises(ValueError, match="progress"):
        outline_weight(0.5, "cosine", progress)


@pytest.mark.parametrize(
    "dirs",
    [torch.zeros(127, 4), torch.zeros(128, 4).fill_(float("nan")), torch.zeros(128, 4)],
)
def test_invalid_outline_dirs_file_fails_closed(tmp_path, dirs):
    path = tmp_path / "outline_dirs.safetensors"
    save_file({"dirs": dirs}, str(path))
    with pytest.raises(ValueError, match="outline dirs|failed to load"):
        load_outline_dirs("cpu", path=path)


def test_invalid_outline_error_shape_fails_closed():
    dirs = load_outline_dirs("cpu", path=CALIBRATION_PATH)
    with pytest.raises(ValueError, match="128"):
        damp_outline(torch.zeros(1, 127, 2, 2), 0.5, dirs=dirs)
    with pytest.raises(ValueError, match="128, 4"):
        damp_outline(torch.zeros(1, 128, 2, 2), 0.5, dirs=torch.zeros(128, 3))
    with pytest.raises(ValueError, match="128, 4"):
        outline_weighted_mse(
            torch.zeros(1, 128, 2, 2),
            torch.zeros(1, 128, 2, 2),
            1.0,
            dirs=torch.zeros(128, 3),
        )
