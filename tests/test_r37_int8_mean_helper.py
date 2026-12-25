from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from library.quantization.input_mean import (
    apply_centered_linear,
    compute_mean_bias,
    load_input_means,
    summarize_centering_error,
)


def test_load_input_means_round_trip(tmp_path):
    path = tmp_path / "input_means.safetensors"
    expected = {
        "layer.b": torch.tensor([1.0, -2.5, 3.25]),
        "layer.a": torch.tensor([0.125, 0.5]),
    }
    save_file(expected, str(path))

    result = load_input_means(path, ["layer.a", "layer.b"])

    assert result.missing_keys == []
    assert list(result.means) == ["layer.a", "layer.b"]
    for key, value in expected.items():
        torch.testing.assert_close(result.means[key], value)


def test_load_input_means_reports_missing_and_strict_mode(tmp_path):
    path = tmp_path / "input_means.safetensors"
    save_file({"present": torch.ones(2)}, str(path))

    result = load_input_means(path, ["present", "missing"])
    assert result.missing_keys == ["missing"]
    assert set(result.means) == {"present"}

    with pytest.raises(KeyError, match="missing"):
        load_input_means(path, ["present", "missing"], strict=True)


def test_load_input_means_fails_closed_for_missing_or_malformed_file(tmp_path):
    missing_path = tmp_path / "does-not-exist.safetensors"
    with pytest.raises(FileNotFoundError) as missing_exc:
        load_input_means(missing_path, ["layer"])
    assert "does-not-exist" in str(missing_exc.value)

    malformed_path = tmp_path / "malformed.safetensors"
    malformed_path.write_bytes(b"not a safetensors file")
    with pytest.raises(ValueError) as malformed_exc:
        load_input_means(malformed_path, ["layer"])
    assert "input means" in str(malformed_exc.value).lower()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("nan", torch.tensor([float("nan"), 1.0])),
        ("inf", torch.tensor([float("inf"), 1.0])),
        ("matrix", torch.ones(1, 2)),
        ("integer", torch.ones(2, dtype=torch.int32)),
        ("empty", torch.empty(0)),
    ],
)
def test_load_input_means_rejects_invalid_vectors(tmp_path, name, value):
    path = tmp_path / f"{name}.safetensors"
    save_file({"bad": value}, str(path))

    expected_message = {
        "nan": "NaN or Inf",
        "inf": "NaN or Inf",
        "matrix": "must be 1D",
        "integer": "floating-point",
        "empty": "must not be empty",
    }[name]
    with pytest.raises(ValueError, match=expected_message):
        load_input_means(path, ["bad"])


def test_centered_linear_identity_and_shape_validation():
    torch.manual_seed(37)
    x = torch.randn(6, 4)
    weight = torch.randn(3, 4)
    bias = torch.randn(3)
    mean = torch.randn(4)

    mean_bias = compute_mean_bias(weight, mean)
    centered = apply_centered_linear(x, weight, bias, mean, weight_bias=mean_bias)
    reference = F.linear(x, weight, bias)
    torch.testing.assert_close(centered, reference, rtol=1e-5, atol=1e-6)

    with pytest.raises(ValueError, match="in_features"):
        compute_mean_bias(weight, torch.ones(5))
    with pytest.raises(ValueError, match="last dimension"):
        apply_centered_linear(torch.ones(2, 5), weight, bias, mean)
    with pytest.raises(ValueError, match="bias"):
        apply_centered_linear(x, weight, torch.ones(4), mean)


def test_linear_helpers_reject_dtype_device_and_empty_input_contracts():
    weight = torch.ones(2, 3)
    mean = torch.ones(3)

    with pytest.raises(ValueError, match="same dtype"):
        apply_centered_linear(torch.ones(4, 3, dtype=torch.float64), weight, None, mean)
    with pytest.raises(ValueError, match="bias must have dtype"):
        apply_centered_linear(torch.ones(4, 3), weight, torch.ones(2, dtype=torch.float64), mean)
    with pytest.raises(ValueError, match="same device"):
        compute_mean_bias(weight, torch.ones(3, device="meta"))
    with pytest.raises(ValueError, match="floating-point torch.dtype"):
        compute_mean_bias(weight, mean, dtype=torch.int32)
    with pytest.raises(ValueError, match="at least one value"):
        summarize_centering_error(torch.empty(0, 3), weight, mean)


def test_centering_error_rejects_invalid_quantization_scale():
    x = torch.ones(2, 3)
    weight = torch.ones(2, 3)
    mean = torch.zeros(3)

    with pytest.raises(ValueError, match="finite positive"):
        summarize_centering_error(x, weight, mean, q_scale=0.0)
    with pytest.raises(ValueError, match="leading dimensions"):
        summarize_centering_error(x, weight, mean, q_scale=torch.ones(3))


def test_centering_reduces_simulated_int8_activation_error():
    torch.manual_seed(3701)
    mean = torch.tensor([80.0, -45.0, 30.0, 15.0])
    x = mean + 0.2 * torch.randn(256, mean.numel())
    weight = torch.tensor(
        [[1.0, 0.25, -0.5, 0.75], [-0.5, 1.5, 0.25, -1.0]], dtype=torch.float32
    )

    summary = summarize_centering_error(x, weight, mean)

    assert summary["centered_activation_mse"] < summary["uncentered_activation_mse"] * 0.1
    assert summary["centered_mse"] < summary["uncentered_mse"] * 0.1
    assert summary["improvement_ratio"] > 0.9
