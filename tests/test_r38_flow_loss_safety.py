"""CPU regressions for R38 flow-loss numerical safety boundaries."""

from __future__ import annotations

import argparse
import math

import pytest
import torch

from library.training.flow_step import compute_flow_loss_weighting
from library.training.losses import get_huber_threshold_if_needed


def _huber_args(**overrides) -> argparse.Namespace:
    values = dict(
        loss_type="huber",
        huber_schedule="exponential",
        huber_c=0.1,
        huber_scale=1.0,
        pseudo_huber_c=0.03,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_sigma_sqrt_clamps_sigma_floor_and_weight_max():
    sigmas = torch.tensor([0.0, 1e-6, 0.05, 0.1, 0.5, 1.0])

    weights = compute_flow_loss_weighting(" sigma_sqrt ", sigmas)

    assert torch.isfinite(weights).all()
    assert torch.all(weights <= 100.0)
    torch.testing.assert_close(
        weights, torch.tensor([100.0, 100.0, 100.0, 100.0, 4.0, 1.0])
    )
    assert weights.device == sigmas.device
    assert weights.dtype == torch.float32


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_flow_weighting_rejects_nonfinite_sigmas(value):
    with pytest.raises(ValueError, match="sigmas"):
        compute_flow_loss_weighting("sigma_sqrt", torch.tensor([value]))


def test_other_weighting_schemes_and_default_are_unchanged():
    sigmas = torch.tensor([0.2, 0.5, 0.8])

    min_snr = compute_flow_loss_weighting("min_snr", sigmas)
    p2 = compute_flow_loss_weighting("p2", sigmas)
    cosmap = compute_flow_loss_weighting("cosmap", sigmas)
    default = compute_flow_loss_weighting(None, sigmas)

    torch.testing.assert_close(min_snr, torch.tensor([5.0 / 16.0, 1.0, 1.0]))
    torch.testing.assert_close(
        p2, torch.tensor([1.0 / 17.0, 1.0 / 2.0, 1.0 / 1.0625])
    )
    expected_cosmap = 2.0 / (
        math.pi * (1.0 - 2.0 * sigmas + 2.0 * sigmas.square())
    )
    torch.testing.assert_close(cosmap, expected_cosmap)
    torch.testing.assert_close(default, torch.ones_like(sigmas))


@pytest.mark.parametrize("schedule", ["exponential", "constant", "snr"])
@pytest.mark.parametrize("parameter", ["huber_c", "huber_scale"])
@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, "invalid"])
def test_huber_parameters_reject_invalid_values(schedule, parameter, value):
    args = _huber_args(huber_schedule=schedule, **{parameter: value})

    with pytest.raises(ValueError, match=parameter):
        get_huber_threshold_if_needed(args, torch.tensor([0.0, 0.5, 1.0]), None)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, "invalid"])
def test_pseudo_huber_c_rejects_invalid_values(value):
    args = _huber_args(loss_type="pseudo_huber", pseudo_huber_c=value)

    with pytest.raises(ValueError, match="pseudo_huber_c"):
        get_huber_threshold_if_needed(args, torch.tensor([0.0, 0.5, 1.0]), None)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_huber_threshold_rejects_nonfinite_timesteps(value):
    with pytest.raises(ValueError, match="timesteps"):
        get_huber_threshold_if_needed(
            _huber_args(), torch.tensor([0.0, value, 1.0]), None
        )


def test_valid_exponential_sigma_schedule_keeps_sigma_scale_formula():
    sigmas = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    args = _huber_args(huber_c=0.2, huber_scale=2.0)

    result = get_huber_threshold_if_needed(args, sigmas, None)
    expected = torch.exp(-(-math.log(0.2)) * sigmas) * 2.0

    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_valid_constant_schedule_keeps_existing_value():
    sigmas = torch.tensor([0.0, 0.5, 1.0])
    args = _huber_args(huber_schedule="constant", huber_c=0.3, huber_scale=2.0)

    result = get_huber_threshold_if_needed(args, sigmas, None)

    torch.testing.assert_close(result, torch.full((3,), 0.6), rtol=0, atol=0)
