"""CPU tests for the opt-in MOSS-Image sigma samplers."""

import math
from ast import Import, parse
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from library.models.moss_image.adaptive_sigma import AdaptiveSigmaConfig, AdaptiveSigmaController
from library.models.moss_image.sigma_schedule import (
    MOSS_CLEAN_END_ALPHA,
    MOSS_CLEAN_END_BETA,
    MOSS_CLEAN_END_MAX_SIGMA,
    MOSS_CLEAN_END_MIN_SIGMA,
    MOSS_SIGMA_UNIFORM,
    CleanEndScheduleConfig,
    CleanEndScheduleState,
    native_clean_end_share,
    sample_clean_end_sigmas,
    sample_moss_clean_sigmas,
    sample_moss_logit_normal,
)


def test_native_share_matches_formula_and_cpu_monte_carlo():
    pure = native_clean_end_share(include_uniform=False)
    final = native_clean_end_share(include_uniform=True)
    assert pure == pytest.approx(0.1079, abs=0.0002)
    assert final == pytest.approx(0.1118, abs=0.0002)
    assert final == pytest.approx((1 - MOSS_SIGMA_UNIFORM) * pure + 0.5 * MOSS_SIGMA_UNIFORM)

    samples = sample_moss_logit_normal(
        200_000, generator=torch.Generator(device="cpu").manual_seed(4201)
    )
    observed_pure = (samples <= 0.5).float().mean().item()
    assert observed_pure == pytest.approx(pure, abs=0.005)

    samples = sample_clean_end_sigmas(
        200_000, generator=torch.Generator(device="cpu").manual_seed(4202)
    )
    observed_final = (samples <= 0.5).float().mean().item()
    assert observed_final == pytest.approx(final, abs=0.005)


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [(0.0, 0.0), (1.0, 1.0)],
)
def test_native_share_threshold_endpoints(threshold, expected):
    assert native_clean_end_share(include_uniform=False, threshold=threshold) == expected
    assert native_clean_end_share(include_uniform=True, threshold=threshold) == expected


@pytest.mark.parametrize("threshold", [math.nan, math.inf, -math.inf, -0.01, 1.01, True, "0.5"])
def test_native_share_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        native_clean_end_share(threshold=threshold)


def test_logit_normal_median_range_and_reproducibility():
    first = sample_moss_logit_normal(
        200_000, generator=torch.Generator(device="cpu").manual_seed(4203)
    )
    second = sample_moss_logit_normal(
        200_000, generator=torch.Generator(device="cpu").manual_seed(4203)
    )
    assert first.dtype is torch.float32
    assert torch.equal(first, second)
    assert first.median().item() == pytest.approx(0.79, abs=0.01)
    assert torch.all(first > 0)
    assert torch.all(first <= 1)


def test_extreme_uniform_endpoints_are_finite_and_bounded():
    def fake_rand(value):
        def draw(size, *, device="cpu", dtype=torch.float32, generator=None):
            return torch.full((size,), value, device=device, dtype=dtype)

        return draw

    for value in (0.0, 1.0):
        with patch.object(torch, "rand", fake_rand(value)):
            logit = sample_moss_logit_normal(1, device=torch.device("cpu"))
            clean = sample_moss_clean_sigmas(1, device="cpu")
        assert torch.isfinite(logit).all() and torch.all((logit > 0) & (logit <= 1))
        assert torch.isfinite(clean).all()
        assert torch.all((clean >= MOSS_CLEAN_END_MIN_SIGMA) & (clean <= MOSS_CLEAN_END_MAX_SIGMA))


def test_cpu_device_boundaries_and_pure_share_dont_change_rng_path():
    pure = native_clean_end_share(include_uniform=False)
    for device in ("cpu", torch.device("cpu")):
        none = sample_clean_end_sigmas(
            1,
            device=device,
            generator=torch.Generator(device="cpu").manual_seed(4212),
            return_mixture_mask=True,
        )
        zero = sample_clean_end_sigmas(
            1,
            device=device,
            generator=torch.Generator(device="cpu").manual_seed(4212),
            clean_end_share=0.0,
            return_mixture_mask=True,
        )
        boundary = sample_clean_end_sigmas(
            1,
            device=device,
            generator=torch.Generator(device="cpu").manual_seed(4212),
            clean_end_share=pure,
            return_mixture_mask=True,
        )
        one = sample_clean_end_sigmas(
            1,
            device=device,
            generator=torch.Generator(device="cpu").manual_seed(4212),
            clean_end_share=1.0,
            return_mixture_mask=True,
        )
        assert none[0].shape == zero[0].shape == boundary[0].shape == one[0].shape == (1,)
        assert none[0].dtype == zero[0].dtype == boundary[0].dtype == one[0].dtype == torch.float32
        assert torch.equal(none[0], zero[0]) and torch.equal(none[0], boundary[0])
        assert torch.equal(none[1], zero[1]) and torch.equal(none[1], boundary[1])
        assert torch.isfinite(one[0]).all() and torch.all((one[0] >= 1e-6) & (one[0] <= 1.0))


def test_sigma_schedule_has_no_top_level_torch_import():
    source = Path("library/models/moss_image/sigma_schedule.py").read_text()
    tree = parse(source)
    assert not any(
        isinstance(node, Import) and any(alias.name == "torch" for alias in node.names)
        for node in tree.body
    )


def test_kumaraswamy_clean_sampler_matches_mean_and_cdf():
    samples = sample_moss_clean_sigmas(
        200_000, generator=torch.Generator(device="cpu").manual_seed(4204)
    )
    assert samples.dtype is torch.float32
    assert torch.all(samples >= MOSS_CLEAN_END_MIN_SIGMA)
    assert torch.all(samples <= MOSS_CLEAN_END_MAX_SIGMA)

    mean_x = (
        MOSS_CLEAN_END_BETA
        * math.gamma(1 + 1 / MOSS_CLEAN_END_ALPHA)
        * math.gamma(MOSS_CLEAN_END_BETA)
        / math.gamma(1 + 1 / MOSS_CLEAN_END_ALPHA + MOSS_CLEAN_END_BETA)
    )
    span = MOSS_CLEAN_END_MAX_SIGMA - MOSS_CLEAN_END_MIN_SIGMA
    expected_mean = MOSS_CLEAN_END_MIN_SIGMA + span * mean_x
    assert samples.mean().item() == pytest.approx(expected_mean, abs=0.001)

    x = 0.6
    threshold = MOSS_CLEAN_END_MIN_SIGMA + span * x
    expected_cdf = 1 - (1 - x**MOSS_CLEAN_END_ALPHA) ** MOSS_CLEAN_END_BETA
    observed_cdf = (samples <= threshold).float().mean().item()
    assert observed_cdf == pytest.approx(expected_cdf, abs=0.005)


def test_none_keeps_quantile_uniform_mask_uniform_draw_order():
    size = 4096
    actual_generator = torch.Generator(device="cpu").manual_seed(4205)
    expected_generator = torch.Generator(device="cpu").manual_seed(4205)
    actual = sample_clean_end_sigmas(size, generator=actual_generator)
    base = sample_moss_logit_normal(size, generator=expected_generator)
    uniform_mask = (
        torch.rand(size, generator=expected_generator, dtype=torch.float32) < MOSS_SIGMA_UNIFORM
    )
    uniform = torch.rand(size, generator=expected_generator, dtype=torch.float32)
    expected = torch.where(uniform_mask, uniform, base).clamp(min=1e-6, max=1.0)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("share", [None, 0.0, native_clean_end_share(include_uniform=False), 0.25, 0.38, 1.0])
def test_clean_sampler_targets_and_masks(share):
    size = 200_000
    samples, is_mixture = sample_clean_end_sigmas(
        size,
        generator=torch.Generator(device="cpu").manual_seed(4206 + int((share or 0) * 100)),
        clean_end_share=share,
        return_mixture_mask=True,
    )
    pure = native_clean_end_share(include_uniform=False)
    expected = native_clean_end_share(include_uniform=True) if share is None or share <= pure else (
        (1 - MOSS_SIGMA_UNIFORM) * share + MOSS_SIGMA_UNIFORM * 0.5
    )
    observed = (samples <= 0.5).float().mean().item()
    assert observed == pytest.approx(expected, abs=0.005)
    assert samples.dtype is torch.float32
    assert torch.isfinite(samples).all()
    assert torch.all((samples >= 1e-6) & (samples <= 1.0))
    assert is_mixture.dtype is torch.bool
    assert torch.all(samples[is_mixture] <= 0.5)


def test_mixture_mask_clears_samples_replaced_by_outer_uniform():
    size = 100_000
    seed = 4207
    pure = native_clean_end_share(include_uniform=False)
    q = (0.38 - pure) / (1 - pure)
    actual, is_mixture = sample_clean_end_sigmas(
        size,
        clean_end_share=0.38,
        return_mixture_mask=True,
        generator=torch.Generator(device="cpu").manual_seed(seed),
    )

    generator = torch.Generator(device="cpu").manual_seed(seed)
    sample_moss_logit_normal(size, generator=generator)
    sample_moss_clean_sigmas(size, generator=generator)
    raw_mixture = torch.rand(size, generator=generator, dtype=torch.float32) < q
    uniform_mask = torch.rand(size, generator=generator, dtype=torch.float32) < MOSS_SIGMA_UNIFORM
    uniform = torch.rand(size, generator=generator, dtype=torch.float32)
    expected = torch.where(uniform_mask, uniform, actual)
    assert torch.equal(is_mixture, raw_mixture & ~uniform_mask)
    assert not torch.any(is_mixture & uniform_mask)
    assert torch.allclose(actual, expected.clamp(min=1e-6, max=1.0))


def test_controller_q_matches_final_mixture_mask_after_uniform_factor():
    size = 200_000
    target = 0.38
    pure = native_clean_end_share(include_uniform=False)
    samples, is_mixture = sample_clean_end_sigmas(
        size,
        clean_end_share=target,
        return_mixture_mask=True,
        generator=torch.Generator(device="cpu").manual_seed(4213),
    )
    controller = AdaptiveSigmaController(
        AdaptiveSigmaConfig(base_clean_share=pure, min_samples_per_bucket=2)
    )
    for sigma, mixture in zip(samples.tolist(), is_mixture.tolist()):
        controller.observe(sigma, 1.0, is_mixture=mixture)
    result = controller.step_window(target)
    assert result.mixture_prob > 0
    assert is_mixture.float().mean().item() == pytest.approx(
        result.mixture_prob * (1 - MOSS_SIGMA_UNIFORM), abs=0.005
    )


@pytest.mark.parametrize("batch_size", [True, False, 0, -1, 1.5])
def test_sampler_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        sample_moss_logit_normal(batch_size)
    with pytest.raises(ValueError, match="batch_size"):
        sample_moss_clean_sigmas(batch_size)
    with pytest.raises(ValueError, match="batch_size"):
        sample_clean_end_sigmas(batch_size)


@pytest.mark.parametrize("share", [math.nan, math.inf, -math.inf, -0.01, 1.01, True, "0.2"])
def test_sampler_rejects_invalid_clean_end_share(share):
    with pytest.raises(ValueError, match="clean_end_share"):
        sample_clean_end_sigmas(8, clean_end_share=share)


def test_schedule_and_adaptive_controller_close_the_cpu_loop():
    pure = native_clean_end_share(include_uniform=False)
    state = CleanEndScheduleState(
        total_steps=64,
        steps_per_epoch=16,
        config=CleanEndScheduleConfig(),
        step=5,
    )
    first_target = state.next_bias()
    controller = AdaptiveSigmaController(
        AdaptiveSigmaConfig(
            base_clean_share=pure,
            min_samples_per_bucket=2,
            z_threshold=0.1,
        )
    )
    for _ in range(16):
        controller.observe(0.25, math.e)
        controller.observe(0.8, 1.0)
    result = controller.step_window(first_target)
    assert result.mixture_prob > 0
    assert result.new_bias > 0

    state.adaptive_bias = result.new_bias
    next_target = state.next_bias()
    assert next_target > first_target
    samples, is_mixture = sample_clean_end_sigmas(
        4096,
        clean_end_share=next_target,
        return_mixture_mask=True,
        generator=torch.Generator(device="cpu").manual_seed(4208),
    )
    assert is_mixture.any()
    assert torch.isfinite(samples).all()
    assert torch.all((samples >= 1e-6) & (samples <= 1.0))
