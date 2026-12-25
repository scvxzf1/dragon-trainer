"""CPU regressions for MOSS-Image adaptive clean sampling."""

import json
import math
import pickle
import sys
from collections import UserString
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError

import pytest

from library.models.moss_image.adaptive_sigma import (
    AdaptiveSigmaConfig,
    AdaptiveSigmaController,
    compute_mixture_probability,
)
from library.models.moss_image.sigma_schedule import (
    CleanEndScheduleConfig,
    clean_end_sigma_bias,
)


def test_r37_targets_against_uniform_and_low_clean_baselines():
    # family.uniform_grid_sigmas draws indices in [0, 1000), with sigma = 1 - i / 1000.
    uniform_share = sum(1 - i / 1000 <= 0.5 for i in range(1000)) / 1000
    assert uniform_share == 0.5
    config = CleanEndScheduleConfig()
    targets = [
        clean_end_sigma_bias(i, total_steps=200, steps_per_epoch=100, config=config)
        for i in range(200)
    ]
    assert (min(targets), max(targets)) == (0.12, 0.38)
    assert sum(compute_mixture_probability(r, uniform_share) == 0 for r in targets) == 200
    positive = [compute_mixture_probability(r, 0.1) for r in targets]
    assert sum(q > 0 for q in positive) == 200
    assert (min(positive), max(positive)) == pytest.approx((0.02 / 0.9, 0.28 / 0.9))


@pytest.mark.parametrize("base", [0, 0.1, 0.5, math.nextafter(1.0, 0.0)])
def test_mixture_probability_bounds(base):
    assert compute_mixture_probability(-0.1, base) == 0
    assert compute_mixture_probability(base, base) == 0
    assert compute_mixture_probability(1, base) == 1
    assert compute_mixture_probability(1.1, base) == 1


@pytest.mark.parametrize("bad", [True, "0.1", None, math.nan, math.inf, -math.inf])
def test_non_numeric_or_nonfinite_share_and_config(bad):
    for name in vars(AdaptiveSigmaConfig(base_clean_share=0.1)):
        with pytest.raises(ValueError, match=name):
            AdaptiveSigmaConfig(**{"base_clean_share": 0.1, name: bad})
    with pytest.raises(ValueError, match="base_clean_share"):
        compute_mixture_probability(0.25, bad)
    with pytest.raises(ValueError, match="target_clean_share"):
        compute_mixture_probability(bad, 0.1)


def test_base_and_validated_config_are_required():
    with pytest.raises(TypeError, match="base_clean_share"):
        AdaptiveSigmaConfig()
    with pytest.raises(TypeError, match="AdaptiveSigmaConfig"):
        AdaptiveSigmaController({"base_clean_share": 0.1})


@pytest.mark.parametrize("bad", [-0.01, 1.0, 1.1])
def test_invalid_base(bad):
    with pytest.raises(ValueError, match="base_clean_share"):
        compute_mixture_probability(0.25, bad)
    with pytest.raises(ValueError, match="base_clean_share"):
        AdaptiveSigmaConfig(base_clean_share=bad)


@pytest.mark.parametrize(("name", "bad"), [
    ("min_clean_share", -0.1), ("min_clean_share", 0.4), ("max_clean_share", 1.1),
    ("bias_clamp", 0), ("bias_clamp", 1.1), ("decay", -0.1), ("decay", 1.01),
    ("z_threshold", 0), ("z_threshold", -1), ("eps", 0), ("eps", 1.1),
    ("min_samples_per_bucket", 1), ("min_samples_per_bucket", 2.0), ("min_samples_per_bucket", 10**100),
])
def test_config_bounds(name, bad):
    with pytest.raises(ValueError, match=name):
        AdaptiveSigmaConfig(base_clean_share=0.1, **{name: bad})


def _controller(**kwargs):
    return AdaptiveSigmaController(AdaptiveSigmaConfig(base_clean_share=0.1, **kwargs))


def test_cpu_grid_routes_explicit_python_scalars_including_empty_batch():
    torch = pytest.importorskip("torch")
    from library.models.moss_image import family

    generator = torch.Generator(device="cpu").manual_seed(40)
    reference = torch.Generator(device="cpu").manual_seed(40)
    steps = family.MOSS_NUM_TRAIN_TIMESTEPS
    controller = AdaptiveSigmaController(AdaptiveSigmaConfig(base_clean_share=0.5))
    for size in (64, 0):
        sigmas = family.uniform_grid_sigmas(size, device="cpu", generator=generator)
        for sigma in sigmas.tolist():
            controller.observe(sigma, 1)
        result = controller.step_window(0.25)
        indices = torch.randint(steps, (size,), device="cpu", generator=reference)
        expected = (indices >= steps / 2).sum().item()
        assert (result.native_clean.count, result.noisy.count) == (expected, size - expected)
        assert not result.triggered and result.mixture_prob == 0


def test_cpu_tensor_inputs_are_rejected_without_coercion_or_mutation():
    torch = pytest.importorskip("torch")
    view = torch.arange(6, device="cpu", dtype=torch.float32).reshape(2, 3).T
    assert not view.is_contiguous()
    controller = _controller()
    before = controller.state_dict()
    for tensor in (view, view[:0], view[0, 0].half(), torch.ones(1, dtype=torch.int64, device="cpu")):
        with pytest.raises(ValueError, match="sigma"):
            controller.observe(tensor, 1)
        with pytest.raises(ValueError, match="loss"):
            controller.observe(0.5, tensor)
        with pytest.raises(ValueError, match="target_clean_share"):
            controller.step_window(tensor)
    assert controller.state_dict() == before


def test_final_sigma_routing_log_floor_and_nonfinite_count():
    controller = _controller(eps=1e-6)
    controller.observe(0, 0)
    controller.observe(0.5, 1)
    controller.observe(0.5, math.e, is_mixture=True)
    controller.observe(math.nextafter(0.5, 1.0), math.exp(2), is_mixture=True)
    controller.observe(1, math.exp(4))
    for loss in (math.nan, math.inf, -math.inf):
        controller.observe(0.5, loss)
    controller.observe(math.nan, 1)
    controller.observe(math.inf, math.nan)
    result = controller.step_window(0.25)
    assert result.skipped_nonfinite == 5
    assert result.native_clean.count == 2
    assert result.native_clean.mean == pytest.approx(math.log(1e-6) / 2)
    assert result.native_clean.std == pytest.approx(-math.log(1e-6) / math.sqrt(2))
    assert (result.mix_clean.count, result.mix_clean.mean, result.mix_clean.std) == (1, 1, 0)
    assert (result.noisy.count, result.noisy.mean) == (2, 3)
    assert result.noisy.std == pytest.approx(math.sqrt(2))
    with pytest.raises(FrozenInstanceError, match="count"):
        result.native_clean.count = 0
    with pytest.raises(FrozenInstanceError, match="new_bias"):
        result.new_bias = 1
    empty = controller.step_window(0.25)
    assert empty.skipped_nonfinite == empty.native_clean.count == empty.mix_clean.count == empty.noisy.count == 0
    assert empty.native_clean.mean is None and empty.welch_z is None and not empty.triggered


def test_invalid_observations_and_target_leave_window_intact():
    controller = _controller()
    controller.observe(0.1, 1.0)
    before = controller.state_dict()
    for sigma, loss in [(-0.1, 1), (1.1, 1), (True, 1), (0, False), (0.3, -1)]:
        with pytest.raises(ValueError, match="sigma|loss"):
            controller.observe(sigma, loss)
    with pytest.raises(ValueError, match="is_mixture"):
        controller.observe(0, 1, is_mixture=1)
    for target in (True, math.nan, -0.1, 1.1):
        with pytest.raises(ValueError, match="target_clean_share"):
            controller.step_window(target)
    assert controller.state_dict() == before


@pytest.mark.parametrize(("sigma", "loss", "field"), [
    (False, math.nan, "sigma"), (math.inf, [], "loss"),
    (1.1, -math.inf, "sigma"), (math.nan, -1, "loss"),
])
def test_nonfinite_sample_does_not_hide_invalid_other_field(sigma, loss, field):
    controller = _controller()
    before = controller.state_dict()
    with pytest.raises(ValueError, match=field):
        controller.observe(sigma, loss)
    assert controller.state_dict() == before


def _feed(controller, native_logs, noisy_logs):
    for value in native_logs:
        controller.observe(0.25, math.exp(value))
    for value in noisy_logs:
        controller.observe(0.75, math.exp(value))


@pytest.mark.parametrize(("native_count", "noisy_count"), [(15, 16), (16, 15)])
def test_both_counts_required_and_mixture_cannot_fill_gap(native_count, noisy_count):
    controller = _controller()
    _feed(controller, [1] * native_count, [0] * noisy_count)
    for _ in range(20):
        controller.observe(0.25, 0, is_mixture=True)
    result = controller.step_window(0.25)
    assert result.welch_z > 2 and math.isfinite(result.welch_z)
    assert not result.triggered and result.new_bias == 0


def test_welch_uses_separate_sample_variances_and_counts():
    controller = _controller()
    _feed(controller, [-10, 10] * 8, [-0.9, 1.1] * 12)
    result = controller.step_window(0.25)
    expected = -0.1 / math.sqrt(100 / 15 + 1 / 23)
    assert result.welch_z == pytest.approx(expected)
    assert not result.triggered and result.new_bias == 0


def test_small_log_spread_at_large_mean_preserves_sample_variance():
    controller = _controller()
    values = [600 - 1e-5, 600 + 1e-5] * 8
    _feed(controller, values, values)
    result = controller.step_window(0.25)
    assert result.native_clean.std == pytest.approx(1e-5 * math.sqrt(16 / 15), rel=1e-8)
    assert result.welch_z == 0 and not result.triggered


@pytest.mark.parametrize("eps", [math.ulp(0.0), 1e-8, 1.0])
def test_extreme_log_losses_at_variance_bound_can_resume(eps):
    controller = _controller(eps=eps)
    for _ in range(16):
        controller.observe(0.25, 0)
        controller.observe(0.25, sys.float_info.max)
        controller.observe(0.75, sys.float_info.max)
    restored = _controller(eps=eps)
    restored.load_state_dict(controller.state_dict())
    result = restored.step_window(0.25)
    assert result == controller.step_window(0.25)
    assert math.isfinite(result.welch_z) and result.welch_z < 0


@pytest.mark.parametrize(("threshold", "expected_bias"), [(2.0, 0), (1.5, 0.005)])
def test_strict_z_threshold_and_proportional_step(threshold, expected_bias):
    controller = _controller(min_samples_per_bucket=2, z_threshold=threshold)
    # Native log losses have mean 2, sample variance 2, and standard error 1.
    _feed(controller, [1, 3], [0, 0])
    controller.observe(0.5, 0, is_mixture=True)
    result = controller.step_window(0.25)
    assert result.welch_z == 2
    assert result.triggered is (threshold < 2)
    assert result.new_bias == pytest.approx(expected_bias)


@pytest.mark.parametrize(("gap", "step", "limit", "target"), [
    (1, 0.015, 0.08, 0.38), (-1, -0.02, -0.08, 0.12),
])
def test_zero_variance_direction_decay_then_step_and_clamps(gap, step, limit, target):
    controller = _controller()
    previous = 0
    for _ in range(10):
        _feed(controller, [gap] * 16, [0] * 16)
        result = controller.step_window(target)
        assert result.triggered and math.isfinite(result.welch_z)
        assert result.welch_z * gap > 0
        assert result.old_bias == previous
        assert result.new_bias == pytest.approx(max(-0.08, min(0.08, 0.95 * previous + step)))
        assert result.target_clean_share == target
        assert result.mixture_prob == pytest.approx((target - 0.1) / 0.9)
        previous = result.new_bias
    assert controller.bias == limit
    _feed(controller, [0] * 16, [0] * 16)
    equal = controller.step_window(0.25)
    assert equal.welch_z == 0 and not equal.triggered
    assert equal.new_bias == pytest.approx(0.95 * limit)
    assert equal.target_clean_share == pytest.approx(0.25 + 0.95 * limit)
    assert controller.step_window(0.25).new_bias == pytest.approx(0.95**2 * limit)


def test_custom_share_range_clamp_decay_and_baseline():
    config = AdaptiveSigmaConfig(0.5, min_clean_share=0.45, max_clean_share=0.75, bias_clamp=0.01, decay=0)
    controller = AdaptiveSigmaController(config)
    _feed(controller, [1] * 16, [0] * 16)
    result = controller.step_window(0.7)
    assert result.new_bias == 0.01
    assert result.mixture_prob == pytest.approx(0.42)
    reset = controller.step_window(0.25)
    assert reset.new_bias == reset.mixture_prob == 0
    assert reset.target_clean_share == 0.45


def _partial_window():
    controller = _controller()
    _feed(controller, [1] * 16, [0] * 16)
    controller.step_window(0.25)
    _feed(controller, [0, 1, 0.5], [1, -1])
    controller.observe(0.45, 0, is_mixture=True)
    controller.observe(0.6, math.inf)
    return controller


def test_partial_window_json_roundtrip_and_deterministic_continuation():
    original = _partial_window()
    saved = json.loads(json.dumps(original.state_dict(), allow_nan=False))
    assert (saved["schema"], saved["version"]) == ("moss_image.adaptive_sigma", 1)
    restored = _controller()
    restored.load_state_dict(saved)
    replayed = _partial_window()
    assert restored.state_dict() == original.state_dict() == replayed.state_dict() == saved
    saved["buckets"]["native_clean"]["m2"] = -1
    results = []
    for controller in (original, restored, replayed):
        _feed(controller, [-0.1] * 13, [1] * 14)
        results.append(controller.step_window(0.25))
    assert results[0] == results[1] == results[2]
    assert results[0].old_bias == 0.015 and results[0].skipped_nonfinite == 1
    assert results[0].triggered and results[0].new_bias < 0
    assert restored.state_dict() == original.state_dict() == replayed.state_dict()


def test_pickled_workers_have_independent_partial_windows():
    source = _partial_window()
    before = source.state_dict()
    payload = pickle.dumps(source)

    def finish_window(gap):
        worker = pickle.loads(payload)
        _feed(worker, [gap] * 16, [0] * 16)
        return worker.step_window(0.25)

    with ThreadPoolExecutor(max_workers=2) as pool:
        up, down = pool.map(finish_window, (2, -2))
    assert up.old_bias == down.old_bias == source.bias
    assert down.new_bias < 0 < up.new_bias
    assert up.native_clean.count == down.native_clean.count == 19
    assert source.state_dict() == before


@pytest.mark.parametrize("loss", [1.0, math.inf])
def test_count_overflow_cannot_create_unrestorable_state(loss):
    controller = _controller()
    state = controller.state_dict()
    state["buckets"]["native_clean"]["count"] = sys.maxsize
    state["skipped_nonfinite"] = sys.maxsize
    controller.load_state_dict(state)
    with pytest.raises(ValueError, match="count"):
        controller.observe(0.25, loss)
    assert controller.state_dict() == state


@pytest.mark.parametrize(("path", "bad", "error"), [
    ("schema", "other", "schema"), ("version", True, "version"), ("version", 2, "version"),
    ("schema", UserString("moss_image.adaptive_sigma"), "schema"), ("version", 0, "version"),
    ("version", 1.0, "version"), ("bias", False, "bias"),
    ("extra", 0, "fields"), ("bias", math.nan, "bias"), ("bias", 0.081, "bias"),
    ("config.decay", 0.5, "mismatch"), ("config.decay", True, "decay"),
    ("config.extra", 0, "fields"), ("config.eps", None, "fields"),
    ("skipped_nonfinite", -1, "count"), ("skipped_nonfinite", True, "count"),
    ("buckets", [], "fields"), ("buckets.noisy", None, "fields"),
    ("buckets.extra", {}, "fields"), ("buckets.native_clean.count", 1.0, "count"),
    ("buckets.native_clean.mean", math.inf, "mean"), ("buckets.native_clean.mean", -100, "mean"),
    ("buckets.native_clean.m2", 100_000, "m2"),
    ("buckets.mix_clean.m2", 1, "m2"), ("buckets.noisy.m2", -1, "m2"),
    ("buckets.mix_clean.count", 0, "mean"), ("buckets.noisy.m2", 1e300, "m2"),
    ("buckets.noisy.count", True, "count"), ("buckets.noisy.m2", math.nan, "m2"),
    ("buckets.noisy.mean", None, "fields"), ("buckets.noisy.extra", 0, "fields"),
])
def test_invalid_state_rejected_atomically(path, bad, error):
    controller = _controller()
    controller.observe(0.8, 0.3)
    before = controller.state_dict()
    damaged = _partial_window().state_dict()
    *parents, key = path.split(".")
    node = damaged
    for parent in parents:
        node = node[parent]
    if bad is None:
        del node[key]
    else:
        node[key] = bad
    with pytest.raises(ValueError, match=error):
        controller.load_state_dict(damaged)
    assert controller.state_dict() == before
