"""CPU contracts for MOSS training sigma selection and the shared flow step."""

from contextlib import nullcontext
import math
from types import SimpleNamespace

import pytest
import torch

from library.models.moss_image import sigma_schedule
from library.models.moss_image.family import (
    MOSS_TIMESTEP_SAMPLING_MODES,
    resolve_moss_sigma_policy,
    sample_moss_flow,
    sample_moss_sigmas,
    uniform_grid_sigmas,
)
from library.models.moss_image.plugin import MossImagePlugin
from library.training.flow_step import run_family_flow_step


def _generator():
    return torch.Generator(device="cpu").manual_seed(2718)


def test_default_plugin_preserves_original_randint_sequence():
    reference = _generator()
    expected = 1.0 - torch.randint(1000, (64,), generator=reference).float() / 1000
    with torch.random.fork_rng(devices=[]):
        torch.random.set_rng_state(_generator().get_state())
        actual = MossImagePlugin().sample_sigmas(64, 2, 2, SimpleNamespace(), "cpu", context=None)
        assert torch.equal(actual, expected)
        assert torch.equal(torch.random.get_rng_state(), reference.get_state())


@pytest.mark.parametrize("bounds", [{}, {"t_min": 0.2, "t_max": 0.8}, {"t_min": 0.4, "t_max": 0.4}])
def test_uniform_and_identity_shift_preserve_grid_and_rng(bounds):
    reference = _generator()
    expected = uniform_grid_sigmas(256, device="cpu", generator=reference, **bounds)
    for mode in ("uniform", "shift"):
        generator = _generator()
        actual = sample_moss_sigmas(
            256, device="cpu", generator=generator, mode=mode, flow_shift=1.0, **bounds
        )
        assert torch.equal(actual, expected)
        assert torch.equal(generator.get_state(), reference.get_state())

    latents = torch.ones(16, 128, 2, 2)
    generator, reference = _generator(), _generator()
    noise, sigmas, noisy = sample_moss_flow(latents, generator=generator, **bounds)
    assert torch.equal(noise, torch.randn(latents.shape, generator=reference))
    assert torch.equal(sigmas, uniform_grid_sigmas(16, device="cpu", generator=reference, **bounds))
    assert torch.equal(generator.get_state(), reference.get_state())
    sigma = sigmas[:, None, None, None]
    assert torch.equal(noisy, (1 - sigma) * latents + sigma * noise)


def test_shift_is_monotone_in_grid_and_shift_and_matches_scheduler_direction():
    u = uniform_grid_sigmas(8192, device="cpu", generator=_generator())
    order = u.argsort()
    previous = torch.zeros_like(u)
    for shift in (0.25, 1.0, 4.0):
        actual = sample_moss_sigmas(
            len(u), device="cpu", generator=_generator(), mode="shift", flow_shift=shift
        )
        torch.testing.assert_close(actual, shift * u / (1 + (shift - 1) * u))
        assert (actual[order].diff() >= 0).all()
        assert (actual >= previous).all()
        if shift < 1:
            assert actual.mean() < u.mean() - 0.15
        elif shift > 1:
            assert actual.mean() > u.mean() + 0.15
        previous = actual


def test_shift_five_biases_training_and_inference_toward_high_noise():
    from library.models.moss_image.sampling import MOSSImageScheduler

    u = uniform_grid_sigmas(8192, device="cpu", generator=_generator())
    shifted = sample_moss_sigmas(
        len(u), device="cpu", generator=_generator(), mode="shift", flow_shift=5.0
    )
    torch.testing.assert_close(shifted, 5 * u / (1 + 4 * u))
    assert (shifted >= u).all() and shifted.mean() > u.mean()

    # Inference snaps to the training grid and appends a terminal zero.
    baseline = MOSSImageScheduler(shift=1.0)
    scheduler = MOSSImageScheduler(shift=5.0)
    for current in (baseline, scheduler):
        current.set_timesteps(50, device="cpu")
    assert (scheduler.sigmas >= baseline.sigmas).all()
    assert scheduler.sigmas[:-1].mean() > baseline.sigmas[:-1].mean()


@pytest.mark.parametrize("shift", [1e-100, 1e-9, 0.2, 1e100])
def test_shift_preserves_upper_grid_endpoint(shift):
    sigmas = sample_moss_sigmas(
        8192, device="cpu", generator=_generator(), mode="shift", flow_shift=shift
    )
    assert torch.isfinite(sigmas).all() and ((sigmas >= 0) & (sigmas <= 1)).all()
    assert sigmas.max() == 1.0


def test_native_distributions_and_clean_end_target():
    size = 32768

    def sample(mode, share=None):
        sigmas = sample_moss_sigmas(
            size, device="cpu", generator=_generator(), mode=mode, clean_end_share=share
        )
        assert sigmas.shape == (size,) and sigmas.dtype == torch.float32
        assert torch.isfinite(sigmas).all() and ((sigmas >= 0) & (sigmas <= 1)).all()
        return sigmas

    logit = sample("logit_normal")
    native = sample("clean_end")
    mixed = sample("clean_end", 0.45)
    assert torch.equal(logit, sigma_schedule.sample_moss_logit_normal(size, generator=_generator()))
    assert torch.equal(native, sigma_schedule.sample_clean_end_sigmas(size, generator=_generator()))
    assert logit.median().item() == pytest.approx(0.79, abs=0.015)
    native_share = (native <= 0.5).float().mean().item()
    mixed_share = (mixed <= 0.5).float().mean().item()
    assert native_share == pytest.approx(sigma_schedule.native_clean_end_share(), abs=0.01)
    uniform = sigma_schedule.MOSS_SIGMA_UNIFORM
    assert mixed_share == pytest.approx((1 - uniform) * 0.45 + uniform * 0.5, abs=0.01)
    assert mixed_share > native_share + 0.3


@pytest.mark.parametrize("mode", MOSS_TIMESTEP_SAMPLING_MODES)
def test_bounds_scale_after_sampling_and_allow_pinned_endpoints(mode):
    kwargs = dict(device="cpu", mode=mode, flow_shift=3.0 if mode == "shift" else 1.0)
    raw = sample_moss_sigmas(8192, generator=_generator(), **kwargs)
    for low, high in ((None, 0.6), (0.3, None), (0.1, 0.9), (0, 0), (0.4, 0.4), (1, 1)):
        actual = sample_moss_sigmas(8192, generator=_generator(), t_min=low, t_max=high, **kwargs)
        lo, hi = (0 if low is None else low), (1 if high is None else high)
        assert ((actual >= lo) & (actual <= hi)).all()
        torch.testing.assert_close(actual, lo + (hi - lo) * raw)
        if lo == hi:
            assert torch.equal(actual, torch.full_like(actual, lo))
    half = sample_moss_sigmas(8192, generator=_generator(), dtype=torch.float16, **kwargs)
    assert half.dtype == torch.float16 and torch.equal(half, raw.half())


@pytest.mark.parametrize("mode", ["SHIFT", " shift ", " ShIfT "])
def test_config_normalizes_mode_like_moss_preflight(mode):
    args = SimpleNamespace(timestep_sampling=mode, discrete_flow_shift=5.0)
    policy = resolve_moss_sigma_policy(args)
    assert policy["mode"] == "shift" and policy["flow_shift"] == 5.0
    assert args.timestep_sampling == mode


def test_none_means_unset_only_at_the_config_boundary():
    default = resolve_moss_sigma_policy({})
    assert resolve_moss_sigma_policy(SimpleNamespace(timestep_sampling=None)) == default
    assert resolve_moss_sigma_policy({"discrete_flow_shift": None}) == default
    assert resolve_moss_sigma_policy({"timestep_sampling": "SHIFT", "discrete_flow_shift": None}) == {
        **default, "mode": "shift",
    }
    with pytest.raises(ValueError, match="discrete_flow_shift"):
        resolve_moss_sigma_policy({"timestep_sampling": None, "discrete_flow_shift": 5.0})
    with pytest.raises(ValueError, match="timestep_sampling"):
        sample_moss_sigmas(1, device="cpu", mode=None)
    with pytest.raises(ValueError, match="discrete_flow_shift"):
        sample_moss_sigmas(1, device="cpu", mode="shift", flow_shift=None)


@pytest.mark.parametrize("mode", ["", "  ", "sigmoid", "other", 0])
def test_unknown_mode_is_never_defaulted(mode):
    with pytest.raises(ValueError, match="timestep_sampling"):
        resolve_moss_sigma_policy({"timestep_sampling": mode})
    with pytest.raises(ValueError, match="timestep_sampling"):
        sample_moss_sigmas(1, device="cpu", mode=mode)


def test_invalid_size_and_dtype_do_not_consume_rng():
    generator = _generator()
    with pytest.raises(ValueError, match="batch_size"):
        sample_moss_sigmas(0, device="cpu", generator=generator)
    with pytest.raises(ValueError, match="dtype"):
        sample_moss_sigmas(1, device="cpu", generator=generator, dtype=torch.int64)
    assert torch.equal(generator.get_state(), _generator().get_state())


@pytest.mark.parametrize("shift", [0, -1, math.nan, math.inf, -math.inf, True, False, "2", ""])
def test_invalid_shift_rejected_even_without_mode(shift):
    with pytest.raises(ValueError, match="discrete_flow_shift"):
        resolve_moss_sigma_policy(SimpleNamespace(discrete_flow_shift=shift))
    with pytest.raises(ValueError, match="discrete_flow_shift"):
        sample_moss_sigmas(1, device="cpu", mode="shift", flow_shift=shift)


@pytest.mark.parametrize("mode", ["uniform", "logit_normal", "clean_end"])
def test_non_unit_shift_requires_shift_mode(mode):
    args = SimpleNamespace(timestep_sampling=mode, discrete_flow_shift=2.0)
    with pytest.raises(ValueError, match='timestep_sampling="shift"'):
        MossImagePlugin().sample_sigmas(1, 2, 2, args, "cpu", context=None)
    with pytest.raises(ValueError, match="discrete_flow_shift"):
        sample_moss_sigmas(1, device="cpu", mode=mode, flow_shift=2.0)


def test_legacy_shared_args_without_mode_warn_if_shift_would_be_ignored():
    default = resolve_moss_sigma_policy(SimpleNamespace())
    assert default["mode"] == "uniform" and default["flow_shift"] == 1.0
    with pytest.warns(UserWarning, match='timestep_sampling="shift"'):
        assert resolve_moss_sigma_policy(SimpleNamespace(discrete_flow_shift=6.0)) == default


@pytest.mark.parametrize("bounds", [
    (-0.1, None), (None, 1.1), (0.7, 0.2), (math.nan, 1), (0, math.inf), (False, 1),
])
def test_invalid_bounds_rejected_before_sampling(bounds):
    kwargs = dict(t_min=bounds[0], t_max=bounds[1])
    with pytest.raises(ValueError, match="t_min"):
        resolve_moss_sigma_policy(kwargs)
    with pytest.raises(ValueError, match="t_min"):
        sample_moss_sigmas(1, device="cpu", mode="logit_normal", **kwargs)


@pytest.mark.parametrize("share", [-0.1, 1.1, math.nan, math.inf, True, "0.45"])
def test_invalid_clean_end_share(share):
    with pytest.raises(ValueError, match="clean_end_share"):
        resolve_moss_sigma_policy(dict(timestep_sampling="clean_end", clean_end_share=share))
    with pytest.raises(ValueError, match="clean_end_share"):
        sample_moss_sigmas(1, device="cpu", mode="clean_end", clean_end_share=share)


def test_share_is_exclusive_to_clean_end():
    with pytest.raises(ValueError, match="clean_end_share"):
        sample_moss_sigmas(1, device="cpu", clean_end_share=0.45)


@pytest.mark.parametrize("mode", MOSS_TIMESTEP_SAMPLING_MODES)
def test_plugin_and_shared_flow_step_route_policy_to_tiny_moss(mode):
    from library.models.moss_image.dit import MOSSImageTransformer

    shift = 3.0 if mode == "shift" else 1.0
    share = 0.45 if mode == "clean_end" else None
    args = SimpleNamespace(timestep_sampling=mode, discrete_flow_shift=shift,
                           clean_end_share=share, t_min=0.2, t_max=0.8)
    kwargs = dict(mode=mode, flow_shift=shift, clean_end_share=share, t_min=0.2, t_max=0.8)
    plugin = MossImagePlugin()
    with torch.random.fork_rng(devices=[]):
        torch.random.set_rng_state(_generator().get_state())
        actual = plugin.sample_sigmas(32, 2, 2, args, "cpu", context=None)
        expected = sample_moss_sigmas(32, device="cpu", generator=_generator(), **kwargs)
        assert torch.equal(actual, expected)

        dit = MOSSImageTransformer(dim=32, ffn_dim=48, num_heads=1, num_layers=1, text_dim=8, freq_dim=8)
        ctx = SimpleNamespace(args=args, unet=dit, network=None, weight_dtype=torch.float32,
                              accelerator=SimpleNamespace(device="cpu", autocast=nullcontext))
        latents = torch.ones(2, 128, 2, 2)
        conditions = (torch.zeros(2, 3, 8), torch.ones(2, 3, dtype=torch.bool))
        noise, expected, noisy = sample_moss_flow(latents, generator=_generator(), **kwargs)
        torch.random.set_rng_state(_generator().get_state())
        pred, target, times, weights = run_family_flow_step(
            SimpleNamespace(), ctx, plugin, latents, {}, conditions
        )
        assert torch.equal(times, expected)
        assert torch.equal(target, noise - latents)
        assert weights.shape == (2, 1, 1, 1) and weights.eq(1).all()
        torch.testing.assert_close(pred, dit(noisy, expected * 1000, *conditions).sample)
