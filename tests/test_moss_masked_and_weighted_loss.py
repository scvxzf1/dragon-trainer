"""CPU contracts for MOSS 4D losses, including the current plugin and admission limits."""

import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from library.models.moss_image.dit import MOSSImageTransformer
from library.models.moss_image.family import compute_noise_pred_and_target
from library.runtime.noise import FlowMatchEulerDiscreteScheduler
from library.training.batch_step import process_batch_inner
from library.training.compat_matrix import check_training_compat
from library.training.contexts import RuntimeState
from library.training.flow_step import (
    compute_flow_loss_weighting,
    loss_weighting,
)
from library.training.losses import (
    LOSS_REGISTRY,
    LossContext,
    _conditional_loss,
    build_loss_composer,
    get_huber_threshold_if_needed,
)
from library.training.mask_loss import apply_mask, reduce_masked_loss

SHAPE = (2, 128, 3, 4)
NORMALIZATIONS = ("none", "foreground_mean")
SCHEMES = ("none", "sigma_sqrt", "cosmap", "min_snr", "p2")
WEIGHT_PARAMS = {"min_snr_gamma": 3.0, "p2_gamma": 1.25, "p2_k": 0.75}


def _args(**overrides):
    values = {
        "model_family": "moss_image",
        "masked_loss": True,
        "mask_loss_normalize": "none",
        "foreground_loss_weight": 1.0,
        "weighting_scheme": "none",
        "loss_type": "l2",
        "huber_schedule": "exponential",
        "huber_c": 0.25,
        "huber_scale": 1.5,
    }
    return SimpleNamespace(**(values | overrides))


def _context(args, mask=None):
    # Distinct samples and nonzero residuals on both sides of zero.
    pred = torch.linspace(-2, 2, math.prod(SHAPE)).reshape(SHAPE).requires_grad_()
    sigmas = torch.tensor([0.125, 0.75])
    return LossContext(
        args=args,
        batch={"alpha_masks": mask},
        model_pred=pred,
        target=0.5 * pred.detach().flip(0),
        timesteps=sigmas,
        weighting=loss_weighting(sigmas, pred, args),
        huber_c=get_huber_threshold_if_needed(args, sigmas, None),
        loss_weights=torch.tensor([0.5, 1.5]),
        network=None,
    )


def _loss_and_grad(ctx):
    loss = build_loss_composer(ctx.args, ctx.network).compose(ctx)
    assert loss.shape == () and torch.isfinite(loss)
    (grad,) = torch.autograd.grad(loss, ctx.model_pred)
    assert grad.shape == SHAPE and torch.isfinite(grad).all()
    return loss.detach(), grad


@pytest.mark.parametrize("normalize", NORMALIZATIONS)
@pytest.mark.parametrize("channel_axis", [False, True])
def test_full_and_empty_masks_against_unmasked_loss(normalize, channel_axis):
    args = _args(mask_loss_normalize=normalize)
    mask = torch.ones(2, 1, 3, 4) if channel_axis else torch.ones(2, 3, 4)
    # A supplied alpha mask activates reduction even with masked_loss=False.
    baseline = _loss_and_grad(_context(_args(masked_loss=False)))
    full = _loss_and_grad(_context(args, mask))
    empty = _loss_and_grad(_context(args, torch.zeros_like(mask)))
    for ref, actual, zero in zip(baseline, full, empty, strict=True):
        assert torch.equal(actual, ref)
        assert torch.equal(
            zero, ref if normalize == "foreground_mean" else torch.zeros_like(ref)
        )


def _spatial_mask(kind):
    if kind == "half":
        return (
            torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]])
            .float()[:, None, :]
            .expand(-1, 3, -1)
        )
    mask = torch.rand(2, 3, 4, generator=torch.Generator().manual_seed(73))
    mask[:, 0, 0] = 0
    mask[:, 0, 1] = 1
    return (mask > 0.5).float() if kind == "binary" else mask


@pytest.mark.parametrize("kind", ["half", "binary", "soft"])
@pytest.mark.parametrize("normalize", NORMALIZATIONS)
@pytest.mark.parametrize("foreground_weight", [0.0, 0.625, 2.0])
def test_spatial_loss_and_gradient(kind, normalize, foreground_weight):
    mask = _spatial_mask(kind)
    args = _args(
        mask_loss_normalize=normalize, foreground_loss_weight=foreground_weight
    )
    ctx = _context(args, mask[:, None])
    error = ctx.model_pred.detach() - ctx.target
    # Build the reference per spatial site, averaging the 128 channels separately.
    spatial = mask / mask[0].numel()
    if normalize == "foreground_mean":
        spatial = foreground_weight * mask / mask.sum((1, 2), keepdim=True)
    expected = (error.square().mean(1) * spatial).sum((1, 2)) * ctx.loss_weights
    derivative = 2 * error * spatial[:, None] / error.shape[1]
    derivative *= ctx.loss_weights[:, None, None, None] / error.shape[0]

    per_sample = LOSS_REGISTRY["flow_match"](ctx)
    assert per_sample.shape == (2,)
    torch.testing.assert_close(per_sample, expected)
    loss, grad = _loss_and_grad(ctx)
    torch.testing.assert_close(loss, expected.mean())
    torch.testing.assert_close(grad, derivative, atol=0, rtol=2e-6)
    assert grad.masked_select(mask[:, None] == 0).count_nonzero() == 0


def test_mask_presence_and_empty_fallback_are_per_sample():
    mask = _spatial_mask("soft")
    mask[0].zero_()
    args = _args(mask_loss_normalize="foreground_mean", foreground_loss_weight=0.0)
    baseline = _loss_and_grad(_context(_args(masked_loss=False)))
    missing = _loss_and_grad(_context(args))
    for actual, ref in zip(missing, baseline, strict=True):
        assert torch.equal(actual, ref)
    # An empty sample keeps its full gradient even when the nonempty one is muted.
    enabled = _loss_and_grad(_context(args, mask))
    args.masked_loss = False
    automatic = _loss_and_grad(_context(args, mask))
    assert torch.equal(enabled[1][0], baseline[1][0])
    assert enabled[1][1].count_nonzero() == 0
    for actual, ref in zip(automatic, enabled, strict=True):
        assert torch.equal(actual, ref)


@pytest.mark.parametrize("channel_axis", [False, True])
@pytest.mark.parametrize("pixel_resolution", [False, True])
def test_apply_and_reduce_mask_preserve_batch_and_area(channel_axis, pixel_resolution):
    # The 2x2 tiles cover all five possible binary area fractions.
    counts = torch.arange(24).reshape(2, 3, 4) % 5
    area = counts.float() / 4
    if pixel_resolution:
        tiles = (torch.arange(4) < counts[..., None]).float().reshape(2, 3, 4, 2, 2)
        mask = tiles.transpose(2, 3).reshape(2, 6, 8)
    else:
        mask = area
    batch = {"alpha_masks": mask[:, None] if channel_axis else mask}
    values = torch.arange(math.prod(SHAPE)).float().reshape(SHAPE).requires_grad_()
    actual = apply_mask(values, batch)
    assert actual.shape == SHAPE
    assert torch.equal(actual, values * area[:, None])
    reduced = reduce_masked_loss(values, batch)
    assert torch.equal(reduced, actual.mean((1, 2, 3)))
    reduced.sum().backward()
    expected = area[:, None].expand_as(values) / values[0].numel()
    torch.testing.assert_close(values.grad, expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize("frames", [1, 3])
def test_5d_loss_keeps_legacy_spatial_broadcast_and_reduction(frames):
    mask = _spatial_mask("soft")
    shape = (2, 16, frames, 3, 4)
    values = torch.linspace(0, 2, math.prod(shape)).reshape(shape).requires_grad_()
    legacy = mask[:, None, None].expand_as(values)
    expected = values * legacy
    dims = (1, 2, 3, 4)
    for alpha in (mask, mask[:, None]):
        batch = {"alpha_masks": alpha}
        assert torch.equal(apply_mask(values, batch), expected)
        assert torch.equal(reduce_masked_loss(values, batch), expected.mean(dims))
        reduced = reduce_masked_loss(values, batch, normalize="foreground_mean")
        area = legacy.sum(dims)
        assert torch.equal(reduced, expected.sum(dims) / area)
        (grad,) = torch.autograd.grad(reduced.sum(), values)
        torch.testing.assert_close(grad, legacy / area[:, None, None, None, None])


@pytest.mark.parametrize("shape", [(3, 4), (2, 3, 3, 4), SHAPE])
def test_reject_invalid_alpha_shape(shape):
    for operation in (apply_mask, reduce_masked_loss):
        with pytest.raises(ValueError, match="alpha_masks must have shape"):
            operation(torch.ones(SHAPE), {"alpha_masks": torch.ones(shape)})


@pytest.mark.parametrize("mask_batch,loss_batch", [(1, 2), (2, 1), (3, 2)])
def test_reject_alpha_batch_mismatch_before_broadcast(mask_batch, loss_batch):
    batch = {"alpha_masks": torch.ones(mask_batch, 1, 3, 4)}
    values = torch.ones(loss_batch, *SHAPE[1:])
    message = f"alpha_masks batch size {mask_batch} must match loss batch size {loss_batch}"
    for operation in (apply_mask, reduce_masked_loss):
        with pytest.raises(ValueError, match=message):
            operation(values, batch)


def _expected_weights(scheme, sigmas):
    """Independent FP64 reference with the non-default parameters in WEIGHT_PARAMS."""
    s = sigmas.double()
    if scheme == "none":
        return torch.ones_like(s)
    if scheme == "sigma_sqrt":
        return 1 / s.square().clamp_min(0.01)
    if scheme == "cosmap":
        return 2 / (math.pi * (s.square() + (1 - s).square()))
    snr = (1 / s.clamp(1e-6, 1 - 1e-6) - 1).square()
    if scheme == "min_snr":
        return (3 / snr).clamp_max(1)
    assert scheme == "p2"
    return (0.75 + snr) ** -1.25


@pytest.mark.parametrize("scheme", SCHEMES)
def test_weighting_schemes_match_formula_and_propagate_gradients(scheme):
    sigmas = torch.tensor([0.0, 1e-8, 0.05, 0.2, 0.5, 0.8, 1.0], requires_grad=True)
    actual = compute_flow_loss_weighting(scheme, sigmas, **WEIGHT_PARAMS)
    latents = torch.empty(len(sigmas), *SHAPE[1:])
    broadcast = loss_weighting(
        sigmas, latents, _args(weighting_scheme=scheme, **WEIGHT_PARAMS)
    )
    assert broadcast.shape == (len(sigmas), 1, 1, 1)
    assert broadcast.dtype == torch.float32 and broadcast.device == latents.device
    assert torch.equal(broadcast.flatten(), actual)
    expected = _expected_weights(scheme, sigmas)
    torch.testing.assert_close(actual, expected.float(), rtol=2e-6, atol=0)
    assert torch.isfinite(actual).all()
    if scheme == "sigma_sqrt":
        assert actual.max() <= 100
    if scheme == "none":
        assert not actual.requires_grad
    else:
        (grad,) = torch.autograd.grad(broadcast.sum(), sigmas)
        (reference,) = torch.autograd.grad(expected.sum(), sigmas)
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad, reference, rtol=2e-6, atol=2e-6)


def test_zero_gamma_has_different_effects_on_min_snr_and_p2():
    # The current MOSS gate rejects nonzero gamma values for both schemes.
    sigmas = torch.tensor([0.0, 0.25, 1.0])
    snr = compute_flow_loss_weighting("min_snr", sigmas, min_snr_gamma=0.0)
    p2 = compute_flow_loss_weighting("p2", sigmas, p2_gamma=0.0)
    assert torch.equal(snr, torch.zeros_like(sigmas))
    assert torch.equal(p2, torch.ones_like(sigmas))


def _pointwise_reference(error, args, sigmas):
    """Loss and analytic derivative w.r.t. prediction, before weighting or reduction."""
    if args.loss_type == "l2":
        return error.square(), 2 * error
    c = args.huber_c * args.huber_scale
    if args.huber_schedule == "exponential":
        c = args.huber_scale * args.huber_c ** sigmas.double()[:, None, None, None]
    radius = (error.square() + c**2).sqrt()
    scale = 2 * c if args.loss_type == "huber" else 2
    # Rationalize sqrt(error^2 + c^2) - c to avoid cancellation.
    return scale * error.square() / (radius + c), scale * error / radius


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("loss_type", ["l2", "huber", "smooth_l1"])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_shared_loss_and_gradient_match_formula(loss_type, scheme, masked):
    args = _args(
        loss_type=loss_type,
        weighting_scheme=scheme,
        masked_loss=masked,
        mask_loss_normalize="foreground_mean",
        foreground_loss_weight=0.625,
        **WEIGHT_PARAMS,
    )
    mask = _spatial_mask("soft")[:, None] if masked else None
    ctx = _context(args, mask)
    error = ctx.model_pred.detach().double() - ctx.target.double()
    element, derivative = _pointwise_reference(error, args, ctx.timesteps)
    pointwise = _conditional_loss(
        ctx.model_pred, ctx.target, loss_type, "none", ctx.huber_c
    )
    assert pointwise.shape == SHAPE
    torch.testing.assert_close(pointwise, element.float(), rtol=2e-6, atol=2e-7)

    weights = _expected_weights(scheme, ctx.timesteps) * ctx.loss_weights
    factor = weights[:, None, None, None] / error[0].numel()
    if masked:
        area = mask.double().mean((2, 3), keepdim=True)
        factor = factor * args.foreground_loss_weight * mask / area
    expected = (element * factor).sum((1, 2, 3))
    torch.testing.assert_close(
        LOSS_REGISTRY["flow_match"](ctx), expected.float(), atol=0, rtol=2e-6
    )
    loss, grad = _loss_and_grad(ctx)
    torch.testing.assert_close(loss, expected.mean().float(), atol=0, rtol=2e-6)
    expected_grad = derivative * factor / error.shape[0]
    torch.testing.assert_close(grad, expected_grad.float(), atol=0, rtol=2e-6)


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({"masked_loss": True}, "moss_image_masked_loss"),
        ({"weighting_scheme": "sigma_sqrt"}, "moss_image_weighting_scheme"),
        ({"weighting_scheme": "cosmap"}, "moss_image_weighting_scheme"),
        (
            {"weighting_scheme": "min_snr", "min_snr_gamma": 3},
            "moss_image_weighting_scheme",
        ),
        ({"weighting_scheme": "p2", "p2_gamma": 1}, "moss_image_weighting_scheme"),
        (
            {"loss_type": "huber", "huber_schedule": "constant"},
            "moss_image_loss_type",
        ),
        (
            {"loss_type": "smooth_l1", "huber_schedule": "constant"},
            "moss_image_loss_type",
        ),
    ],
)
def test_moss_compatibility_gate_admits_unlocked_loss_modes(override, expected):
    del expected
    result = check_training_compat({"model_family": "moss_image", **override})
    assert result.ok, result.errors


def test_default_moss_loss_is_admitted():
    assert check_training_compat(
        {
            "model_family": "moss_image",
            "masked_loss": False,
            "loss_type": "l2",
            "weighting_scheme": "none",
        }
    ).ok


@pytest.mark.parametrize("loss_type", ["huber", "smooth_l1"])
def test_default_snr_schedule_is_a_separate_flow_scheduler_blocker(loss_type):
    result = check_training_compat(
        {"model_family": "moss_image", "loss_type": loss_type}
    )
    assert "loss_type_huber_schedule_unsupported" in {
        issue.code for issue in result.errors
    }
    args = _args(loss_type=loss_type, huber_schedule="snr")
    with pytest.raises(NotImplementedError, match="snr"):
        get_huber_threshold_if_needed(
            args, torch.tensor([0.25]), FlowMatchEulerDiscreteScheduler()
        )


@pytest.fixture
def moss_batch():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(41)
        model = MOSSImageTransformer(
            dim=32, ffn_dim=48, num_heads=1, num_layers=1, text_dim=8, freq_dim=8
        )
        ctx = SimpleNamespace(
            args=_args(t_min=0.25, t_max=0.25),
            unet=model,
            accelerator=SimpleNamespace(
                device=torch.device("cpu"), autocast=nullcontext
            ),
            weight_dtype=torch.float32,
            network=None,
            noise_scheduler=FlowMatchEulerDiscreteScheduler(),
            vae=None,
            vae_dtype=torch.float32,
            text_encoders=[],
            text_encoding_strategy=None,
            tokenize_strategy=None,
            train_text_encoder=False,
        )
        batch = {
            "latents": torch.randn(SHAPE),
            "text_encoder_outputs_list": [
                torch.randn(2, 3, 8),
                torch.tensor([[True, True, False], [True, True, True]]),
            ],
            "alpha_masks": _spatial_mask("half")[:, None],
            "loss_weights": torch.tensor([0.5, 1.5]),
        }
        trainer = SimpleNamespace(
            _adapters=[], _state=RuntimeState(), shift_scale_latents=lambda _args, x: x
        )
        yield trainer, ctx, batch


@pytest.mark.parametrize("scheme", SCHEMES[1:])
def test_moss_plugin_returns_shared_loss_weights(moss_batch, scheme):
    """Verify MOSS plugin delegates loss weighting to the shared flow helper."""
    trainer, ctx, batch = moss_batch
    ctx.args.weighting_scheme = scheme
    latents = batch["latents"]
    pred, target, sigmas, weights = compute_noise_pred_and_target(
        trainer, ctx, latents, batch, batch["text_encoder_outputs_list"]
    )
    assert pred.shape == target.shape == SHAPE
    assert torch.equal(sigmas, torch.full((2,), 0.25))
    torch.testing.assert_close(weights, loss_weighting(sigmas, latents, ctx.args))


@pytest.mark.parametrize("scheme", SCHEMES[1:])
def test_explicit_shared_weighting_backpropagates_through_moss(moss_batch, scheme):
    """Supply weights explicitly here, independent of the plugin's current default."""
    trainer, ctx, batch = moss_batch
    ctx.args.weighting_scheme = scheme
    pred, target, sigmas, _ = compute_noise_pred_and_target(
        trainer, ctx, batch["latents"], batch, batch["text_encoder_outputs_list"]
    )
    pred.retain_grad()
    weights = loss_weighting(sigmas, batch["latents"], ctx.args)
    loss_ctx = LossContext(
        args=ctx.args,
        batch=batch,
        model_pred=pred,
        target=target,
        timesteps=sigmas,
        weighting=weights,
        huber_c=None,
        loss_weights=batch["loss_weights"],
        network=None,
    )
    loss = build_loss_composer(ctx.args, None).compose(loss_ctx)
    loss.backward()
    scale = weights * batch["alpha_masks"] * batch["loss_weights"][:, None, None, None]
    error = pred.detach() - target
    torch.testing.assert_close(loss, (error.square() * scale).mean())
    torch.testing.assert_close(
        pred.grad, 2 * error * scale / pred.numel(), atol=0, rtol=2e-6
    )
    grad = ctx.unet.video_embedder.weight.grad
    assert torch.isfinite(grad).all() and grad.count_nonzero() > 0


@pytest.mark.parametrize(
    ("loss_type", "schedule"),
    [
        ("l2", "snr"),
        ("huber", "constant"),
        ("huber", "exponential"),
        ("smooth_l1", "constant"),
        ("smooth_l1", "exponential"),
    ],
)
def test_moss_4d_forward_flow_loss_backward(moss_batch, loss_type, schedule):
    """Exercise the production batch step, family plugin, DiT and composer below preflight."""
    trainer, ctx, batch = moss_batch
    ctx.args.loss_type = loss_type
    ctx.args.huber_schedule = schedule
    latents = batch["latents"]
    # Replay just the first flow draw without advancing the production RNG.
    with torch.random.fork_rng(devices=[]):
        noise = torch.randn_like(latents)
    sigmas = torch.full((2,), 0.25)
    predictions = []

    def capture(_module, _inputs, kwargs, output):
        torch.testing.assert_close(kwargs["timestep"], 1000 * sigmas)
        torch.testing.assert_close(
            kwargs["hidden_states"], 0.75 * latents + 0.25 * noise
        )
        output.sample.retain_grad()
        predictions.append(output.sample)

    with ctx.unet.register_forward_hook(capture, with_kwargs=True):
        loss = process_batch_inner(trainer, ctx, batch)
    (prediction,) = predictions
    assert prediction.shape == SHAPE
    assert loss.ndim == 0 and torch.isfinite(loss)
    error = prediction.detach().double() - (noise - latents).double()
    element, derivative = _pointwise_reference(error, ctx.args, sigmas)
    scale = batch["alpha_masks"] * batch["loss_weights"][:, None, None, None]
    torch.testing.assert_close(
        loss, (element * scale).mean().float(), atol=0, rtol=2e-6
    )
    loss.backward()
    expected_grad = derivative * scale / prediction.numel()
    torch.testing.assert_close(
        prediction.grad, expected_grad.float(), atol=0, rtol=2e-6
    )
    for parameter in ctx.unet.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert ctx.unet.video_embedder.weight.grad.count_nonzero() > 0
    assert ctx.unet.final_linear_video.weight.grad.count_nonzero() > 0
