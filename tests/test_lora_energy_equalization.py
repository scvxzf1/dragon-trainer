"""CPU contracts for Anima LoRA energy equalization."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from bench.energy_equalization.run_moss_ab import _spectral_whiten_2d
from library.training.bootstrap import TrainingBootstrap
from networks.lora_anima import factory
from networks.lora_anima.energy_eq import (
    apply_spectral_grad_whitening,
    compute_safe_channel_scales,
    compute_weight_frob_layer_scales,
)
from networks.lora_modules import LoRAModule


def _rms(x):
    return x.square().mean().sqrt().item()


def test_dead_gelu_channels_and_super_channel():
    stats = torch.full((8192,), 0.096)
    stats[:128] = 3.11e-7
    stats[-1] = 9.6
    old = stats.clamp_min(1e-6).sqrt()
    old_inv = old.mean() / old
    inv = compute_safe_channel_scales(stats, 0.5).reciprocal()
    assert old_inv.max() > 300 and _rms(old_inv) > 38
    assert inv.max() < 2
    assert _rms(inv) == pytest.approx(1)
    assert inv[-1] / inv[-2] == pytest.approx(0.1)


def test_vendored_block_3_scales_and_legacy_parity():
    key = "lora_unet_blocks_3_mlp_layer2"
    values = load_file(factory._CHANNEL_STATS_PATH)[key]
    legacy = factory._load_channel_scales({"channel_scaling_alpha": "0.5"})[key]
    expected = values.float().clamp_min(1e-6).pow(0.5)
    assert torch.equal(legacy, expected / expected.mean())
    inv = legacy.reciprocal()
    assert inv.max() == pytest.approx(305.76, abs=0.01)
    assert _rms(inv) == pytest.approx(38.62, abs=0.01)
    safe = factory._load_channel_scales(
        {"channel_scaling_alpha": "0.5", "lora_safe_channel_scaling": "true"}
    )
    inv = safe[key].reciprocal()
    assert inv.max() == pytest.approx(1.58473, abs=1e-5)
    assert all(_rms(s.reciprocal()) == pytest.approx(1) for s in safe.values())


@pytest.mark.parametrize("stats", [
    [0, 0, 0, 0],
    [0, 0, 0, 1],
    [1e-38, 1e-37, 1e-30],
    [0, 0, 0, 1e-30, 1e30],
])
def test_degenerate_channels(stats):
    values = torch.tensor(stats)
    scales = compute_safe_channel_scales(values, 0.5)
    assert torch.isfinite(scales.half()).all() and (scales > 0).all()
    assert _rms(scales.reciprocal()) == pytest.approx(1)
    assert torch.equal(compute_safe_channel_scales(values, 0), torch.ones_like(scales))


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -1.0])
def test_invalid_inputs_fail_loudly(invalid):
    for compute in (compute_safe_channel_scales, compute_weight_frob_layer_scales):
        with pytest.raises(ValueError, match="finite and non-negative"):
            compute(torch.tensor([1.0, invalid]), 0.5)
        with pytest.raises(ValueError, match="finite and non-negative"):
            compute(torch.ones(2), invalid)
    with pytest.raises(ValueError, match="channel_scaling_alpha"):
        factory._load_channel_scales({"channel_scaling_alpha": invalid})
    with pytest.raises(ValueError, match="lora_grad_spectral_beta"):
        apply_spectral_grad_whitening(torch.ones(2, 2), invalid)


def test_weight_norm_midpoint_median_bounds_and_monotonicity():
    norms = torch.tensor([0.0, 1, 3, 5, 9, 1e30])
    scales = compute_weight_frob_layer_scales(norms, 0.5)
    torch.testing.assert_close(scales, (norms / 4).sqrt().clamp(0.25, 4))
    assert (scales.diff() >= 0).all()
    assert torch.equal(compute_weight_frob_layer_scales(norms, 0), torch.ones_like(norms))
    assert torch.equal(compute_weight_frob_layer_scales(torch.zeros(3), 1), torch.ones(3))
    sparse = compute_weight_frob_layer_scales(torch.tensor([0, 0, 1]), 1)
    assert torch.equal(sparse, torch.tensor([0.25, 0.25, 1.0]))


@pytest.mark.parametrize("small", [0.0, 1e-6])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_whitening_lifts_singular_values_without_mutation(small, dtype):
    grad = torch.tensor([[2, 0, 0], [0, small, 0]], dtype=dtype)
    original = grad.clone()
    assert apply_spectral_grad_whitening(grad, 0) is grad
    result = apply_spectral_grad_whitening(grad, 0.35)
    assert torch.equal(grad, original)
    assert result.dtype == dtype and torch.isfinite(result).all()
    assert torch.linalg.cond(result.float()) < 5
    assert torch.linalg.cond(result.float()) < torch.linalg.cond(grad.float())
    torch.testing.assert_close(result, _spectral_whiten_2d(grad.float(), 0.35).to(dtype))


def test_zero_and_overflow_gradients():
    grad = torch.zeros(4, 2)
    assert torch.equal(apply_spectral_grad_whitening(grad, 0.35), grad)
    grad[0, 0] = float("inf")
    assert torch.equal(apply_spectral_grad_whitening(grad, 0.35), grad)
    with pytest.raises(ValueError, match="lora_grad_spectral_beta"):
        apply_spectral_grad_whitening(grad, 1.1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.qkv_proj = nn.Linear(8, 24, bias=False)
        self.mlp = nn.Module()
        self.mlp.layer2 = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        return self.self_attn.qkv_proj(x)[..., :8] + self.mlp.layer2(x)


def _model():
    torch.manual_seed(37)
    model = nn.Module()
    model.blocks = nn.ModuleList([Block()])
    model.requires_grad_(False)
    model.blocks[0].mlp.layer2.weight.mul_(4)
    return model


def _build(model, model_family="anima", **kwargs):
    args = SimpleNamespace(
        model_family=model_family, network_args=[f"{k}={v}" for k, v in kwargs.items()]
    )
    net_kwargs = TrainingBootstrap.build_net_kwargs(args)
    network = factory.create_network(1.0, 2, 2, None, [], model, **net_kwargs)
    network.prepare_network(args)
    network.apply_to([], model)
    return network


def test_default_is_bitwise_plain_lora(monkeypatch, tmp_path):
    monkeypatch.setattr(factory, "_CHANNEL_STATS_PATH", tmp_path / "missing")
    assert factory._load_channel_scales({"channel_scaling_alpha": 0}) is None
    model = _model()
    network = _build(model)
    assert not hasattr(network, "transform_optimizer_gradients")
    reference = _model()
    block = reference.blocks[0]
    plain = [
        LoRAModule("qkv", block.self_attn.qkv_proj, lora_dim=2, alpha=2),
        LoRAModule("mlp", block.mlp.layer2, lora_dim=2, alpha=2),
    ]
    for lora, baseline in zip(network.unet_loras, plain, strict=True):
        baseline.apply_to()
        assert not hasattr(lora, "inv_scale")
        assert torch.equal(lora.lora_down.weight, baseline.lora_down.weight)
        assert torch.equal(lora.lora_up.weight, baseline.lora_up.weight)
        nn.init.normal_(lora.lora_up.weight)
        baseline.lora_up.weight.data.copy_(lora.lora_up.weight)
    x = torch.randn(3, 8, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    out = model.blocks[0](x)
    expected = block(y)
    assert torch.equal(out, expected)
    out.sum().backward()
    expected.sum().backward()
    assert torch.equal(x.grad, y.grad)
    for lora, baseline in zip(network.unet_loras, plain, strict=True):
        for p, q in zip(lora.parameters(), baseline.parameters(), strict=True):
            assert torch.equal(p.grad, q.grad)


@pytest.fixture
def calibration(tmp_path, monkeypatch):
    path = tmp_path / "stats.safetensors"
    stats = torch.tensor([3.11e-7, 1, 1, 1, 1, 1, 1, 100])
    save_file({
        "lora_unet_blocks_0_self_attn_qkv_proj": stats,
        "lora_unet_blocks_0_mlp_layer2": stats.clone(),
    }, str(path))
    monkeypatch.setattr(factory, "_CHANNEL_STATS_PATH", path)
    return stats


def test_safe_channel_only_keeps_kaiming_down(calibration):
    model = _model()
    safe = _build(model, channel_scaling_alpha=0.5, lora_safe_channel_scaling=True)
    plain = _build(_model())
    assert not hasattr(safe, "transform_optimizer_gradients")
    for lora, baseline in zip(safe.unet_loras, plain.unet_loras, strict=True):
        assert torch.equal(lora.lora_down.weight, baseline.lora_down.weight)
        assert _rms(lora.inv_scale) == pytest.approx(1)
        assert lora.scale == baseline.scale


@pytest.mark.parametrize("extension", ["safetensors", "pt"])
def test_triple_save_reload_resume_and_merge(calibration, tmp_path, extension):
    model = _model()
    options = dict(channel_scaling_alpha=0.5, lora_layer_wfrob_power=0.5, lora_grad_spectral_beta=0.35)
    network = _build(model, **options)
    assert network.is_mergeable()
    assert not set(options).intersection(network.cfg.plugin_args)
    norms = torch.stack([lora.org_module_ref[0].weight.norm() for lora in network.unet_loras])
    expected_scales = (norms / norms.mean()).sqrt()
    for lora, scale in zip(network.unet_loras, expected_scales, strict=True):
        assert lora.scale == pytest.approx(scale.item())
        assert lora.alpha.item() == pytest.approx(2 * scale.item())
        assert _rms(lora.inv_scale) == pytest.approx(1)
        torch.testing.assert_close(lora.inv_scale, compute_safe_channel_scales(calibration, 0.5).reciprocal())
        nn.init.normal_(lora.lora_up.weight, std=0.1)
    x = torch.randn(4, 8)
    expected = model.blocks[0](x)
    path = str(tmp_path / f"adapter.{extension}")
    network.save_weights(path, torch.float32, {})
    saved = load_file(path) if extension == "safetensors" else torch.load(path, weights_only=True)
    assert not any(key.endswith(".inv_scale") for key in saved)
    assert saved["lora_unet_blocks_0_self_attn_q_proj.alpha"].item() == 2
    torch.testing.assert_close(model.blocks[0](x), expected, atol=0, rtol=0)
    for args in (options, {}):
        resumed = _model()
        train = _build(resumed, **args)
        result = train.load_weights(path)
        assert not result.missing_keys and not result.unexpected_keys
        torch.testing.assert_close(resumed.blocks[0](x), expected)
    for merge in (True, False):
        fresh = _model()
        loaded, weights = factory.create_network_from_weights(1, path, None, [], fresh, for_inference=True)
        assert not hasattr(loaded, "transform_optimizer_gradients")
        if merge:
            loaded.merge_to([], fresh, weights)
        else:
            loaded.apply_to([], fresh)
            loaded.load_state_dict(weights)
            loaded.eval()
        torch.testing.assert_close(fresh.blocks[0](x), expected)


@pytest.mark.parametrize("kwargs", [
    {"model_family": "moss_image"}, {"model_family": "krea2_raw"},
    {"model_family": "qwen_image_2_1"}, {"model_family": "z_image"},
    {"use_ortho": True}, {"use_timestep_mask": True},
    {"lora_safe_channel_scaling": "typo"},
])
def test_unsupported_configurations_are_refused(kwargs):
    with pytest.raises(ValueError, match="plain Anima LoRA|lora_safe_channel_scaling"):
        _build(_model(), lora_grad_spectral_beta=0.35, **kwargs)


def test_training_entry_guards():
    network = _build(_model(), lora_grad_spectral_beta=0.35)
    with pytest.raises(ValueError, match="non-pipeline DiT training"):
        network.prepare_network(SimpleNamespace(pipeline_parallel=True))
    with pytest.raises(ValueError, match="dim_from_weights"):
        factory.create_network_from_weights(
            1, None, None, [], _model(), weights_sd={}, lora_grad_spectral_beta=0.35
        )


def test_whiten_accumulated_gradient_once_before_clipping():
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState
    from library.training.loop import _run_step

    model = _model()
    network = _build(model, lora_grad_spectral_beta=0.35)
    for lora in network.unet_loras:
        nn.init.normal_(lora.lora_up.weight)
    batches = [torch.randn(6, 8), torch.randn(6, 8)]
    params = list(network.parameters())
    before = [p.detach().clone() for p in params]
    for batch in batches:
        (model.blocks[0](batch).square().mean() / 2).backward()
    for param in params:
        param.grad = _spectral_whiten_2d(param.grad, 0.35)
    assert torch.nn.utils.clip_grad_norm_(params, 0.1) > 0.1
    expected = [p.detach() - 0.2 * p.grad for p in params]
    network.zero_grad(set_to_none=True)
    trainer = SimpleNamespace(
        _cudagraph_mark_step=False,
        _state=SimpleNamespace(personalization_observer={}),
        on_step_start=lambda *args, **kwargs: None,
        process_batch=lambda ctx, batch, is_train: model.blocks[0](batch).square().mean(),
        run_after_backward=lambda ctx: None,
    )
    AcceleratorState._reset_state(reset_partial_state=True)
    try:
        accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
        optimizer = torch.optim.SGD(params, lr=0.2)
        state = SimpleNamespace(
            args=SimpleNamespace(max_grad_norm=0.1, max_train_steps=1),
            accelerator=accelerator, network=network, training_model=network,
            optimizer=accelerator.prepare(optimizer),
            lr_scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1),
            text_encoder=None, unet=model, train_ctx=None, global_step=0,
            on_step_start_for_network=lambda *args: None, profile_started=False, is_tracking=False,
        )
        _run_step(trainer, state, batches[0])
        for p, original in zip(params, before, strict=True):
            assert torch.equal(p, original)
        _run_step(trainer, state, batches[1])
        for p, reference in zip(params, expected, strict=True):
            torch.testing.assert_close(p, reference)
    finally:
        AcceleratorState._reset_state(reset_partial_state=True)
