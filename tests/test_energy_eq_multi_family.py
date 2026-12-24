"""CPU contracts for energy equalization on plain DiT LoRA across all families."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from diffusers import QwenImage21Transformer2DModel, ZImageTransformer2DModel
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from bench.energy_equalization.run_moss_ab import _spectral_whiten_2d
from library.models.krea2_raw.dit import SingleStreamBlock
from library.models.moss_image.dit import MOSSImageTransformer
from library.models.qwen_image_2_1.family import forward_for_loss as qwen_forward
from library.models.qwen_image_2_1.packed_qkv import install_qwen_image_2_1_packed_qkv
from library.ops.packed_linear import pack_frozen_linears
from library.training.bootstrap import TrainingBootstrap
from library.training.compat_matrix import check_training_compat
from networks.attn_fuse import match_fused_spec
from networks.lora_anima import factory
from networks.lora_anima.energy_eq import compute_safe_channel_scales
from networks.lora_modules import LoRAModule


_ATTENTION = ("to_q", "to_k", "to_v", "to_out.0")
_TARGETS = {
    "anima": ["blocks.0.self_attn.qkv_proj", "blocks.0.cross_attn.kv_proj", "blocks.0.mlp.layer2"],
    "krea2_raw": [
        *(f"blocks.0.attn.{name}" for name in ("wq", "wk", "wv", "wo")),
        *(f"blocks.0.mlp.{name}" for name in ("gate", "up", "down")),
    ],
    "moss_image": [f"layers.0.proj.{name}" for name in "qkvo"],
    "qwen_image_2_1": [f"transformer_blocks.0.attn.{name}" for name in _ATTENTION],
    "z_image": [
        f"{container}.0.attention.{name}"
        for container in ("context_refiner", "noise_refiner", "layers")
        for name in _ATTENTION
    ],
}
_TRIPLE = dict(
    channel_scaling_alpha=0.5,
    lora_safe_channel_scaling=True,
    lora_layer_wfrob_power=0.5,
    lora_grad_spectral_beta=0.35,
)


class Block(nn.Module):
    """Anima's two runtime-fused projections, with different input widths."""

    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.qkv_proj = nn.Linear(8, 24, bias=False)
        self.cross_attn = nn.Module()
        self.cross_attn.kv_proj = nn.Linear(6, 16, bias=False)
        self.mlp = nn.Module()
        self.mlp.layer2 = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        return torch.cat((
            self.self_attn.qkv_proj(x), self.cross_attn.kv_proj(x[..., :6]), self.mlp.layer2(x),
        ), dim=-1)


def _model(family):
    torch.manual_seed(137)
    if family == "moss_image":
        model = MOSSImageTransformer(
            dim=32, ffn_dim=48, num_heads=1, num_layers=1, text_dim=8, freq_dim=8,
        )
    elif family == "qwen_image_2_1":
        model = QwenImage21Transformer2DModel(
            num_layers=1, num_attention_heads=1, attention_head_dim=128, context_in_dim=4096, mlp_ratio=1,
        )
    elif family == "z_image":
        model = ZImageTransformer2DModel(
            dim=64, n_layers=1, n_refiner_layers=1, n_heads=2, n_kv_heads=2,
            cap_feat_dim=32, axes_dims=[8, 12, 12], axes_lens=[64, 64, 64],
        )
        # Direct construction leaves pad tokens uninitialized.
        for name, param in model.named_parameters():
            if "pad_token" in name:
                nn.init.zeros_(param)
    else:
        model = nn.Module()
        block = Block() if family == "anima" else SingleStreamBlock(32, 2, 2, kvheads=1)
        model.blocks = nn.ModuleList([block])
    model.requires_grad_(False)
    model.get_submodule(_TARGETS[family][0]).weight.mul_(2.5)
    return model


def _forward(family, model, seed):
    generator = torch.Generator().manual_seed(seed)

    def random(*shape):
        return torch.randn(*shape, generator=generator)

    if family == "anima":
        return model.blocks[0](random(2, 5, 8))
    if family == "krea2_raw":
        return model.blocks[0](random(1, 7, 32), 0.2 * random(1, 1, 192), None)
    if family == "moss_image":
        return model(random(1, 128, 2, 2), 500., random(1, 3, 8)).sample
    if family == "qwen_image_2_1":
        return qwen_forward(
            model, random(1, 64, 2, 2), random(1, 3, 4096),
            torch.ones(1, 3, dtype=torch.bool), torch.tensor([0.5]),
        )
    return model(x=[random(16, 1, 4, 4)], t=torch.tensor([0.5]), cap_feats=[random(4, 32)]).sample[0]


def _build(family, model, *, alpha=2, **options):
    args = SimpleNamespace(model_family=family, network_args=[f"{k}={v}" for k, v in options.items()])
    kwargs = TrainingBootstrap.build_net_kwargs(args)
    network = factory.create_network(1.0, 3, alpha, None, [], model, **kwargs)
    network.prepare_network(args)
    network.apply_to([], model, False, True)
    return network


def _stats(family, model, extra=()):
    stats = {}
    for index, path in enumerate([*_TARGETS[family], *extra]):
        width = model.get_submodule(path).in_features
        magnitude = torch.linspace(0.1, 1.5, width)
        magnitude[0], magnitude[-1] = 1e-8, 10
        stats["lora_unet_" + path.replace(".", "_")] = magnitude.roll(index)
    return stats


def _check_disk_factors(network, saved):
    prefixes = set()
    for lora in network.unet_loras:
        name = lora.lora_name
        spec = match_fused_spec(name)
        if spec:
            stem = name.removesuffix(spec.fused_frag)
            parts = [stem + spec.component_frag(letter) for letter in spec.component_letters]
        else:
            parts = [name]
        prefixes.update(parts)
        down = lora.lora_down.weight * lora.inv_scale
        up = lora.lora_up.weight * (lora.scale * lora.lora_dim / lora.base_alpha)
        for key, rows in zip(parts, up.chunk(len(parts)), strict=True):
            assert saved[key + ".alpha"].item() == lora.base_alpha
            assert torch.equal(saved[key + ".lora_down.weight"], down)
            assert torch.equal(saved[key + ".lora_up.weight"], rows)
        merged_up = torch.cat([saved[key + ".lora_up.weight"] for key in parts])
        delta = (merged_up @ saved[parts[0] + ".lora_down.weight"]) * (lora.base_alpha / lora.lora_dim)
        torch.testing.assert_close(delta, lora.get_weight(), rtol=1e-5, atol=1e-7)
    assert set(saved) == {
        prefix + suffix for prefix in prefixes for suffix in (".alpha", ".lora_down.weight", ".lora_up.weight")
    }


def _check_reload(family, base, path, options, expected):
    for power in (0.0, 0.75):
        resumed = deepcopy(base)
        warm = _build(family, resumed, alpha=4, **{**options, "lora_layer_wfrob_power": power})
        result = warm.load_weights(path)
        assert not result.missing_keys and not result.unexpected_keys
        torch.testing.assert_close(_forward(family, resumed, 18), expected, atol=3e-6, rtol=1e-5)
        for lora in warm.unet_loras:
            assert float(lora.alpha) == pytest.approx(lora.scale * lora.lora_dim)
    for merge in (False, True):
        fresh = deepcopy(base)
        loaded, weights = factory.create_network_from_weights(
            1, path, None, [], fresh, model_family=family, for_inference=True,
        )
        assert loaded.cfg.model_family == family and loaded.is_mergeable()
        assert not hasattr(loaded, "transform_optimizer_gradients")
        assert all(lora.lora_dim == 3 for lora in loaded.unet_loras)
        if merge:
            loaded.merge_to([], fresh, weights)
        else:
            loaded.apply_to([], fresh, False, True)
            loaded.load_state_dict(weights, strict=True)
            loaded.eval()
        torch.testing.assert_close(_forward(family, fresh, 18), expected, atol=3e-6, rtol=1e-5)


@pytest.mark.parametrize("family", _TARGETS)
def test_energy_eq_accumulation_export_warm_start_merge(family, tmp_path):
    model = _model(family)
    base = deepcopy(model)
    stats = _stats(family, model)
    stats_path = tmp_path / "stats.safetensors"
    save_file(stats, stats_path, metadata={"ss_model_family": family})
    options = dict(_TRIPLE, lora_channel_stats_path=stats_path)
    network = _build(family, model, **options)
    assert {lora.original_name for lora in network.unet_loras} == set(_TARGETS[family])
    assert not set(options).intersection(network.cfg.plugin_args)
    norms = torch.stack([lora.org_module_ref[0].weight.norm() for lora in network.unet_loras])
    scales = (norms / torch.quantile(norms, 0.5)).sqrt().clamp(0.25, 4)
    for lora, scale in zip(network.unet_loras, scales, strict=True):
        assert lora.scale == pytest.approx(scale.item() * 2 / 3)
        torch.testing.assert_close(lora.inv_scale, compute_safe_channel_scales(stats[lora.lora_name], 0.5).reciprocal())
        nn.init.normal_(lora.lora_up.weight, std=0.08)

    if family == "qwen_image_2_1":
        unpacked = _forward(family, model, 18)
        assert install_qwen_image_2_1_packed_qkv(model, network.unet_loras) == 1
        torch.testing.assert_close(_forward(family, model, 18), unpacked)
        assert not network.is_mergeable()
        with pytest.raises(RuntimeError, match="packed QKV"):
            network.fuse_weights()

    params = list(network.parameters())
    before = [p.detach().clone() for p in params]
    optimizer = torch.optim.SGD(params, lr=0.1)
    for seed in (11, 12):
        (_forward(family, model, seed).square().mean() / 2).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in params)
    reference = [_spectral_whiten_2d(p.grad, 0.35) for p in params]
    assert any(not torch.equal(p.grad, ref) for p, ref in zip(params, reference, strict=True))
    network.transform_optimizer_gradients()
    for param, ref in zip(params, reference, strict=True):
        torch.testing.assert_close(param.grad, ref)
    optimizer.step()
    assert any(not torch.equal(p, old) for p, old in zip(params, before, strict=True))

    expected = _forward(family, model, 18).detach()
    assert not torch.allclose(expected, _forward(family, base, 18))
    path = str(tmp_path / "adapter.safetensors")
    network.save_weights(path, torch.float32, {})
    with safe_open(path, framework="pt") as handle:
        metadata = handle.metadata() or {}
        assert metadata.get("ss_model_family") == (None if family == "anima" else family)
    _check_disk_factors(network, load_file(path))
    assert torch.equal(_forward(family, model, 18), expected)
    _check_reload(family, base, path, options, expected)


@pytest.mark.parametrize("names,family", [
    (["layers.0.proj." + key for key in "qkv"], "moss_image"),
    (["blocks.0.attn." + key for key in ("wq", "wk", "wv", "gate")], "krea2_raw"),
    (["blocks.0.mlp.gate", "blocks.0.mlp.up"], "krea2_raw"),
    (["layers.0.attention." + key for key in _ATTENTION[:3]], "z_image"),
])
def test_packed_base_preserves_independent_lora_deltas(names, family, tmp_path):
    model = _model(family)
    path = tmp_path / "stats.safetensors"
    save_file(_stats(family, model), path)
    network = _build(family, model, **_TRIPLE, lora_channel_stats_path=path)
    for lora in network.unet_loras:
        nn.init.normal_(lora.lora_up.weight)
    layers = [model.get_submodule(name) for name in names]
    packed = pack_frozen_linears(layers, freeze=False)
    x = torch.randn(2, 7, layers[0].in_features)
    for output, layer in zip(packed(x), layers, strict=True):
        torch.testing.assert_close(output, layer(x))


def test_moss_up_gate_override_stays_one_disk_projection(tmp_path):
    model = _model("moss_image")
    base = deepcopy(model)
    up_gate = "layers.0.proj.ffn_up_gate"
    stats_path = tmp_path / "moss_channel_rms.safetensors"
    save_file(_stats("moss_image", model, [up_gate]), stats_path)
    options = dict(_TRIPLE, lora_channel_stats_path=stats_path, include_patterns=[r"layers\.0\.proj\.ffn_up_gate"])
    network = _build("moss_image", model, **options)
    assert len(network.unet_loras) == 5
    lora = next(module for module in network.unet_loras if module.original_name == up_gate)
    nn.init.normal_(lora.lora_up.weight)
    path = str(tmp_path / "adapter.safetensors")
    network.save_weights(path, torch.float32, {})
    saved = load_file(path)
    _check_disk_factors(network, saved)
    up = saved[lora.lora_name + ".lora_up.weight"]
    down = saved[lora.lora_name + ".lora_down.weight"]
    for rows, reference in zip(up.chunk(2), lora.get_weight().chunk(2), strict=True):
        torch.testing.assert_close((rows @ down) * (2 / 3), reference, atol=1e-6, rtol=1e-5)
    _check_reload("moss_image", base, path, options, _forward("moss_image", model, 18))


@pytest.mark.parametrize("family", _TARGETS)
def test_disabled_is_bitwise_plain(family, tmp_path, monkeypatch):
    monkeypatch.setattr(factory, "_CHANNEL_STATS_PATH", tmp_path / "missing")
    model = _model(family)
    reference = deepcopy(model)
    torch.manual_seed(123)
    network = _build(family, model, lora_safe_channel_scaling=False, lora_layer_wfrob_power=0, lora_grad_spectral_beta=0)
    assert not hasattr(network, "transform_optimizer_gradients")
    torch.manual_seed(123)
    plain = []
    for lora in network.unet_loras:
        original = reference.get_submodule(lora.original_name)
        baseline = LoRAModule(lora.lora_name, original, lora_dim=3, alpha=2)
        assert not hasattr(lora, "inv_scale")
        assert torch.equal(lora.lora_down.weight, baseline.lora_down.weight)
        assert torch.equal(lora.lora_up.weight, baseline.lora_up.weight)
        baseline.apply_to()
        plain.append(baseline)
    for lora, baseline in zip(network.unet_loras, plain, strict=True):
        nn.init.normal_(lora.lora_up.weight, std=0.1)
        baseline.lora_up.weight.data.copy_(lora.lora_up.weight)
    output = _forward(family, model, 73)
    expected = _forward(family, reference, 73)
    assert torch.equal(output, expected)
    output.square().mean().backward()
    expected.square().mean().backward()
    for lora, baseline in zip(network.unet_loras, plain, strict=True):
        for p, q in zip(lora.parameters(), baseline.parameters(), strict=True):
            assert torch.equal(p.grad, q.grad)


@pytest.mark.parametrize("family", _TARGETS)
def test_family_stamp_is_enforced_before_loading(family, tmp_path):
    model = _model(family)
    network = _build(family, model, lora_layer_wfrob_power=0.5)
    path = str(tmp_path / "family.safetensors")
    network.save_weights(path, torch.float32, {})
    other = "anima" if family != "anima" else "moss_image"
    target = _model(other)
    with pytest.raises(ValueError, match="cross-family"):
        factory.create_network_from_weights(1, path, None, [], target, model_family=other, for_inference=True)
    recipient = _build(other, target, lora_grad_spectral_beta=0.35)
    before = deepcopy(recipient.state_dict())
    with pytest.raises(ValueError, match="cross-family"):
        recipient.load_weights(path)
    for key, value in recipient.state_dict().items():
        assert torch.equal(value, before[key])


@pytest.mark.parametrize("family", _TARGETS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_dense_half_weights_are_reduced_in_float32(family, dtype):
    model = _model(family).to(dtype)
    network = _build(family, model, lora_layer_wfrob_power=1.0)
    norms = torch.stack([lora.org_module_ref[0].weight.float().norm() for lora in network.unet_loras])
    expected = (norms / torch.quantile(norms, 0.5)).clamp(0.25, 4.0)
    actual = torch.stack([lora.alpha / 2 for lora in network.unet_loras])
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("family", _TARGETS)
def test_training_guards(family):
    model = _model(family)
    network = _build(family, model, lora_grad_spectral_beta=0.35)
    for key in ("pipeline_parallel", "network_train_text_encoder_only"):
        with pytest.raises(ValueError, match="non-pipeline DiT training"):
            network.prepare_network(SimpleNamespace(**{key: True}))
        config = dict(model_family=family, network_args=["lora_grad_spectral_beta=0.35"], **{key: True})
        assert "lora_energy_eq_contract" in {issue.code for issue in check_training_compat(config).errors}
    with pytest.raises(ValueError, match="DiT training"):
        network.apply_to([], model, True, False)
    with pytest.raises(ValueError, match="dim_from_weights"):
        factory.create_network_from_weights(
            1, None, None, [], model, weights_sd={}, model_family=family, lora_layer_wfrob_power=0.5,
        )
    with pytest.raises(ValueError, match="dim_from_weights"):
        network.prepare_network(SimpleNamespace(dim_from_weights=True))


@pytest.mark.parametrize("options", [
    {"use_lokr": True}, {"use_loha": True}, {"use_ortho": True}, {"dora_wd": True},
    {"use_moe_style": "shared_A"}, {"use_moe_style": "independent_A"}, {"use_timestep_mask": True},
    {"add_reft": True}, {"train_llm_adapter": True}, {"num_registers": 2},
])
def test_non_plain_variants_fail_before_injection(options):
    model = _model("krea2_raw")
    with pytest.raises(ValueError, match="plain DiT LoRA"):
        _build("krea2_raw", model, lora_grad_spectral_beta=0.35, **options)
    assert "forward" not in vars(model.blocks[0].attn.wq)
    config = dict(model_family="krea2_raw", lora_safe_channel_scaling=True, **options)
    result = check_training_compat(config, unverified_policy="allow")
    assert "lora_energy_eq_contract" in {issue.code for issue in result.errors}


@pytest.mark.parametrize("variant", ["lokr", "loha"])
def test_qwen_plugin_exceptions_do_not_extend_to_energy_eq(variant):
    with pytest.raises(ValueError, match="plain DiT LoRA"):
        _build("qwen_image_2_1", _model("qwen_image_2_1"), lora_safe_channel_scaling=True, **{f"use_{variant}": True})


def test_no_family_fallback_or_empty_target_set():
    with pytest.raises(ValueError, match="model_family"):
        factory.create_network(1, 3, 2, None, [], _model("anima"), model_family="typo", lora_safe_channel_scaling=True)
    with pytest.raises(ValueError, match="target containers"):
        factory.create_network(1, 3, 2, None, [], _model("anima"), model_family="moss_image", lora_safe_channel_scaling=True)
    with pytest.raises(ValueError, match="DiT Linear projections"):
        _build("moss_image", _model("moss_image"), lora_safe_channel_scaling=True, exclude_patterns=[".*"])


def test_unequal_attention_split_fails_before_export():
    model = _model("anima")
    model.blocks[0].self_attn.qkv_proj = nn.Linear(8, 20, bias=False)
    with pytest.raises(ValueError, match="Cannot split .*qkv_proj"):
        _build("anima", model, lora_layer_wfrob_power=0.5)


def test_preflight_recognizes_self_contained_nf4_header(tmp_path):
    path = tmp_path / "base.safetensors"
    save_file({"dummy": torch.zeros(1)}, path, metadata={"krea2_nf4_format": "krea2_raw_nf4"})
    config = {
        "model_family": "krea2_raw", "base_compute": "bf16",
        "pretrained_model_name_or_path": str(path), "network_args": ["lora_layer_wfrob_power=0.5"],
    }
    assert "lora_energy_eq_contract" in {issue.code for issue in check_training_compat(config).errors}


@pytest.mark.parametrize("mode", ["nf4", "w8a8_jetfire", "fp8", "w8a8_mxfp8", "w8a16_convrot"])
def test_wfrob_refuses_quantization_before_post_apply_packing(mode):
    family = "krea2_raw"
    args = SimpleNamespace(model_family=family, base_compute=mode, network_args=["lora_layer_wfrob_power=0.5"])
    result = check_training_compat(args, unverified_policy="allow")
    assert "lora_energy_eq_contract" in {issue.code for issue in result.errors}
    network = _build(family, _model(family), lora_layer_wfrob_power=0.5)
    with pytest.raises(ValueError, match="dense Linear"):
        network.prepare_network(args)


@pytest.mark.parametrize("marker", ["_qtip_family", "_mixed_nf4_family"])
def test_wfrob_refuses_mixed_checkpoint_even_with_dense_attention(marker):
    model = _model("z_image")
    setattr(model, marker, "z_image")
    with pytest.raises(ValueError, match="dense Linear"):
        _build("z_image", model, lora_layer_wfrob_power=0.5)


def test_wfrob_rejects_real_cpu_nf4_without_consuming_packed_weights():
    from library.models.krea2_raw.quantize import quantize_dit_to_nf4

    model = _model("krea2_raw").bfloat16()
    quantize_dit_to_nf4(model, torch.device("cpu"))
    packed = model.blocks[0].attn.wq.weight
    assert packed.dtype == torch.uint8
    before = packed.detach().clone()
    with pytest.raises(ValueError, match="dense Linear.*attn_wq"):
        _build("krea2_raw", model, lora_layer_wfrob_power=0.5, down_init="weight_svd")
    assert torch.equal(packed, before)


class _PackedTarget(nn.Module):
    _is_lora_linear_target = True
    in_features = out_features = 32

    @property
    def weight(self):
        raise AssertionError("attempted to read packed storage")


@pytest.mark.parametrize("kind", ["packed", "missing", "meta", "sparse", "bytes", "fp8", "shape", "jetfire"])
def test_unreadable_weight_fails_closed(kind):
    model = _model("moss_image")
    projection = model.layers[0].proj["v"]
    weight = projection.weight
    if kind == "packed":
        model.layers[0].proj["v"] = _PackedTarget()
    elif kind == "jetfire":
        projection._jetfire_base_forward = projection.forward
    elif kind == "missing":
        projection.weight = None
    else:
        invalid = {
            "meta": lambda: weight.to("meta"),
            "sparse": weight.to_sparse,
            "bytes": weight.byte,
            "fp8": lambda: weight.to(torch.float8_e4m3fn),
            "shape": lambda: weight.flatten(),
        }
        projection.weight = nn.Parameter(invalid[kind](), requires_grad=False)
    with pytest.raises(ValueError, match="dense Linear.*layers_0_proj_v"):
        _build("moss_image", model, lora_layer_wfrob_power=0.5)
    assert "forward" not in vars(model.layers[0].proj["q"])


@pytest.mark.parametrize("family", ["krea2_raw", "moss_image", "z_image", "qwen_image_2_1"])
def test_non_anima_needs_matching_complete_calibration(family, tmp_path):
    model = _model(family)
    with pytest.raises(ValueError, match="lora_channel_stats_path"):
        _build(family, model, **_TRIPLE)
    path = tmp_path / "stats.safetensors"
    stats = _stats(family, model)
    options = dict(_TRIPLE, lora_channel_stats_path=path)
    save_file(stats, path, metadata={"ss_model_family": "anima"})
    with pytest.raises(ValueError, match="cross-family"):
        _build(family, model, **options)
    key = next(iter(stats))
    del stats[key]
    save_file(stats, path)
    with pytest.raises(ValueError, match=f"Missing channel statistics for {key}"):
        _build(family, model, **options)
    save_file({**stats, key: torch.ones(1)}, path)
    with pytest.raises(ValueError, match=f"shape for {key}"):
        _build(family, model, **options)


def test_moss_rms_and_mean_abs_are_distinct_magnitudes(tmp_path):
    model = _model("moss_image")
    samples = torch.arange(1, 33).float()
    values = torch.stack([samples, torch.ones_like(samples), samples.flip(0)])
    rms = values.square().mean(0).sqrt()
    mean_abs = values.abs().mean(0)
    path = tmp_path / "moss_channel_rms.safetensors"
    save_file({key: rms.clone() for key in _stats("moss_image", model)}, path)
    args = SimpleNamespace(model_family="moss_image", network_args=[], lora_channel_stats_path=str(path), **_TRIPLE)
    assert not check_training_compat(args).errors
    kwargs = TrainingBootstrap.build_net_kwargs(args)
    network = factory.create_network(1, 3, 2, None, [], model, **kwargs)
    inverse = network.unet_loras[0].inv_scale
    torch.testing.assert_close(inverse, rms.rsqrt() / rms.rsqrt().square().mean().sqrt())
    assert not torch.allclose(inverse, compute_safe_channel_scales(mean_abs, 0.5).reciprocal())
    args.network_args = ["lora_grad_spectral_beta=0", "lora_layer_wfrob_power=0", "lora_safe_channel_scaling=false"]
    assert "moss_image_channel_scaling_alpha" in {issue.code for issue in check_training_compat(args).errors}


@pytest.mark.parametrize("family", _TARGETS)
def test_alpha_alone_preserves_legacy_preflight_and_absorption(family, tmp_path, monkeypatch):
    model = _model(family)
    stats = _stats(family, model)
    path = tmp_path / "stats.safetensors"
    save_file(stats, path)
    monkeypatch.setattr(factory, "_CHANNEL_STATS_PATH", path)
    config = dict(model_family=family, network_args=["channel_scaling_alpha=0.5"])
    errors = {issue.code for issue in check_training_compat(config).errors}
    assert errors == ({"moss_image_channel_scaling_alpha"} if family == "moss_image" else set())
    torch.manual_seed(7)
    reference = _build(family, deepcopy(model))
    torch.manual_seed(7)
    legacy = _build(family, model, channel_scaling_alpha=0.5)
    assert not hasattr(legacy, "transform_optimizer_gradients")
    assert legacy.cfg.energy_eq == reference.cfg.energy_eq
    for lora, baseline in zip(legacy.unet_loras, reference.unet_loras, strict=True):
        values = stats[lora.lora_name].clamp_min(1e-6).pow(0.5)
        scale = values / values.mean()
        scale = scale / scale.mean()
        assert torch.equal(lora.inv_scale, scale.reciprocal())
        assert torch.equal(lora.lora_down.weight, baseline.lora_down.weight * scale)
