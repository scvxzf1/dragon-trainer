from __future__ import annotations

import argparse
import os
import subprocess
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from library.models.family_registry import MODEL_FAMILY_REGISTRY
from library.quantization import (
    JetfireApplySummary,
    JetfireTritonLinear,
    apply_jetfire_to_training_model,
    pack_reference_to_triton,
    quantize_block_int8_2d,
)
from library.runtime.convrot.checks import convrot_mode_from_base_compute, normalize_base_compute
from library.training.bootstrap import TrainingBootstrap
from library.training.cli_args import add_dit_training_arguments
from library.training.compat_matrix import check_training_compat
from networks.lora_anima.factory import create_network
from networks.lora_modules.lora import LoRAModule


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Linear(64, 64, dtype=torch.bfloat16)
        self.mlp = nn.ModuleDict({
            "fc1": nn.Linear(64, 64, bias=False, dtype=torch.bfloat16),
            "fc2": nn.Linear(64, 64, bias=False, dtype=torch.bfloat16),
        })

    def forward(self, hidden):
        hidden = hidden + self.attn(hidden)
        return hidden + self.mlp["fc2"](F.silu(self.mlp["fc1"](hidden)))


class ToyDiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)

    def forward(self, hidden):
        for block in self.blocks:
            hidden = block(hidden)
        return self.head(hidden)


def _attach(model, **kwargs):
    network = create_network(
        1.0, 8, 8, None, [], model,
        model_family="anima", exclude_patterns=[r"blocks\.\d+\.mlp\.fc2"], **kwargs,
    )
    network.apply_to([], model, apply_text_encoder=False)
    return network


def _assert_adapter_roundtrip(network, restored, checkpoint):
    network.save_weights(str(checkpoint), torch.float32, {"ss_model_family": "anima"})
    expected_keys = {
        f"{lora.lora_name}.{suffix}"
        for lora in network.unet_loras
        for suffix in ("alpha", "lora_down.weight", "lora_up.weight")
    }
    with safe_open(checkpoint, framework="pt") as adapter:
        assert set(adapter.keys()) == expected_keys
        assert adapter.metadata()["ss_model_family"] == "anima"
    info = restored.load_weights(str(checkpoint))
    assert not info.missing_keys and not info.unexpected_keys
    torch.testing.assert_close(restored.state_dict(), network.state_dict(), rtol=0, atol=0)


def test_jetfire_wiring_exports_are_lazy():
    script = """
import sys
import library.quantization as quant
assert {'JetfireApplySummary', 'apply_jetfire_to_training_model'} <= set(quant.__all__)
assert not {'torch', 'triton', 'library.quantization.jetfire_wiring'} & sys.modules.keys()
assert callable(quant.apply_jetfire_to_training_model)
assert 'triton' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_cli_defaults_and_opt_in():
    parser = argparse.ArgumentParser()
    add_dit_training_arguments(parser)
    defaults = parser.parse_args([])
    assert defaults.base_compute == "bf16"
    assert (defaults.jetfire_mode, defaults.jetfire_scope, defaults.jetfire_backward_scale) == (
        "bidirectional_int8", "main_blocks", "fp32",
    )
    args = parser.parse_args([
        "--base_compute", "w8a8_jetfire", "--jetfire_mode", "forward_int8_backward_bf16",
        "--jetfire_scope", "mlp", "--jetfire_backward_scale", "e8m0",
    ])
    assert (args.base_compute, args.jetfire_mode, args.jetfire_scope, args.jetfire_backward_scale) == (
        "w8a8_jetfire", "forward_int8_backward_bf16", "mlp", "e8m0",
    )
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args(["--jetfire_scope", "attention"])
    assert normalize_base_compute(" Jetfire ") == "w8a8_jetfire"
    assert convrot_mode_from_base_compute(args.base_compute) is None


@pytest.mark.parametrize("alias", ["blockint8", "block_int8", "jetfire"])
def test_block_int8_cli_and_strict_toml(tmp_path, monkeypatch, alias):
    from library.config import schema
    from library.config.io import read_config_from_file
    from library.training.cli_args import setup_parser

    parser = setup_parser()
    monkeypatch.setattr(schema, "CONFIG_SCHEMA", {})
    monkeypatch.setattr(schema, "ALIAS_MAP", {})
    schema.populate_schema(parser)
    assert schema.get_schema()["base_compute"].type == "str"
    assert parser.parse_args(["--base_compute", alias]).base_compute == "w8a8_jetfire"
    assert normalize_base_compute(alias) == "w8a8_jetfire"
    path = tmp_path / "block-int8.toml"
    path.write_text(f'base_compute = "{alias}"\n', encoding="utf-8")
    argv = ["--config_file", str(path), "--config-strict", "--no-config-snapshot"]
    loaded = read_config_from_file(parser.parse_args(argv), parser, argv=argv)
    assert loaded.base_compute == "w8a8_jetfire"
    argv += ["--base_compute", "bf16"]
    assert read_config_from_file(parser.parse_args(argv), parser, argv=argv).base_compute == "bf16"


@pytest.mark.parametrize("family", list(MODEL_FAMILY_REGISTRY))
@pytest.mark.parametrize("compute", ["w8a8_jetfire", "jetfire"])
def test_jetfire_compat_allows_eager_swap_and_warns_for_compile(family, compute):
    supported = {name for name, spec in MODEL_FAMILY_REGISTRY.items()
                 if "w8a8_jetfire" in spec.quantization.runtime_base_compute}
    assert supported == {"anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image"}
    config = {"model_family": family, "base_compute": compute}
    result = check_training_compat(config, cuda_available=False)
    assert result.ok and not result.warnings
    swapped = dict(config, blocks_to_swap=2, gradient_checkpointing=True)
    eager = check_training_compat(swapped, unverified_policy="strict", cuda_available=False)
    assert eager.ok and not eager.warnings
    result = check_training_compat(
        dict(swapped, torch_compile=True),
        unverified_policy="strict", device_capability=(7, 5),
    )
    expected_errors = {f"{family}_torch_compile"} if family in {"z_image", "moss_image"} else set()
    assert {issue.code for issue in result.errors} == expected_errors
    assert not result.relaxed
    assert "jetfire_torch_compile" in {warning.code for warning in result.warnings}


@pytest.mark.parametrize("transfer", ["int8", "int8_linear", "i8"])
@pytest.mark.parametrize("policy", ["strict", "warn", "allow"])
def test_jetfire_int8_swap_mutex(transfer, policy):
    config = {"base_compute": "jetfire", "blocks_to_swap": 2, "block_swap_transfer_dtype": transfer}
    result = check_training_compat(config, unverified_policy=policy)
    assert [issue.code for issue in result.errors] == ["jetfire_block_swap_int8_mutex"]


@pytest.mark.parametrize("key", ["jetfire_mode", "jetfire_scope", "jetfire_backward_scale"])
def test_preflight_refuses_invalid_jetfire_values(key):
    result = check_training_compat({"base_compute": "w8a8_jetfire", key: "invalid"}, unverified_policy="allow")
    assert [issue.code for issue in result.errors] == [f"invalid_{key}"]


@pytest.mark.parametrize("options, match", [
    ({"mode": "int8"}, "mode"),
    ({"scope": "attention"}, "scope"),
    ({"scale_format": "fp16"}, "scale_format"),
    ({"backward_scale_format": "fp16"}, "backward_scale_format"),
])
def test_wiring_validates_options(options, match):
    with pytest.raises(ValueError, match=match):
        apply_jetfire_to_training_model(nn.Module(), nn.Module(), **options)


def test_rejects_real_dora_before_replacing_frozen_linears():
    model = ToyDiT().requires_grad_(False)
    network = _attach(model, dora_wd=True)
    with pytest.raises(ValueError, match="DoRA"):
        apply_jetfire_to_training_model(model, network)
    assert isinstance(model.blocks[0].mlp["fc2"], nn.Linear)
    assert not hasattr(model.blocks[0].attn, "_jetfire_codes")


def test_rejects_compiled_model():
    model = ToyDiT().requires_grad_(False)
    model._anima_blocks_compiled = True
    with pytest.raises(RuntimeError, match="Jetfire.*compiled"):
        apply_jetfire_to_training_model(model, nn.Module())
    assert isinstance(model.blocks[0].attn, nn.Linear)


@pytest.mark.parametrize("disabled", [False, True])
def test_callable_compile_marker_distinguishes_disabled_forward(disabled):
    model = ToyDiT().requires_grad_(False)

    def wrapped_forward(hidden):
        return hidden

    wrapped_forward._torchdynamo_orig_callable = model.blocks[0].forward
    wrapped_forward._torchdynamo_disable = disabled
    model.blocks[0]._forward = wrapped_forward
    if disabled:
        assert apply_jetfire_to_training_model(model, nn.Module()).module_replaced == 6
    else:
        with pytest.raises(RuntimeError, match="found compiled forward"):
            apply_jetfire_to_training_model(model, nn.Module())


@pytest.mark.parametrize("scope, expected", [
    ("main_blocks", {"blocks.0.mlp.up", "blocks.0.attn.gate", "blocks.0.fc1"}),
    ("mlp", {"blocks.0.mlp.up", "blocks.0.fc1"}),
    ("all", {"blocks.0.mlp.up", "blocks.0.attn.gate", "blocks.0.fc1",
             "blocks.0.norm_proj", "blocks.0.time_embed",
             "blocks.0.adaln_up_mlp", "blocks.0.img_mod", "final_head"}),
])
def test_scope_respects_frozen_dense_targets(scope, expected):
    model = nn.ModuleDict({
        "blocks": nn.ModuleList([nn.ModuleDict({
            "mlp": nn.ModuleDict({"up": nn.Linear(32, 64)}),
            "attn": nn.ModuleDict({"gate": nn.Linear(32, 32)}),
            "fc1": nn.Linear(32, 32),
            "norm_proj": nn.Linear(32, 32),
            "time_embed": nn.Linear(32, 32),
            "adaln_up_mlp": nn.Linear(32, 32),
            "img_mod": nn.Linear(32, 32),
            "small": nn.Linear(32, 16),
            "trainable_weight": nn.Linear(32, 32),
            "trainable_bias": nn.Linear(32, 32),
            "empty": nn.Linear(32, 32, device="meta"),
            "no_weight": nn.Linear(32, 32),
        })]),
        "final_head": nn.Linear(32, 32),
    }).requires_grad_(False)
    block = model["blocks"][0]
    block["trainable_weight"].weight.requires_grad_(True)
    block["trainable_bias"].bias.requires_grad_(True)
    block["no_weight"].weight = None
    summary = apply_jetfire_to_training_model(model, nn.Module(), scope=scope)
    actual = {name for name, module in model.named_modules() if isinstance(module, JetfireTritonLinear)}
    assert actual == expected
    assert summary.module_replaced == len(expected) and summary.skipped == 13 - len(expected)


def test_shared_linear_is_packed_once_and_keeps_adapter_chain():
    linear = nn.Linear(32, 32, dtype=torch.bfloat16).requires_grad_(False)
    model = nn.ModuleDict({"first": linear, "second": linear})
    first, second = [LoRAModule(name, linear, lora_dim=4, alpha=4) for name in model]
    first.apply_to()
    second.apply_to()
    network = nn.Module()
    network.unet_loras = nn.ModuleList([first, second])
    summary = apply_jetfire_to_training_model(model, network, scope="all")
    assert summary.lora_patched == 2 and summary.module_replaced == summary.skipped == 0
    assert summary.freed_base_bytes == 32 * 32 * 2 and summary.packed_bytes == 32 * 32 + 1
    assert model["first"] is model["second"] is linear
    assert linear.forward == second.forward and second.org_forward == first.forward


def test_cpu_wiring_with_real_lora_and_bf16_checkpoint_roundtrip(tmp_path):
    model = ToyDiT().requires_grad_(False)
    native = deepcopy(model)
    network = _attach(model)
    with torch.no_grad():
        for lora in network.unet_loras:
            lora.lora_up.weight.fill_(0.03125)
    inputs = torch.randn(16, 64, generator=torch.Generator().manual_seed(7), dtype=torch.bfloat16)
    expected_output = model(inputs).detach()
    base = model.blocks[0].attn
    bias = base.bias
    expected = pack_reference_to_triton(quantize_block_int8_2d(base.weight, scale_format="fp32"))

    summary = apply_jetfire_to_training_model(model, network, scale_format="fp32", pack_device="cpu")
    assert summary == JetfireApplySummary(
        4, 2, 1, 6 * 64 * 64 * 2, 6 * (64 * 64 + 4 * 4),
        "bidirectional_int8", "main_blocks", "fp32", "fp32",
    )
    assert all(lora.org_module_ref[0].weight.untyped_storage().size() == 0 for lora in network.unet_loras)
    assert base.weight.is_meta and base.weight.shape == (64, 64) and base.bias is bias
    torch.testing.assert_close(base._jetfire_codes, expected.codes, rtol=0, atol=0)
    assert "_jetfire_codes" not in base.state_dict() and "_jetfire_scale_bits" not in base.state_dict()

    model.to("cpu", dtype=torch.float16)
    model.to("cpu", dtype=torch.float32)
    assert base.bias.dtype == torch.float32 and base._jetfire_scale_bits.dtype == torch.int32
    torch.testing.assert_close(base._jetfire_scale_bits, expected.scales.view(torch.int32), rtol=0, atol=0)
    assert base.weight.untyped_storage().size() == 0 and model.blocks[0].mlp["fc2"].scale_bits.dtype == torch.int32

    restored = _attach(native)
    _assert_adapter_roundtrip(network, restored, tmp_path / "adapter.safetensors")
    torch.testing.assert_close(native(inputs), expected_output, rtol=0, atol=0)


def test_bootstrap_default_remains_noop():
    model = ToyDiT()
    network = _attach(model)
    weight = model.blocks[0].attn.weight
    assert not TrainingBootstrap.maybe_apply_jetfire_base(SimpleNamespace(base_compute="bf16"), network, unet=model)
    assert model.blocks[0].attn.weight is weight and weight.requires_grad


def test_bootstrap_rejects_unsupported_family_loudly(monkeypatch):
    from library.models import family_registry

    spec = MODEL_FAMILY_REGISTRY["anima"]
    fake_quant = SimpleNamespace(runtime_base_compute=frozenset({"bf16"}))
    fake_spec = SimpleNamespace(name="fake_no_jetfire", quantization=fake_quant)
    monkeypatch.setattr(family_registry, "get_model_family_spec", lambda _name: fake_spec)
    with pytest.raises(ValueError, match="w8a8_jetfire is not supported"):
        TrainingBootstrap.maybe_apply_jetfire_base(
            SimpleNamespace(base_compute="w8a8_jetfire", model_family="anima"),
            nn.Module(),
            unet=ToyDiT(),
        )


@pytest.mark.parametrize("family", list(MODEL_FAMILY_REGISTRY))
def test_bootstrap_applies_jetfire_on_cpu(caplog, family):
    model = ToyDiT()
    network = _attach(model)
    args = SimpleNamespace(base_compute="jetfire", model_family=family, jetfire_scope="mlp",
                           jetfire_mode="forward_int8_backward_bf16", jetfire_backward_scale="e8m0")
    assert not TrainingBootstrap.maybe_apply_convrot_base(args, network, unet=model)
    assert args.base_compute == "w8a8_jetfire"
    with caplog.at_level("INFO", logger="library.training.bootstrap"):
        assert TrainingBootstrap.maybe_apply_jetfire_base(args, network, unet=model)
    replacement = model.blocks[0].mlp["fc2"]
    assert isinstance(replacement, JetfireTritonLinear)
    assert replacement.mode == args.jetfire_mode and replacement.backward_scale_format == args.jetfire_backward_scale
    assert model.blocks[0].mlp["fc1"].weight.is_meta and not model.blocks[0].attn.weight.is_meta
    assert not model.blocks[0].attn.weight.requires_grad
    assert all(parameter.requires_grad for parameter in network.parameters())
    assert "[jetfire]" in caplog.text and "lora_patched=2 module_replaced=2" in caplog.text
    assert "stochastic_rounding=False fused_nonlinear=False fused_modules=0 fused_producers=0 fused_write_fp=0" in caplog.text


def test_apply_jetfire_fused_nonlinear_summary_and_log(caplog):
    from library.anima.models import GPT2FeedForward

    def build_model():
        return nn.ModuleDict({"blocks": nn.ModuleList([GPT2FeedForward(32, 64)])}).requires_grad_(False)

    disabled_summary = apply_jetfire_to_training_model(build_model(), nn.Module(), pack_device="cpu")
    assert (
        disabled_summary.fused_nonlinear_modules,
        disabled_summary.fused_nonlinear_producers,
        disabled_summary.fused_nonlinear_write_fp,
    ) == (0, 0, 0)

    fused_model = build_model()
    args = SimpleNamespace(
        base_compute="w8a8_jetfire", model_family="anima",
        jetfire_stochastic_rounding=True, jetfire_fused_nonlinear=True,
    )
    with caplog.at_level("INFO", logger="library.training.bootstrap"):
        assert TrainingBootstrap.maybe_apply_jetfire_base(args, nn.Module(), unet=fused_model)
    assert "stochastic_rounding=True fused_nonlinear=True fused_modules=1 fused_producers=1 fused_write_fp=0" in caplog.text


def test_bootstrap_create_and_apply_warm_started_network_on_cpu(tmp_path):
    source = _attach(ToyDiT())
    with torch.no_grad():
        source.unet_loras[0].lora_up.weight.fill_(0.125)
    checkpoint = str(tmp_path / "warm_start.safetensors")
    source.save_weights(checkpoint, torch.float32, {"ss_model_family": "anima"})
    args = SimpleNamespace(
        model_family="anima", base_compute="w8a8_jetfire", mixed_precision="bf16",
        network_module="networks.lora_anima", network_args=[r"exclude_patterns=blocks\.\d+\.mlp\.fc2"],
        network_dim=8, network_alpha=8, network_dropout=None, network_weights=checkpoint,
        base_weights=None, dim_from_weights=False, scale_weight_norms=False,
        network_train_text_encoder_only=False, gradient_checkpointing=False, torch_compile=False,
    )
    trainer = SimpleNamespace(post_process_network=lambda *_: None, is_train_text_encoder=lambda _: False)
    accelerator = SimpleNamespace(device=torch.device("cpu"), print=print)
    model = ToyDiT()

    result = TrainingBootstrap().create_and_apply_network(
        trainer, args, accelerator, None, [], model, [], torch.bfloat16,
    )
    torch.testing.assert_close(result.network.state_dict(), source.state_dict(), rtol=0, atol=0)
    assert model.blocks[0].attn.weight.untyped_storage().size() == 0
    assert isinstance(model.blocks[0].mlp["fc2"], JetfireTritonLinear)


@pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available(),
    reason="CUDA required",
)
def test_cuda_bootstrap_trains_real_lora_five_steps_and_roundtrips(tmp_path):
    torch.random.default_generator.manual_seed(19)
    model = ToyDiT()
    native = deepcopy(model).requires_grad_(False)
    network = _attach(model)
    args = SimpleNamespace(base_compute="w8a8_jetfire", model_family="anima")
    device = torch.device("cuda")
    assert TrainingBootstrap.maybe_apply_jetfire_base(
        args, network, unet=model, accelerator=SimpleNamespace(device=device),
    )
    model.to(device)
    network.to(device)
    buffers = {name: tensor for name, tensor in model.named_buffers() if name.split(".")[-1] in {
        "_jetfire_codes", "_jetfire_scale_bits", "codes", "scale_bits",
    }}
    assert len(buffers) == 12
    frozen = {name: tensor.view(torch.uint8).clone() for name, tensor in buffers.items()}
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.01)
    inputs = torch.randn(64, 64, device=device, dtype=torch.bfloat16)
    target = inputs.float() * 0.25

    losses = []
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(inputs).float(), target)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    losses = torch.stack(losses)
    assert torch.isfinite(losses).all() and losses[-1] < losses[0]
    grads = torch.cat([parameter.grad.flatten() for parameter in network.parameters()])
    assert torch.isfinite(grads).all() and grads.ne(0).any()
    assert all(tensor.grad is None for tensor in buffers.values())
    assert torch.stack([
        dict(model.named_buffers())[name].view(torch.uint8).eq(snapshot).all()
        for name, snapshot in frozen.items()
    ]).all()

    native.to(device)
    restored = _attach(native).to(device)
    _assert_adapter_roundtrip(network, restored, tmp_path / "trained.safetensors")
    with torch.no_grad():
        reference = native(inputs).float()
        error = (model(inputs).float() - reference).norm() / reference.norm()
    assert error < 0.05
