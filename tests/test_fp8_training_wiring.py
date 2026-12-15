"""FP8 training integration, including real hardware admission before model load."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from library.quantization import (
    Fp8ApplySummary,
    Fp8Linear,
    apply_fp8_to_training_model,
    fp8_linear,
)
from library.quantization.fp8_reference import reference_fp8_forward_backward
from library.runtime.block_swap_payload import (
    BlockSwapManagedTensor,
    set_block_swap_payload_placement,
)
from library.training.bootstrap import TrainingBootstrap
from library.training.metadata import finalize_metadata
from library.training.train_session import _load_target_model
from networks.lora_modules.lora import LoRAModule
from tests.test_fp8_linear_and_triton import _decode_blocks, _mock_mm
from tests.test_jetfire_m23_wiring import ToyDiT
from tests.test_jetfire_three_families import _run_forward, _tiny_dit

MODES = [("w8a8_fp8", "rowwise"), ("w8a8_mxfp8", "mxfp8_2d")]
PROJECTIONS = {
    "anima": "blocks.0.mlp.layer1",
    "krea2_raw": "blocks.0.mlp.gate",
    "z_image": "layers.0.feed_forward.w1",
    "qwen_image_2_1": "transformer_blocks.0.attn.to_q",
    "moss_image": "layers.0.proj.ffn_up_gate",
}


def _model(family):
    if family == "anima":
        from library.anima.models import Block

        block = Block(32, 32, 2, mlp_ratio=2.0)
    elif family == "krea2_raw":
        from library.models.krea2_raw.dit import SingleStreamBlock

        block = SingleStreamBlock(64, 4, 2, kvheads=2)
    else:
        return _tiny_dit(family)
    return nn.ModuleDict({"blocks": nn.ModuleList([block])})


def _forward(model, family):
    if family == "anima":
        from networks.attention_dispatch import AttentionParams

        inputs = torch.randn(2, 1, 5, 7, 32, dtype=torch.bfloat16, requires_grad=True)
        args = (torch.randn(2, 1, 32, dtype=torch.bfloat16), torch.randn(2, 17, 32, dtype=torch.bfloat16),
                AttentionParams("torch"))
    elif family == "krea2_raw":
        inputs = torch.randn(2, 17, 64, requires_grad=True)
        args = (torch.randn(2, 1, 384), None)
    else:
        return _run_forward(model, family)
    return inputs, model.blocks[0](inputs, *args)


def _attach(layer, count=1):
    network = nn.Module()
    network.unet_loras = nn.ModuleList([
        LoRAModule(f"projection_{index}", layer, lora_dim=4, alpha=4) for index in range(count)
    ])
    for adapter in network.unet_loras:
        adapter.apply_to()
    return network


def _scaled_mm(left, right, *, scale_a, scale_b, scale_recipe_a, output_dtype, **kwargs):
    with torch.autocast("cpu", enabled=False):
        if scale_recipe_a == F.ScalingType.BlockWise1x32:
            result = _decode_blocks(left, scale_a) @ _decode_blocks(right.T, scale_b).T
        else:
            assert scale_recipe_a == F.ScalingType.RowWise
            result = (left.float() * scale_a) @ (right.float() * scale_b)
        return result.to(output_dtype)


@pytest.mark.parametrize("family", PROJECTIONS)
@pytest.mark.parametrize("mode,recipe", MODES)
def test_native_blocks_update_lora_and_record_packing(monkeypatch, caplog, family, mode, recipe):
    monkeypatch.setattr(fp8_linear, "probe_fp8_hardware_support", lambda *_: (True, "test"))
    monkeypatch.setattr(F, "scaled_mm", _scaled_mm)
    torch.random.default_generator.manual_seed(395)
    model = _model(family).bfloat16()
    layer = model.get_submodule(PROJECTIONS[family])
    network = _attach(layer)
    args = SimpleNamespace(base_compute=mode, model_family=family)
    with caplog.at_level("INFO", logger="library.training.bootstrap"):
        assert TrainingBootstrap.maybe_apply_fp8_base(args, network, unet=model)
    assert layer.weight.is_meta and layer.weight.untyped_storage().size() == 0
    assert network.unet_loras[0].org_forward == layer._fp8_base.forward
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert all("fp8" not in key for key in network.state_dict())
    packed = [module for module in model.modules() if isinstance(module, Fp8Linear)]
    assert len(packed) > 1 and all(module.recipe == recipe for module in packed)
    metadata = args._fp8_metadata
    assert metadata["ss_fp8_recipe"] == recipe and metadata["ss_fp8_weights_dtype"] == "float8_e4m3fn"
    assert metadata["ss_fp8_packed_layers"] == str(len(packed))
    assert metadata["ss_fp8_module_replaced"] == str(len(packed) - 1)
    assert int(metadata["ss_fp8_saved_bytes"]) == (
        int(metadata["ss_fp8_freed_base_bytes"]) - int(metadata["ss_fp8_packed_bytes"])
    )
    assert f"recipe={recipe} weights_dtype=float8_e4m3fn" in caplog.text
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    adapter_weight = network.unet_loras[0].lora_up.weight
    before = adapter_weight.detach().clone()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        inputs, outputs = _forward(model, family)
    outputs.float().square().mean().backward()
    assert inputs.grad.isfinite().all() and inputs.grad.count_nonzero()
    assert adapter_weight.grad.isfinite().all() and adapter_weight.grad.count_nonzero()
    optimizer.step()
    assert not torch.equal(before, adapter_weight)


@pytest.mark.parametrize("mode,recipe", MODES)
def test_bootstrap_saves_only_adapter_and_fp8_metadata(tmp_path, mode, recipe):
    args = SimpleNamespace(
        model_family="anima", base_compute=mode, mixed_precision="bf16",
        network_module="networks.lora_anima", network_args=[r"exclude_patterns=blocks\.\d+\.mlp\.fc2"],
        network_dim=8, network_alpha=8, network_dropout=None, network_weights=None,
        base_weights=None, dim_from_weights=False, scale_weight_norms=False,
        network_train_text_encoder_only=False, gradient_checkpointing=False, torch_compile=False,
    )
    trainer = SimpleNamespace(post_process_network=lambda *_: None, is_train_text_encoder=lambda _: False)
    accelerator = SimpleNamespace(device=torch.device("cpu"), print=print)
    model = ToyDiT()
    result = TrainingBootstrap().create_and_apply_network(
        trainer, args, accelerator, None, [], model, [], torch.bfloat16,
    )
    assert model.blocks[0].attn.weight.is_meta and isinstance(model.blocks[0].mlp["fc2"], Fp8Linear)
    metadata, _ = finalize_metadata({"ss_base_compute": args.base_compute, **args._fp8_metadata})
    checkpoint = tmp_path / "adapter.safetensors"
    result.network.save_weights(str(checkpoint), torch.float32, metadata)
    with safe_open(checkpoint, framework="pt") as adapter:
        assert adapter.metadata()["ss_fp8_recipe"] == recipe
        assert adapter.metadata()["ss_fp8_packed_layers"] == "6"
        assert adapter.metadata()["ss_base_compute"] == mode
        assert set(adapter.keys()) == {
            f"{lora.lora_name}.{suffix}" for lora in result.network.unet_loras
            for suffix in ("alpha", "lora_down.weight", "lora_up.weight")
        }


@pytest.mark.parametrize("recipe", ["rowwise", "mxfp8_2d"])
@pytest.mark.parametrize("with_lora", [True, False])
@pytest.mark.parametrize("swap", [True, False])
def test_packed_cast_and_slot_reload(monkeypatch, recipe, with_lora, swap):
    calls = []
    monkeypatch.setattr(fp8_linear, "probe_fp8_hardware_support", lambda *_: (True, "test"))
    monkeypatch.setattr(F, "scaled_mm", _mock_mm(recipe, calls))
    layer = nn.Linear(64, 32, dtype=torch.bfloat16).requires_grad_(False)
    model = nn.ModuleDict({"blocks": nn.ModuleList([layer])})
    model.blocks_to_swap = int(swap)
    network = _attach(layer) if with_lora else nn.Module()
    inputs = torch.randn(2, 5, 64, dtype=torch.bfloat16, requires_grad=True)
    gradients = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    expected, expected_dx = reference_fp8_forward_backward(inputs.detach(), layer.weight, gradients, recipe=recipe)
    bias = layer.bias.detach().clone()
    summary = apply_fp8_to_training_model(model, network, recipe=recipe, pack_device="cpu")
    packed = layer._fp8_base if with_lora else model.blocks[0]
    original = {name: tensor.clone() for name, tensor in fp8_linear._payloads(packed.packed_weight)}
    weight_bytes = sum(tensor.nbytes for name, tensor in original.items() if name != "bias")
    assert summary == Fp8ApplySummary(int(with_lora), int(not with_lora), 0, 4096, weight_bytes, recipe, 32)
    model.to(torch.float16)
    for name, tensor in fp8_linear._payloads(packed.packed_weight):
        assert tensor.dtype == original[name].dtype and torch.equal(tensor, original[name])
    set_block_swap_payload_placement(model, active=swap)
    output = model.blocks[0](inputs)
    carriers = [child for child in model.modules() if isinstance(child, BlockSwapManagedTensor)]
    assert len(carriers) == (len(original) if swap else 0)
    for carrier in carriers:
        old_slot = carrier.weight
        carrier.weight = old_slot.clone()
        old_slot.zero_()
    output.backward(gradients)
    assert len(calls) == 2
    torch.testing.assert_close(output, expected.bfloat16() + bias, atol=0.008, rtol=0.01)
    torch.testing.assert_close(inputs.grad, expected_dx.bfloat16(), atol=0.004, rtol=0.01)


def test_alias_scope_stacked_lora_and_z_image_exclusion():
    shared = nn.Linear(32, 32)
    plain = nn.Linear(32, 32)
    custom = nn.Linear(32, 32)
    custom.forward = custom.forward
    model = nn.ModuleDict({
        "blocks": nn.ModuleList([shared, shared, plain, plain, custom, nn.Linear(32, 8), nn.Linear(32, 32)]),
        "t_embedder": nn.ModuleDict({"mlp": nn.Sequential(nn.Linear(32, 32))}),
    }).requires_grad_(False)
    model.blocks[-1].bias.requires_grad_(True)
    network = _attach(shared, count=2)
    summary = apply_fp8_to_training_model(model, network, scope="all")
    assert summary == Fp8ApplySummary(2, 1, 4, 8192, 2 * (1024 + 128), "rowwise", 32, "all")
    assert model.blocks[0] is model.blocks[1] is shared
    assert model.blocks[2] is model.blocks[3] and isinstance(model.blocks[2], Fp8Linear)
    assert model.blocks[4] is custom and isinstance(model.t_embedder.mlp[0], nn.Linear)
    inner, outer = network.unet_loras
    assert outer.org_forward == inner.forward and inner.org_forward == shared._fp8_base.forward


def test_preconditions_reject_before_freeing():
    model = nn.ModuleDict({"blocks": nn.ModuleList([nn.Linear(32, 32)])}).requires_grad_(False)
    network = _attach(model.blocks[0])
    network._anima_blocks_compiled = True
    with pytest.raises(RuntimeError, match="already compiled"):
        apply_fp8_to_training_model(model, network)
    network._anima_blocks_compiled = False
    model.blocks_to_swap = 1
    model.offloader = SimpleNamespace(transfer_dtype="int8", _cpu_weight_masters={})
    with pytest.raises(ValueError, match="block_swap_transfer_dtype=bf16"):
        apply_fp8_to_training_model(model, network)
    model.offloader.transfer_dtype = "bf16"
    with pytest.raises(RuntimeError, match="before block swap"):
        apply_fp8_to_training_model(model, network)
    model.offloader._cpu_weight_masters = None
    network.unet_loras[0].dora_scale = 1
    with pytest.raises(ValueError, match="DoRA"):
        apply_fp8_to_training_model(model, network)
    assert not model.blocks[0].weight.is_meta


@pytest.mark.parametrize("mode,recipe", MODES)
def test_session_probe_precedes_loading(monkeypatch, mode, recipe):
    args = SimpleNamespace(base_compute=mode)
    accelerator = SimpleNamespace(device=torch.device("cpu"))
    trainer = SimpleNamespace(load_target_model=Mock(return_value="loaded"))
    with pytest.raises(RuntimeError, match=f"FP8 {recipe} unsupported.*CUDA required"):
        _load_target_model(trainer, args, torch.bfloat16, accelerator, load_qwen3=False, load_vae=False)
    trainer.load_target_model.assert_not_called()
    probe = Mock(return_value=(True, "test"))
    monkeypatch.setattr(fp8_linear, "probe_fp8_hardware_support", probe)
    assert _load_target_model(trainer, args, torch.bfloat16, accelerator, load_qwen3=False, load_vae=False) == "loaded"
    probe.assert_called_once_with(recipe, accelerator.device)
    trainer.load_target_model.assert_called_once_with(args, torch.bfloat16, accelerator, load_qwen3=False, load_vae=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode,recipe", MODES)
def test_ga102_real_probe_stops_before_model_load(mode, recipe):
    if torch.cuda.get_device_capability() != (8, 6):
        pytest.skip("requires sm86")
    fp8_linear.clear_fp8_hardware_probe_cache()
    trainer = SimpleNamespace(load_target_model=Mock())
    args = SimpleNamespace(base_compute=mode)
    accelerator = SimpleNamespace(device=torch.device("cuda", torch.cuda.current_device()))
    with pytest.raises(RuntimeError, match=f"FP8 {recipe} unsupported.*forward:.*backward:"):
        _load_target_model(trainer, args, torch.bfloat16, accelerator, load_qwen3=False, load_vae=False)
    trainer.load_target_model.assert_not_called()
