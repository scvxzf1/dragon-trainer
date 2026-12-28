"""CPU regression coverage for Jetfire with LoRA on every main-stack MLP."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from library.models.family_registry import MODEL_FAMILY_REGISTRY
from library.models.moss_image.math import _Block as MossBlock
from library.models.moss_image.triton_ops import set_moss_triton_fusion_mode
from library.quantization import apply_jetfire_fused_nonlinear, apply_jetfire_to_training_model
from library.quantization import jetfire_block_int8 as reference
from library.quantization import jetfire_triton
from library.quantization.jetfire_block_int8 import block_int8_matmul
from library.quantization.jetfire_fused_wiring import _resolve_adapters
from library.quantization.jetfire_triton import pack_reference_to_triton
from library.quantization.policy import static_mlp_spec
from networks.lora_modules.lora import LoRAModule


FAMILY_MLP_TARGETS = {
    "anima": ("mlp", ("layer1", "layer2")),
    "krea2_raw": ("mlp", ("gate", "up", "down")),
    "z_image": ("feed_forward", ("w1", "w2", "w3")),
    "qwen_image_2_1": ("img_mlp", ("gate_layer", "proj", "out")),
    "moss_image": ("proj", ("ffn_up_gate", "ffn_down")),
}


@pytest.fixture(autouse=True)
def _reset_moss_fusion_mode(monkeypatch):
    monkeypatch.delenv("MOSS_TRITON_FUSION", raising=False)
    set_moss_triton_fusion_mode(None)
    yield
    set_moss_triton_fusion_mode(None)


@pytest.fixture
def cpu_jetfire_kernels(monkeypatch):
    """Use the repository's CPU reference kernels behind the Jetfire API."""

    def quantize(tensor, *, scale_format, check_finite=False, stochastic_rounding=False, seed=None):
        del check_finite
        packed = reference.quantize_block_int8_2d(
            tensor,
            scale_format=scale_format,
            stochastic_rounding=stochastic_rounding,
            generator=None if seed is None else torch.Generator(device=tensor.device).manual_seed(seed),
        )
        return pack_reference_to_triton(packed)

    def matmul(left, right, *, bias=None, dtype=torch.float32, **transpose):
        result = block_int8_matmul(
            jetfire_triton.unpack_triton_to_reference(left),
            jetfire_triton.unpack_triton_to_reference(right),
            **transpose,
        )
        return (result if bias is None else result + bias.float()).to(dtype)

    monkeypatch.setattr(jetfire_triton, "triton_quantize_block_int8_2d", quantize)
    monkeypatch.setattr(jetfire_triton, "triton_block_int8_matmul", matmul)


def _attach_lora(modules):
    network = nn.Module()
    adapters = []
    for index, module in enumerate(modules):
        adapter = LoRAModule(f"mlp_{index}", module, lora_dim=4, alpha=4).bfloat16()
        adapter.apply_to()
        with torch.no_grad():
            adapter.lora_down.weight.normal_(std=0.05)
            adapter.lora_up.weight.normal_(std=0.05)
        adapters.append(adapter)
    network.unet_loras = nn.ModuleList(adapters)
    return network


def test_attn_mlp_inventory_matches_all_registered_families():
    assert set(FAMILY_MLP_TARGETS) == set(MODEL_FAMILY_REGISTRY)
    for family, (container, names) in FAMILY_MLP_TARGETS.items():
        assert static_mlp_spec(family) == (container, names)


def test_moss_r3_mlp_lora_survives_fused_jetfire(cpu_jetfire_kernels):
    """R3's two MLP projections must both execute their LoRA chains."""

    torch.manual_seed(164)
    block = MossBlock(32, 64, 2).bfloat16().requires_grad_(False)
    up_gate = block.proj["ffn_up_gate"]
    down = block.proj["ffn_down"]
    network = _attach_lora((up_gate, down))
    root = nn.Module()
    root.layers = nn.ModuleList([block])

    set_moss_triton_fusion_mode("all")
    apply_jetfire_to_training_model(
        root,
        network,
        mode="bidirectional_int8",
        scope="main_blocks",
        pack_device="cpu",
        stochastic_rounding=True,
        fused_nonlinear=False,
    )
    assert up_gate.weight.is_meta and down.weight.is_meta
    assert _resolve_adapters(up_gate) == (network.unet_loras[0],)
    assert _resolve_adapters(down) == (network.unet_loras[1],)

    source = torch.randn(2, 19, 32, dtype=torch.bfloat16, requires_grad=True)
    rope = torch.cat((torch.zeros(1, 19, 8), torch.ones(1, 19, 8)), dim=-1)
    modulation = torch.randn(2, 6, 32, dtype=torch.bfloat16, requires_grad=True)
    expected = block(source, rope, modulation)

    summary = apply_jetfire_fused_nonlinear(root)
    assert summary.fused_producers >= 2
    assert summary.write_fp_producers >= 2
    assert block._jetfire_mlp_ok and block._jetfire_down_ok
    assert block.proj["ffn_up_gate"]._jetfire_adapters == (network.unet_loras[0],)
    assert block.proj["ffn_down"]._jetfire_adapters == (network.unet_loras[1],)

    source.grad = None
    modulation.grad = None
    for parameter in network.parameters():
        parameter.grad = None
    actual = block(source, rope, modulation)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    actual.float().square().mean().backward()
    assert source.grad is not None and source.grad.count_nonzero()
    assert modulation.grad is not None and modulation.grad.count_nonzero()
    assert all(parameter.grad is not None and parameter.grad.count_nonzero() for parameter in network.parameters())
