"""CPU regression tests for Anima & MOSS-Image Block INT8 (Jetfire) static optimizations."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from library.anima import eager_fusion
from library.anima.checkpoint import AnimaCheckpointLayout
from library.anima.compat import require_training_compatibility
from library.anima.models import Block as AnimaBlock
from library.models.moss_image import math as moss_math
from library.models.moss_image.math import _Block as MossBlock, _TextBlock as MossTextBlock
from library.models.moss_image.triton_ops import set_moss_triton_fusion_mode
from library.ops import set_dit_triton_fusion_mode
from library.quantization import (
    apply_jetfire_to_training_model,
    jetfire_block_int8 as reference,
)
from networks.attention_dispatch import AttentionParams
from networks.lora_modules.lora import LoRAModule


@pytest.fixture(autouse=True)
def _reset_fusion_modes(monkeypatch):
    monkeypatch.delenv("DRAGON_DIT_TRITON_FUSION", raising=False)
    monkeypatch.delenv("MOSS_TRITON_FUSION", raising=False)
    set_dit_triton_fusion_mode(None)
    set_moss_triton_fusion_mode(None)
    yield
    set_dit_triton_fusion_mode(None)
    set_moss_triton_fusion_mode(None)


def _attach_lora(modules):
    network = nn.Module()
    adapters = []
    for idx, module in enumerate(modules):
        adapter = LoRAModule(f"lora_{idx}", module, lora_dim=4, alpha=4)
        adapter.apply_to()
        with torch.no_grad():
            adapter.lora_up.weight.normal_(std=0.05)
        adapters.append(adapter)
    network.unet_loras = nn.ModuleList(adapters)
    return network


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("with_lora", [False, True])
def test_moss_block_jetfire_unfused_quantizes_qkv_once(monkeypatch, packed, with_lora):
    """MOSS q/k/v share y; non-fused Jetfire must quantize y once via project_shared_input."""
    torch.manual_seed(17)
    block = MossBlock(32, 64, 2).requires_grad_(False)
    targets = (block.proj["q"], block.proj["k"], block.proj["v"], block.proj["o"])
    network = _attach_lora(targets if with_lora else ())

    spans = ((0, 11), (11, 29)) if packed else None
    rope = torch.cat((torch.zeros(1, 29, 8), torch.ones(1, 29, 8)), dim=-1)
    source = torch.randn(1 if packed else 2, 29, 32, requires_grad=True)
    mod = torch.randn(2, 6, 32, requires_grad=True)

    root = nn.Module()
    root.layers = nn.ModuleList([block])
    apply_jetfire_to_training_model(root, network, scope="main_blocks", fused_nonlinear=False)
    assert not getattr(block, "_jetfire_fused_enabled", False)

    # Direct reference: run q/k/v independently before counting shared-input quantization.
    with torch.no_grad():
        y_probe = torch.randn(1 if packed else 2, 29, 32)
        expected_qkv = tuple(block.proj[name](y_probe) for name in ("q", "k", "v"))

    quant_calls: list[tuple[int, ...]] = []
    real_quantize = reference.quantize_block_int8_2d

    def count_quantize(tensor, **kwargs):
        quant_calls.append(tuple(tensor.shape))
        return real_quantize(tensor, **kwargs)

    monkeypatch.setattr(reference, "quantize_block_int8_2d", count_quantize)

    # _qkv directly must quantize y_probe exactly once instead of 3 times.
    q, k, v = block._qkv(y_probe)
    assert len(quant_calls) == 1
    q_ref = block.q_norm(expected_qkv[0].unflatten(-1, (block.heads, -1))).flatten(2)
    k_ref = block.k_norm(expected_qkv[1].unflatten(-1, (block.heads, -1))).flatten(2)
    torch.testing.assert_close(q, q_ref, atol=0, rtol=0)
    torch.testing.assert_close(k, k_ref, atol=0, rtol=0)
    torch.testing.assert_close(v, expected_qkv[2], atol=0, rtol=0)

    # Full block forward+backward: 1 (qkv shared) + 1 (o) + 1 (ffn_up_gate) + 1 (ffn_down) = 4 fwd quantizes.
    quant_calls.clear()
    out = block(source, rope, mod, spans=spans)
    assert len(quant_calls) == 4
    grad_targets = (source, mod, *network.parameters())
    grads = torch.autograd.grad(out.square().mean(), grad_targets)
    assert all(g.isfinite().all() and g.count_nonzero() > 0 for g in grads)


def test_moss_text_block_jetfire_quantizes_ffn_up_gate_once(monkeypatch):
    """MOSS _TextBlock ffn_up & ffn_gate share y; under scope=all Jetfire must quantize y once."""
    torch.manual_seed(23)
    text_block = MossTextBlock(32, 64, 2).requires_grad_(False)
    root = nn.Module()
    root.text_blocks = nn.ModuleList([text_block])
    apply_jetfire_to_training_model(root, nn.Module(), scope="all", fused_nonlinear=False)

    x = torch.randn(1, 17, 32, requires_grad=True)
    rope = torch.cat((torch.zeros(1, 17, 8), torch.ones(1, 17, 8)), dim=-1)

    quant_calls: list[tuple[int, ...]] = []
    real_quantize = reference.quantize_block_int8_2d

    def count_quantize(tensor, **kwargs):
        quant_calls.append(tuple(tensor.shape))
        return real_quantize(tensor, **kwargs)

    monkeypatch.setattr(reference, "quantize_block_int8_2d", count_quantize)
    out = text_block(x, rope)
    # 1 (qkv) + 1 (proj) + 1 (shared ffn_up & ffn_gate) + 1 (ffn_down) = 4 (not 5).
    assert len(quant_calls) == 4
    dx = torch.autograd.grad(out.square().mean(), x)[0]
    assert dx.isfinite().all() and dx.count_nonzero() > 0


def test_moss_packed_qkv_rejects_jetfire_meta_weight():
    """_packed_qkv must reject Jetfire-patched nn.Linear upfront without calling extract_lora_adapters."""
    block = MossBlock(32, 64, 2).requires_grad_(False)
    network = _attach_lora((block.proj["q"], block.proj["k"], block.proj["v"]))
    root = nn.Module()
    root.layers = nn.ModuleList([block])
    apply_jetfire_to_training_model(root, network, scope="main_blocks", fused_nonlinear=False)
    assert block.proj["q"].weight.is_meta
    assert block._packed_qkv() is None


@pytest.mark.parametrize("packed", [False, True])
def test_moss_fused_jetfire_keeps_fused_residual_gate(monkeypatch, packed):
    """jetfire_fused_nonlinear must NOT silently disable fused_residual_gate on MOSS blocks."""
    torch.manual_seed(31)
    block = MossBlock(32, 64, 2).requires_grad_(False)
    root = nn.Module()
    root.layers = nn.ModuleList([block])
    apply_jetfire_to_training_model(root, nn.Module(), scope="main_blocks", fused_nonlinear=True)
    assert block._jetfire_fused_enabled and block._jetfire_qkv_ok and block._jetfire_mlp_ok and block._jetfire_down_ok

    spans = ((0, 9), (9, 21)) if packed else None
    rope = torch.cat((torch.zeros(1, 21, 8), torch.ones(1, 21, 8)), dim=-1)
    source = torch.randn(1 if packed else 2, 21, 32, requires_grad=True)
    mod = torch.randn(2, 6, 32, requires_grad=True)

    set_dit_triton_fusion_mode("off")
    expected = block(source, rope, mod, spans=spans)
    expected_grads = torch.autograd.grad(expected.square().mean(), (source, mod))

    residual_calls = []
    real_residual = moss_math.fused_residual_gate

    def spy_residual(*args, **kwargs):
        residual_calls.append(kwargs.get("sample_ids") is not None)
        return real_residual(*args, **kwargs)

    monkeypatch.setattr(moss_math, "fused_residual_gate", spy_residual)
    set_dit_triton_fusion_mode("norm")
    actual = block(source, rope, mod, spans=spans)
    actual_grads = torch.autograd.grad(actual.square().mean(), (source, mod))

    # Both attention residual and FFN residual must hit fused_residual_gate.
    assert residual_calls == [packed, packed]
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    for got, want in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("packed", [False, True])
def test_moss_mlp_scope_jetfire_preserves_qkv_norm_fusion(monkeypatch, packed):
    """Under scope=mlp + jetfire_fused_nonlinear, norm1 (qkv) must still use fused_rms_norm_mod."""
    torch.manual_seed(37)
    block = MossBlock(32, 64, 2).requires_grad_(False)
    root = nn.Module()
    root.layers = nn.ModuleList([block])
    apply_jetfire_to_training_model(root, nn.Module(), scope="mlp", fused_nonlinear=True)
    assert block._jetfire_fused_enabled
    assert not block._jetfire_qkv_ok
    assert block._jetfire_mlp_ok and block._jetfire_down_ok

    spans = ((0, 9), (9, 21)) if packed else None
    rope = torch.cat((torch.zeros(1, 21, 8), torch.ones(1, 21, 8)), dim=-1)
    source = torch.randn(1 if packed else 2, 21, 32, requires_grad=True)
    mod = torch.randn(2, 6, 32, requires_grad=True)

    set_dit_triton_fusion_mode("off")
    expected = block(source, rope, mod, spans=spans)
    expected_grads = torch.autograd.grad(expected.square().mean(), (source, mod))

    norm_calls = []
    real_norm_mod = moss_math.fused_rms_norm_mod

    def spy_norm_mod(*args, **kwargs):
        norm_calls.append(kwargs.get("sample_ids") is not None)
        return real_norm_mod(*args, **kwargs)

    monkeypatch.setattr(moss_math, "fused_rms_norm_mod", spy_norm_mod)
    set_dit_triton_fusion_mode("norm")
    actual = block(source, rope, mod, spans=spans)
    actual_grads = torch.autograd.grad(actual.square().mean(), (source, mod))

    assert norm_calls == [packed]
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    for got, want in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)


def test_anima_mlp_scope_jetfire_keeps_self_and_cross_norm_fusion(monkeypatch):
    """Under scope=mlp + jetfire_fused_nonlinear, Anima self-attn and cross-attn keep Triton norm fusion."""
    torch.manual_seed(41)
    block = AnimaBlock(32, 32, 2, mlp_ratio=2.0).requires_grad_(False)
    root = nn.Module()
    root.blocks = nn.ModuleList([block])
    apply_jetfire_to_training_model(root, nn.Module(), scope="mlp", fused_nonlinear=True)
    assert block._jetfire_fused_enabled
    assert not block._jetfire_qkv_ok
    assert not block._jetfire_cross_ok
    assert block._jetfire_mlp_ok

    x = torch.randn(2, 1, 5, 7, 32, requires_grad=True)
    emb = torch.randn(2, 1, 32, requires_grad=True)
    ctx = torch.randn(2, 17, 32, requires_grad=True)
    params = AttentionParams("torch")

    set_dit_triton_fusion_mode("off")
    expected = block(x, emb, ctx, params)
    expected_grads = torch.autograd.grad(expected.square().mean(), (x, emb, ctx))

    ln_calls = []
    res_norm_calls = []
    real_ln = eager_fusion.fused_layernorm_mod
    real_res_norm = eager_fusion.fused_residual_gate_norm_mod

    def spy_ln(*args, **kwargs):
        ln_calls.append(True)
        return real_ln(*args, **kwargs)

    def spy_res_norm(*args, **kwargs):
        res_norm_calls.append(True)
        return real_res_norm(*args, **kwargs)

    monkeypatch.setattr(eager_fusion, "fused_layernorm_mod", spy_ln)
    monkeypatch.setattr(eager_fusion, "fused_residual_gate_norm_mod", spy_res_norm)

    set_dit_triton_fusion_mode("norm")
    actual = block(x, emb, ctx, params)
    actual_grads = torch.autograd.grad(actual.square().mean(), (x, emb, ctx))

    # Self-attn norm hits fused_layernorm_mod; cross-attn hits fused_residual_gate_norm_mod;
    # MLP yields to Jetfire fused_norm_mod_quantize_block_int8_2d.
    assert len(ln_calls) == 1
    assert len(res_norm_calls) == 1
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    for got, want in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("options,swap,selective", [
    ({"fused_nonlinear": False}, 0, "off"),
    ({"stochastic_rounding": True}, 0, "off"),
    ({"backward_scale_format": "e8m0"}, 0, "off"),
    ({"mode": "forward_int8_backward_bf16"}, 0, "off"),
    ({}, 1, "off"),
    ({}, 0, "every_other"),
])
def test_anima_down_checkpoint_requires_resident_bidirectional_fusion(options, swap, selective):
    block = AnimaBlock(32, 32, 2).requires_grad_(False)
    block.enable_gradient_checkpointing()
    network = _attach_lora((block.mlp.layer2,))
    root = nn.Module()
    root.blocks = nn.ModuleList([block])
    root.blocks_to_swap = swap
    root.selective_checkpoint = selective
    apply_jetfire_to_training_model(root, network, **({"fused_nonlinear": True} | options))
    assert not getattr(block, "_jetfire_down_checkpoint", False)


def test_anima_40_block_compat_allows_jetfire_and_rejects_convrot():
    layout = AnimaCheckpointLayout(
        arch="anima-2048-40",
        variant="anima-2.9b-preview-v1",
        num_blocks=40,
        model_channels=2048,
        num_heads=16,
        key_prefix="net.",
    )
    base = dict(
        network_module="networks.lora_anima",
        network_args=[],
        network_train_unet_only=True,
        vr_loss_weight=0.0,
    )
    for alias in ("w8a8_jetfire", "jetfire", "blockint8", "block_int8", "bf16", "off"):
        assert require_training_compatibility(SimpleNamespace(base_compute=alias, **base), layout) == "plain_lora"
    for blocked in ("w8a16_convrot", "w8a8_convrot", "nf4", "w8a8_fp8"):
        with pytest.raises(ValueError, match="ConvRot/base_compute="):
            require_training_compatibility(SimpleNamespace(base_compute=blocked, **base), layout)
