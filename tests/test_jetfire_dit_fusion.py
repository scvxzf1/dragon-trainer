"""CPU dispatch contracts for Jetfire and eager DiT fusion on real tiny blocks."""

from collections import Counter

import pytest
import torch

from library import ops
from library.anima import eager_fusion
from library.anima.models import VideoRopePosition3DEmb
from library.models.moss_image import math as moss_math, triton_ops
from library.models.qwen_image_2_1 import jetfire_hooks as qwen_hooks
from library.models.z_image import jetfire_hooks as z_hooks
from library.quantization import apply_jetfire_fused_nonlinear, apply_jetfire_to_training_model
from library.quantization import jetfire_fused_nonlinear, jetfire_fused_wiring
from tests.test_jetfire_fused_nonlinear import _block_pass, _mini
from tests.test_jetfire_three_families import _assert_backprop, _run_forward, _tiny_dit


@pytest.fixture
def calls(monkeypatch):
    monkeypatch.delenv("MOSS_TRITON_FUSION", raising=False)
    monkeypatch.setattr(triton_ops, "_RUNTIME_FUSION_MODE", None)
    monkeypatch.setattr(ops.fusion_config, "_RUNTIME_FUSION_MODE", "auto")
    counts = Counter()

    def watch(owner, name):
        original = getattr(owner, name)

        def counted(*args, **kwargs):
            counts[name] += 1
            if name == "fused_swiglu" and not any(value.requires_grad for value in args):
                counts["detached_swiglu"] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, counted)

    for owner in (ops, eager_fusion, moss_math):
        for name in ("fused_residual_gate", "fused_residual_gate_norm_mod", "fused_qknorm_rope_cos_sin"):
            watch(owner, name)
    watch(eager_fusion, "_can_modulate")
    watch(eager_fusion, "fused_rmsnorm")
    watch(moss_math, "situ_fusion_enabled")
    watch(ops, "fused_residual_gate_rmsnorm")
    watch(ops, "fused_sigmoid_gate_mul")
    watch(ops, "fused_swiglu")
    for kind in ("gelu", "situ_glu", "swiglu", "norm_mod"):
        watch(jetfire_fused_wiring, f"fused_{kind}_quantize_block_int8_2d")
    watch(jetfire_fused_nonlinear, "fused_swiglu_quantize_block_int8_2d")
    watch(qwen_hooks, "fused_norm_mod_quantize_block_int8_2d")
    watch(z_hooks, "fused_norm_mod_quantize_block_int8_2d")
    return counts


@pytest.mark.parametrize("fused", [False, True])
def test_anima_auto_preserves_qk_and_selects_one_norm_producer(calls, fused):
    block, network, inputs = _mini("anima", with_lora=True, checkpointing=False)
    if fused:
        apply_jetfire_fused_nonlinear(block)
    rope = VideoRopePosition3DEmb(head_dim=16, len_h=5, len_w=7, len_t=1)
    _block_pass(block, network, (*inputs, rope.generate_embeddings(inputs[0].shape)))
    assert calls["fused_qknorm_rope_cos_sin"] == 1
    assert calls["fused_rmsnorm"] == 2
    assert calls["fused_residual_gate"] == (3 if fused else 1)
    assert calls["fused_residual_gate_norm_mod"] == (0 if fused else 2)
    assert calls["_can_modulate"] == (0 if fused else 3)
    assert calls["fused_norm_mod_quantize_block_int8_2d"] == (3 if fused else 0)
    assert calls["fused_gelu_quantize_block_int8_2d"] == int(fused)


@pytest.mark.parametrize("family", ["krea", "moss", "moss_packed"])
def test_native_auto_keeps_gates_and_direct_int8(calls, family, monkeypatch):
    block, network, inputs = _mini(family, with_lora=True, checkpointing=False)
    if family == "krea":
        from library.models.krea2_raw import dit

        monkeypatch.setattr(dit, "_PP_SIMPLIFY", False)
        monkeypatch.setattr(dit, "_PP_MLP_CHUNKS", 8)
    else:
        # The generic gradient fixture makes even the RoPE table trainable.
        inputs = (inputs[0], inputs[1].detach(), *inputs[2:])
    apply_jetfire_fused_nonlinear(block)
    output = block(*inputs)
    output.square().mean().backward()
    assert inputs[0].grad.isfinite().all() and inputs[0].grad.count_nonzero()
    assert calls["fused_residual_gate"] == 2
    assert calls["fused_residual_gate_norm_mod"] == 0
    if family == "krea":
        # One QKVG input, then one norm and SwiGLU per original MLP slice.
        assert calls["fused_norm_mod_quantize_block_int8_2d"] == 1 + 8
        assert calls["fused_sigmoid_gate_mul"] == 1
        assert calls["fused_swiglu"] == 0
        assert calls["fused_swiglu_quantize_block_int8_2d"] == 8
    else:
        assert calls["fused_norm_mod_quantize_block_int8_2d"] == 2
        assert calls["fused_qknorm_rope_cos_sin"] == 1
        assert calls["situ_fusion_enabled"] == 0
        assert calls["fused_situ_glu_quantize_block_int8_2d"] == 1


@pytest.mark.parametrize("family", ["z_image", "qwen_image_2_1"])
def test_diffusers_auto_keeps_jetfire_producers_and_dit_residuals(calls, family):
    torch.manual_seed(59)
    model = _tiny_dit(family).bfloat16().requires_grad_(False)
    if family == "z_image":
        from library.models.z_image.eager_fusion import install_z_image_eager_fusion

        install_z_image_eager_fusion(model)
    apply_jetfire_to_training_model(model, torch.nn.Module(), scope="all", fused_nonlinear=True)
    if family == "qwen_image_2_1":
        from library.models.qwen_image_2_1.eager_fusion import install_qwen_image_2_1_eager_fusion

        install_qwen_image_2_1_eager_fusion(model)
    latent, prediction = _run_forward(model, family)
    _assert_backprop(prediction, latent)
    blocks = 3 if family == "z_image" else 1
    assert calls["fused_qknorm_rope_cos_sin"] == blocks
    assert calls["fused_norm_mod_quantize_block_int8_2d"] == 2 * blocks
    assert calls["fused_swiglu_quantize_block_int8_2d"] == blocks
    # Z-Image measures the W2 row scale with one detached SwiGLU per block.
    assert calls["fused_swiglu"] == calls["detached_swiglu"] == (blocks if family == "z_image" else 0)
    assert calls["fused_residual_gate_norm_mod"] == 0
    gate = "fused_residual_gate_rmsnorm" if family == "z_image" else "fused_residual_gate"
    assert calls[gate] > 0
