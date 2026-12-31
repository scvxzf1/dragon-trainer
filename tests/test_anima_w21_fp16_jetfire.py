"""CPU coverage for Anima FP32 residuals with FP16 Jetfire projections."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch.nn import functional as F

from library.anima.models import Anima, Attention, Block
from library.quantization import jetfire_block_int8 as reference
from library.quantization import jetfire_fused_wiring as wiring
from library.quantization.jetfire_triton import JetfireTritonLinear, pack_reference_to_triton
from library.quantization.jetfire_wiring import apply_jetfire_to_training_model
from networks.attention_dispatch import AttentionParams
from networks.lora_modules.lora import LoRAModule


PROJECTIONS = (
    "self_attn.qkv_proj", "self_attn.output_proj", "cross_attn.q_proj",
    "cross_attn.kv_proj", "cross_attn.output_proj", "mlp.layer1", "mlp.layer2",
)


def _model(num_blocks=1):
    model = Anima(
        max_img_h=8, max_img_w=8, max_frames=1, in_channels=4, out_channels=4,
        patch_spatial=2, patch_temporal=1, concat_padding_mask=False, model_channels=64,
        num_blocks=num_blocks, num_heads=2, mlp_ratio=2, crossattn_emb_channels=32,
        use_adaln_lora=True, adaln_lora_dim=16, use_llm_adapter=False,
    ).requires_grad_(False)
    model.enable_fp32_residual()
    return model


@pytest.mark.parametrize("context_dtype", [torch.float16, torch.float32])
def test_fp16_patch_and_all_seven_lora_projections(monkeypatch, context_dtype):
    model = _model()
    block = model.blocks[0]
    network = torch.nn.Module()
    network.unet_loras = torch.nn.ModuleList()
    for name in PROJECTIONS:
        adapter = LoRAModule(name, block.get_submodule(name), lora_dim=4)
        adapter.apply_to()
        network.unet_loras.append(adapter)
    summary = apply_jetfire_to_training_model(model, network, fused_nonlinear=True)
    assert (summary.lora_patched, summary.fused_nonlinear_write_fp) == (7, 4)

    # Hooks on the packed linears invalidate the binding. Observe the real CPU
    # adapter calls for both direct and prequantized projections instead.
    seen = {}
    activations = {}
    original = LoRAModule._forward_with_base
    compute_qkv = Attention.compute_qkv

    def observe_qkv(attention, *args, **kwargs):
        qkv = compute_qkv(attention, *args, **kwargs)
        assert all(t.dtype == torch.float16 for t in qkv)
        return qkv

    def observe(adapter, x, base, **kwargs):
        x.retain_grad()
        activations[adapter.lora_name] = x
        result = original(adapter, x, base, **kwargs)
        seen[adapter.lora_name] = (x.dtype, base.dtype, result.dtype)
        return result

    monkeypatch.setattr(LoRAModule, "_forward_with_base", observe)
    monkeypatch.setattr(Attention, "compute_qkv", observe_qkv)
    image = torch.randn(1, 4, 1, 4, 4, requires_grad=True)
    context = torch.randn(1, 8, 32, dtype=context_dtype, requires_grad=True)
    with (
        torch.autocast("cpu", dtype=torch.float16),
        patch.object(wiring, "anima_norm", wraps=wiring.anima_norm) as norm,
        patch.object(wiring, "fused_norm_mod_quantize_block_int8_2d",
                     wraps=wiring.fused_norm_mod_quantize_block_int8_2d) as producer,
        patch.object(wiring, "fused_gelu_quantize_block_int8_2d",
                     wraps=wiring.fused_gelu_quantize_block_int8_2d) as gelu,
        patch.object(model.final_layer, "_fp32_project", wraps=model.final_layer._fp32_project) as final,
    ):
        output = model(image, torch.tensor([0.5]), context)

    assert [call.args[-1] for call in norm.call_args_list] == ["qkv", "cross", "mlp"]
    assert producer.call_count == 3
    for call in producer.call_args_list:
        assert call.args[0].dtype == torch.float32
        assert call.kwargs["out_dtype"] == torch.float16
        assert call.kwargs["rounding"] == "float"
    assert gelu.call_count == 1 and gelu.call_args.args[0].dtype == torch.float16
    assert seen == {name: (torch.float16,) * 3 for name in PROJECTIONS}
    assert final.call_args.args[0].dtype == output.dtype == torch.float32
    output.square().mean().backward()
    assert torch.isfinite(image.grad).all()
    assert context.grad.dtype == context_dtype
    for name, activation in activations.items():
        assert activation.grad.dtype == torch.float16 and torch.isfinite(activation.grad).all(), name
    assert all(torch.isfinite(adapter.lora_up.weight.grad).all() for adapter in network.unet_loras)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_standalone_packed_kv_only_narrows_fp32(dtype):
    model = _model().half()
    block = model.blocks[0]
    apply_jetfire_to_training_model(model, torch.nn.Module(), fused_nonlinear=True)
    kv = block.cross_attn.kv_proj
    assert isinstance(kv, JetfireTritonLinear) and kv._jetfire_adapters == ()
    context = torch.randn(1, 8, 32, dtype=dtype)
    seen = []
    kv.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    # No AMP here. SDPA must receive matching dtypes even for BF16 text.
    result = block(
        torch.randn(1, 1, 2, 2, 64), torch.randn(1, 1, 64).half(), context,
        AttentionParams("torch"), adaln_lora_B_T_3D=torch.randn(1, 1, 192).half(),
    )
    assert result.dtype == torch.float32 and torch.isfinite(result).all()
    assert len(seen) == 1
    if dtype == torch.bfloat16:
        assert seen[0] is context
    else:
        torch.testing.assert_close(seen[0], context.half(), rtol=0, atol=0)
        assert wiring.anima_fp16_projection_input(torch.nn.Linear(32, 32), context) is context


def test_fp16_patch_fuses_each_block_and_preserves_final_input():
    model = _model(num_blocks=2)
    apply_jetfire_to_training_model(model, torch.nn.Module(), fused_nonlinear=True)
    with (
        torch.autocast("cpu", dtype=torch.float16),
        patch.object(model, "_run_blocks", wraps=model._run_blocks) as stack,
        patch.object(wiring, "anima_norm", wraps=wiring.anima_norm) as norm,
        patch.object(wiring, "anima_mlp", wraps=wiring.anima_mlp) as mlp,
        patch.object(model.final_layer, "forward", wraps=model.final_layer.forward) as final,
    ):
        out = model(torch.randn(1, 4, 1, 4, 4), torch.tensor([0.5]), torch.randn(1, 8, 32))
    assert stack.call_args.kwargs["fp16_patch"] and stack.call_args.kwargs["use_fp32"]
    assert [(c.args[0], c.args[-1]) for c in norm.call_args_list] == [
        (block, group) for block in model.blocks for group in ("qkv", "cross", "mlp")
    ]
    assert all(c.args[1].dtype == torch.float32 for c in norm.call_args_list)
    assert [c.args[0] for c in mlp.call_args_list] == [block.mlp for block in model.blocks]
    assert final.call_args.kwargs["use_fp32"]
    assert final.call_args.args[0].dtype == out.dtype == torch.float32


@pytest.mark.parametrize("case", ["explicit_fp32", "record_ops", "disabled", "mlp_only", "native", "bf16"])
def test_fp32_residual_bypass(case):
    model = _model()
    if case != "native":
        apply_jetfire_to_training_model(model, torch.nn.Module(), fused_nonlinear=case != "disabled")
    block = model.blocks[0]
    if case == "explicit_fp32":
        assert block._jetfire_fused_enabled and block.mlp._jetfire_fused_enabled
    if case == "mlp_only":
        block._jetfire_fused_enabled = False
        assert block.mlp._jetfire_fused_enabled
    if case == "record_ops":
        block._peak_probe = SimpleNamespace(record_block_ops=True, record=Mock())
    dtype = torch.bfloat16 if case == "bf16" else torch.float16
    with (
        torch.autocast("cpu", dtype=dtype),
        patch.object(wiring, "anima_norm", wraps=wiring.anima_norm) as norm,
        patch.object(wiring, "anima_mlp", wraps=wiring.anima_mlp) as mlp,
    ):
        result = block(
            torch.randn(1, 1, 2, 2, 64), torch.randn(1, 1, 64), torch.randn(1, 8, 32),
            AttentionParams("torch"), adaln_lora_B_T_3D=torch.zeros(1, 1, 192),
            use_fp32=case == "explicit_fp32",
        )
    norm.assert_not_called()
    mlp.assert_not_called()
    assert result.dtype == torch.float32
    if case == "record_ops":
        block._peak_probe.record.assert_called()


def test_half_modulation_keeps_large_residual_and_gate_product_in_fp32():
    block = Block(32, 32, 1, mlp_ratio=2).half().requires_grad_(False)
    block.fp32_residual = True
    root = torch.nn.Module()
    root.blocks = torch.nn.ModuleList([block])
    apply_jetfire_to_training_model(root, torch.nn.Module(), fused_nonlinear=True)
    x = (torch.arange(32, dtype=torch.float32) + 70000).reshape(1, 1, 1, 1, 32).requires_grad_()
    with patch.object(wiring, "anima_norm", wraps=wiring.anima_norm) as norm:
        result = block(x, torch.zeros(1, 1, 32).half(), torch.randn(1, 4, 32), AttentionParams("torch"))
    assert norm.call_count == 3
    torch.testing.assert_close(result, x)  # All three gates start at zero.
    result.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    gate = torch.full_like(x, 40000, dtype=torch.float16)
    branch = torch.full_like(gate, 2)
    torch.testing.assert_close(block._gated_residual_add(x, gate, branch), x + 80000)


def test_half_carrier_gradient_does_not_overflow_before_norm_reduction():
    block = SimpleNamespace(
        fp32_residual=True, _jetfire_fused_enabled=True, _jetfire_qkv_ok=True,
        _jetfire_qkv_fp=True, _jetfire_scale_format="e8m0",
    )
    norm = torch.nn.LayerNorm(32, elementwise_affine=False)
    x = torch.linspace(-1, 1, 32).reshape(1, 1, 1, 1, 32).requires_grad_()
    scale = torch.ones_like(x, dtype=torch.float16)
    carrier, _, _ = wiring.anima_norm(block, x, norm, scale, torch.zeros_like(scale), "qkv")
    assert carrier.dtype == torch.float16
    dy = torch.full_like(carrier, 40000)
    dy[..., ::2] *= -1
    dx, = torch.autograd.grad(carrier, x, dy)
    expected, = torch.autograd.grad(norm(x), x, 2 * dy.float().reshape_as(x))
    torch.testing.assert_close(dx, expected)


@pytest.mark.parametrize("kind", ["norm", "norm_large", "gelu"])
def test_fp32_to_fp16_producer_forward_and_backward(kind):
    # Spread each row over the full interval, including the partial INT8 tiles.
    values = torch.linspace(-3, 3, 2 * 17 * 35).reshape(35, -1).T.contiguous()
    if kind == "norm_large":
        values = values * 1e4
    x = values.reshape(2, 1, 1, 17, 35).requires_grad_()
    inputs = (x,)
    if kind.startswith("norm"):
        scale = torch.full((2, 1, 1, 1, 35), 0.25, dtype=torch.float16, requires_grad=True)
        shift = torch.full_like(scale, -0.5, requires_grad=True)
        inputs = (x, scale, shift)
        expected = (F.layer_norm(x, (35,), eps=1e-6) * (1 + scale.float()) + shift.float()).half()
        carrier, codes, scales = wiring.fused_norm_mod_quantize_block_int8_2d(
            x, scale=scale, shift=shift, is_layernorm=True, rounding="float", out_dtype=torch.float16,
        )
    else:
        expected = F.gelu(x).half()
        carrier, codes, scales = wiring.fused_gelu_quantize_block_int8_2d(x, out_dtype=torch.float16)
    assert (carrier.dtype, codes.dtype, scales.dtype) == (torch.float16, torch.int8, torch.uint8)
    torch.testing.assert_close(carrier, expected, rtol=0, atol=0)
    packed = pack_reference_to_triton(reference.quantize_block_int8_2d(expected.detach(), scale_format="e8m0"))
    assert torch.equal(codes, packed.codes) and torch.equal(scales, packed.scales)
    dy = torch.cos(x.detach()).half()
    actual = torch.autograd.grad(carrier, inputs, dy)
    target = torch.autograd.grad(expected, inputs, dy)
    assert actual[0].dtype == torch.float32
    assert all(grad.dtype == source.dtype and torch.isfinite(grad).all() for grad, source in zip(actual, inputs))
    torch.testing.assert_close(actual, target)
