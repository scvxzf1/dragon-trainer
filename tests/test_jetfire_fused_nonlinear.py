"""CPU dataflow and offline Ampere code generation for fused Jetfire."""
from __future__ import annotations

import argparse
import itertools
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F

from library.quantization import (
    JetfireTritonLinear,
    apply_jetfire_fused_nonlinear,
    apply_jetfire_to_training_model,
    fused_gelu_quantize_block_int8_2d as gelu,
    fused_norm_mod_quantize_block_int8_2d as norm,
    fused_situ_glu_quantize_block_int8_2d as situ,
    fused_swiglu_quantize_block_int8_2d as swiglu,
    jetfire_block_int8 as reference,
    jetfire_triton as linear,
    jetfire_triton_prequantized_linear,
    pack_reference_to_triton,
)
from library.quantization.jetfire_fused_wiring import (
    consumer_mode,
    invoke_jetfire_prequantized,
    project_shared_input,
)
from networks.lora_modules.lora import LoRAModule


_BOOL = (False, True)
_WIDTHS = (2048, 3072, 3840, 4096, 6144, 8192, 16384)
_FORMATS = ("e8m0", "fp32")
_MODES = ("bidirectional_int8", "forward_int8_backward_bf16")
_PRODUCERS = ("gelu", "gelu_tanh", "swiglu", "situ_glu", "rms", "layer")


def test_lazy_registration_reload_and_schemas():
    subprocess.run([sys.executable, "-c", """
import importlib, sys, torch
import library.quantization as quant
from library.quantization import jetfire_triton, jetfire_fused_nonlinear
ops = torch.ops.dragon_jetfire
names = ['linear_forward', 'linear_backward', 'prequantized_linear_forward']
names += [f'fused_{kind}_quant_{side}' for kind in ('gelu','swiglu','situ_glu','norm_mod') for side in ('fwd','bwd')]
handles = [getattr(ops, name).default for name in names]
importlib.reload(jetfire_triton)
importlib.reload(jetfire_fused_nonlinear)
assert all(getattr(ops, name).default is handle for name, handle in zip(names, handles))
assert 'triton' not in sys.modules
assert 'library.quantization._jetfire_fused_nonlinear_kernels' not in sys.modules
"""], check=True)
    ops = torch.ops.dragon_jetfire
    assert str(ops.prequantized_linear_forward.default._schema) == (
        "dragon_jetfire::prequantized_linear_forward(Tensor x_carrier, Tensor x_codes, Tensor x_scales, "
        "Tensor w_codes, Tensor w_scales, Tensor? bias, Tensor? weight_bf16_for_backward, SymInt out_features, "
        "SymInt in_features, str x_scale_format, str weight_scale_format, str mode, str backward_scale_format, "
        "bool stochastic_rounding=False) -> Tensor"
    )
    for kind in ("gelu", "swiglu", "situ_glu", "norm_mod"):
        schema = getattr(ops, f"fused_{kind}_quant_fwd").default._schema
        assert str(schema).endswith(" -> (Tensor, Tensor, Tensor)")
        assert not schema.is_mutable


def _case(kind, inputs, scale_format, write_fp, ids=None):
    source, second, weight, bias, scale, shift = inputs
    options = dict(scale_format=scale_format, write_fp=write_fp)
    if kind.startswith("gelu"):
        return gelu(source, approximate="tanh" if kind == "gelu_tanh" else "none", **options)
    if kind == "swiglu":
        return swiglu(source, second, **options)
    if kind == "situ_glu":
        return situ(torch.cat((source, second), -1), **options)
    return norm(source, weight, bias, scale, shift, sample_ids=ids, is_layernorm=kind == "layer", **options)


def _reference(kind, inputs, ids=None):
    source, second, weight, bias, scale, shift = inputs
    if kind.startswith("gelu"):
        return F.gelu(source, approximate="tanh" if kind == "gelu_tanh" else "none")
    if kind == "swiglu":
        return F.silu(source) * second
    if kind == "situ_glu":
        return (4 * (second / 4).tanh() * second.sigmoid()) * (25 * (source / 25).tanh())
    if kind == "rms":
        normalized = source * torch.rsqrt(source.square().mean(-1, keepdim=True) + 1e-6)
    else:
        normalized = F.layer_norm(source, (source.shape[-1],), eps=1e-6)
    if ids is not None:
        scale, shift = scale[ids], shift[ids]
    return (normalized * weight + bias) * (1 + scale) + shift


def _inputs(rows, width, *, packed=False, device="cpu", dtype=torch.float32):
    shape = (rows, width)
    mod = (3 if packed else 1, width)
    return tuple(torch.randn(size, device=device, dtype=dtype, requires_grad=True)
                 for size in (shape, shape, (width,), (width,), mod, mod))


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("write_fp", _BOOL)
@pytest.mark.parametrize("scale_format", _FORMATS)
def test_metadata(device, write_fp, scale_format):
    with FakeTensorMode() if device == "cpu" else nullcontext():
        inputs = _inputs(37, 65, packed=True, device=device, dtype=torch.bfloat16)
        ids = torch.empty(37, device=device, dtype=torch.int32)
        weight_codes = torch.empty(64, 96, device=device, dtype=torch.int8)
        scale_dtype = torch.uint8 if scale_format == "e8m0" else torch.float32
        weight_scales = torch.empty(2, 3, device=device, dtype=scale_dtype)
        packed = linear.PackedBlockInt8Matrix((39, 65), weight_codes, weight_scales, scale_format)
        payloads = [_case(kind, inputs, scale_format, write_fp, ids) for kind in _PRODUCERS]
        payloads.append(norm(inputs[0], write_fp=write_fp, scale_format=scale_format))
        payloads.append(torch.ops.dragon_jetfire.fused_norm_mod_quant_fwd.default(
            inputs[0], None, None, None, None, None, 1e-6, True, torch.bfloat16, scale_format, write_fp,
        ))
        for carrier, codes, scales in payloads:
            assert carrier.shape == (37, 65) and carrier.dtype == torch.bfloat16
            assert codes.shape == (64, 96) and codes.dtype == torch.int8
            assert scales.shape == (2, 3) and scales.dtype == scale_dtype
            assert not codes.requires_grad and not scales.requires_grad
            result = jetfire_triton_prequantized_linear(
                carrier, codes, scales, x_scale_format=scale_format, prequantized_weight=packed, mode=_MODES[0],
            )
            assert result.shape == (37, 39) and result.device == inputs[0].device
            gradients = torch.autograd.grad(result, inputs, torch.empty_like(result), allow_unused=True)
            assert gradients[0].shape == inputs[0].shape and gradients[0].dtype == carrier.dtype
        payload = gelu(inputs[0], scale_format=scale_format, write_fp=write_fp)
        swapped = jetfire_triton_prequantized_linear(
            *payload, x_scale_format=scale_format, prequantized_weight=lambda: packed, mode=_MODES[0],
        )
        dx = torch.autograd.grad(swapped, inputs[0], torch.empty_like(swapped))[0]
        assert dx.shape == inputs[0].shape and dx.device == inputs[0].device


def _assert_grads(actual, expected, *, atol=3e-6, rtol=3e-5):
    for value, target in zip(actual, expected, strict=True):
        if target is None:
            assert value is None
        else:
            assert value is not None and torch.isfinite(value).all()
            torch.testing.assert_close(value, target, atol=atol, rtol=rtol)


@pytest.mark.parametrize("kind", _PRODUCERS)
@pytest.mark.parametrize("scale_format,write_fp", tuple(itertools.product(_FORMATS, _BOOL)))
@pytest.mark.parametrize("rows,width", [(37, 96), (65, 128), (33, 67)])
def test_nonlinear_numerics_and_gradients(kind, scale_format, write_fp, rows, width):
    torch.random.default_generator.manual_seed(198 + rows)
    packed = rows == 65
    inputs = _inputs(rows, width, packed=packed)
    with torch.no_grad():
        inputs[0][:32, :32].zero_()
        inputs[0][-1, -1] *= 100
        inputs[1][-1, -1] *= 100
    ids = (torch.arange(rows, dtype=torch.int32) % 3) if packed else None
    carrier, codes, scales = _case(kind, inputs, scale_format, write_fp, ids)
    expected = _reference(kind, inputs, ids)
    packed_ref = pack_reference_to_triton(reference.quantize_block_int8_2d(expected, scale_format=scale_format))
    if write_fp:
        torch.testing.assert_close(carrier, expected, atol=0, rtol=0)
    assert torch.equal(codes, packed_ref.codes) and torch.equal(scales, packed_ref.scales)
    dy = torch.randn_like(expected) * (1e-8 if rows == 65 else 1.0)
    actual = torch.autograd.grad(carrier, inputs, dy, allow_unused=True)
    target = torch.autograd.grad(expected, inputs, dy, allow_unused=True)
    _assert_grads(actual, target, atol=3e-13 if rows == 65 else 3e-6)


@pytest.mark.parametrize("kind", _PRODUCERS)
@pytest.mark.parametrize("scale_format", _FORMATS)
def test_zero_tiles_and_dtype(kind, scale_format):
    inputs = tuple(torch.zeros_like(value) for value in _inputs(37, 96, dtype=torch.bfloat16))
    carrier, codes, scales = _case(kind, inputs, scale_format, True)
    assert carrier.dtype == torch.bfloat16
    assert not carrier.count_nonzero() and not codes.count_nonzero() and not scales.count_nonzero()


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("provider", _BOOL)
def test_prequantized_linear_has_no_forward_quantization(monkeypatch, mode, provider):
    weight, bias = torch.randn(39, 65), torch.randn(39)
    packed = pack_reference_to_triton(reference.quantize_block_int8_2d(weight, scale_format="fp32"))
    value = torch.randn(2, 17, 65, requires_grad=True)
    payload = gelu(value, write_fp=False)
    expected = linear.jetfire_triton_linear(F.gelu(value), None, bias, prequantized_weight=packed, mode=mode)
    calls = []

    def get_weight():
        calls.append(True)
        return packed

    def unexpected(*args, **kwargs):
        pytest.fail("The linear consumer tried to requantize its input")

    with monkeypatch.context() as local:
        local.setattr(linear, "triton_quantize_block_int8_2d", unexpected)
        local.setattr(reference, "quantize_block_int8_2d", unexpected)
        result = jetfire_triton_prequantized_linear(
            *payload, bias, prequantized_weight=get_weight if provider else packed, mode=mode,
        )
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    dy = torch.randn_like(expected)
    dx = torch.autograd.grad(result, value, dy)[0]
    target = torch.autograd.grad(expected, value, dy)[0]
    torch.testing.assert_close(dx, target, atol=0, rtol=0)
    assert len(calls) == (2 if provider else 0)


def _attach(modules, *, fp32=False):
    network = nn.Module()
    adapters = []
    for index, module in enumerate(modules):
        adapter = LoRAModule(f"plain_{index}", module, lora_dim=4, alpha=4, multiplier=0.75)
        adapter.fp32_compute = fp32
        adapter.apply_to()
        with torch.no_grad():
            adapter.lora_up.weight.normal_(std=0.04 * (index + 1))
        adapters.append(adapter)
    network.unet_loras = nn.ModuleList(reversed(adapters))
    return network


@pytest.mark.parametrize("count,fp32", [(0, False), (1, False), (1, True), (2, False), (2, True)])
@pytest.mark.parametrize("length", [37, 2056])
def test_plain_and_stacked_lora(count, fp32, length):
    model = nn.Sequential(nn.Linear(32, 32)).requires_grad_(False)
    network = _attach([model[0]] * count, fp32=fp32)
    apply_jetfire_to_training_model(model, network, scope="all")
    assert consumer_mode(model[0]) == (True, bool(count))
    source = torch.randn(1, length, 32, requires_grad=True)
    payload = gelu(source, write_fp=bool(count))
    actual = invoke_jetfire_prequantized(model[0], *payload, "e8m0")
    expected = model(F.gelu(source))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    targets = (source, *network.parameters())
    dy = torch.randn_like(actual)
    gradients = torch.autograd.grad(actual, targets, dy)
    assert all(value.count_nonzero() for value in gradients)
    _assert_grads(gradients, torch.autograd.grad(expected, targets, dy), atol=0, rtol=0)


def test_unsupported_adapter_fallback():
    from networks.lora_modules.dora import DoRALoRAModule

    layer = nn.Linear(32, 32).requires_grad_(False)
    adapter = DoRALoRAModule("dora", layer)
    adapter.apply_to()
    assert consumer_mode(layer) == (False, True)
    source = torch.randn(3, 32, requires_grad=True)
    payload = gelu(source)
    torch.testing.assert_close(invoke_jetfire_prequantized(layer, *payload, "e8m0"), layer(F.gelu(source)))
    trainable = JetfireTritonLinear(torch.randn(32, 32), trainable=True)
    assert consumer_mode(trainable) == (False, True)


def test_hydra_in_mixed_qkv_uses_original_route():
    from library.models.moss_image.math import _Block
    from networks.lora_modules.hydra import HydraLoRAModule

    block = _Block(32, 64, 2).requires_grad_(False)
    adapter = HydraLoRAModule("hydra", block.proj["k"], num_experts=2, expert_init_std=0.03)
    adapter.apply_to()
    network = nn.Module()
    network.unet_loras = nn.ModuleList([adapter])
    apply_jetfire_to_training_model(block, network, scope="all")
    assert consumer_mode(block.proj["k"]) == (False, True)
    source = torch.randn(2, 37, 32, requires_grad=True)
    modulation = torch.randn(2, 6, 32)
    rope = torch.randn(1, 37, 16)
    targets = (source, adapter.lora_down.weight, adapter.lora_up_weight)
    expected = block(source, rope, modulation)
    expected_grads = torch.autograd.grad(expected.square().mean(), targets)
    apply_jetfire_fused_nonlinear(block)
    assert block._jetfire_qkv_ok and block._jetfire_qkv_fp
    actual = block(source, rope, modulation)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual_grads = torch.autograd.grad(actual.square().mean(), targets)
    assert all(value.count_nonzero() for value in actual_grads)
    _assert_grads(actual_grads, expected_grads)


@pytest.mark.parametrize("fp32", _BOOL)
def test_fp16_master_lora(fp32):
    model = nn.Sequential(nn.Linear(32, 32, dtype=torch.float16)).requires_grad_(False)
    network = _attach([model[0], model[0]], fp32=fp32)
    apply_jetfire_to_training_model(model, network, scope="all")
    source = torch.randn(1, 39, 32, dtype=torch.float16, requires_grad=True)
    carrier, codes, scales = gelu(source)
    output = invoke_jetfire_prequantized(model[0], carrier, codes, scales, "e8m0")
    expected = model(carrier)
    targets = (carrier, *network.parameters())
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    _assert_grads(torch.autograd.grad(output.sum(), targets), torch.autograd.grad(expected.sum(), targets),
                  atol=0, rtol=0)


@pytest.mark.parametrize("leading", [(2, 37), (1, 1, 65, 1)])
@pytest.mark.parametrize("train_hidden,train_weight", [(True, True), (True, False), (False, True)])
def test_rank16_up_add(leading, train_hidden, train_weight):
    base = torch.randn(*leading, 67, dtype=torch.bfloat16, requires_grad=True)
    hidden = torch.randn(*leading, 16, dtype=torch.bfloat16, requires_grad=train_hidden)
    weight = torch.randn(67, 16, dtype=torch.bfloat16, requires_grad=train_weight)
    targets = tuple(value for value in (base, hidden, weight) if value.requires_grad)
    actual = torch.ops.dragon_jetfire._lora_up_add.default(base, hidden, weight)
    expected = base + F.linear(hidden, weight)
    dy = torch.randn(*leading, 134, dtype=torch.bfloat16)[..., ::2]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    _assert_grads(torch.autograd.grad(actual, targets, dy), torch.autograd.grad(expected, targets, dy),
                  atol=0, rtol=0)
    with pytest.raises(ValueError, match="rank-16"):
        torch.ops.dragon_jetfire._lora_up_add.default(base, hidden[..., :8], weight)


@pytest.mark.parametrize("packed", _BOOL)
def test_dynamic_norm_optional_arguments(packed):
    layer = JetfireTritonLinear(torch.randn(33, 65), mode=_MODES[0])

    def forward(source, scale, shift, ids):
        payload = norm(source, scale=scale, shift=shift, sample_ids=ids, is_layernorm=True, write_fp=False)
        return layer.forward_prequantized(*payload, "e8m0")

    compiled = torch.compile(forward, backend="aot_eager", dynamic=True, fullgraph=True)
    for rows in (37, 65):
        source = torch.randn(1, rows, 65, requires_grad=True)
        ids = torch.arange(rows, dtype=torch.int32) % 2 if packed else None
        scale = torch.randn(2, 65, requires_grad=True) if packed else None
        shift = torch.randn(2, 65, requires_grad=True) if packed else None
        args = (source, scale, shift, ids)
        targets = args[:3] if packed else args[:1]
        expected, actual = forward(*args), compiled(*args)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        _assert_grads(torch.autograd.grad(actual.sum(), targets), torch.autograd.grad(expected.sum(), targets),
                      atol=0, rtol=0)


def test_anima_probe_and_fp32_bypass(monkeypatch, tmp_path):
    from library.quantization import jetfire_fused_wiring as wiring
    from library.runtime.peak_probe import PeakProbe

    block, _, inputs = _mini("anima", False, False)
    expected = block(*inputs)
    apply_jetfire_fused_nonlinear(block)

    def unexpected(*args, **kwargs):
        pytest.fail("Anima must bypass fusion while probing or forcing FP32")

    monkeypatch.setattr(wiring, "anima_norm", unexpected)
    monkeypatch.setattr(wiring, "anima_mlp", unexpected)
    torch.testing.assert_close(block(*inputs, use_fp32=True), expected, atol=0, rtol=0)
    block.fp32_residual = True
    torch.testing.assert_close(block(*inputs), expected, atol=0, rtol=0)
    block.fp32_residual = False
    path = tmp_path / "ops.jsonl"
    block._peak_probe = PeakProbe(str(path), level="ops")
    block._peak_probe.begin_step(0, device="cpu")
    torch.testing.assert_close(block(*inputs), expected, atol=0, rtol=0)
    block._peak_probe.end_step(device="cpu")
    assert "block_exit" in path.read_text()


@pytest.mark.parametrize("kind", _PRODUCERS)
def test_aot_fullgraph_linear(kind):
    layer = JetfireTritonLinear(torch.randn(39, 65), mode=_MODES[0])
    inputs = _inputs(37, 65)

    def forward(*values):
        payload = _case(kind, values, "fp32", False)
        return layer.forward_prequantized(*payload, "fp32")

    expected = forward(*inputs)
    actual = torch.compile(forward, backend="aot_eager", fullgraph=True)(*inputs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    dy = torch.randn_like(expected)
    _assert_grads(torch.autograd.grad(actual, inputs, dy, allow_unused=True),
                  torch.autograd.grad(expected, inputs, dy, allow_unused=True), atol=0, rtol=0)


def _mini(family, with_lora, checkpointing):
    torch.random.default_generator.manual_seed(394)
    if family == "anima":
        from library.anima.models import Block
        from networks.attention_dispatch import AttentionParams

        block = Block(32, 32, 2, mlp_ratio=2.0)
        block.mlp.layer1_checkpointing = checkpointing
        block.mlp_checkpointing = checkpointing
        args = (torch.randn(2, 1, 5, 7, 32), torch.randn(2, 1, 32), torch.randn(2, 17, 32), AttentionParams("torch"))
        modules = (block.self_attn.qkv_proj, block.cross_attn.q_proj, block.mlp.layer1, block.mlp.layer2)
    elif family.startswith("moss"):
        from library.models.moss_image.math import _Block

        block = _Block(32, 64, 2)
        packed = family == "moss_packed"
        spans = ((0, 11), (11, 37)) if packed else None
        rope = torch.cat((torch.zeros(1, 37, 8), torch.ones(1, 37, 8)), -1)
        args = (torch.randn(1 if packed else 2, 37, 32), rope, torch.randn(2, 6, 32), spans)
        modules = (block.proj["q"], block.proj["ffn_up_gate"], block.proj["ffn_down"])
    else:
        from library.models.krea2_raw.dit import SingleStreamBlock

        block = SingleStreamBlock(64, 4, 2, kvheads=2)
        block.mlp.gradient_checkpointing = checkpointing
        args = (torch.randn(2, 65, 64), torch.randn(2, 1, 384), None)
        modules = (block.attn.wq, block.attn.gate, block.mlp.gate, block.mlp.down)
    block.gradient_checkpointing = checkpointing
    block.requires_grad_(False)
    network = _attach(modules if with_lora else ())
    root = nn.Module()
    root.blocks = nn.ModuleList([block])
    apply_jetfire_to_training_model(root, network, fused_nonlinear=False)
    assert not getattr(block, "_jetfire_fused_enabled", False)
    inputs = tuple(value.requires_grad_() if isinstance(value, torch.Tensor) else value for value in args)
    return block, network, inputs


def _block_pass(forward, network, inputs):
    result = forward(*inputs)
    targets = tuple(value for value in inputs if isinstance(value, torch.Tensor)) + tuple(network.parameters())
    grads = torch.autograd.grad(result.square().mean(), targets)
    assert all(grad.isfinite().all() and grad.count_nonzero() for grad in grads)
    return result.detach(), grads


@pytest.mark.parametrize("family,producers", [("anima", 4), ("moss", 3), ("moss_packed", 3), ("krea", 3)])
@pytest.mark.parametrize("with_lora", _BOOL)
@pytest.mark.parametrize("checkpointing", _BOOL)
def test_real_blocks(family, producers, with_lora, checkpointing):
    block, network, inputs = _mini(family, with_lora, checkpointing)
    expected, expected_grads = _block_pass(block, network, inputs)
    summary = apply_jetfire_fused_nonlinear(block)
    assert summary.fused_producers == producers
    assert summary.write_fp_producers == (producers if with_lora else 0)
    actual, actual_grads = _block_pass(block, network, inputs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    _assert_grads(actual_grads, expected_grads, atol=2e-7, rtol=1e-4)


def test_checkpointed_anima_fullgraph():
    block, network, inputs = _mini("anima", True, True)
    apply_jetfire_fused_nonlinear(block)
    expected, expected_grads = _block_pass(block, network, inputs)
    explanation = torch._dynamo.explain(block)(*inputs)
    assert explanation.graph_count == 1 and explanation.graph_break_count == 0, explanation.break_reasons
    targets = [node.target for graph in explanation.graphs[0].modules() if isinstance(graph, torch.fx.GraphModule)
               for node in graph.graph.nodes]
    assert targets.count(torch.ops.dragon_jetfire.prequantized_linear_forward.default) == 4
    assert targets.count(torch.ops.dragon_jetfire.fused_gelu_quant_fwd.default) == 1
    compiled = torch.compile(block, backend="aot_eager", fullgraph=True)
    actual, actual_grads = _block_pass(compiled, network, inputs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    _assert_grads(actual_grads, expected_grads, atol=1e-7, rtol=1e-5)


def test_qkv_single_quantization_and_partial_fanout(monkeypatch):
    from library.quantization.jetfire_fused_wiring import moss_norm, project

    block, _, inputs = _mini("moss", False, False)
    source, _, mod, _ = inputs
    shift, scale = mod[:, 0], mod[:, 1]
    quantize = reference.quantize_block_int8_2d
    calls = []

    def count(value, **kwargs):
        calls.append(value.shape)
        return quantize(value, **kwargs)

    monkeypatch.setattr(reference, "quantize_block_int8_2d", count)
    expected = block.norm1(source) * (1 + scale[:, None]) + shift[:, None]
    projections = tuple(block.proj[key] for key in ("q", "k", "v"))
    baseline = [module(expected) for module in projections]
    assert len(calls) == 3
    calls.clear()
    apply_jetfire_fused_nonlinear(block)
    payload = moss_norm(block, source, block.norm1, scale, shift, source.dtype, None, "qkv")
    assert not block._jetfire_qkv_fp
    actual = [project(module, payload) for module in projections]
    assert calls == [source.shape]
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    block.proj["k"] = nn.Linear(32, 32)
    with pytest.raises(RuntimeError, match="changed after Jetfire"):
        project(block.proj["k"], payload)
    apply_jetfire_fused_nonlinear(block)
    payload = moss_norm(block, source, block.norm1, scale, shift, source.dtype, None, "qkv")
    assert block._jetfire_qkv_fp
    torch.testing.assert_close(project(block.proj["k"], payload), block.proj["k"](expected))


def test_cli_bootstrap_and_compat():
    from library.anima.models import GPT2FeedForward
    from library.training.bootstrap import TrainingBootstrap
    from library.training.cli_args import add_dit_training_arguments
    from library.training.compat_matrix import check_training_compat

    parser = argparse.ArgumentParser()
    add_dit_training_arguments(parser)
    assert parser.parse_args([]).jetfire_fused_nonlinear is False
    assert parser.parse_args(["--no-jetfire_fused_nonlinear"]).jetfire_fused_nonlinear is False
    args = parser.parse_args(["--jetfire_fused_nonlinear", "--base_compute", "w8a8_jetfire", "--jetfire_scope", "all"])
    assert args.jetfire_fused_nonlinear is True
    invalid = {"base_compute": "jetfire", "jetfire_fused_nonlinear": "false"}
    result = check_training_compat(invalid, cuda_available=False, unverified_policy="allow")
    assert [issue.code for issue in result.errors] == ["invalid_jetfire_fused_nonlinear"]
    model = GPT2FeedForward(32, 64)
    assert TrainingBootstrap.maybe_apply_jetfire_base(args, nn.Module(), unet=model)
    assert model._jetfire_fused_enabled and model._jetfire_layer2_ok


def test_rebind_after_lora_installation():
    from library.anima.models import GPT2FeedForward

    model = GPT2FeedForward(32, 64).requires_grad_(False)
    apply_jetfire_to_training_model(model, nn.Module(), scope="all", fused_nonlinear=True)
    assert not model._jetfire_layer2_fp
    adapter = _attach([model.layer2]).unet_loras[0]
    source = torch.randn(35, 32, requires_grad=True)
    with pytest.raises(RuntimeError, match="changed after Jetfire"):
        model(source)
    apply_jetfire_fused_nonlinear(model)
    assert model._jetfire_layer2_fp
    result = model(source)
    expected = model.layer2(F.gelu(model.layer1(source)))
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    gradients = torch.autograd.grad(result.sum(), (source, *adapter.parameters()))
    assert all(grad.count_nonzero() for grad in gradients)


@pytest.mark.parametrize("fused", _BOOL)
def test_partial_adapter_registry_preserves_predecessor(fused):
    from library.anima.models import GPT2FeedForward

    model = GPT2FeedForward(32, 64).requires_grad_(False)
    first = _attach([model.layer2])
    second = _attach([model.layer2])
    summary = apply_jetfire_to_training_model(model, second, scope="all", fused_nonlinear=fused)
    assert summary.lora_patched == 2 and model.layer2._jetfire_adapters == (
        first.unet_loras[0], second.unet_loras[0],
    )
    source = torch.randn(37, 32, requires_grad=True)
    gradients = torch.autograd.grad(model(source).sum(), (source, *first.parameters(), *second.parameters()))
    assert all(grad.count_nonzero() for grad in gradients)


def test_rebind_with_activation_hook_disables_gelu():
    block, _, inputs = _mini("anima", False, False)
    apply_jetfire_fused_nonlinear(block)
    handle = block.mlp.activation.register_forward_hook(lambda module, args, result: -result)
    try:
        apply_jetfire_fused_nonlinear(block)
        assert not block.mlp._jetfire_layer2_ok
        hidden = inputs[0]
        expected = block.mlp.layer2(-F.gelu(block.mlp.layer1(hidden)))
        torch.testing.assert_close(block.mlp(hidden), expected, atol=0, rtol=0)
    finally:
        handle.remove()


@pytest.mark.parametrize("mode", _MODES)
def test_swap_reloads_different_slot_on_backward(mode):
    value = torch.randn(5, 32, requires_grad=True)
    payload = gelu(value, write_fp=False)
    initial = JetfireTritonLinear(torch.eye(32), mode=mode)
    restored = JetfireTritonLinear(-torch.eye(32), mode=mode)
    slot = [initial.packed_weight]
    output = jetfire_triton_prequantized_linear(*payload, prequantized_weight=lambda: slot[0], mode=mode)
    torch.testing.assert_close(output, initial(F.gelu(value)), atol=0, rtol=0)
    slot[0] = restored.packed_weight
    expected = restored(F.gelu(value))
    _assert_grads(torch.autograd.grad(output.sum(), value), torch.autograd.grad(expected.sum(), value), atol=0, rtol=0)


def test_invalid_producer_and_backward_inputs():
    source = torch.randn(33, 65)
    with pytest.raises(ValueError, match="even"):
        situ(source)
    with pytest.raises(ValueError, match="identical"):
        swiglu(source, source[:, :-1])
    with pytest.raises(ValueError, match="shift requires scale"):
        norm(source, shift=source)
    with pytest.raises(ValueError, match="sample ID"):
        norm(source, scale=source, shift=source, sample_ids=torch.zeros(32, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="Invalid modulation"):
        norm(source, scale=source, shift=source, sample_ids=torch.full((33,), -1, dtype=torch.int32))
    ops = torch.ops.dragon_jetfire
    with pytest.raises(ValueError, match="shape and device"):
        ops.fused_gelu_quant_bwd.default(source[:5], source, "none")
    with pytest.raises(ValueError, match="shape and device"):
        ops.fused_swiglu_quant_bwd.default(source[:5], source, source)
    with pytest.raises(ValueError, match="shape and device"):
        ops.fused_situ_glu_quant_bwd.default(source, source[:, :-1])
    with pytest.raises(ValueError, match="statistics"):
        ops.fused_norm_mod_quant_bwd.default(source, source, None, None, None, torch.ones(34), None, None, 1, "float")
    with pytest.raises(ValueError, match="codes"):
        JetfireTritonLinear(torch.randn(32, 65)).forward_prequantized(
            source, torch.zeros(33, 65, dtype=torch.int8), torch.zeros(2, 3, dtype=torch.uint8), "e8m0",
        )
    with pytest.raises(ValueError, match="codes"):
        ops.linear_backward.default(
            source, torch.zeros(1, 1, dtype=torch.int8), torch.ones(3, 1), None, 65, 32, "fp32", _MODES[0], "fp32",
        )
    with pytest.raises(ValueError, match="32-bit"):
        linear._check_gemm_offsets(source, source, 65537, 32768)


@pytest.mark.parametrize("layernorm", _BOOL)
@pytest.mark.parametrize("rounding", ["float", "input", "affine"])
def test_norm_scale_only_without_shift(layernorm, rounding):
    torch.random.default_generator.manual_seed(412)
    source = torch.randn(2, 37, 65, requires_grad=True)
    weight = torch.randn(65, requires_grad=True)
    bias = torch.randn(65, requires_grad=True) if layernorm else None
    scale = torch.randn(2, 1, 65, requires_grad=True)
    carrier, codes, scales = norm(
        source, weight, bias, scale=scale, shift=None, is_layernorm=layernorm, rounding=rounding,
    )
    if layernorm:
        normalized = F.layer_norm(source.float(), (65,), eps=1e-6)
    else:
        normalized = source.float() * torch.rsqrt(source.float().square().mean(-1, keepdim=True) + 1e-6)
    if rounding == "input":
        normalized = normalized.to(source.dtype)
    normalized = normalized * weight
    if bias is not None:
        normalized = normalized + bias
    if rounding == "affine":
        normalized = normalized.to(source.dtype)
    expected = normalized * (1 + scale)
    torch.testing.assert_close(carrier, expected, atol=0, rtol=0)
    packed_ref = pack_reference_to_triton(reference.quantize_block_int8_2d(expected, scale_format="e8m0"))
    assert torch.equal(codes, packed_ref.codes) and torch.equal(scales, packed_ref.scales)
    targets = (source, weight, scale) + ((bias,) if bias is not None else ())
    dy = torch.randn_like(expected)
    _assert_grads(torch.autograd.grad(carrier, targets, dy), torch.autograd.grad(expected, targets, dy))


def test_project_shared_input_quantizes_once_and_matches_outputs(monkeypatch):
    torch.random.default_generator.manual_seed(512)
    model = nn.ModuleDict({
        "q": nn.Linear(64, 64, bias=False),
        "k": nn.Linear(64, 64, bias=True),
        "v": nn.Linear(64, 64, bias=False),
    }).requires_grad_(False)
    network = _attach([model["q"], model["k"]])
    apply_jetfire_to_training_model(model, network, scope="all", pack_device="cpu")
    assert isinstance(model["v"], JetfireTritonLinear)
    source = torch.randn(2, 37, 64, requires_grad=True)
    modules = (model["q"], model["k"], model["v"])
    expected = tuple(module(source) for module in modules)
    targets = (source, *network.parameters())
    expected_grads = torch.autograd.grad(sum(out.square().mean() for out in expected), targets)

    quant_calls = []
    orig_quantize = reference.quantize_block_int8_2d

    def count_quantize(tensor, *args, **kwargs):
        quant_calls.append(tuple(tensor.shape))
        return orig_quantize(tensor, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(reference, "quantize_block_int8_2d", count_quantize)
        actual = project_shared_input(modules, source)
    assert len(quant_calls) == 1
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref, atol=0, rtol=0)
    actual_grads = torch.autograd.grad(sum(out.square().mean() for out in actual), targets)
    _assert_grads(actual_grads, expected_grads, atol=0, rtol=0)


def test_shared_input_preserves_preexisting_projection_hooks():
    layers = nn.ModuleList(nn.Linear(32, 32) for _ in range(4)).requires_grad_(False)
    x = torch.randn(17, 32)
    with layers[0].register_forward_hook(lambda _module, _args, result: result + 3):
        summary = apply_jetfire_to_training_model(layers, nn.Module(), scope="all")
        assert summary.module_replaced == 3 and type(layers[0]) is nn.Linear
        expected = tuple(layer(x) for layer in layers)
        torch.testing.assert_close(project_shared_input(layers, x), expected, atol=0, rtol=0)
        with layers[1].register_forward_hook(lambda _module, _args, result: -result):
            with pytest.raises(RuntimeError, match="changed after Jetfire"):
                project_shared_input(layers, x)
            apply_jetfire_fused_nonlinear(layers)
            expected = tuple(layer(x) for layer in layers)
            torch.testing.assert_close(project_shared_input(layers, x), expected, atol=0, rtol=0)


@pytest.mark.parametrize("scale_format", ["e8m0", "fp32"])
def test_shared_input_dynamic_fullgraph(scale_format):
    layers = nn.ModuleList(nn.Linear(32, 64) for _ in range(3)).requires_grad_(False)
    apply_jetfire_to_training_model(layers, nn.Module(), scope="all", scale_format=scale_format)
    graphs = []

    def capture(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(project_shared_input, backend=capture, fullgraph=True, dynamic=True)
    for length in (37, 65):
        x = torch.randn(2, length, 32, requires_grad=True)
        expected = tuple(layer(x) for layer in layers)
        actual = compiled(layers, x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        dy = tuple(torch.randn_like(y) for y in expected)
        torch.testing.assert_close(torch.autograd.grad(actual, x, dy), torch.autograd.grad(expected, x, dy))
    for graph in graphs:
        targets = [node.target for node in graph.graph.nodes]
        assert targets.count(torch.ops.dragon_jetfire.quantize_shared.default) == 1
        assert targets.count(torch.ops.dragon_jetfire.prequantized_linear_forward.default) == 3


def test_jetfire_triton_linear_lora_fast_path_hooks():
    torch.random.default_generator.manual_seed(613)
    base = JetfireTritonLinear(torch.randn(64, 64), bias=torch.randn(64), scale_format="e8m0")
    adapter = LoRAModule("direct_jf", base, lora_dim=8, alpha=8, multiplier=0.5)
    adapter.apply_to()
    with torch.no_grad():
        adapter.lora_up.weight.normal_(std=0.05)
    assert consumer_mode(base) == (True, True)
    assert callable(getattr(base, "_jetfire_fused_lora_forward", None))
    assert callable(getattr(base, "_jetfire_prequant_fused_lora_forward", None))
    source = torch.randn(2, 19, 64, requires_grad=True)
    expected = base(source)
    payload = gelu(source, write_fp=True)
    actual = invoke_jetfire_prequantized(base, *payload, "e8m0")
    torch.testing.assert_close(actual, base(F.gelu(source)), atol=0, rtol=0)
    assert expected.shape == (2, 19, 64)


def test_channel_scale_lora_allows_epilogue_fusion():
    base = nn.Linear(64, 64, bias=False)
    cal = torch.rand(64) + 0.5
    adapter = LoRAModule("cs_lora", base, lora_dim=8, alpha=8, channel_scale=cal)
    assert adapter._has_channel_scale
    x = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    prepared = adapter._prepare_fused_epilogue_inputs(x)
    assert prepared is not None
    lx, up_w = prepared
    assert lx.shape == (2, 16, 8) and up_w.dtype == torch.bfloat16


@pytest.mark.parametrize("rounding", ["input", "affine"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_norm_preserves_family_rounding(dtype, rounding):
    source = torch.tensor([[1.0, 1.65625]], dtype=dtype, requires_grad=True)
    weight = torch.tensor([1.125, 0.875], dtype=dtype if rounding == "input" else torch.float32, requires_grad=True)
    bias = torch.tensor([-0.8203125, 0.5], dtype=weight.dtype, requires_grad=True)
    scale = torch.tensor([[0.125, -0.25]], dtype=dtype, requires_grad=True)
    shift = torch.tensor([[0.5, 0.25]], dtype=dtype, requires_grad=True)
    args = (source, weight, bias, scale, shift)
    carrier, codes, scales = norm(*args, rounding=rounding)
    if rounding == "input":
        normalized = (source.float() * torch.rsqrt(source.float().square().mean(-1, keepdim=True) + 1e-6)).to(dtype)
    else:
        normalized = F.rms_norm(source.float(), (source.shape[-1],), eps=1e-6)
    affine = (normalized * weight + bias).to(dtype)
    expected = affine * (1 + scale) + shift
    torch.testing.assert_close(carrier, expected, rtol=0, atol=0)
    packed = pack_reference_to_triton(reference.quantize_block_int8_2d(expected, scale_format="e8m0"))
    assert torch.equal(codes, packed.codes) and torch.equal(scales, packed.scales)
    actual_grads = torch.autograd.grad(carrier.sum(), args)
    expected_grads = torch.autograd.grad(expected.sum(), args)
    torch.testing.assert_close(actual_grads[3], expected_grads[3], rtol=0, atol=0)
    _assert_grads(actual_grads, expected_grads)


@pytest.mark.parametrize("family", ["anima", "moss", "krea"])
def test_norm_hooks_keep_original_behavior(family):
    block, network, inputs = _mini(family, False, False)
    module = getattr(block, {"anima": "layer_norm_self_attn", "moss": "norm1", "krea": "prenorm"}[family])
    handle = module.register_forward_hook(lambda module, args, out: out * 0.125)
    try:
        expected = _block_pass(block, network, inputs)
        apply_jetfire_fused_nonlinear(block)
        actual = _block_pass(block, network, inputs)
        torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
        _assert_grads(actual[1], expected[1])
    finally:
        handle.remove()


def test_krea_qkv_checkpoint_non_aligned_chunks():
    from library.models.krea2_raw.dit import SingleStreamBlock

    block = SingleStreamBlock(32, 2, 2).requires_grad_(False)
    block.enable_gradient_checkpointing()
    apply_jetfire_to_training_model(block, nn.Module(), scope="all")
    source = torch.randn(1, 2052, 32, requires_grad=True)
    vec = torch.randn(1, 1, 192, requires_grad=True)
    expected = block(source, vec, None)
    targets = (source, vec)
    expected_grads = torch.autograd.grad(expected.mean(), targets)
    apply_jetfire_fused_nonlinear(block)
    actual = block(source, vec, None)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    _assert_grads(torch.autograd.grad(actual.mean(), targets), expected_grads)


def test_benchmark_matrix_and_cli():
    from scripts.quantization.bench_jetfire_fused_nonlinear import (
        COMPILED, EAGER, SHAPES, _cases, _compare, _probe, parse_args,
    )

    args = parse_args(["--device", "cuda"])
    cases = list(_cases(args))
    assert len(cases) == 9
    assert ("anima", "block", EAGER + COMPILED) in cases
    source = _probe(torch.randn(257, 513))
    assert 1 < source.numel() <= 65536
    metrics = _compare({"output": source * 2}, {"output": source})
    assert metrics["output"]["relative_l2"] == 1
    with pytest.raises(FloatingPointError):
        _compare({"dx": torch.zeros_like(source)}, {"dx": source})
    assert SHAPES == {"anima": (4200, 2048, 8192), "moss": (4096, 3072, 16384), "krea2": (4200, 6144, 16384)}
    with pytest.raises(SystemExit):
        parse_args(["--device", "cpu"])
    with pytest.raises(SystemExit):
        parse_args(["--device", "cuda", "--iters", "0"])


@pytest.fixture(scope="module")
def assemble():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    resources = {}

    def compile_kernel(kernel, constants, *, absent=(), warps=4, types=None, aligned=()):
        pointer_types = {
            "Q": "*i8", "S": "*u8" if constants.get("IS_E8M0") else "*fp32", "SAMPLE_IDS": "*i32",
            "RSTD": "*fp32", "MEAN": "*fp32", "DW": "*fp32", "DB": "*fp32", "DSCALE": "*fp32", "DSHIFT": "*fp32",
            "M": "i32", "N": "i32", "K": "i32", "D": "i32", "SEQ_LEN": "i32", "NUMEL": "i32", "EPS": "fp32",
            **(types or {}),
        }
        constexprs = {**constants, **dict.fromkeys(absent)}
        if "K128" in kernel.arg_names:
            constexprs.setdefault("K128", False)
        if "ROUND_INPUT" in kernel.arg_names:
            constexprs.setdefault("ROUND_INPUT", False)
            constexprs.setdefault("ROUND_AFFINE", False)
        signature = {
            name: "constexpr" if name in constexprs else pointer_types.get(name, "*bf16")
            for name in kernel.arg_names
        }
        attrs = {
            (index,): [["tt.divisibility", 16]]
            for index, (name, dtype) in enumerate(signature.items()) if dtype.startswith("*") or name in aligned
        }
        compiled = triton_compile(
            ASTSource(kernel, signature, constexprs=constexprs, attrs=attrs),
            target=GPUTarget("cuda", 86, 32),
            options={"num_warps": warps, "ptx_options": "--warn-on-spills --warning-as-error",
                     "enable_fp_fusion": not (constants.get("ROUND_INPUT") or constants.get("ROUND_AFFINE"))
                     if "WRITE_FP" in constants else True,
                     "debug": constants.get("CHECK_FINITE", False)},
        )
        ptx = compiled.asm["ptx"]
        assert ".target sm_86" in ptx
        assert not re.search(r"\.local\b", ptx)
        assert compiled.asm["cubin"].startswith(b"\x7fELF")
        assert compiled.metadata.shared <= 49152
        if "WRITE_FP" in constants:
            parameters = [name for name in kernel.arg_names if name not in constexprs]
            carrier_param = f"[{kernel.__name__}_param_{parameters.index('Y')}]"
            assert (carrier_param in ptx) == constants["WRITE_FP"]
        resources.setdefault((kernel.__name__, constants.get("BLOCK_K")), []).append(compiled.metadata.shared)

    yield compile_kernel
    for (name, block), sizes in resources.items():
        print(f"{name} BLOCK_K={block} variants={len(sizes)} shared={min(sizes)}..{max(sizes)}")


@pytest.mark.parametrize("kind", ["gelu", "swiglu", "situ_glu"])
def test_sm86_elementwise(assemble, kind):
    from library.quantization import _jetfire_fused_nonlinear_kernels as kernels

    forward = getattr(kernels, f"_fused_{kind}_quantize_block_int8_2d_kernel")
    backward = getattr(kernels, f"_fused_{kind}_bwd_kernel")
    for options in ({"APPROX_TANH": True}, {"APPROX_TANH": False}) if kind == "gelu" else ({},):
        for shape in ({"K": 8192}, {"K": 67}) if kind == "situ_glu" else ({},):
            assemble(backward, dict(options, **shape, BLOCK=1024))
        for e8m0, write in itertools.product(_BOOL, repeat=2):
            flags = dict(options, ROW_TILES=1, COL_TILES=4, IS_E8M0=e8m0, WRITE_FP=write, CHECK_FINITE=False)
            assemble(forward, flags, warps=8)
            assemble(forward, flags, warps=8, aligned=("K",))
            if e8m0:
                assemble(forward, dict(flags, K128=True), warps=8, aligned=("K",))


def test_sm86_rank16_up_add(assemble):
    from library.quantization._jetfire_fused_nonlinear_kernels import _lora_up_add_kernel

    for aligned in ((), ("N",), ("M", "N")):
        assemble(_lora_up_add_kernel, dict(BLOCK_M=64, BLOCK_N=64), aligned=aligned)


@pytest.mark.parametrize("width", _WIDTHS)
def test_sm86_norm_forward(assemble, width):
    from library.quantization import _jetfire_fused_nonlinear_kernels as kernels

    configs = [
        dict(
            D=width, BLOCK_K=128, IS_LAYERNORM=layernorm, HAS_WEIGHT=weight, HAS_BIAS=weight,
            HAS_MOD=mod, HAS_SAMPLE_IDS=packed, WRITE_FP=write, IS_E8M0=True, CHECK_FINITE=False,
        )
        for layernorm, weight, mod, packed, write in itertools.product(_BOOL, repeat=5)
        if mod or not packed
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        kernel = kernels._fused_norm_mod_quantize_block_int8_2d_kernel
        list(pool.map(lambda options: assemble(kernel, options, warps=8), configs))


@pytest.mark.parametrize("block_k", [64, 128])
def test_sm86_norm_streaming(assemble, block_k):
    from library.quantization import _jetfire_fused_nonlinear_kernels as kernels

    for layernorm, packed in itertools.product(_BOOL, repeat=2):
        common = dict(BLOCK_K=block_k, IS_LAYERNORM=layernorm, HAS_WEIGHT=True, HAS_MOD=True, HAS_SAMPLE_IDS=packed)
        for e8m0 in _BOOL:
            constants = dict(common, HAS_BIAS=True, WRITE_FP=True, IS_E8M0=e8m0, CHECK_FINITE=False)
            assemble(kernels._fused_norm_mod_quantize_block_int8_2d_kernel, constants, warps=8)
        assemble(kernels._fused_norm_mod_bwd_dx_kernel, common)
        assemble(kernels._fused_norm_mod_bwd_params_kernel, dict(common, HAS_BIAS=True, ROW_BLOCK=16))


@pytest.mark.parametrize("width", [2048, 3072, 3840, 4096])
def test_sm86_persistent_dx(assemble, width):
    from library.quantization._jetfire_fused_nonlinear_kernels import _norm_mod_bwd_row_kernel

    for layernorm, packed, warps in itertools.product(_BOOL, _BOOL, (4, 8)):
        flags = dict(D=width, BLOCK_D=1 << (width - 1).bit_length(), IS_LAYERNORM=layernorm,
                     HAS_WEIGHT=True, HAS_MOD=True, HAS_SAMPLE_IDS=packed, ROUND_INPUT=not layernorm)
        assemble(_norm_mod_bwd_row_kernel, flags, warps=warps, types={"SAMPLE_IDS": "*i64"})


@pytest.mark.parametrize("family", ["anima", "moss", "moss_packed", "krea2"])
def test_sm86_actual_norm_signatures(assemble, family):
    from library.quantization import _jetfire_fused_nonlinear_kernels as kernels

    layernorm, packed = family == "anima", family == "moss_packed"
    flags = dict(
        IS_LAYERNORM=layernorm, HAS_WEIGHT=not layernorm, HAS_MOD=True, HAS_SAMPLE_IDS=packed,
        ROUND_INPUT=family.startswith("moss"), ROUND_AFFINE=not family.startswith("moss"),
    )
    absent = ([] if packed else ["SAMPLE_IDS"]) + (["WEIGHT"] if layernorm else [])
    types = {"WEIGHT": "*fp32"} if family == "krea2" else {}
    for write in _BOOL:
        assemble(kernels._fused_norm_mod_quantize_block_int8_2d_kernel,
                 dict(flags, BLOCK_K=128, HAS_BIAS=False, IS_E8M0=True, WRITE_FP=write, CHECK_FINITE=False),
                 absent=absent + ["BIAS"], types=types, aligned=("D",), warps=8)
    if family == "krea2":
        assemble(kernels._fused_norm_mod_quantize_block_int8_2d_kernel,
                 dict(flags, BLOCK_K=128, HAS_BIAS=False, HAS_SHIFT=False, IS_E8M0=True, WRITE_FP=True,
                      CHECK_FINITE=False),
                 absent=absent + ["BIAS", "SHIFT"], types=types, aligned=("D",), warps=8)
    absent += [] if layernorm else ["MEAN"]
    if family == "krea2":
        assemble(kernels._fused_norm_mod_bwd_dx_kernel, dict(flags, BLOCK_K=128), absent=absent, types=types)
    else:
        assemble(kernels._norm_mod_bwd_row_kernel, dict(flags, BLOCK_D=2048 if layernorm else 4096),
                 absent=absent, aligned=("D",))
    params = dict(flags, HAS_BIAS=False, BLOCK_K=64, ROW_BLOCK=16 if packed else 64)
    assemble(kernels._fused_norm_mod_bwd_params_kernel, params, absent=absent + ["BIAS", "DW", "DB"], types=types)
    assemble(kernels._fused_norm_mod_bwd_params_kernel, dict(params, HAS_WEIGHT=True, HAS_BIAS=True),
             types=types, aligned=("D",))
