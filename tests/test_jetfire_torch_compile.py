"""Jetfire resident custom ops are opaque to Dynamo and AOTAutograd."""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import nullcontext

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from library.quantization import jetfire_triton
from library.quantization.jetfire_block_int8 import block_int8_matmul, quantize_block_int8_2d
from library.quantization.jetfire_wiring import apply_jetfire_to_training_model
from networks.lora_modules.lora import LoRAModule


requires_cuda = pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available(),
    reason="CUDA required",
)
_DENSE = "forward_int8_backward_bf16"
_INT8 = "bidirectional_int8"


def _pack(weight, scale_format):
    return jetfire_triton.pack_reference_to_triton(quantize_block_int8_2d(weight, scale_format=scale_format))


@pytest.fixture
def cpu_matmuls(monkeypatch):
    transpose_right_calls = []

    def quantize(tensor, *, scale_format):
        assert tensor.device.type == "cpu"
        return _pack(tensor, scale_format)

    def matmul(left, right, *, bias=None, dtype=torch.float32, **transpose):
        transpose_right_calls.append(transpose.get("transpose_right", False))
        output = block_int8_matmul(
            jetfire_triton.unpack_triton_to_reference(left),
            jetfire_triton.unpack_triton_to_reference(right),
            **transpose,
        )
        return (output if bias is None else output + bias.float()).to(dtype)

    monkeypatch.setattr(jetfire_triton, "triton_quantize_block_int8_2d", quantize)
    monkeypatch.setattr(jetfire_triton, "triton_block_int8_matmul", matmul)
    return transpose_right_calls


def test_custom_ops_register_on_import_once():
    subprocess.run([sys.executable, "-c", """
import importlib
import sys
import torch
import library.quantization

ops = torch.ops.dragon_jetfire
assert not hasattr(ops, 'linear_forward') and not hasattr(ops, 'linear_backward')
from library.quantization import jetfire_triton

forward, backward = ops.linear_forward.default, ops.linear_backward.default
importlib.reload(jetfire_triton)
assert ops.linear_forward.default is forward and ops.linear_backward.default is backward
assert 'triton' not in sys.modules
"""], check=True)
    ops = torch.ops.dragon_jetfire
    assert str(ops.linear_forward.default._schema) == (
        "dragon_jetfire::linear_forward(Tensor x, Tensor w_codes, Tensor w_scales, Tensor? bias, "
        "Tensor? weight_bf16_for_backward, SymInt out_features, SymInt in_features, str scale_format, "
        "str weight_scale_format, str mode, str backward_scale_format, bool stochastic_rounding=False) -> Tensor"
    )
    assert str(ops.linear_backward.default._schema) == (
        "dragon_jetfire::linear_backward(Tensor grad_output, Tensor? w_codes, Tensor? w_scales, "
        "Tensor? weight_bf16_for_backward, SymInt out_features, SymInt in_features, "
        "str weight_scale_format, str mode, str backward_scale_format, bool stochastic_rounding=False) -> Tensor"
    )


@pytest.mark.parametrize("device, scale_format", [("cpu", "e8m0"), ("meta", "fp32")])
def test_fake_and_meta_report_forward_and_backward_metadata(device, scale_format, monkeypatch):
    def unexpected_kernel(*args, **kwargs):
        pytest.fail("A metadata-only call reached a real kernel")

    monkeypatch.setattr(jetfire_triton, "triton_quantize_block_int8_2d", unexpected_kernel)
    monkeypatch.setattr(jetfire_triton, "triton_block_int8_matmul", unexpected_kernel)
    with FakeTensorMode() if device == "cpu" else nullcontext():
        inputs = torch.empty(2, 3, 65, dtype=torch.bfloat16, device=device, requires_grad=True)
        codes = torch.empty(64, 96, dtype=torch.int8, device=device)
        scales = torch.empty(2, 3, dtype=torch.uint8 if scale_format == "e8m0" else torch.float32, device=device)
        packed = jetfire_triton.PackedBlockInt8Matrix((37, 65), codes, scales, scale_format)
        output = jetfire_triton.jetfire_triton_linear(inputs, None, prequantized_weight=packed, mode=_INT8)
        (gradient,) = torch.autograd.grad(output, inputs, torch.empty_like(output))

    assert output.shape == (2, 3, 37) and gradient.shape == inputs.shape
    assert output.dtype == gradient.dtype == inputs.dtype
    assert output.device == gradient.device == inputs.device


@pytest.mark.parametrize("mode, use_dense_copy", [(_DENSE, False), (_DENSE, True), (_INT8, True)])
def test_resident_only_returns_input_gradient(cpu_matmuls, mode, use_dense_copy):
    rng = torch.Generator().manual_seed(17)
    inputs = torch.randn(3, 2, 65, generator=rng).transpose(0, 1).requires_grad_()
    weight = torch.randn(37, 65, generator=rng)
    bias = torch.randn(37, generator=rng, requires_grad=True)
    packed = _pack(weight, "fp32")
    packed.scales.requires_grad_()
    dense = -weight.bfloat16() if use_dense_copy else None
    auxiliary = (packed.scales, bias)
    if dense is not None:
        auxiliary += (dense.requires_grad_(),)
    args = (inputs, None, bias, "e8m0", packed, dense, mode, "e8m0")
    expected = jetfire_triton.JetfireTritonLinearFunction.apply(*args)
    actual = jetfire_triton.jetfire_triton_linear(
        inputs, None, bias, prequantized_weight=packed, weight_bf16_for_backward=dense,
        mode=mode, backward_scale_format="e8m0",
    )
    dy = torch.randn(expected.shape, generator=rng)
    (expected_dx,) = torch.autograd.grad(expected, inputs, dy)
    dx, *auxiliary_grads = torch.autograd.grad(actual, (inputs, *auxiliary), dy, allow_unused=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(dx, expected_dx, rtol=0, atol=0)
    assert auxiliary_grads == [None] * len(auxiliary)


def test_resident_skips_dx_when_only_bias_requires_grad(cpu_matmuls):
    inputs = torch.ones(2, 3, 65)
    packed = _pack(torch.ones(37, 65), "e8m0")
    bias = torch.zeros(37, requires_grad=True)

    def unexpected_save(tensor):
        pytest.fail("The resident op saved tensors without a requested input gradient")

    with torch.autograd.graph.saved_tensors_hooks(unexpected_save, lambda tensor: tensor):
        output = jetfire_triton.jetfire_triton_linear(inputs, None, bias, prequantized_weight=packed, mode=_INT8)
    output.sum().backward()
    assert bias.grad is None and cpu_matmuls == [True]


@pytest.mark.parametrize("mode", [_DENSE, _INT8])
@pytest.mark.parametrize("path", ["provider", "online"])
def test_provider_and_online_weight_keep_legacy_gradients(cpu_matmuls, path, mode):
    rng = torch.Generator().manual_seed(47)
    inputs = torch.randn(2, 3, 32, generator=rng, requires_grad=True)
    weight = torch.randn(37, 32, generator=rng, requires_grad=True)
    bias = torch.randn(37, generator=rng, requires_grad=True)
    packed = _pack(weight.detach(), "e8m0")
    provider_calls = []

    def provider():
        provider_calls.append(packed)
        return packed

    online = weight if path == "online" else None
    actual = jetfire_triton.jetfire_triton_linear(
        inputs, online, bias, prequantized_weight=provider if online is None else None, mode=mode,
    )
    expected = jetfire_triton.JetfireTritonLinearFunction.apply(
        inputs, online, bias, "e8m0", packed if online is None else None, None, mode, "fp32",
    )
    assert type(actual.grad_fn) is type(expected.grad_fn)
    targets = (inputs, bias) if online is None else (inputs, bias, weight)
    dy = torch.randn(expected.shape, generator=rng)
    actual_grads = torch.autograd.grad(actual, targets, dy)
    expected_grads = torch.autograd.grad(expected, targets, dy)
    torch.testing.assert_close((actual, actual_grads), (expected, expected_grads), rtol=0, atol=0)
    assert len(provider_calls) == (2 if online is None else 0)


class _Block(nn.Module):
    def __init__(self, width, bias):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.proj = nn.Linear(width, width, bias=bias)
        self.out = nn.Linear(width, width, bias=bias)

    def forward(self, hidden):
        return hidden + self.out(F.silu(self.proj(self.norm(hidden))))


def _wired_block(device, dtype, *, mode, scale_format, backward_format, bias, recompute):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        block = _Block(64, bias).requires_grad_(False)
        lora = LoRAModule("proj", block.proj, lora_dim=4, alpha=4)
        lora.apply_to()
        with torch.no_grad():
            lora.lora_up.weight.fill_(0.03125)
    model = nn.Sequential(block).to(device=device, dtype=dtype)
    network = nn.Module()
    network.unet_loras = nn.ModuleList([lora])
    network.to(device=device, dtype=dtype)
    summary = apply_jetfire_to_training_model(
        model, network, mode=mode, scale_format=scale_format, backward_scale_format=backward_format,
        scope="all", pack_device="cpu",
    )
    assert summary.lora_patched == summary.module_replaced == 1

    def checkpointed(inputs):
        return checkpoint(block, inputs, use_reentrant=False)

    return block, checkpointed if recompute else block, lora


def _block_results(forward, adapter, inputs):
    activation = inputs.detach().clone().requires_grad_()
    output = forward(activation)
    grads = torch.autograd.grad(output.float().square().mean(), (activation, *adapter.parameters()))
    assert all(grad.isfinite().all() and grad.count_nonzero() for grad in grads)
    return output.detach(), *grads


def _assert_one_dynamo_graph(forward, inputs):
    from library.quantization._jetfire_cuda_ops import is_jetfire_cuda_loaded
    from networks.lora_modules import base

    # Earlier eager tests may have populated the cache before the first trace.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(base, "_jetfire_triton_helpers", None)
        explanation = torch._dynamo.explain(forward)(inputs.detach().requires_grad_())
    assert explanation.graph_count == 1
    assert explanation.graph_break_count == 0, explanation.break_reasons
    calls = [
        node for module in explanation.graphs[0].modules() if isinstance(module, torch.fx.GraphModule)
        for node in module.graph.nodes if node.target is torch.ops.dragon_jetfire.linear_forward.default
    ]
    lora_calls = [
        node for module in explanation.graphs[0].modules() if isinstance(module, torch.fx.GraphModule)
        for node in module.graph.nodes if node.target is torch.ops.dragon_jetfire.linear_lora_forward.default
    ]
    if inputs.is_cuda and is_jetfire_cuda_loaded():
        assert len(calls) == 1 and len(lora_calls) == 1
    else:
        assert len(calls) == 2 and len(lora_calls) == 0


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("mode, scale_format, backward_format, bias, recompute", [
    pytest.param(_INT8, "e8m0", "fp32", True, True, id="int8-e8m0-checkpoint"),
    pytest.param(_INT8, "fp32", "e8m0", False, False, id="int8-fp32-no-bias"),
    pytest.param(_DENSE, "fp32", "fp32", True, False, id="dense-fp32"),
    pytest.param(_DENSE, "e8m0", "e8m0", False, True, id="dense-e8m0-checkpoint-no-bias"),
])
def test_cpu_block_fullgraph(cpu_matmuls, backend, mode, scale_format, backward_format, bias, recompute):
    torch._dynamo.reset()
    block, forward, lora = _wired_block(
        "cpu", torch.float32, mode=mode, scale_format=scale_format,
        backward_format=backward_format, bias=bias, recompute=recompute,
    )
    inputs = torch.randn(2, 19, 64, generator=torch.Generator().manual_seed(59))
    _assert_one_dynamo_graph(forward, inputs)
    expected = _block_results(block, lora, inputs)
    cpu_matmuls.clear()
    compiled = torch.compile(forward, backend=backend, fullgraph=True, dynamic=True)
    actual = _block_results(compiled, lora, inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    # Eager replays both projections. AOTAutograd only needs the first for SiLU backward.
    expected_forwards = 2
    if recompute:
        expected_forwards += 2 if backend == "eager" else 1
    assert cpu_matmuls.count(True) == expected_forwards
    assert cpu_matmuls.count(False) == (2 if mode == _INT8 else 0)


@requires_cuda
@pytest.mark.parametrize("mode, scale_format, backward_format", [(_INT8, "e8m0", "fp32"), (_DENSE, "fp32", "e8m0")])
def test_cuda_block_inductor_fullgraph(mode, scale_format, backward_format):
    torch._dynamo.reset()
    block, forward, lora = _wired_block(
        "cuda", torch.bfloat16, mode=mode, scale_format=scale_format,
        backward_format=backward_format, bias=True, recompute=True,
    )
    inputs = torch.randn(2, 19, 64, generator=torch.Generator().manual_seed(59)).to("cuda", torch.bfloat16)
    _assert_one_dynamo_graph(forward, inputs)
    expected = _block_results(block, lora, inputs)
    compiled = torch.compile(forward, backend="inductor", fullgraph=True)
    actual = _block_results(compiled, lora, inputs)
    for result, reference in zip(actual, expected, strict=True):
        delta = (result.float() - reference.float()).norm()
        assert delta <= 0.02 * reference.float().norm(), f"Relative L2 error: {delta / reference.float().norm():.6g}"
