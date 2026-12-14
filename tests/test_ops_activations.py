from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from library.ops.activations import (
    fused_sigmoid_gate_mul,
    fused_situ_glu,
    fused_swiglu,
    fused_swiglu_packed,
)


def _reference(name, values, gate_first=True):
    if name == "swiglu":
        return F.silu(values[0].float()) * values[1].float()
    if name == "packed":
        half = values[0].shape[-1] // 2
        first, second = values[0][..., :half].float(), values[0][..., half:].float()
        gate, up = (first, second) if gate_first else (second, first)
        return F.silu(gate) * up
    if name == "situ":
        half = values[0].shape[-1] // 2
        h, g = values[0][..., :half].float(), values[0][..., half:].float()
        return 4 * torch.tanh(g / 4) * g.sigmoid() * (25 * torch.tanh(h / 25))
    return values[0].float() * values[1].float().sigmoid()


def _call(name, values, gate_first=True):
    if name == "swiglu":
        return fused_swiglu(*values)
    if name == "packed":
        return fused_swiglu_packed(values[0], gate_first)
    if name == "situ":
        return fused_situ_glu(values[0])
    return fused_sigmoid_gate_mul(*values)


def _assert_close(actual, expected, tolerance):
    actual, expected = actual.float(), expected.float()
    rel_l2 = torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected).clamp_min(1e-12)
    assert rel_l2.item() < tolerance


def _compare(name, device, dtype, shape, gate_first=True, partial_index=None):
    torch.manual_seed(31)
    if name in {"packed", "situ"}:
        values = [torch.randn(shape, device=device, dtype=dtype, requires_grad=True)]
    else:
        values = [torch.randn(shape, device=device, dtype=dtype, requires_grad=True) for _ in range(2)]
    if shape[-1] > 1 and name != "packed" and name != "situ":
        values = [value[..., ::2] if value.shape[-1] % 2 == 0 else value for value in values]
    if name in {"packed", "situ"}:
        # A transposed view exercises the custom op's contiguous normalization.
        values[0] = values[0].transpose(0, 1)
    if partial_index is not None:
        values = [value.detach().requires_grad_(index == partial_index) for index, value in enumerate(values)]
    refs = [value.detach().clone().requires_grad_(value.requires_grad) for value in values]
    actual = _call(name, values, gate_first)
    expected = _reference(name, refs, gate_first).to(dtype)
    tolerance = 1e-4 if dtype == torch.float32 else 1e-2
    _assert_close(actual, expected, tolerance)
    grad_out = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, [value for value in values if value.requires_grad], grad_out)
    ref_inputs = [value for value in refs if value.requires_grad]
    expected_grads = torch.autograd.grad(expected, ref_inputs, grad_out.float())
    for got, want in zip(actual_grads, expected_grads):
        _assert_close(got, want.to(dtype), tolerance)


@pytest.mark.parametrize("name", ["swiglu", "packed", "situ", "sigmoid_gate"])
def test_cpu_fallback_forward_backward(name):
    _compare(name, "cpu", torch.float32, (3, 4, 18), gate_first=False)


@pytest.mark.parametrize("name", ["swiglu", "packed", "situ", "sigmoid_gate"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_forward_backward(name, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    _compare(name, "cuda", dtype, (2, 7, 130), gate_first=False)


@pytest.mark.parametrize("gate_first", [True, False])
def test_cuda_packed_large_hidden_dimension(gate_first):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    _compare("packed", "cuda", torch.bfloat16, (2, 256, 32770), gate_first=gate_first)


@pytest.mark.parametrize("name", ["swiglu", "sigmoid_gate"])
@pytest.mark.parametrize("grad_index", [0, 1])
def test_cpu_single_input_gradient(name, grad_index):
    _compare(name, "cpu", torch.float32, (2, 5, 8), partial_index=grad_index)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA memory counters")
@pytest.mark.parametrize("name", ["swiglu", "sigmoid_gate"])
@pytest.mark.parametrize("grad_index", [0, 1])
def test_cuda_single_input_gradient(name, grad_index):
    _compare(name, "cuda", torch.bfloat16, (2, 7, 130), partial_index=grad_index)
    values = [torch.randn(256, 8192, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    target = values[grad_index].requires_grad_()
    upstream = torch.randn_like(target)
    output = _call(name, values)
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    (gradient,) = torch.autograd.grad(output, target, upstream)
    peak = torch.cuda.max_memory_allocated() - baseline
    assert peak <= gradient.nbytes + 1024**2


@pytest.mark.parametrize("name", ["swiglu", "packed", "situ", "sigmoid_gate"])
def test_empty_input(name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if name in {"packed", "situ"}:
        values = [torch.empty(0, 8, device=device, requires_grad=True)]
    else:
        values = [torch.empty(0, 4, device=device, requires_grad=True) for _ in range(2)]
    result = _call(name, values)
    assert result.numel() == 0
    torch.autograd.grad(result.sum(), values)


@pytest.mark.parametrize("name", ["swiglu", "packed", "situ", "sigmoid_gate"])
def test_checkpoint_recomputation_matches(name):
    torch.manual_seed(17)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if name in {"packed", "situ"}:
        source = torch.randn(2, 3, 18, device=device, dtype=dtype, requires_grad=True)
        fn = lambda value: _call(name, [value], gate_first=False)
        inputs = (source,)
    else:
        left = torch.randn(2, 3, 8, device=device, dtype=dtype, requires_grad=True)
        right = torch.randn_like(left, requires_grad=True)
        fn = lambda x, gate: _call(name, [x, gate])
        inputs = (left, right)
    direct = fn(*inputs)
    recomputed = checkpoint(fn, *inputs, use_reentrant=False)
    torch.testing.assert_close(recomputed, direct)
    grads_direct = torch.autograd.grad(direct.float().sum(), inputs, retain_graph=True)
    grads_checkpoint = torch.autograd.grad(recomputed.float().sum(), inputs)
    for actual, expected in zip(grads_checkpoint, grads_direct):
        torch.testing.assert_close(actual, expected)
