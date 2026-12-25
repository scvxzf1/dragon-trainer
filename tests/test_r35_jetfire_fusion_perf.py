"""Jetfire direct inputs and fused LoRA backward layout."""

import os
from collections import Counter

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from library import ops
from library.quantization import apply_jetfire_fused_nonlinear, jetfire_triton as jf
from tests.test_jetfire_fused_nonlinear import _block_pass, _mini


@pytest.mark.parametrize("provider", [False, True])
@pytest.mark.parametrize("prequantized", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
def test_fused_lora_shares_flattened_gradient(monkeypatch, provider, prequantized, transpose):
    opts = dict(generator=torch.Generator().manual_seed(35), dtype=torch.bfloat16)
    x = torch.randn(1, 1, 3, 5, 32, **opts, requires_grad=True)
    hidden = torch.randn(1, 1, 3, 5, 8, **opts, requires_grad=True)
    up = torch.randn(64, 8, **opts, requires_grad=True)
    weight = jf._linear_quantize(torch.randn(64, 32, **opts), scale_format="e8m0")
    options = dict(prequantized_weight=(lambda: weight) if provider else weight, mode="bidirectional_int8")
    # Swapping H/W forces a copy on flatten. Padded rows still admit a view.
    if transpose:
        dy = torch.randn(1, 1, 5, 3, 64, **opts).transpose(2, 3)
    else:
        dy = torch.randn(1, 1, 3, 5, 128, **opts)[..., :64]
    if prequantized:
        packed = jf._linear_quantize(x.detach(), scale_format="e8m0")
        y = jf.jetfire_triton_prequantized_lora_linear(x, packed.codes, packed.scales, hidden, up, **options)
    else:
        y = jf.jetfire_triton_linear_lora(x, hidden, up, **options)
    # Neither the carrier nor its payload is needed by the frozen base backward.
    saved = {t.data_ptr() for t in y.grad_fn.saved_tensors if t is not None}
    assert x.data_ptr() not in saved
    if prequantized:
        assert saved.isdisjoint({packed.codes.data_ptr(), packed.scales.data_ptr()})
    expected = (
        torch.ops.dragon_jetfire.linear_backward.default(
            dy, weight.codes, weight.scales, None, 64, 32, "e8m0", "bidirectional_int8", "fp32", False,
        ),
        dy.reshape(-1, 64).mm(up.detach()).reshape_as(hidden),
        dy.reshape(-1, 64).t().mm(hidden.detach().reshape(-1, 8)),
    )

    matrices = []
    quantize, matmul = jf._linear_quantize, torch.matmul

    def trace_quantize(tensor, **kwargs):
        matrices.append(tensor)
        return quantize(tensor, **kwargs)

    def trace_matmul(left, right):
        if right is up:
            matrices.append(left)
        return matmul(left, right)

    monkeypatch.setattr(jf, "_linear_quantize", trace_quantize)
    monkeypatch.setattr(torch, "matmul", trace_matmul)
    actual = torch.autograd.grad(y, (x, hidden, up), dy)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(matrices) == 2
    assert matrices[0].data_ptr() == matrices[1].data_ptr()
    if not transpose:
        assert matrices[0].data_ptr() == dy.data_ptr()


def test_standalone_lora_up_keeps_batch_shape_and_base_gradient():
    base = torch.randn(2, 3, 32, requires_grad=True)
    hidden = torch.randn(2, 3, 8, requires_grad=True)
    up = torch.randn(32, 8, requires_grad=True)
    dy = torch.randn(3, 2, 32).transpose(0, 1)
    y = torch.ops.dragon_jetfire._lora_up_add_any.default(base, hidden, up)
    actual = torch.autograd.grad(y, (base, hidden, up), dy)
    expected = torch.autograd.grad(base + hidden @ up.t(), (base, hidden, up), dy)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("path,width", [("standalone", 0), ("resident", 64), ("swap", 64)])
def test_flat_lora_hidden_gradient_with_frozen_up(path, width):
    # The epilogue matches row counts. The LoRA branch may already be a matrix.
    cuda = os.getenv("CUDA_VISIBLE_DEVICES") and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    device = "cuda" if cuda else "cpu"
    if cuda:
        jf.ensure_jetfire_cuda_loaded()
    opts = dict(device=device, generator=torch.Generator(device=device).manual_seed(35))
    x = torch.randn(2, 3, 32, **opts, dtype=torch.bfloat16)
    hidden = torch.randn(6, 8, **opts, requires_grad=True)
    up = torch.randn(width, 8, **opts)
    dy = torch.randn(3, 2, width, **opts, dtype=x.dtype).transpose(0, 1)
    if path == "standalone":
        y = torch.ops.dragon_jetfire._lora_up_add_any.default(x.new_zeros(dy.shape), hidden, up)
    else:
        weight = jf._linear_quantize(torch.randn(width, 32, **opts), scale_format="e8m0")
        packed = jf._linear_quantize(x, scale_format="e8m0")
        y = jf.jetfire_triton_prequantized_lora_linear(
            x, packed.codes, packed.scales, hidden, up, mode="bidirectional_int8",
            prequantized_weight=(lambda: weight) if path == "swap" else weight,
        )
    saved = [t for t in y.grad_fn.saved_tensors if t is not None]
    assert len(saved) == 1 and saved[0].data_ptr() == up.data_ptr()
    (dh,) = torch.autograd.grad(y, hidden, dy)
    expected = dy.reshape(6, width).mm(up.bfloat16()).float()
    torch.testing.assert_close(dh, expected, rtol=0, atol=0)


def test_anima_full_recompute_consumes_each_payload_once(monkeypatch):
    monkeypatch.setattr(ops.fusion_config, "_RUNTIME_FUSION_MODE", "auto")
    block, network, inputs = _mini("anima", with_lora=True, checkpointing=False)
    block.gradient_checkpointing = True
    apply_jetfire_fused_nonlinear(block)
    calls = Counter()

    class CountOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            calls[func] += 1
            return func(*args, **(kwargs or {}))

    with CountOps():
        _block_pass(block, network, inputs)
    jetfire = torch.ops.dragon_jetfire
    # One original pass and one block replay. No nested MLP checkpoint or deferred Down.
    assert calls[jetfire._norm_mod_with_stats.default] == 6
    assert calls[jetfire.fused_gelu_quant_fwd.default] == 2
    assert calls[jetfire.prequantized_linear_forward.default] == 8
