from __future__ import annotations

import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import networks.lora_modules.dora as dora_impl
from library.ops.packed_linear import pack_frozen_linears
from networks.lora_modules.dora import DoRALoRAModule


def _trainable_parameters(adapter: DoRALoRAModule):
    return tuple(parameter for parameter in adapter.parameters() if parameter.requires_grad)


def _make_dense_pair(
    out_features: int,
    in_features: int,
    dtype: torch.dtype,
    with_inv_scale: bool,
) -> tuple[DoRALoRAModule, DoRALoRAModule]:
    base = nn.Linear(in_features, out_features, bias=False, dtype=dtype)
    reference_base = copy.deepcopy(base)
    channel_scale = (
        torch.linspace(0.5, 1.5, in_features) if with_inv_scale else None
    )
    adapter = DoRALoRAModule(
        "chunked",
        base,
        lora_dim=3,
        alpha=2,
        channel_scale=channel_scale,
    ).to(dtype=dtype)
    reference = DoRALoRAModule(
        "reference",
        reference_base,
        lora_dim=3,
        alpha=2,
        channel_scale=channel_scale,
    ).to(dtype=dtype)
    with torch.no_grad():
        adapter.lora_down.weight.normal_(std=0.08)
        adapter.lora_up.weight.normal_(std=0.08)
        adapter.magnitude.mul_(1.15)
    reference.load_state_dict(adapter.state_dict())
    adapter.apply_to()
    reference.apply_to()
    adapter.eval()
    reference.eval()
    return adapter, reference


def _run_with_grad(adapter: DoRALoRAModule, x: torch.Tensor, *, use_checkpoint: bool):
    if use_checkpoint:
        output = checkpoint(adapter, x, use_reentrant=use_checkpoint)
    else:
        output = adapter(x)
    loss = output.float().square().mean()
    loss.backward()
    gradients = (x.grad, *(_parameter.grad for _parameter in _trainable_parameters(adapter)))
    return output.detach(), tuple(gradient.detach().clone() for gradient in gradients)


def test_packed_dora_uses_packed_bias_and_preserves_zero_init_gradients():
    torch.manual_seed(41)
    first = nn.Linear(2, 2, bias=True)
    second = nn.Linear(2, 1, bias=True)
    with torch.no_grad():
        first.weight.fill_(1.0)
        first.bias.fill_(4.0)
        second.weight.fill_(0.5)
        second.bias.fill_(5.0)
    adapter = DoRALoRAModule("packed", first, lora_dim=1, alpha=1)
    adapter.apply_to()
    with torch.no_grad():
        adapter.lora_up.weight.zero_()
        adapter.magnitude.fill_(2.0)
    packed = pack_frozen_linears((first, second), freeze=True)
    with torch.no_grad():
        packed.bias.copy_(torch.tensor([4.5, 4.5, 5.5]))

    reference_base = nn.Linear(2, 2, bias=True)
    with torch.no_grad():
        reference_base.weight.copy_(packed.weight[:2])
        reference_base.bias.copy_(packed.bias[:2])
    reference = DoRALoRAModule("reference", reference_base, lora_dim=1, alpha=1)
    reference.apply_to()
    reference.load_state_dict(adapter.state_dict())

    x_packed = torch.tensor([[1.0, -0.5], [0.25, 2.0]], requires_grad=True)
    x_reference = x_packed.detach().clone().requires_grad_()
    packed_base_output = F.linear(x_packed, packed.weight[:2], packed.bias[:2])
    legacy_output = packed_base_output + adapter.compute_delta(
        x_packed,
        base_output=packed_base_output,
        base_weight=packed.weight[:2],
    )
    packed_output = packed(x_packed)[0]
    reference_output = reference(x_reference)
    assert not torch.equal(legacy_output, reference_output)
    torch.testing.assert_close(packed_output, reference_output, rtol=0, atol=0)

    packed_output.sum().backward()
    reference_output.sum().backward()
    packed_grads = (
        x_packed.grad,
        *(_parameter.grad for _parameter in _trainable_parameters(adapter)),
    )
    reference_grads = (
        x_reference.grad,
        *(_parameter.grad for _parameter in _trainable_parameters(reference)),
    )
    for actual, expected in zip(packed_grads, reference_grads):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert packed_grads[3].count_nonzero() > 0


def test_dora_compute_delta_base_bias_is_backward_compatible():
    base = nn.Linear(3, 2, bias=True)
    adapter = DoRALoRAModule("linear", base, lora_dim=2, alpha=2)
    with torch.no_grad():
        adapter.lora_up.weight.normal_(std=0.1)
    adapter.apply_to()
    adapter.eval()
    x = torch.randn(4, 3)
    base_output = adapter.org_forward(x)
    without_bias = adapter.compute_delta(
        x, base_output=base_output, base_weight=base.weight
    )
    with_bias = adapter.compute_delta(
        x,
        base_output=base_output,
        base_weight=base.weight,
        base_bias=base.bias,
    )
    torch.testing.assert_close(without_bias, with_bias, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(2051, 257), (1024, 64), (64, 64)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_inv_scale", [False, True])
def test_dense_dora_chunked_norm_matches_full_reference(
    shape, dtype, with_inv_scale, monkeypatch
):
    torch.manual_seed(43)
    out_features, in_features = shape
    adapter, reference = _make_dense_pair(
        out_features, in_features, dtype, with_inv_scale
    )
    x = torch.randn(2, in_features, dtype=dtype, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    actual, actual_grads = _run_with_grad(adapter, x, use_checkpoint=False)
    monkeypatch.setattr(dora_impl, "_DENSE_NORM_CHUNK_ROWS", 1 << 30)
    expected, expected_grads = _run_with_grad(
        reference, reference_x, use_checkpoint=False
    )
    tolerance = {
        torch.float32: (0.0, 1e-6),
        torch.bfloat16: (0.0, 0.0),
        torch.float16: (0.0, 2e-3),
    }[dtype]
    for actual_value, expected_value in zip(
        (actual, *actual_grads), (expected, *expected_grads)
    ):
        torch.testing.assert_close(actual_value, expected_value, rtol=tolerance[0], atol=tolerance[1])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_inv_scale", [False, True])
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_dense_dora_chunked_norm_checkpoint_gradients(
    dtype, with_inv_scale, use_reentrant, monkeypatch
):
    torch.manual_seed(47)
    adapter, reference = _make_dense_pair(2051, 257, dtype, with_inv_scale)
    x = torch.randn(2, 257, dtype=dtype, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    actual, actual_grads = _run_with_grad(
        adapter, x, use_checkpoint=use_reentrant
    )
    monkeypatch.setattr(dora_impl, "_DENSE_NORM_CHUNK_ROWS", 1 << 30)
    expected, expected_grads = _run_with_grad(
        reference, reference_x, use_checkpoint=use_reentrant
    )
    atol = 0 if dtype == torch.bfloat16 else 2e-3
    for actual_value, expected_value in zip(
        (actual, *actual_grads), (expected, *expected_grads)
    ):
        torch.testing.assert_close(actual_value, expected_value, rtol=0, atol=atol)


def test_dense_dora_chunked_norm_handles_empty_and_noncontiguous_inputs():
    torch.manual_seed(49)
    adapter, _ = _make_dense_pair(2051, 257, torch.float32, True)
    source = torch.randn(257, 2)
    x = source.t()
    assert not x.is_contiguous()
    base_output = adapter.org_forward(x)
    padded_weight = torch.empty(2051, 258)
    padded_weight[:, :257].copy_(adapter.org_module_ref[0].weight)
    noncontiguous_weight = padded_weight[:, :257]
    assert not noncontiguous_weight.is_contiguous()
    delta = adapter.compute_delta(
        x, base_output=base_output, base_weight=noncontiguous_weight
    )
    torch.testing.assert_close(adapter(x), base_output + delta, rtol=0, atol=1e-6)

    empty = torch.empty(0, 257)
    empty_base_output = adapter.org_forward(empty)
    empty_delta = adapter.compute_delta(
        empty, base_output=empty_base_output, base_weight=noncontiguous_weight
    )
    assert adapter(empty).shape == (0, 2051)
    assert empty_delta.shape == (0, 2051)
    assert empty_delta.numel() == 0


def test_dora_conv2d_norm_fallback_and_inactive_boundaries():
    torch.manual_seed(53)
    base = nn.Conv2d(2, 3, 3, padding=1, bias=True)
    adapter = DoRALoRAModule("conv", base, lora_dim=2, alpha=2)
    with torch.no_grad():
        adapter.lora_up.weight.normal_(std=0.1)
    adapter.apply_to()
    base_weight = base.weight
    actual_norm = adapter._merged_weight_norm(base_weight)
    with torch.no_grad():
        expected_norm = adapter._compute_weight_norm(
            base_weight.float() + adapter._delta_weight(multiplier=1.0).float()
        )
    torch.testing.assert_close(actual_norm, expected_norm, rtol=0, atol=0)

    x = torch.randn(2, 2, 5, 5)
    original = adapter.org_forward(x)
    for enabled, multiplier in [(False, 1.0), (True, 0.0)]:
        adapter.enabled = enabled
        adapter.multiplier = multiplier
        torch.testing.assert_close(base(x), original, rtol=0, atol=0)
        delta = adapter.compute_delta(
            x, base_output=original, base_weight=base_weight
        )
        torch.testing.assert_close(delta, torch.zeros_like(original), rtol=0, atol=0)

    dropout_base = nn.Linear(3, 2)
    dropout_adapter = DoRALoRAModule(
        "skip", dropout_base, lora_dim=1, module_dropout=1.0
    )
    dropout_adapter.apply_to()
    dropout_adapter.train()
    dropout_x = torch.randn(2, 3)
    dropout_original = dropout_adapter.org_forward(dropout_x)
    torch.testing.assert_close(dropout_base(dropout_x), dropout_original, rtol=0, atol=0)
    dropout_delta = dropout_adapter.compute_delta(
        dropout_x,
        base_output=dropout_original,
        base_weight=dropout_base.weight,
    )
    torch.testing.assert_close(
        dropout_delta, torch.zeros_like(dropout_original), rtol=0, atol=0
    )
