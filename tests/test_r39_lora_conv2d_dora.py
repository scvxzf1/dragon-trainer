"""CPU regressions for timestep gating and signed DoRA magnitudes."""

import pytest
import torch
from torch import nn

from networks.lora_modules.dora import DoRALoRAModule
from networks.lora_modules.lora import LoRAModule


@pytest.mark.parametrize("cls", [LoRAModule, DoRALoRAModule])
@pytest.mark.parametrize("training", [True, False])
def test_conv2d_timestep_mask(cls, training):
    base = nn.Conv2d(1, 3, 3, bias=False)
    adapter = cls("conv", base, lora_dim=2, alpha=2)
    with torch.no_grad():
        base.weight.fill_(0.25)
        adapter.lora_down.weight[0].fill_(0.25)
        adapter.lora_down.weight[1].fill_(0.5)
        adapter.lora_up.weight.fill_(1)
        adapter._timestep_mask[0, 1] = 0
        if cls is DoRALoRAModule:
            # Each full-rank merged kernel is nine ones, with norm 3.
            adapter.magnitude.copy_(torch.tensor([1.5, 3.0, 4.5]))
    adapter.apply_to()
    adapter.train(training)
    x = torch.ones(2, 1, 5, 7, requires_grad=True)
    original = adapter.org_forward(x)
    expected = torch.full((2, 3, 3, 5), 4.5 if training else 9.0)
    if cls is DoRALoRAModule:
        expected *= torch.tensor([0.5, 1.0, 1.5]).view(1, 3, 1, 1)

    out = base(x)
    torch.testing.assert_close(out, expected)
    delta = adapter.compute_delta(x, base_output=original, base_weight=base.weight)
    torch.testing.assert_close(original + delta, expected)
    out.sum().backward()
    assert torch.isfinite(x.grad).all()
    for grad in (adapter.lora_down.weight.grad, adapter.lora_up.weight.grad.transpose(0, 1)):
        assert torch.isfinite(grad).all()
        assert grad[0].count_nonzero() > 0
        if training:
            assert grad[1].count_nonzero() == 0
        else:
            assert grad[1].count_nonzero() > 0
    if cls is DoRALoRAModule:
        assert torch.isfinite(adapter.magnitude.grad).all()
    if training:
        with torch.no_grad():
            adapter._timestep_mask.fill_(1)
            full_rank = base(x)
            adapter.eval()
            torch.testing.assert_close(base(x), full_rank)


def test_linear_4d_masks_last_axis_even_when_second_axis_matches_rank():
    base = nn.Linear(4, 3, bias=False)
    adapter = LoRAModule("linear", base, lora_dim=2, alpha=2)
    with torch.no_grad():
        base.weight.zero_()
        adapter.lora_down.weight.fill_(1)
        adapter.lora_up.weight.fill_(1)
        adapter._timestep_mask[0, 1] = 0
    adapter.apply_to()
    x = torch.ones(2, 2, 3, 4, requires_grad=True)
    out = base(x)
    torch.testing.assert_close(out, torch.full((2, 2, 3, 3), 4.0))
    out.sum().backward()
    assert adapter.lora_down.weight.grad[0].count_nonzero() == 4
    assert adapter.lora_down.weight.grad[1].count_nonzero() == 0


@pytest.mark.parametrize("magnitude", [0.0, -2.5])
def test_dora_signed_magnitude_across_weight_paths(magnitude):
    base = nn.Linear(2, 1, bias=False)
    adapter = DoRALoRAModule("linear", base, lora_dim=1)
    with torch.no_grad():
        base.weight.copy_(torch.tensor([[1.0, 0.0]]))
        adapter.lora_down.weight.copy_(torch.tensor([[2.0, 4.0]]))
        adapter.lora_up.weight.fill_(1)
        adapter.magnitude.fill_(magnitude)
    adapter.apply_to()
    adapter.eval()
    x = torch.tensor([[1.0, 2.0]])
    original = base.weight.detach().clone()
    # Direction [3, 4] has norm 5. Both expected scales are exactly representable.
    expected = torch.tensor([[3.0, 4.0]]) * (magnitude / 5)
    expected_out = x @ expected.T
    out = base(x)
    assert torch.equal(out, expected_out)
    out.sum().backward()
    torch.testing.assert_close(adapter.magnitude.grad, torch.tensor([11.0 / 5]))
    assert torch.equal(adapter.get_weight(), expected - original)
    base_out = adapter.org_forward(x)
    delta = adapter.compute_delta(x, base_output=base_out, base_weight=original)
    assert torch.equal(base_out + delta, expected_out)
    wide = adapter.compute_delta(x, torch.float64, base_output=base_out, base_weight=original)
    torch.testing.assert_close(wide, (expected_out - base_out).double(), rtol=0, atol=0)

    adapter.fuse_weight()
    assert torch.equal(base.weight, expected)
    assert torch.equal(base(x), expected_out)
    adapter.unfuse_weight()
    assert torch.equal(base.weight, original)
    assert torch.equal(base(x), expected_out)

    target = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        target.weight.copy_(original)
    merger = DoRALoRAModule("merge", target, lora_dim=1)
    merger.merge_to(adapter.state_dict(), dtype=None, device=None)
    assert torch.equal(target.weight, expected)
    assert torch.equal(target(x), expected_out)


@pytest.mark.parametrize("batch", [0, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_dora_zero_norm_is_finite(batch, dtype):
    base = nn.Conv2d(2, 3, 1, bias=False)
    adapter = DoRALoRAModule("conv", base, lora_dim=2).to(dtype=dtype)
    with torch.no_grad():
        base.weight.zero_()
        adapter.magnitude.fill_(1)
    adapter.apply_to()
    x = torch.ones(batch, 2, 3, 5, dtype=dtype, requires_grad=True)
    out = base(x)
    assert out.shape == (batch, 3, 3, 5)
    assert torch.equal(out, torch.zeros_like(out))
    delta = adapter.compute_delta(x, base_output=adapter.org_forward(x), base_weight=base.weight)
    torch.testing.assert_close(delta, out)
    assert torch.isfinite(adapter.get_weight()).all()
    # Keep the true gradients of the 1e-6 denominator representable in FP16.
    (out.sum() * 1e-3).backward()
    for param in (x, *adapter.parameters()):
        assert torch.isfinite(param.grad).all()


@pytest.mark.parametrize("cls", [LoRAModule, DoRALoRAModule])
def test_linear_rank_dropout_matches_flattened_sequence(cls):
    base = nn.Linear(4, 3, bias=False)
    adapter = cls("linear", base, lora_dim=2, alpha=2, rank_dropout=0.5)
    with torch.no_grad():
        adapter.lora_up.weight.fill_(1)
    adapter.apply_to()
    x = torch.ones(2, 5, 3, 4).transpose(1, 2)
    # Replay the same per-sample rank mask for both layouts.
    with torch.random.fork_rng(devices=[]):
        actual = base(x)
    expected = base(x.flatten(1, 2)).reshape_as(actual)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_dora_conv_bias_and_shared_mask(training, dtype):
    base = nn.Conv2d(2, 2, 1)
    adapter = DoRALoRAModule("conv", base, lora_dim=2, alpha=2)
    with torch.no_grad():
        base.weight[:, :, 0, 0].copy_(torch.tensor([[1, 0], [1, 0]]))
        base.bias.copy_(torch.tensor([2, -1]))
        adapter.lora_down.weight[:, :, 0, 0].copy_(torch.diag(torch.tensor([2, 4])))
        adapter.lora_up.weight.fill_(1)
        adapter.magnitude.copy_(torch.tensor([0, -2.5]))
    adapter.to(dtype=dtype)
    adapter.apply_to()
    adapter.train(training)
    # The network rebinds its shared FP32 mask after casting the adapters.
    mask = torch.tensor([[1.0, 9.0, 0.0]])[:, ::2]
    adapter._timestep_mask = mask
    x = torch.ones(1, 2, 5, 3, dtype=dtype).transpose(2, 3).requires_grad_()
    original = adapter.org_forward(x)
    out = base(x)
    # The full direction is [3, 4] with norm 5, only [3, 0] is active in training.
    expected = torch.tensor([2, -2.5 if training else -4.5], dtype=dtype)
    torch.testing.assert_close(out, expected.view(1, 2, 1, 1).expand_as(out), rtol=0, atol=0)
    delta = adapter.compute_delta(x, base_output=original, base_weight=base.weight)
    torch.testing.assert_close(original + delta, out, rtol=0, atol=0)
    params = (x, base.bias, *adapter.parameters())
    grads = torch.autograd.grad(out.sum(), params)
    delta_grads = torch.autograd.grad((original + delta).sum(), params)
    torch.testing.assert_close(grads[1], torch.full_like(base.bias, 15))
    for actual, reference in zip(delta_grads, grads):
        torch.testing.assert_close(actual, reference)
    assert adapter._timestep_mask is mask and mask.shape == (1, 2)


@pytest.mark.parametrize("fp32_compute", [False, True])
def test_lora_tall_conv_preserves_kernel_neighborhood(fp32_compute):
    base = nn.Conv2d(1, 1, (3, 1), padding=(1, 0), bias=False)
    adapter = LoRAModule("conv", base, lora_dim=1)
    adapter.fp32_compute = fp32_compute
    with torch.no_grad():
        base.weight.zero_()
        adapter.lora_down.weight.fill_(1)
        adapter.lora_up.weight.fill_(1)
    adapter.apply_to()
    x = torch.ones(1, 1, 2048, 2)
    expected = adapter.lora_down(x)
    torch.testing.assert_close(base(x), expected)
    torch.testing.assert_close(adapter.compute_delta(x), expected)


def test_dora_fp16_zero_init_keeps_exact_biased_linear_output():
    base = nn.Linear(2, 1, dtype=torch.float16)
    with torch.no_grad():
        base.weight.fill_(1)
        base.bias.fill_(-0.875)
    # The initialized magnitude is sqrt(2) rounded to FP16.
    adapter = DoRALoRAModule("linear", base, lora_dim=1).half()
    adapter.apply_to()
    adapter.eval()
    x = torch.tensor([1.0, 0.0], dtype=torch.float16)
    original = adapter.org_forward(x)
    delta = adapter.compute_delta(x, base_output=original, base_weight=base.weight)
    assert torch.equal(delta, torch.zeros_like(original))
    assert torch.equal(base(x), original)
