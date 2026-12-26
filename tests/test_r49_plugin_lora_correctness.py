import pytest
import torch
import torch.nn.functional as F

from networks.lora_modules.lora import LoRAModule
from networks.plugins.glora.module import GLoRAModule
from networks.plugins.loha.module import LoHaModule
from networks.plugins.vera.module import VeRAModule, make_projection_bank


@pytest.fixture(autouse=True)
def _seed_cpu():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(49)
        yield


def _adapter(cls, base):
    module = cls("test", base, lora_dim=3, alpha=2, multiplier=0.75)
    if cls is VeRAModule:
        bank = make_projection_bank(
            rank=3, max_in_features=4, max_out_features=5, projection_prng_key=17,
        )
        module.attach_projection_bank(bank)
    return module


def _applied(cls):
    base = torch.nn.Linear(4, 5, bias=False)
    module = _adapter(cls, base)
    module.apply_to()
    with torch.no_grad():
        for param in module.parameters():
            param.uniform_(-0.5, 0.5)
    return base, module


@pytest.mark.parametrize("shape", [(2, 4), (2, 2, 4), (2, 5, 4), (2, 5, 7, 4)])
@pytest.mark.parametrize("entry", ["forward", "compute_delta"])
@pytest.mark.parametrize("shared", [False, True])
def test_vera_mask_broadcast(shape, entry, shared):
    base, module = _applied(VeRAModule)
    x = torch.randn(*shape, 2)[..., 0]
    masks = torch.tensor([[1, 0, 1], [0, 1, 0]], dtype=torch.float64)
    module._timestep_mask = masks[:1] if shared else masks
    a, b = module.projection_bank.slice(4, 5)
    # Evaluate one sample at a time, including the silent broadcast case B == S.
    expected = torch.stack([
        F.linear(F.linear(sample, a) * module.vera_lambda_d * mask.float(), b)
        for sample, mask in zip(x, module._timestep_mask.expand(x.size(0), -1))
    ]) * module.vera_lambda_b * module.multiplier * module.scale
    if entry == "forward":
        torch.testing.assert_close(base(x), F.linear(x, base.weight) + expected)
    else:
        torch.testing.assert_close(module.compute_delta(x), expected)


@pytest.mark.parametrize("cls", [VeRAModule, LoHaModule, GLoRAModule])
def test_merge_before_apply_uses_checkpoint(cls):
    base, source = _applied(cls)
    source.eval()
    target = torch.nn.Linear(4, 5, bias=False)
    target.load_state_dict(base.state_dict())
    module = _adapter(cls, target)
    module.merge_to(source.state_dict(), dtype=torch.float32, device=torch.device("cpu"))
    x = torch.randn(2, 5, 4)
    torch.testing.assert_close(target(x), base(x))


@pytest.mark.parametrize("cls", [VeRAModule, LoHaModule, GLoRAModule])
def test_merge_after_apply(cls):
    base, module = _applied(cls)
    module.eval()
    x = torch.randn(2, 5, 4)
    before = base(x).detach()
    expected = base.weight.detach() + module.get_weight().detach()
    module.merge_to(module.state_dict(), dtype=None, device=None)
    torch.testing.assert_close(base.weight, expected)
    torch.testing.assert_close(base(x), before)
    if cls in (VeRAModule, LoHaModule):
        delta = module.compute_delta(x, base_output=before, base_weight=base.weight)
        torch.testing.assert_close(delta, torch.zeros_like(before), rtol=0, atol=0)
    module.unfuse_weight()
    torch.testing.assert_close(base.weight, expected)


@pytest.mark.parametrize("cls", [VeRAModule, LoHaModule])
def test_eval_autocast_matches_shared_base(cls):
    base, module = _applied(cls)
    module._timestep_mask.zero_()
    module.eval()
    x = torch.randn(2, 5, 7, 8)[..., ::2]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        original = F.linear(x, base.weight)
        delta = module.compute_delta(x, base_output=original, base_weight=base.weight)
        assert delta.dtype == original.dtype == torch.bfloat16
        assert delta.count_nonzero()
        torch.testing.assert_close(base(x), original + delta, rtol=0, atol=0)
        module.train()
        assert not module.compute_delta(x, base_output=original).count_nonzero()
        torch.testing.assert_close(base(x), original, rtol=0, atol=0)


@pytest.mark.parametrize("cls", [VeRAModule, LoHaModule, GLoRAModule])
def test_unfuse_after_parameter_change(cls):
    base, module = _applied(cls)
    module.eval()
    x = torch.randn(2, 5, 4)
    before = base(x).detach()
    original = base.weight.detach().clone()
    delta = module.get_weight().detach()
    assert delta.count_nonzero()
    module.unfuse_weight()
    torch.testing.assert_close(base.weight, original, rtol=0, atol=0)
    module.fuse_weight()
    module.fuse_weight()
    assert not module._fused_delta.requires_grad
    torch.testing.assert_close(base.weight, original + delta)
    with torch.no_grad():
        next(module.parameters()).zero_()
    torch.testing.assert_close(base(x), before)
    if module.supports_packed_qkv:
        inactive = module.compute_delta(x, torch.float64, base_output=before)
        torch.testing.assert_close(inactive, torch.zeros_like(before, dtype=torch.float64))
    module.unfuse_weight()
    module.unfuse_weight()
    torch.testing.assert_close(base.weight, original)
    assert module._fused_delta is None


@pytest.mark.parametrize("shape", [(2, 3), (2, 5, 3), (2, 5, 7, 3)])
@pytest.mark.parametrize("p", [0.25, 0.5])
def test_glora_rank_gate_and_dropout(shape, p):
    _, module = _applied(GLoRAModule)
    x = torch.randn(shape)
    module._timestep_mask = torch.tensor([[1, 0, 1], [0, 1, 0]], dtype=torch.float64)
    expected = torch.stack([row * mask.float() for row, mask in zip(x, module._timestep_mask)])
    torch.testing.assert_close(module._rank_gate(x), expected)
    module.rank_dropout = p
    with torch.random.fork_rng(devices=[]):
        keep = torch.rand(2, 3) > p
    dropped, scale = module._rank_dropout(x)
    torch.testing.assert_close(dropped, torch.stack([row * mask for row, mask in zip(x, keep)]))
    assert scale == 1 / (1 - p)
    module.eval()
    out, scale = module._rank_dropout(x)
    assert out is x and scale == 1.0


def test_glora_eval_bypasses_gate_and_dropout():
    base, module = _applied(GLoRAModule)
    x = torch.randn(2, 5, 7, 4)
    module._timestep_mask.zero_()
    module.rank_dropout = 1.0
    module.eval()
    torch.testing.assert_close(base(x), F.linear(x, base.weight + module.get_weight()))
    module.train()
    module.rank_dropout = 0.0
    torch.testing.assert_close(base(x), F.linear(x, base.weight))


@pytest.mark.parametrize("cls", [LoRAModule, GLoRAModule])
@pytest.mark.parametrize("p", [None, -0.25, 0.0, 1.0, 1.25])
def test_rank_dropout_edges(cls, p):
    _, module = _applied(cls)
    module.rank_dropout = p
    x = torch.randn(2, 5, 3)
    dropout = module._rank_dropout if cls is GLoRAModule else module._apply_rank_dropout
    expected_scale = 1.0 if cls is GLoRAModule else module.scale
    rng = torch.get_rng_state()
    out, scale = dropout(x)
    if p is None or p <= 0:
        assert out is x
    else:
        torch.testing.assert_close(out, torch.zeros_like(x))
    assert scale == expected_scale
    assert torch.equal(torch.get_rng_state(), rng)
    module.eval()
    out, scale = dropout(x)
    assert out is x and scale == expected_scale


@pytest.mark.parametrize("conv", [False, True])
@pytest.mark.parametrize("p", [0.4, 0.5])
def test_base_rank_dropout_4d_layout(conv, p):
    base = torch.nn.Conv2d(4, 5, 1) if conv else torch.nn.Linear(4, 5)
    module = LoRAModule("test", base, lora_dim=3, alpha=2, rank_dropout=p)
    x = torch.randn(2, 3, 5, 7) if conv else torch.randn(2, 5, 7, 3)
    with torch.random.fork_rng(devices=[]):
        keep = torch.rand(2, 3) > p
    out, scale = module._apply_rank_dropout(x)
    expected = x * (keep[:, :, None, None] if conv else keep[:, None, None, :])
    torch.testing.assert_close(out, expected)
    assert scale == module.scale * (1.0 / (1 - p))
    module.eval()
    out, scale = module._apply_rank_dropout(x)
    assert out is x and scale == module.scale


@pytest.mark.parametrize("p", [None, 0.5])
def test_loha_scalar_gate_and_delta(p):
    base, module = _applied(LoHaModule)
    module.rank_dropout = p
    module._timestep_mask = torch.tensor([[1, 0, 0], [0, 1, 1]], dtype=torch.float64)
    x = torch.randn(2, 5, 7, 4)
    with torch.random.fork_rng(devices=[]):
        delta = module.compute_delta(x)
    assert delta[0].count_nonzero()
    assert not delta[1].count_nonzero()
    torch.testing.assert_close(base(x), F.linear(x, base.weight) + delta)
    module.eval()
    torch.testing.assert_close(module.compute_delta(x), F.linear(x, module.get_weight()))


def test_loha_bfloat16_gate_before_output_cast():
    base, module = _applied(LoHaModule)
    base.bfloat16()
    module.rank_dropout = 0.5
    module._timestep_mask = torch.tensor([[0.3, 0, 0], [0.7, 1, 1]])
    x = torch.randn(2, 5, 7, 4, dtype=torch.bfloat16)
    with torch.random.fork_rng(devices=[]):
        delta = module.compute_delta(x)
    torch.testing.assert_close(base(x), F.linear(x, base.weight) + delta, rtol=0, atol=0)


@pytest.mark.parametrize("cls,p,dtype", [
    (VeRAModule, None, torch.bfloat16),
    (VeRAModule, 0.5, torch.float32),
    (LoHaModule, None, torch.bfloat16),
    (LoHaModule, 0.5, torch.float32),
    (GLoRAModule, None, torch.float32),
    (GLoRAModule, 0.5, torch.float32),
])
def test_noncontiguous_train_backward(cls, p, dtype):
    base, module = _applied(cls)
    base.to(dtype)
    module.rank_dropout = p
    module._timestep_mask = torch.tensor([[1, 0, 1], [0, 1, 1]], dtype=torch.float64)
    x = torch.randn(2, 5, 7, 8, dtype=dtype)[..., ::2].requires_grad_()
    assert not x.is_contiguous()
    if cls is GLoRAModule:
        # GLoRA changes the base input and explicitly rejects shared-base deltas.
        with pytest.raises(NotImplementedError, match="shared-base delta"):
            module.compute_delta(x)
        gate_a = gate_b = module._timestep_mask.float()[:, None, None, :]
        scale = module.multiplier * module.scale
        if p is not None:
            # Each path draws its own per-sample mask, shared across spatial positions.
            with torch.random.fork_rng(devices=[]):
                gate_a = gate_a * (torch.rand(2, 3) > p)[:, None, None, :]
                gate_b = gate_b * (torch.rand(2, 3) > p)[:, None, None, :]
            scale /= 1 - p
        a = F.linear(F.linear(x, module.a2.weight) * gate_a, module.a1.weight)
        b = F.linear(F.linear(x, module.b2.weight) * gate_b, module.b1.weight)
        expected = F.linear(x + a * scale, base.weight) + b * scale
    else:
        original = F.linear(x, base.weight)
        # Replay the same random mask through the live forward.
        with torch.random.fork_rng(devices=[]):
            delta = module.compute_delta(x, base_output=original, base_weight=base.weight)
        expected = original + delta

    actual = base(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    inputs = (x, base.weight, *module.parameters())
    grad = torch.randn_like(actual)
    reference = torch.autograd.grad(expected, inputs, grad)
    actual.backward(grad)
    for tensor, wanted in zip(inputs, reference):
        assert torch.isfinite(tensor.grad).all()
        torch.testing.assert_close(tensor.grad, wanted)
