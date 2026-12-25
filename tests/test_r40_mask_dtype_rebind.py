"""R40 regressions for T-LoRA mask dtype and shared-buffer rebinding."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import pytest
import torch

import networks.lora_modules.hydra as hydra_impl
import networks.lora_modules.step_expert_lora as step_impl
from networks.lora_anima.routing_state import (
    clear_timestep_mask,
    set_reft_timestep_mask,
    set_timestep_mask,
)
from networks.lora_modules import (
    HydraLoRAModule,
    LoRAModule,
    ReFTModule,
    StackedExpertsLoRAModule,
    StepExpertLoRAModule,
)


def _routing_cfg(*, lora_dim: int = 4, reft_dim: int = 3):
    return SimpleNamespace(
        use_timestep_mask=True,
        lora_dim=lora_dim,
        reft_dim=reft_dim,
        min_rank=1,
        alpha_rank_scale=1.0,
    )


def _fake_network(*, loras=(), refts=()):
    return SimpleNamespace(
        cfg=_routing_cfg(),
        text_encoder_loras=[],
        unet_loras=list(loras),
        text_encoder_refts=[],
        unet_refts=list(refts),
    )


@pytest.mark.parametrize("ortho", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stacked_experts_masked_noncontiguous_forward_backward(ortho, dtype):
    torch.manual_seed(40)
    base = torch.nn.Linear(8, 6, bias=False)
    module = StackedExpertsLoRAModule(
        "lora_unet_test",
        base,
        lora_dim=4,
        alpha=4,
        num_experts=2,
        ortho=ortho,
    )
    module.apply_to()
    module.to(dtype=dtype)
    base.to(dtype=dtype)
    with torch.no_grad():
        if ortho:
            module.lambda_layer.normal_(0.0, 0.2)
        else:
            module.lora_up_weight.normal_(0.0, 0.2)

    shared = torch.tensor([[1.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
    module._timestep_mask = shared
    module.set_routing_weights(torch.tensor([[0.6, 0.4]], dtype=dtype))
    module.train()

    x = torch.randn(2, 8, 3, dtype=dtype).transpose(1, 2)
    x.requires_grad_()
    x.retain_grad()
    assert not x.is_contiguous()

    masked = module(x)
    assert masked.dtype is dtype
    assert torch.isfinite(masked.float()).all()
    masked.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad.float()).all()

    with torch.no_grad():
        module._timestep_mask = torch.ones_like(shared)
        unmasked = module(x.detach())
    assert unmasked.dtype is dtype
    assert not torch.allclose(masked.detach().float(), unmasked.float())


@pytest.mark.parametrize(
    ("module_cls", "module_impl", "kwargs"),
    [
        (HydraLoRAModule, hydra_impl, {"num_experts": 2, "expert_init_std": 0.1}),
        (StepExpertLoRAModule, step_impl, {"step_expert_K": 2}),
    ],
)
def test_low_precision_shared_fp32_mask_keeps_bottleneck_dtype(
    monkeypatch, module_cls, module_impl, kwargs
):
    torch.manual_seed(41)
    base = torch.nn.Linear(8, 6, bias=False)
    module = module_cls(
        "lora_unet_test", base, lora_dim=4, alpha=4, **kwargs
    )
    module.apply_to()
    module.to(dtype=torch.bfloat16)
    base.to(dtype=torch.bfloat16)
    with torch.no_grad():
        if isinstance(module, HydraLoRAModule):
            module.lora_up_weight.normal_(0.0, 0.2)
        else:
            module.lora_ups[0].weight.normal_(0.0, 0.2)

    def low_precision_down(x, weight, inv_scale):
        return torch.nn.functional.linear(x, weight).to(x.dtype)

    monkeypatch.setattr(module_impl, "lora_down_project", low_precision_down)
    module.use_custom_down_autograd = True
    module._timestep_mask = torch.tensor(
        [[1.0, 0.0, 1.0, 0.0]], dtype=torch.float32
    )
    if isinstance(module, StepExpertLoRAModule):
        module.set_step(0)

    seen_dtypes = []

    def capture_rank_dropout(self, lx):
        seen_dtypes.append(lx.dtype)
        # The real up projection is an explicit FP32 bottleneck. Keep that
        # downstream contract while observing the mask multiplication dtype.
        return lx.float(), self.scale

    monkeypatch.setattr(module_cls, "_apply_rank_dropout", capture_rank_dropout)
    module.train()
    x = torch.randn(2, 3, 8, dtype=torch.bfloat16, requires_grad=True)
    out = module(x)

    assert seen_dtypes == [torch.bfloat16]
    assert out.dtype is torch.bfloat16
    out.float().sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad.float()).all()


def test_timestep_mask_rebinds_after_apply_and_clear():
    modules = [
        LoRAModule(
            f"lora_unet_{index}",
            torch.nn.Linear(8, 8, bias=False),
            lora_dim=4,
            alpha=4,
        )
        for index in range(2)
    ]
    network = _fake_network(loras=modules)

    set_timestep_mask(network, torch.tensor([0.0]))
    shared = network._shared_timestep_mask
    assert shared.dtype is torch.float32
    assert all(module._timestep_mask is shared for module in modules)
    set_timestep_mask(network, torch.tensor([0.0]))
    assert network._shared_timestep_mask is shared

    for module in modules:
        module.bfloat16()
    assert any(module._timestep_mask is not shared for module in modules)

    set_timestep_mask(network, torch.tensor([1.0]))
    assert network._shared_timestep_mask is shared
    assert shared.dtype is torch.float32
    assert torch.equal(shared, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    assert all(module._timestep_mask is shared for module in modules)

    for module in modules:
        module.to(dtype=torch.bfloat16)
    clear_timestep_mask(network)
    assert torch.equal(shared, torch.ones(1, 4))
    assert all(module._timestep_mask is shared for module in modules)
    assert all(module._timestep_mask.dtype is torch.float32 for module in modules)


def test_reft_timestep_mask_rebinds_after_apply():
    refts = [
        ReFTModule(
            f"reft_{index}",
            torch.nn.Linear(8, 8, bias=False),
            reft_dim=3,
        )
        for index in range(2)
    ]
    network = _fake_network(refts=refts)

    set_reft_timestep_mask(network, torch.tensor([0.0]))
    shared = network._shared_reft_mask
    for reft in refts:
        reft.bfloat16()

    set_reft_timestep_mask(network, torch.tensor([1.0]))
    assert network._shared_reft_mask is shared
    assert shared.dtype is torch.float32
    assert all(reft._timestep_mask is shared for reft in refts)
    clear_timestep_mask(network)
    assert torch.equal(shared, torch.ones(1, 3))
    assert all(reft._timestep_mask is shared for reft in refts)


def test_timestep_mask_rebinds_shape_device_drift_and_pickle():
    module = LoRAModule(
        "lora_unet_test",
        torch.nn.Linear(8, 8, bias=False),
        lora_dim=4,
        alpha=4,
    )
    network = _fake_network(loras=[module])
    set_timestep_mask(network, torch.tensor([0.0]))
    shared = network._shared_timestep_mask

    module._timestep_mask = torch.empty(1, 3, device="meta")
    set_timestep_mask(network, torch.tensor([0.5]))
    assert network._shared_timestep_mask is shared
    assert module._timestep_mask is shared
    assert shared.shape == (1, 4)
    assert shared.dtype is torch.float32

    network._shared_timestep_mask = torch.zeros(1, 3)
    set_timestep_mask(network, torch.tensor([0.0]))
    replacement = network._shared_timestep_mask
    assert replacement is not shared
    assert replacement.shape == (1, 4)
    assert module._timestep_mask is replacement

    restored = pickle.loads(pickle.dumps(network))
    assert restored._shared_timestep_mask is restored.unet_loras[0]._timestep_mask
    set_timestep_mask(restored, torch.tensor([1.0]))
    assert restored._shared_timestep_mask is restored.unet_loras[0]._timestep_mask


def test_timestep_mask_rebind_keeps_legacy_attribute_holder_compatible():
    holder = SimpleNamespace(_timestep_mask=torch.ones(1, 4))
    network = _fake_network(loras=[holder])

    set_timestep_mask(network, torch.tensor([1.0]))
    assert holder._timestep_mask is network._shared_timestep_mask


def test_clear_timestep_mask_runs_after_backward():
    module = LoRAModule(
        "lora_unet_test",
        torch.nn.Linear(8, 8, bias=False),
        lora_dim=4,
        alpha=4,
    )
    module.apply_to()
    network = _fake_network(loras=[module])
    set_timestep_mask(network, torch.tensor([1.0]))
    x = torch.randn(2, 8, requires_grad=True)
    module.train()
    module(x).sum().backward()
    clear_timestep_mask(network)
    assert torch.equal(network._shared_timestep_mask, torch.ones(1, 4))
