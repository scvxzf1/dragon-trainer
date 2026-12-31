"""The builder may skip only an unused, all-ones T-LoRA mask."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from networks.lora_anima.config import LoRANetworkCfg
from networks.lora_anima.network import LoRANetwork
from networks.lora_modules import LoRAModule


def _network(enabled: bool) -> LoRANetwork:
    cfg = LoRANetworkCfg(
        lora_dim=4, use_timestep_mask=enabled, unet_target_replace_modules=["Sequential"]
    )
    return LoRANetwork([], nn.Sequential(nn.Linear(4, 4)), cfg)


def test_disabled_gate_returns_input_without_promotion():
    net = _network(False)
    (module,) = net.unet_loras
    lx = torch.randn(1, 5, 4, dtype=torch.float16, requires_grad=True)
    net.set_timestep_mask(torch.tensor([1.0]))  # No-op when disabled.
    assert module._timestep_mask.dtype == torch.float32
    assert module._gate(lx, torch.float16) is lx
    module.half()
    assert module._gate(lx, torch.float16) is lx


@pytest.mark.parametrize("enabled", [True, False])
def test_shared_mask_and_gradient_after_runtime_set(enabled):
    net = _network(enabled)
    (module,) = net.unet_loras
    if not enabled:
        net.cfg = replace(net.cfg, use_timestep_mask=True)
    net.set_timestep_mask(torch.tensor([1.0]))
    assert module._timestep_mask is net._shared_timestep_mask
    lx = torch.randn(2, 3, 4, dtype=torch.float16, requires_grad=True)
    mask = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    gated = module._gate(lx, torch.float16)
    torch.testing.assert_close(gated, lx * mask, rtol=0, atol=0)
    grad = torch.randn_like(gated)
    gated.backward(grad)
    torch.testing.assert_close(lx.grad, (grad * mask).half(), rtol=0, atol=0)
    net.clear_timestep_mask()
    torch.testing.assert_close(module._gate(lx, torch.float16), lx.float(), rtol=0, atol=0)


@pytest.mark.parametrize("construction", ["direct", "enabled", "disabled"])
def test_manual_mask_copy_is_respected(construction):
    if construction == "direct":
        module = LoRAModule("test", nn.Linear(4, 4), lora_dim=4)
    else:
        (module,) = _network(construction == "enabled").unet_loras
    lx = torch.ones(1, 3, 4, dtype=torch.float16)
    if construction != "disabled":
        assert module._gate(lx, torch.float16).dtype == torch.float32
    mask = torch.tensor([[0.0, 0.3, 1.0, -0.5]])
    module._timestep_mask.copy_(mask)
    torch.testing.assert_close(module._gate(lx, torch.float16), lx * mask, rtol=0, atol=0)


def test_custom_mask_survives_dtype_move_before_first_gate():
    (module,) = _network(False).unet_loras
    mask = torch.tensor([[1.0, 0.0, 0.5, 1.0]])
    module._timestep_mask.copy_(mask)
    module.half()
    lx = torch.ones(1, 4, dtype=torch.float16)
    torch.testing.assert_close(module._gate(lx, lx.dtype), mask.half(), rtol=0, atol=0)


def test_replacing_disabled_buffer_activates_even_a_fresh_mask():
    (module,) = _network(False).unet_loras
    mask = torch.tensor([[0.0, 0.25, 1.0, 1.0]])
    module._timestep_mask = mask
    lx = torch.ones(1, 4, dtype=torch.float16)
    torch.testing.assert_close(module._gate(lx, lx.dtype), mask, rtol=0, atol=0)
    assert not any("timestep_mask" in key for key in module.state_dict())
