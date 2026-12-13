from __future__ import annotations

import pytest
import torch
from torch import nn

from library.ops.fusion_config import (
    DIT_TRITON_FUSION_CHOICES,
    act_fusion_enabled,
    configure_dit_triton_fusion,
    dit_triton_fusion_mode,
    effective_moss_fusion_flags,
    norm_fusion_enabled,
    normalize_dit_triton_fusion,
    pack_fusion_enabled,
    rope_fusion_enabled,
    set_dit_triton_fusion_mode,
)
from library.ops.packed_linear import extract_lora_adapters, pack_frozen_linears
from networks.lora_modules.base import BaseLoRAModule
from networks.lora_modules.lora import LoRAModule


@pytest.fixture(autouse=True)
def _clear_fusion_override():
    set_dit_triton_fusion_mode(None)
    yield
    set_dit_triton_fusion_mode(None)


class ProjectionSet(nn.Module):
    def __init__(self, widths: tuple[tuple[int, int], ...], adapters: tuple[bool, ...], bias: bool):
        super().__init__()
        self.linears = nn.ModuleList(nn.Linear(in_dim, out_dim, bias=bias) for in_dim, out_dim in widths)
        self.loras = nn.ModuleList()
        self.adapter_indexes = []
        for index, (linear, enabled) in enumerate(zip(self.linears, adapters)):
            if enabled:
                lora = LoRAModule(f"projection_{index}", linear, lora_dim=4, alpha=4)
                lora.apply_to()
                with torch.no_grad():
                    lora.lora_up.weight.normal_(std=0.1)
                self.adapter_indexes.append(index)
                self.loras.append(lora)


@pytest.mark.parametrize(
    "widths,adapters,bias",
    [
        (((8, 8), (8, 4)), (False, False), False),
        (((8, 8), (8, 4)), (True, False), False),
        (((8, 8), (8, 4)), (True, True), True),
        (((3072, 3072), (3072, 768), (3072, 768)), (True, False, True), False),
    ],
)
def test_packed_linear_matches_outputs_and_lora_gradients(widths, adapters, bias):
    torch.manual_seed(17)
    model = ProjectionSet(widths, adapters, bias)
    x = torch.randn(2, 3, widths[0][0])
    source = tuple(linear(x) for linear in model.linears)
    model_names = tuple(name for name, _ in model.named_parameters())
    model_refs = tuple(parameter for _, parameter in model.named_parameters())
    lora_names = tuple(name for name, _ in model.loras.named_parameters())
    lora_params = tuple(parameter for _, parameter in model.loras.named_parameters())
    before_state = {name: value.clone() for name, value in model.loras.state_dict().items()}
    if lora_params:
        source_loss = sum(output.square().mean() for output in source)
        source_loss.backward()
        expected_grads = tuple(parameter.grad.clone() for parameter in lora_params)
        for parameter in lora_params:
            parameter.grad = None

    packed = pack_frozen_linears(tuple(model.linears), freeze=True)
    actual = packed(x)
    assert len(actual) == len(source)
    for expected, output in zip(source, actual):
        torch.testing.assert_close(output, expected, rtol=1e-6, atol=1e-6)
    if lora_params:
        sum(output.square().mean() for output in actual).backward()
        for expected, parameter in zip(expected_grads, lora_params):
            torch.testing.assert_close(parameter.grad, expected, rtol=1e-6, atol=1e-6)

    assert tuple(name for name, _ in model.loras.named_parameters()) == lora_names
    assert all(
        current is original
        for current, original in zip(
            (parameter for _, parameter in model.loras.named_parameters()), lora_params
        )
    )
    assert tuple(name for name, _ in model.named_parameters()) == model_names
    assert all(
        current is original
        for current, original in zip(
            (parameter for _, parameter in model.named_parameters()), model_refs
        )
    )
    assert model.loras.state_dict().keys() == before_state.keys()
    for name, value in model.loras.state_dict().items():
        torch.testing.assert_close(value, before_state[name])
    assert not any(parameter is lora_param for parameter in packed.parameters() for lora_param in lora_params)
    assert packed._split_base_removed
    assert all(not linear.weight.requires_grad for linear in model.linears)
    assert tuple(len(chain) for chain in packed._lora_chains) == tuple(adapters)


def test_extract_lora_adapters_rejects_custom_forward_and_hooks():
    linear = nn.Linear(4, 4)

    class CustomLinear(nn.Linear):
        def forward(self, x):
            return super().forward(x)

    with pytest.raises(TypeError, match="only supports"):
        extract_lora_adapters(CustomLinear(4, 4))
    linear.register_forward_hook(lambda _module, _inputs, output: output)
    with pytest.raises(RuntimeError, match="hooks"):
        extract_lora_adapters(linear)
    linear = nn.Linear(4, 4)
    linear.register_full_backward_hook(lambda *_args: None)
    with pytest.raises(RuntimeError, match="hooks"):
        extract_lora_adapters(linear)


def test_extract_lora_adapters_rejects_missing_delta_protocol():
    linear = nn.Linear(4, 4)
    lora = BaseLoRAModule("unsupported", linear)
    lora.apply_to()
    with pytest.raises(TypeError, match="does not support packed Linear"):
        extract_lora_adapters(linear)


@pytest.mark.parametrize("mode", DIT_TRITON_FUSION_CHOICES)
def test_fusion_modes_enable_expected_features(monkeypatch, mode):
    monkeypatch.delenv("DRAGON_DIT_TRITON_FUSION", raising=False)
    set_dit_triton_fusion_mode(mode)
    assert dit_triton_fusion_mode() == mode
    assert norm_fusion_enabled() == (mode in {"auto", "all", "norm"})
    assert act_fusion_enabled() == (mode in {"auto", "all", "act"})
    assert rope_fusion_enabled() == (mode in {"auto", "all", "rope"})
    assert pack_fusion_enabled() == (mode in {"all", "pack"})


@pytest.mark.parametrize("alias", ["1", "on", "true"])
def test_fusion_auto_aliases(alias):
    assert normalize_dit_triton_fusion(alias) == "auto"


def test_fusion_subset_and_environment_fallback(monkeypatch):
    assert normalize_dit_triton_fusion("rope,norm,rope,act") == "norm,act,rope"
    monkeypatch.setenv("DRAGON_DIT_TRITON_FUSION", "act,pack")
    set_dit_triton_fusion_mode("off")
    assert dit_triton_fusion_mode() == "act,pack"
    assert act_fusion_enabled() and pack_fusion_enabled()
    assert not norm_fusion_enabled() and not rope_fusion_enabled()
    assert configure_dit_triton_fusion("off") == "act,pack"
    set_dit_triton_fusion_mode(None)


def test_effective_moss_fusion_flags_preserve_moss_priority(monkeypatch):
    monkeypatch.setenv("DRAGON_DIT_TRITON_FUSION", "norm,act")
    monkeypatch.delenv("MOSS_TRITON_FUSION", raising=False)
    set_dit_triton_fusion_mode(None)
    assert effective_moss_fusion_flags() == (True, True)
    assert effective_moss_fusion_flags("off") == (True, True)
    assert effective_moss_fusion_flags("situ") == (True, False)
    assert effective_moss_fusion_flags("norm") == (False, True)
    assert effective_moss_fusion_flags("all") == (True, True)
    monkeypatch.setenv("DRAGON_DIT_TRITON_FUSION", "rope")
    assert effective_moss_fusion_flags("off") == (False, False)


@pytest.mark.parametrize("value", ["", "norm,,act", "norm,off", "bogus"])
def test_invalid_fusion_mode_raises(value):
    with pytest.raises(ValueError):
        normalize_dit_triton_fusion(value)


def test_invalid_moss_mode_raises():
    with pytest.raises(ValueError, match="moss_triton_fusion"):
        effective_moss_fusion_flags("bogus")
