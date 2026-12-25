"""Frozen horizontal Linear packing with separately routed LoRA adapters."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from networks.lora_modules.base import BaseLoRAModule


def _has_forward_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_pre_hooks
        or module._forward_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def extract_lora_adapters(linear: nn.Module) -> tuple[BaseLoRAModule, ...]:
    """Extract the projection's LoRA chain, ordered inner to outer."""
    adapters = []
    forward = linear.forward
    while True:
        owner = getattr(forward, "__self__", None)
        if isinstance(owner, BaseLoRAModule):
            if _has_forward_hooks(owner):
                raise RuntimeError("cannot bypass LoRA hooks when packing Linear")
            if type(owner).compute_delta is BaseLoRAModule.compute_delta:
                raise TypeError(
                    f"{type(owner).__name__} does not support packed Linear delta computation"
                )
            adapters.append(owner)
            forward = owner.org_forward
            continue
        if owner is linear and getattr(forward, "__func__", None) is nn.Linear.forward:
            break
        raise TypeError("packed Linear only supports nn.Linear.forward and LoRA adapters")
    if _has_forward_hooks(linear):
        raise RuntimeError("cannot bypass Linear forward hooks when packing")
    return tuple(reversed(adapters))


class FrozenPackedLinear(nn.Module):
    """A single frozen projection whose output is routed into original adapters."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        split_sizes: tuple[int, ...],
        lora_chains: tuple[tuple[BaseLoRAModule, ...], ...],
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = nn.Parameter(bias, requires_grad=False) if bias is not None else None
        self.split_sizes = split_sizes
        self._lora_chains = lora_chains
        self._split_base_removed = True

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        base = F.linear(x, self.weight, self.bias)
        parts = torch.split(base, self.split_sizes, dim=-1)
        weight_parts = torch.split(self.weight, self.split_sizes, dim=0)
        bias_parts = (
            torch.split(self.bias, self.split_sizes, dim=0)
            if self.bias is not None
            else None
        )
        outputs = []
        for index, (part, weight, chain) in enumerate(
            zip(parts, weight_parts, self._lora_chains)
        ):
            for lora in chain:
                kwargs = {"base_output": part, "base_weight": weight}
                if bias_parts is not None and getattr(lora, "_uses_base_bias", False):
                    kwargs["base_bias"] = bias_parts[index]
                delta = lora.compute_delta(x, part.dtype, **kwargs)
                part = part + delta.to(part.dtype)
            outputs.append(part)
        return tuple(outputs)


def pack_frozen_linears(
    linears: Sequence[nn.Linear], *, freeze: bool = True
) -> FrozenPackedLinear:
    """Concatenate compatible projections into one frozen base operation."""
    if len(linears) < 2:
        raise ValueError("packing requires at least two Linear layers")
    if any(not isinstance(linear, nn.Linear) for linear in linears):
        raise TypeError("packing requires nn.Linear layers")
    weights = [linear.weight for linear in linears]
    first = linears[0]
    if any(linear.in_features != first.in_features for linear in linears):
        raise ValueError("Linear layers must have matching in_features")
    if len({(weight.device, weight.dtype) for weight in weights}) != 1:
        raise ValueError("Linear weights must share device and dtype")
    if len({linear.bias is not None for linear in linears}) != 1:
        raise ValueError("Linear layers must agree on bias presence")
    parameters = weights + [linear.bias for linear in linears if linear.bias is not None]
    if not freeze and any(parameter.requires_grad for parameter in parameters):
        raise RuntimeError("trainable Linear parameters require freeze=True")
    chains = tuple(extract_lora_adapters(linear) for linear in linears)
    with torch.no_grad():
        weight = torch.cat([parameter.detach() for parameter in weights], dim=0)
        bias = (
            torch.cat([linear.bias.detach() for linear in linears], dim=0)
            if first.bias is not None
            else None
        )
    if freeze:
        for parameter in parameters:
            parameter.requires_grad_(False)
    return FrozenPackedLinear(
        weight,
        bias,
        tuple(linear.out_features for linear in linears),
        chains,
    )
