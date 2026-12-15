"""Pack frozen DiT projections after adapter attachment and before block swap."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from library.runtime.convrot.checks import raise_if_compiled

from .fp8_linear import RECIPES, Fp8Linear, _payloads
from .frozen_linear_wiring import (
    collect_loras_by_linear,
    install_lora_base_forward,
    is_frozen_packable_linear,
    is_in_quant_scope,
    iter_unique_linear_aliases,
    uses_block_swap_for_packed_base,
)


@dataclass(frozen=True)
class Fp8ApplySummary:
    """Count adapters individually, plain linears once, and weight bytes without bias."""

    lora_patched: int
    module_replaced: int
    skipped: int
    freed_base_bytes: int
    packed_bytes: int
    recipe: str
    min_features: int
    scope: str = "main_blocks"


def apply_fp8_to_training_model(
    unet: nn.Module,
    network: nn.Module,
    *,
    recipe: str = "rowwise",
    scope: str = "main_blocks",
    min_features: int = 32,
    pack_device: torch.device | str | None = None,
) -> Fp8ApplySummary:
    """Keep packed modules on their source device and preserve stacked LoRA forwards."""
    if recipe not in RECIPES:
        raise ValueError(f"Unsupported FP8 recipe: {recipe}")
    if scope not in {"main_blocks", "mlp", "all"}:
        raise ValueError(f"scope must be main_blocks, mlp or all, got {scope!r}")
    raise_if_compiled(unet, context="FP8")
    raise_if_compiled(network, context="FP8")
    block_swap = uses_block_swap_for_packed_base(unet, method_name="FP8")
    loras_by_linear = collect_loras_by_linear(network, method_name="FP8")
    lora_patched = module_replaced = skipped = freed_base_bytes = packed_bytes = 0
    for paths in iter_unique_linear_aliases(unet):
        layer = unet.get_submodule(paths[0])
        loras = loras_by_linear.get(id(layer))
        if (
            not all(is_in_quant_scope(path, scope, excluded_names=("t_embedder.mlp.0",)) for path in paths)
            or not is_frozen_packable_linear(layer, min_features)
            or (not loras and "forward" in vars(layer))
        ):
            skipped += 1
            continue
        packed = Fp8Linear.from_linear(
            layer, recipe=recipe, pack_device=pack_device, block_swap=block_swap,
        ).to(layer.weight.device).train(layer.training)
        packed_bytes += sum(value.nbytes for name, value in _payloads(packed.packed_weight) if name != "bias")
        if loras:
            layer.add_module("_fp8_base", packed)
            layer.bias = None
            freed_base_bytes += install_lora_base_forward(layer, loras, packed.forward)
            lora_patched += len(loras)
        else:
            for path in paths:
                unet.set_submodule(path, packed)
            freed_base_bytes += layer.weight.nbytes
            module_replaced += 1
    return Fp8ApplySummary(
        lora_patched, module_replaced, skipped, freed_base_bytes, packed_bytes, recipe, min_features, scope,
    )
