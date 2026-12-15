"""Shared wiring for packing frozen Linear bases after adapter attachment."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable

from torch import nn

from library.runtime.convrot.checks import is_dora_module
from library.runtime.convrot.free_base import free_linear_weight_storage


_MAIN_STACKS = {"blocks", "layers", "transformer_blocks", "single_blocks", "double_blocks"}
_EXCLUDED_FRAGMENTS = ("norm", "embed", "time", "final", "head", "adaln", "modulation")
_EXCLUDED_SEGMENTS = {"mod", "img_mod", "txt_mod"}
_MLP_PATHS = {"mlp", "feed_forward", "img_mlp", "txt_mlp"}
_MLP_PROJECTIONS = {
    "w1", "w2", "w3", "gate", "up", "down", "layer1", "layer2", "fc1", "fc2", "ffn_up_gate", "ffn_down",
}


def is_in_quant_scope(name: str, scope: str, *, excluded_names: Collection[str] = ()) -> bool:
    if name in excluded_names:
        return False
    if scope == "all":
        return True
    path = name.lower()
    parts = path.split(".")
    if not _MAIN_STACKS.intersection(parts[:-1]) or "llm_adapter" in parts:
        return False
    if any(fragment in path for fragment in _EXCLUDED_FRAGMENTS) or _EXCLUDED_SEGMENTS.intersection(parts):
        return False
    if scope == "main_blocks" or _MLP_PATHS.intersection(parts):
        return True
    return (
        parts[-1].removesuffix("_proj") in _MLP_PROJECTIONS
        and not any("attn" in part or "attention" in part for part in parts[:-1])
    )


def iter_unique_linear_aliases(root_module: nn.Module) -> Iterable[list[str]]:
    paths_by_layer = {}
    for name, layer in root_module.named_modules(remove_duplicate=False):
        if name and type(layer) is nn.Linear:
            paths_by_layer.setdefault(id(layer), []).append(name)
    return paths_by_layer.values()


def is_frozen_packable_linear(layer: nn.Linear, min_features: int) -> bool:
    weight = layer.weight
    return (
        min(layer.in_features, layer.out_features) >= min_features
        and weight is not None and not weight.requires_grad and not weight.is_meta
        and weight.untyped_storage().size() > 0
        and (layer.bias is None or not layer.bias.requires_grad)
    )


def _org_forward_owner(lora):
    return getattr(getattr(lora, "org_forward", None), "__self__", None)


def collect_loras_by_linear(network: nn.Module, *, method_name: str) -> dict[int, list[nn.Module]]:
    unet_loras = tuple(getattr(network, "unet_loras", ()))
    text_loras = tuple(getattr(network, "text_encoder_loras", ()))
    if any(is_dora_module(lora) for lora in (*unet_loras, *text_loras)):
        raise ValueError(f"{method_name} is not supported with DoRA adapters.")

    loras_by_linear: dict[int, list[nn.Module]] = defaultdict(list)
    bases: dict[int, nn.Linear] = {}
    for lora in unet_loras:
        base = getattr(lora, "org_module", None)
        refs = getattr(lora, "org_module_ref", ())
        if base is None and refs:
            base = refs[0]
        if base is None:
            owner = _org_forward_owner(lora)
            base = bases.get(id(owner), owner)
        if isinstance(base, nn.Linear):
            loras_by_linear[id(base)].append(lora)
            bases[id(lora)] = base
    return loras_by_linear


def uses_block_swap_for_packed_base(
    model: nn.Module, *, method_name: str, require_bf16_transfer: bool = True,
) -> bool:
    if not getattr(model, "blocks_to_swap", 0):
        return False
    offloader = getattr(model, "offloader", None)
    if offloader is not None:
        if require_bf16_transfer and offloader.transfer_dtype != "bf16":
            raise ValueError(f"{method_name} block swap requires block_swap_transfer_dtype=bf16")
        if offloader._cpu_weight_masters is not None:
            raise RuntimeError(f"Pack {method_name} weights before block swap prepares its CPU masters")
    return True


def install_lora_base_forward(
    layer: nn.Linear, loras: Iterable[nn.Module], forward_fn, *, free_weight: bool = True,
) -> int:
    """Redirect only the innermost adapters, preserving stacked forward chains."""
    adapters = tuple(loras)
    adapter_ids = {id(lora) for lora in adapters}
    for lora in adapters:
        if id(_org_forward_owner(lora)) not in adapter_ids:
            lora.org_forward = forward_fn
    if not free_weight:
        return 0
    freed_bytes = free_linear_weight_storage(layer)
    layer.weight.untyped_storage().resize_(0)
    return freed_bytes
