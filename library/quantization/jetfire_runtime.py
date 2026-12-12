"""Opt-in replacement of frozen linears before explicit LoRA attachment."""
from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

import torch
from torch import nn

from .jetfire_block_int8 import quantize_block_int8_2d
from .jetfire_triton import (
    JetfireTritonLinear,
    PackedBlockInt8Matrix,
    _check_backward_options,
    _check_float,
    _scale_dtype,
    pack_reference_to_triton,
    triton_quantize_block_int8_2d,
)


@dataclass(frozen=True)
class JetfireReplaceSummary:
    """Counts and storage estimates for the replaced weights (bias excluded)."""

    converted: int
    skipped: int
    original_weight_bytes: int
    packed_weight_bytes: int

    @property
    def saved_weight_bytes(self) -> int:
        return self.original_weight_bytes - self.packed_weight_bytes


def _patterns(items: str | Iterable[str] | None) -> tuple[str, ...]:
    return (items,) if isinstance(items, str) else tuple(items or ())


def _matches(name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(name, pattern) or pattern in name for pattern in patterns)


def _linear_aliases(root_module: nn.Module) -> Iterable[list[str]]:
    paths_by_layer = {}
    for name, layer in root_module.named_modules(remove_duplicate=False):
        if name and type(layer) is nn.Linear:
            paths_by_layer.setdefault(id(layer), []).append(name)
    return paths_by_layer.values()


def _is_frozen_linear(layer: nn.Linear, min_features: int) -> bool:
    weight = layer.weight
    return (
        min(layer.in_features, layer.out_features) >= min_features
        and weight is not None and not weight.requires_grad and not weight.is_meta
        and weight.untyped_storage().size() > 0
        and (layer.bias is None or not layer.bias.requires_grad)
    )


def _uses_block_swap(model: nn.Module) -> bool:
    if not getattr(model, "blocks_to_swap", 0):
        return False
    offloader = getattr(model, "offloader", None)
    if offloader is not None:
        if offloader.transfer_dtype != "bf16":
            raise ValueError("Jetfire block swap requires block_swap_transfer_dtype=bf16")
        if offloader._cpu_weight_masters is not None:
            raise RuntimeError("Pack Jetfire weights before block swap prepares its CPU masters")
    return True


def _pack_frozen_weight(
    weight: torch.Tensor, scale_format: str, pack_device: torch.device | str | None,
) -> PackedBlockInt8Matrix:
    _check_float(weight, "weight")
    source = weight.detach().to(device=pack_device or weight.device)
    if source.device.type == "cpu":
        payload = pack_reference_to_triton(quantize_block_int8_2d(source, scale_format=scale_format))
    else:
        payload = triton_quantize_block_int8_2d(source, scale_format=scale_format)
    return payload.to(weight.device)


def _replace_layer(
    layer: nn.Linear, scale_format: str, mode: str, backward_scale_format: str, pack_device,
    *, block_swap: bool, stochastic_rounding: bool,
):
    payload = _pack_frozen_weight(layer.weight, scale_format, pack_device)
    replacement = JetfireTritonLinear(
        payload, layer.bias, scale_format=scale_format, mode=mode, backward_scale_format=backward_scale_format,
        block_swap=block_swap, stochastic_rounding=stochastic_rounding,
    )
    replacement.compute_dtype = layer.weight.dtype
    return replacement.train(layer.training)


def replace_linear_with_jetfire_triton(
    root_module: nn.Module,
    *,
    include_patterns: str | Iterable[str] | None = None,
    exclude_patterns: str | Iterable[str] | None = None,
    include_names: Collection[str] | None = None,
    scale_format: str = "e8m0",
    mode: str = "bidirectional_int8",
    backward_scale_format: str = "fp32",
    min_features: int = 32,
    pack_device: torch.device | str | None = None,
    stochastic_rounding: bool = False,
) -> JetfireReplaceSummary:
    """Replace plain frozen child linears in place; attach LoRA after converting.

    Match qualified names by glob or substring (exclude wins), or restrict
    them further by exact ``include_names``. Counts are per unique layer and
    all aliases must match. Already patched forwards are left intact.
    ``pack_device`` overrides where quantization runs, not layer residency.
    """
    _scale_dtype(scale_format)
    _check_backward_options(mode, backward_scale_format)
    block_swap = _uses_block_swap(root_module)
    include, exclude = _patterns(include_patterns), _patterns(exclude_patterns)
    converted = skipped = original_bytes = packed_bytes = 0
    for paths in _linear_aliases(root_module):
        layer = root_module.get_submodule(paths[0])
        if (
            (include_names is not None and any(name not in include_names for name in paths))
            or any((include and not _matches(name, include)) or _matches(name, exclude) for name in paths)
            or not _is_frozen_linear(layer, min_features)
            or "forward" in vars(layer)
        ):
            skipped += 1
            continue
        replacement = _replace_layer(
            layer, scale_format, mode, backward_scale_format, pack_device, block_swap=block_swap,
            stochastic_rounding=stochastic_rounding,
        )
        for name in paths:
            root_module.set_submodule(name, replacement)
        converted += 1
        original_bytes += layer.weight.nbytes
        packed_bytes += replacement.codes.nbytes + replacement.scale_bits.nbytes
    return JetfireReplaceSummary(converted, skipped, original_bytes, packed_bytes)
