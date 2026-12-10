"""Opt-in replacement of frozen linears before explicit LoRA attachment."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

import torch
from torch import nn

from .jetfire_block_int8 import quantize_block_int8_2d
from .jetfire_triton import (
    JetfireTritonLinear,
    _check_backward_options,
    _check_float,
    _scale_dtype,
    pack_reference_to_triton,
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


def _replace_layer(layer: nn.Linear, scale_format: str, mode: str, backward_scale_format: str):
    weight = layer.weight.detach()
    _check_float(weight, "weight")
    payload = (
        pack_reference_to_triton(quantize_block_int8_2d(weight, scale_format=scale_format))
        if weight.device.type == "cpu" else weight
    )
    replacement = JetfireTritonLinear(
        payload, layer.bias, scale_format=scale_format, mode=mode, backward_scale_format=backward_scale_format,
    )
    replacement.compute_dtype = weight.dtype
    return replacement.train(layer.training)


def replace_linear_with_jetfire_triton(
    root_module: nn.Module,
    *,
    include_patterns: str | Iterable[str] | None = None,
    exclude_patterns: str | Iterable[str] | None = None,
    scale_format: str = "e8m0",
    mode: str = "bidirectional_int8",
    backward_scale_format: str = "fp32",
    min_features: int = 32,
) -> JetfireReplaceSummary:
    """Replace plain frozen child linears in place; attach LoRA after converting.

    Match qualified names by glob or substring (exclude wins). Counts are per
    unique layer. Shared layers are replaced only if all their paths match.
    Already patched forwards are left intact. CPU inputs are packed on CPU.
    """
    _scale_dtype(scale_format)
    _check_backward_options(mode, backward_scale_format)
    include, exclude = _patterns(include_patterns), _patterns(exclude_patterns)
    converted = skipped = original_bytes = packed_bytes = 0
    for paths in _linear_aliases(root_module):
        layer = root_module.get_submodule(paths[0])
        if (
            any((include and not _matches(name, include)) or _matches(name, exclude) for name in paths)
            or min(layer.in_features, layer.out_features) < min_features
            or layer.weight.requires_grad or (layer.bias is not None and layer.bias.requires_grad)
            or "forward" in vars(layer)
        ):
            skipped += 1
            continue
        replacement = _replace_layer(layer, scale_format, mode, backward_scale_format)
        for name in paths:
            root_module.set_submodule(name, replacement)
        converted += 1
        original_bytes += layer.weight.nbytes
        packed_bytes += replacement.codes.nbytes + replacement.scale_bits.nbytes
    return JetfireReplaceSummary(converted, skipped, original_bytes, packed_bytes)
