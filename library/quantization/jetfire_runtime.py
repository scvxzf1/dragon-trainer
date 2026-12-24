"""Opt-in replacement of frozen linears before explicit LoRA attachment."""
from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

import torch
from torch import nn

from library.runtime.convrot.checks import raise_if_compiled

from .frozen_linear_wiring import (
    is_frozen_packable_linear as _is_frozen_linear,
    iter_unique_linear_aliases as _linear_aliases,
    uses_block_swap_for_packed_base,
)
from .jetfire_block_int8 import _K128
from .jetfire_triton import (
    JetfireTritonLinear,
    PackedBlockInt8Matrix,
    _check_backward_options,
    _check_float,
    _quantize_reference,
    _scale_dtype,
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


def _uses_block_swap(model: nn.Module) -> bool:
    return uses_block_swap_for_packed_base(model, method_name="Jetfire")


def _has_hooks(module: nn.Module) -> bool:
    return bool(module._forward_hooks or module._forward_pre_hooks
                or module._backward_hooks or module._backward_pre_hooks)


def _check_jetfire_uncompiled(model: nn.Module) -> None:
    # Qwen swap dispatch keeps the compiled callable outside the module tree.
    if getattr(model, "_qwen_image_2_1_blocks_compiled", False):
        raise RuntimeError("Install Jetfire before Qwen Image 2.1 block compilation")
    raise_if_compiled(model, context="Jetfire")


def _pack_frozen_weight(
    weight: torch.Tensor, scale_format: str, pack_device: torch.device | str | None,
) -> PackedBlockInt8Matrix:
    _check_float(weight, "weight")
    source = weight.detach().to(device=pack_device or weight.device)
    if source.device.type == "cpu":
        payload = _quantize_reference(source, scale_format)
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
    _k128_names: frozenset[str] = frozenset(),
) -> JetfireReplaceSummary:
    """Replace plain frozen child linears in place; attach LoRA after converting.

    Match qualified names by glob or substring (exclude wins), or restrict
    them further by exact ``include_names``. Counts are per unique layer and
    all aliases must match. Already patched forwards are left intact.
    ``pack_device`` overrides where quantization runs, not layer residency.
    """
    _scale_dtype(scale_format)
    if scale_format == _K128:
        raise ValueError("Use an explicit FFN down allowlist for Jetfire K128")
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
            or _has_hooks(layer)
        ):
            skipped += 1
            continue
        replacement = _replace_layer(
            layer, _K128 if paths[0] in _k128_names else scale_format, mode, backward_scale_format,
            pack_device, block_swap=block_swap,
            stochastic_rounding=stochastic_rounding,
        )
        for name in paths:
            root_module.set_submodule(name, replacement)
        converted += 1
        original_bytes += layer.weight.nbytes
        packed_bytes += replacement.codes.nbytes + replacement.scale_bits.nbytes
    return JetfireReplaceSummary(converted, skipped, original_bytes, packed_bytes)
