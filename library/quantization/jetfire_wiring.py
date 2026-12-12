"""Attach experimental Jetfire packed weights after training adapters apply."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import nn

from library.runtime.block_swap_payload import BlockSwapManagedTensor
from library.runtime.convrot.checks import is_dora_module, raise_if_compiled
from library.runtime.convrot.free_base import free_linear_weight_storage

from .jetfire_runtime import (
    _is_frozen_linear,
    _linear_aliases,
    _pack_frozen_weight,
    _uses_block_swap,
    replace_linear_with_jetfire_triton,
)
from .jetfire_triton import (
    PackedBlockInt8Matrix,
    _SWAP_BIAS,
    _SWAP_CODES,
    _SWAP_SCALE_BITS,
    _check_backward_options,
    _packed_for_input,
    _scale_dtype,
    jetfire_triton_linear,
    jetfire_triton_prequantized_linear,
)


_MAIN_STACKS = {"blocks", "layers", "transformer_blocks", "single_blocks", "double_blocks"}
_EXCLUDED_FRAGMENTS = ("norm", "embed", "time", "final", "head", "adaln", "modulation")
_EXCLUDED_SEGMENTS = {"mod", "img_mod", "txt_mod"}
_MLP_PATHS = {"mlp", "feed_forward", "img_mlp", "txt_mlp"}
_MLP_PROJECTIONS = {
    "w1", "w2", "w3", "gate", "up", "down", "layer1", "layer2", "fc1", "fc2", "ffn_up_gate", "ffn_down",
}
_Z_IMAGE_TIMESTEP_DTYPE_PROJECTION = "t_embedder.mlp.0"


@dataclass(frozen=True)
class JetfireApplySummary:
    """Adapter count, unique plain Linear counts and weight bytes (no bias)."""

    lora_patched: int
    module_replaced: int
    skipped: int
    freed_base_bytes: int
    packed_bytes: int
    mode: str
    scope: str
    scale_format: str
    backward_scale_format: str
    fused_nonlinear_modules: int = 0
    fused_nonlinear_producers: int = 0
    fused_nonlinear_write_fp: int = 0


def _in_scope(name: str, scope: str) -> bool:
    if scope == "all":
        return name != _Z_IMAGE_TIMESTEP_DTYPE_PROJECTION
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


def _org_forward_owner(lora):
    return getattr(getattr(lora, "org_forward", None), "__self__", None)


def _loras_by_linear(network: nn.Module) -> dict[int, list[nn.Module]]:
    unet_loras = tuple(getattr(network, "unet_loras", ()))
    text_loras = tuple(getattr(network, "text_encoder_loras", ()))
    if any(is_dora_module(lora) for lora in (*unet_loras, *text_loras)):
        raise ValueError("Jetfire is not supported with DoRA adapters.")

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


def _make_base_forward(
    layer: nn.Linear, scale_format: str, mode: str, backward_scale_format: str,
    *, block_swap: bool = False, stochastic_rounding: bool = False,
):
    shape = (layer.out_features, layer.in_features)

    def pack() -> PackedBlockInt8Matrix:
        if block_swap:
            codes = getattr(layer, _SWAP_CODES).weight
            scale_bits = getattr(layer, _SWAP_SCALE_BITS).weight
        else:
            codes, scale_bits = layer._jetfire_codes, layer._jetfire_scale_bits
        scales = scale_bits.view(torch.float32) if scale_format == "fp32" else scale_bits
        return PackedBlockInt8Matrix._from_trusted(shape, codes, scales, scale_format)

    def payload(inputs):
        device = inputs.device
        packed = _packed_for_input(layer, pack, device)
        bias_payload = layer._modules.get(_SWAP_BIAS)
        bias = bias_payload.weight if bias_payload is not None else layer.bias
        if bias is not None and bias.device != device:
            bias = bias.to(device=device)
        return packed, bias

    def forward(inputs: torch.Tensor) -> torch.Tensor:
        packed, bias = payload(inputs)
        return jetfire_triton_linear(
            inputs, None, bias,
            scale_format=scale_format, prequantized_weight=packed, mode=mode,
            backward_scale_format=backward_scale_format, stochastic_rounding=stochastic_rounding,
        )

    def prequantized(carrier, codes, scales, x_scale_format):
        packed, bias = payload(carrier)
        return jetfire_triton_prequantized_linear(
            carrier, codes, scales, bias, x_scale_format=x_scale_format, prequantized_weight=packed,
            mode=mode, backward_scale_format=backward_scale_format, stochastic_rounding=stochastic_rounding,
        )

    layer._jetfire_prequant_base_forward = prequantized
    layer._jetfire_base_forward = forward
    layer._jetfire_scale_format = scale_format
    return forward


def _patch_lora_base(
    layer, loras, *, mode, scale_format, backward_scale_format, pack_device, block_swap, stochastic_rounding,
):
    packed = _pack_frozen_weight(layer.weight, scale_format, pack_device)
    scale_bits = packed.scales.view(torch.int32) if scale_format == "fp32" else packed.scales
    if block_swap:
        layer.add_module(_SWAP_CODES, BlockSwapManagedTensor(packed.codes))
        layer.add_module(_SWAP_SCALE_BITS, BlockSwapManagedTensor(scale_bits))
        if layer.bias is not None:
            layer.add_module(_SWAP_BIAS, BlockSwapManagedTensor(layer.bias))
            layer.bias = None
    else:
        layer.register_buffer("_jetfire_codes", packed.codes, persistent=False)
        layer.register_buffer("_jetfire_scale_bits", scale_bits, persistent=False)
    base_forward = _make_base_forward(
        layer, scale_format, mode, backward_scale_format, block_swap=block_swap,
        stochastic_rounding=stochastic_rounding,
    )
    adapter_ids = {id(lora) for lora in loras}
    for lora in loras:
        if id(_org_forward_owner(lora)) not in adapter_ids:
            lora.org_forward = base_forward
    freed_bytes = free_linear_weight_storage(layer)
    layer.weight.untyped_storage().resize_(0)
    return freed_bytes, packed.codes.nbytes + scale_bits.nbytes


def apply_jetfire_to_training_model(
    unet: nn.Module,
    network: nn.Module,
    *,
    mode: str = "bidirectional_int8",
    scale_format: str = "e8m0",
    backward_scale_format: str = "fp32",
    scope: str = "main_blocks",
    min_features: int = 32,
    pack_device: torch.device | str | None = None,
    stochastic_rounding: bool = False,
    fused_nonlinear: bool = False,
) -> JetfireApplySummary:
    """Pack frozen DiT linears after ``network.apply_to`` and before compile.

    Unpatched aliases must all match the selected scope. Stacked adapters
    keep their call chain, with the shared base projection packed only once.
    With block swap, install the carriers before the offloader captures masters.
    """
    _check_backward_options(mode, backward_scale_format)
    _scale_dtype(scale_format)
    if scope not in {"main_blocks", "mlp", "all"}:
        raise ValueError(f"scope must be main_blocks, mlp or all, got {scope!r}")
    raise_if_compiled(unet, context="Jetfire")
    raise_if_compiled(network, context="Jetfire")
    block_swap = _uses_block_swap(unet)
    loras_by_linear = _loras_by_linear(network)
    if fused_nonlinear:
        from .jetfire_fused_wiring import apply_jetfire_fused_nonlinear, include_inner_adapters

        include_inner_adapters(loras_by_linear)

    aliases = tuple(_linear_aliases(unet))
    replacement_names: set[str] = set()
    lora_patched = patched_bases = freed_base_bytes = packed_bytes = 0
    for paths in aliases:
        if not all(_in_scope(name, scope) for name in paths):
            continue
        layer = unet.get_submodule(paths[0])
        if not _is_frozen_linear(layer, min_features):
            continue
        loras = loras_by_linear.get(id(layer))
        if not loras:
            replacement_names.update(paths)
            continue
        freed, packed = _patch_lora_base(
            layer, loras, mode=mode, scale_format=scale_format,
            backward_scale_format=backward_scale_format, pack_device=pack_device, block_swap=block_swap,
            stochastic_rounding=stochastic_rounding,
        )
        lora_patched += len(loras)
        patched_bases += 1
        freed_base_bytes += freed
        packed_bytes += packed

    replaced = replace_linear_with_jetfire_triton(
        unet, include_names=replacement_names, mode=mode, scale_format=scale_format,
        backward_scale_format=backward_scale_format, min_features=min_features, pack_device=pack_device,
        stochastic_rounding=stochastic_rounding,
    )
    fused_summary = apply_jetfire_fused_nonlinear(unet, scale_format=scale_format) if fused_nonlinear else None
    return JetfireApplySummary(
        lora_patched=lora_patched,
        module_replaced=replaced.converted,
        skipped=len(aliases) - patched_bases - replaced.converted,
        freed_base_bytes=freed_base_bytes + replaced.original_weight_bytes,
        packed_bytes=packed_bytes + replaced.packed_weight_bytes,
        mode=mode,
        scope=scope,
        scale_format=scale_format,
        backward_scale_format=backward_scale_format,
        fused_nonlinear_modules=fused_summary.enabled_modules if fused_summary is not None else 0,
        fused_nonlinear_producers=fused_summary.fused_producers if fused_summary is not None else 0,
        fused_nonlinear_write_fp=fused_summary.write_fp_producers if fused_summary is not None else 0,
    )
