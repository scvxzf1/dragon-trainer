"""Attach experimental Jetfire packed weights after training adapters apply."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from library.runtime.block_swap_payload import BlockSwapManagedTensor
from library.runtime.convrot.checks import raise_if_compiled

from .frozen_linear_wiring import (
    _org_forward_owner as _org_forward_owner,
    collect_loras_by_linear,
    install_lora_base_forward,
    is_in_quant_scope,
)
from .jetfire_block_int8 import _K128
from .jetfire_runtime import (
    _check_jetfire_uncompiled,
    _has_hooks,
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
    jetfire_triton_linear_lora,
    jetfire_triton_prequantized_linear,
    jetfire_triton_prequantized_lora_linear,
)
from ._jetfire_cuda_ops import ensure_jetfire_cuda_loaded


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
    k128_projections: int = 0


def _in_scope(name: str, scope: str) -> bool:
    return is_in_quant_scope(name, scope, excluded_names=(_Z_IMAGE_TIMESTEP_DTYPE_PROJECTION,))


def _k128_down_names(family: str, blocks: str) -> frozenset[str]:
    """Opt into explicit main-stack FFN down projections only, never a text/refiner stack."""
    if not blocks.strip():
        return frozenset()
    from library.models.family_registry import get_model_family_spec

    from .policy import static_mlp_spec

    indices = [item.strip() for item in blocks.split(",")]
    if not all(item.isascii() and item.isdecimal() for item in indices):
        raise ValueError("DRAGON_JETFIRE_K128_BLOCKS must contain comma-separated nonnegative block indices")
    root = get_model_family_spec(family).topology.block_container
    down = {
        "anima": "layer2", "krea2_raw": "down", "z_image": "w2",
        "qwen_image_2_1": "out", "moss_image": "ffn_down",
    }.get(family)
    spec = static_mlp_spec(family)
    if spec is None or down not in spec[1]:
        raise ValueError(f"Unsupported Jetfire K128 family: {family!r}")
    return frozenset(f"{root}.{int(index)}.{spec[0]}.{down}" for index in indices)


def _validate_k128(unet, aliases, loras, names, mode, scale_format, min_features, scope):
    if scale_format == _K128:
        raise ValueError("Use an explicit FFN down allowlist for Jetfire K128")
    if not names:
        return 0
    if mode != "bidirectional_int8" or scale_format != "e8m0":
        raise ValueError("Jetfire K128 requires bidirectional_int8 with E8M0 forward scales")
    # Validate the whole selection before releasing any dense weight storage.
    matched = set()
    count = 0
    for paths in aliases:
        if names.isdisjoint(paths):
            continue
        layer = unet.get_submodule(paths[0])
        custom_forward = id(layer) not in loras and ("forward" in vars(layer) or _has_hooks(layer))
        if (not names.issuperset(paths) or not all(_in_scope(path, scope) for path in paths)
                or not _is_frozen_linear(layer, min_features) or layer.in_features % 128
                or layer.out_features % 128 or custom_forward):
            raise ValueError(f"Ineligible or partially selected Jetfire K128 projection: {paths}")
        matched.update(paths)
        count += 1
    if names - matched:
        raise ValueError(f"Missing Jetfire K128 projections: {sorted(names - matched)}")
    return count


def _loras_by_linear(network: nn.Module) -> dict[int, list[nn.Module]]:
    return collect_loras_by_linear(network, method_name="Jetfire")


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
        if getattr(layer, "_jetfire_rowwise", False):
            from .jetfire_rowwise import rowwise_linear

            return rowwise_linear(inputs, pack, mode, backward_scale_format, stochastic_rounding)
        packed, bias = payload(inputs)
        return jetfire_triton_linear(
            inputs, None, bias,
            scale_format=scale_format, prequantized_weight=packed, mode=mode,
            backward_scale_format=backward_scale_format, stochastic_rounding=stochastic_rounding,
        )

    def prequantized(carrier, codes, scales, x_scale_format):
        if getattr(layer, "_jetfire_rowwise", False):
            from .jetfire_rowwise import rowwise_linear

            return rowwise_linear(
                carrier, pack, mode, backward_scale_format, stochastic_rounding,
                codes=codes, scales=scales, x_format=x_scale_format,
            )
        packed, bias = payload(carrier)
        return jetfire_triton_prequantized_linear(
            carrier, codes, scales, bias, x_scale_format=x_scale_format, prequantized_weight=packed,
            mode=mode, backward_scale_format=backward_scale_format, stochastic_rounding=stochastic_rounding,
        )

    def forward_lora(inputs: torch.Tensor, lora_h: torch.Tensor, lora_w: torch.Tensor) -> torch.Tensor:
        packed, bias = payload(inputs)
        return jetfire_triton_linear_lora(
            inputs, lora_h, lora_w, bias, scale_format=scale_format, prequantized_weight=packed,
            mode=mode, backward_scale_format=backward_scale_format, stochastic_rounding=stochastic_rounding,
        )

    def prequantized_lora(carrier, codes, scales, x_scale_format, lora_h, lora_w):
        packed, bias = payload(carrier)
        return jetfire_triton_prequantized_lora_linear(
            carrier, codes, scales, lora_h, lora_w, bias, x_scale_format=x_scale_format,
            prequantized_weight=packed, mode=mode, backward_scale_format=backward_scale_format,
            stochastic_rounding=stochastic_rounding,
        )

    layer._jetfire_prequant_base_forward = prequantized
    layer._jetfire_base_forward = forward
    layer._jetfire_fused_lora_forward = forward_lora
    layer._jetfire_prequant_fused_lora_forward = prequantized_lora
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
    freed_bytes = install_lora_base_forward(layer, loras, base_forward)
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
    _k128_names: frozenset[str] = frozenset(),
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
    _check_jetfire_uncompiled(unet)
    raise_if_compiled(network, context="Jetfire")
    ensure_jetfire_cuda_loaded()
    block_swap = _uses_block_swap(unet)
    loras_by_linear = _loras_by_linear(network)
    from .jetfire_fused_wiring import (
        apply_jetfire_fused_nonlinear,
        bind_jetfire_consumers,
        include_inner_adapters,
        install_jetfire_projection_hooks,
    )

    include_inner_adapters(loras_by_linear)

    aliases = tuple(_linear_aliases(unet))
    from ._jetfire_hip_ops import apply_bw_rowwise_to_training_model, bw_int8_backend_mode
    from library.runtime.device_backend import is_rocm_backend

    bw_backend = bw_int8_backend_mode()
    if (bw_backend != "off" and is_rocm_backend() and not block_swap
            and not fused_nonlinear and not _k128_names and mode == "bidirectional_int8"):
        use_timestep_mask = bool(
            getattr(getattr(network, "cfg", None), "use_timestep_mask", False)
            or getattr(network, "use_timestep_mask", False)
        )
        lp, mr, sk, fb, pb = apply_bw_rowwise_to_training_model(
            unet=unet, aliases=aliases, loras_by_linear=loras_by_linear,
            in_scope_fn=_in_scope, is_frozen_fn=_is_frozen_linear,
            install_lora_fn=install_lora_base_forward,
            min_features=min_features, scope=scope, pack_device=pack_device,
            backend=bw_backend, mode=mode, scale_format=scale_format,
            backward_scale_format=backward_scale_format,
            use_timestep_mask=use_timestep_mask,
        )
        return JetfireApplySummary(
            lora_patched=lp, module_replaced=mr, skipped=sk,
            freed_base_bytes=fb, packed_bytes=pb, mode=f"bw_{bw_backend}_rowwise",
            scope=scope, scale_format="rowwise", backward_scale_format="rowwise",
        )
    k128_count = _validate_k128(
        unet, aliases, loras_by_linear, _k128_names, mode, scale_format, min_features, scope,
    )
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
            layer, loras, mode=mode, scale_format=_K128 if paths[0] in _k128_names else scale_format,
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
        stochastic_rounding=stochastic_rounding, _k128_names=_k128_names,
    )
    if fused_nonlinear:
        fused_summary = apply_jetfire_fused_nonlinear(unet, scale_format=scale_format)
        if (not block_swap and getattr(unet, "selective_checkpoint", "off") in {"off", "split_attention"}
                and mode == "bidirectional_int8" and not stochastic_rounding
                and scale_format == "e8m0" and backward_scale_format == "fp32"):
            for block in unet.modules():
                if type(block).__module__ == "library.anima.models" and type(block).__name__ == "Block":
                    block._jetfire_down_checkpoint = True
    else:
        bind_jetfire_consumers(unet, scale_format=scale_format)
        install_jetfire_projection_hooks(unet)
        fused_summary = None
    return JetfireApplySummary(
        lora_patched=lora_patched,
        k128_projections=k128_count,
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
