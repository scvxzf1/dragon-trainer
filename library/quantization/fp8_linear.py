"""Frozen FP8 linear with bidirectional scaled_mm and reloadable swap payloads."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from functools import lru_cache

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from library.runtime.block_swap_payload import BlockSwapManagedTensor

from .fp8_reference import (
    backward_scales,
    quantize_mxfp8_1x32,
    quantize_mxfp8_2d_32x32,
    quantize_rowwise_fp8,
    quantize_tensorwise_fp8,
    round_up,
    swizzle_mxfp8_scales_32_4_4,
)

RECIPES = ("tensorwise", "rowwise", "mxfp8_2d")


def _payloads(packed):
    for field in fields(packed):
        value = getattr(packed, field.name)
        if isinstance(value, Tensor):
            yield field.name, value


class _PackedWeight:
    def to(self, device):
        return replace(self, **{name: value.to(device=device) for name, value in _payloads(self)})


@dataclass(frozen=True)
class PackedFp8Weight(_PackedWeight):
    shape: tuple[int, int]
    q_u8: Tensor
    scale_bits: Tensor
    recipe: str
    bias: Tensor | None = None

    @property
    def scales(self) -> Tensor:
        return self.scale_bits.view(torch.float32)


@dataclass(frozen=True)
class PackedMxfp8Weight(_PackedWeight):
    shape: tuple[int, int]
    q_u8: Tensor
    fwd_scales_u8: Tensor
    bwd_scales_u8: Tensor
    bias: Tensor | None = None
    recipe = "mxfp8_2d"


@torch.no_grad()
def pack_fp8_weight(weight: Tensor, *, recipe="rowwise", pack_device=None) -> PackedFp8Weight | PackedMxfp8Weight:
    if recipe not in RECIPES:
        raise ValueError(f"Unsupported FP8 recipe: {recipe}")
    rows, width = weight.shape
    values = weight.detach().to(device=pack_device).contiguous()
    if recipe == "mxfp8_2d":
        codes, grid, forward, _, _ = quantize_mxfp8_2d_32x32(values)
        return PackedMxfp8Weight(
            (rows, width), codes.view(torch.uint8), swizzle_mxfp8_scales_32_4_4(forward),
            swizzle_mxfp8_scales_32_4_4(backward_scales(grid)),
        )
    values = F.pad(values, (0, round_up(width, 16) - width, 0, round_up(rows, 16) - rows))
    if recipe == "rowwise":
        codes, scales, _ = quantize_rowwise_fp8(values)
    else:
        codes, scales = quantize_tensorwise_fp8(values)
    return PackedFp8Weight((rows, width), codes.view(torch.uint8), scales.view(torch.int32), recipe)


def _quantize_input(values, packed, backward):
    matrix = values.reshape(-1, values.shape[-1]).contiguous()
    if packed.recipe == "tensorwise":
        width = matrix.size(1)
        return quantize_tensorwise_fp8(F.pad(matrix, (0, round_up(width, 16) - width)))
    if packed.recipe == "rowwise":
        columns = packed.scales[:matrix.size(1)] if backward else None
        if matrix.is_cuda:
            from .fp8_triton import triton_quantize_rowwise_fp8

            return triton_quantize_rowwise_fp8(matrix, col_scales=columns)
        return quantize_rowwise_fp8(matrix, col_scales=columns)[:2]
    if matrix.is_cuda:
        from .fp8_triton import triton_quantize_mxfp8_1x32_swizzled

        return triton_quantize_mxfp8_1x32_swizzled(matrix)
    codes, scales, _ = quantize_mxfp8_1x32(matrix)
    return codes, swizzle_mxfp8_scales_32_4_4(scales)


def _weight_matrix(packed, backward):
    codes = packed.q_u8
    if backward:
        return codes.T.contiguous().T.view(torch.float8_e4m3fn)
    return codes.view(torch.float8_e4m3fn).T


def _scaled_mm(left, right, scale_a, packed, backward):
    swizzle = None
    if packed.recipe == "mxfp8_2d":
        scaling = F.ScalingType.BlockWise1x32
        swizzle = F.SwizzleType.SWIZZLE_32_4_4
        scale_a = scale_a.view(torch.float8_e8m0fnu)
        raw = packed.bwd_scales_u8 if backward else packed.fwd_scales_u8
        scale_b = raw.view(torch.float8_e8m0fnu)
    elif packed.recipe == "rowwise":
        scaling = F.ScalingType.RowWise
        scale_b = packed.scales.new_ones((1, right.size(1))) if backward else packed.scales.T
    else:
        scaling = F.ScalingType.TensorWise
        scale_b = packed.scales
    return F.scaled_mm(
        left, right, scale_a=scale_a, scale_recipe_a=scaling, scale_b=scale_b, scale_recipe_b=scaling,
        swizzle_a=swizzle, swizzle_b=swizzle, output_dtype=torch.bfloat16, use_fast_accum=False,
    )


def _product(values, packed, backward):
    rows, width = packed.shape
    if values.shape[-1] != (rows if backward else width):
        raise ValueError("FP8 linear input dimension does not match the packed weight")
    codes, scales = _quantize_input(values, packed, backward)
    right = _weight_matrix(packed, backward)
    output = _scaled_mm(codes, right, scales, packed, backward)
    output = output[:, :width if backward else rows]
    if not backward and packed.bias is not None:
        output = output + packed.bias
    return output.reshape(*values.shape[:-1], -1)


def _probe_direction(values, packed, backward):
    try:
        result = _product(values, packed, backward)
        if not torch.isfinite(result).all().item():
            raise RuntimeError("non-finite scaled_mm result")
    except (MemoryError, torch.cuda.OutOfMemoryError):
        raise
    except RuntimeError as error:
        direction = "backward" if backward else "forward"
        return f"{direction}: {type(error).__name__}: {error}"
    return None


@lru_cache(maxsize=None)
def _probe(recipe: str, device: torch.device) -> tuple[bool, str]:
    if recipe not in RECIPES:
        return False, f"Unknown FP8 recipe: {recipe}"
    if device.type != "cuda" or not torch.cuda.is_available():
        return False, f"CUDA required for FP8 scaled_mm on {device}"
    try:
        with torch.cuda.device(device):
            weight = torch.ones((128, 128), device=device, dtype=torch.bfloat16)
            packed = pack_fp8_weight(weight, recipe=recipe)
            attempts = (_probe_direction(weight[:32], packed, False), _probe_direction(weight[:32], packed, True))
            failures = [reason for reason in attempts if reason]
            if failures:
                return False, "; ".join(failures)
    except (MemoryError, torch.cuda.OutOfMemoryError):
        raise
    except RuntimeError as error:
        return False, f"{type(error).__name__}: {error}"
    return True, "forward and backward scaled_mm succeeded"


def probe_fp8_hardware_support(recipe, device=None) -> tuple[bool, str]:
    try:
        target = torch.device("cuda" if device is None else device)
        if target.type == "cuda" and target.index is None and torch.cuda.is_available():
            target = torch.device("cuda", torch.cuda.current_device())
        return _probe(recipe, target)
    except (MemoryError, torch.cuda.OutOfMemoryError):
        raise
    except RuntimeError as error:
        return False, f"{type(error).__name__}: {error}"


def clear_fp8_hardware_probe_cache() -> None:
    _probe.cache_clear()


def require_fp8_hardware_support(recipe, device=None) -> None:
    supported, reason = probe_fp8_hardware_support(recipe, device)
    if not supported:
        raise RuntimeError(f"FP8 {recipe} unsupported on {device or 'cuda'}: {reason}")


class Fp8LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, source):
        packed = source() if callable(source) else source
        require_fp8_hardware_support(packed.recipe, inputs.device)
        if ctx.needs_input_grad[0]:
            ctx.source = source
            ctx.spec = packed.shape, packed.recipe
        return _product(inputs, packed.to(inputs.device), False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None
        packed = ctx.source() if callable(ctx.source) else ctx.source
        if (packed.shape, packed.recipe) != ctx.spec:
            raise RuntimeError("Block swap provider changed FP8 shape or recipe during backward")
        return _product(grad_output, packed.to(grad_output.device), True), None


class Fp8Linear(nn.Module):
    def __init__(self, packed: PackedFp8Weight | PackedMxfp8Weight, *, block_swap=False):
        super().__init__()
        self.out_features, self.in_features = packed.shape
        self.recipe = packed.recipe
        self.block_swap = block_swap
        self.compute_dtype = torch.bfloat16
        self.register_parameter("weight", None)
        if packed.bias is None:
            self.register_buffer("bias", None)
        for name, tensor in _payloads(packed):
            if block_swap:
                self.add_module(f"_swap_{name}", BlockSwapManagedTensor(tensor))
            else:
                self.register_buffer(name, tensor)

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, recipe="rowwise", pack_device=None, block_swap=False):
        packed = pack_fp8_weight(linear.weight, recipe=recipe, pack_device=pack_device)
        if linear.bias is not None:
            bias = linear.bias.detach().to(device=packed.q_u8.device, dtype=torch.bfloat16, copy=True)
            packed = replace(packed, bias=bias)
        return cls(packed, block_swap=block_swap)

    def __getattr__(self, name):
        carrier = self._modules.get(f"_swap_{name}")
        if isinstance(carrier, BlockSwapManagedTensor):
            return carrier.weight
        return super().__getattr__(name)

    def _apply(self, fn, recurse=True):
        def preserve_payload(tensor):
            if tensor.dtype == torch.bfloat16:
                return fn(tensor.view(torch.int16)).view(torch.bfloat16)
            return fn(tensor)

        return super()._apply(preserve_payload, recurse=recurse)

    def _pack(self):
        shape = self.out_features, self.in_features
        if self.recipe == "mxfp8_2d":
            return PackedMxfp8Weight(shape, self.q_u8, self.fwd_scales_u8, self.bwd_scales_u8, self.bias)
        return PackedFp8Weight(shape, self.q_u8, self.scale_bits, self.recipe, self.bias)

    @property
    def packed_weight(self):
        return self._pack()

    def forward(self, inputs: Tensor) -> Tensor:
        return Fp8LinearFunction.apply(inputs, self._pack if self.block_swap else self._pack())
