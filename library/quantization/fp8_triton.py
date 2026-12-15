"""Single-pass FP8 quantizers with software RNE packing for pre-Ada CUDA."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fp8_reference import _mx_pad, fp8_max, round_up


@triton.jit
def _fp8_bytes(values, E5: tl.constexpr):
    SHIFT: tl.constexpr = 21 if E5 else 20
    BIAS: tl.constexpr = 112 if E5 else 120
    MAGIC: tl.constexpr = 128.0 if E5 else 16384.0
    bits = values.to(tl.int32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    sign = (bits >> 24) & 128
    rounding = (1 << (SHIFT - 1)) - 1 + ((magnitude >> SHIFT) & 1)
    normal = (magnitude - (BIAS << 23) + rounding) >> SHIFT
    subnormal = (tl.abs(values) + MAGIC).to(tl.int32, bitcast=True) - ((134 if E5 else 141) << 23)
    packed = tl.where(magnitude < ((BIAS + 1) << 23), subnormal, normal)
    return (packed | sign).to(tl.uint8)


@triton.jit
def _row_kernel(
    inputs, columns, codes, scales, width, padded,
    LIMIT: tl.constexpr, E5: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    indices = tl.arange(0, BLOCK)
    values = tl.load(inputs + row * width + indices, indices < width, 0.0).to(tl.float32)
    if columns is not None:
        factors = tl.load(columns + indices, indices < width, 0.0).to(tl.float32)
        values = values * factors
    magnitude = tl.abs(values).to(tl.int32, bitcast=True)
    maximum = tl.max(magnitude, axis=0)
    amax = maximum.to(tl.float32, bitcast=True)
    minimum = tl.full((), 1, tl.int32).to(tl.float32, bitcast=True)
    scale = tl.where(amax == 0, 1.0, tl.maximum(amax * (1.0 / LIMIT), minimum))
    normalized = tl.clamp(tl.div_rn(values, scale), -LIMIT, LIMIT)
    invalid = (maximum > 0x7F800000) | (magnitude >= 0x7F800000)
    packed = tl.where(invalid, 127, _fp8_bytes(normalized, E5))
    tl.store(scales + row, tl.where(maximum > 0x7F800000, amax, scale))
    tl.store(codes + row * padded + indices, packed, indices < padded)


@triton.jit
def _mx_kernel(inputs, codes, scales, rows, width, padded, inner_tiles, GROUPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    groups = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    indices = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = (row < rows) & (indices < width)
    values = tl.load(inputs + row * width + indices, mask, 0.0).to(tl.float32)
    bits = tl.max(tl.abs(values).to(tl.int32, bitcast=True), axis=1)
    exponent = (bits >> 23) - 8 + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)
    byte = tl.where(bits == 0, 127, tl.maximum(exponent, 0))
    scale = tl.where(byte == 0, 0x400000, byte << 23).to(tl.float32, bitcast=True)
    normalized = tl.where(bits[:, None] == 0, 0.0, tl.div_rn(values, scale[:, None]))
    tile = (row // 128) * inner_tiles + groups // 4
    offset = tile * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + groups % 4
    invalid = bits >= 0x7F800000
    packed = tl.where(invalid[:, None], 127, _fp8_bytes(normalized, False))
    tl.store(scales + offset, tl.where(invalid, 255, byte), groups < inner_tiles * 4)
    tl.store(codes + row * padded + indices, packed, (row < rows) & (indices < padded))


def _matrix(x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Triton FP8 quantization requires a CUDA FP16, BF16 or FP32 tensor")
    return x.contiguous().view(-1, x.size(-1))


def triton_quantize_rowwise_fp8(
    x: torch.Tensor, col_scales=None, pad_k=16, dtype=torch.float8_e4m3fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = _matrix(x)
    rows, width = inputs.shape
    padded = round_up(width, pad_k)
    limit = fp8_max(dtype)
    if col_scales is not None:
        if col_scales.device != x.device or col_scales.numel() != width:
            raise ValueError("col_scales must have K entries on the input device")
        col_scales = col_scales.contiguous()
    codes = torch.empty((rows, padded), dtype=torch.uint8, device=x.device)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    block = triton.next_power_of_2(padded)
    with torch.cuda.device(x.device):
        _row_kernel[(rows,)](inputs, col_scales, codes, scales, width, padded, limit,
                             dtype == torch.float8_e5m2, block, num_warps=8 if block >= 4096 else 4)
    return codes.view(dtype), scales


def triton_quantize_mxfp8_1x32_swizzled(x: torch.Tensor, pad_k=128) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = _matrix(x)
    rows, width = inputs.shape
    padded = _mx_pad(width, pad_k)
    height, inner = round_up(rows, 128), round_up(padded // 32, 4)
    codes = torch.empty((rows, padded), dtype=torch.uint8, device=x.device)
    scales = torch.empty(height * inner, dtype=torch.uint8, device=x.device)
    groups = min(32, triton.next_power_of_2(inner))
    with torch.cuda.device(x.device):
        _mx_kernel[(height, triton.cdiv(inner, groups))](inputs, codes, scales, rows, width, padded, inner // 4, groups)
    return codes.view(torch.float8_e4m3fn), scales
