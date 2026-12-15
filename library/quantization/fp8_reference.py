"""FP32 reference for frozen FP8 linear layers and OCP MX scale layouts."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

FP8_E4M3_MAX = 448.0
FP8_E5M2_MAX = 57344.0
MXFP8_BLOCK_SIZE = 32
E8M0_ZERO_BLOCK_BYTE = 0x7F


def round_up(size: int, multiple: int) -> int:
    if multiple <= 0:
        raise ValueError("Padding multiple must be positive")
    return (size + multiple - 1) // multiple * multiple


def encode_e8m0(scales: Tensor) -> Tensor:
    """Match Float8_e8m0fnu's FP32 cast, including denormal tie breaking."""
    bits = scales.float().view(torch.int32)
    exponent = (bits >> 23) & 255
    fraction = bits & 0x7FFFFF
    increment = (fraction > 0x400000) | ((fraction == 0x400000) & (exponent > 0))
    return (exponent + increment).clamp_max(255).to(torch.uint8)


def decode_e8m0(codes: Tensor) -> Tensor:
    bits = codes.int() << 23
    bits = torch.where(codes == 0, 0x400000, bits)
    return torch.where(codes == 255, 0x7FC00000, bits).view(torch.float32)


def e8m0_scale_for_absmax(amax: Tensor) -> Tensor:
    """Return scale bytes. Compare significands to 448 = 1.75 * 2**8 without log2 rounding."""
    bits = amax.float().abs().view(torch.int32)
    exponent = bits >> 23
    scale = (exponent - 8 + ((bits & 0x7FFFFF) > 0x600000)).clamp(0, 254)
    scale = torch.where(bits == 0, E8M0_ZERO_BLOCK_BYTE, scale)
    return torch.where(exponent == 255, 255, scale).to(torch.uint8)


def fp8_max(dtype: torch.dtype) -> float:
    if dtype == torch.float8_e4m3fn:
        return FP8_E4M3_MAX
    if dtype == torch.float8_e5m2:
        return FP8_E5M2_MAX
    raise ValueError(f"Unsupported FP8 dtype: {dtype}")


def _quantize(values: Tensor, amax: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    limit = fp8_max(dtype)
    scales = torch.where(amax == 0, 1.0, (amax * (1.0 / limit)).clamp_min(2.0**-149))
    return (values / scales).clamp(-limit, limit).to(dtype), scales


def quantize_tensorwise_fp8(x: Tensor, dtype=torch.float8_e4m3fn) -> tuple[Tensor, Tensor]:
    values = x.float()
    return _quantize(values, values.abs().amax().reshape(1), dtype)


def quantize_rowwise_fp8(
    x: Tensor, *, col_scales=None, pad_k=16, dtype=torch.float8_e4m3fn,
) -> tuple[Tensor, Tensor, int]:
    width = x.shape[-1]
    values = x.reshape(-1, width).float()
    if col_scales is not None:
        values = values * col_scales.float().reshape(1, width)
    values = F.pad(values, (0, round_up(width, pad_k) - width))
    codes, scales = _quantize(values, values.abs().amax(dim=1, keepdim=True), dtype)
    return codes, scales, width


def _mx_pad(size: int, multiple: int) -> int:
    if multiple % MXFP8_BLOCK_SIZE:
        raise ValueError("MXFP8 padding must be a multiple of 32")
    return round_up(size, multiple)


def _quantize_mx(blocks: Tensor, dimensions: tuple[int, ...]) -> tuple[Tensor, Tensor]:
    amax = blocks.abs().amax(dim=dimensions, keepdim=True)
    scales = e8m0_scale_for_absmax(amax)
    normalized = torch.where(amax == 0, 0.0, blocks / decode_e8m0(scales))
    return normalized.to(torch.float8_e4m3fn), scales


def quantize_mxfp8_1x32(x: Tensor, *, pad_k=128) -> tuple[Tensor, Tensor, int]:
    width = x.shape[-1]
    padded = _mx_pad(width, pad_k)
    values = F.pad(x.reshape(-1, width).float(), (0, padded - width))
    blocks = values.reshape(values.size(0), -1, MXFP8_BLOCK_SIZE)
    codes, scales = _quantize_mx(blocks, (2,))
    return codes.reshape_as(values), scales.squeeze(2), width


def forward_scales(grid: Tensor) -> Tensor:
    return grid.repeat_interleave(MXFP8_BLOCK_SIZE, dim=0)


def backward_scales(grid: Tensor) -> Tensor:
    return forward_scales(grid.T)


def quantize_mxfp8_2d_32x32(
    w: Tensor, *, pad_k=128, pad_n=128,
) -> tuple[Tensor, Tensor, Tensor, int, int]:
    rows, width = w.shape
    height, padded = _mx_pad(rows, pad_n), _mx_pad(width, pad_k)
    values = F.pad(w.float(), (0, padded - width, 0, height - rows))
    blocks = values.reshape(height // 32, 32, padded // 32, 32)
    codes, scales = _quantize_mx(blocks, (1, 3))
    grid = scales[:, 0, :, 0]
    return codes.reshape_as(values), grid, forward_scales(grid), rows, width


def swizzle_mxfp8_scales_32_4_4(scales_u8: Tensor) -> Tensor:
    outer, inner = scales_u8.shape
    height, width = round_up(outer, 128), round_up(inner, 4)
    padded = F.pad(scales_u8, (0, width - inner, 0, height - outer), value=E8M0_ZERO_BLOCK_BYTE)
    tiles = padded.reshape(height // 128, 4, 32, width // 4, 4)
    return tiles.permute(0, 3, 2, 1, 4).contiguous().view(-1)


def unswizzle_mxfp8_scales_32_4_4(swizzled_u8: Tensor, outer: int, inner: int) -> Tensor:
    height, width = round_up(outer, 128), round_up(inner, 4)
    tiles = swizzled_u8.reshape(height // 128, width // 4, 32, 4, 4)
    padded = tiles.permute(0, 3, 2, 1, 4).reshape(height, width)
    return padded[:outer, :inner].contiguous()


def _decode_mx(codes: Tensor, scales: Tensor) -> Tensor:
    return codes.float() * decode_e8m0(scales).repeat_interleave(MXFP8_BLOCK_SIZE, dim=1)


def _independent_mx(values: Tensor) -> Tensor:
    codes, scales, width = quantize_mxfp8_1x32(values)
    return _decode_mx(codes, scales)[:, :width]


def _shared_mx(weight: Tensor) -> Tensor:
    codes, _, scales, rows, width = quantize_mxfp8_2d_32x32(weight)
    return _decode_mx(codes, scales)[:rows, :width]


def mxfp8_weight_errors(weight: Tensor) -> dict[str, float]:
    """Relative L2 errors for independently packed directions and the shared grid."""
    values = weight.float()
    norm = values.norm().clamp_min(torch.finfo(torch.float32).tiny)
    return {
        "independent_1x32_fwd": ((_independent_mx(values) - values).norm() / norm).item(),
        "independent_1x32_bwd": ((_independent_mx(values.T).T - values).norm() / norm).item(),
        "shared_32x32": ((_shared_mx(values) - values).norm() / norm).item(),
    }


def _tensorwise(values: Tensor) -> Tensor:
    codes, scales = quantize_tensorwise_fp8(values)
    return codes.float() * scales


def _rowwise(values: Tensor, col_scales=None) -> Tensor:
    codes, scales, width = quantize_rowwise_fp8(values, col_scales=col_scales)
    return codes[:, :width].float() * scales


def reference_fp8_forward_backward(
    x: Tensor, w: Tensor, dy: Tensor, *, recipe: str, bias: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    with torch.autocast(x.device.type, enabled=False):
        return _reference_products(x, w, dy, recipe, bias)


def _reference_products(x, w, dy, recipe, bias):
    inputs, gradients = x.reshape(-1, x.shape[-1]), dy.reshape(-1, dy.shape[-1])
    if recipe == "rowwise":
        codes, scales, width = quantize_rowwise_fp8(w)
        weight = codes[:, :width].float()
        output = (_rowwise(inputs) @ weight.T) * scales.T
        dx = _rowwise(gradients, scales) @ weight
    elif recipe in ("tensorwise", "mxfp8_2d", "mxfp8_1x32"):
        quantize = _tensorwise if recipe == "tensorwise" else _independent_mx
        weight = _shared_mx(w) if recipe == "mxfp8_2d" else quantize(w)
        transposed = quantize(w.T) if recipe == "mxfp8_1x32" else weight.T
        output = quantize(inputs) @ weight.T
        dx = quantize(gradients) @ transposed.T
    else:
        raise ValueError(f"Unsupported FP8 recipe: {recipe}")
    if bias is not None:
        output = output + bias.float()
    return output.reshape(*x.shape[:-1], w.size(0)), dx.reshape_as(x)
