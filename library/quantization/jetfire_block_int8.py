"""Reference symmetric INT8 quantization on a square grid with optional shared scales."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ._hybrid_spec import ceil_div


_SCALE_DTYPES = {"fp16": torch.float16, "e8m0": torch.uint8, "fp32": torch.float32}
_K128 = "e8m0_k128"
_INT8_MAX = 127
_FP32_MIN_SUBNORMAL = 2.0 ** -149


@dataclass(frozen=True)
class BlockInt8Tensor:
    """Codes are [row tiles, column tiles, tile rows, tile columns]."""

    shape: tuple[int, ...]
    codes: torch.Tensor
    scales: torch.Tensor

    @property
    def block_size(self) -> int:
        return self.codes.shape[-1]


@dataclass(frozen=True)
class BlockInt8Bytes:
    code_bytes: int
    scale_bytes: int
    bf16_bytes: int

    @property
    def packed_bytes(self) -> int:
        return self.code_bytes + self.scale_bytes

    @property
    def compression_ratio(self) -> float:
        """Original BF16 bytes divided by packed bytes."""
        return self.bf16_bytes / self.packed_bytes if self.packed_bytes else 1.0


def _scale_dtype(scale_format: str) -> torch.dtype:
    if scale_format not in _SCALE_DTYPES:
        raise ValueError(f"scale_format must be one of {tuple(_SCALE_DTYPES)}, got {scale_format!r}")
    return _SCALE_DTYPES[scale_format]


def _matrix_shape(shape: tuple[int, ...]) -> tuple[int, int]:
    if not shape or any(type(axis) is not int or axis < 0 for axis in shape):
        raise ValueError("Expected a (*, K) shape with nonnegative integer dimensions")
    return math.prod(shape[:-1]), shape[-1]


def _tile_grid(shape: tuple[int, ...], block_size: int) -> tuple[int, int]:
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    rows, columns = _matrix_shape(shape)
    return ceil_div(rows, block_size), ceil_div(columns, block_size)


def _tile_scale_dtype(scale_format: str, block_size: int, columns: int, stochastic: bool = False) -> torch.dtype:
    if scale_format != _K128:
        return _scale_dtype(scale_format)
    if block_size != 32 or columns % 128 or stochastic:
        raise ValueError("Jetfire K128 requires aligned 32x128 forward quantization")
    return torch.uint8


def estimate_block_int8_bytes(
    shape: tuple[int, ...], *, scale_format: str = "fp32", block_size: int = 32,
) -> BlockInt8Bytes:
    """Count padded codes and stored scales for an activation or weight tensor."""
    row_tiles, column_tiles = _tile_grid(shape, block_size)
    scale_dtype = _tile_scale_dtype(scale_format, block_size, shape[-1])
    tiles = row_tiles * column_tiles
    return BlockInt8Bytes(tiles * block_size**2, tiles * scale_dtype.itemsize, math.prod(shape) * 2)


def _decode_scales(scales: torch.Tensor) -> torch.Tensor:
    if scales.dtype == torch.uint8:
        exponent = scales.to(torch.int32) - 127
        decoded = torch.ldexp(torch.ones_like(scales, dtype=torch.float32), exponent)
        return decoded.masked_fill(scales == 0, 0).masked_fill(scales == 255, torch.nan)
    return scales.float()


def _encode_scales(absmax: torch.Tensor, scale_dtype: torch.dtype) -> torch.Tensor:
    raw_scale = absmax / _INT8_MAX
    if scale_dtype == torch.uint8:
        mantissa, exponent = torch.frexp(raw_scale)
        ceil_exponent = exponent - (mantissa == 0.5).to(exponent.dtype)
        return (ceil_exponent.clamp(-126, 127) + 127).masked_fill(absmax == 0, 0).to(torch.uint8)
    if scale_dtype == torch.float32:
        return raw_scale.clamp_min(_FP32_MIN_SUBNORMAL).masked_fill(absmax == 0, 0)
    scales = raw_scale.to(scale_dtype)
    if torch.isinf(scales).any():
        raise ValueError("Block scale exceeds the finite FP16 range")
    return scales


def quantize_block_int8_2d(
    tensor: torch.Tensor, *, scale_format: str = "fp32", block_size: int = 32,
    stochastic_rounding: bool = False, generator: torch.Generator | None = None,
) -> BlockInt8Tensor:
    """Flatten and pad both matrix axes, then round using the stored scales."""
    if tensor.layout != torch.strided or not tensor.is_floating_point():
        raise ValueError("Expected a dense floating-point tensor")
    shape = tuple(tensor.shape)
    row_tiles, column_tiles = _tile_grid(shape, block_size)
    rows, columns = _matrix_shape(shape)
    scale_dtype = _tile_scale_dtype(scale_format, block_size, columns, stochastic_rounding)
    matrix = tensor.detach().float().reshape(rows, columns)
    if not torch.isfinite(matrix).all():
        raise ValueError("Tensor must be finite in float32")
    padded_shape = (row_tiles * block_size, column_tiles * block_size)
    if matrix.shape != padded_shape:
        padded = matrix.new_zeros(padded_shape)
        padded[:rows, :columns] = matrix
        matrix = padded
    tiles = matrix.reshape(row_tiles, block_size, column_tiles, block_size).transpose(1, 2)
    maxima = tiles.abs().amax(dim=(-2, -1))
    if scale_format == _K128:
        maxima = maxima.reshape(row_tiles, column_tiles // 4, 4).amax(-1).repeat_interleave(4, dim=1)
    scales = _encode_scales(maxima, scale_dtype)
    decoded = _decode_scales(scales)[..., None, None]
    scaled = tiles / decoded.masked_fill(decoded == 0, 1)
    if stochastic_rounding:
        noise = torch.rand(scaled.shape, dtype=torch.float32, device=scaled.device, generator=generator)
        rounded = torch.floor(scaled + noise)
    else:
        rounded = scaled.round()
    codes = rounded.clamp(-_INT8_MAX, _INT8_MAX)
    codes = codes.masked_fill(decoded == 0, 0).to(torch.int8).contiguous()
    return BlockInt8Tensor(shape, codes, scales)


def dequantize_block_int8_2d(
    packed: BlockInt8Tensor, *, dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Decode a packed tensor and restore its exact unpadded shape."""
    rows, columns = _matrix_shape(packed.shape)
    row_tiles, column_tiles = packed.scales.shape
    size = packed.block_size
    compute_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    tiles = packed.codes.to(compute_dtype) * _decode_scales(packed.scales)[..., None, None]
    matrix = tiles.transpose(1, 2).reshape(row_tiles * size, column_tiles * size)
    return matrix[:rows, :columns].reshape(packed.shape).to(dtype)


def _matrix_view(packed: BlockInt8Tensor, transpose: bool) -> tuple[torch.Tensor, torch.Tensor]:
    scales = _decode_scales(packed.scales).to(torch.float64)
    if transpose:
        return packed.codes.permute(1, 0, 3, 2), scales.T
    return packed.codes, scales


def block_int8_matmul(
    left: BlockInt8Tensor,
    right: BlockInt8Tensor,
    *,
    transpose_left: bool = False,
    transpose_right: bool = False,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Multiply packed matrices, scaling each integer dot tile before summation.

    Transposes operate on the flattened matrices. Untransposed left operands
    preserve their original leading dimensions in the result.
    """
    if left.block_size != right.block_size or left.codes.device != right.codes.device:
        raise ValueError("MATMUL operands must have the same block size and device")
    size = left.block_size
    rows, left_inner = _matrix_shape(left.shape)
    right_inner, columns = _matrix_shape(right.shape)
    if transpose_left:
        rows, left_inner = left_inner, rows
    if transpose_right:
        right_inner, columns = columns, right_inner
    if left_inner != right_inner:
        raise ValueError(f"MATMUL inner dimensions differ: {left_inner} and {right_inner}")
    left_codes, left_scales = _matrix_view(left, transpose_left)
    right_codes, right_scales = _matrix_view(right, transpose_right)
    row_tiles, inner_tiles = left_scales.shape
    column_tiles = right_scales.shape[1]
    dot_dtype = torch.float64
    if left_codes.device.type == "cpu" and size * _INT8_MAX**2 <= torch.iinfo(torch.int32).max:
        dot_dtype = torch.int32
    accum = left_scales.new_zeros((row_tiles, column_tiles, size, size))
    for inner_tile in range(inner_tiles):
        left_tile = left_codes[:, inner_tile].to(dot_dtype)
        right_tile = right_codes[inner_tile].to(dot_dtype)
        product = left_tile[:, None] @ right_tile[None, :]
        scale_product = left_scales[:, inner_tile, None] * right_scales[inner_tile, None, :]
        accum.add_(product * scale_product[..., None, None])
    matrix = accum.transpose(1, 2).reshape(row_tiles * size, column_tiles * size)[:rows, :columns]
    out_shape = (rows, columns) if transpose_left else (*left.shape[:-1], columns)
    return matrix.reshape(out_shape).to(dtype)
