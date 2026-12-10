"""Reference codecs for rate–distortion scoring, not runtime weight formats."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.nn.functional import pad

from ._hybrid_codebooks import HIGGS_CENTERS, NF4_LEVELS
from ._hybrid_spec import HiggsConfig, ceil_div, resolve_higgs_config
from .constants import NF4_BLOCKSIZE


@dataclass(frozen=True)
class CpuQuantizedWeight:
    shape: tuple[int, int]
    codes: torch.Tensor
    scales: torch.Tensor
    quant_format: str
    higgs_config: HiggsConfig | None = None


def _float_matrix(weight: torch.Tensor) -> torch.Tensor:
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or not weight.numel():
        raise ValueError("Expected a non-empty 2D weight tensor")
    if weight.device.type not in ("cpu", "cuda") or weight.layout != torch.strided or not weight.is_floating_point():
        raise ValueError("Expected a dense CPU or CUDA floating-point weight tensor")
    matrix = weight.detach().to(dtype=torch.float32)
    if not torch.isfinite(matrix).all():
        raise ValueError("Weight must be finite in float32")
    return matrix


def quantize_nf4(weight: torch.Tensor) -> CpuQuantizedWeight:
    """Use flattened absmax blocks with two NormalFloat indices per byte."""
    matrix = _float_matrix(weight)
    flat = matrix.reshape(-1)
    tail = (-flat.numel()) % NF4_BLOCKSIZE
    blocks = (pad(flat, (0, tail)) if tail else flat).reshape(-1, NF4_BLOCKSIZE)
    scales = blocks.abs().amax(dim=1, keepdim=True)
    levels = torch.tensor(NF4_LEVELS, dtype=torch.float32, device=matrix.device)
    midpoints = (levels[:-1] + levels[1:]) * 0.5
    normalized = blocks / scales.masked_fill(scales == 0, 1.0)
    indices = torch.bucketize(normalized, midpoints, out_int32=True).to(torch.uint8)
    packed = (indices[:, ::2] << 4) | indices[:, 1::2]
    return CpuQuantizedWeight(tuple(matrix.shape), packed, scales.flatten(), "nf4")


def dequantize_nf4(weight: CpuQuantizedWeight) -> torch.Tensor:
    if weight.quant_format != "nf4":
        raise ValueError("Expected an NF4 weight")
    levels = torch.tensor(NF4_LEVELS, dtype=torch.float32, device=weight.codes.device)
    indices = torch.stack((weight.codes >> 4, weight.codes & 15), dim=-1).flatten(1)
    blocks = levels[indices.to(torch.int32)] * weight.scales[:, None]
    return blocks.flatten()[:math.prod(weight.shape)].reshape(weight.shape)


def _normalized_hadamard(blocks: torch.Tensor) -> torch.Tensor:
    """Apply the orthonormal Sylvester transform along the last dimension."""
    size = blocks.shape[-1]
    stride = 1
    transformed = blocks
    while stride < size:
        pairs = transformed.reshape(-1, size // (2 * stride), 2, stride)
        left, right = pairs.unbind(dim=2)
        transformed = torch.stack((left + right, left - right), dim=2)
        stride *= 2
    return transformed.reshape(blocks.shape) * (1 / math.sqrt(size))


def _higgs_block_codes(blocks: torch.Tensor, grid: torch.Tensor, grid_norm: torch.Tensor):
    absmax = blocks.abs().amax(dim=1, keepdim=True)
    scaled = blocks / absmax.masked_fill(absmax == 0, 1.0)
    rms = scaled.square().mean(dim=1, keepdim=True).sqrt()
    rotated = _normalized_hadamard(scaled) / rms.masked_fill(rms == 0, 1.0)
    pairs = rotated.reshape(-1, 2)
    with torch.autocast(device_type=blocks.device.type, enabled=False):
        similarity = torch.addmm(-grid_norm, pairs, grid.T, alpha=2)
    codes = similarity.argmax(dim=1).reshape(blocks.shape[0], -1).to(torch.uint8)
    return codes, (absmax * rms).flatten()


def quantize_higgs(weight: torch.Tensor, config: HiggsConfig | None = None) -> CpuQuantizedWeight:
    """Zero-pad each row and project pairs of rotated coordinates to the 2D grid."""
    matrix = _float_matrix(weight)
    rows, cols = matrix.shape
    config = resolve_higgs_config("higgs_2d4b", config)
    size = config.block_size
    tail = ceil_div(cols, size) * size - cols
    padded = pad(matrix, (0, tail)) if tail else matrix
    blocks = padded.reshape(-1, size)
    grid = torch.tensor(HIGGS_CENTERS, dtype=torch.float32, device=matrix.device)
    grid_norm = grid.square().sum(dim=1)
    codes = torch.empty((blocks.shape[0], size // 2), dtype=torch.uint8, device=matrix.device)
    scales = torch.empty(blocks.shape[0], dtype=torch.float32, device=matrix.device)
    chunk_elems = 524_288 if matrix.device.type == "cuda" else 65_536
    chunk_size = max(1, chunk_elems // size)
    for start in range(0, blocks.shape[0], chunk_size):
        section = slice(start, start + chunk_size)
        codes[section], scales[section] = _higgs_block_codes(blocks[section], grid, grid_norm)
    return CpuQuantizedWeight((rows, cols), codes, scales, "higgs_2d4b", config)


def dequantize_higgs(weight: CpuQuantizedWeight) -> torch.Tensor:
    """Restore weights in float64 so inverse scaling cannot overflow at FP32 limits."""
    if weight.quant_format != "higgs_2d4b" or weight.higgs_config is None:
        raise ValueError("Expected a HIGGS weight")
    grid = torch.tensor(HIGGS_CENTERS, dtype=torch.float32, device=weight.codes.device)
    blocks = grid[weight.codes.to(torch.int32)].flatten(1)
    restored = _normalized_hadamard(blocks).to(torch.float64) * weight.scales[:, None]
    restored.masked_fill_(weight.scales[:, None] == 0, 0.0)
    rows, cols = weight.shape
    return restored.reshape(rows, -1)[:, :cols]


def quantize_nf4_cpu(weight: torch.Tensor) -> CpuQuantizedWeight:
    if isinstance(weight, torch.Tensor) and weight.device.type != "cpu":
        raise ValueError("Expected a CPU weight tensor")
    return quantize_nf4(weight)


def dequantize_nf4_cpu(weight: CpuQuantizedWeight) -> torch.Tensor:
    if weight.codes.device.type != "cpu":
        raise ValueError("Expected CPU NF4 codes")
    return dequantize_nf4(weight)


def quantize_higgs_cpu(weight: torch.Tensor, config: HiggsConfig | None = None) -> CpuQuantizedWeight:
    if isinstance(weight, torch.Tensor) and weight.device.type != "cpu":
        raise ValueError("Expected a CPU weight tensor")
    return quantize_higgs(weight, config)


def dequantize_higgs_cpu(weight: CpuQuantizedWeight) -> torch.Tensor:
    if weight.codes.device.type != "cpu":
        raise ValueError("Expected CPU HIGGS codes")
    return dequantize_higgs(weight)
