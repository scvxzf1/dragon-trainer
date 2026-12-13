"""QTIP-inspired Euclidean trellis coding for frozen matrix weights."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn.functional import pad

from ._hybrid_spec import ceil_div
from ._qtip_bitshift import gaussian_codewords, pack_kbit_codes, states_from_packed
from ._qtip_bitshift import unpack_kbit_codes as unpack_kbit_codes
from .hybrid_codecs import _float_matrix, _normalized_hadamard

_FP32_MAX = torch.finfo(torch.float32).max


@dataclass(frozen=True)
class QtipConfig:
    """Each step emits V scalars and consumes K = bits * V bits.

    The shift register retains L - K bits between steps. The default V=1
    preserves memory at every supported rate with L=8. K=L gives a memoryless VQ.
    seq_len counts trellis steps; each sequence starts at state zero.
    """

    bits: int = 4
    L: int = 8
    V: int = 1
    decoder_mode: str = "1mad"
    hadamard_block_size: int = 64
    seq_len: int = 256
    seed: int = 0
    two_sided: bool = False

    def __post_init__(self) -> None:
        if type(self.bits) is not int or self.bits not in (2, 3, 4):
            raise ValueError("bits must be 2, 3 or 4")
        if type(self.V) is not int or self.V not in (1, 2):
            raise ValueError("V must be 1 or 2")
        if type(self.L) is not int or not self.K <= self.L <= 12:
            raise ValueError("L must satisfy bits * V <= L <= 12")
        if self.decoder_mode not in ("1mad", "3inst"):
            raise ValueError("decoder_mode must be 1mad or 3inst")
        block = self.hadamard_block_size
        if type(block) is not int or block < 1 or block & (block - 1):
            raise ValueError("hadamard_block_size must be a positive power of two")
        if type(self.seq_len) is not int or self.seq_len < 1:
            raise ValueError("seq_len must be a positive integer")

    @property
    def K(self) -> int:
        return self.bits * self.V


@dataclass(frozen=True)
class QtipTrellisTensor:
    shape: tuple[int, int]
    packed_codes: torch.Tensor
    scales: torch.Tensor
    config: QtipConfig


def decode_qtip_states(states: torch.Tensor, config: QtipConfig) -> torch.Tensor:
    """Decode integer states to FP32 codewords of shape (*states.shape, V), without a LUT."""
    mask = (1 << config.L) - 1
    return gaussian_codewords(states & mask, config.decoder_mode, config.V)


def _traceback(path: torch.Tensor, cost: torch.Tensor, K: int, L: int) -> torch.Tensor:
    state = cost.argmin(dim=-1)
    codes = torch.empty(path.shape[:2], device=path.device, dtype=torch.uint8)
    batches = torch.arange(state.numel(), device=path.device)
    for step in range(path.shape[0] - 1, -1, -1):
        codes[step] = state & ((1 << K) - 1)
        overlap = state >> K
        state = (path[step, batches, overlap].long() << (L - K)) | overlap
    return codes.T.contiguous()


def _encode_batch(
    targets: torch.Tensor,
    codewords: torch.Tensor,
    K: int,
    L: int,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Min-reduce predecessor costs once per shared overlap, then add the emission cost."""
    batch, steps, _ = targets.shape
    branches, overlaps = 1 << K, 1 << (L - K)
    targets = targets.transpose(0, 1).contiguous()
    step_weights = weights.transpose(0, 1).contiguous() if weights is not None else None
    cost = targets.new_full((batch, 1 << L), torch.inf)
    cost[:, 0] = 0
    path = torch.empty((steps, batch, overlaps), device=targets.device, dtype=torch.uint8)
    first_lane = codewords[:, 0]
    for step, sample in enumerate(targets):
        best, predecessor = cost.reshape(batch, branches, overlaps).min(dim=1)
        error = (sample[:, :1] - first_lane).square()
        if step_weights is not None:
            error = error * step_weights[step, :, :1]
        if codewords.shape[1] == 2:
            second = (sample[:, 1:] - codewords[:, 1]).square()
            if step_weights is not None:
                second = second * step_weights[step, :, 1:]
            error = error + second
        cost = (error.reshape(batch, overlaps, branches) + best[:, :, None]).flatten(1)
        path[step] = predecessor
    return _traceback(path, cost, K, L)


def _normalize_viterbi_weights(weights: torch.Tensor, rotated: torch.Tensor) -> torch.Tensor:
    if not isinstance(weights, torch.Tensor) or not weights.is_floating_point():
        raise ValueError("weights must be a floating-point tensor")
    if weights.device != rotated.device:
        raise ValueError("weights and rotated targets must share a device")
    if weights.ndim == 1 and weights.shape[0] == rotated.shape[1]:
        view = weights.reshape(1, rotated.shape[1], 1)
    elif weights.ndim == 2 and weights.shape == rotated.shape[:2]:
        view = weights.unsqueeze(-1)
    elif weights.ndim == 2 and weights.shape == rotated.shape[1:]:
        view = weights.unsqueeze(0)
    elif weights.ndim == 3 and weights.shape[:2] == rotated.shape[:2] and weights.shape[2] in (1, rotated.shape[2]):
        view = weights
    else:
        raise ValueError(f"Incompatible weights shape {tuple(weights.shape)} for rotated shape {tuple(rotated.shape)}")
    expanded = view.to(torch.float32).expand_as(rotated)
    if not torch.isfinite(expanded).all() or (expanded < 0).any():
        raise ValueError("weights must be finite and nonnegative")
    return expanded


@torch.no_grad()
def viterbi_encode_trellis(
    rotated: torch.Tensor, config: QtipConfig, *, weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return K-bit transitions for the minimum weighted squared-error path of each sequence.

    Input is [batch, steps, V]. For V=1, [batch, steps] and [steps] are shorthands.
    For V=2, [steps, V] is one sequence. Optional nonnegative weights share [batch, steps]
    or [batch, steps, V]. The returned shape is [batch, steps].
    """
    if rotated.ndim == 1 and config.V == 1:
        rotated = rotated.reshape(1, -1, 1)
    if rotated.ndim == 2:
        rotated = rotated.unsqueeze(-1) if config.V == 1 else rotated.unsqueeze(0)
    if rotated.ndim != 3 or rotated.shape[-1] != config.V or not rotated.numel():
        raise ValueError("Expected nonempty targets with shape [batch, steps, V]")
    states = torch.arange(1 << config.L, device=rotated.device, dtype=torch.int32)
    codewords = decode_qtip_states(states, config)
    if rotated.device.type == "cuda":
        cost_budget = 16_777_216
        path_budget = 268_435_456 // (rotated.shape[1] << (config.L - config.K))
    else:
        cost_budget = 262_144
        path_budget = 8_388_608 // (rotated.shape[1] << (config.L - config.K))
    batch_size = max(1, min(cost_budget >> config.L, path_budget))
    chunks = rotated.to(torch.float32).split(batch_size)
    if weights is None:
        return torch.cat([_encode_batch(chunk, codewords, config.K, config.L) for chunk in chunks])
    weight_chunks = _normalize_viterbi_weights(weights, rotated).split(batch_size)
    return torch.cat([
        _encode_batch(chunk, codewords, config.K, config.L, w_chunk)
        for chunk, w_chunk in zip(chunks, weight_chunks, strict=True)
    ])


def _hadamard_signs(config: QtipConfig, device: torch.device, *, row_axis: bool = False) -> torch.Tensor:
    seed = config.seed ^ 0x9E37 if row_axis else config.seed
    generator = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.randint(0, 2, (config.hadamard_block_size,), generator=generator, device="cpu")
    return signs.to(device=device, dtype=torch.float32).mul_(2).sub_(1)


def _rotate_blocks(blocks: torch.Tensor, signs: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    return _normalized_hadamard(blocks) * signs if inverse else _normalized_hadamard(blocks * signs)


def _rotate_rows(matrix: torch.Tensor, config: QtipConfig, *, inverse: bool = False) -> torch.Tensor:
    signs = _hadamard_signs(config, matrix.device, row_axis=True)
    blocks = matrix.T.reshape(-1, signs.numel())
    return _rotate_blocks(blocks, signs, inverse=inverse).reshape(matrix.T.shape).T


def _padded_rows(rows: int, config: QtipConfig) -> int:
    size = config.hadamard_block_size
    return ceil_div(rows, size) * size if config.two_sided else rows


def _padded_cols(cols: int, config: QtipConfig) -> int:
    group = max(config.hadamard_block_size, config.V)
    return ceil_div(cols, group) * group


def _normalized_blocks(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    absmax = blocks.abs().amax(dim=1, keepdim=True)
    scaled = blocks / absmax.masked_fill(absmax == 0, 1)
    rms = scaled.square().mean(dim=1, keepdim=True).sqrt()
    return scaled / rms.masked_fill(rms == 0, 1), (absmax * rms).flatten()


def encode_rotated_stream(
    rotated: torch.Tensor,
    config: QtipConfig,
    *,
    weights: torch.Tensor | None = None,
    pack: bool = True,
) -> torch.Tensor:
    """Encode rotated targets along fixed-start sequences of length ``config.seq_len``."""
    vectors = rotated.reshape(-1, config.V)
    weight_vecs = weights.reshape(-1, config.V) if weights is not None else None
    tail = vectors.shape[0] % config.seq_len
    full_steps = vectors.shape[0] - tail
    chunks = []
    if full_steps:
        sequences = vectors[:full_steps].reshape(-1, config.seq_len, config.V)
        seq_weights = weight_vecs[:full_steps].reshape(-1, config.seq_len, config.V) if weight_vecs is not None else None
        chunks.append(viterbi_encode_trellis(sequences, config, weights=seq_weights).flatten())
    if tail:
        tail_weights = weight_vecs[full_steps:].unsqueeze(0) if weight_vecs is not None else None
        chunks.append(viterbi_encode_trellis(vectors[full_steps:].unsqueeze(0), config, weights=tail_weights).flatten())
    symbols = torch.cat(chunks)
    return pack_kbit_codes(symbols, config.K) if pack else symbols


def _encode_stream(rotated: torch.Tensor, config: QtipConfig) -> torch.Tensor:
    return encode_rotated_stream(rotated, config, pack=True)


@torch.no_grad()
def quantize_qtip_trellis(weight: torch.Tensor, config: QtipConfig | None = None) -> QtipTrellisTensor:
    """Rotate row-local Hadamard blocks and pack a stream of fixed-start sequences."""
    config = config if config is not None else QtipConfig()
    matrix = _float_matrix(weight)
    rows, cols = matrix.shape
    pad_cols, pad_rows = _padded_cols(cols, config) - cols, _padded_rows(rows, config) - rows
    padded = pad(matrix, (0, pad_cols, 0, pad_rows)) if pad_cols or pad_rows else matrix
    if config.two_sided:
        padded = _rotate_rows(padded.to(torch.float64), config)
    blocks = padded.reshape(-1, config.hadamard_block_size)
    normalized, scales = _normalized_blocks(blocks)
    scales = scales.to(torch.float32)
    if config.two_sided and not torch.isfinite(scales).all():
        raise ValueError("Two-sided QTIP block RMS exceeds the FP32 scale range")
    rotated = _rotate_blocks(normalized.to(torch.float32), _hadamard_signs(config, matrix.device))
    return QtipTrellisTensor((rows, cols), _encode_stream(rotated, config), scales, config)


def _decode_blocks(
    qweight: QtipTrellisTensor, signs: torch.Tensor, start: int, stop: int,
) -> torch.Tensor:
    config = qweight.config
    size = config.hadamard_block_size
    states = states_from_packed(
        qweight.packed_codes, config.K, config.L, config.seq_len, start * size // config.V,
        ceil_div(stop * size, config.V),
    )
    first = start * size % config.V
    values = decode_qtip_states(states, config).flatten()[first:first + (stop - start) * size]
    blocks = _rotate_blocks(values.reshape(-1, size), signs, inverse=True)
    if config.two_sided:
        blocks = blocks.to(torch.float64)
    return blocks * qweight.scales[start:stop, None]


@torch.no_grad()
def dequantize_qtip_trellis(qweight: QtipTrellisTensor) -> torch.Tensor:
    """Decode packed windows arithmetically and invert the signed Hadamard transform."""
    rows, cols = qweight.shape
    config = qweight.config
    padded_cols = _padded_cols(cols, config)
    padded_rows = _padded_rows(rows, config)
    size = config.hadamard_block_size
    count = padded_rows * padded_cols // size
    device = qweight.packed_codes.device
    signs = _hadamard_signs(config, device)
    dtype = torch.float64 if config.two_sided else torch.float32
    restored = torch.empty(count * size, dtype=dtype, device=device)
    chunk_blocks = max(1, (1_048_576 if device.type == "cuda" else 262_144) // size)
    for start in range(0, count, chunk_blocks):
        stop = min(start + chunk_blocks, count)
        restored[start * size:stop * size] = _decode_blocks(qweight, signs, start, stop).flatten()
    matrix = restored.reshape(padded_rows, padded_cols)
    if config.two_sided:
        matrix = _rotate_rows(matrix, config, inverse=True)
    return matrix[:rows, :cols].clamp_(-_FP32_MAX, _FP32_MAX).to(torch.float32)


def estimate_qtip_bytes(shape: tuple[int, int], config: QtipConfig) -> dict[str, float | int]:
    """Account for row padding, final byte alignment, and FP32 scales."""
    rows, cols = shape
    if any(type(dim) is not int or dim <= 0 for dim in (rows, cols)):
        raise ValueError("Expected two positive integer dimensions")
    padded = _padded_rows(rows, config) * _padded_cols(cols, config)
    code_bytes = ceil_div(padded * config.bits, 8)
    scale_bytes = 4 * padded // config.hadamard_block_size
    total_bytes = code_bytes + scale_bytes
    return {
        "code_bytes": code_bytes,
        "scale_bytes": scale_bytes,
        "total_bytes": total_bytes,
        "effective_bpw": 8 * total_bytes / (rows * cols),
    }
