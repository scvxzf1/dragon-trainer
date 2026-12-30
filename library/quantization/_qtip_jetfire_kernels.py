"""One-pass SM80+ packing of rotated, one-sided QTIP weights and activations.

Both operands keep the complete final H64 block. K128 adds a zero H64 block
when necessary, without changing the row stride of the packed QTIP stream.
The logical output shape is (rows, aligned K). Only the row padding is hidden.
Inputs and their FP32 transforms are expected to be finite.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ._hybrid_spec import ceil_div
from ._jetfire_triton_kernels import _scale_tiles
from ._qtip_triton_kernels import _trellis_states
from .jetfire_block_int8 import _K128
from .jetfire_triton import PackedBlockInt8Matrix, _check_float, _scale_dtype, _STOCHASTIC_SEEDS, _UINT64_MASK
from .qtip_trellis import QtipConfig, QtipTrellisTensor
from .qtip_triton import _check_config, _check_qweight, _sign_mask


@triton.jit
def _tile_indices(OUT_K, BLOCK_K: tl.constexpr):
    # Flatten the grid so wide matrices do not hit grid.y's 65535 limit.
    pid = tl.program_id(0).to(tl.int64)
    groups = OUT_K // BLOCK_K
    rows = (pid // groups) * 32 + tl.arange(0, 32)
    cols = (pid % groups) * BLOCK_K + tl.arange(0, BLOCK_K)
    return rows, cols


@triton.jit
def _sr_offsets(rows, cols, OUT_K):
    # Match Jetfire's four 32-column tiles per CTA on contiguous rotated data.
    stride = ((OUT_K.to(tl.uint64) + 127) // 128) * 128
    return rows[:, None].to(tl.uint64) * stride + cols[None, :].to(tl.uint64)


@triton.jit
def _sr_round(scaled, noise):
    # FP32 addition can round an integer plus nearly one to the next integer.
    return tl.minimum(tl.floor(scaled + noise), tl.ceil(scaled))


@triton.jit
def _quantize_and_store(
    values, Q, S, rows, cols, OUT_K, BLOCK_K: tl.constexpr, IS_E8M0: tl.constexpr,
    SR_SEED: tl.uint64 = 0, STOCHASTIC_ROUNDING: tl.constexpr = False,
):
    tiles = values.reshape((1, 32, BLOCK_K // 32, 32))
    # Jetfire uses div_rn for absmax / 127 and FP32 normalization. E8M0
    # multiplies by the exact reciprocal power of two, including subnormals.
    scaled, stored = _scale_tiles(tiles, IS_E8M0, False, BLOCK_K == 128)
    if STOCHASTIC_ROUNDING:
        noise = tl.rand(SR_SEED, _sr_offsets(rows, cols, OUT_K)).reshape(scaled.shape)
        rounded = _sr_round(scaled, noise)
    else:
        # Deterministic torch.round is ties-to-even, including negative halves.
        rounded = libdevice.rint(scaled)
    codes = tl.minimum(tl.maximum(rounded, -127.0), 127.0).to(tl.int8)
    # Every CTA owns complete output tiles, including all zero-padded rows.
    tl.store(Q + rows[:, None] * OUT_K + cols[None, :], codes.reshape((32, BLOCK_K)))
    start = tl.program_id(0).to(tl.int64) * (BLOCK_K // 32)
    tl.store(S + start + tl.arange(0, BLOCK_K // 32), stored.reshape((BLOCK_K // 32,)))


@triton.jit
def _codewords_1mad_rn(states):
    # Same wrapping uint32 hash as _codewords_1mad. Match qtip_trellis'
    # FP32 division exactly: multiplying a pre-rounded reciprocal can cost
    # one ULP, observable in both FP32 scales and INT8 rounding at ties.
    unsigned = states.to(tl.uint32)
    hashed = unsigned * tl.full(unsigned.shape, 34038481, tl.uint32) + tl.full(unsigned.shape, 76625530, tl.uint32)
    total = (
        (hashed & 255).to(tl.int32) + ((hashed >> 8) & 255).to(tl.int32)
        + ((hashed >> 16) & 255).to(tl.int32) + (hashed >> 24).to(tl.int32)
    )
    return tl.div_rn((total - 510).to(tl.float32), 147.800537109375)


@triton.jit
def _qtip_1mad_dequant_block_int8_kernel(
    P, RMS, Q, S, N, PADDED_K, OUT_K,
    PACKED_BYTES: tl.constexpr, BITS: tl.constexpr, L: tl.constexpr, SEQ_LEN: tl.constexpr,
    BLOCK_K: tl.constexpr, IS_E8M0: tl.constexpr,
):
    tl.static_assert(BLOCK_K == 32 or (BLOCK_K == 128 and IS_E8M0))
    rows, cols = _tile_indices(OUT_K, BLOCK_K)
    indices = rows[:, None] * PADDED_K + cols[None, :]
    valid = (rows[:, None] < N) & (cols[None, :] < PADDED_K)
    # Absolute positions preserve trellis history across row and CTA boundaries.
    states = _trellis_states(P, indices, valid, PACKED_BYTES, BITS, L, SEQ_LEN)
    rms = tl.load(RMS + (indices >> 6), valid, other=0.0)
    values = _codewords_1mad_rn(states) * rms
    _quantize_and_store(values, Q, S, rows, cols, OUT_K, BLOCK_K, IS_E8M0)


@triton.jit(do_not_specialize=["SR_SEED"])
def _qtip_wht64_quantize_block_int8_kernel(
    X, Q, S, M, K, STRIDE_M, STRIDE_K, OUT_K, SR_SEED: tl.uint64,
    SIGN_MASK: tl.constexpr, BLOCK_K: tl.constexpr, IS_E8M0: tl.constexpr,
    STOCHASTIC_ROUNDING: tl.constexpr = False,
):
    tl.static_assert(BLOCK_K == 64 or (BLOCK_K == 128 and IS_E8M0))
    rows, cols = _tile_indices(OUT_K, BLOCK_K)
    # Mask BEFORE the butterfly. An incomplete input block generally has
    # nonzero rotated coefficients beyond K.
    values = tl.load(
        X + rows[:, None] * STRIDE_M + cols[None, :] * STRIDE_K,
        (rows[:, None] < M) & (cols[None, :] < K), other=0,
    ).to(tl.float32)
    lanes = tl.arange(0, BLOCK_K)
    negative = ((tl.full((), SIGN_MASK, tl.uint64) >> (lanes & 63).to(tl.uint64)) & 1) != 0
    values = tl.where(negative[None, :], -values, values)
    # XOR only the low six bits, keeping the two K128 butterflies independent.
    for stage in tl.static_range(6):
        stride = 1 << stage
        partners = tl.broadcast_to((lanes ^ stride)[None, :], (32, BLOCK_K))
        other = tl.gather(values, partners, axis=1)
        values = tl.where((lanes[None, :] & stride) != 0, other - values, values + other)
    _quantize_and_store(
        values * 0.125, Q, S, rows, cols, OUT_K, BLOCK_K, IS_E8M0, SR_SEED, STOCHASTIC_ROUNDING,
    )


def _geometry(rows: int, k: int, scale_format: str, *, wht: bool) -> tuple[int, int, tuple[int]]:
    if scale_format not in ("e8m0", "fp32", _K128):
        raise ValueError("scale_format must be e8m0, fp32 or e8m0_k128")
    alignment = 128 if scale_format == _K128 else 64
    out_k = ceil_div(k, alignment) * alignment
    block_k = 128 if scale_format == _K128 else (64 if wht else 32)
    programs = ceil_div(rows, 32) * (out_k // block_k)
    if programs >= 2**31:
        raise ValueError("QTIP Block INT8 grid exceeds the grid.x limit")
    return out_k, block_k, (programs,)


def _check_weight(weight: QtipTrellisTensor) -> None:
    if not isinstance(weight, QtipTrellisTensor) or not isinstance(weight.shape, tuple) or len(weight.shape) != 2:
        raise ValueError("Expected a QtipTrellisTensor with shape (N, K)")
    for buf in (weight.packed_codes, weight.scales):
        if not isinstance(buf, torch.Tensor) or buf.layout != torch.strided or buf.is_neg():
            raise ValueError("Expected dense packed_codes and scales without lazy negation")
    _check_qweight(weight)


def _check_activation(x: torch.Tensor, sign_mask: int | QtipConfig) -> int:
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] == 0:
        raise ValueError("Expected an [M, K] activation with K > 0")
    _check_float(x, "x")
    if x.is_neg() or any(s <= 0 for s in x.stride()):
        raise ValueError("Expected positive activation strides without lazy negation")
    if isinstance(sign_mask, QtipConfig):
        _check_config(sign_mask)
        return _sign_mask(sign_mask)
    if type(sign_mask) is not int or not 0 <= sign_mask < 2**64:
        raise ValueError("sign_mask must be an unsigned 64-bit integer or a QtipConfig")
    return sign_mask


def _check_rounding(stochastic_rounding: bool, sr_seed: int) -> None:
    if type(stochastic_rounding) is not bool:
        raise ValueError("stochastic_rounding must be a bool")
    if type(sr_seed) is not int or not 0 <= sr_seed < 2**64:
        raise ValueError("sr_seed must be an unsigned 64-bit integer")


def _next_sr_seed() -> int:
    return next(_STOCHASTIC_SEEDS) & _UINT64_MASK


def _cuda_output(rows: int, out_k: int, scale_format: str, device: torch.device) -> PackedBlockInt8Matrix:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("QTIP Block INT8 kernels require CUDA tensors on SM80+")
    if torch.cuda.get_device_capability(device)[0] < 8:
        raise ValueError("QTIP Block INT8 kernels require SM80+")
    row_tiles = ceil_div(rows, 32)
    codes = torch.empty((row_tiles * 32, out_k), dtype=torch.int8, device=device)
    scales = torch.empty((row_tiles, out_k // 32), dtype=_scale_dtype(scale_format), device=device)
    # As in jetfire_triton, avoid a separate K128 equality kernel and host sync.
    return PackedBlockInt8Matrix._from_trusted((rows, out_k), codes, scales, scale_format)


def launch_qtip_dequant_block_int8(
    qweight: QtipTrellisTensor, *, scale_format: str = "e8m0",
) -> PackedBlockInt8Matrix:
    """Decode a packed 1MAD stream directly to rotated Jetfire weight tiles."""
    _check_weight(qweight)
    n, k = qweight.shape
    out_k, block_k, grid = _geometry(n, k, scale_format, wht=False)
    packed, config = qweight.packed_codes, qweight.config
    result = _cuda_output(n, out_k, scale_format, packed.device)
    with torch.cuda.device(packed.device):
        _qtip_1mad_dequant_block_int8_kernel[grid](
            packed, qweight.scales, result.codes, result.scales, n, ceil_div(k, 64) * 64, out_k,
            PACKED_BYTES=packed.numel(), BITS=config.bits, L=config.L, SEQ_LEN=config.seq_len,
            BLOCK_K=block_k, IS_E8M0=scale_format != "fp32", num_warps=4,
        )
    return result


def launch_qtip_wht64_quantize_block_int8(
    x: torch.Tensor, sign_mask: int | QtipConfig, *, scale_format: str = "e8m0",
    stochastic_rounding: bool = False, sr_seed: int | None = None,
) -> PackedBlockInt8Matrix:
    """Pack signed H64 activations in one pass, drawing a fresh seed for unseeded SR."""
    seed = 0 if sr_seed is None else sr_seed
    _check_rounding(stochastic_rounding, seed)
    mask = _check_activation(x, sign_mask)
    m, k = x.shape
    out_k, block_k, grid = _geometry(m, k, scale_format, wht=True)
    result = _cuda_output(m, out_k, scale_format, x.device)
    if m:
        if stochastic_rounding and sr_seed is None:
            seed = _next_sr_seed()
        with torch.cuda.device(x.device):
            _qtip_wht64_quantize_block_int8_kernel[grid](
                x, result.codes, result.scales, m, k, x.stride(0), x.stride(1), out_k, seed,
                SIGN_MASK=mask, BLOCK_K=block_k, IS_E8M0=scale_format != "fp32",
                STOCHASTIC_ROUNDING=stochastic_rounding, num_warps=4,
                # Round the noise multiply before addition and preserve subnormals at floor.
                enable_fp_fusion=not stochastic_rounding, enable_reflect_ftz=not stochastic_rounding,
            )
    return result


def _cpu_encode_scales(absmax: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Mirror _scale_tiles on nonnegative FP32 maxima, independently of frexp."""
    bits = (absmax / 127.0).view(torch.int32)
    if dtype == torch.float32:
        return bits.clamp_min(1).view(torch.float32).masked_fill(absmax == 0, 0)
    # A normal power of two has a zero fraction. Positive subnormals clamp
    # to exponent 1. If /127 rounded a nonzero maximum to zero, frexp(0)
    # gives exponent 0 (byte 127). Only an actual zero maximum stores 0.
    exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).int()
    encoded = exponent.clamp(1, 254).masked_fill(bits == 0, 127)
    return encoded.masked_fill(absmax == 0, 0).to(torch.uint8)


def _cpu_philox_uniform(offsets: torch.Tensor, seed: int) -> torch.Tensor:
    """Mirror tl.rand's Philox4x32-10 and uint_to_uniform_float for int64 offsets."""
    mask = 0xFFFFFFFF
    c0, c1 = offsets & mask, (offsets >> 32) & mask
    c2 = c3 = torch.zeros_like(c0)
    k0, k1 = seed & mask, seed >> 32
    for _ in range(10):
        # Wrapped int64 products retain all 64 bits. Mask after the signed
        # shift to recover the same high word as Triton's unsigned umulhi.
        a, b = c0 * 0xD2511F53, c2 * 0xCD9E8D57
        c0, c1 = ((b >> 32) & mask) ^ c1 ^ k0, b & mask
        c2, c3 = ((a >> 32) & mask) ^ c3 ^ k1, a & mask
        k0 = (k0 + 0x9E3779B9) & mask
        k1 = (k1 + 0xBB67AE85) & mask
    return _cpu_uint_to_uniform_float(c0)


def _cpu_uint_to_uniform_float(word: torch.Tensor) -> torch.Tensor:
    # Triton 3.7 folds the sign bit, then scales by the FP32 predecessor of 2**-31.
    folded = torch.where(word < 0x80000000, word, 0xFFFFFFFF - word)
    return folded.float() * 4.6566127342e-10


def _cpu_sr_round(scaled: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    return torch.minimum((scaled + noise).floor(), scaled.ceil())


def _cpu_pack(
    values: torch.Tensor, rows: int, scale_format: str, *, stochastic_rounding: bool = False, sr_seed: int = 0,
) -> PackedBlockInt8Matrix:
    if not torch.isfinite(values).all():
        raise ValueError("Expected finite FP32 values after the QTIP transform")
    width = values.shape[1]
    tiles = values.reshape(ceil_div(rows, 32), 32, width // 32, 32)
    abs_bits = tiles.view(torch.int32) & 0x7FFFFFFF
    maxima = abs_bits.amax(dim=(1, 3))
    if scale_format == _K128:
        maxima = maxima.reshape(-1, width // 128, 4).amax(2).repeat_interleave(4, dim=1)
    scales = _cpu_encode_scales(maxima.view(torch.float32), _scale_dtype(scale_format))
    if scale_format == "fp32":
        scaled = tiles / scales.masked_fill(scales == 0, 1)[:, None, :, None]
    else:
        encoded = scales.int().masked_fill(scales == 0, 127)
        inv_bits = ((254 - encoded) << 23).masked_fill(encoded == 254, 0x00400000)
        scaled = tiles * inv_bits.view(torch.float32)[:, None, :, None]
    if stochastic_rounding:
        stride = ceil_div(width, 128) * 128
        offsets = torch.arange(values.shape[0] * stride, device="cpu", dtype=torch.int64).reshape(-1, stride)
        noise = _cpu_philox_uniform(offsets[:, :width], sr_seed).reshape_as(scaled)
        rounded = _cpu_sr_round(scaled, noise)
    else:
        rounded = scaled.round()
    codes = rounded.clamp(-127, 127).to(torch.int8).reshape(values.shape)
    return PackedBlockInt8Matrix((rows, width), codes, scales, scale_format)


def _cpu_bit_address(indices: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = indices.to(torch.int64) * bits
    return offsets >> 3, (offsets & 7).int()


def _cpu_transition(packed: torch.Tensor, indices: torch.Tensor, bits: int) -> torch.Tensor:
    byte, shift = _cpu_bit_address(indices, bits)
    word = packed[byte].int()
    if bits == 3:
        high = byte + 1
        word |= packed[high.clamp_max(packed.numel() - 1)].int().masked_fill(high >= packed.numel(), 0) << 8
    return (word >> shift) & ((1 << bits) - 1)


def _cpu_weight_values(qweight: QtipTrellisTensor, out_k: int) -> torch.Tensor:
    n, k = qweight.shape
    padded_k = ceil_div(k, 64) * 64
    rows = torch.arange(ceil_div(n, 32) * 32, device="cpu", dtype=torch.int64)[:, None]
    cols = torch.arange(out_k, device="cpu", dtype=torch.int64)[None, :]
    valid = (rows < n) & (cols < padded_k)
    indices = (rows * padded_k + cols).masked_fill(~valid, 0)
    packed, config = qweight.packed_codes, qweight.config
    bits = config.bits
    position = indices % config.seq_len
    states = _cpu_transition(packed, indices, bits)
    for lag in range(1, (config.L - 1) // bits + 1):
        previous = _cpu_transition(packed, (indices - lag).clamp_min(0), bits)
        states |= previous.masked_fill(position < lag, 0) << (lag * bits)
    states &= (1 << config.L) - 1
    hashed = (states.long() * 34038481 + 76625530) & 0xFFFFFFFF
    total = (hashed & 255) + ((hashed >> 8) & 255) + ((hashed >> 16) & 255) + (hashed >> 24)
    rms = qweight.scales[indices >> 6].masked_fill(~valid, 0)
    return ((total - 510).float() / 147.800537109375) * rms


@torch.no_grad()
def cpu_dequant_qtip_block_int8(
    qweight: QtipTrellisTensor, *, scale_format: str = "e8m0",
) -> PackedBlockInt8Matrix:
    """CPU arithmetic mirror of the rotated weight kernel, including tail masks."""
    _check_weight(qweight)
    if qweight.packed_codes.device.type != "cpu":
        raise ValueError("Expected a CPU QTIP payload")
    n, k = qweight.shape
    out_k, _, _ = _geometry(n, k, scale_format, wht=False)
    return _cpu_pack(_cpu_weight_values(qweight, out_k), n, scale_format)


def _cpu_wht64_values(x: torch.Tensor, mask: int, out_k: int) -> torch.Tensor:
    m, k = x.shape
    values = torch.zeros((ceil_div(m, 32) * 32, out_k), dtype=torch.float32, device="cpu")
    values[:m, :k] = x
    blocks = values.reshape(-1, 64)
    lanes = torch.arange(64, device="cpu")
    negative = torch.tensor([bool(mask & (1 << i)) for i in range(64)], device="cpu")
    blocks = torch.where(negative, -blocks, blocks)
    for stage in range(6):
        stride = 1 << stage
        other = blocks.index_select(1, lanes ^ stride)
        blocks = torch.where((lanes & stride) != 0, other - blocks, blocks + other)
    return blocks.reshape_as(values) * 0.125


@torch.no_grad()
def cpu_wht64_quantize_block_int8(
    x: torch.Tensor, sign_mask: int | QtipConfig, *, scale_format: str = "e8m0",
    stochastic_rounding: bool = False, sr_seed: int = 0,
) -> PackedBlockInt8Matrix:
    """Mirror the six FP32 butterfly stages and optional SR with a reproducible seed."""
    _check_rounding(stochastic_rounding, sr_seed)
    mask = _check_activation(x, sign_mask)
    if x.device.type != "cpu":
        raise ValueError("Expected a CPU activation")
    m, k = x.shape
    out_k, _, _ = _geometry(m, k, scale_format, wht=True)
    return _cpu_pack(
        _cpu_wht64_values(x, mask, out_k), m, scale_format,
        stochastic_rounding=stochastic_rounding, sr_seed=sr_seed,
    )
