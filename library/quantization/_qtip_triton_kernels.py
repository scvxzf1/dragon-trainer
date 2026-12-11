"""CUDA kernels for one-sided QTIP 1MAD in the rotated weight domain."""

import triton
import triton.language as tl


@triton.jit
def _qtip_wht64_kernel(
    X, Y, M, STRIDE_M, STRIDE_K, IN_COLS: tl.constexpr, OUT_COLS: tl.constexpr,
    BLOCKS_PER_ROW: tl.constexpr, SIGN_MASK: tl.constexpr, INVERSE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    blocks = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    rows = blocks // BLOCKS_PER_ROW
    lanes = tl.arange(0, 64)
    cols = (blocks % BLOCKS_PER_ROW)[:, None] * 64 + lanes[None, :]
    values = tl.load(
        X + rows[:, None].to(tl.int64) * STRIDE_M + cols * STRIDE_K,
        (rows[:, None] < M) & (cols < IN_COLS), other=0,
    ).to(tl.float32)
    negative = ((tl.full((), SIGN_MASK, tl.uint64) >> lanes.to(tl.uint64)) & 1) != 0
    if not INVERSE:
        values = tl.where(negative[None, :], -values, values)
    for stage in tl.static_range(6):
        stride = 1 << stage
        partners = tl.broadcast_to((lanes ^ stride)[None, :], (BLOCK_ROWS, 64))
        other = tl.gather(values, partners, axis=1)
        values = tl.where((lanes[None, :] & stride) != 0, other - values, values + other)
    values *= 0.125
    if INVERSE:
        values = tl.where(negative[None, :], -values, values)
    tl.store(
        Y + rows[:, None].to(tl.int64) * OUT_COLS + cols, values,
        (rows[:, None] < M) & (cols < OUT_COLS),
    )


@triton.jit
def _read_transition(P, indices, valid, PACKED_BYTES: tl.constexpr, BITS: tl.constexpr):
    offset = indices * BITS
    byte = offset >> 3
    word = tl.load(P + byte, valid & (byte < PACKED_BYTES), other=0).to(tl.uint32)
    if BITS == 3:
        high = tl.load(P + byte + 1, valid & (byte + 1 < PACKED_BYTES), other=0).to(tl.uint32)
        word |= high << 8
    return (word >> (offset & 7).to(tl.uint32)) & ((1 << BITS) - 1)


@triton.jit
def _trellis_states(P, indices, valid, PACKED_BYTES: tl.constexpr, BITS: tl.constexpr,
                    L: tl.constexpr, SEQ_LEN: tl.constexpr):
    states = _read_transition(P, indices, valid, PACKED_BYTES, BITS)
    position = indices & (SEQ_LEN - 1) if (SEQ_LEN & (SEQ_LEN - 1)) == 0 else indices % SEQ_LEN
    for lag in tl.static_range(1, (L - 1) // BITS + 1):
        previous = _read_transition(
            P, indices - lag, valid & (position >= lag) & (indices >= lag), PACKED_BYTES, BITS,
        )
        states |= previous << (lag * BITS)
    return states & ((1 << L) - 1)


@triton.jit
def _codewords_1mad(states):
    unsigned = states.to(tl.uint32)
    hashed = unsigned * tl.full(unsigned.shape, 34038481, tl.uint32) + tl.full(unsigned.shape, 76625530, tl.uint32)
    byte_sum = (
        (hashed & 255).to(tl.int32) + ((hashed >> 8) & 255).to(tl.int32)
        + ((hashed >> 16) & 255).to(tl.int32) + (hashed >> 24).to(tl.int32)
    )
    return (byte_sum - 510).to(tl.float32) * (1.0 / 147.800537109375)


@triton.jit
def _qtip_1mad_dequant_rotated_kernel(
    P, S, OUT, TOTAL_ELEMS: tl.constexpr, PACKED_BYTES: tl.constexpr,
    BITS: tl.constexpr, L: tl.constexpr, SEQ_LEN: tl.constexpr, BLOCK_ELEMS: tl.constexpr = 512,
):
    """Coalesced single-pass decode into rotated domain [rows, padded_cols] without Hadamard."""
    offsets = tl.program_id(0) * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
    if TOTAL_ELEMS * BITS >= 2**31:
        offsets = offsets.to(tl.int64)
    valid = offsets < TOTAL_ELEMS
    states = _trellis_states(P, offsets, valid, PACKED_BYTES, BITS, L, SEQ_LEN)
    scales = tl.load(S + (offsets >> 6), valid, other=0.0)
    values = _codewords_1mad(states) * scales
    tl.store(OUT + offsets, values, valid)
