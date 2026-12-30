"""CUDA kernels for one-sided QTIP 1MAD in the rotated weight domain."""

import triton
import triton.language as tl


@triton.jit
def _wht64_butterfly(values, ROWS: tl.constexpr):
    """6-stage in-register Walsh-Hadamard butterfly on (ROWS, 64) FP32 without tl.gather."""
    a, b = tl.split(tl.reshape(values, (ROWS, 32, 2)))
    v = tl.reshape(tl.join(a + b, a - b), (ROWS, 64))
    a, b = tl.split(tl.permute(tl.reshape(v, (ROWS, 16, 2, 2)), (0, 1, 3, 2)))
    v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (ROWS, 64))
    a, b = tl.split(tl.permute(tl.reshape(v, (ROWS, 8, 2, 4)), (0, 1, 3, 2)))
    v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (ROWS, 64))
    a, b = tl.split(tl.permute(tl.reshape(v, (ROWS, 4, 2, 8)), (0, 1, 3, 2)))
    v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (ROWS, 64))
    a, b = tl.split(tl.permute(tl.reshape(v, (ROWS, 2, 2, 16)), (0, 1, 3, 2)))
    v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (ROWS, 64))
    a, b = tl.split(tl.permute(tl.reshape(v, (ROWS, 2, 32)), (0, 2, 1)))
    return tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (ROWS, 64))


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
    values = _wht64_butterfly(values, BLOCK_ROWS) * 0.125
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
    # The oldest transition is first on disk. Keep its slot even at the
    # start of the stream: signed byte addresses below zero read as zeros.
    HISTORY: tl.constexpr = (L - 1) // BITS
    WIDTH: tl.constexpr = (HISTORY + 1) * BITS
    MAX_SHIFT: tl.constexpr = 7 if BITS == 3 else 8 - BITS
    offset = (indices - HISTORY) * BITS
    byte = offset >> 3
    shift = (offset & 7).to(tl.uint32)
    word = tl.full(indices.shape, 0, tl.uint32)
    # Three 3-bit transitions need exactly two bytes (7 + 9 <= 16).
    # With four transitions only shifts 5..7 reach the third byte.
    for part in tl.static_range((MAX_SHIFT + WIDTH + 7) // 8):
        addr = byte + part
        mask = valid & (addr >= 0) & (addr < PACKED_BYTES)
        if WIDTH <= part * 8:
            mask &= shift > part * 8 - WIDTH
        value = tl.load(P + addr, mask, other=0).to(tl.uint32)
        word |= value << (part * 8)
    word >>= shift

    # Reverse the transition order, not the bits within each transition.
    # Bytes shared with the previous sequence must not supply history.
    position = indices & (SEQ_LEN - 1) if (SEQ_LEN & (SEQ_LEN - 1)) == 0 else indices % SEQ_LEN
    states = (word >> (HISTORY * BITS)) & ((1 << BITS) - 1)
    for lag in tl.static_range(1, HISTORY + 1):
        previous = (word >> ((HISTORY - lag) * BITS)) & ((1 << BITS) - 1)
        states |= tl.where((position >= lag) & (indices >= lag), previous << (lag * BITS), 0)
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
    pid = tl.program_id(0)
    if TOTAL_ELEMS * BITS >= 2**31:
        pid = pid.to(tl.int64)
    offsets = pid * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
    valid = offsets < TOTAL_ELEMS
    states = _trellis_states(P, offsets, valid, PACKED_BYTES, BITS, L, SEQ_LEN)
    scales = tl.load(S + (offsets >> 6), valid, other=0.0)
    values = _codewords_1mad(states) * scales
    tl.store(OUT + offsets, values, valid)
