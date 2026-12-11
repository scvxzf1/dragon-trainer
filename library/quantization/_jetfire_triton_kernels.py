"""Triton 3.6 kernels for the compact Jetfire payload."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _inverse_e8m0(encoded):
    inv_bits = tl.where(encoded == 254, 0x00400000, (254 - encoded) << 23).to(tl.uint32)
    return inv_bits.to(tl.float32, bitcast=True)


@triton.jit
def _quantize_block_int8_2d_kernel(
    X, Q, S, M, K, STRIDE_M, STRIDE_K, K_TILES, IS_E8M0: tl.constexpr, CHECK_FINITE: tl.constexpr = False,
):
    tile_m, tile_k = tl.program_id(0), tl.program_id(1)
    rows = tile_m * 32 + tl.arange(0, 32)
    cols = tile_k * 32 + tl.arange(0, 32)
    tile = tl.load(
        X + rows[:, None] * STRIDE_M + cols[None, :] * STRIDE_K,
        (rows[:, None] < M) & (cols[None, :] < K), other=0,
    ).to(tl.float32)
    abs_bits = tile.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    max_bits = tl.max(tl.max(abs_bits, 1), 0)
    if CHECK_FINITE:
        tl.device_assert(max_bits < 0x7F800000, "Jetfire input must be finite")
    raw = tl.div_rn(max_bits.to(tl.float32, bitcast=True), 127.0)
    bits = raw.to(tl.uint32, bitcast=True)
    if IS_E8M0:
        biased_exp = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
        encoded = tl.where(bits == 0, 127, tl.minimum(tl.maximum(biased_exp, 1), 254))
        stored = tl.where(max_bits == 0, 0, encoded).to(tl.uint8)
        scaled = tile * _inverse_e8m0(encoded)
    else:
        decoded = tl.maximum(bits, 1).to(tl.float32, bitcast=True)
        stored = tl.where(max_bits == 0, 0.0, decoded)
        scaled = tl.div_rn(tile, tl.where(max_bits == 0, 1.0, decoded))
    codes = tl.minimum(tl.maximum(libdevice.rint(scaled), -127.0), 127.0).to(tl.int8)
    tl.store(Q + rows[:, None] * (K_TILES * 32) + cols[None, :], codes)
    tl.store(S + tile_m * K_TILES + tile_k, stored)


_CONFIGS = [
    triton.Config(
        {"BLOCK_M": rows, "BLOCK_N": cols, "BLOCK_K": inner, "GROUP_SIZE_M": 8},
        num_warps=warps, num_stages=stages,
    )
    for rows, cols, inner, warps, stages in (
        (64, 64, 32, 4, 2), (64, 64, 32, 4, 3), (64, 128, 32, 8, 3), (64, 128, 32, 4, 4),
        (128, 64, 32, 4, 3), (128, 64, 32, 8, 4), (128, 128, 32, 8, 2), (128, 128, 32, 8, 3),
        (64, 64, 64, 8, 2), (64, 128, 64, 8, 3), (128, 64, 64, 16, 3), (128, 128, 64, 8, 3),
        (64, 64, 128, 4, 2), (64, 64, 128, 8, 3), (64, 128, 128, 8, 5), (128, 64, 128, 8, 3),
    )
]


@triton.jit
def _decode_e8m0(scales):
    bits = scales.to(tl.uint32) << 23
    return (bits | tl.where(scales == 255, 0x400000, 0).to(tl.uint32)).to(tl.float32, bitcast=True)


@triton.jit
def _accumulate_scaled_subtile(
    acc, a_sub, b_sub, sa_ptr, sb_ptr, row_mask, col_mask, tile_k, k_tiles, SAK, SBK,
    LEFT_IS_E8M0: tl.constexpr, RIGHT_IS_E8M0: tl.constexpr,
):
    """Round the scaled dot to FP32 before adding it to the running sum."""
    dot = tl.dot(a_sub, b_sub, out_dtype=tl.int32).to(tl.float32)
    sa = tl.load(sa_ptr + tile_k * SAK, row_mask & (tile_k < k_tiles), other=0)
    sb = tl.load(sb_ptr + tile_k * SBK, col_mask & (tile_k < k_tiles), other=0)
    if LEFT_IS_E8M0:
        sa = _decode_e8m0(sa)
    if RIGHT_IS_E8M0:
        sb = _decode_e8m0(sb)
    sa = sa[:, None, None, None]
    sb = sb[None, None, :, None]
    smaller = tl.minimum(sa, sb, propagate_nan=tl.PropagateNan.ALL)
    larger = tl.maximum(sa, sb, propagate_nan=tl.PropagateNan.ALL)
    blocks = tl.reshape(dot, acc.shape)
    scaled = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[blocks * smaller, larger],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    return acc + scaled


@triton.jit
def _split_inner(a_wide, b_wide, WIDTH: tl.constexpr):
    BLOCK_M: tl.constexpr = a_wide.shape[0]
    BLOCK_N: tl.constexpr = b_wide.shape[1]
    a_lo, a_hi = tl.split(tl.reshape(a_wide, (BLOCK_M, 2, WIDTH)).permute(0, 2, 1))
    b_lo, b_hi = tl.split(tl.reshape(b_wide, (2, WIDTH, BLOCK_N)).permute(1, 2, 0))
    return a_lo, a_hi, b_lo, b_hi


@triton.jit
def _accumulate_scaled_pair(
    acc, a_wide, b_wide, sa_ptr, sb_ptr, row_mask, col_mask, tile_k, k_tiles, SAK, SBK,
    LEFT_IS_E8M0: tl.constexpr, RIGHT_IS_E8M0: tl.constexpr,
):
    a_lo, a_hi, b_lo, b_hi = _split_inner(a_wide, b_wide, 32)
    acc = _accumulate_scaled_subtile(
        acc, a_lo, b_lo, sa_ptr, sb_ptr, row_mask, col_mask, tile_k, k_tiles, SAK, SBK,
        LEFT_IS_E8M0, RIGHT_IS_E8M0,
    )
    return _accumulate_scaled_subtile(
        acc, a_hi, b_hi, sa_ptr, sb_ptr, row_mask, col_mask, tile_k + 1, k_tiles, SAK, SBK,
        LEFT_IS_E8M0, RIGHT_IS_E8M0,
    )


@triton.autotune(configs=_CONFIGS, key=["M", "N", "K", "LEFT_IS_E8M0", "RIGHT_IS_E8M0", "TRANS_A", "TRANS_B"])
@triton.jit
def _jetfire_block_int8_gemm_kernel(
    A, B, SA, SB, BIAS, Y, M, N, K,
    AM, AK, BK, BN, SAM, SAK, SBK, SBN, BIAS_STRIDE,
    LEFT_IS_E8M0: tl.constexpr, RIGHT_IS_E8M0: tl.constexpr,
    TRANS_A: tl.constexpr, TRANS_B: tl.constexpr, HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    grids_m, grids_n = tl.cdiv(M, BLOCK_M), tl.cdiv(N, BLOCK_N)
    group_width = GROUP_SIZE_M * grids_n
    first_m = (pid // group_width) * GROUP_SIZE_M
    group_m = tl.minimum(grids_m - first_m, GROUP_SIZE_M)
    start_m = (first_m + (pid % group_width) % group_m) * BLOCK_M
    start_n = ((pid % group_width) // group_m) * BLOCK_N
    rows = start_m + tl.arange(0, BLOCK_M)
    cols = start_n + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K)
    sub_m = start_m // 32 + tl.arange(0, BLOCK_M // 32)
    sub_n = start_n // 32 + tl.arange(0, BLOCK_N // 32)
    a_ptr = A + rows[:, None] * AM + inner[None, :] * AK
    b_ptr = B + inner[:, None] * BK + cols[None, :] * BN
    sa_ptr, sb_ptr = SA + sub_m * SAM, SB + sub_n * SBN
    m_tiles, n_tiles, k_tiles = tl.cdiv(M, 32), tl.cdiv(N, 32), tl.cdiv(K, 32)
    row_mask, col_mask = sub_m < m_tiles, sub_n < n_tiles
    acc = tl.full((BLOCK_M // 32, 32, BLOCK_N // 32, 32), 0, tl.float32)
    for tile_k in range(tl.cdiv(K, BLOCK_K)):
        start_k = tile_k * BLOCK_K
        k_mask = start_k + inner < k_tiles * 32
        a_wide = tl.load(a_ptr + start_k * AK, (rows[:, None] < m_tiles * 32) & k_mask[None, :], other=0)
        b_wide = tl.load(b_ptr + start_k * BK, k_mask[:, None] & (cols[None, :] < n_tiles * 32), other=0)
        tile_32 = start_k // 32
        if BLOCK_K == 32:
            acc = _accumulate_scaled_subtile(
                acc, a_wide, b_wide, sa_ptr, sb_ptr, row_mask, col_mask, tile_32, k_tiles, SAK, SBK,
                LEFT_IS_E8M0, RIGHT_IS_E8M0,
            )
        elif BLOCK_K == 64:
            acc = _accumulate_scaled_pair(
                acc, a_wide, b_wide, sa_ptr, sb_ptr, row_mask, col_mask, tile_32, k_tiles, SAK, SBK,
                LEFT_IS_E8M0, RIGHT_IS_E8M0,
            )
        else:
            a_lo, a_hi, b_lo, b_hi = _split_inner(a_wide, b_wide, 64)
            acc = _accumulate_scaled_pair(
                acc, a_lo, b_lo, sa_ptr, sb_ptr, row_mask, col_mask, tile_32, k_tiles, SAK, SBK,
                LEFT_IS_E8M0, RIGHT_IS_E8M0,
            )
            acc = _accumulate_scaled_pair(
                acc, a_hi, b_hi, sa_ptr, sb_ptr, row_mask, col_mask, tile_32 + 2, k_tiles, SAK, SBK,
                LEFT_IS_E8M0, RIGHT_IS_E8M0,
            )
    result = tl.reshape(acc, (BLOCK_M, BLOCK_N))
    if HAS_BIAS:
        result += tl.load(BIAS + cols * BIAS_STRIDE, cols < N, other=0).to(tl.float32)[None, :]
    tl.store(Y + rows[:, None] * N + cols[None, :], result, (rows[:, None] < M) & (cols[None, :] < N))
