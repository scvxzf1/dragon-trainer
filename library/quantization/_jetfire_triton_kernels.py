"""Triton kernels for the compact Jetfire payload on CUDA and HIP."""
import triton
import triton.language as tl

from library.runtime.device_backend import is_rocm_backend

_IS_HIP = is_rocm_backend()
try:
    if _IS_HIP:
        from triton.language.extra.hip import libdevice
    else:
        from triton.language.extra.cuda import libdevice
except (ImportError, AttributeError):
    libdevice = None


@triton.jit
def _round_to_even(x):
    lower = tl.floor(x)
    fraction = x - lower
    odd = (lower.to(tl.int32) & 1) != 0
    return tl.where((fraction > 0.5) | ((fraction == 0.5) & odd), lower + 1.0, lower)


@triton.jit
def _portable_div(x, y):
    return tl.fdiv(x, y, ieee_rounding=True)


# DTK 26.04 provides HIP rint. Some upstream 3.3 builds only expose nearbyint.
_rint = getattr(libdevice, "rint", None) or getattr(libdevice, "nearbyint", None) or _round_to_even
# DTK 26.04 triton 3.3.0 exposes hip.libdevice.div_rn in Python, but fails at
# HIP load_binary with "named symbol not found". Use tl.fdiv(ieee_rounding=True).
_div_rn = _portable_div if _IS_HIP else (getattr(tl, "div_rn", None) or _portable_div)


@triton.jit
def _inverse_e8m0(encoded):
    inv_exp = 254 - tl.minimum(encoded.to(tl.uint32), 254)
    inv_bits = tl.where(encoded == 254, 0x00400000, inv_exp << 23)
    inv_bits = tl.where(encoded == 255, 0x7FC00000, inv_bits).to(tl.uint32)
    return inv_bits.to(tl.float32, bitcast=True)


@triton.jit
def _scale_tiles(tile, IS_E8M0: tl.constexpr, CHECK_FINITE: tl.constexpr, K128: tl.constexpr = False):
    abs_bits = tile.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    max_bits = tl.max(tl.max(abs_bits, 3), 1)
    if K128:
        tl.static_assert(tile.shape[2] == 4)
        max_bits = tl.broadcast_to(tl.max(max_bits, 1)[:, None], max_bits.shape)
    if CHECK_FINITE:
        tl.device_assert(max_bits < 0x7F800000, "Jetfire input must be finite")
    # Classify the shared K128 maximum before the finite E8M0 clamp.
    bad = max_bits >= 0x7F800000
    raw = _div_rn(max_bits.to(tl.float32, bitcast=True), 127.0)
    bits = raw.to(tl.uint32, bitcast=True)
    if IS_E8M0:
        biased_exp = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
        encoded = tl.where(bits == 0, 127, tl.minimum(tl.maximum(biased_exp, 1), 254))
        stored = tl.where(bad, 255, tl.where(max_bits == 0, 0, encoded)).to(tl.uint8)
        scaled = tile * _inverse_e8m0(encoded)[:, None, :, None]
    else:
        decoded = tl.maximum(bits, 1).to(tl.float32, bitcast=True)
        stored = tl.where(bad, float("nan"), tl.where(max_bits == 0, 0.0, decoded))
        scaled = _div_rn(tile, tl.where(max_bits == 0, 1.0, decoded)[:, None, :, None])
    return scaled, stored


@triton.jit
def _store_tiles(Q, S, rounded, stored, M, K_TILES, start_m, start_k, ROW_TILES: tl.constexpr, COL_TILES: tl.constexpr):
    rows = start_m * 32 + tl.arange(0, ROW_TILES * 32)
    cols = start_k * 32 + tl.arange(0, COL_TILES * 32)
    if rounded is None:
        codes = tl.full((ROW_TILES, 32, COL_TILES, 32), 0, tl.int8)
    else:
        codes = tl.minimum(tl.maximum(rounded, -127.0), 127.0).to(tl.int8)
    m_tiles = tl.cdiv(M, 32)
    tl.store(
        Q + rows[:, None].to(tl.int64) * (K_TILES * 32) + cols[None, :],
        codes.reshape((ROW_TILES * 32, COL_TILES * 32)),
        (rows[:, None] < m_tiles * 32) & (cols[None, :] < K_TILES * 32),
    )
    tile_m = start_m + tl.arange(0, ROW_TILES)
    tile_k = start_k + tl.arange(0, COL_TILES)
    tl.store(S + tile_m[:, None] * K_TILES + tile_k[None, :], stored,
             (tile_m[:, None] < m_tiles) & (tile_k[None, :] < K_TILES))


@triton.jit
def _quantize_tiles(
    X, Q, S, M, K, STRIDE_M, STRIDE_K, K_TILES, start_m, start_k, SEED, counter_stride,
    ROW_TILES: tl.constexpr, COL_TILES: tl.constexpr, IS_E8M0: tl.constexpr, CHECK_FINITE: tl.constexpr,
    STOCHASTIC: tl.constexpr, K128: tl.constexpr,
):
    rows = start_m * 32 + tl.arange(0, ROW_TILES * 32)
    cols = start_k * 32 + tl.arange(0, COL_TILES * 32)
    tile = tl.load(
        X + rows[:, None] * STRIDE_M + cols[None, :] * STRIDE_K,
        (rows[:, None] < M) & (cols[None, :] < K), other=0,
    ).to(tl.float32).reshape((ROW_TILES, 32, COL_TILES, 32))
    scaled, stored = _scale_tiles(tile, IS_E8M0, CHECK_FINITE, K128)
    # Stored scales are nonnegative or the format-specific NaN sentinel.
    if IS_E8M0:
        any_bad = tl.max(stored.to(tl.int32), axis=None) == 255
    else:
        any_bad = tl.max(stored.to(tl.uint32, bitcast=True), axis=None) >= 0x7F800000
    if any_bad:
        if ROW_TILES == 1 and (K128 or COL_TILES == 1):
            _store_tiles(Q, S, None, stored, M, K_TILES, start_m, start_k, ROW_TILES, COL_TILES)
    else:
        if STOCHASTIC:
            offsets = rows[:, None].to(tl.uint64) * counter_stride + cols[None, :].to(tl.uint64)
            noise = tl.rand(SEED, offsets).reshape((ROW_TILES, 32, COL_TILES, 32))
            rounded = tl.floor(scaled + noise)
        else:
            rounded = _rint(scaled)
        _store_tiles(Q, S, rounded, stored, M, K_TILES, start_m, start_k, ROW_TILES, COL_TILES)
    return any_bad


@triton.jit(do_not_specialize=["SEED"])
def _quantize_block_int8_2d_kernel(
    X, Q, S, M, K, STRIDE_M, STRIDE_K, K_TILES,
    ROW_TILES: tl.constexpr, COL_TILES: tl.constexpr, IS_E8M0: tl.constexpr, CHECK_FINITE: tl.constexpr = False,
    SEED: tl.uint64 = 0, STOCHASTIC: tl.constexpr = False, K128: tl.constexpr = False,
):
    start_m, start_k = tl.program_id(0) * ROW_TILES, tl.program_id(1) * COL_TILES
    counter_stride = tl.num_programs(1).to(tl.uint64) * (COL_TILES * 32)
    any_bad = _quantize_tiles(
        X, Q, S, M, K, STRIDE_M, STRIDE_K, K_TILES, start_m, start_k, SEED, counter_stride,
        ROW_TILES, COL_TILES, IS_E8M0, CHECK_FINITE, STOCHASTIC, K128,
    )
    # A mixed CTA has not stored anything. Split only this case so bad groups
    # bypass rounding and clamping, while valid neighbours keep their RNG offsets.
    group_cols: tl.constexpr = 4 if K128 else 1
    if ROW_TILES * COL_TILES > group_cols:
        if any_bad:
            for group in range(ROW_TILES * COL_TILES // group_cols):
                tile_m = start_m + group * group_cols // COL_TILES
                tile_k = start_k + group * group_cols % COL_TILES
                _quantize_tiles(
                    X, Q, S, M, K, STRIDE_M, STRIDE_K, K_TILES, tile_m, tile_k, SEED, counter_stride,
                    1, group_cols, IS_E8M0, CHECK_FINITE, STOCHASTIC, K128,
                )


_CONFIGS = [
    triton.Config(
        {"BLOCK_M": rows, "BLOCK_N": cols, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
        num_warps=warps, num_stages=stages,
    )
    for rows, cols, warps, stages in (
        (64, 64, 4, 2), (64, 64, 4, 3), (64, 128, 4, 3), (64, 128, 4, 4),
        (128, 64, 4, 3), (128, 64, 8, 4), (128, 128, 4, 3), (128, 128, 8, 3),
    )
    if not _IS_HIP or warps <= 4
]


@triton.jit
def _decode_e8m0(scales):
    bits = scales.to(tl.uint32) << 23
    return (bits | tl.where(scales == 255, 0x400000, 0).to(tl.uint32)).to(tl.float32, bitcast=True)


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
    acc = tl.full((BLOCK_M // 32, 32, BLOCK_N // 32, 32), 0, tl.float32)
    for tile_k in range(tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptr + tile_k * BLOCK_K * AK, rows[:, None] < tl.cdiv(M, 32) * 32, other=0)
        b = tl.load(b_ptr + tile_k * BLOCK_K * BK, cols[None, :] < tl.cdiv(N, 32) * 32, other=0)
        dot = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
        sa = tl.load(SA + sub_m * SAM + tile_k * SAK, sub_m < tl.cdiv(M, 32), other=0)
        sb = tl.load(SB + tile_k * SBK + sub_n * SBN, sub_n < tl.cdiv(N, 32), other=0)
        if LEFT_IS_E8M0:
            sa = _decode_e8m0(sa)
        if RIGHT_IS_E8M0:
            sb = _decode_e8m0(sb)
        sa = sa[:, None, None, None]
        sb = sb[None, None, :, None]
        smaller = tl.minimum(sa, sb, propagate_nan=tl.PropagateNan.ALL)
        larger = tl.maximum(sa, sb, propagate_nan=tl.PropagateNan.ALL)
        blocks = tl.reshape(dot, (BLOCK_M // 32, 32, BLOCK_N // 32, 32))
        acc += (blocks * smaller) * larger
    result = tl.reshape(acc, (BLOCK_M, BLOCK_N))
    if HAS_BIAS:
        result += tl.load(BIAS + cols * BIAS_STRIDE, cols < N, other=0).to(tl.float32)[None, :]
    tl.store(Y + rows[:, None] * N + cols[None, :], result, (rows[:, None] < M) & (cols[None, :] < N))
