"""Streaming nonlinear producers for the row-major Jetfire payload."""
import triton
import triton.language as tl

from ._jetfire_triton_kernels import _IS_HIP, _rint, _scale_tiles, _store_tiles, libdevice


@triton.jit
def _portable_tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


# Share the quantizer's backend. HCU rejects CUDA __nv_tanhf in both forward and backward.
_tanh = getattr(libdevice, "tanh", None) or _portable_tanh
_erf = getattr(libdevice, "erf", None) or tl.erf
_HIP_NORM = tl.constexpr(_IS_HIP)


def _forward_warps(kernel):
    # The elementwise and norm launchers request eight NVIDIA warps (256 threads).
    if not _IS_HIP:
        return kernel
    return triton.heuristics({"num_warps": lambda args: min(4, args.get("num_warps", 4))})(kernel)


@triton.jit
def _tile_coords(M, K, ROW_TILES: tl.constexpr, COL_TILES: tl.constexpr):
    rows = tl.program_id(0) * (ROW_TILES * 32) + tl.arange(0, ROW_TILES * 32)
    cols = tl.program_id(1) * (COL_TILES * 32) + tl.arange(0, COL_TILES * 32)
    return rows.to(tl.int64), cols, (rows[:, None] < M) & (cols[None, :] < K)


@triton.jit
def _emit(value, Y, Q, S, M, K, rows, cols, mask, start_k, ROW_TILES: tl.constexpr, COL_TILES: tl.constexpr,
          IS_E8M0: tl.constexpr, WRITE_FP: tl.constexpr, CHECK_FINITE: tl.constexpr, K128: tl.constexpr = False):
    rounded = value.to(Y.dtype.element_ty)
    if WRITE_FP:
        tl.store(Y + rows[:, None] * K + cols[None, :], rounded, mask)
    padded = tl.where(mask, rounded.to(tl.float32), 0.0)
    tile = padded.reshape((ROW_TILES, 32, COL_TILES, 32))
    scaled, stored = _scale_tiles(tile, IS_E8M0, CHECK_FINITE, K128)
    _store_tiles(Q, S, _rint(scaled), stored, M, tl.cdiv(K, 32),
                 tl.program_id(0) * ROW_TILES, start_k, ROW_TILES, COL_TILES)


@_forward_warps
@triton.jit
def _fused_gelu_quantize_block_int8_2d_kernel(
    X, Y, Q, S, M, K, ROW_TILES: tl.constexpr, COL_TILES: tl.constexpr,
    APPROX_TANH: tl.constexpr, IS_E8M0: tl.constexpr, WRITE_FP: tl.constexpr, CHECK_FINITE: tl.constexpr = False,
    K128: tl.constexpr = False,
):
    rows, cols, mask = _tile_coords(M, K, ROW_TILES, COL_TILES)
    value = tl.load(X + rows[:, None] * K + cols[None, :], mask, other=0).to(tl.float32)
    if APPROX_TANH:
        cdf = _tanh(0.7978845608028654 * (value + 0.044715 * value * value * value))
    else:
        cdf = _erf(value * 0.7071067811865475)
    _emit(0.5 * value * (1.0 + cdf), Y, Q, S, M, K, rows, cols, mask, tl.program_id(1) * COL_TILES,
          ROW_TILES, COL_TILES, IS_E8M0, WRITE_FP, CHECK_FINITE, K128)


@triton.jit
def _fused_gelu_bwd_kernel(X, DY, DX, NUMEL, APPROX_TANH: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < NUMEL
    value = tl.load(X + offsets, mask, other=0).to(tl.float32)
    grad = tl.load(DY + offsets, mask, other=0).to(tl.float32)
    if APPROX_TANH:
        cdf = _tanh(0.7978845608028654 * (value + 0.044715 * value * value * value))
        factor = 0.7978845608028654 * (1.0 + 0.134145 * value * value)
        deriv = 0.5 * (1.0 + cdf + value * (1.0 - cdf * cdf) * factor)
    else:
        cdf = _erf(value * 0.7071067811865475)
        deriv = 0.5 * (1.0 + cdf) + 0.3989422804014327 * value * tl.exp(-0.5 * value * value)
    tl.store(DX + offsets, grad * deriv, mask)


@_forward_warps
@triton.jit
def _fused_swiglu_quantize_block_int8_2d_kernel(
    G, U, Y, Q, S, M, K, ROW_TILES: tl.constexpr, COL_TILES: tl.constexpr,
    IS_E8M0: tl.constexpr, WRITE_FP: tl.constexpr, CHECK_FINITE: tl.constexpr = False,
    K128: tl.constexpr = False,
):
    rows, cols, mask = _tile_coords(M, K, ROW_TILES, COL_TILES)
    offsets = rows[:, None] * K + cols[None, :]
    gate = tl.load(G + offsets, mask, other=0).to(tl.float32)
    up = tl.load(U + offsets, mask, other=0).to(tl.float32)
    _emit((gate * tl.sigmoid(gate)) * up, Y, Q, S, M, K, rows, cols, mask, tl.program_id(1) * COL_TILES,
          ROW_TILES, COL_TILES, IS_E8M0, WRITE_FP, CHECK_FINITE, K128)


@triton.jit
def _fused_swiglu_bwd_kernel(G, U, DY, DG, DU, NUMEL, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < NUMEL
    gate = tl.load(G + offsets, mask, other=0).to(tl.float32)
    up = tl.load(U + offsets, mask, other=0).to(tl.float32)
    grad = tl.load(DY + offsets, mask, other=0).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    tl.store(DG + offsets, grad * up * sigmoid * (1.0 + gate * (1.0 - sigmoid)), mask)
    tl.store(DU + offsets, grad * gate * sigmoid, mask)


@_forward_warps
@triton.jit
def _fused_situ_glu_quantize_block_int8_2d_kernel(
    X, Y, Q, S, M, K, ROW_TILES: tl.constexpr, COL_TILES: tl.constexpr,
    IS_E8M0: tl.constexpr, WRITE_FP: tl.constexpr, CHECK_FINITE: tl.constexpr = False,
    K128: tl.constexpr = False,
):
    rows, cols, mask = _tile_coords(M, K, ROW_TILES, COL_TILES)
    offsets = rows[:, None] * (2 * K) + cols[None, :]
    hidden = tl.load(X + offsets, mask, other=0).to(tl.float32)
    gate = tl.load(X + offsets + K, mask, other=0).to(tl.float32)
    active = 4.0 * _tanh(gate / 4.0) * tl.sigmoid(gate)
    bounded = 25.0 * _tanh(hidden / 25.0)
    _emit(active * bounded, Y, Q, S, M, K, rows, cols, mask, tl.program_id(1) * COL_TILES,
          ROW_TILES, COL_TILES, IS_E8M0, WRITE_FP, CHECK_FINITE, K128)


@triton.jit
def _load_grad(DY, grad_extra_ptr, offsets, mask, HAS_GRAD_EXTRA: tl.constexpr):
    grad = tl.load(DY + offsets, mask, other=0)
    if HAS_GRAD_EXTRA is True:
        extra = tl.load(grad_extra_ptr + offsets, mask, other=0)
        # Match the materialized ATen add before any FP32 derivative or reduction.
        grad = (grad + extra).to(grad.dtype)
    return grad.to(tl.float32)


@triton.jit
def _fused_situ_glu_bwd_kernel(
    X, DY, DX, K: tl.constexpr, BLOCK: tl.constexpr,
    grad_extra_ptr=None, HAS_GRAD_EXTRA: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < K
    base = row * (2 * K) + cols
    hidden = tl.load(X + base, mask, other=0).to(tl.float32)
    gate = tl.load(X + base + K, mask, other=0).to(tl.float32)
    grad = _load_grad(DY, grad_extra_ptr, row * K + cols, mask, HAS_GRAD_EXTRA)
    tg = _tanh(gate / 4.0)
    th = _tanh(hidden / 25.0)
    sigmoid = tl.sigmoid(gate)
    dh = grad * (4.0 * tg * sigmoid) * (1.0 - th * th)
    dg = grad * (25.0 * th) * sigmoid * ((1.0 - tg * tg) + 4.0 * tg * (1.0 - sigmoid))
    tl.store(DX + base, dh, mask)
    tl.store(DX + base + K, dg, mask)


@triton.jit
def _row_stats(X, rows, M, D, EPS, IS_LAYERNORM: tl.constexpr, BLOCK_K: tl.constexpr):
    mean = tl.full((32,), 0.0, tl.float32)
    squares = tl.full((32,), 0.0, tl.float32)
    for start in tl.range(0, D, BLOCK_K, num_stages=1):
        cols = start + tl.arange(0, BLOCK_K)
        mask = (rows[:, None] < M) & (cols[None, :] < D)
        values = tl.load(X + rows[:, None] * D + cols[None, :], mask, other=0).to(tl.float32)
        if IS_LAYERNORM:
            count = tl.minimum(BLOCK_K, D - start)
            tile_mean = tl.sum(values, 1) / count
            values = tl.where(mask, values - tile_mean[:, None], 0.0)
            delta = tile_mean - mean
            fraction = count.to(tl.float32) / (start + count)
            mean += delta * fraction
            squares += delta * delta * (start * fraction)
        squares += tl.sum(values * values, 1)
    return mean, tl.rsqrt(squares / D + EPS)


@triton.jit
def _mod_rows(SAMPLE_IDS, rows, M, SEQ_LEN, HAS_SAMPLE_IDS: tl.constexpr):
    if HAS_SAMPLE_IDS:
        return tl.load(SAMPLE_IDS + rows, rows < M, other=0).to(tl.int64)
    return (rows.to(tl.int32) // SEQ_LEN).to(tl.int64)


@triton.jit
def _mod_factor(SCALE, indices, mask, ROUND: tl.constexpr):
    factor = 1.0 + tl.load(SCALE + indices, mask, other=0).to(tl.float32)
    if ROUND:
        factor = factor.to(SCALE.dtype.element_ty).to(tl.float32)
    return factor


@triton.jit
def _affine(norm, X, WEIGHT, BIAS, cols, D, HAS_WEIGHT: tl.constexpr, HAS_BIAS: tl.constexpr,
            ROUND_INPUT: tl.constexpr, ROUND_AFFINE: tl.constexpr):
    result = norm
    if ROUND_INPUT:
        result = result.to(X.dtype.element_ty).to(tl.float32)
    if HAS_WEIGHT:
        result = result * tl.load(WEIGHT + cols, cols < D, other=0).to(tl.float32)[None, :]
        if ROUND_INPUT and X.dtype.element_ty == WEIGHT.dtype.element_ty:
            result = result.to(X.dtype.element_ty).to(tl.float32)
    if HAS_BIAS:
        result = result + tl.load(BIAS + cols, cols < D, other=0).to(tl.float32)[None, :]
    if ROUND_AFFINE:
        result = result.to(X.dtype.element_ty).to(tl.float32)
    return result


@triton.jit
def _round_product(value, X, WEIGHT, SCALE, HAS_WEIGHT: tl.constexpr,
                   ROUND_INPUT: tl.constexpr, ROUND_AFFINE: tl.constexpr):
    if ROUND_INPUT and HAS_WEIGHT:
        if X.dtype.element_ty != WEIGHT.dtype.element_ty:
            return value
    if (ROUND_INPUT or ROUND_AFFINE) and X.dtype.element_ty == SCALE.dtype.element_ty:
        return value.to(X.dtype.element_ty).to(tl.float32)
    return value


@triton.jit
def _emit_norm_tile(
    X, WEIGHT, BIAS, SCALE, SHIFT, Y, Q, S, rows, mod_rows, mean, rstd, M, D, start,
    BLOCK_K: tl.constexpr, HAS_WEIGHT: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_MOD: tl.constexpr,
    IS_E8M0: tl.constexpr, WRITE_FP: tl.constexpr, CHECK_FINITE: tl.constexpr,
    ROUND_INPUT: tl.constexpr, ROUND_AFFINE: tl.constexpr, HAS_SHIFT: tl.constexpr,
):
    cols = start + tl.arange(0, BLOCK_K)
    mask = (rows[:, None] < M) & (cols[None, :] < D)
    values = tl.load(X + rows[:, None] * D + cols[None, :], mask, other=0).to(tl.float32)
    norm = (values - mean[:, None]) * rstd[:, None]
    result = _affine(norm, X, WEIGHT, BIAS, cols, D, HAS_WEIGHT, HAS_BIAS, ROUND_INPUT, ROUND_AFFINE)
    if HAS_MOD:
        indices = mod_rows[:, None] * D + cols[None, :]
        factor = _mod_factor(SCALE, indices, mask, ROUND_INPUT or ROUND_AFFINE)
        result = _round_product(result * factor, X, WEIGHT, SCALE, HAS_WEIGHT, ROUND_INPUT, ROUND_AFFINE)
        if HAS_SHIFT:
            result = result + tl.load(SHIFT + indices, mask, other=0).to(tl.float32)
    _emit(result, Y, Q, S, M, D, rows, cols, mask, start // 32, 1, BLOCK_K // 32, IS_E8M0, WRITE_FP, CHECK_FINITE)


@_forward_warps
@triton.jit
def _fused_norm_mod_quantize_block_int8_2d_kernel(
    X, WEIGHT, BIAS, SCALE, SHIFT, SAMPLE_IDS, Y, Q, S, RSTD, MEAN, M, D, SEQ_LEN, EPS,
    BLOCK_K: tl.constexpr, IS_LAYERNORM: tl.constexpr, HAS_WEIGHT: tl.constexpr, HAS_BIAS: tl.constexpr,
    HAS_MOD: tl.constexpr, HAS_SAMPLE_IDS: tl.constexpr, IS_E8M0: tl.constexpr, WRITE_FP: tl.constexpr,
    CHECK_FINITE: tl.constexpr = False, ROUND_INPUT: tl.constexpr = False, ROUND_AFFINE: tl.constexpr = False,
    HAS_SHIFT: tl.constexpr = True,
):
    rows = tl.program_id(0).to(tl.int64) * 32 + tl.arange(0, 32)
    mean, rstd = _row_stats(X, rows, M, D, EPS, IS_LAYERNORM, BLOCK_K)
    if RSTD is not None:
        tl.store(RSTD + rows, rstd, rows < M)
    if IS_LAYERNORM and MEAN is not None:
        tl.store(MEAN + rows, mean, rows < M)
    mod_rows = _mod_rows(SAMPLE_IDS, rows, M, SEQ_LEN, HAS_SAMPLE_IDS) if HAS_MOD else None
    if _HIP_NORM:
        # DTK's Triton 3.3 tl.range has no disable_licm keyword.
        for start in tl.range(0, D, BLOCK_K, num_stages=1):
            _emit_norm_tile(X, WEIGHT, BIAS, SCALE, SHIFT, Y, Q, S, rows, mod_rows, mean, rstd, M, D, start,
                            BLOCK_K, HAS_WEIGHT, HAS_BIAS, HAS_MOD, IS_E8M0, WRITE_FP, CHECK_FINITE,
                            ROUND_INPUT, ROUND_AFFINE, HAS_SHIFT)
    else:
        for start in tl.range(0, D, BLOCK_K, num_stages=1, disable_licm=True):
            _emit_norm_tile(X, WEIGHT, BIAS, SCALE, SHIFT, Y, Q, S, rows, mod_rows, mean, rstd, M, D, start,
                            BLOCK_K, HAS_WEIGHT, HAS_BIAS, HAS_MOD, IS_E8M0, WRITE_FP, CHECK_FINITE,
                            ROUND_INPUT, ROUND_AFFINE, HAS_SHIFT)


@triton.jit
def _mod_grad(grad, factor, DY, SCALE, ROUND: tl.constexpr):
    result = grad * factor
    if ROUND and DY.dtype.element_ty == SCALE.dtype.element_ty:
        result = result.to(DY.dtype.element_ty).to(tl.float32)
    return result


@triton.jit
def _norm_backward_tile(X, DY, grad_extra_ptr, WEIGHT, SCALE, rows, cols, mod_rows, mean, rstd, M, D,
                        HAS_WEIGHT: tl.constexpr, HAS_MOD: tl.constexpr,
                        ROUND_INPUT: tl.constexpr, ROUND_AFFINE: tl.constexpr, HAS_GRAD_EXTRA: tl.constexpr):
    mask = (rows[:, None] < M) & (cols[None, :] < D)
    indices = rows[:, None] * D + cols[None, :]
    values = tl.load(X + indices, mask, other=0).to(tl.float32)
    grad = _load_grad(DY, grad_extra_ptr, indices, mask, HAS_GRAD_EXTRA)
    if HAS_MOD:
        factor = _mod_factor(SCALE, mod_rows[:, None] * D + cols[None, :], mask, ROUND_INPUT or ROUND_AFFINE)
        grad = _mod_grad(grad, factor, DY, SCALE, ROUND_INPUT or ROUND_AFFINE)
    if HAS_WEIGHT:
        grad *= tl.load(WEIGHT + cols, cols < D, other=0).to(tl.float32)[None, :]
    if ROUND_INPUT:
        grad = grad.to(X.dtype.element_ty).to(tl.float32)
    return (values - mean[:, None]) * rstd[:, None], grad


@triton.jit
def _norm_dx(X, normalized, grad, dot, total, rstd, ROUND_RMS: tl.constexpr):
    if ROUND_RMS:
        direct = (grad * rstd[:, None]).to(X.dtype.element_ty)
        correction = (normalized * dot[:, None] * rstd[:, None]).to(X.dtype.element_ty)
        return direct - correction
    else:
        return (grad - total[:, None] - normalized * dot[:, None]) * rstd[:, None]


@triton.jit
def _norm_mod_bwd_row_kernel(
    X, DY, WEIGHT, SCALE, SAMPLE_IDS, RSTD, MEAN, DX, M, D, SEQ_LEN,
    BLOCK_D: tl.constexpr, IS_LAYERNORM: tl.constexpr, HAS_WEIGHT: tl.constexpr,
    HAS_MOD: tl.constexpr, HAS_SAMPLE_IDS: tl.constexpr,
    ROUND_INPUT: tl.constexpr = False, ROUND_AFFINE: tl.constexpr = False,
    grad_extra_ptr=None, HAS_GRAD_EXTRA: tl.constexpr = False,
):
    rows = tl.program_id(0).to(tl.int64) + tl.arange(0, 1)
    cols = tl.arange(0, BLOCK_D)
    mean = tl.full((1,), 0.0, tl.float32)
    if IS_LAYERNORM:
        mean = tl.load(MEAN + rows)
    rstd = tl.load(RSTD + rows)
    mod_rows = _mod_rows(SAMPLE_IDS, rows, M, SEQ_LEN, HAS_SAMPLE_IDS)
    normalized, grad = _norm_backward_tile(
        X, DY, grad_extra_ptr, WEIGHT, SCALE, rows, cols, mod_rows, mean, rstd, M, D,
        HAS_WEIGHT, HAS_MOD, ROUND_INPUT, ROUND_AFFINE, HAS_GRAD_EXTRA,
    )
    dot = tl.sum(normalized * grad, 1) / D
    total = tl.full((1,), 0.0, tl.float32)
    if IS_LAYERNORM:
        total = tl.sum(grad, 1) / D
    dx = _norm_dx(X, normalized, grad, dot, total, rstd, ROUND_INPUT and not IS_LAYERNORM)
    tl.store(DX + rows[:, None] * D + cols[None, :], dx, cols[None, :] < D)


@triton.jit
def _fused_norm_mod_bwd_dx_kernel(
    X, DY, WEIGHT, SCALE, SAMPLE_IDS, RSTD, MEAN, DX, M, D, SEQ_LEN,
    BLOCK_K: tl.constexpr, IS_LAYERNORM: tl.constexpr, HAS_WEIGHT: tl.constexpr,
    HAS_MOD: tl.constexpr, HAS_SAMPLE_IDS: tl.constexpr,
    ROUND_INPUT: tl.constexpr = False, ROUND_AFFINE: tl.constexpr = False,
    grad_extra_ptr=None, HAS_GRAD_EXTRA: tl.constexpr = False,
):
    rows = tl.program_id(0).to(tl.int64) * 8 + tl.arange(0, 8)
    mean = tl.full((8,), 0.0, tl.float32)
    if IS_LAYERNORM:
        mean = tl.load(MEAN + rows, rows < M, other=0)
    rstd = tl.load(RSTD + rows, rows < M, other=0)
    mod_rows = _mod_rows(SAMPLE_IDS, rows, M, SEQ_LEN, HAS_SAMPLE_IDS)
    dot = tl.full((8,), 0.0, tl.float32)
    total = tl.full((8,), 0.0, tl.float32)
    for start in tl.range(0, D, BLOCK_K, num_stages=1):
        cols = start + tl.arange(0, BLOCK_K)
        normalized, grad = _norm_backward_tile(
            X, DY, grad_extra_ptr, WEIGHT, SCALE, rows, cols, mod_rows, mean, rstd, M, D,
            HAS_WEIGHT, HAS_MOD, ROUND_INPUT, ROUND_AFFINE, HAS_GRAD_EXTRA,
        )
        dot += tl.sum(normalized * grad, 1)
        if IS_LAYERNORM:
            total += tl.sum(grad, 1)
    dot = dot / D
    total = total / D
    for start in tl.range(0, D, BLOCK_K, num_stages=1):
        cols = start + tl.arange(0, BLOCK_K)
        normalized, grad = _norm_backward_tile(
            X, DY, grad_extra_ptr, WEIGHT, SCALE, rows, cols, mod_rows, mean, rstd, M, D,
            HAS_WEIGHT, HAS_MOD, ROUND_INPUT, ROUND_AFFINE, HAS_GRAD_EXTRA,
        )
        dx = _norm_dx(X, normalized, grad, dot, total, rstd, ROUND_INPUT and not IS_LAYERNORM)
        tl.store(DX + rows[:, None] * D + cols[None, :], dx, (rows[:, None] < M) & (cols[None, :] < D))


@triton.jit
def _fused_norm_mod_bwd_params_kernel(
    X, DY, WEIGHT, BIAS, SCALE, SAMPLE_IDS, RSTD, MEAN, DW, DB, DSCALE, DSHIFT, M, D, SEQ_LEN,
    BLOCK_K: tl.constexpr, IS_LAYERNORM: tl.constexpr, HAS_WEIGHT: tl.constexpr, HAS_BIAS: tl.constexpr,
    HAS_MOD: tl.constexpr, HAS_SAMPLE_IDS: tl.constexpr,
    ROUND_INPUT: tl.constexpr = False, ROUND_AFFINE: tl.constexpr = False,
    ROW_BLOCK: tl.constexpr = 64,
    grad_extra_ptr=None, HAS_GRAD_EXTRA: tl.constexpr = False,
):
    tile = tl.program_id(0)
    if HAS_MOD and not HAS_SAMPLE_IDS:
        per_sample = tl.cdiv(SEQ_LEN, ROW_BLOCK)
        sample = (tile // per_sample).to(tl.int64)
        positions = tile % per_sample * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
        rows = sample * SEQ_LEN + positions
        valid = positions < SEQ_LEN
    else:
        rows = tile.to(tl.int64) * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
        valid = rows < M
    cols = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = valid[:, None] & (cols[None, :] < D)
    indices = rows[:, None] * D + cols[None, :]
    values = tl.load(X + indices, mask, other=0).to(tl.float32)
    if IS_LAYERNORM:
        values -= tl.load(MEAN + rows, valid, other=0)[:, None]
    norm = values * tl.load(RSTD + rows, valid, other=0)[:, None]
    grad = _load_grad(DY, grad_extra_ptr, indices, mask, HAS_GRAD_EXTRA)
    if HAS_MOD:
        if HAS_SAMPLE_IDS:
            mod_rows = _mod_rows(SAMPLE_IDS, rows, M, SEQ_LEN, True)
            mod_idx = mod_rows[:, None] * D + cols[None, :]
        else:
            mod_idx = sample * D + cols
        if DSCALE is not None:
            affine = _affine(norm, X, WEIGHT, BIAS, cols, D, HAS_WEIGHT, HAS_BIAS, ROUND_INPUT, ROUND_AFFINE)
            product = _round_product(grad * affine, X, WEIGHT, DY, HAS_WEIGHT, ROUND_INPUT, ROUND_AFFINE)
            if HAS_SAMPLE_IDS:
                tl.atomic_add(DSCALE + mod_idx, product, mask, sem="relaxed")
            else:
                tl.atomic_add(DSCALE + mod_idx, tl.sum(product, 0), cols < D, sem="relaxed")
        if DSHIFT is not None:
            if HAS_SAMPLE_IDS:
                tl.atomic_add(DSHIFT + mod_idx, grad, mask, sem="relaxed")
            else:
                tl.atomic_add(DSHIFT + mod_idx, tl.sum(grad, 0), cols < D, sem="relaxed")
        if HAS_SAMPLE_IDS:
            factor = _mod_factor(SCALE, mod_idx, mask, ROUND_INPUT or ROUND_AFFINE)
        else:
            factor = _mod_factor(SCALE, mod_idx, cols < D, ROUND_INPUT or ROUND_AFFINE)[None, :]
        grad = _mod_grad(grad, factor, DY, SCALE, ROUND_INPUT or ROUND_AFFINE)
    if DW is not None:
        if ROUND_INPUT:
            norm = norm.to(X.dtype.element_ty).to(tl.float32)
        tl.atomic_add(DW + cols, tl.sum(grad * norm, 0), cols < D, sem="relaxed")
    if DB is not None:
        tl.atomic_add(DB + cols, tl.sum(grad, 0), cols < D, sem="relaxed")


@triton.jit
def _lora_up_add_kernel(BASE, HIDDEN, WEIGHT, OUTPUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    rows = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    rank = tl.arange(0, 16)
    offsets = rows[:, None].to(tl.int64) * N + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    base = tl.load(BASE + offsets, mask, other=0)
    hidden = tl.load(HIDDEN + rows[:, None] * 16 + rank[None, :], rows[:, None] < M, other=0)
    weight = tl.load(WEIGHT + cols[:, None] * 16 + rank[None, :], cols[:, None] < N, other=0)
    delta = tl.dot(hidden, tl.trans(weight)).to(tl.bfloat16)
    tl.store(OUTPUT + offsets, base + delta, mask)
