"""SM86 INT8 Tensor Core tiles with register-resident accumulators."""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ._tuning import Config, _hardware, check_inputs, check_scales, tune, tuning_shape
from .quant import GROUPS, _round, _sr_code


def rowwise_fast_candidates() -> list[Config]:
    """Curated 6-config shortlist covering SM86 shapes within ~0.2% of exhaustive search."""
    return [
        (128, 128, 64, 4, 4, 8, 0),
        (128, 128, 64, 4, 3, 8, 0),
        (128, 128, 64, 4, 3, 4, 0),
        (128, 128, 128, 8, 3, 4, 0),
        (128, 256, 64, 8, 3, 8, 0),
        (64, 64, 64, 4, 3, 8, 0),
    ]


def rowwise_tuner_candidates() -> list[Config]:
    """(BM, BN, BK, warps, stages, GROUP_M, persistent)."""
    shapes = (
        (64, 64, 64, 4, 3), (64, 64, 128, 4, 4), (64, 128, 64, 4, 5),
        (128, 64, 64, 4, 4), (64, 128, 128, 4, 3), (128, 64, 128, 4, 3),
        (128, 128, 64, 4, 3), (128, 128, 64, 4, 4), (128, 128, 64, 8, 5),
        (128, 128, 128, 8, 2), (128, 128, 128, 8, 3), (128, 256, 64, 8, 3),
        (256, 128, 64, 8, 3), (256, 64, 64, 8, 4), (64, 256, 64, 8, 4),
        (128, 256, 128, 8, 2), (256, 128, 128, 8, 2),
    )
    return [(*s, g, 0) for s in shapes for g in (4, 8)] + [(*shapes[i], 8, 1) for i in (2, 3, 6, 8, 9, 11, 12)]


@triton.jit
def _tile(pid, M, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, GM: tl.constexpr):
    nt = tl.cdiv(N, BN)
    first = pid // (nt * GM) * GM
    count = tl.minimum(tl.cdiv(M, BM) - first, GM)
    rank = pid % (nt * GM)
    return (first + rank % count) * BM + tl.arange(0, BM), (rank // count) * BN + tl.arange(0, BN)


@triton.jit
def _load_w(W, col, red, N: tl.constexpr, K: tl.constexpr, STRIDED: tl.constexpr):
    if STRIDED:
        addr = red[:, None] * N + col[None, :]
    else:
        addr = col[None, :] * K + red[:, None]
    if K % red.shape[0] == 0 and N % col.shape[0] == 0:
        return tl.load(W + addr)
    return tl.load(W + addr, (red[:, None] < K) & (col[None, :] < N), 0)


@triton.jit
def _fwht_rows(y, BM: tl.constexpr, BN: tl.constexpr, H: tl.constexpr):
    # Every stage splits a column bit, preserving the accumulator's row axis.
    if H:
        for i in tl.static_range(0, 5 if H == 32 else 6):
            v = tl.reshape(y, (BM, BN // (2 << i), 2, 1 << i))
            a, b = tl.split(tl.permute(v, (0, 1, 3, 2)))
            v = tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2))
            y = tl.reshape(v, (BM, BN))
        y *= 0.1767766952966369 if H == 32 else 0.125
    return y


@triton.jit
def _store(Y, y, B, r, c, M, N: tl.constexpr):
    if B is not None:
        y += tl.load(B + c, c < N, 0).to(tl.float32)[None, :]
    tl.store(Y + r[:, None] * N + c[None, :], y.to(Y.dtype.element_ty), (r[:, None] < M) & (c[None, :] < N))


@triton.jit
def _row_tile(pid, A, W, SX, SW, B, Y, M, N: tl.constexpr, K: tl.constexpr, STRIDED: tl.constexpr,
              H: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
              LH, LU, scale, HAS_LORA: tl.constexpr, LORA_R: tl.constexpr, BLOCK_R: tl.constexpr):
    r, c = _tile(pid, M, N, BM, BN, GM)
    acc = tl.full((BM, BN), 0, tl.int32)
    for t in range(tl.cdiv(K, BK)):
        red = t * BK + tl.arange(0, BK)
        ptrs = A + r[:, None] * K + red[None, :]
        if K % BK == 0:
            a = tl.load(ptrs, r[:, None] < M, 0)
        else:
            a = tl.load(ptrs, (r[:, None] < M) & (red[None, :] < K), 0)
        w = _load_w(W, c, red, N, K, STRIDED)
        acc = tl.dot(a, w, acc, out_dtype=tl.int32)
    y = acc.to(tl.float32) * tl.load(SX + r, r < M, 0)[:, None]
    if SW is not None:
        y *= tl.load(SW + c, c < N, 0)[None, :]
    # The inverse rotation belongs to the frozen dX only.
    y = _fwht_rows(y, BM, BN, H)
    if HAS_LORA:
        rr = tl.arange(0, BLOCK_R)
        h = tl.load(LH + r[:, None] * LORA_R + rr[None, :],
                    (r[:, None] < M) & (rr[None, :] < LORA_R), 0).to(Y.dtype.element_ty)
        if SW is None:
            # dX uses down[R, N] directly, independently of the base W layout.
            addr = rr[:, None] * N + c[None, :]
        else:
            addr = c[None, :] * LORA_R + rr[:, None]
        u = tl.load(LU + addr, (rr[:, None] < LORA_R) & (c[None, :] < N), 0).to(Y.dtype.element_ty)
        if scale is None:
            y = tl.dot(h, u, y, out_dtype=tl.float32)
        else:
            y += scale * tl.dot(h, u, out_dtype=tl.float32)
    _store(Y, y, B, r, c, M, N)


@triton.jit(do_not_specialize_on_alignment=["M"])
def _row_kernel(A, W, SX, SW, B, Y, M, N: tl.constexpr, K: tl.constexpr, STRIDED: tl.constexpr,
                H: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                GM: tl.constexpr, PERSIST: tl.constexpr, LH, LU, scale,
                HAS_LORA: tl.constexpr, LORA_R: tl.constexpr, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    if PERSIST:
        for p in range(pid, tl.cdiv(M, BM) * tl.cdiv(N, BN), tl.num_programs(0)):
            _row_tile(p, A, W, SX, SW, B, Y, M, N, K, STRIDED, H, BM, BN, BK, GM,
                      LH, LU, scale, HAS_LORA, LORA_R, BLOCK_R)
    else:
        _row_tile(pid, A, W, SX, SW, B, Y, M, N, K, STRIDED, H, BM, BN, BK, GM,
                  LH, LU, scale, HAS_LORA, LORA_R, BLOCK_R)


def _row(x: Tensor, w: Tensor, sx: Tensor, sw: Tensor | None, bias: Tensor | None,
         mode: str, h: int, cache_dir: str | None, lora: tuple[Tensor, Tensor, float] | None = None,
         out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    dx = sw is None
    lh, lu, scale = lora if lora is not None else (None, None, 1.)
    m, n, k = check_inputs(x, w, sx, sw, bias, lh, lu, wt_mode=mode, dgrad=dx)
    check_scales(sx, sw, bias, m, n)
    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("out_dtype must be BF16 or FP16")
    if h not in (0, 32, 64) or n % (h or 1):
        raise ValueError("invalid output rotation")
    rank = 0
    if lora is not None:
        if any(t.ndim != 2 or t.dtype not in (torch.bfloat16, torch.float16, torch.float32) for t in (lh, lu)):
            raise ValueError("expected BF16, FP16 or FP32 LoRA matrices")
        rank = lh.size(1)
        if lh.size(0) != m or not 1 <= rank <= 64 or lu.shape != ((rank, n) if dx else (n, rank)):
            raise ValueError("invalid LoRA rank or matrix dimensions")
    block_r = max(16, triton.next_power_of_2(rank)) if rank else 0
    out = torch.empty((m, n), device=x.device, dtype=out_dtype)
    dtype_tag = "bf16" if out_dtype == torch.bfloat16 else "fp16"
    if m:
        def launch(cfg: Config) -> None:
            bm, bn, bk, warps, stages, gm, persistent = cfg
            count = triton.cdiv(m, bm) * triton.cdiv(n, bn)
            grid = min(count, _hardware(x.device)[2]) if persistent else count
            _row_kernel[(grid,)](x, w, sx, sw, bias, out, m, n, k, dx and mode == "none", h,
                                  bm, bn, bk, gm, persistent, lh, lu, None if scale == 1. else float(scale),
                                  rank > 0, rank, block_r, num_warps=warps, num_stages=stages)

        # Only the tuner sees the bucket. Grid, masks and epilogue use the real M and H.
        tune_m, tune_h = tuning_shape(m, h)
        key = ("triton_rowwise", "dx" if dx else "fwd", tune_m, n, k, mode, tune_h, str(sx.dtype),
               str(bias.dtype) if bias is not None else None)
        with torch.cuda.device(x.device):
            tune(x, key, rowwise_tuner_candidates(), launch, cache_dir,
                 fast_candidates=rowwise_fast_candidates(), out_dtype=dtype_tag)
    return out


def triton_rowwise_fwd(xq: Tensor, w: Tensor, sx: Tensor, sw: Tensor, bias: Tensor | None = None,
                       *, tuner_cache_dir: str | None = None,
                       out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    return _row(xq, w, sx, sw, bias, "none", 0, tuner_cache_dir, out_dtype=out_dtype)


def triton_rowwise_dgrad(dyq: Tensor, w: Tensor, sdy: Tensor, *, wt_mode: str = "none",
                         hadamard_group: int = 0, tuner_cache_dir: str | None = None,
                         out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """Quantize dY with col_scale=sw first. Pass [N,K] W or contiguous [K,N] W_T."""
    return _row(dyq, w, sdy, None, None, wt_mode, hadamard_group, tuner_cache_dir, out_dtype=out_dtype)


def triton_rowwise_fwd_lora(xq: Tensor, w: Tensor, sx: Tensor, sw: Tensor, bias: Tensor | None,
                            h: Tensor, u: Tensor, scale: float, *, tuner_cache_dir: str | None = None,
                            out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """Add scale * H @ up.T in the output registers."""
    return _row(xq, w, sx, sw, bias, "none", 0, tuner_cache_dir, (h, u, scale), out_dtype=out_dtype)


def triton_rowwise_dgrad_lora(dyq: Tensor, w: Tensor, sdy: Tensor, dh: Tensor, d: Tensor,
                              scale: float = 1., *, wt_mode: str = "none", hadamard_group: int = 0,
                              tuner_cache_dir: str | None = None,
                              out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """Add scale * dH @ down after the optional inverse rotation."""
    return _row(dyq, w, sdy, None, None, wt_mode, hadamard_group, tuner_cache_dir, (dh, d, scale),
                out_dtype=out_dtype)


@triton.jit
def _group_fwd(A, W, SX, SW, B, Y, M, N: tl.constexpr, K: tl.constexpr, G: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
    r, c = _tile(tl.program_id(0), M, N, BM, BN, GM)
    y = tl.full((BM, BN), 0, tl.float32)
    for t in range(K // G):
        part = tl.full((BM, BN), 0, tl.int32)
        for j in tl.static_range(G // BK):
            red = t * G + j * BK + tl.arange(0, BK)
            a = tl.load(A + r[:, None] * K + red[None, :], r[:, None] < M, 0)
            w = _load_w(W, c, red, N, K, False)
            part = tl.dot(a, w, part, out_dtype=tl.int32)
        sx = tl.load(SX + r * (K // G) + t, r < M, 0)
        sw = tl.load(SW + c * (K // G) + t, c < N, 0)
        y += part.to(tl.float32) * (sx[:, None] * sw[None, :])
    _store(Y, y, B, r, c, M, N)


@triton.jit
def _group_dx(DY, W, SW, Y, seed, M, N: tl.constexpr, K: tl.constexpr, G: tl.constexpr,
              STRIDED: tl.constexpr, IMMA: tl.constexpr, SR: tl.constexpr, H: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, GM: tl.constexpr):
    # Here N is the OUTPUT width. Each tile belongs to one original weight group.
    pid = tl.program_id(0)
    r, c = _tile(pid, M, N, BM, BN, GM)
    gm = tl.minimum(tl.cdiv(M, BM) - pid // ((N // BN) * GM) * GM, GM)
    group = ((pid % ((N // BN) * GM)) // gm) // (G // BN)
    y = tl.full((BM, BN), 0, tl.float32)
    for t in range(tl.cdiv(K, 64)):
        red = t * 64 + tl.arange(0, 64)
        off = r[:, None] * K + red[None, :]
        dy = tl.load(DY + off, (r[:, None] < M) & (red[None, :] < K), 0).to(tl.float32)
        s = tl.load(SW + red * (N // G) + group, red < K, 0)
        scaled = dy * s[None, :]
        w = _load_w(W, c, red, N, K, STRIDED)
        if IMMA:
            sd = tl.maximum(tl.max(tl.abs(scaled), 1), 1.e-12) / 127.0
            q = _round(scaled / sd[:, None], off, seed + group, SR)
            y += tl.dot(q, w, out_dtype=tl.int32).to(tl.float32) * sd[:, None]
        else:
            y = tl.dot(scaled, w.to(tl.float32), y, input_precision="ieee")
    _store(Y, _fwht_rows(y, BM, BN, H), None, r, c, M, N)


def _group_tiles(g: int, dx: bool, h: int) -> list[Config]:
    shapes = [(64, 32), (128, 32), (256, 32), (64, 64), (128, 64), (64, 128), (128, 128), (64, 256)]
    return [(bm, bn, min(g, 128), 8 if bm * bn >= 16384 or bm == 256 else 4, stages, gm)
            for bm, bn in shapes if not dx or h <= bn <= g
            for stages, gm in ((2, 4), (3, 8), (4, 4))]


def triton_groupwise_fwd(xq: Tensor, w: Tensor, sx: Tensor, sw: Tensor, bias: Tensor | None = None,
                         *, group_size: int = 128, tuner_cache_dir: str | None = None,
                         out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    m, n, k = check_inputs(xq, w, sx, sw, bias, wt_mode="none", dgrad=False)
    g = group_size
    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("out_dtype must be BF16 or FP16")
    if g not in GROUPS or k % g or sx.shape != (m, k // g) or sw.shape != (n, k // g):
        raise ValueError("invalid per-row group scales")
    if bias is not None and bias.shape != (n,):
        raise ValueError("bias must have length N")
    y = torch.empty((m, n), device=xq.device, dtype=out_dtype)
    dtype_tag = "bf16" if out_dtype == torch.bfloat16 else "fp16"

    def launch(cfg: Config) -> None:
        bm, bn, bk, warps, stages, gm = cfg
        grid = triton.cdiv(m, bm) * triton.cdiv(n, bn)
        _group_fwd[(grid,)](xq, w, sx, sw, bias, y, m, n, k, g, bm, bn, bk, gm,
                            num_warps=warps, num_stages=stages)

    if m:
        key = ("triton_groupwise", "fwd", tuning_shape(m)[0], n, k, "none", g, bias is not None)
        with torch.cuda.device(xq.device):
            tune(xq, key, _group_tiles(g, False, 0), launch, tuner_cache_dir, out_dtype=dtype_tag)
    return y


def triton_groupwise_dgrad(dy: Tensor, w: Tensor, sw: Tensor, *, group_size: int = 128,
                           wt_mode: str = "none", stochastic: bool = False, seed: int = 0,
                           quantize_dy: bool = False, hadamard_group: int = 0,
                           tuner_cache_dir: str | None = None, sr_mode: str = "fast_hash",
                           out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """Exact FP32 reduction by default. Training selects on-chip INT8 rounding of dY * sw per 64 lanes."""
    m, n, k = check_inputs(dy, w, sw, wt_mode=wt_mode, dgrad=True, dense=True)
    g, h = group_size, hadamard_group
    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("out_dtype must be BF16 or FP16")
    if g not in GROUPS or n % g or sw.shape != (k, n // g) or h not in (0, 32, 64) or h > g:
        raise ValueError("invalid weight groups or rotation")
    if stochastic and not quantize_dy:
        raise ValueError("stochastic rounding requires quantize_dy=True")
    sr = _sr_code(stochastic, sr_mode)
    y = torch.empty((m, n), device=dy.device, dtype=out_dtype)
    dtype_tag = "bf16" if out_dtype == torch.bfloat16 else "fp16"

    def launch(cfg: Config) -> None:
        bm, bn, _, warps, stages, gm = cfg
        grid = triton.cdiv(m, bm) * triton.cdiv(n, bn)
        _group_dx[(grid,)](dy, w, sw, y, seed, m, n, k, g, wt_mode == "none", quantize_dy, sr,
                           h, bm, bn, gm, num_warps=warps, num_stages=stages)

    if m:
        # Unlike rowwise, H constrains the legal groupwise BN candidates.
        key = ("triton_groupwise", "dx", tuning_shape(m)[0], n, k, wt_mode, g, quantize_dy, stochastic, h)
        with torch.cuda.device(dy.device):
            tune(dy, key, _group_tiles(g, True, h), launch, tuner_cache_dir, out_dtype=dtype_tag)
    return y
