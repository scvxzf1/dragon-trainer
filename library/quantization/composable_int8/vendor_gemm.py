"""Vendor baseline with an intentional INT32 HBM round trip."""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ._cublaslt import cublaslt_probe_and_bench
from ._tuning import check_inputs, check_scales
from .quant import _fwht
from .triton_gemm import _fwht_rows

__all__ = [
    "int_mm_fwd", "int_mm_dgrad", "int_mm_fwd_lora", "int_mm_dgrad_lora",
    "cublaslt_int8_fwd", "cublaslt_int8_dgrad", "cublaslt_int8_fwd_lora", "cublaslt_int8_dgrad_lora",
    "cublaslt_probe_and_bench",
]


@triton.jit
def _epilogue(A, SX, SW, Bias, Y, N: tl.constexpr, H: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1) * B + tl.arange(0, B)
    off = row * N + c
    y = tl.load(A + off, c < N, 0).to(tl.float32) * tl.load(SX + row)
    if SW is not None:
        y *= tl.load(SW + c, c < N, 0)
    if Bias is not None:
        y += tl.load(Bias + c, c < N, 0).to(tl.float32)
    tl.store(Y + off, _fwht(y, B, H).to(Y.dtype.element_ty), c < N)


@triton.jit
def _epi_2d_lora(
    A, SX, SW, B, Y, M, N: tl.constexpr, H: tl.constexpr,
    LH, LU, scale, HAS_LORA: tl.constexpr, LORA_R: tl.constexpr, BLOCK_R: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, USE_DOT: tl.constexpr,
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    cn = tl.program_id(1) * BN + tl.arange(0, BN)
    rm_ok = rm < M
    cn_ok = cn < N
    mask = rm_ok[:, None] & cn_ok[None, :]
    # Stream INT32 accumulator through L2 once so small LoRA factors stay L2-resident.
    y = tl.load(A + rm[:, None] * N + cn[None, :], mask, 0, eviction_policy="evict_first").to(tl.float32)
    y *= tl.load(SX + rm, rm_ok, 0)[:, None]
    if SW is not None:
        y *= tl.load(SW + cn, cn_ok, 0)[None, :]
    y = _fwht_rows(y, BM, BN, H)
    if HAS_LORA:
        # Caller supplies LU in unit-stride [R, N] layout for both fwd and dX.
        if USE_DOT:
            rr = tl.arange(0, BLOCK_R)
            h = tl.load(LH + rm[:, None] * LORA_R + rr[None, :],
                        rm_ok[:, None] & (rr[None, :] < LORA_R), 0, eviction_policy="evict_last").to(Y.dtype.element_ty)
            u = tl.load(LU + rr[:, None] * N + cn[None, :],
                        (rr[:, None] < LORA_R) & cn_ok[None, :], 0, eviction_policy="evict_last").to(Y.dtype.element_ty)
            if scale is None:
                y = tl.dot(h, u, y, out_dtype=tl.float32)
            else:
                y += scale * tl.dot(h, u, out_dtype=tl.float32)
        else:
            acc_l = tl.zeros((BM, BN), dtype=tl.float32)
            for r in tl.static_range(0, LORA_R):
                hv = tl.load(LH + rm * LORA_R + r, rm_ok, 0, eviction_policy="evict_last").to(tl.float32)
                uv = tl.load(LU + r * N + cn, cn_ok, 0, eviction_policy="evict_last").to(tl.float32)
                acc_l += hv[:, None] * uv[None, :]
            if scale is None:
                y += acc_l
            else:
                y += scale * acc_l
    if B is not None:
        y += tl.load(B + cn, cn_ok, 0).to(tl.float32)[None, :]
    tl.store(Y + rm[:, None] * N + cn[None, :], y.to(Y.dtype.element_ty), mask, eviction_policy="evict_first")


def _run(x: Tensor, w: Tensor, sx: Tensor, sw: Tensor | None, bias: Tensor | None,
         mode: str, h: int, out_dtype: torch.dtype = torch.bfloat16, *, use_cublaslt: bool = False,
         lora: tuple[Tensor, Tensor, float] | None = None) -> Tensor:
    dx = sw is None
    lh, lu, scale = lora if lora is not None else (None, None, 1.)
    m, n, k = check_inputs(x, w, sx, sw, bias, lh, lu, wt_mode=mode, dgrad=dx)
    check_scales(sx, sw, bias, m, n)
    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("out_dtype must be BF16 or FP16")
    if n % 8 or k % 8 or h not in (0, 32, 64) or n % (h or 1):
        raise ValueError("int_mm requires aligned dimensions and compatible Hadamard groups")
    rank = 0
    if lora is not None:
        if any(t.ndim != 2 or t.dtype not in (torch.bfloat16, torch.float16, torch.float32) for t in (lh, lu)):
            raise ValueError("expected BF16, FP16 or FP32 LoRA matrices")
        rank = lh.size(1)
        if lh.size(0) != m or not 1 <= rank <= 64 or lu.shape != ((rank, n) if dx else (n, rank)):
            raise ValueError("invalid LoRA rank or matrix dimensions")
    y = torch.empty((m, n), dtype=out_dtype, device=x.device)
    if m:
        with torch.cuda.device(x.device):
            if use_cublaslt:
                from ._cublaslt_runner import cublaslt_i32_mm
                trans_a = not (dx and mode == "none")
                acc = cublaslt_i32_mm(x, w, trans_a=trans_a)
            else:
                padded = max(24, triton.cdiv(m, 8) * 8)
                a = x if padded == m else torch.nn.functional.pad(x, (0, 0, 0, padded - m))
                # No persistent transpose for 'none'. ATen chooses the vendor layout.
                b = w if dx and mode == "none" else w.t()
                acc = torch._int_mm(a, b)
            if lora is not None:
                block_r = max(16, triton.next_power_of_2(rank))
                # Pre-transpose small fwd [N, R] -> [R, N] for unit-stride coalesced epilogue loads.
                lu_rn = lu if dx else lu.t().contiguous()
                use_dot = rank <= 16
                bm, bn, warps = (16, 128, 4) if use_dot else (64, 128, 8)
                grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
                _epi_2d_lora[grid](
                    acc, sx, sw, bias, y, m, n, h, lh, lu_rn, None if scale == 1. else float(scale),
                    True, rank, block_r, bm, bn, use_dot, num_warps=warps,
                )
            else:
                _epilogue[(m, triton.cdiv(n, 1024))](acc, sx, sw, bias, y, n, h, 1024)
    return y


def int_mm_fwd(xq: Tensor, w: Tensor, sx: Tensor, sw: Tensor, bias: Tensor | None = None,
               *, out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    return _run(xq, w, sx, sw, bias, "none", 0, out_dtype=out_dtype)


def int_mm_dgrad(dyq: Tensor, w: Tensor, sdy: Tensor, *, wt_mode: str = "none",
                 hadamard_group: int = 0, out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """As for Triton dX, s_w has already been absorbed into dY."""
    return _run(dyq, w, sdy, None, None, wt_mode, hadamard_group, out_dtype=out_dtype)


def int_mm_fwd_lora(xq: Tensor, w: Tensor, sx: Tensor, sw: Tensor, bias: Tensor | None,
                    h: Tensor, u: Tensor, scale: float, *, out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    return _run(xq, w, sx, sw, bias, "none", 0, out_dtype=out_dtype, lora=(h, u, scale))


def int_mm_dgrad_lora(dyq: Tensor, w: Tensor, sdy: Tensor, dh: Tensor, d: Tensor, scale: float = 1.,
                      *, wt_mode: str = "none", hadamard_group: int = 0,
                      out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    return _run(dyq, w, sdy, None, None, wt_mode, hadamard_group, out_dtype=out_dtype, lora=(dh, d, scale))


def cublaslt_int8_fwd(xq: Tensor, w: Tensor, sx: Tensor, sw: Tensor, bias: Tensor | None = None,
                      *, out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    return _run(xq, w, sx, sw, bias, "none", 0, out_dtype=out_dtype, use_cublaslt=True)


def cublaslt_int8_dgrad(dyq: Tensor, w: Tensor, sdy: Tensor, *, wt_mode: str = "prepacked",
                        hadamard_group: int = 0, out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """Turing cuBLASLt INT8 requires TN layout (wt_mode='prepacked' or 'scratch')."""
    return _run(dyq, w, sdy, None, None, wt_mode, hadamard_group, out_dtype=out_dtype, use_cublaslt=True)


def cublaslt_int8_fwd_lora(xq: Tensor, w: Tensor, sx: Tensor, sw: Tensor, bias: Tensor | None,
                           h: Tensor, u: Tensor, scale: float, *,
                           out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    return _run(xq, w, sx, sw, bias, "none", 0, out_dtype=out_dtype, use_cublaslt=True, lora=(h, u, scale))


def cublaslt_int8_dgrad_lora(dyq: Tensor, w: Tensor, sdy: Tensor, dh: Tensor, d: Tensor, scale: float = 1.,
                             *, wt_mode: str = "prepacked", hadamard_group: int = 0,
                             out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    return _run(dyq, w, sdy, None, None, wt_mode, hadamard_group, out_dtype=out_dtype,
                use_cublaslt=True, lora=(dh, d, scale))
