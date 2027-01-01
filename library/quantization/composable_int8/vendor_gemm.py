"""Vendor baseline with an intentional INT32 HBM round trip."""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ._cublaslt import cublaslt_probe_and_bench
from ._tuning import check_inputs, check_scales
from .quant import _fwht

__all__ = ["int_mm_fwd", "int_mm_dgrad", "cublaslt_probe_and_bench"]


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
    tl.store(Y + off, _fwht(y, B, H).to(tl.bfloat16), c < N)


def _run(x: Tensor, w: Tensor, sx: Tensor, sw: Tensor | None, bias: Tensor | None,
         mode: str, h: int) -> Tensor:
    dx = sw is None
    m, n, k = check_inputs(x, w, sx, sw, bias, wt_mode=mode, dgrad=dx)
    check_scales(sx, sw, bias, m, n)
    if n % 8 or k % 8 or h not in (0, 32, 64) or n % (h or 1):
        raise ValueError("int_mm requires aligned dimensions and compatible Hadamard groups")
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m:
        with torch.cuda.device(x.device):
            padded = max(24, triton.cdiv(m, 8) * 8)
            a = x if padded == m else torch.nn.functional.pad(x, (0, 0, 0, padded - m))
            # No persistent transpose for 'none'. ATen chooses the vendor layout.
            b = w if dx and mode == "none" else w.t()
            acc = torch._int_mm(a, b)
            _epilogue[(m, triton.cdiv(n, 1024))](acc, sx, sw, bias, y, n, h, 1024)
    return y


def int_mm_fwd(xq: Tensor, w: Tensor, sx: Tensor, sw: Tensor, bias: Tensor | None = None) -> Tensor:
    return _run(xq, w, sx, sw, bias, "none", 0)


def int_mm_dgrad(dyq: Tensor, w: Tensor, sdy: Tensor, *, wt_mode: str = "none",
                 hadamard_group: int = 0) -> Tensor:
    """As for Triton dX, s_w has already been absorbed into dY."""
    return _run(dyq, w, sdy, None, None, wt_mode, hadamard_group)
