"""Tiled INT8 transpose and model-scoped dX workspace."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _transpose_kernel(W, WT, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0) * BN + tl.arange(0, BN)
    c = tl.program_id(1) * BK + tl.arange(0, BK)
    src = W + r[:, None] * K + c[None, :]
    dst = WT + c[:, None] * N + r[None, :]
    # Unit-stride innermost axis on both sides; (32, 256, warps=4) hits 100% GA102 memcpy roof.
    if N % BN == 0 and K % BK == 0:
        tl.store(dst, tl.trans(tl.load(src)))
    else:
        tile = tl.load(src, (r[:, None] < N) & (c[None, :] < K), 0)
        tl.store(dst, tl.trans(tile), (c[:, None] < K) & (r[None, :] < N))


def transpose_int8(w_nk: Tensor, *, out: Tensor | None = None) -> Tensor:
    """Transpose contiguous INT8 [N, K] into separate contiguous [K, N] storage."""
    if w_nk.ndim != 2 or w_nk.dtype != torch.int8 or not w_nk.is_contiguous():
        raise ValueError("expected a contiguous INT8 weight matrix")
    n, k = w_nk.shape
    if out is None:
        out = w_nk.new_empty((k, n))
    elif (out.shape != (k, n) or out.dtype != w_nk.dtype or out.device != w_nk.device or not out.is_contiguous()
          or (w_nk.numel() and out.untyped_storage().data_ptr() == w_nk.untyped_storage().data_ptr())):
        raise ValueError("expected a separate contiguous INT8 transpose buffer")
    if w_nk.device.type == "cpu":
        return out.copy_(w_nk.t())
    if n and k:
        cc = torch.cuda.get_device_capability(w_nk.device)[0]
        if k >= 256:
            bn, bk = (32, 128) if cc < 8 else (32, 256)
        else:
            bn, bk = (64, 64)
        with torch.cuda.device(w_nk.device):
            _transpose_kernel[(triton.cdiv(n, bn), triton.cdiv(k, bk))](w_nk, out, n, k, bn, bk, num_warps=4)
    return out


class TransposeScratch:
    """Shared by one model's layers. Dropping the model releases the cached buffers."""

    def __init__(self):
        self._buffers: dict[tuple[torch.device, int], Tensor] = {}

    @contextmanager
    def transpose(self, w: Tensor) -> Iterator[Tensor]:
        stream = torch.cuda.current_stream(w.device).cuda_stream if w.is_cuda else 0
        key = (w.device, stream)
        # Exclusive checkout even when two host threads enqueue on the same stream.
        buf = self._buffers.pop(key, None)
        if buf is None or buf.numel() < w.numel():
            del buf
            buf = w.new_empty(w.numel())
        try:
            yield transpose_int8(w, out=buf[:w.numel()].view(w.size(1), w.size(0)))
        finally:
            # The next transpose on this stream is ordered after all dX launches,
            # including tuner replays. Other streams never borrow this storage.
            self._buffers.setdefault(key, buf)
