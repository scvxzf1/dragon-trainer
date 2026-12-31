"""Ordered, single-launch accumulation of shared-input gradients."""
from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl


@triton.jit
def fused_add_chain_fp16(grads, out, n, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    acc = tl.load(grads[0] + offsets, mask, other=0)
    for i in tl.static_range(1, len(grads)):
        g = tl.load(grads[i] + offsets, mask, other=0)
        # Each binary add has its own rounding point, including on pre-SM80 BF16.
        acc = (acc.to(tl.float32) + g.to(tl.float32)).to(out.dtype.element_ty)
    tl.store(out + offsets, acc, mask)


def fused_add_chain_cuda(grads: Sequence[torch.Tensor]) -> torch.Tensor:
    """Add in argument order, preserving eager rounding and higher-order gradients."""
    if not grads:
        raise ValueError("Expected at least one gradient")
    first = grads[0]
    if (
        3 <= len(grads) <= 6 and first.is_cuda and first.numel() > 0
        and first.dtype in (torch.float16, torch.bfloat16)
        and all(g.device == first.device and g.dtype == first.dtype and g.shape == first.shape
                and g.is_contiguous() for g in grads)
        and not (torch.is_grad_enabled() and any(g.requires_grad for g in grads))
    ):
        out = torch.empty_like(first)
        block = 1024
        with torch.cuda.device(first.device):
            fused_add_chain_fp16[(triton.cdiv(first.numel(), block),)](tuple(grads), out, first.numel(), block)
        return out

    acc = first
    for g in grads[1:]:
        acc = acc + g
    return acc


class _SharedInputFanoutFn(torch.autograd.Function):
    """Give every gradient edge its own slot, in backward accumulation order."""

    @staticmethod
    def forward(ctx, x, n_outputs):
        ctx.set_materialize_grads(False)
        return tuple(x.view_as(x) for _ in range(n_outputs))

    @staticmethod
    def backward(ctx, *grads):
        active = tuple(g for g in grads if g is not None)
        if not active:
            return None, None
        if len(active) == 1:
            return active[0], None
        if len(active) == 2:
            return active[0] + active[1], None
        return fused_add_chain_cuda(active), None
