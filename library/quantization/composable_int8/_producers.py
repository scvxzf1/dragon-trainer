"""MOSS producer autograd. One carrier for LoRA, codes and scales for the base."""
from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from typing import Iterator

import torch
import triton
from torch import Tensor, nn

from ._linear import Options, _prequant
from .quant import _launch_rows, _square


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scale, shift, ids, dtype, opt):
        x, weight = x.contiguous(), weight.contiguous()
        scale, shift = scale.contiguous(), shift.contiguous()
        ids = ids.contiguous() if ids is not None else None
        rows = x.flatten(0, -2)
        stats = torch.empty(rows.size(0), device=x.device, dtype=torch.float32)
        y = torch.empty_like(x, dtype=dtype)
        q, s = _launch_rows(rows, weight=weight, mod=scale, shift=shift, tokens=x.size(1), ids=ids,
                            carrier=y, stats=stats, hadamard_group=opt.hadamard_group, group=opt.group)
        ctx.save_for_backward(x, weight, scale, shift, ids, stats)
        ctx.mark_non_differentiable(q, s)
        ctx.set_materialize_grads(False)
        return y, q, s

    @staticmethod
    def backward(ctx, dy, _dq, _ds):
        from library.ops.norm_mod import _norm_mod_bwd_dx, _partial, _sum_mod, _sum_weight

        x, w, scale, shift, ids, stats = ctx.saved_tensors
        rows, dim = x.flatten(0, -2).shape
        dy = dy.contiguous()
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        dw = _partial(x, ctx.needs_input_grad[1])
        ds = _partial(x, ctx.needs_input_grad[2])
        with torch.cuda.device(x.device):
            _norm_mod_bwd_dx[(rows,)](
                x, w, None, scale, ids, stats, dy, dx, dw, None, ds, None, None, None, None, None,
                dim, triton.next_power_of_2(dim), x.size(1), True, 0.0, 1.0, False, False, num_warps=4,
            )
        dshift = _sum_mod(dy, shift.shape, shift.dtype, ids) if ctx.needs_input_grad[3] else None
        return dx, _sum_weight(dw, w), _sum_mod(ds, scale.shape, scale.dtype, ids), dshift, None, None, None


class _SiTU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, combined: Tensor, opt: Options):
        combined = combined.contiguous()
        up, gate = combined.flatten(0, -2).chunk(2, -1)
        m, k = up.shape
        y = torch.empty((*combined.shape[:-1], k), device=up.device, dtype=up.dtype)
        if opt.square:
            q = torch.empty_like(gate, dtype=torch.int8, memory_format=torch.contiguous_format)
            s = torch.empty((triton.cdiv(m, 32), k // 32), device=up.device, dtype=torch.float32)
            with torch.cuda.device(up.device):
                _square[tuple(s.shape)](gate, q, s, 0, m, k, False, True, up, y)
        else:
            q, s = _launch_rows(gate, up=up, carrier=y, group=opt.group, hadamard_group=opt.hadamard_group)
        ctx.save_for_backward(combined)
        ctx.mark_non_differentiable(q, s)
        ctx.set_materialize_grads(False)
        return y, q, s

    @staticmethod
    def backward(ctx, dy, _dq, _ds):
        from library.ops.activations import _FusedSituGLU
        return _FusedSituGLU.backward(ctx, dy), None


@contextmanager
def _consume(y: Tensor, q: Tensor, s: Tensor) -> Iterator[Tensor]:
    token = _prequant.set((y, (q, s)))
    try:
        yield y
    finally:
        _prequant.reset(token)


def norm(x: Tensor, module: nn.Module, scale: Tensor, shift: Tensor, ids: Tensor | None,
         dtype: torch.dtype, opt: Options) -> tuple[Tensor, Tensor, Tensor]:
    if x.is_cuda and not opt.square:
        return _Norm.apply(x, module.weight, scale, shift, ids, dtype, opt)
    # Square K32 reduces across 32 tokens. Keep real RMSNorm, then pack once for all QKV.
    y = module(x)
    if ids is None:
        y = y * (1 + scale[:, None]) + shift[:, None]
    else:
        y = y * (1 + scale[ids.long()]) + shift[ids.long()]
    y = y.to(dtype)
    return y, *opt.pack(y.flatten(0, -2))


def situ(combined: Tensor, opt: Options) -> tuple[Tensor, Tensor, Tensor]:
    if combined.is_cuda:
        return _SiTU.apply(combined, opt)
    up, gate = combined.float().chunk(2, -1)
    y = ((4 * (gate / 4).tanh() * gate.sigmoid()) * (25 * (up / 25).tanh())).to(combined.dtype)
    return y, *opt.pack(y.flatten(0, -2))


def _unsupported(block: nn.Module) -> str | None:
    if type(block).__module__ != "library.models.moss_image.math" or type(block).__name__ != "_Block":
        return "not a native MOSS joint block"
    if any(name in vars(block) for name in ("forward", "_forward", "_forward_packed", "_qkv", "_ffn_input")):
        return "custom block forward"
    from library.models.moss_image.math import _plain_norm
    if not all(_plain_norm(n) for n in (block.norm1, block.norm2)):
        return "custom RMSNorm or attached norm hooks"
    for name in ("q", "k", "v", "ffn_up_gate", "ffn_down"):
        layer = block.proj[name]
        if not hasattr(layer, "_ci8_w"):
            return f"{name} is not a packed consumer"
        if layer._forward_pre_hooks or layer._backward_hooks or layer._backward_pre_hooks:
            return f"{name} has hooks that may replace the input"
    return None


def bind_producers(blocks: Iterable[nn.Module], opt: Options) -> tuple[int, int, tuple[str, ...]]:
    """Report producer sites, not consumer projections. Q/K/V share one site."""
    from ._moss_block import make_forward

    fused, reasons = 0, []
    for i, block in enumerate(blocks):
        reason = _unsupported(block)
        if reason:
            reasons.extend(f"layer {i} {site}: {reason}" for site in ("norm1", "norm2", "SiTU"))
            continue
        block.forward = make_forward(block, opt)
        if opt.square:
            reasons.extend(f"layer {i} {site}: 32x32 scales reduce across rows" for site in ("norm1", "norm2"))
            fused += 1
        else:
            fused += 3
    return fused, len(reasons), tuple(reasons)
