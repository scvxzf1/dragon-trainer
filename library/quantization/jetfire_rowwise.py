"""Per-token equalization for bias-free Jetfire projections with large row outliers."""
from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from .jetfire_triton import _INT8_BACKWARD, _autocast_linear_input, _linear_quantize


def row_scale(x: torch.Tensor) -> torch.Tensor:
    """Normalize nonzero row peaks to [0.5, 1) using exact powers of two."""
    low, high = torch.aminmax(x.detach(), dim=-1, keepdim=True)
    peak = torch.maximum(-low, high).float()
    # frexp(0) has exponent zero. Keep the factor and its reciprocal finite.
    limit = 14 if x.dtype == torch.float16 else 126
    exponent = torch.frexp(peak).exponent.clamp(-limit, limit)
    return torch.ldexp(torch.ones_like(peak), exponent).to(x.dtype)


def swiglu_row_scale(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    from library import ops

    scale = row_scale(ops.fused_swiglu(gate.detach(), up.detach()))
    # A closed gate can hide a large up value. Do not overflow it while
    # normalizing the other channels before the fused SwiGLU producer.
    low, high = torch.aminmax(up.detach(), dim=-1, keepdim=True)
    limit = 15 if up.dtype == torch.float16 else 127
    floor = torch.maximum(-low, high).float() * (2.0 ** -limit)
    return torch.maximum(scale, torch.exp2(floor.log2().ceil()).to(up.dtype))


class _RowwiseLinear(torch.autograd.Function):
    """Use independent row ranges for X and dY, retaining the packed GEMMs."""

    @staticmethod
    def forward(ctx, x, codes, scales, x_format, pack, mode, backward_format, stochastic):
        weight = pack().to(x.device)
        ctx.pack = pack  # Reacquire the live slot after a block-swap wait.
        ctx.mode, ctx.backward_format, ctx.stochastic = mode, backward_format, stochastic
        scale = None
        if codes is None:
            x_format = weight.scale_format
            scale = row_scale(x)
            packed = _linear_quantize(x / scale, scale_format=x_format)
            codes, scales = packed.codes, packed.scales
        result = torch.ops.dragon_jetfire.prequantized_linear_forward.default(
            x, codes, scales, weight.codes, weight.scales, None, None, *weight.shape,
            x_format, weight.scale_format, mode, backward_format, stochastic,
        )
        # Fused producers have already balanced the input and restore the scale
        # outside this function. Their floating carrier can be uninitialized.
        return result if scale is None else result * scale

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        weight = ctx.pack().to(dy.device)
        if ctx.mode == _INT8_BACKWARD:
            scale = row_scale(dy)
            dy = dy / scale
        dx = torch.ops.dragon_jetfire.linear_backward.default(
            dy, weight.codes, weight.scales, None, *weight.shape, weight.scale_format,
            ctx.mode, ctx.backward_format, ctx.stochastic,
        )
        if ctx.mode == _INT8_BACKWARD:
            dx = dx * scale
        return (dx,) + (None,) * 7


def rowwise_linear(x, pack, mode, backward_format, stochastic, *, codes=None, scales=None, x_format=None):
    if codes is None:
        x = _autocast_linear_input(x)
    return _RowwiseLinear.apply(x, codes, scales, x_format, pack, mode, backward_format, stochastic)
