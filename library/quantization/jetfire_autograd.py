"""First-order autograd reference for Jetfire-style linear layers."""
from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from .jetfire_block_int8 import (
    BlockInt8Tensor,
    _matrix_shape,
    _scale_dtype,
    block_int8_matmul,
    dequantize_block_int8_2d,
    quantize_block_int8_2d,
)


_MODES = ("forward_int8_backward_bf16", "bidirectional_int8")


def _dense_gradient_product(
    grad: torch.Tensor, packed: BlockInt8Tensor, output_dtype: torch.dtype,
) -> torch.Tensor:
    """Use FP32 unless the product overflows or the caller requests FP64."""
    compute_dtype = torch.float64 if torch.float64 in (grad.dtype, output_dtype) else torch.float32
    shape = _matrix_shape(packed.shape)
    with torch.autocast(device_type=grad.device.type, enabled=False):
        operand = dequantize_block_int8_2d(packed, dtype=compute_dtype).reshape(shape)
        result = grad.to(compute_dtype) @ operand
        if compute_dtype == torch.float32 and not torch.isfinite(result).all():
            operand = dequantize_block_int8_2d(packed, dtype=torch.float64).reshape(shape)
            result = grad.double() @ operand
    return result.to(output_dtype)


class JetfireLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, mode, scale_format, backward_scale_format, block_size):
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
        if x.ndim < 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
            raise ValueError("Expected x shaped (*, K) and weight shaped (N, K)")
        if x.device != weight.device:
            raise ValueError("x and weight must be on the same device")
        if bias is not None and (
            bias.shape != (weight.shape[0],) or bias.device != x.device
            or bias.layout != torch.strided or not bias.is_floating_point()
        ):
            raise ValueError("bias must be a dense floating tensor of shape (N,) on the input device")
        if backward_scale_format is None:
            backward_scale_format = scale_format
        _scale_dtype(backward_scale_format)
        packed_x = quantize_block_int8_2d(x, scale_format=scale_format, block_size=block_size)
        packed_weight = quantize_block_int8_2d(weight, scale_format=scale_format, block_size=block_size)
        result_dtype = torch.float64 if bias is not None else x.dtype
        result = block_int8_matmul(packed_x, packed_weight, transpose_right=True, dtype=result_dtype)
        if bias is not None:
            result = result + bias.to(result_dtype)
        needs_input, needs_weight, _ = ctx.needs_input_grad[:3]
        ctx.save_for_backward(
            packed_x.codes if needs_weight else None,
            packed_x.scales if needs_weight else None,
            packed_weight.codes if needs_input else None,
            packed_weight.scales if needs_input else None,
        )
        ctx.x_shape, ctx.weight_shape = packed_x.shape, packed_weight.shape
        ctx.x_dtype, ctx.weight_dtype = x.dtype, weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.mode, ctx.backward_scale_format, ctx.block_size = mode, backward_scale_format, block_size
        return result.to(x.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x_codes, x_scales, weight_codes, weight_scales = ctx.saved_tensors
        needs_input, needs_weight, needs_bias = ctx.needs_input_grad[:3]
        grad_x = grad_weight = grad_bias = None
        if needs_input or needs_weight:
            packed_x = BlockInt8Tensor(ctx.x_shape, x_codes, x_scales) if needs_weight else None
            packed_weight = BlockInt8Tensor(ctx.weight_shape, weight_codes, weight_scales) if needs_input else None
            if ctx.mode == "bidirectional_int8":
                packed_grad = quantize_block_int8_2d(
                    grad_output, scale_format=ctx.backward_scale_format, block_size=ctx.block_size,
                )
                if packed_weight is not None:
                    grad_x = block_int8_matmul(packed_grad, packed_weight, dtype=ctx.x_dtype)
                if packed_x is not None:
                    grad_weight = block_int8_matmul(packed_grad, packed_x, transpose_left=True, dtype=ctx.weight_dtype)
            else:
                grad_matrix = grad_output.reshape(_matrix_shape(tuple(grad_output.shape)))
                if packed_weight is not None:
                    grad_x = _dense_gradient_product(grad_matrix, packed_weight, ctx.x_dtype).reshape(ctx.x_shape)
                if packed_x is not None:
                    grad_weight = _dense_gradient_product(grad_matrix.T, packed_x, ctx.weight_dtype)
        if needs_bias:
            grad_matrix = grad_output.reshape(_matrix_shape(tuple(grad_output.shape)))
            sum_dtype = torch.float64 if torch.float64 in (grad_output.dtype, ctx.bias_dtype) else torch.float32
            grad_bias = grad_matrix.sum(dim=0, dtype=sum_dtype).to(ctx.bias_dtype)
        return grad_x, grad_weight, grad_bias, None, None, None, None


def jetfire_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    mode: str = "forward_int8_backward_bf16",
    scale_format: str = "fp32",
    backward_scale_format: str | None = None,
    block_size: int = 32,
) -> torch.Tensor:
    """Use packed INT8 forward operands and opt into INT8 backward products.

    The default backward normally performs FP32 products. In INT8 backward,
    the gradient scale format inherits scale_format unless overridden.
    """
    return JetfireLinearFunction.apply(x, weight, bias, mode, scale_format, backward_scale_format, block_size)
