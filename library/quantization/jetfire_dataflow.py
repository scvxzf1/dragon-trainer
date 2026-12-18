"""CPU reference dataflow contract for producer-fused Jetfire INT8 + LoRA bypass.

Models shared-input fan-out (quantize once across Q/K/V/Gate), fused nonlinear
producers (RMSNorm+AdaLN, SiTU-GLU, SwiGLU -> PreQuantizedBlockInt8), and
frozen-INT8-base + BF16-LoRA residual composition without touching CUDA.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from .jetfire_autograd import _dense_gradient_product
from .jetfire_block_int8 import (
    BlockInt8Tensor,
    _matrix_shape,
    _scale_dtype,
    block_int8_matmul,
    quantize_block_int8_2d,
)

_MODES = ("forward_int8_backward_bf16", "bidirectional_int8")


@dataclass(frozen=True)
class PreQuantizedBlockInt8:
    """Block-quantized activation packet carrying an autograd carrier for backward."""

    packed: BlockInt8Tensor
    dtype: torch.dtype
    scale_format: str
    block_size: int
    raw_fp: torch.Tensor | None
    _autograd_carrier: torch.Tensor


class _AttachPackedProducerFn(torch.autograd.Function):
    """Bridge packed INT8 dataflow gradients back to a pure-FP nonlinear producer."""

    @staticmethod
    def forward(ctx, y_fp: torch.Tensor, keep_raw: bool) -> torch.Tensor:
        ctx.keep_raw = keep_raw
        return y_fp.detach().clone()

    @staticmethod
    def backward(ctx, grad_carrier: torch.Tensor):
        return grad_carrier, None


def _pack_activation_packet(
    y_fp: torch.Tensor,
    *,
    scale_format: str,
    block_size: int,
    keep_raw_for_lora: bool,
) -> PreQuantizedBlockInt8:
    packed = quantize_block_int8_2d(
        y_fp.detach(), scale_format=scale_format, block_size=block_size
    )
    if keep_raw_for_lora:
        carrier = y_fp
        raw_fp: torch.Tensor | None = y_fp
    else:
        carrier = _AttachPackedProducerFn.apply(y_fp, False)
        raw_fp = None
    return PreQuantizedBlockInt8(
        packed=packed,
        dtype=y_fp.dtype,
        scale_format=scale_format,
        block_size=block_size,
        raw_fp=raw_fp,
        _autograd_carrier=carrier,
    )


def prequantize_shared_activation(
    x: torch.Tensor,
    *,
    scale_format: str = "e8m0",
    block_size: int = 32,
    keep_raw_for_lora: bool = True,
) -> PreQuantizedBlockInt8:
    """Quantize a shared BF16/FP32 activation once for multi-projection fan-out."""
    _scale_dtype(scale_format)
    return _pack_activation_packet(
        x, scale_format=scale_format, block_size=block_size, keep_raw_for_lora=keep_raw_for_lora
    )


def _ensure_packed_weight(
    weight: BlockInt8Tensor | torch.Tensor,
    *,
    scale_format: str,
    block_size: int,
) -> tuple[BlockInt8Tensor, torch.dtype]:
    if isinstance(weight, BlockInt8Tensor):
        return weight, torch.float32
    return quantize_block_int8_2d(weight.detach(), scale_format=scale_format, block_size=block_size), weight.dtype


class _JetfirePreQuantizedLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_carrier: torch.Tensor,
        x_packed: BlockInt8Tensor,
        weight_packed: BlockInt8Tensor,
        bias: torch.Tensor | None,
        mode: str,
        backward_scale_format: str,
        block_size: int,
    ) -> torch.Tensor:
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
        _scale_dtype(backward_scale_format)
        result_dtype = torch.float64 if bias is not None else x_carrier.dtype
        out = block_int8_matmul(x_packed, weight_packed, transpose_right=True, dtype=result_dtype)
        if bias is not None:
            out = out + bias.to(result_dtype)
        ctx.x_packed = x_packed
        ctx.weight_packed = weight_packed
        ctx.x_shape = x_packed.shape
        ctx.x_dtype = x_carrier.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.mode = mode
        ctx.backward_scale_format = backward_scale_format
        ctx.block_size = block_size
        return out.to(x_carrier.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        needs_x, _, _, needs_bias = ctx.needs_input_grad[:4]
        grad_x = grad_bias = None
        if needs_x:
            if ctx.mode == "bidirectional_int8":
                packed_grad = quantize_block_int8_2d(
                    grad_output, scale_format=ctx.backward_scale_format, block_size=ctx.block_size
                )
                grad_x = block_int8_matmul(packed_grad, ctx.weight_packed, dtype=ctx.x_dtype)
            else:
                grad_mat = grad_output.reshape(_matrix_shape(tuple(grad_output.shape)))
                grad_x = _dense_gradient_product(
                    grad_mat, ctx.weight_packed, ctx.x_dtype
                ).reshape(ctx.x_shape)
        if needs_bias:
            grad_mat = grad_output.reshape(_matrix_shape(tuple(grad_output.shape)))
            sum_dtype = torch.float64 if torch.float64 in (grad_output.dtype, ctx.bias_dtype) else torch.float32
            grad_bias = grad_mat.sum(dim=0, dtype=sum_dtype).to(ctx.bias_dtype)
        return grad_x, None, None, grad_bias, None, None, None


def jetfire_prequantized_linear(
    x_or_prequant: torch.Tensor | PreQuantizedBlockInt8,
    weight: BlockInt8Tensor | torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    mode: str = "bidirectional_int8",
    scale_format: str = "e8m0",
    backward_scale_format: str = "fp32",
    block_size: int = 32,
) -> torch.Tensor:
    """Run frozen-base INT8 linear consuming a PreQuantizedBlockInt8 without re-quantizing."""
    if isinstance(x_or_prequant, PreQuantizedBlockInt8):
        carrier = x_or_prequant._autograd_carrier
        x_packed = x_or_prequant.packed
        eff_block_size = x_or_prequant.block_size
        eff_scale_fmt = x_or_prequant.scale_format
    else:
        carrier = x_or_prequant
        x_packed = quantize_block_int8_2d(
            x_or_prequant.detach(), scale_format=scale_format, block_size=block_size
        )
        eff_block_size = block_size
        eff_scale_fmt = scale_format
    w_packed, _ = _ensure_packed_weight(
        weight, scale_format=eff_scale_fmt, block_size=eff_block_size
    )
    return _JetfirePreQuantizedLinearFn.apply(
        carrier, x_packed, w_packed, bias, mode, backward_scale_format, eff_block_size
    )


def ref_rms_norm_mod(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference RMSNorm + AdaLN modulation matching MOSS/DiT precision semantics."""
    x_f32 = x.float()
    normed = (x_f32 * torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)
    normed = normed * norm_weight
    if scale.ndim == 2:
        scale = scale[:, None, :]
    if shift.ndim == 2:
        shift = shift[:, None, :]
    return (normed * (1.0 + scale) + shift).to(x.dtype)


def ref_fused_rms_norm_mod_int8(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    eps: float = 1e-6,
    scale_format: str = "e8m0",
    block_size: int = 32,
    keep_raw_for_lora: bool = True,
) -> PreQuantizedBlockInt8:
    """CPU reference for fused RMSNorm + AdaLN -> PreQuantizedBlockInt8 output."""
    y = ref_rms_norm_mod(x, norm_weight, scale, shift, eps=eps)
    return _pack_activation_packet(
        y, scale_format=scale_format, block_size=block_size, keep_raw_for_lora=keep_raw_for_lora
    )


def ref_situ_glu(x_up_gate: torch.Tensor) -> torch.Tensor:
    """MOSS SiTU-GLU reference matching ``library/models/moss_image/math.py::_situ``."""
    hidden, gate = x_up_gate.chunk(2, dim=-1)
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def ref_fused_situ_glu_int8(
    x_up_gate: torch.Tensor,
    *,
    scale_format: str = "e8m0",
    block_size: int = 32,
    keep_raw_for_lora: bool = True,
) -> PreQuantizedBlockInt8:
    """CPU reference for fused SiTU-GLU -> PreQuantizedBlockInt8 output."""
    y = ref_situ_glu(x_up_gate)
    return _pack_activation_packet(
        y, scale_format=scale_format, block_size=block_size, keep_raw_for_lora=keep_raw_for_lora
    )


def ref_fused_swiglu_int8(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    scale_format: str = "e8m0",
    block_size: int = 32,
    keep_raw_for_lora: bool = True,
) -> PreQuantizedBlockInt8:
    """CPU reference for fused SwiGLU (silu(gate) * up) -> PreQuantizedBlockInt8 output."""
    y = (F.silu(gate.float()) * up.float()).to(gate.dtype)
    return _pack_activation_packet(
        y, scale_format=scale_format, block_size=block_size, keep_raw_for_lora=keep_raw_for_lora
    )


def apply_lora_with_prequantized_base(
    prequant: PreQuantizedBlockInt8,
    base_weight: BlockInt8Tensor | torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    *,
    scaling: float = 1.0,
    bias: torch.Tensor | None = None,
    mode: str = "bidirectional_int8",
    backward_scale_format: str = "fp32",
) -> torch.Tensor:
    """Compose frozen INT8 base output with BF16/FP32 LoRA bypass on shared input."""
    base_out = jetfire_prequantized_linear(
        prequant,
        base_weight,
        bias=bias,
        mode=mode,
        backward_scale_format=backward_scale_format,
    )
    if prequant.raw_fp is None:
        raise ValueError("LoRA bypass requires PreQuantizedBlockInt8 created with keep_raw_for_lora=True")
    lora_out = F.linear(F.linear(prequant.raw_fp, lora_a), lora_b)
    return base_out + lora_out * scaling
