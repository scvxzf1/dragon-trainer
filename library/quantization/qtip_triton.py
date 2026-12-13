"""First-order CUDA Linear for a frozen, one-sided QTIP 1MAD payload."""
from __future__ import annotations

from functools import lru_cache
from collections.abc import Callable
import os
import threading

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn.functional import pad

from ._hybrid_spec import ceil_div
from library.runtime.block_swap_payload import BlockSwapManagedTensor
from .qtip_linear import QtipReferenceLinear, _SWAP_CODES
from .qtip_trellis import QtipConfig, QtipTrellisTensor, _hadamard_signs, estimate_qtip_bytes, quantize_qtip_trellis


_BLOCK = 64
_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_FUSED_STATS = {"fused_calls": 0, "fallback_calls": 0}
_FUSED_STATS_LOCK = threading.Lock()


def qtip_fused_inference_mode() -> str:
    value = os.environ.get("DRAGON_QTIP_FUSED_INFERENCE", "auto").strip().lower()
    aliases = {"1": "on", "true": "on", "0": "off", "false": "off"}
    value = aliases.get(value, value)
    if value not in ("auto", "on", "off"):
        raise ValueError("DRAGON_QTIP_FUSED_INFERENCE must be auto, on/1/true, or off/0/false")
    return value


def reset_qtip_fused_inference_stats() -> None:
    with _FUSED_STATS_LOCK:
        _FUSED_STATS.update(fused_calls=0, fallback_calls=0)


def get_qtip_fused_inference_stats() -> dict[str, int]:
    with _FUSED_STATS_LOCK:
        return dict(_FUSED_STATS)


def _count_fused_stat(key: str) -> None:
    with _FUSED_STATS_LOCK:
        _FUSED_STATS[key] += 1


_AUTO_FUSED_MAX_M = 128


def _should_use_fused_qtip_inference(x_2d: torch.Tensor, qweight: QtipTrellisTensor, mode: str) -> bool:
    if mode == "off":
        return False
    if mode == "on":
        return True
    return qweight.config.bits == 4 and x_2d.shape[0] <= _AUTO_FUSED_MAX_M


def _qweight_to_device(qweight: QtipTrellisTensor, device: torch.device) -> QtipTrellisTensor:
    if qweight.scales.device == device:
        return qweight
    return QtipTrellisTensor(qweight.shape, qweight.packed_codes.to(device), qweight.scales.to(device), qweight.config)


def _packed_for_input(
    module: nn.Module, pack: Callable[[], QtipTrellisTensor], device: torch.device,
) -> QtipTrellisTensor | Callable[[], QtipTrellisTensor]:
    payload = module._modules.get(_SWAP_CODES)
    if isinstance(payload, BlockSwapManagedTensor):
        if payload._block_swap_placement_active:
            return lambda: _qweight_to_device(pack(), device)
        return _qweight_to_device(pack(), device)
    return pack()


def _check_config(config: QtipConfig) -> None:
    if (
        not isinstance(config, QtipConfig) or config.V != 1 or config.decoder_mode != "1mad"
        or config.two_sided or config.hadamard_block_size != _BLOCK
        or config.bits not in (2, 3, 4) or not config.bits <= config.L <= 12
    ):
        raise ValueError("QTIP Triton requires one-sided 1mad, V=1, block size 64 and 2/3/4 <= L <= 12")


def _check_qweight(qweight: QtipTrellisTensor) -> None:
    _check_config(qweight.config)
    sizes = estimate_qtip_bytes(qweight.shape, qweight.config)
    codes, scales = qweight.packed_codes, qweight.scales
    if codes.shape != (sizes["code_bytes"],) or codes.dtype != torch.uint8 or not codes.is_contiguous():
        raise ValueError("Expected contiguous uint8 packed_codes matching the QTIP shape and config")
    if scales.shape != (sizes["scale_bytes"] // 4,) or scales.dtype != torch.float32 or not scales.is_contiguous():
        raise ValueError("Expected contiguous FP32 scales matching the QTIP block count")
    if codes.device != scales.device:
        raise ValueError("packed_codes and scales must share a device")


def _check_bias(bias: torch.Tensor | None, qweight: QtipTrellisTensor) -> None:
    if bias is not None and (
        bias.shape != (qweight.shape[0],) or bias.dtype not in _FLOAT_DTYPES
        or bias.device != qweight.scales.device or bias.layout != torch.strided
    ):
        raise ValueError("bias must be a dense BF16, FP16 or FP32 vector on the QTIP device")


@lru_cache(maxsize=1)
def _hadamard64_matrix() -> torch.Tensor:
    matrix = torch.ones((1, 1), dtype=torch.float32, device="cpu")
    for _ in range(6):
        matrix = torch.cat((torch.cat((matrix, matrix), 1), torch.cat((matrix, -matrix), 1)), 0)
    return matrix * 0.125


@lru_cache(maxsize=64)
def _sign_mask(config: QtipConfig) -> int:
    signs = _hadamard_signs(config, torch.device("cpu")).tolist()
    return sum(1 << index for index, sign in enumerate(signs) if sign < 0)


def _apply_hadamard64(
    matrix: torch.Tensor, config: QtipConfig, out_cols: int, dtype: torch.dtype, *, inverse: bool = False,
) -> torch.Tensor:
    """Rotate activations only, incorporating zero padding or the inverse crop in the CUDA launch."""
    rows, in_cols = matrix.shape
    blocks_per_row = ceil_div(max(in_cols, out_cols), _BLOCK)
    if matrix.device.type == "cpu":
        padded_cols = blocks_per_row * _BLOCK
        blocks = pad(matrix.float(), (0, padded_cols - in_cols)).reshape(-1, _BLOCK)
        signs = _hadamard_signs(config, matrix.device)
        with torch.autocast(device_type="cpu", enabled=False):
            if inverse:
                rotated = (blocks @ _hadamard64_matrix()) * signs
            else:
                rotated = (blocks * signs) @ _hadamard64_matrix()
        return rotated.reshape(rows, padded_cols)[:, :out_cols].to(dtype)

    from ._qtip_triton_kernels import _qtip_wht64_kernel

    result = matrix.new_empty((rows, out_cols), dtype=dtype)
    block_rows = 16
    with torch.cuda.device(matrix.device):
        _qtip_wht64_kernel[(ceil_div(rows * blocks_per_row, block_rows),)](
            matrix, result, rows, *matrix.stride(), in_cols, out_cols, blocks_per_row,
            _sign_mask(config), inverse, block_rows, num_warps=4,
        )
    return result


def triton_dequantize_qtip_1mad_rotated(
    qweight: QtipTrellisTensor, padded_cols: int, *, dtype: torch.dtype,
) -> torch.Tensor:
    """Decode QTIP 1MAD into rotated [rows, padded_cols] once per op (no weight Hadamard)."""
    from ._qtip_triton_kernels import _qtip_1mad_dequant_rotated_kernel

    rows = qweight.shape[0]
    config = qweight.config
    total_elems = rows * padded_cols
    packed_bytes = qweight.packed_codes.numel()
    output = qweight.scales.new_empty((rows, padded_cols), dtype=dtype)
    if total_elems:
        with torch.cuda.device(output.device):
            _qtip_1mad_dequant_rotated_kernel[(ceil_div(total_elems, 512),)](
                qweight.packed_codes, qweight.scales, output,
                total_elems, packed_bytes, config.bits, config.L, config.seq_len,
                BLOCK_ELEMS=512, num_warps=4,
            )
    return output


def _gemm_forward(rotated: torch.Tensor, qweight: QtipTrellisTensor, bias: torch.Tensor | None) -> torch.Tensor:
    padded_cols = rotated.shape[1]
    weight_rot = triton_dequantize_qtip_1mad_rotated(qweight, padded_cols, dtype=rotated.dtype)
    bias_cast = bias.to(dtype=rotated.dtype) if bias is not None else None
    return torch.nn.functional.linear(rotated, weight_rot, bias_cast)


def _gemm_backward(dy: torch.Tensor, qweight: QtipTrellisTensor, padded_cols: int) -> torch.Tensor:
    weight_rot = triton_dequantize_qtip_1mad_rotated(qweight, padded_cols, dtype=dy.dtype)
    return dy @ weight_rot


class QtipTritonLinearFunction(torch.autograd.Function):
    """Frozen base: save the compact payload only if the activation needs a VJP."""

    @staticmethod
    def forward(ctx, x, qweight_or_provider, bias):
        provider = qweight_or_provider if callable(qweight_or_provider) else None
        qweight = provider() if provider is not None else qweight_or_provider
        _check_qweight(qweight)
        _check_bias(bias, qweight)
        outputs, inputs = qweight.shape
        if x.layout != torch.strided or x.dtype not in _FLOAT_DTYPES or x.ndim < 1 or x.shape[-1] != inputs:
            raise ValueError("x must be dense BF16, FP16 or FP32 with shape (*, in_features)")
        if x.device != qweight.scales.device:
            raise ValueError("x and QTIP payload must share a device")
        if x.device.type != "cuda":
            raise ValueError("QTIP Triton Linear requires CUDA")

        ctx.x_shape, ctx.x_dtype = x.shape, x.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.config = qweight.config
        ctx.qweight_provider = provider if ctx.needs_input_grad[0] else None
        padded_cols = ceil_div(inputs, _BLOCK) * _BLOCK
        out_shape = (*x.shape[:-1], outputs)
        if not x.numel():
            return x.new_empty(out_shape)
        if ctx.needs_input_grad[0]:
            if provider is None:
                ctx.save_for_backward(qweight.packed_codes, qweight.scales)
        rotated = _apply_hadamard64(x.reshape(-1, inputs), qweight.config, padded_cols, x.dtype)
        return _gemm_forward(rotated, qweight, bias).reshape(out_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        outputs, inputs = grad_output.shape[-1], ctx.x_shape[-1]
        dy = grad_output.reshape(-1, outputs)
        dx = None
        if ctx.needs_input_grad[0]:
            if dy.numel():
                if ctx.qweight_provider is not None:
                    qweight = ctx.qweight_provider()
                    _check_qweight(qweight)
                    if qweight.scales.device != dy.device:
                        raise ValueError("QTIP payload and gradient must share a device")
                else:
                    qweight = QtipTrellisTensor((outputs, inputs), *ctx.saved_tensors, ctx.config)
                padded_cols = ceil_div(inputs, _BLOCK) * _BLOCK
                rotated = _gemm_backward(dy, qweight, padded_cols)
                dx = _apply_hadamard64(rotated, ctx.config, inputs, ctx.x_dtype, inverse=True).reshape(ctx.x_shape)
            else:
                dx = dy.new_empty(ctx.x_shape, dtype=ctx.x_dtype)
        db = dy.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype) if ctx.needs_input_grad[2] else None
        return dx, None, db


def qtip_triton_linear(
    x: torch.Tensor, qweight: QtipTrellisTensor | Callable[[], QtipTrellisTensor], bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the packed CUDA Linear with the input dtype (or CUDA autocast dtype)."""
    if x.device.type == "cuda" and x.dtype in _FLOAT_DTYPES and torch.is_autocast_enabled("cuda"):
        x = x.to(torch.get_autocast_dtype("cuda"))
    return QtipTritonLinearFunction.apply(x, qweight, bias)


def triton_qtip_fused_linear(
    x: torch.Tensor, qweight: QtipTrellisTensor, bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if x.ndim < 1 or x.shape[-1] != qweight.shape[1]:
        raise ValueError("x must have shape (*, in_features)")
    _check_qweight(qweight)
    _check_bias(bias, qweight)
    inputs, outputs = qweight.shape[1], qweight.shape[0]
    padded_cols = ceil_div(inputs, _BLOCK) * _BLOCK
    flat = x.reshape(-1, inputs)
    if not flat.shape[0]:
        return x.new_empty((*x.shape[:-1], outputs))
    rotated = _apply_hadamard64(flat, qweight.config, padded_cols, x.dtype)
    from ._qtip_fused_gemm_kernels import fused_qtip_dequant_gemm

    return fused_qtip_dequant_gemm(rotated, qweight, bias).reshape(*x.shape[:-1], outputs)


class QtipTritonLinear(QtipReferenceLinear):
    """Reuse the reference storage and state dict, not the dense reference forward."""

    def __init__(
        self, qweight: QtipTrellisTensor, bias: torch.Tensor | None = None, *, compute_dtype=torch.bfloat16,
        block_swap: bool = False,
    ) -> None:
        _check_qweight(qweight)
        _check_bias(bias, qweight)
        super().__init__(qweight, bias, block_swap=block_swap)
        self.compute_dtype = compute_dtype

    @classmethod
    def from_qtip_tensor(
        cls, qweight: QtipTrellisTensor, bias: torch.Tensor | None = None, *, compute_dtype=torch.bfloat16,
        block_swap: bool = False,
    ) -> QtipTritonLinear:
        return cls(qweight, bias, compute_dtype=compute_dtype, block_swap=block_swap)

    @classmethod
    def from_linear(cls, linear: nn.Linear, config: QtipConfig | None = None) -> QtipTritonLinear:
        config = config if config is not None else QtipConfig()
        _check_config(config)
        return cls(quantize_qtip_trellis(linear.weight, config), linear.bias, compute_dtype=linear.weight.dtype)

    def _apply(self, fn, recurse=True):
        self.compute_dtype = fn(self.scales.new_empty(0, dtype=self.compute_dtype)).dtype
        return super()._apply(fn, recurse=recurse)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.device.type == "cuda" and inputs.dtype in _FLOAT_DTYPES and torch.is_autocast_enabled("cuda"):
            inputs = inputs.to(torch.get_autocast_dtype("cuda"))
        packed = _packed_for_input(self, self._pack, inputs.device)
        bias = self.bias
        if self.is_block_swap_enabled and bias is not None and bias.device != inputs.device:
            bias = bias.to(inputs.device)
        eligible_context = (
            not self.training and not torch.is_grad_enabled() and inputs.device.type == "cuda"
            and inputs.dtype in (torch.bfloat16, torch.float16)
        )
        if eligible_context:
            mode = qtip_fused_inference_mode()
            qweight = packed() if callable(packed) else packed
            _check_qweight(qweight)
            if _should_use_fused_qtip_inference(inputs.reshape(-1, inputs.shape[-1]), qweight, mode):
                _count_fused_stat("fused_calls")
                return triton_qtip_fused_linear(inputs, qweight, bias)
            _count_fused_stat("fallback_calls")
        return qtip_triton_linear(inputs, packed, bias)

    def _pack(self) -> QtipTrellisTensor:
        return self.qweight
