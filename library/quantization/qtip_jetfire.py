"""CPU reference bridge from QTIP 1MAD weights to Jetfire Block INT8."""
from __future__ import annotations

from collections.abc import Callable
import torch
from torch import nn
from torch.autograd.function import once_differentiable

from library.runtime.block_swap_payload import BlockSwapManagedTensor

from ._hybrid_spec import ceil_div
from ._jetfire_cuda_ops import is_jetfire_cuda_loaded
from .jetfire_triton import (
    PackedBlockInt8Matrix,
    _linear_product,
    _linear_quantize,
    _lora_up_backward,
)
from .qtip_linear import QtipReferenceLinear, _SWAP_BIAS
from .qtip_triton import (
    _FLOAT_DTYPES,
    _apply_hadamard64,
    _check_bias,
    _check_qweight,
    _packed_for_input,
    _qweight_to_device,
)
from .qtip_trellis import (
    QtipConfig,
    QtipTrellisTensor,
    decode_qtip_states,
    estimate_qtip_bytes,
)
from ._qtip_bitshift import states_from_packed


_BLOCK = 32
_HADAMARD = 64
_SCALE_FORMATS = ("e8m0", "fp32", "e8m0_k128")
_BACKWARD_SCALE_FORMATS = ("e8m0", "fp32")


def _check_scale_format(scale_format: str, *, backward: bool = False) -> None:
    valid = _BACKWARD_SCALE_FORMATS if backward else _SCALE_FORMATS
    if scale_format not in valid:
        name = "backward_scale_format" if backward else "scale_format"
        raise ValueError(f"{name} must be one of {valid}, got {scale_format!r}")


def _check_stochastic_rounding(stochastic_rounding: bool) -> None:
    if type(stochastic_rounding) is not bool:
        raise ValueError("stochastic_rounding must be a bool")


def _check_cpu_reference_device(tensor: torch.Tensor, name: str) -> None:
    if tensor.device.type != "cpu":
        raise ValueError(
            f"{name} requires the CPU reference path, got device={tensor.device}. "
            "CUDA support is reserved for _qtip_jetfire_kernels.launch_*"
        )


def _check_qtip_jetfire_config(config: QtipConfig) -> None:
    if (
        not isinstance(config, QtipConfig)
        or config.V != 1
        or config.decoder_mode != "1mad"
        or config.two_sided
        or config.hadamard_block_size != _HADAMARD
        or config.bits not in (2, 3, 4)
        or not config.bits <= config.L <= 12
    ):
        raise ValueError(
            "QTIP Jetfire requires one-sided 1mad, V=1, block size 64 and 2/3/4 <= L <= 12"
        )


def _padded_qtip_columns(columns: int) -> int:
    return ceil_div(columns, _HADAMARD) * _HADAMARD


def _check_packed_shape(shape: tuple[int, int], name: str) -> None:
    if len(shape) != 2 or any(type(axis) is not int or axis <= 0 for axis in shape):
        raise ValueError(f"{name} must have two positive integer dimensions")


_CUDA_DISPATCH_ENABLED = True


def _aligned_qtip_columns(columns: int, scale_format: str) -> int:
    alignment = 128 if scale_format == "e8m0_k128" else _HADAMARD
    return ceil_div(columns, alignment) * alignment


def _decode_qtip_rotated(qweight: QtipTrellisTensor) -> torch.Tensor:
    """Decode the QTIP stream and retain its signed Hadamard rotation."""
    rows, columns = qweight.shape
    padded_columns = _padded_qtip_columns(columns)
    total = rows * padded_columns
    states = states_from_packed(
        qweight.packed_codes,
        qweight.config.K,
        qweight.config.L,
        qweight.config.seq_len,
        0,
        total,
    )
    values = decode_qtip_states(states, qweight.config).reshape(-1)
    blocks = values.reshape(rows, padded_columns // _HADAMARD, _HADAMARD)
    scales = qweight.scales.reshape(rows, padded_columns // _HADAMARD, 1)
    return (blocks * scales).reshape(rows, padded_columns).to(torch.float32)


@torch.no_grad()
def dequantize_qtip_to_block_int8(
    qweight: QtipTrellisTensor,
    *,
    scale_format: str = "e8m0",
    block_size: int = _BLOCK,
) -> PackedBlockInt8Matrix:
    """Decode QTIP directly in the rotation domain and quantize it to Block INT8."""
    _check_qweight(qweight)
    _check_scale_format(scale_format)
    if block_size != _BLOCK:
        raise ValueError("QTIP Jetfire requires block_size=32")
    if qweight.packed_codes.device.type == "cuda":
        from ._qtip_jetfire_kernels import launch_qtip_dequant_block_int8

        return launch_qtip_dequant_block_int8(qweight, scale_format=scale_format)
    _check_cpu_reference_device(qweight.packed_codes, "dequantize_qtip_to_block_int8")
    if scale_format == "e8m0_k128" and _padded_qtip_columns(qweight.shape[1]) % 128:
        from ._qtip_jetfire_kernels import cpu_dequant_qtip_block_int8

        return cpu_dequant_qtip_block_int8(qweight, scale_format=scale_format)
    rotated = _decode_qtip_rotated(qweight)
    return _linear_quantize(rotated, scale_format=scale_format)


def _enabled_unpack_cache():
    # The cache imports the decoder above.
    from .qtip_jetfire_cache import get_active_unpack_cache

    cache = get_active_unpack_cache()
    return cache if cache is not None and cache.max_bytes > 0 else None


def _unpack_weight(
    source: QtipTrellisTensor,
    *,
    scale_format: str,
    allow_cache: bool = True,
    cache=None,
) -> PackedBlockInt8Matrix:
    selected = None
    if allow_cache:
        if cache is not None:
            selected = cache if cache.max_bytes > 0 else None
        else:
            selected = _enabled_unpack_cache()
    if selected is None:
        return dequantize_qtip_to_block_int8(source, scale_format=scale_format)
    from .qtip_jetfire_cache import cached_dequantize_qtip_to_block_int8

    return cached_dequantize_qtip_to_block_int8(source, scale_format=scale_format, cache=selected)


def rotate_and_quantize_activation(
    x_2d: torch.Tensor,
    config: QtipConfig,
    padded_cols: int,
    *,
    scale_format: str = "e8m0",
    stochastic_rounding: bool = False,
) -> PackedBlockInt8Matrix:
    """Apply the QTIP H64 activation rotation, then quantize the result to Block INT8."""
    _check_qtip_jetfire_config(config)
    _check_scale_format(scale_format)
    _check_stochastic_rounding(stochastic_rounding)
    if x_2d.layout != torch.strided or x_2d.dtype not in _FLOAT_DTYPES or x_2d.ndim != 2:
        raise ValueError("x_2d must be a dense BF16, FP16 or FP32 matrix")
    if x_2d.device.type == "cuda":
        expected_cols = _aligned_qtip_columns(x_2d.shape[1], scale_format)
        if type(padded_cols) is not int or padded_cols != expected_cols:
            raise ValueError(f"CUDA padded_cols must equal {expected_cols} for {scale_format}, got {padded_cols!r}")
        from ._qtip_jetfire_kernels import launch_qtip_wht64_quantize_block_int8

        return launch_qtip_wht64_quantize_block_int8(
            x_2d, config, scale_format=scale_format, stochastic_rounding=stochastic_rounding,
        )
    _check_cpu_reference_device(x_2d, "rotate_and_quantize_activation")
    if type(padded_cols) is not int or padded_cols < x_2d.shape[1] or padded_cols % _HADAMARD:
        raise ValueError("padded_cols must be a multiple of 64 and cover x_2d.shape[1]")
    if scale_format == "e8m0_k128" and padded_cols % 128:
        from ._qtip_jetfire_kernels import cpu_wht64_quantize_block_int8

        return cpu_wht64_quantize_block_int8(
            x_2d, config, scale_format=scale_format, stochastic_rounding=stochastic_rounding,
        )
    rotated = _apply_hadamard64(x_2d, config, padded_cols, x_2d.dtype)
    options = {"stochastic_rounding": True} if stochastic_rounding else {}
    return _linear_quantize(rotated, scale_format=scale_format, **options)


def _validate_linear_inputs(
    x: torch.Tensor,
    qweight: QtipTrellisTensor,
    bias: torch.Tensor | None,
    scale_format: str,
    backward_scale_format: str,
) -> int:
    _check_qweight(qweight)
    _check_qtip_jetfire_config(qweight.config)
    _check_scale_format(scale_format)
    _check_scale_format(backward_scale_format, backward=True)
    if x.layout != torch.strided or x.dtype not in _FLOAT_DTYPES or x.ndim < 1:
        raise ValueError("x must be dense BF16, FP16 or FP32 with shape (*, in_features)")
    if x.shape[-1] != qweight.shape[1]:
        raise ValueError("x and QTIP payload have different in_features")
    if x.device != qweight.scales.device:
        raise ValueError("x and QTIP payload must share a device")
    if x.device.type not in ("cpu", "cuda"):
        _check_cpu_reference_device(x, "qtip_jetfire_linear")
    _check_bias(bias, qweight)
    return _aligned_qtip_columns(qweight.shape[1], scale_format)


class QtipJetfireLinearFunction(torch.autograd.Function):
    """Rotation-domain INT8 forward and bidirectional INT8 first-order backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        qweight_or_provider: QtipTrellisTensor | Callable[[], QtipTrellisTensor],
        bias: torch.Tensor | None,
        scale_format: str = "e8m0",
        backward_scale_format: str = "fp32",
        stochastic_rounding: bool = False,
    ) -> torch.Tensor:
        provider = qweight_or_provider if callable(qweight_or_provider) else None
        qweight = provider() if provider is not None else qweight_or_provider
        if not isinstance(qweight, QtipTrellisTensor):
            raise ValueError("qweight or provider must provide a QtipTrellisTensor")
        padded_cols = _validate_linear_inputs(
            x, qweight, bias, scale_format, backward_scale_format,
        )
        _check_stochastic_rounding(stochastic_rounding)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.qweight_shape = qweight.shape
        ctx.config = qweight.config
        ctx.padded_cols = padded_cols
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.scale_format = scale_format
        ctx.backward_scale_format = backward_scale_format
        ctx.stochastic_rounding = bool(stochastic_rounding)
        ctx.qweight_provider = provider if ctx.needs_input_grad[0] else None

        active_cache = _enabled_unpack_cache() if provider is None else None
        ctx.unpack_cache = active_cache if ctx.needs_input_grad[0] else None

        if ctx.needs_input_grad[0] and provider is None:
            ctx.save_for_backward(qweight.packed_codes, qweight.scales)

        out_shape = (*x.shape[:-1], qweight.shape[0])
        if not x.numel():
            return x.new_empty(out_shape)
        packed_x = rotate_and_quantize_activation(
            x.reshape(-1, x.shape[-1]), qweight.config, padded_cols,
            scale_format=scale_format,
            # Match native Jetfire (jf_quantize_internal): RTN forward activations, Philox SR on backward dY only.
            stochastic_rounding=False,
        )
        packed_weight = _unpack_weight(
            qweight,
            scale_format=scale_format,
            allow_cache=provider is None,
            cache=active_cache,
        )
        output = _linear_product(
            packed_x,
            packed_weight,
            transpose_right=True,
            bias=bias,
            dtype=x.dtype,
        )
        return output.reshape(out_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        outputs = ctx.qweight_shape[0]
        dy = grad_output.reshape(-1, outputs)
        dx = None
        if ctx.needs_input_grad[0]:
            if ctx.qweight_provider is not None:
                qweight = ctx.qweight_provider()
            else:
                codes, scales = ctx.saved_tensors
                qweight = QtipTrellisTensor(ctx.qweight_shape, codes, scales, ctx.config)
            if not isinstance(qweight, QtipTrellisTensor):
                raise ValueError("QTIP provider must return a QtipTrellisTensor during backward")
            _validate_linear_inputs(
                dy.new_empty((*ctx.x_shape[:-1], ctx.x_shape[-1])),
                qweight,
                None,
                ctx.backward_scale_format,
                ctx.backward_scale_format,
            )
            if dy.numel():
                packed_dy = _linear_quantize(
                    dy,
                    scale_format=ctx.backward_scale_format,
                    **({"stochastic_rounding": True} if ctx.stochastic_rounding else {}),
                )
                packed_weight = _unpack_weight(
                    qweight,
                    scale_format=ctx.scale_format,
                    allow_cache=ctx.qweight_provider is None,
                    cache=ctx.unpack_cache,
                )
                dx_rot = _linear_product(packed_dy, packed_weight, dtype=ctx.x_dtype)
                dx = _apply_hadamard64(
                    dx_rot,
                    qweight.config,
                    ctx.x_shape[-1],
                    ctx.x_dtype,
                    inverse=True,
                ).reshape(ctx.x_shape)
            else:
                dx = dy.new_empty(ctx.x_shape, dtype=ctx.x_dtype)
        db = None
        if ctx.needs_input_grad[2]:
            db = dy.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype)
        return dx, None, db, None, None, None


def _prequantized_lora_product(
    x_2d: torch.Tensor,
    packed_x: PackedBlockInt8Matrix,
    packed_weight: PackedBlockInt8Matrix,
    bias: torch.Tensor | None,
    lora_h: torch.Tensor,
    lora_w: torch.Tensor,
    *,
    out_features: int,
    padded_cols: int,
    scale_format: str,
    backward_scale_format: str,
    stochastic_rounding: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute base INT8 GEMM with fused LoRA up epilogue when SM86 CUDA is active."""
    m = x_2d.shape[0]
    lh_2d = lora_h.reshape(m, lora_h.shape[-1])
    if (
        x_2d.is_cuda
        and out_dtype == torch.bfloat16
        and lh_2d.dtype == torch.bfloat16
        and lora_w.dtype == torch.bfloat16
        and is_jetfire_cuda_loaded()
    ):
        carrier = x_2d if x_2d.shape[-1] == padded_cols else x_2d.new_empty((m, padded_cols))
        return torch.ops.dragon_jetfire.prequantized_lora_forward.default(
            carrier,
            packed_x.codes,
            packed_x.scales,
            packed_weight.codes,
            packed_weight.scales,
            bias,
            None,
            lh_2d,
            lora_w,
            out_features,
            padded_cols,
            scale_format,
            packed_weight.scale_format,
            "bidirectional_int8",
            backward_scale_format,
            bool(stochastic_rounding),
        )
    base = _linear_product(
        packed_x, packed_weight, transpose_right=True, bias=bias, dtype=out_dtype,
    )
    return base + torch.matmul(lh_2d.to(out_dtype), lora_w.to(out_dtype).t())


class QtipJetfireLinearLoraFunction(torch.autograd.Function):
    """QtipJetfire linear with fused forward LoRA up epilogue and INT8 dY backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        qweight_or_provider: QtipTrellisTensor | Callable[[], QtipTrellisTensor],
        bias: torch.Tensor | None,
        lora_h: torch.Tensor,
        lora_w: torch.Tensor,
        scale_format: str,
        backward_scale_format: str,
        stochastic_rounding: bool,
    ) -> torch.Tensor:
        provider = qweight_or_provider if callable(qweight_or_provider) else None
        qweight = provider() if provider is not None else qweight_or_provider
        padded_cols = _validate_linear_inputs(
            x, qweight, bias, scale_format, backward_scale_format,
        )
        _check_stochastic_rounding(stochastic_rounding)
        need_x = bool(ctx.needs_input_grad[0])
        need_lh = bool(ctx.needs_input_grad[3])
        need_lw = bool(ctx.needs_input_grad[4])
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.qweight_shape = qweight.shape
        ctx.config = qweight.config
        ctx.padded_cols = padded_cols
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.scale_format = scale_format
        ctx.backward_scale_format = backward_scale_format
        ctx.stochastic_rounding = bool(stochastic_rounding)
        ctx.qweight_provider = provider if need_x else None
        ctx.lora_h_shape = lora_h.shape

        active_cache = _enabled_unpack_cache() if provider is None else None
        ctx.unpack_cache = active_cache if need_x else None
        ctx.save_for_backward(
            qweight.packed_codes if (need_x and provider is None) else None,
            qweight.scales if (need_x and provider is None) else None,
            lora_h if need_lw else None,
            lora_w if need_lh else None,
        )

        out_shape = (*x.shape[:-1], qweight.shape[0])
        if not x.numel():
            return x.new_empty(out_shape)
        x_2d = x.reshape(-1, x.shape[-1])
        packed_x = rotate_and_quantize_activation(
            x_2d, qweight.config, padded_cols,
            scale_format=scale_format,
            # Match native Jetfire (jf_quantize_internal): RTN forward activations, Philox SR on backward dY only.
            stochastic_rounding=False,
        )
        packed_weight = _unpack_weight(
            qweight,
            scale_format=scale_format,
            allow_cache=provider is None,
            cache=active_cache,
        )
        output = _prequantized_lora_product(
            x_2d,
            packed_x,
            packed_weight,
            bias,
            lora_h,
            lora_w,
            out_features=qweight.shape[0],
            padded_cols=padded_cols,
            scale_format=scale_format,
            backward_scale_format=backward_scale_format,
            stochastic_rounding=stochastic_rounding,
            out_dtype=x.dtype,
        )
        return output.reshape(out_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        codes, scales, lora_h, lora_w = ctx.saved_tensors
        outputs = ctx.qweight_shape[0]
        dy = grad_output.reshape(-1, outputs)
        dx = None
        if ctx.needs_input_grad[0]:
            if ctx.qweight_provider is not None:
                qweight = ctx.qweight_provider()
            else:
                qweight = QtipTrellisTensor(ctx.qweight_shape, codes, scales, ctx.config)
            if not isinstance(qweight, QtipTrellisTensor):
                raise ValueError("QTIP provider must return a QtipTrellisTensor during backward")
            _validate_linear_inputs(
                dy.new_empty((*ctx.x_shape[:-1], ctx.x_shape[-1])),
                qweight,
                None,
                ctx.backward_scale_format,
                ctx.backward_scale_format,
            )
            if dy.numel():
                packed_dy = _linear_quantize(
                    dy,
                    scale_format=ctx.backward_scale_format,
                    **({"stochastic_rounding": True} if ctx.stochastic_rounding else {}),
                )
                packed_weight = _unpack_weight(
                    qweight,
                    scale_format=ctx.scale_format,
                    allow_cache=ctx.qweight_provider is None,
                    cache=ctx.unpack_cache,
                )
                dx_rot = _linear_product(packed_dy, packed_weight, dtype=ctx.x_dtype)
                dx = _apply_hadamard64(
                    dx_rot,
                    qweight.config,
                    ctx.x_shape[-1],
                    ctx.x_dtype,
                    inverse=True,
                ).reshape(ctx.x_shape)
            else:
                dx = dy.new_empty(ctx.x_shape, dtype=ctx.x_dtype)
        db = None
        if ctx.needs_input_grad[2]:
            db = dy.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype)
        dh, dw = _lora_up_backward(dy, ctx.lora_h_shape, lora_h, lora_w)
        return dx, None, db, dh, dw, None, None, None


def qtip_jetfire_linear_lora(
    x: torch.Tensor,
    qweight_or_provider: QtipTrellisTensor | Callable[[], QtipTrellisTensor],
    lora_h: torch.Tensor,
    lora_w: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    scale_format: str = "e8m0",
    backward_scale_format: str = "fp32",
    stochastic_rounding: bool = False,
) -> torch.Tensor:
    """Run a QTIP rotation-domain Block INT8 linear with fused LoRA up epilogue."""
    return QtipJetfireLinearLoraFunction.apply(
        x,
        qweight_or_provider,
        bias,
        lora_h,
        lora_w,
        scale_format,
        backward_scale_format,
        stochastic_rounding,
    )


def qtip_jetfire_linear(
    x: torch.Tensor,
    qweight_or_provider: QtipTrellisTensor | Callable[[], QtipTrellisTensor],
    bias: torch.Tensor | None = None,
    *,
    scale_format: str = "e8m0",
    backward_scale_format: str = "fp32",
    stochastic_rounding: bool = False,
) -> torch.Tensor:
    """Run a QTIP rotation-domain Block INT8 linear with INT8 dY backward."""
    return QtipJetfireLinearFunction.apply(
        x,
        qweight_or_provider,
        bias,
        scale_format,
        backward_scale_format,
        stochastic_rounding,
    )


class QtipJetfireLinear(QtipReferenceLinear):
    """QTIP storage-compatible module using the Jetfire reference backend."""

    _is_qtip_jetfire_linear = True

    def __init__(
        self,
        qweight: QtipTrellisTensor,
        bias: torch.Tensor | None = None,
        *,
        scale_format: str = "e8m0",
        backward_scale_format: str = "fp32",
        stochastic_rounding: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
        block_swap: bool = False,
    ) -> None:
        _check_qweight(qweight)
        _check_qtip_jetfire_config(qweight.config)
        _check_scale_format(scale_format)
        _check_scale_format(backward_scale_format, backward=True)
        _check_stochastic_rounding(stochastic_rounding)
        if scale_format == "e8m0_k128" and _padded_qtip_columns(qweight.shape[1]) % 128:
            pass  # Zero-padded to 128 by _qtip_jetfire_kernels.
        _check_bias(bias, qweight)
        super().__init__(qweight, bias, block_swap=block_swap)
        if block_swap and bias is not None:
            self._modules[_SWAP_BIAS] = BlockSwapManagedTensor(bias.detach())
        elif bias is not None:
            self._buffers["bias"] = bias.detach()
        self.scale_format = scale_format
        self.backward_scale_format = backward_scale_format
        self.stochastic_rounding = bool(stochastic_rounding)
        self.compute_dtype = compute_dtype

    @classmethod
    def from_qtip_tensor(
        cls,
        qweight: QtipTrellisTensor,
        bias: torch.Tensor | None = None,
        *,
        scale_format: str = "e8m0",
        backward_scale_format: str = "fp32",
        stochastic_rounding: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
        block_swap: bool = False,
    ) -> QtipJetfireLinear:
        return cls(
            qweight,
            bias,
            scale_format=scale_format,
            backward_scale_format=backward_scale_format,
            stochastic_rounding=stochastic_rounding,
            compute_dtype=compute_dtype,
            block_swap=block_swap,
        )

    @classmethod
    def from_qtip_triton_linear(
        cls,
        module: nn.Module,
        *,
        scale_format: str = "e8m0",
        backward_scale_format: str = "fp32",
        stochastic_rounding: bool = False,
        compute_dtype: torch.dtype | None = None,
        block_swap: bool | None = None,
    ) -> QtipJetfireLinear:
        if not hasattr(module, "qweight") or not hasattr(module, "bias"):
            raise ValueError("module must expose qweight and bias like QtipTritonLinear")
        if block_swap is None:
            block_swap = bool(getattr(module, "is_block_swap_enabled", False))
        if compute_dtype is None:
            compute_dtype = getattr(module, "compute_dtype", torch.bfloat16)
        return cls.from_qtip_tensor(
            module.qweight,
            module.bias,
            scale_format=scale_format,
            backward_scale_format=backward_scale_format,
            stochastic_rounding=stochastic_rounding,
            compute_dtype=compute_dtype,
            block_swap=block_swap,
        )

    def _apply(self, fn, recurse=True):
        self.compute_dtype = fn(self.scales.new_empty(0, dtype=self.compute_dtype)).dtype
        return super()._apply(fn, recurse=recurse)

    def _weight_for_input(
        self, device: torch.device, *, shared: bool = False,
    ) -> QtipTrellisTensor | Callable[[], QtipTrellisTensor]:
        # Keep managed slots identifiable as providers even before placement starts.
        if self.is_block_swap_enabled and _enabled_unpack_cache() is not None:
            return lambda: _qweight_to_device(self._pack(), device)
        if shared:
            return _packed_for_input(self, self._pack, device)
        qweight = self.qweight
        if self.is_block_swap_enabled and (qweight.packed_codes.device != device or qweight.scales.device != device):
            return QtipTrellisTensor(
                qweight.shape, qweight.packed_codes.to(device), qweight.scales.to(device), qweight.config,
            )
        return qweight

    def _jetfire_fused_lora_forward(
        self, inputs: torch.Tensor, lora_h: torch.Tensor, lora_w: torch.Tensor,
    ) -> torch.Tensor:
        qweight = self._weight_for_input(inputs.device)
        bias = self.bias
        if self.is_block_swap_enabled and bias is not None and bias.device != inputs.device:
            bias = bias.to(inputs.device)
        return qtip_jetfire_linear_lora(
            inputs,
            qweight,
            lora_h,
            lora_w,
            bias,
            scale_format=self.scale_format,
            backward_scale_format=self.backward_scale_format,
            stochastic_rounding=self.stochastic_rounding,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        qweight = self._weight_for_input(inputs.device)
        bias = self.bias
        if self.is_block_swap_enabled and bias is not None and bias.device != inputs.device:
            bias = bias.to(inputs.device)
        return qtip_jetfire_linear(
            inputs,
            qweight,
            bias,
            scale_format=self.scale_format,
            backward_scale_format=self.backward_scale_format,
            stochastic_rounding=self.stochastic_rounding,
        )

    def _pack(self) -> QtipTrellisTensor:
        return self.qweight


def estimate_qtip_jetfire_transient_bytes(
    shape: tuple[int, int],
    *,
    qtip_config: QtipConfig,
    batch_rows: int,
    scale_format: str = "e8m0",
) -> dict[str, int]:
    """Estimate resident QTIP and one-operation dense or Block INT8 weight bytes."""
    _check_packed_shape(shape, "shape")
    _check_qtip_jetfire_config(qtip_config)
    _check_scale_format(scale_format)
    if type(batch_rows) is not int or batch_rows < 0:
        raise ValueError("batch_rows must be a nonnegative integer")
    padded_columns = _aligned_qtip_columns(shape[1], scale_format)
    qtip = estimate_qtip_bytes(shape, qtip_config)
    bf16_bytes = shape[0] * padded_columns * 2
    int8_rows = ceil_div(shape[0], _BLOCK) * _BLOCK
    int8_cols = ceil_div(padded_columns, _BLOCK) * _BLOCK
    scale_bytes = int8_rows // _BLOCK * (int8_cols // _BLOCK)
    scale_bytes *= 1 if scale_format in ("e8m0", "e8m0_k128") else 4
    resident_bytes = int(qtip["total_bytes"])
    bf16_transient_bytes = int(bf16_bytes)
    block_int8_transient_bytes = int(int8_rows * int8_cols + scale_bytes)
    return {
        "qtip_resident_bytes": resident_bytes,
        "resident_bytes": resident_bytes,
        "qtip_code_bytes": int(qtip["code_bytes"]),
        "qtip_scale_bytes": int(qtip["scale_bytes"]),
        "qtip_to_bf16_transient_bytes": bf16_transient_bytes,
        "qtip_to_block_int8_transient_bytes": block_int8_transient_bytes,
        "qtip_to_bf16_bytes": bf16_transient_bytes,
        "qtip_to_block_int8_bytes": block_int8_transient_bytes,
        "activation_block_int8_transient_bytes": int(
            ceil_div(batch_rows, _BLOCK) * _BLOCK * int8_cols + ceil_div(batch_rows, _BLOCK) * (int8_cols // _BLOCK)
            * (1 if scale_format in ("e8m0", "e8m0_k128") else 4)
        ),
    }


__all__ = [
    "QtipJetfireLinear",
    "QtipJetfireLinearFunction",
    "dequantize_qtip_to_block_int8",
    "estimate_qtip_jetfire_transient_bytes",
    "qtip_jetfire_linear",
    "rotate_and_quantize_activation",
]
