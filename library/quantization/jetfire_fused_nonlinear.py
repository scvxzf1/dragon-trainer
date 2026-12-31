"""Opaque nonlinear producers. With write_fp=False the carrier is metadata only."""
from __future__ import annotations

import logging
import math
from functools import cache
from threading import Lock

import torch
from torch import Tensor
from torch.nn import functional as F

from . import jetfire_block_int8 as reference
from ._jetfire_cuda_ops import ensure_jetfire_cuda_loaded
from .jetfire_triton import (
    _FLOAT_DTYPES,
    _check_float,
    _scale_dtype,
    pack_reference_to_triton,
)

logger = logging.getLogger(__name__)
_warned_devices: set[int] = set()
_warning_lock = Lock()


@cache
def _supports_fused_cuda(index: int) -> bool:
    try:
        return torch.cuda.get_device_capability(index) >= (8, 0)
    except Exception:
        logger.debug("Jetfire fused CUDA capability probe failed for device %s", index, exc_info=True)
        return False


def _clear_fused_cuda_cap_cache() -> None:
    _supports_fused_cuda.cache_clear()
    _warned_devices.clear()


def _warn_triton_once(device: torch.device, dtype: torch.dtype) -> None:
    if device.index in _warned_devices:
        return
    with _warning_lock:
        if device.index in _warned_devices:
            return
        _warned_devices.add(device.index)
    logger.warning(
        "Jetfire CUDA fused nonlinear kernels are SM80+ BF16 only; routing %s/%s "
        "to Triton fused kernels to avoid unfused FP32 ATen fallback.",
        device, dtype,
    )


def _cuda_fused_nonlinear_ext(tensor: Tensor, out_dtype: torch.dtype | None = None):
    """Only enter the native extension when it can run a fused BF16 kernel."""
    if type(tensor) is not Tensor or not tensor.is_cuda or torch.compiler.is_compiling():
        return None
    device = tensor.device
    if tensor.dtype == torch.bfloat16 and out_dtype in (None, torch.bfloat16) and _supports_fused_cuda(device.index):
        return ensure_jetfire_cuda_loaded(device=device)
    _warn_triton_once(device, tensor.dtype if tensor.dtype != torch.bfloat16 else out_dtype or tensor.dtype)
    return None


def _outputs(source, shape, out_dtype, scale_format):
    rows = math.prod(shape[:-1])
    grid = ((rows + 31) // 32, (shape[-1] + 31) // 32)
    return (
        source.new_empty(shape, dtype=out_dtype),
        source.new_empty((grid[0] * 32, grid[1] * 32), dtype=torch.int8),
        source.new_empty(grid, dtype=_scale_dtype(scale_format)),
    )


def _cpu_outputs(value, out_dtype, scale_format, write_fp):
    value = value.to(out_dtype).contiguous()
    packed = pack_reference_to_triton(reference.quantize_block_int8_2d(value, scale_format=scale_format))
    return value if write_fp else torch.empty_like(value), packed.codes, packed.scales


def _validate(source, out_dtype, scale_format=None):
    _check_float(source, "input")
    if source.device.type not in ("cpu", "cuda") or not source.ndim or out_dtype not in _FLOAT_DTYPES:
        raise ValueError("Expected a CPU or CUDA matrix with a floating output dtype")
    if max(math.prod(source.shape[:-1]), source.shape[-1]) > 2**31 - 128:
        raise ValueError("Padded Jetfire axes must fit signed 32-bit indices")
    if scale_format is not None:
        _scale_dtype(scale_format)


def _check_gradient(dy, source, shape, grad_extra=None):
    _validate(source, dy.dtype)
    _check_float(dy, "dy")
    if dy.shape != shape or dy.device != source.device or dy.device.type not in ("cpu", "cuda"):
        raise ValueError("dy must match the producer output shape and device")
    if grad_extra is not None:
        _check_float(grad_extra, "grad_extra")
        if grad_extra.shape != dy.shape or grad_extra.dtype != dy.dtype or grad_extra.device != dy.device:
            raise ValueError("grad_extra must match dy shape, dtype and device")


def _check_swiglu(gate, up):
    _check_float(up, "up")
    if gate.shape != up.shape or gate.device != up.device or gate.dtype != up.dtype:
        raise ValueError("SwiGLU gate and up must have identical shape, dtype and device")


def _elementwise_cuda(kind, inputs, shape, out_dtype, scale_format, write_fp, **options):
    k128 = scale_format == reference._K128
    if k128 and shape[-1] % 128:
        raise ValueError("Jetfire K128 requires a multiple of 128 columns")
    ext = _cuda_fused_nonlinear_ext(inputs[0], out_dtype)
    if ext is not None:
        if kind == "gelu":
            approx = "tanh" if options.get("APPROX_TANH", False) else "none"
            return ext.jf_fused_gelu_quant(inputs[0], approx, out_dtype, scale_format, write_fp)
        if kind == "swiglu" and type(inputs[1]) is Tensor:
            return ext.jf_fused_swiglu_quant(inputs[0], inputs[1], out_dtype, scale_format, write_fp)
        if kind == "situ_glu":
            return ext.jf_fused_situ_glu_quant(inputs[0], out_dtype, scale_format, write_fp)
    from . import _jetfire_fused_nonlinear_kernels as kernels

    outputs = _outputs(inputs[0], shape, out_dtype, scale_format)
    rows, width = math.prod(shape[:-1]), shape[-1]
    if rows and width:
        kernel = getattr(kernels, f"_fused_{kind}_quantize_block_int8_2d_kernel")
        with torch.cuda.device(inputs[0].device):
            kernel[((rows + 31) // 32, (width + 127) // 128)](
                *(value.contiguous() for value in inputs), *outputs, rows, width, ROW_TILES=1, COL_TILES=4,
                IS_E8M0=scale_format != "fp32", K128=k128, WRITE_FP=write_fp, num_warps=8, **options,
            )
    return outputs


def _elementwise_cuda_backward(kind, dy, *inputs, grad_extra=None, **options):
    if grad_extra is not None:
        options.update(grad_extra_ptr=grad_extra.contiguous(), HAS_GRAD_EXTRA=True)
    elif type(dy) is Tensor and all(type(value) is Tensor for value in inputs):
        ext = _cuda_fused_nonlinear_ext(inputs[0], dy.dtype)
        if ext is not None:
            if kind == "gelu":
                approx = "tanh" if options.get("APPROX_TANH", False) else "none"
                return (ext.jf_fused_gelu_bwd(dy, inputs[0], approx),)
            if kind == "swiglu":
                return ext.jf_fused_swiglu_bwd(dy, inputs[0], inputs[1])
            if kind == "situ_glu":
                return (ext.jf_fused_situ_glu_bwd(dy, inputs[0]),)
    from . import _jetfire_fused_nonlinear_kernels as kernels

    gradients = tuple(value.new_empty(value.shape) for value in inputs)
    if dy.numel():
        kernel = getattr(kernels, f"_fused_{kind}_bwd_kernel")
        if kind == "situ_glu":
            width = dy.shape[-1]
            grid = (dy.numel() // width, (width + 1023) // 1024)
            size = width
        else:
            grid = ((dy.numel() + 1023) // 1024,)
            size = dy.numel()
        with torch.cuda.device(dy.device):
            kernel[grid](
                *(value.contiguous() for value in inputs), dy.contiguous(), *gradients, size,
                BLOCK=1024, num_warps=4, **options,
            )
    return gradients


def _gelu_forward(
    x: Tensor, approximate: str, out_dtype: torch.dtype, scale_format: str, write_fp: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    _validate(x, out_dtype, scale_format)
    if approximate not in ("none", "tanh"):
        raise ValueError("approximate must be none or tanh")
    if x.device.type == "cpu":
        return _cpu_outputs(F.gelu(x.float(), approximate=approximate), out_dtype, scale_format, write_fp)
    return _elementwise_cuda("gelu", (x,), x.shape, out_dtype, scale_format, write_fp, APPROX_TANH=approximate == "tanh")


def _gelu_backward(dy: Tensor, x: Tensor, approximate: str) -> Tensor:
    _check_gradient(dy, x, x.shape)
    if approximate not in ("none", "tanh"):
        raise ValueError("approximate must be none or tanh")
    if x.device.type == "cpu":
        return torch.ops.aten.gelu_backward.default(dy.float(), x.float(), approximate=approximate).to(x.dtype)
    return _elementwise_cuda_backward("gelu", dy, x, APPROX_TANH=approximate == "tanh")[0]


def _swiglu_forward(
    gate: Tensor, up: Tensor, out_dtype: torch.dtype, scale_format: str, write_fp: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    _validate(gate, out_dtype, scale_format)
    _check_swiglu(gate, up)
    if gate.device.type == "cpu":
        return _cpu_outputs(F.silu(gate.float()) * up.float(), out_dtype, scale_format, write_fp)
    return _elementwise_cuda("swiglu", (gate, up), gate.shape, out_dtype, scale_format, write_fp)


def _swiglu_backward(dy: Tensor, gate: Tensor, up: Tensor) -> tuple[Tensor, Tensor]:
    _check_gradient(dy, gate, gate.shape)
    _check_swiglu(gate, up)
    if gate.device.type == "cpu":
        dgate = torch.ops.aten.silu_backward.default(dy.float() * up.float(), gate.float())
        return dgate.to(gate.dtype), (dy.float() * F.silu(gate.float())).to(up.dtype)
    return _elementwise_cuda_backward("swiglu", dy, gate, up)


def _situ_shape(x):
    if x.shape[-1] % 2:
        raise ValueError("Expected even last dimension for [hidden, gate]")
    return (*x.shape[:-1], x.shape[-1] // 2)


def _situ_forward(
    x: Tensor, out_dtype: torch.dtype, scale_format: str, write_fp: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    _validate(x, out_dtype, scale_format)
    shape = _situ_shape(x)
    if x.device.type == "cpu":
        hidden, gate = _contiguous(*x.float().chunk(2, -1))
        value = (4.0 * torch.tanh(gate / 4.0) * gate.sigmoid()) * (25.0 * torch.tanh(hidden / 25.0))
        return _cpu_outputs(value, out_dtype, scale_format, write_fp)
    return _elementwise_cuda("situ_glu", (x,), shape, out_dtype, scale_format, write_fp)


def _situ_backward(dy: Tensor, x: Tensor) -> Tensor:
    return fused_situ_glu_quantize_bwd_sum(x, dy)


def fused_situ_glu_quantize_bwd_sum(
    combined: Tensor, grad_out: Tensor, grad_extra: Tensor | None = None,
) -> Tensor:
    """Differentiate [hidden, gate] after one addition in the carrier gradient dtype."""
    x, dy = combined, grad_out
    _check_gradient(dy, x, _situ_shape(x), grad_extra)
    if x.device.type == "cpu":
        if grad_extra is not None:
            dy = dy + grad_extra
        hidden, gate = _contiguous(*x.float().chunk(2, -1))
        tg, th, sigmoid = (gate / 4).tanh(), (hidden / 25).tanh(), gate.sigmoid()
        dh = dy.float() * (4 * tg * sigmoid) * (1 - th.square())
        dg = dy.float() * (25 * th) * sigmoid * (1 - tg.square() + 4 * tg * (1 - sigmoid))
        return torch.cat((dh, dg), -1).to(x.dtype)
    return _elementwise_cuda_backward("situ_glu", dy, x, grad_extra=grad_extra)[0]


def _setup_elementwise(ctx, inputs, output):
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*inputs[:1])


def _setup_gelu(ctx, inputs, output):
    _setup_elementwise(ctx, inputs, output)
    ctx.approximate = inputs[1]


def _setup_swiglu(ctx, inputs, output):
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*inputs[:2])


def _fused_ops(tensor):
    # init_cubin installs process-wide CUDA implementations on dragon_jetfire.
    # Keep CUDA graphs opaque but route them through the Python guard at runtime.
    return torch.ops._dragon_jetfire_fused if tensor.is_cuda else torch.ops.dragon_jetfire


def _gelu_autograd(ctx, dy, _codes, _scales):
    dx = _fused_ops(dy).fused_gelu_quant_bwd.default(dy, *ctx.saved_tensors, ctx.approximate)
    return dx, None, None, None, None


def _swiglu_autograd(ctx, dy, _codes, _scales):
    dgate, dup = _fused_ops(dy).fused_swiglu_quant_bwd.default(dy, *ctx.saved_tensors)
    return dgate, dup, None, None, None


def _situ_autograd(ctx, dy, _codes, _scales):
    dx = _fused_ops(dy).fused_situ_glu_quant_bwd.default(dy, *ctx.saved_tensors)
    return dx, None, None, None


def _norm_layout(x, weight, bias, scale, shift, sample_ids):
    width = x.shape[-1]
    if not width or (scale is None and shift is not None):
        raise ValueError("Norm requires positive width and modulation shift requires scale")
    for param in (weight, bias, scale, shift):
        if param is not None:
            _check_float(param, "norm parameter")
            if param.device != x.device or not param.ndim or param.shape[-1] != width:
                raise ValueError("Norm parameters must match input device and width")
    if any(param is not None and param.shape != (width,) for param in (weight, bias)):
        raise ValueError("Expected one affine weight or bias per channel")
    rows = math.prod(x.shape[:-1])
    if scale is None:
        if sample_ids is not None:
            raise ValueError("sample_ids requires modulation")
        return rows, 1
    samples = math.prod(scale.shape[:-1])
    if not samples or (shift is not None and (scale.shape != shift.shape or scale.dtype != shift.dtype)):
        raise ValueError("Expected matching nonempty scale and shift")
    if sample_ids is None:
        if rows % samples:
            raise ValueError("Modulation must evenly partition the flattened rows")
        return rows, max(rows // samples, 1)
    if sample_ids.device != x.device or sample_ids.dtype not in (torch.int32, torch.int64) or sample_ids.shape != (rows,):
        raise ValueError("Expected one integer sample ID per flattened row on the input device")
    torch._assert_async(((sample_ids >= 0) & (sample_ids < samples)).all(), "Invalid modulation sample ID")
    return rows, 1


def _cpu_stats(x, is_layernorm, eps):
    values = x.float().reshape(-1, x.shape[-1])
    if is_layernorm:
        normalized, mean, rstd = torch.native_layer_norm(values, (values.shape[-1],), None, None, eps)
        return normalized, rstd.flatten(), mean.flatten()
    rstd = torch.rsqrt(values.square().mean(-1) + eps)
    return values * rstd[:, None], rstd, values.new_empty(0)


def _cpu_norm(x, weight, bias, scale, shift, ids, eps, layernorm, rounding):
    normalized, rstd, mean = _cpu_stats(x, layernorm, eps)
    if rounding == "input":
        normalized = normalized.to(x.dtype)
    if weight is not None:
        normalized = normalized * weight
    if bias is not None:
        normalized = normalized + bias
    if rounding == "affine":
        normalized = normalized.to(x.dtype)
    if scale is not None:
        width = x.shape[-1]
        scales = scale.reshape(-1, width)
        shifts = shift.reshape(-1, width) if shift is not None else None
        if rounding == "float":
            scales = scales.float()
            if shifts is not None:
                shifts = shifts.float()
        if ids is None:
            normalized = normalized.reshape(len(scales), -1, width)
            scales = scales[:, None]
            if shifts is not None:
                shifts = shifts[:, None]
        else:
            scales = scales[ids]
            if shifts is not None:
                shifts = shifts[ids]
        normalized = normalized * (1 + scales)
        if shifts is not None:
            normalized = normalized + shifts
    return normalized.reshape(x.shape), rstd, mean


def _contiguous(*values):
    return tuple(value.contiguous() if value is not None else None for value in values)


def _cuda_norm_ext(x, out_dtype, weight, bias, scale):
    # The native norm kernels accept BF16 or FP32 affine/modulation parameters.
    if (type(x) is Tensor and x.is_cuda and x.dtype == torch.bfloat16 and not torch.compiler.is_compiling()
            and any(p is not None and p.dtype == torch.float16 for p in (weight, bias, scale))):
        _warn_triton_once(x.device, torch.float16)
        return None
    return _cuda_fused_nonlinear_ext(x, out_dtype)


def _norm_impl(
    x: Tensor, weight: Tensor | None, bias: Tensor | None, scale: Tensor | None, shift: Tensor | None,
    sample_ids: Tensor | None, eps: float, is_layernorm: bool, out_dtype: torch.dtype, scale_format: str,
    write_fp: bool, rounding: str,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    if scale_format == reference._K128:
        raise ValueError("K128 is only supported by Jetfire elementwise producers")
    _validate(x, out_dtype, scale_format)
    rows, seq_len = _norm_layout(x, weight, bias, scale, shift, sample_ids)
    if rounding not in ("float", "input", "affine") or eps <= 0:
        raise ValueError("Invalid rounding mode or norm epsilon")
    if x.device.type == "cpu":
        value, rstd, mean = _cpu_norm(x, weight, bias, scale, shift, sample_ids, eps, is_layernorm, rounding)
        return (*_cpu_outputs(value, out_dtype, scale_format, write_fp), rstd, mean)
    ext = _cuda_norm_ext(x, out_dtype, weight, bias, scale)
    if ext is not None:
        return ext.jf_norm_mod_fwd(
            x, weight, bias, scale, shift, sample_ids, eps, is_layernorm,
            out_dtype, scale_format, write_fp, rounding,
        )
    from ._jetfire_fused_nonlinear_kernels import (
        _fused_norm_mod_quantize_block_int8_2d_kernel,
    )

    outputs = _outputs(x, x.shape, out_dtype, scale_format)
    rstd = x.new_empty(rows, dtype=torch.float32)
    mean = x.new_empty(rows if is_layernorm else 0, dtype=torch.float32)
    if rows:
        with torch.cuda.device(x.device):
            _fused_norm_mod_quantize_block_int8_2d_kernel[((rows + 31) // 32,)](
                *_contiguous(x, weight, bias, scale, shift, sample_ids), *outputs, rstd, mean,
                rows, x.shape[-1], seq_len, eps, BLOCK_K=128, IS_LAYERNORM=is_layernorm,
                HAS_WEIGHT=weight is not None, HAS_BIAS=bias is not None, HAS_MOD=scale is not None,
                HAS_SHIFT=shift is not None, HAS_SAMPLE_IDS=sample_ids is not None,
                IS_E8M0=scale_format == "e8m0", WRITE_FP=write_fp,
                ROUND_INPUT=rounding == "input", ROUND_AFFINE=rounding == "affine", num_warps=8,
                enable_fp_fusion=rounding == "float",
            )
    return (*outputs, rstd, mean)


def _norm_forward(
    x: Tensor, weight: Tensor | None, bias: Tensor | None, scale: Tensor | None, shift: Tensor | None,
    sample_ids: Tensor | None, eps: float, is_layernorm: bool, out_dtype: torch.dtype, scale_format: str,
    write_fp: bool, rounding: str = "float",
) -> tuple[Tensor, Tensor, Tensor]:
    return _norm_impl(x, weight, bias, scale, shift, sample_ids, eps, is_layernorm, out_dtype,
                      scale_format, write_fp, rounding)[:3]


def _norm_fake(x, weight, bias, scale, shift, sample_ids, eps, is_layernorm, out_dtype, scale_format, write_fp,
               rounding="float"):
    return _outputs(x, x.shape, out_dtype, scale_format)


def _norm_stats_fake(x, weight, bias, scale, shift, sample_ids, eps, is_layernorm, out_dtype, scale_format, write_fp,
                     rounding):
    rows = math.prod(x.shape[:-1])
    return (*_outputs(x, x.shape, out_dtype, scale_format), x.new_empty(rows, dtype=torch.float32),
            x.new_empty(rows if is_layernorm else 0, dtype=torch.float32))


def _norm_setup(ctx, inputs, output):
    x, weight, bias, scale, _shift, sample_ids, eps, layernorm = inputs[:8]
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)
    if len(output) == 5:
        rstd, mean = output[3:]
    elif x.device.type == "cuda":
        if layernorm:
            variance, mean = torch.var_mean(x.float(), dim=-1, correction=0)
            rstd, mean = torch.rsqrt(variance + eps).flatten(), mean.flatten()
        else:
            length = torch.linalg.vector_norm(x, dim=-1, dtype=torch.float32)
            rstd, mean = torch.rsqrt(length.square() / x.shape[-1] + eps).flatten(), None
    else:
        _, rstd, mean = _cpu_stats(x, layernorm, eps)
    ctx.save_for_backward(x, weight, bias, scale, rstd, mean if layernorm else None, sample_ids)
    ctx.mask = sum(1 << index for index, needed in enumerate(ctx.needs_input_grad[:5]) if needed)
    ctx.rounding = inputs[-1]


def _norm_autograd(ctx, dy, *unused):
    grads = _fused_ops(dy).fused_norm_mod_quant_bwd.default(
        dy, *ctx.saved_tensors, ctx.mask, ctx.rounding,
    )
    return _norm_gradients(ctx, grads)


def _norm_gradients(ctx, grads):
    return tuple(grad if ctx.needs_input_grad[index] else None for index, grad in enumerate(grads)) + (None,) * 7


def _norm_backward_fake(dy, x, weight, bias, scale, rstd, mean, sample_ids, mask, rounding):
    return tuple(
        param.new_empty(param.shape) if param is not None and mask & (1 << index) else x.new_empty(0)
        for index, param in enumerate((x, weight, bias, scale, scale))
    )


def _cpu_norm_backward(dy, x, weight, bias, scale, rstd, mean, ids, mask, rounding):
    width = x.shape[-1]
    values = x.float().reshape(-1, width)
    norm = (values if mean is None else values - mean[:, None]) * rstd[:, None]
    grad = dy.float().reshape(-1, width)
    affine_input = norm.to(x.dtype) if rounding == "input" else norm
    result = list(_norm_backward_fake(dy, x, weight, bias, scale, rstd, mean, ids, mask, rounding))
    if scale is not None:
        scales = scale.reshape(-1, width)
        if ids is None:
            ids = torch.arange(len(scales), device=x.device).repeat_interleave(len(grad) // len(scales))
        if mask & 8:
            affine = affine_input if weight is None else affine_input * weight
            if bias is not None:
                affine = affine + bias
            if rounding == "affine":
                affine = affine.to(x.dtype)
            product = dy.reshape(-1, width) * affine if rounding != "float" else grad * affine
            ds = torch.zeros_like(scales, dtype=torch.float32).index_add_(0, ids, product.float())
            result[3] = ds.reshape_as(scale).to(scale.dtype)
        if mask & 16:
            ds = torch.zeros_like(scales, dtype=torch.float32).index_add_(0, ids, grad)
            result[4] = ds.reshape_as(scale).to(scale.dtype)
        if rounding == "float":
            grad = grad * (1 + scales.float())[ids]
        else:
            grad = (dy.reshape(-1, width) * (1 + scales)[ids]).float()
    if mask & 2:
        result[1] = (grad * affine_input).sum(0).to(weight.dtype)
    if mask & 4:
        result[2] = grad.sum(0).to(bias.dtype)
    if mask & 1:
        if weight is not None:
            grad = grad * weight
        if rounding == "input":
            grad = grad.to(x.dtype).float()
        correction = norm * (grad * norm).mean(-1, keepdim=True)
        dx = grad - correction
        if mean is not None:
            dx -= grad.mean(-1, keepdim=True)
        if rounding == "input" and mean is None:
            dx = (grad * rstd[:, None]).to(x.dtype) - (correction * rstd[:, None]).to(x.dtype)
        else:
            dx = (dx * rstd[:, None]).to(x.dtype)
        result[0] = dx.reshape_as(x)
    return tuple(result)


def _norm_backward(
    dy: Tensor, x: Tensor, weight: Tensor | None, bias: Tensor | None, scale: Tensor | None,
    rstd: Tensor, mean: Tensor | None, sample_ids: Tensor | None, mask: int, rounding: str,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    return fused_norm_mod_quantize_bwd_sum(
        x, dy, weight=weight, bias=bias, scale=scale, rstd=rstd, mean=mean,
        sample_ids=sample_ids, mask=mask, rounding=rounding,
    )


def fused_norm_mod_quantize_bwd_sum(
    x: Tensor, grad_out: Tensor, grad_extra: Tensor | None = None, *, rstd: Tensor,
    weight: Tensor | None = None, bias: Tensor | None = None, scale: Tensor | None = None,
    mean: Tensor | None = None, sample_ids: Tensor | None = None, mask: int = 1, rounding: str = "float",
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Use saved forward statistics. Mask bits 0..4 select x, weight, bias, scale and shift.

    Unrequested slots are empty tensors. A residual seed belongs to dx after
    this VJP and must never be included in the incoming carrier gradients.
    """
    dy = grad_out
    _check_gradient(dy, x, x.shape, grad_extra)
    rows, _ = _norm_layout(x, weight, bias, scale, scale, sample_ids)
    for stat in (rstd, mean):
        if stat is not None and (stat.shape != (rows,) or stat.device != x.device
                                 or stat.dtype != torch.float32 or not stat.is_contiguous()):
            raise ValueError("Norm statistics must be contiguous FP32 values, one per input row")
    if not 0 <= mask <= 31 or rounding not in ("float", "input", "affine"):
        raise ValueError("Invalid norm gradient mask or rounding mode")
    if (mask & 2 and weight is None) or (mask & 4 and bias is None) or (mask & 24 and scale is None):
        raise ValueError("Cannot request a gradient for an absent norm parameter")
    if x.device.type == "cpu":
        if grad_extra is not None:
            dy = dy + grad_extra
        return _cpu_norm_backward(dy, x, weight, bias, scale, rstd, mean, sample_ids, mask, rounding)
    if grad_extra is None and type(dy) is Tensor:
        ext = _cuda_norm_ext(x, dy.dtype, weight, bias, scale)
        if ext is not None:
            return ext.jf_norm_mod_bwd(dy, x, weight, bias, scale, rstd, mean, sample_ids, mask, rounding)
    grads = _cuda_norm_gradients(dy, x, weight, bias, scale, rstd, mean, sample_ids, mask, rounding, grad_extra)
    return tuple(grad if grad is not None else x.new_empty(0) for grad in grads)


def _cuda_norm_gradients(dy, x, weight, bias, scale, rstd, mean, sample_ids, mask, rounding, grad_extra=None):
    import triton

    from . import _jetfire_fused_nonlinear_kernels as kernels

    rows = rstd.numel()
    width = x.shape[-1]
    if not rows:
        result = _norm_backward_fake(dy, x, weight, bias, scale, rstd, mean, sample_ids, mask, rounding)
        return tuple(value.zero_() for value in result)
    seq_len = x.numel() // scale.numel() if scale is not None and sample_ids is None else 1
    dx = x.new_empty(x.shape) if mask & 1 else None
    options = {
        "IS_LAYERNORM": mean is not None, "HAS_WEIGHT": weight is not None, "HAS_MOD": scale is not None,
        "HAS_SAMPLE_IDS": sample_ids is not None, "ROUND_INPUT": rounding == "input",
        "ROUND_AFFINE": rounding == "affine", "num_warps": 4,
    }
    if grad_extra is not None:
        options.update(grad_extra_ptr=grad_extra.contiguous(), HAS_GRAD_EXTRA=True)
    values, grad, weight, bias, scale, ids = _contiguous(x, dy, weight, bias, scale, sample_ids)
    with torch.cuda.device(x.device):
        if dx is not None:
            args = (values, grad, weight, scale, ids, rstd, mean, dx, rows, width, seq_len)
            if width <= 4096:
                kernels._norm_mod_bwd_row_kernel[(rows,)](*args, BLOCK_D=triton.next_power_of_2(width), **options)
            else:
                kernels._fused_norm_mod_bwd_dx_kernel[((rows + 7) // 8,)](*args, BLOCK_K=128, **options)
        if not mask & 30:
            return dx, None, None, None, None
        params = weight, bias, scale, scale
        buffers = tuple(param.new_zeros(param.shape, dtype=torch.float32) if mask & (2 << index) else None
                        for index, param in enumerate(params))
        row_block = 64 if ids is None else 16
        row_tiles = triton.cdiv(rows, row_block)
        if scale is not None and ids is None:
            row_tiles = (rows // seq_len) * triton.cdiv(seq_len, row_block)
        kernels._fused_norm_mod_bwd_params_kernel[(row_tiles, (width + 63) // 64)](
            values, grad, weight, bias, scale, ids, rstd, mean, *buffers, rows, width, seq_len,
            BLOCK_K=64, ROW_BLOCK=row_block, HAS_BIAS=bias is not None, **options,
        )
        return (dx, *(buf.to(param.dtype) if buf is not None else None for buf, param in zip(buffers, params)))


def _register(name, implementation, fake, setup=None, backward=None):
    namespaces = ("dragon_jetfire",) if name == "_lora_up_add" else ("dragon_jetfire", "_dragon_jetfire_fused")
    for namespace in namespaces:
        if hasattr(getattr(torch.ops, namespace), name):
            continue
        op = torch.library.custom_op(f"{namespace}::{name}", implementation, mutates_args=())
        op.register_fake(fake)
        if backward is not None:
            op.register_autograd(backward, setup_context=setup)


def _activation_fake(source, arg, out_dtype, scale_format, write_fp):
    return _outputs(source, source.shape, out_dtype, scale_format)


def _situ_fake(x, out_dtype, scale_format, write_fp):
    return _outputs(x, _situ_shape(x), out_dtype, scale_format)


def _lora_up_add(base: Tensor, hidden: Tensor, weight: Tensor) -> Tensor:
    if (base.ndim == 0 or hidden.shape != (*base.shape[:-1], 16) or weight.shape != (base.shape[-1], 16)
            or any(value.dtype != torch.bfloat16 or value.device != base.device for value in (base, hidden, weight))):
        raise ValueError("Expected a BF16 base, rank-16 activations and matching up weight on the same device")
    if not base.is_cuda or base.numel() == 0:
        return base + F.linear(hidden, weight)
    from ._jetfire_fused_nonlinear_kernels import _lora_up_add_kernel

    width = base.shape[-1]
    rows = base.numel() // width
    if rows > 65535 * 64 or width > (2**31 - 1) // 16:
        return base + F.linear(hidden, weight)
    output = base.new_empty(base.shape)
    with torch.cuda.device(base.device):
        _lora_up_add_kernel[((width + 63) // 64, (rows + 63) // 64)](
            *_contiguous(base, hidden, weight), output, rows, width, BLOCK_M=64, BLOCK_N=64, num_warps=4,
        )
    return output


def _up_add_setup(ctx, inputs, output):
    _, hidden, weight = inputs
    ctx.save_for_backward(hidden if ctx.needs_input_grad[2] else None, weight if ctx.needs_input_grad[1] else None)


def _up_add_backward(ctx, dy):
    hidden, weight = ctx.saved_tensors
    grad = dy.reshape(math.prod(dy.shape[:-1]), dy.shape[-1])
    dh = (grad @ weight).view(*dy.shape[:-1], 16) if weight is not None else None
    dw = grad.T @ hidden.reshape(-1, 16) if hidden is not None else None
    return dy, dh, dw


_register("_lora_up_add", _lora_up_add, lambda base, hidden, weight: base.new_empty(base.shape),
          _up_add_setup, _up_add_backward)
_register("fused_gelu_quant_bwd", _gelu_backward, lambda dy, x, approximate: x.new_empty(x.shape))
_register("fused_swiglu_quant_bwd", _swiglu_backward,
          lambda dy, gate, up: (gate.new_empty(gate.shape), up.new_empty(up.shape)))
_register("fused_situ_glu_quant_bwd", _situ_backward, lambda dy, x: x.new_empty(x.shape))
_register("fused_norm_mod_quant_bwd", _norm_backward, _norm_backward_fake)
_register("fused_gelu_quant_fwd", _gelu_forward, _activation_fake, _setup_gelu, _gelu_autograd)
_register("fused_swiglu_quant_fwd", _swiglu_forward, _activation_fake, _setup_swiglu, _swiglu_autograd)
_register("fused_situ_glu_quant_fwd", _situ_forward, _situ_fake, _setup_elementwise, _situ_autograd)
_register("fused_norm_mod_quant_fwd", _norm_forward, _norm_fake, _norm_setup, _norm_autograd)
_register("_norm_mod_with_stats", _norm_impl, _norm_stats_fake, _norm_setup, _norm_autograd)


class _CudaGelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        result = _gelu_forward(*inputs)
        _setup_gelu(ctx, inputs, result)
        return result

    @staticmethod
    def backward(ctx, dy, *unused):
        (source,) = ctx.saved_tensors
        dx = _gelu_backward(dy, source, ctx.approximate)
        return dx, None, None, None, None


class _CudaSwiGlu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        result = _swiglu_forward(*inputs)
        _setup_swiglu(ctx, inputs, result)
        return result

    @staticmethod
    def backward(ctx, dy, *unused):
        dgate, dup = _swiglu_backward(dy, *ctx.saved_tensors)
        return dgate, dup, None, None, None


class _CudaSitu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        result = _situ_forward(*inputs)
        _setup_elementwise(ctx, inputs, result)
        return result

    @staticmethod
    def backward(ctx, dy, *unused, grad_extra=None):
        (combined,) = ctx.saved_tensors
        return fused_situ_glu_quantize_bwd_sum(combined, dy, grad_extra), None, None, None


class _CudaNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        result = _norm_impl(*inputs)
        _norm_setup(ctx, inputs, result)
        return result

    @staticmethod
    def backward(ctx, dy, *unused, grad_extra=None):
        x, weight, bias, scale, rstd, mean, sample_ids = ctx.saved_tensors
        grads = fused_norm_mod_quantize_bwd_sum(
            x, dy, grad_extra, weight=weight, bias=bias, scale=scale, rstd=rstd, mean=mean,
            sample_ids=sample_ids, mask=ctx.mask, rounding=ctx.rounding,
        )
        return _norm_gradients(ctx, grads)


class _SplitGrad(torch.autograd.Function):
    """Two output edges over one carrier. A hook on one edge would see an already accumulated dy."""

    @staticmethod
    def forward(ctx, *args):
        *inputs, producer = args
        ctx.producer = producer
        carrier, *metadata = producer.forward(ctx, *inputs)
        return carrier, carrier.view_as(carrier), *metadata

    @staticmethod
    def backward(ctx, grad_out, grad_extra, *unused):
        # set_materialize_grads(False) lets either consumer be absent.
        if grad_out is None:
            grad_out, grad_extra = grad_extra, None
        return (*ctx.producer.backward(ctx, grad_out, grad_extra=grad_extra), None)


def _split_grad_payload(producer, args):
    base, extra, codes, scales, *_ = _SplitGrad.apply(*args, producer)
    return (base, extra), codes, scales


def fused_gelu_quantize_block_int8_2d(x, *, approximate="none", out_dtype=None, scale_format="e8m0", write_fp=True):
    """Round GELU to out_dtype before quantization. The input gradient retains x.dtype."""
    args = (x, approximate, out_dtype or x.dtype, scale_format, write_fp)
    if x.is_cuda and type(x) is Tensor and args[2] == x.dtype and not torch.compiler.is_compiling():
        return _CudaGelu.apply(*args)
    return _fused_ops(x).fused_gelu_quant_fwd.default(*args)


def fused_swiglu_quantize_block_int8_2d(gate, up, *, out_dtype=None, scale_format="e8m0", write_fp=True):
    args = (gate, up, out_dtype or gate.dtype, scale_format, write_fp)
    if gate.is_cuda and type(gate) is Tensor and type(up) is Tensor and not torch.compiler.is_compiling():
        return _CudaSwiGlu.apply(*args)
    return _fused_ops(gate).fused_swiglu_quant_fwd.default(*args)


def fused_situ_glu_quantize_block_int8_2d(
    x, *, out_dtype=None, scale_format="e8m0", write_fp=True, split_grad=False,
):
    """With split_grad return ((base, extra), codes, scales) for two separate backward edges.

    Both aliases are read-only. Keep write_fp=True if either consumer reads the activation.
    """
    args = (x, out_dtype or x.dtype, scale_format, write_fp)
    if split_grad:
        return _split_grad_payload(_CudaSitu, args)
    if x.is_cuda and type(x) is Tensor and not torch.compiler.is_compiling():
        return _CudaSitu.apply(*args)
    return _fused_ops(x).fused_situ_glu_quant_fwd.default(*args)


def fused_norm_mod_quantize_block_int8_2d(
    x, weight=None, bias=None, scale=None, shift=None, *, sample_ids=None, eps=1e-6, is_layernorm=False,
    out_dtype=None, scale_format="e8m0", write_fp=True, rounding="float", split_grad=False,
):
    """Modulation rows may be contiguous groups or indexed by one sample ID per token.

    Triton accepts FP32 residuals with an FP16 carrier. Row statistics stay
    FP32, _emit quantizes the rounded carrier, and backward writes dx in
    x.dtype independently of the incoming carrier gradient's dtype.

    The private training overload exposes the two row statistics to setup_context
    without a second reduction. With split_grad, the payload is
    ((base, extra), codes, scales), with two read-only views of the same carrier.
    Keep write_fp=True if either consumer reads the activation.
    """
    args = (x, weight, bias, scale, shift, sample_ids, eps, is_layernorm, out_dtype or x.dtype,
            scale_format, write_fp, rounding)
    if split_grad:
        return _split_grad_payload(_CudaNorm, args)
    if torch.is_grad_enabled() and any(value is not None and value.requires_grad for value in args[:5]):
        if x.is_cuda and type(x) is Tensor and not torch.compiler.is_compiling():
            return _CudaNorm.apply(*args)[:3]
        return _fused_ops(x)._norm_mod_with_stats.default(*args)[:3]
    return _fused_ops(x).fused_norm_mod_quant_fwd.default(*args)
