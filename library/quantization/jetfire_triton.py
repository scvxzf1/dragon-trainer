"""Experimental Jetfire INT8 linear layers with two first-order backward modes."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, lru_cache
from itertools import count, cycle
from math import prod
from os import urandom
from threading import local

import torch
from torch.autograd.function import once_differentiable

from library.runtime.block_swap_payload import BlockSwapManagedTensor

from . import jetfire_block_int8 as reference
from ._hybrid_spec import ceil_div
from ._jetfire_cuda_ops import _dispatch_profile, ensure_jetfire_cuda_loaded
from .jetfire_adaptive_policy import (
    DispatchDecision,
    DispatchTelemetry,
    GemmRequest,
    decide_dispatch,
)
from .jetfire_block_int8 import _K128, BlockInt8Tensor, _matrix_shape, _tile_grid

_BLOCK = 32
_SCALE_DTYPES = {"e8m0": torch.uint8, "fp32": torch.float32}
_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_DENSE_BACKWARD = "forward_int8_backward_bf16"
_INT8_BACKWARD = "bidirectional_int8"
_QUANT_TILES_PER_CTA = 4
_QUANT_WARPS = 4
_UINT64_MASK = (1 << 64) - 1
_STOCHASTIC_SEEDS = count(int.from_bytes(urandom(8), "little"))
_SWAP_CODES = "_jetfire_codes_payload"
_SWAP_SCALE_BITS = "_jetfire_scale_bits_payload"
_SWAP_BIAS = "_jetfire_bias_payload"
_SWAP_BUFFERS = {"codes": _SWAP_CODES, "scale_bits": _SWAP_SCALE_BITS, "bias": _SWAP_BIAS}


class _DispatchCounters:
    """Spread writers over bounded counters. Merge only when a snapshot is requested."""

    def __init__(self):
        self._shards = tuple(DispatchTelemetry() for _ in range(16))
        self._next = cycle(self._shards)
        self._thread = local()

    def record(self, decision: DispatchDecision) -> None:
        record = getattr(self._thread, "record", None)
        if record is None:
            self._thread.record = record = next(self._next).record
        record(decision)

    def summary(self) -> dict[str, object]:
        hits, reasons = Counter(), Counter()
        peak, rejects = 0.0, 0
        for shard in self._shards:
            snapshot = shard.summary()
            hits.update(snapshot["tier_hits"])
            reasons.update(snapshot["fallback_reasons"])
            peak = max(peak, snapshot["max_pad_waste_ratio"])
            rejects += snapshot["rejects"]
        return {"tier_hits": dict(hits), "fallback_reasons": dict(reasons),
                "max_pad_waste_ratio": peak, "rejects": rejects}


_DISPATCH_TELEMETRY = _DispatchCounters()


def get_jetfire_dispatch_telemetry() -> dict[str, object]:
    """Return a detached, JSON-serializable snapshot of process-local dispatch counters."""
    return _DISPATCH_TELEMETRY.summary()


def _codes_aligned16(left_codes, right_codes) -> bool:
    if torch.compiler.is_compiling():
        return False
    try:
        left, right = left_codes.data_ptr(), right_codes.data_ptr()
    except (AttributeError, RuntimeError):
        return False
    return bool(left and right and (left | right) % 16 == 0)


@lru_cache(maxsize=256)
def _gemm_dispatch(
    profile, cooldown, rows, columns, inner, dtype, bias_dtype, left_scale, right_scale,
    transpose_left, transpose_right, aligned, mode=_INT8_BACKWARD, lora_rank=0,
):
    """Cache only immutable metadata. Recheck alignment and loader state on every call."""
    request = GemmRequest.from_matmul(
        rows, columns, inner, dtype=dtype, bias_dtype=bias_dtype,
        left_scale=left_scale, right_scale=right_scale, k128_format=_K128,
        mode=mode, transpose_left=transpose_left, transpose_right=transpose_right,
        ptr_aligned16=aligned, lora_rank=lora_rank,
    )
    return request, decide_dispatch(profile, request, native_in_cooldown=cooldown)


class _RequiresCUDA(ValueError):
    """The low-level Triton entry point has no implementation on this device."""


def _scale_dtype(scale_format: str) -> torch.dtype:
    if scale_format == _K128:
        return torch.uint8
    if scale_format not in _SCALE_DTYPES:
        raise ValueError("scale_format must be e8m0 or fp32")
    return _SCALE_DTYPES[scale_format]


def _check_backward_options(mode: str, backward_scale_format: str):
    if mode not in (_DENSE_BACKWARD, _INT8_BACKWARD):
        raise ValueError(f"mode must be {_DENSE_BACKWARD} or {_INT8_BACKWARD}, got {mode!r}")
    if backward_scale_format not in ("fp32", "e8m0"):
        raise ValueError("backward_scale_format must be fp32 or e8m0")


@cache
def _triton_kernels():
    from ._jetfire_triton_kernels import (
        _jetfire_block_int8_gemm_kernel,
        _quantize_block_int8_2d_kernel,
    )

    return _quantize_block_int8_2d_kernel, _jetfire_block_int8_gemm_kernel


@dataclass(frozen=True)
class PackedBlockInt8Matrix:
    """Zero-padded row-major codes and one scale per 32×32 tile."""

    shape: tuple[int, ...]
    codes: torch.Tensor
    scales: torch.Tensor
    scale_format: str
    block_size: int = _BLOCK

    def __post_init__(self):
        self._check_layout()
        if self.scale_format == _K128:
            _check_k128_scales(self.scales, self.shape[-1])

    def _check_layout(self):
        row_tiles, col_tiles = _tile_grid(self.shape, self.block_size)
        if self.block_size != _BLOCK:
            raise ValueError("Packed block size must be 32")
        if (self.codes.layout != torch.strided or self.codes.shape != (row_tiles * _BLOCK, col_tiles * _BLOCK)
                or self.codes.dtype != torch.int8 or not self.codes.is_contiguous()):
            raise ValueError("Expected contiguous int8 codes with both axes padded to 32")
        if (self.scales.layout != torch.strided or self.scales.shape != (row_tiles, col_tiles)
                or self.scales.dtype != _scale_dtype(self.scale_format)
                or not self.scales.is_contiguous()):
            raise ValueError("Expected contiguous scales matching the tile grid and scale_format")
        if self.codes.device != self.scales.device:
            raise ValueError("Codes and scales must be on the same device")

    @classmethod
    def _from_trusted(cls, shape, codes, scales, scale_format):
        """Wrap a payload whose padded layout and device are already guaranteed."""
        packed = object.__new__(cls)
        object.__setattr__(packed, "shape", shape)
        object.__setattr__(packed, "codes", codes)
        object.__setattr__(packed, "scales", scales)
        object.__setattr__(packed, "scale_format", scale_format)
        object.__setattr__(packed, "block_size", _BLOCK)
        return packed

    def to(self, device: torch.device) -> PackedBlockInt8Matrix:
        if self.codes.device == device:
            return self
        return PackedBlockInt8Matrix._from_trusted(
            self.shape, self.codes.to(device=device), self.scales.to(device=device), self.scale_format,
        )


def _packed_for_input(
    module: torch.nn.Module, pack: Callable[[], PackedBlockInt8Matrix], device: torch.device,
) -> PackedBlockInt8Matrix | Callable[[], PackedBlockInt8Matrix]:
    payload = module._modules.get(_SWAP_CODES)
    if isinstance(payload, BlockSwapManagedTensor) and payload._block_swap_placement_active:
        return lambda: pack().to(device)
    return pack().to(device)


def decode_e8m0_scales_u8(scales: torch.Tensor) -> torch.Tensor:
    """Decode reference E8M0, including zero sentinel and reserved NaN."""
    if scales.dtype != torch.uint8:
        raise ValueError("Expected uint8 E8M0 scales")
    return (scales.to(torch.int32) << 23).view(torch.float32).masked_fill(scales == 255, torch.nan)


def pack_reference_to_triton(packed: BlockInt8Tensor) -> PackedBlockInt8Matrix:
    """Permute the reference code layout without requantizing the data."""
    scale_format = {dtype: name for name, dtype in _SCALE_DTYPES.items()}.get(packed.scales.dtype)
    if scale_format is None:
        raise ValueError("Expected reference E8M0 or FP32 scales")
    row_tiles, col_tiles = _tile_grid(packed.shape, _BLOCK)
    if packed.codes.shape != (row_tiles, col_tiles, _BLOCK, _BLOCK):
        raise ValueError("Expected reference codes with a matching 32×32 tile grid")
    codes = packed.codes.transpose(1, 2).reshape(row_tiles * _BLOCK, col_tiles * _BLOCK)
    return PackedBlockInt8Matrix(packed.shape, codes.contiguous(), packed.scales.contiguous(), scale_format)


def unpack_triton_to_reference(packed: PackedBlockInt8Matrix) -> BlockInt8Tensor:
    row_tiles, col_tiles = packed.scales.shape
    codes = packed.codes.reshape(row_tiles, _BLOCK, col_tiles, _BLOCK).transpose(1, 2).contiguous()
    return BlockInt8Tensor(packed.shape, codes, packed.scales)


def _check_float(tensor: torch.Tensor, name: str):
    if tensor.layout != torch.strided or tensor.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"{name} must be a dense BF16, FP16 or FP32 tensor")


def _check_gemm_offsets(left_codes, right_codes, rows, columns):
    if max(left_codes.numel(), right_codes.numel(), rows * columns) > 2**31 - 1:
        raise ValueError("Jetfire GEMM operands and output must fit signed 32-bit element offsets")


def _needs_cuda_fallback(x: torch.Tensor) -> bool:
    # CUDA custom ops are registered process-wide, even if this SM failed to load.
    # Keep the graph-visible ops for tracing and tensor subclasses.
    return (x.is_cuda and type(x) is torch.Tensor and not torch.compiler.is_compiling()
            and ensure_jetfire_cuda_loaded(device=x.device) is None)


def triton_quantize_block_int8_2d(
    tensor: torch.Tensor, *, scale_format: str = "e8m0", check_finite: bool = False,
    stochastic_rounding: bool = False, seed: int | None = None,
) -> PackedBlockInt8Matrix:
    """Quantize finite CUDA values, using a fresh Philox seed per unseeded SR launch."""
    scale_dtype = _scale_dtype(scale_format)
    _check_float(tensor, "tensor")
    shape = tuple(tensor.shape)
    rows, columns = _matrix_shape(shape)
    k128 = scale_format == _K128
    if k128:
        reference._tile_scale_dtype(scale_format, _BLOCK, columns, stochastic_rounding)
    device = tensor.device
    if device.type != "cuda":
        raise _RequiresCUDA("Triton quantization requires CUDA")
    launch_seed = 0
    if rows and columns:
        if stochastic_rounding:
            launch_seed = (next(_STOCHASTIC_SEEDS) if seed is None else seed) & _UINT64_MASK
        if check_finite:
            # Unary quantization has no GEMM dimensions or padding budget.
            _DISPATCH_TELEMETRY.record(DispatchDecision("triton_int8", "check_finite"))
        else:
            ext = ensure_jetfire_cuda_loaded(device=tensor.device)
            if ext is not None:
                if k128:
                    codes, scales = ext.jf_quantize_k128(tensor)
                else:
                    codes, scales = ext.jf_quantize(tensor, scale_format == "e8m0", stochastic_rounding, launch_seed)
                return PackedBlockInt8Matrix._from_trusted(shape, codes, scales, scale_format)
    row_tiles, col_tiles = ceil_div(rows, _BLOCK), ceil_div(columns, _BLOCK)
    codes = torch.empty((row_tiles * _BLOCK, col_tiles * _BLOCK), dtype=torch.int8, device=device)
    scales = torch.empty((row_tiles, col_tiles), dtype=scale_dtype, device=device)
    if rows and columns:
        quantize, _ = _triton_kernels()
        matrix = tensor if tensor.ndim == 2 else tensor.reshape(rows, columns)
        stride_m, stride_k = matrix.stride()
        if not k128 and (col_tiles == 1 or (stride_m == 1 and stride_k != 1)):
            cta_rows, cta_cols = _QUANT_TILES_PER_CTA, 1
        else:
            cta_rows, cta_cols = 1, _QUANT_TILES_PER_CTA
        grid = (ceil_div(row_tiles, cta_rows), ceil_div(col_tiles, cta_cols))
        debug_options = {"debug": True} if check_finite else {}
        with torch.cuda.device(device):
            quantize[grid](
                matrix, codes, scales, rows, columns, stride_m, stride_k, col_tiles,
                ROW_TILES=cta_rows, COL_TILES=cta_cols,
                IS_E8M0=scale_dtype == torch.uint8, K128=k128, CHECK_FINITE=check_finite, num_warps=_QUANT_WARPS,
                SEED=launch_seed, STOCHASTIC=stochastic_rounding,
                **debug_options,
            )
    return PackedBlockInt8Matrix._from_trusted(shape, codes, scales, scale_format)


def _check_bias(bias: torch.Tensor, columns: int, device: torch.device):
    _check_float(bias, "bias")
    if bias.shape != (columns,) or bias.device != device:
        raise ValueError("bias must have shape (N,) and be on the input device")


def triton_block_int8_matmul(
    left: PackedBlockInt8Matrix,
    right: PackedBlockInt8Matrix,
    *,
    transpose_left: bool = False,
    transpose_right: bool = False,
    bias: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Scale K32 dots, grouping four when both forward operands opt into K128."""
    left_shape, right_shape = _matrix_shape(left.shape), _matrix_shape(right.shape)
    rows, inner = left_shape[::-1] if transpose_left else left_shape
    right_inner, columns = right_shape[::-1] if transpose_right else right_shape
    if inner != right_inner:
        raise ValueError(f"MATMUL inner dimensions differ: {inner} and {right_inner}")
    device = left.codes.device
    if device != right.codes.device:
        raise ValueError("MATMUL operands must be on the same device")
    if dtype not in _FLOAT_DTYPES:
        raise ValueError("Output dtype must be BF16, FP16 or FP32")
    if bias is not None:
        _check_bias(bias, columns, device)
    if device.type != "cuda":
        raise _RequiresCUDA("Triton MATMUL requires CUDA")
    _check_gemm_offsets(left.codes, right.codes, rows, columns)
    out_shape = (rows, columns) if transpose_left else (*left.shape[:-1], columns)
    if not (rows and columns and inner):
        if bias is not None and not inner:
            return bias.to(dtype).expand(out_shape).clone()
        return torch.zeros(out_shape, dtype=dtype, device=device)

    ext = None if transpose_left else ensure_jetfire_cuda_loaded(device=device)
    profile, cooldown = _dispatch_profile(device, ext is not None)
    request, decision = _gemm_dispatch(
        profile, cooldown, rows, columns, inner, dtype, bias.dtype if bias is not None else None,
        left.scale_format, right.scale_format, transpose_left, transpose_right,
        ext is not None and _codes_aligned16(left.codes, right.codes),
    )
    _DISPATCH_TELEMETRY.record(decision)
    if decision.tier == "reject":
        raise ValueError(f"Jetfire GEMM rejected: {decision.reason}")
    if decision.tier.startswith("native_"):
        out = ext.jf_gemm(
            left.codes, left.scales, right.codes, right.scales, bias,
            rows, columns, inner,
            left.scales.dtype == torch.uint8, right.scales.dtype == torch.uint8,
            transpose_right, decision.native_out_code(request), k128=request.k128,
        )
        # The native host handles mixed bias and padding. Narrow the SM75 FP32 result once.
        if "promote_output_bf16_to_fp32" in decision.warnings:
            out = out.to(dtype)
        return out if out.shape == out_shape else out.reshape(out_shape)

    _, gemm = _triton_kernels()
    left_codes = left.codes.T if transpose_left else left.codes
    right_codes = right.codes.T if transpose_right else right.codes
    left_scales = left.scales.T if transpose_left else left.scales
    right_scales = right.scales.T if transpose_right else right.scales
    result = torch.empty(out_shape, dtype=dtype, device=device)

    def grid(meta):
        return (ceil_div(rows, meta["BLOCK_M"]) * ceil_div(columns, meta["BLOCK_N"]),)

    with torch.cuda.device(device):
        gemm[grid](
            left_codes, right_codes, left_scales, right_scales, bias, result,
            rows, columns, inner, *left_codes.stride(), *right_codes.stride(),
            *left_scales.stride(), *right_scales.stride(), bias.stride(0) if bias is not None else 0,
            LEFT_IS_E8M0=left.scales.dtype == torch.uint8, RIGHT_IS_E8M0=right.scales.dtype == torch.uint8,
            TRANS_A=transpose_left, TRANS_B=transpose_right, HAS_BIAS=bias is not None,
        )
    return result


def _linear_quantize(tensor, *, scale_format, **options):
    try:
        return triton_quantize_block_int8_2d(tensor, scale_format=scale_format, **options)
    except _RequiresCUDA:
        if tensor.device.type != "cpu":
            raise
        return _quantize_reference(tensor, scale_format, **options)


def _quantize_reference(tensor, scale_format, **options):
    ref = reference.quantize_block_int8_2d(tensor, scale_format=scale_format, **options)
    packed = pack_reference_to_triton(ref)
    # The physical uint8 grid alone cannot distinguish a shared K128 scale.
    if scale_format == _K128:
        return PackedBlockInt8Matrix._from_trusted(packed.shape, packed.codes, packed.scales, _K128)
    return packed


def _quantize_shared(x: torch.Tensor, scale_format: str) -> tuple[torch.Tensor, torch.Tensor]:
    # The original floating input carries dX for every consumer, including FP32 scales.
    packed = _linear_quantize(x, scale_format=scale_format)
    return packed.codes, packed.scales


def _quantize_shared_fake(x, scale_format):
    rows = ceil_div(prod(x.shape[:-1]), _BLOCK)
    cols = ceil_div(x.shape[-1], _BLOCK)
    return (
        x.new_empty((rows * _BLOCK, cols * _BLOCK), dtype=torch.int8),
        x.new_empty((rows, cols), dtype=_scale_dtype(scale_format)),
    )


if not hasattr(torch.ops.dragon_jetfire, "quantize_shared"):
    _shared_op = torch.library.custom_op("dragon_jetfire::quantize_shared", _quantize_shared, mutates_args=())
    _shared_op.register_fake(_quantize_shared_fake)


def _linear_product(left, right, *, dtype, bias=None, **transpose):
    try:
        return triton_block_int8_matmul(left, right, dtype=dtype, bias=bias, **transpose)
    except _RequiresCUDA:
        if left.codes.device.type != "cpu":
            raise
        return _cpu_product(left, right, dtype=dtype, bias=bias, **transpose)


def _cpu_product(left, right, *, dtype, bias=None, **transpose):
    output = reference.block_int8_matmul(
        unpack_triton_to_reference(left), unpack_triton_to_reference(right), **transpose,
    )
    return (output if bias is None else output + bias.float()).to(dtype)


def _dequantize_weight(codes: torch.Tensor, scales: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    if scales.dtype == torch.uint8:
        scales = decode_e8m0_scales_u8(scales)
    row_tiles, col_tiles = scales.shape
    tiles = codes.reshape(row_tiles, _BLOCK, col_tiles, _BLOCK)
    dense = (tiles * scales[:, None, :, None]).reshape(codes.shape)
    return dense[:shape[0], :shape[1]].to(torch.bfloat16)


def _provider_input_gradient(ctx, dy, dense=None):
    packed = ctx.packed_weight_provider()
    if packed.shape != ctx.weight_shape:
        raise ValueError("Block swap provider returned a different weight shape during backward")
    backward = _resident_linear_backward if _needs_cuda_fallback(dy) else torch.ops.dragon_jetfire.linear_backward.default
    return backward(
        dy, packed.codes, packed.scales, dense, *packed.shape, packed.scale_format,
        ctx.mode, ctx.backward_scale_format, ctx.stochastic_rounding,
    ).reshape(ctx.x_shape)


def _packed_gradients(ctx, dy):
    needs_x, needs_weight = ctx.needs_input_grad[:2]
    if needs_x and ctx.packed_weight_provider is not None:
        return _provider_input_gradient(ctx, dy), None
    x_codes, x_scales, w_codes, w_scales = ctx.saved_tensors
    dx = dw = None
    if needs_x or needs_weight:
        rounding_options = {"stochastic_rounding": True} if ctx.stochastic_rounding else {}
        packed_dy = _linear_quantize(dy, scale_format=ctx.backward_scale_format, **rounding_options)
        if needs_x:
            weight = PackedBlockInt8Matrix._from_trusted(ctx.weight_shape, w_codes, w_scales, ctx.weight_scale_format)
            dx = _linear_product(packed_dy, weight, dtype=ctx.x_dtype)
            if len(ctx.x_shape) != 2:
                dx = dx.reshape(ctx.x_shape)
        if needs_weight:
            activation = PackedBlockInt8Matrix._from_trusted(
                ctx.x_shape, x_codes, x_scales, ctx.x_scale_format,
            )
            dw = _linear_product(packed_dy, activation, transpose_left=True, dtype=ctx.weight_dtype)
    return dx, dw


def _dense_gradients(ctx, dy):
    needs_x, needs_weight = ctx.needs_input_grad[:2]
    x, dense_weight, codes, scales = ctx.saved_tensors
    if needs_x and ctx.packed_weight_provider is not None:
        return _provider_input_gradient(ctx, dy, dense_weight), None
    dx = dw = None
    if (needs_x or needs_weight) and dy.dtype != torch.bfloat16:
        dy = dy.to(torch.bfloat16)
    if needs_x:
        if dense_weight is None:
            dense_weight = _dequantize_weight(codes, scales, ctx.weight_shape)
        elif dense_weight.dtype != torch.bfloat16:
            dense_weight = dense_weight.to(torch.bfloat16)
        dx = dy @ dense_weight
        dx = dx.reshape(ctx.x_shape).to(ctx.x_dtype)
    if needs_weight:
        if x.ndim != 2:
            x = x.reshape(_matrix_shape(ctx.x_shape))
        dw = dy.T @ (x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16))
        dw = dw.to(ctx.weight_dtype)
    return dx, dw


class JetfireTritonLinearFunction(torch.autograd.Function):
    """INT8 forward with dense BF16 or packed INT8 gradient products."""

    @staticmethod
    def forward(
        ctx, x, weight, bias, scale_format, prequantized_weight, weight_bf16_for_backward,
        mode=_DENSE_BACKWARD, backward_scale_format="fp32", stochastic_rounding=False,
    ):
        _scale_dtype(scale_format)
        _check_backward_options(mode, backward_scale_format)
        _check_float(x, "x")
        if weight is not None:
            _check_float(weight, "weight")
        provider = prequantized_weight if callable(prequantized_weight) else None
        packed_weight = provider() if provider is not None else prequantized_weight
        weight_shape = tuple(weight.shape) if weight is not None else (
            packed_weight.shape if packed_weight is not None else ()
        )
        if x.ndim < 1 or len(weight_shape) != 2 or x.shape[-1] != weight_shape[1]:
            raise ValueError("Expected x shaped (*, K) and weight shaped (N, K)")
        if weight is not None and weight.device != x.device:
            raise ValueError("x and weight must be on the same device")
        if bias is not None:
            _check_bias(bias, weight_shape[0], x.device)
        if packed_weight is not None and (packed_weight.shape != weight_shape
                                          or packed_weight.codes.device != x.device):
            raise ValueError("Prequantized weight must match the weight shape and input device")
        if packed_weight is not None and weight is not None and weight.requires_grad:
            raise ValueError("Prequantized weight requires a frozen or omitted dense weight")
        if weight_bf16_for_backward is not None:
            _check_float(weight_bf16_for_backward, "Backward weight")
            if weight_bf16_for_backward.shape != weight_shape or weight_bf16_for_backward.device != x.device:
                raise ValueError("Backward weight must match the weight shape and input device")

        quantize = triton_quantize_block_int8_2d if packed_weight is None else _linear_quantize
        packed_x = quantize(x, scale_format=scale_format)
        if packed_weight is None:
            packed_weight = quantize(weight, scale_format=scale_format)
        result = _linear_product(packed_x, packed_weight, transpose_right=True, bias=bias, dtype=x.dtype)
        needs_x, needs_weight = ctx.needs_input_grad[:2]
        save_packed = needs_x and provider is None
        if mode == _INT8_BACKWARD:
            ctx.save_for_backward(
                packed_x.codes if needs_weight else None, packed_x.scales if needs_weight else None,
                packed_weight.codes if save_packed else None, packed_weight.scales if save_packed else None,
            )
        else:
            dense_weight = weight_bf16_for_backward
            if dense_weight is None and prequantized_weight is None:
                dense_weight = weight
            use_packed = save_packed and dense_weight is None
            ctx.save_for_backward(
                x if needs_weight else None, dense_weight if needs_x else None,
                packed_weight.codes if use_packed else None, packed_weight.scales if use_packed else None,
            )
        ctx.packed_weight_provider = provider if needs_x else None
        ctx.mode, ctx.backward_scale_format = mode, backward_scale_format
        ctx.stochastic_rounding = stochastic_rounding
        ctx.x_scale_format, ctx.weight_scale_format = scale_format, packed_weight.scale_format
        ctx.x_shape, ctx.weight_shape = packed_x.shape, weight_shape
        ctx.x_dtype = x.dtype
        ctx.weight_dtype = weight.dtype if weight is not None else None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        dy = grad_output if grad_output.ndim == 2 else grad_output.reshape(_matrix_shape(tuple(grad_output.shape)))
        with torch.autocast(device_type=dy.device.type, enabled=False):
            gradients = _packed_gradients if ctx.mode == _INT8_BACKWARD else _dense_gradients
            dx, dw = gradients(ctx, dy)
            db = dy.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype) if ctx.needs_input_grad[2] else None
        return (dx, dw, db, None, None, None, None, None, None)[:len(ctx.needs_input_grad)]


def _resident_linear_forward(
    x: torch.Tensor, w_codes: torch.Tensor, w_scales: torch.Tensor,
    bias: torch.Tensor | None, weight_bf16_for_backward: torch.Tensor | None,
    out_features: int, in_features: int, scale_format: str, weight_scale_format: str,
    mode: str, backward_scale_format: str, stochastic_rounding: bool = False,
) -> torch.Tensor:
    _scale_dtype(scale_format)
    _check_backward_options(mode, backward_scale_format)
    _check_float(x, "x")
    weight_shape = (out_features, in_features)
    if x.ndim < 1 or x.shape[-1] != in_features:
        raise ValueError("Expected x shaped (*, K) and weight shaped (N, K)")
    if bias is not None:
        _check_bias(bias, out_features, x.device)
    if w_codes.device != x.device:
        raise ValueError("Prequantized weight must match the weight shape and input device")
    if weight_bf16_for_backward is not None:
        _check_float(weight_bf16_for_backward, "Backward weight")
        if weight_bf16_for_backward.shape != weight_shape or weight_bf16_for_backward.device != x.device:
            raise ValueError("Backward weight must match the weight shape and input device")

    packed_x = _linear_quantize(x, scale_format=scale_format)
    packed_weight = PackedBlockInt8Matrix._from_trusted(weight_shape, w_codes, w_scales, weight_scale_format)
    return _linear_product(packed_x, packed_weight, transpose_right=True, bias=bias, dtype=x.dtype)


def _prequantized_linear_forward(
    x_carrier: torch.Tensor, x_codes: torch.Tensor, x_scales: torch.Tensor,
    w_codes: torch.Tensor, w_scales: torch.Tensor, bias: torch.Tensor | None,
    weight_bf16_for_backward: torch.Tensor | None, out_features: int, in_features: int,
    x_scale_format: str, weight_scale_format: str, mode: str, backward_scale_format: str,
    stochastic_rounding: bool = False,
) -> torch.Tensor:
    _check_backward_options(mode, backward_scale_format)
    _check_float(x_carrier, "x_carrier")
    if x_carrier.ndim < 1 or x_carrier.shape[-1] != in_features:
        raise ValueError("Expected x shaped (*, K) and weight shaped (N, K)")
    weight_shape = (out_features, in_features)
    if weight_bf16_for_backward is not None:
        _check_float(weight_bf16_for_backward, "Backward weight")
        if weight_bf16_for_backward.shape != weight_shape or weight_bf16_for_backward.device != x_carrier.device:
            raise ValueError("Backward weight must match the weight shape and input device")
    packed_x = PackedBlockInt8Matrix._from_trusted(tuple(x_carrier.shape), x_codes, x_scales, x_scale_format)
    packed_w = PackedBlockInt8Matrix._from_trusted(weight_shape, w_codes, w_scales, weight_scale_format)
    for payload in (packed_x, packed_w):
        payload._check_layout()
        if payload.codes.device != x_carrier.device:
            raise ValueError("Payload and carrier must be on the same device")
    if x_carrier.device.type == "cpu":
        if bias is not None:
            _check_bias(bias, out_features, x_carrier.device)
        return _cpu_product(packed_x, packed_w, transpose_right=True, bias=bias, dtype=x_carrier.dtype)
    return triton_block_int8_matmul(packed_x, packed_w, transpose_right=True, bias=bias, dtype=x_carrier.dtype)


def _prequantized_linear_forward_fake(x_carrier, x_codes, x_scales, *args):
    return _resident_linear_forward_fake(x_carrier, *args)


def _resident_linear_forward_fake(
    x, w_codes, w_scales, bias, weight_bf16_for_backward,
    out_features, in_features, scale_format, weight_scale_format, mode, backward_scale_format,
    stochastic_rounding=False,
):
    return x.new_empty((*x.shape[:-1], out_features))


def _resident_linear_backward(
    grad_output: torch.Tensor, w_codes: torch.Tensor | None, w_scales: torch.Tensor | None,
    weight_bf16_for_backward: torch.Tensor | None, out_features: int, in_features: int,
    weight_scale_format: str, mode: str, backward_scale_format: str,
    stochastic_rounding: bool = False,
) -> torch.Tensor:
    weight_shape = (out_features, in_features)
    _check_backward_options(mode, backward_scale_format)
    _check_float(grad_output, "grad_output")
    if not grad_output.ndim or grad_output.shape[-1] != out_features:
        raise ValueError("Expected grad_output shaped (*, out_features)")
    if mode == _INT8_BACKWARD or weight_bf16_for_backward is None:
        if w_codes is None or w_scales is None or w_codes.device != grad_output.device:
            raise ValueError("Expected packed backward weight on the gradient device")
        packed_weight = PackedBlockInt8Matrix._from_trusted(weight_shape, w_codes, w_scales, weight_scale_format)
        packed_weight._check_layout()
    elif weight_bf16_for_backward.shape != weight_shape or weight_bf16_for_backward.device != grad_output.device:
        raise ValueError("Backward weight must match the weight shape and gradient device")
    dy = grad_output if grad_output.ndim == 2 else grad_output.reshape(_matrix_shape(tuple(grad_output.shape)))
    with torch.autocast(device_type=dy.device.type, enabled=False):
        if mode == _INT8_BACKWARD:
            rounding_options = {"stochastic_rounding": True} if stochastic_rounding else {}
            packed_dy = _linear_quantize(dy, scale_format=backward_scale_format, **rounding_options)
            dx = _linear_product(packed_dy, packed_weight, dtype=dy.dtype)
        else:
            dense_weight = weight_bf16_for_backward
            if dense_weight is None:
                dense_weight = _dequantize_weight(w_codes, w_scales, weight_shape)
            dx = dy.to(torch.bfloat16) @ dense_weight.to(torch.bfloat16)
    return dx.reshape((*grad_output.shape[:-1], in_features)).to(grad_output.dtype)


def _resident_linear_backward_fake(
    grad_output, w_codes, w_scales, weight_bf16_for_backward, out_features, in_features,
    weight_scale_format, mode, backward_scale_format, stochastic_rounding=False,
):
    return grad_output.new_empty((*grad_output.shape[:-1], in_features))


def _resident_linear_setup_context(ctx, inputs, output):
    if not ctx.needs_input_grad[0]:
        return
    (
        _, w_codes, w_scales, _, dense_weight, out_features, in_features,
        _, weight_scale_format, mode, backward_scale_format, stochastic_rounding,
    ) = inputs
    if mode == _INT8_BACKWARD:
        dense_weight = None
    if dense_weight is not None:
        w_codes = w_scales = None
    ctx.save_for_backward(w_codes, w_scales, dense_weight)
    ctx.weight_shape = (out_features, in_features)
    ctx.weight_scale_format = weight_scale_format
    ctx.mode = mode
    ctx.backward_scale_format = backward_scale_format
    ctx.stochastic_rounding = stochastic_rounding


def _resident_dx(ctx, grad_output, backward):
    if not ctx.needs_input_grad[0]:
        return None
    return backward(
        grad_output, *ctx.saved_tensors, *ctx.weight_shape,
        ctx.weight_scale_format, ctx.mode, ctx.backward_scale_format, ctx.stochastic_rounding,
    )


def _resident_linear_autograd(ctx, grad_output):
    dx = _resident_dx(ctx, grad_output, torch.ops.dragon_jetfire.linear_backward.default)
    return (dx,) + (None,) * 11


def _prequantized_setup_context(ctx, inputs, output):
    _resident_linear_setup_context(ctx, (inputs[0], *inputs[3:]), output)


def _prequantized_autograd(ctx, grad_output):
    return _resident_linear_autograd(ctx, grad_output) + (None, None)


class _CudaPrequantizedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        result = _prequantized_linear_forward(*inputs)
        _prequantized_setup_context(ctx, inputs, result)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        dx = _resident_dx(ctx, grad_output, _resident_linear_backward)
        return (dx,) + (None,) * 13


if not hasattr(torch.ops.dragon_jetfire, "linear_backward"):
    _backward_op = torch.library.custom_op(
        "dragon_jetfire::linear_backward", _resident_linear_backward, mutates_args=(),
    )
    _backward_op.register_fake(_resident_linear_backward_fake)

if not hasattr(torch.ops.dragon_jetfire, "linear_forward"):
    _forward_op = torch.library.custom_op(
        "dragon_jetfire::linear_forward", _resident_linear_forward, mutates_args=(),
    )
    _forward_op.register_fake(_resident_linear_forward_fake)
    _forward_op.register_autograd(_resident_linear_autograd, setup_context=_resident_linear_setup_context)


if not hasattr(torch.ops.dragon_jetfire, "prequantized_linear_forward"):
    _prequantized_op = torch.library.custom_op(
        "dragon_jetfire::prequantized_linear_forward", _prequantized_linear_forward, mutates_args=(),
    )
    _prequantized_op.register_fake(_prequantized_linear_forward_fake)
    _prequantized_op.register_autograd(_prequantized_autograd, setup_context=_prequantized_setup_context)


def _lora_up_add_any_fallback(base: torch.Tensor, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    _, rank = weight.shape
    delta = torch.matmul(hidden.reshape(-1, rank).to(base.dtype), weight.to(base.dtype).t())
    return base + delta.reshape(base.shape)


def _lora_up_add_any_setup(ctx, inputs, output):
    _, hidden, weight = inputs
    ctx.hidden_shape = hidden.shape
    ctx.save_for_backward(
        hidden if ctx.needs_input_grad[2] else None,
        weight if ctx.needs_input_grad[1] else None,
    )


def _lora_grad_matrix(dy: torch.Tensor) -> torch.Tensor:
    # Preserve the row count for empty feature axes, where reshape(-1, 0) is ambiguous.
    return dy.flatten(0, -2) if dy.ndim > 1 else dy.unsqueeze(0)


def _lora_up_backward(
    grad2d: torch.Tensor,
    hidden_shape: torch.Size,
    lora_h: torch.Tensor | None,
    lora_w: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    # The epilogue matches row counts, so hidden can already be flat even for a 5D base.
    dh = (
        torch.matmul(grad2d, lora_w.to(grad2d.dtype)).reshape(hidden_shape)
        if lora_w is not None
        else None
    )
    dw = (
        torch.matmul(grad2d.t(), lora_h.reshape(-1, lora_h.shape[-1]).to(grad2d.dtype))
        if lora_h is not None
        else None
    )
    return dh, dw


def _lora_up_add_any_bwd(ctx, grad_output):
    hidden, weight = ctx.saved_tensors
    dy = _lora_grad_matrix(grad_output)
    dh, dw = _lora_up_backward(dy, ctx.hidden_shape, hidden, weight)
    return grad_output, dh, dw


def _linear_lora_forward_fallback(
    x: torch.Tensor, w_codes: torch.Tensor, w_scales: torch.Tensor,
    bias: torch.Tensor | None, weight_bf16_for_backward: torch.Tensor | None,
    lora_h: torch.Tensor, lora_w: torch.Tensor,
    out_features: int, in_features: int, scale_format: str, weight_scale_format: str,
    mode: str, backward_scale_format: str, stochastic_rounding: bool = False,
) -> torch.Tensor:
    base = _resident_linear_forward(
        x, w_codes, w_scales, bias, weight_bf16_for_backward,
        out_features, in_features, scale_format, weight_scale_format,
        mode, backward_scale_format, stochastic_rounding,
    )
    return _lora_up_add_any_fallback(base, lora_h, lora_w)


def _prequantized_lora_forward_fallback(
    x_carrier: torch.Tensor, x_codes: torch.Tensor, x_scales: torch.Tensor,
    w_codes: torch.Tensor, w_scales: torch.Tensor, bias: torch.Tensor | None,
    weight_bf16_for_backward: torch.Tensor | None,
    lora_h: torch.Tensor, lora_w: torch.Tensor,
    out_features: int, in_features: int, x_scale_format: str, weight_scale_format: str,
    mode: str, backward_scale_format: str, stochastic_rounding: bool = False,
) -> torch.Tensor:
    base = _prequantized_linear_forward(
        x_carrier, x_codes, x_scales, w_codes, w_scales, bias, weight_bf16_for_backward,
        out_features, in_features, x_scale_format, weight_scale_format,
        mode, backward_scale_format, stochastic_rounding,
    )
    return _lora_up_add_any_fallback(base, lora_h, lora_w)


def _lora_fused_setup_context(ctx, inputs, output, *, prequantized: bool):
    if prequantized:
        _, _, _, w_codes, w_scales, _, dense_weight, lora_h, lora_w, out_features, in_features, _, w_sf, mode, b_sf, sr = inputs
        need_x, need_lh, need_lw = ctx.needs_input_grad[0], ctx.needs_input_grad[7], ctx.needs_input_grad[8]
    else:
        _, w_codes, w_scales, _, dense_weight, lora_h, lora_w, out_features, in_features, _, w_sf, mode, b_sf, sr = inputs
        need_x, need_lh, need_lw = ctx.needs_input_grad[0], ctx.needs_input_grad[5], ctx.needs_input_grad[6]
    if mode == _INT8_BACKWARD:
        dense_weight = None
    if dense_weight is not None:
        w_codes = w_scales = None
    ctx.save_for_backward(
        w_codes if need_x else None,
        w_scales if need_x else None,
        dense_weight if need_x else None,
        lora_h if need_lw else None,
        lora_w if need_lh else None,
    )
    ctx.hidden_shape = lora_h.shape
    ctx.lora_meta = (out_features, in_features, w_sf, mode, b_sf, sr, need_x, prequantized)


def _lora_fused_autograd(ctx, grad_output):
    w_codes, w_scales, dense_weight, lora_h, lora_w = ctx.saved_tensors
    out_features, in_features, w_sf, mode, b_sf, sr, need_x, prequantized = ctx.lora_meta
    # Flatten once: merging strided leading dimensions can copy all of dY.
    dy = _lora_grad_matrix(grad_output)
    dx = None
    if need_x:
        dx = torch.ops.dragon_jetfire.linear_backward.default(
            dy, w_codes, w_scales, dense_weight, out_features, in_features, w_sf, mode, b_sf, sr,
        ).reshape(*grad_output.shape[:-1], in_features)
    dh, dw = _lora_up_backward(dy, ctx.hidden_shape, lora_h, lora_w)
    if prequantized:
        return dx, None, None, None, None, None, None, dh, dw, None, None, None, None, None, None, None
    return dx, None, None, None, None, dh, dw, None, None, None, None, None, None, None


def _linear_lora_setup_context(ctx, inputs, output):
    _lora_fused_setup_context(ctx, inputs, output, prequantized=False)


def _prequantized_lora_setup_context(ctx, inputs, output):
    _lora_fused_setup_context(ctx, inputs, output, prequantized=True)


if not hasattr(torch.ops.dragon_jetfire, "_lora_up_add_any"):
    _lora_up_add_any_op = torch.library.custom_op(
        "dragon_jetfire::_lora_up_add_any", _lora_up_add_any_fallback, mutates_args=(),
    )
    _lora_up_add_any_op.register_fake(lambda base, hidden, weight: base.new_empty(base.shape))
    _lora_up_add_any_op.register_autograd(_lora_up_add_any_bwd, setup_context=_lora_up_add_any_setup)

if not hasattr(torch.ops.dragon_jetfire, "linear_lora_forward"):
    _linear_lora_op = torch.library.custom_op(
        "dragon_jetfire::linear_lora_forward", _linear_lora_forward_fallback, mutates_args=(),
    )
    _linear_lora_op.register_fake(
        lambda x, w_codes, w_scales, bias, dense_w, lora_h, lora_w, out_features, in_features, *rest: x.new_empty((*x.shape[:-1], out_features))
    )
    _linear_lora_op.register_autograd(_lora_fused_autograd, setup_context=_linear_lora_setup_context)

if not hasattr(torch.ops.dragon_jetfire, "prequantized_lora_forward"):
    _prequantized_lora_op = torch.library.custom_op(
        "dragon_jetfire::prequantized_lora_forward", _prequantized_lora_forward_fallback, mutates_args=(),
    )
    _prequantized_lora_op.register_fake(
        lambda xc, x_c, x_s, w_codes, w_scales, bias, dense_w, lora_h, lora_w, out_features, in_features, *rest: xc.new_empty((*xc.shape[:-1], out_features))
    )
    _prequantized_lora_op.register_autograd(_lora_fused_autograd, setup_context=_prequantized_lora_setup_context)


class _JetfirePreQuantizedBlockSwapFn(torch.autograd.Function):
    """Reacquire the frozen slot after the backward wait, never retain its views."""

    @staticmethod
    def forward(ctx, carrier, codes, scales, bias, provider, dense, x_format, mode, backward_format, stochastic):
        packed = provider()
        ctx.packed_weight_provider = provider
        ctx.mode, ctx.backward_scale_format = mode, backward_format
        ctx.stochastic_rounding = stochastic
        ctx.x_shape, ctx.weight_shape = tuple(carrier.shape), packed.shape
        ctx.x_dtype = carrier.dtype
        ctx.save_for_backward(None, dense if mode == _DENSE_BACKWARD else None, None, None)
        forward = (_prequantized_linear_forward if _needs_cuda_fallback(carrier)
                   else torch.ops.dragon_jetfire.prequantized_linear_forward.default)
        return forward(
            carrier, codes, scales, packed.codes, packed.scales, bias, dense, *packed.shape,
            x_format, packed.scale_format, mode, backward_format, stochastic,
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        dy = grad_output.reshape(_matrix_shape(tuple(grad_output.shape)))
        gradients = _packed_gradients if ctx.mode == _INT8_BACKWARD else _dense_gradients
        dx, _ = gradients(ctx, dy)
        return (dx,) + (None,) * 9


def jetfire_triton_prequantized_linear(
    x_carrier: torch.Tensor, x_codes: torch.Tensor, x_scales: torch.Tensor,
    bias: torch.Tensor | None = None, *, x_scale_format: str = "e8m0",
    prequantized_weight: PackedBlockInt8Matrix | Callable[[], PackedBlockInt8Matrix],
    weight_bf16_for_backward: torch.Tensor | None = None, mode: str = _DENSE_BACKWARD,
    backward_scale_format: str = "fp32", stochastic_rounding: bool = False,
) -> torch.Tensor:
    """Multiply existing 32×32 codes. Only the carrier receives a gradient."""
    packed = prequantized_weight
    if callable(packed):
        return _JetfirePreQuantizedBlockSwapFn.apply(
            x_carrier, x_codes, x_scales, bias, packed, weight_bf16_for_backward,
            x_scale_format, mode, backward_scale_format, stochastic_rounding,
        )
    if not isinstance(packed, PackedBlockInt8Matrix) or len(packed.shape) != 2:
        raise ValueError("Prequantized linear requires a frozen packed matrix")
    args = (
        x_carrier, x_codes, x_scales, packed.codes, packed.scales, bias, weight_bf16_for_backward,
        *packed.shape, x_scale_format, packed.scale_format, mode, backward_scale_format, stochastic_rounding,
    )
    if _needs_cuda_fallback(x_carrier):
        return _CudaPrequantizedLinear.apply(*args)
    return torch.ops.dragon_jetfire.prequantized_linear_forward.default(*args)


def _cuda_linear_fallback(x, bias, scale_format, weight, dense, mode, backward_format, stochastic):
    # Use the carrier's input-only backward, including when the bias requires grad.
    codes, scales = _quantize_shared(x, scale_format)
    return jetfire_triton_prequantized_linear(
        x, codes, scales, bias, x_scale_format=scale_format, prequantized_weight=weight,
        weight_bf16_for_backward=dense, mode=mode, backward_scale_format=backward_format,
        stochastic_rounding=stochastic,
    )


class _JetfireBlockSwapLoraFn(torch.autograd.Function):
    """Fused Jetfire+LoRA forward over block-swapped providers without retaining slot views."""

    @staticmethod
    def forward(
        ctx, x, x_codes, x_scales, lora_h, lora_w, bias, provider, dense,
        scale_format, mode, backward_format, stochastic,
    ):
        packed = provider()
        need_x = bool(ctx.needs_input_grad[0])
        need_lh = bool(ctx.needs_input_grad[3])
        need_lw = bool(ctx.needs_input_grad[4])
        ctx.packed_weight_provider = provider if need_x else None
        ctx.mode, ctx.backward_scale_format = mode, backward_format
        ctx.stochastic_rounding = stochastic
        ctx.x_shape, ctx.weight_shape = tuple(x.shape), packed.shape
        ctx.hidden_shape = lora_h.shape
        ctx.need_x = need_x
        ctx.save_for_backward(
            dense if (need_x and mode == _DENSE_BACKWARD) else None,
            lora_h if need_lw else None,
            lora_w if need_lh else None,
        )
        if x_codes is None:
            return torch.ops.dragon_jetfire.linear_lora_forward.default(
                x, packed.codes, packed.scales, bias, dense, lora_h, lora_w,
                *packed.shape, scale_format, packed.scale_format, mode, backward_format, stochastic,
            )
        return torch.ops.dragon_jetfire.prequantized_lora_forward.default(
            x, x_codes, x_scales, packed.codes, packed.scales, bias, dense, lora_h, lora_w,
            *packed.shape, scale_format, packed.scale_format, mode, backward_format, stochastic,
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        dense, lora_h, lora_w = ctx.saved_tensors
        with torch.autocast(device_type=grad_output.device.type, enabled=False):
            dy = _lora_grad_matrix(grad_output)
            dx = _provider_input_gradient(ctx, dy, dense) if ctx.need_x else None
            dh, dw = _lora_up_backward(dy, ctx.hidden_shape, lora_h, lora_w)
        return (dx, None, None, dh, dw) + (None,) * 7


def jetfire_triton_prequantized_lora_linear(
    x_carrier: torch.Tensor, x_codes: torch.Tensor, x_scales: torch.Tensor,
    lora_h: torch.Tensor, lora_w: torch.Tensor,
    bias: torch.Tensor | None = None, *, x_scale_format: str = "e8m0",
    prequantized_weight: PackedBlockInt8Matrix | Callable[[], PackedBlockInt8Matrix],
    weight_bf16_for_backward: torch.Tensor | None = None, mode: str = _DENSE_BACKWARD,
    backward_scale_format: str = "fp32", stochastic_rounding: bool = False,
) -> torch.Tensor:
    """Multiply prequantized activations with frozen weight and fuse LoRA up epilogue."""
    if _needs_cuda_fallback(x_carrier):
        base = jetfire_triton_prequantized_linear(
            x_carrier, x_codes, x_scales, bias, x_scale_format=x_scale_format,
            prequantized_weight=prequantized_weight, weight_bf16_for_backward=weight_bf16_for_backward,
            mode=mode, backward_scale_format=backward_scale_format, stochastic_rounding=stochastic_rounding,
        )
        return _lora_up_add_any_fallback(base, lora_h, lora_w)
    if callable(prequantized_weight):
        return _JetfireBlockSwapLoraFn.apply(
            x_carrier, x_codes, x_scales, lora_h, lora_w, bias, prequantized_weight,
            weight_bf16_for_backward, x_scale_format, mode, backward_scale_format, stochastic_rounding,
        )
    if not isinstance(prequantized_weight, PackedBlockInt8Matrix) or len(prequantized_weight.shape) != 2:
        raise ValueError("Prequantized linear requires a frozen packed matrix")
    return torch.ops.dragon_jetfire.prequantized_lora_forward.default(
        x_carrier, x_codes, x_scales, prequantized_weight.codes, prequantized_weight.scales, bias,
        weight_bf16_for_backward, lora_h, lora_w, *prequantized_weight.shape, x_scale_format,
        prequantized_weight.scale_format, mode, backward_scale_format, stochastic_rounding,
    )


def jetfire_triton_linear_lora(
    x: torch.Tensor,
    lora_h: torch.Tensor,
    lora_w: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    scale_format: str = "e8m0",
    prequantized_weight: PackedBlockInt8Matrix | Callable[[], PackedBlockInt8Matrix],
    weight_bf16_for_backward: torch.Tensor | None = None,
    mode: str = _DENSE_BACKWARD,
    backward_scale_format: str = "fp32",
    stochastic_rounding: bool = False,
) -> torch.Tensor:
    """Quantize activations and multiply frozen weight with fused LoRA up epilogue."""
    if _needs_cuda_fallback(x):
        base = _cuda_linear_fallback(
            x, bias, scale_format, prequantized_weight, weight_bf16_for_backward,
            mode, backward_scale_format, stochastic_rounding,
        )
        return _lora_up_add_any_fallback(base, lora_h, lora_w)
    if callable(prequantized_weight):
        return _JetfireBlockSwapLoraFn.apply(
            x, None, None, lora_h, lora_w, bias, prequantized_weight,
            weight_bf16_for_backward, scale_format, mode, backward_scale_format, stochastic_rounding,
        )
    if not isinstance(prequantized_weight, PackedBlockInt8Matrix) or len(prequantized_weight.shape) != 2:
        raise ValueError("Expected x shaped (*, K) and weight shaped (N, K)")
    return torch.ops.dragon_jetfire.linear_lora_forward.default(
        x, prequantized_weight.codes, prequantized_weight.scales, bias, weight_bf16_for_backward,
        lora_h, lora_w, *prequantized_weight.shape, scale_format, prequantized_weight.scale_format,
        mode, backward_scale_format, stochastic_rounding,
    )


def _autocast_linear_input(x: torch.Tensor) -> torch.Tensor:
    # CUDA AMP promotes layer_norm to FP32. Match the following nn.Linear's
    # BF16 input policy before quantization and before choosing the LoRA path.
    if (x.is_cuda and x.dtype == torch.float32 and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16):
        return x.bfloat16()
    return x


def jetfire_triton_linear(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    *,
    scale_format: str = "e8m0",
    prequantized_weight: PackedBlockInt8Matrix | Callable[[], PackedBlockInt8Matrix] | None = None,
    weight_bf16_for_backward: torch.Tensor | None = None,
    mode: str = _DENSE_BACKWARD,
    backward_scale_format: str = "fp32",
    stochastic_rounding: bool = False,
) -> torch.Tensor:
    """Run Jetfire, optionally reading frozen weights from a block-swap provider.

    Resident packed weights use graph-visible custom ops and only compute dx.
    The offloader can overwrite a forward's execution storage. A provider is
    called again after the backward wait instead of saving views of that slot.
    Stochastic rounding only applies when quantizing the INT8 backward input.
    """
    if weight is None:
        x = _autocast_linear_input(x)
    if weight is None and isinstance(prequantized_weight, PackedBlockInt8Matrix):
        if len(prequantized_weight.shape) != 2:
            raise ValueError("Expected x shaped (*, K) and weight shaped (N, K)")
        if _needs_cuda_fallback(x):
            return _cuda_linear_fallback(
                x, bias, scale_format, prequantized_weight, weight_bf16_for_backward,
                mode, backward_scale_format, stochastic_rounding,
            )
        return torch.ops.dragon_jetfire.linear_forward.default(
            x, prequantized_weight.codes, prequantized_weight.scales, bias, weight_bf16_for_backward,
            *prequantized_weight.shape, scale_format, prequantized_weight.scale_format, mode, backward_scale_format,
            stochastic_rounding,
        )
    return JetfireTritonLinearFunction.apply(
        x, weight, bias, scale_format, prequantized_weight, weight_bf16_for_backward, mode, backward_scale_format,
        stochastic_rounding,
    )


def _check_k128_scales(scales, width):
    if width % 128:
        raise ValueError("Jetfire K128 requires a multiple of 128 columns")
    groups = scales.reshape(-1, 4)
    if not torch.equal(groups, groups[:, :1].expand_as(groups)):
        raise ValueError("Expected four identical E8M0 scales per K128 group")


def _check_k128_state(module, state_dict, prefix, *args):
    # Old K32 checkpoints have identical buffer shapes. Validate before assign/copy.
    scales = state_dict.get(prefix + "scale_bits")
    if scales is None:
        return
    if scales.dtype != torch.uint8 or scales.shape != module.scale_bits.shape or not scales.is_contiguous():
        raise ValueError(f"Invalid Jetfire K128 scale grid at {prefix}scale_bits")
    _check_k128_scales(scales, module.in_features)


class JetfireTritonLinear(torch.nn.Module):
    """Wrap a linear weight or a frozen packed payload for additive LoRA."""

    _is_jetfire_triton_linear: bool = True

    def __init__(
        self,
        weight: torch.Tensor | PackedBlockInt8Matrix,
        bias: torch.Tensor | None = None,
        *,
        scale_format: str = "e8m0",
        trainable: bool = False,
        weight_bf16_for_backward: torch.Tensor | None = None,
        mode: str = _DENSE_BACKWARD,
        backward_scale_format: str = "fp32",
        block_swap: bool = False,
        stochastic_rounding: bool = False,
    ):
        super().__init__()
        _check_backward_options(mode, backward_scale_format)
        if block_swap and (trainable or weight_bf16_for_backward is not None):
            raise ValueError("Jetfire block swap requires frozen weights without a dense backward copy")
        self.mode, self.backward_scale_format = mode, backward_scale_format
        self.stochastic_rounding = stochastic_rounding
        packed = weight if isinstance(weight, PackedBlockInt8Matrix) else None
        if len(weight.shape) != 2:
            raise ValueError("Linear weight must have shape (N, K)")
        self.out_features, self.in_features = weight.shape
        if trainable:
            if packed is not None or weight_bf16_for_backward is not None:
                raise ValueError("Trainable weights require an online dense weight")
            _check_float(weight, "weight")
            self.weight = torch.nn.Parameter(weight.detach())
            self.bias = torch.nn.Parameter(bias.detach()) if bias is not None else None
            self.scale_format = scale_format
            self.compute_dtype = weight.dtype
        else:
            if packed is None:
                packed = _linear_quantize(weight, scale_format=scale_format)
            self.register_parameter("weight", None)
            bias = bias.detach() if bias is not None else None
            scale_bits = packed.scales.view(torch.int32) if packed.scale_format == "fp32" else packed.scales
            for name, tensor in (("bias", bias), ("codes", packed.codes), ("scale_bits", scale_bits)):
                if block_swap and tensor is not None:
                    self.add_module(_SWAP_BUFFERS[name], BlockSwapManagedTensor(tensor))
                else:
                    self.register_buffer(name, tensor)
            self.scale_format = packed.scale_format
            if self.scale_format == _K128 and not block_swap:
                self.register_load_state_dict_pre_hook(_check_k128_state)
            self.compute_dtype = weight.dtype if isinstance(weight, torch.Tensor) else torch.bfloat16
        self.register_buffer("weight_bf16_for_backward", weight_bf16_for_backward.detach()
                             if weight_bf16_for_backward is not None else None)

    def __getattr__(self, name: str):
        payload_name = _SWAP_BUFFERS.get(name)
        if payload_name is not None:
            payload = self._modules.get(payload_name)
            if isinstance(payload, BlockSwapManagedTensor):
                return payload.weight
        return super().__getattr__(name)

    @property
    def scales(self) -> torch.Tensor:
        return self.scale_bits.view(torch.float32) if self.scale_format == "fp32" else self.scale_bits

    def _pack(self) -> PackedBlockInt8Matrix:
        # Scale values were validated at construction or load. Only check metadata
        # here so CUDA graphs and swapped projections never sync to the host.
        packed = PackedBlockInt8Matrix._from_trusted(
            (self.out_features, self.in_features), self.codes, self.scales, self.scale_format,
        )
        packed._check_layout()
        return packed

    @property
    def packed_weight(self) -> PackedBlockInt8Matrix | None:
        return self._pack() if self.weight is None else None

    def _jetfire_base_forward(self, x: torch.Tensor) -> torch.Tensor:
        return JetfireTritonLinear.forward(self, x)

    def _jetfire_prequant_base_forward(self, x_carrier, x_codes, x_scales, x_scale_format):
        return self.forward_prequantized(x_carrier, x_codes, x_scales, x_scale_format)

    def _jetfire_fused_lora_forward(self, x: torch.Tensor, lora_h: torch.Tensor, lora_w: torch.Tensor) -> torch.Tensor:
        if self.weight is not None:
            raise ValueError("Fused LoRA linear requires a frozen packed weight")
        device = x.device
        bias, dense = self.bias, self.weight_bf16_for_backward
        return jetfire_triton_linear_lora(
            x, lora_h, lora_w, bias.to(device) if bias is not None and bias.device != device else bias,
            scale_format=self.scale_format, prequantized_weight=_packed_for_input(self, self._pack, device),
            weight_bf16_for_backward=dense.to(device) if dense is not None and dense.device != device else dense,
            mode=self.mode, backward_scale_format=self.backward_scale_format,
            stochastic_rounding=self.stochastic_rounding,
        )

    def _jetfire_prequant_fused_lora_forward(
        self, x_carrier, x_codes, x_scales, x_scale_format, lora_h, lora_w,
    ):
        return self.forward_prequantized_lora(x_carrier, x_codes, x_scales, x_scale_format, lora_h, lora_w)

    def forward_prequantized(self, x_carrier, x_codes, x_scales, x_scale_format):
        if self.weight is not None:
            raise ValueError("Prequantized linear requires a frozen packed weight")
        if getattr(self, "_jetfire_rowwise", False):
            from .jetfire_rowwise import rowwise_linear

            return rowwise_linear(
                x_carrier, self._pack, self.mode, self.backward_scale_format, self.stochastic_rounding,
                codes=x_codes, scales=x_scales, x_format=x_scale_format,
            )
        device = x_carrier.device
        bias, dense = self.bias, self.weight_bf16_for_backward
        return jetfire_triton_prequantized_linear(
            x_carrier, x_codes, x_scales, bias.to(device) if bias is not None and bias.device != device else bias,
            x_scale_format=x_scale_format, prequantized_weight=_packed_for_input(self, self._pack, device),
            weight_bf16_for_backward=dense.to(device) if dense is not None and dense.device != device else dense,
            mode=self.mode, backward_scale_format=self.backward_scale_format,
            stochastic_rounding=self.stochastic_rounding,
        )

    def forward_prequantized_lora(self, x_carrier, x_codes, x_scales, x_scale_format, lora_h, lora_w):
        if self.weight is not None:
            raise ValueError("Prequantized linear requires a frozen packed weight")
        device = x_carrier.device
        bias, dense = self.bias, self.weight_bf16_for_backward
        return jetfire_triton_prequantized_lora_linear(
            x_carrier, x_codes, x_scales, lora_h, lora_w,
            bias.to(device) if bias is not None and bias.device != device else bias,
            x_scale_format=x_scale_format, prequantized_weight=_packed_for_input(self, self._pack, device),
            weight_bf16_for_backward=dense.to(device) if dense is not None and dense.device != device else dense,
            mode=self.mode, backward_scale_format=self.backward_scale_format,
            stochastic_rounding=self.stochastic_rounding,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_jetfire_rowwise", False):
            from .jetfire_rowwise import rowwise_linear

            return rowwise_linear(x, self._pack, self.mode, self.backward_scale_format, self.stochastic_rounding)
        weight, bias, backward_weight = self.weight, self.bias, self.weight_bf16_for_backward
        device = x.device
        packed = None if weight is not None else _packed_for_input(self, self._pack, device)
        if packed is not None:
            if bias is not None and bias.device != device:
                bias = bias.to(device=device)
            if backward_weight is not None and backward_weight.device != device:
                backward_weight = backward_weight.to(device=device)
        return jetfire_triton_linear(
            x, weight, bias, scale_format=self.scale_format,
            prequantized_weight=packed, weight_bf16_for_backward=backward_weight,
            mode=self.mode, backward_scale_format=self.backward_scale_format,
            stochastic_rounding=self.stochastic_rounding,
        )
