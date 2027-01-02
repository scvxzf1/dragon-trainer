"""Frozen base autograd and backend dispatch, with optional rowwise LoRA epilogues."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MethodType
from typing import Callable

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable

from . import _reference as ref
from ._transpose import TransposeScratch
from .quant import Packed, quant_block32, quant_groupwise, quant_rows

BACKENDS = ("int_mm", "cublaslt_int8", "triton_rowwise", "triton_groupwise", "tilelang_rowwise", "tilelang_k32")
# No module-global activation cache. Scope one producer to its consumers (including replay).
_prequant: ContextVar[tuple[Tensor, Packed] | None] = ContextVar("composable_int8_input", default=None)


@dataclass(frozen=True)
class Options:
    backend: str
    wt_mode: str
    stochastic_dy: bool
    group_size: int
    hadamard_group: int
    cache: str | None
    fuse_lora: bool = False
    sr_mode: str = "fast_hash"
    scratch: TransposeScratch = field(default_factory=TransposeScratch, init=False, compare=False, repr=False)

    @property
    def group(self) -> int:
        return self.group_size if self.backend == "triton_groupwise" else 0

    @property
    def square(self) -> bool:
        return self.backend == "tilelang_k32"

    def pack(self, x: Tensor) -> Packed:
        if self.square:
            return quant_block32(x, pow2=True)
        if self.group:
            return quant_groupwise(x, group_size=self.group)
        return quant_rows(x, hadamard_group=self.hadamard_group)


def _out_dtype(dtype: torch.dtype) -> torch.dtype:
    return dtype if dtype in (torch.bfloat16, torch.float16) else torch.bfloat16


def _layer_w(layer: nn.Linear) -> Tensor:
    payload = layer._modules.get("_ci8_w_payload")
    return payload.weight if payload is not None else layer._ci8_w


def _layer_wt(layer: nn.Linear) -> Tensor | None:
    payload = layer._modules.get("_ci8_wt_payload")
    return payload.weight if payload is not None else layer._ci8_wt


def _layer_scale(layer: nn.Linear) -> Tensor:
    payload = layer._modules.get("_ci8_scale_bits_payload")
    bits = payload.weight if payload is not None else layer._ci8_scale_bits
    return bits.view(torch.float32)


def _layer_bias(layer: nn.Linear) -> Tensor | None:
    payload = layer._modules.get("_ci8_bias_payload")
    return payload.weight if payload is not None else layer.bias


def _forward(q: Tensor, sx: Tensor, w: Tensor, sw: Tensor, bias: Tensor | None, opt: Options,
             out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    if q.device.type == "cpu":
        y = ref.dequantize(q, sx, opt.square) @ ref.dequantize(w, sw, opt.square).T
        return y if bias is None else y + bias.float()
    if opt.backend == "int_mm":
        from .vendor_gemm import int_mm_fwd
        return int_mm_fwd(q, w, sx, sw, bias, out_dtype=out_dtype)
    if opt.backend == "cublaslt_int8":
        from .vendor_gemm import cublaslt_int8_fwd
        return cublaslt_int8_fwd(q, w, sx, sw, bias, out_dtype=out_dtype)
    if opt.group:
        from .triton_gemm import triton_groupwise_fwd
        return triton_groupwise_fwd(q, w, sx, sw, bias, group_size=opt.group, tuner_cache_dir=opt.cache,
                                    out_dtype=out_dtype)
    if opt.backend == "triton_rowwise":
        from .triton_gemm import triton_rowwise_fwd as run
    elif opt.square:
        from .tilelang_gemm import tilelang_k32_fwd as run
    else:
        from .tilelang_gemm import tilelang_rowwise_fwd as run
    return run(q, w, sx, sw, bias, tuner_cache_dir=opt.cache, out_dtype=out_dtype)


def _backward(dy: Tensor, w: Tensor, sw: Tensor, opt: Options,
              lora: tuple[Tensor, Tensor] | None = None,
              out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    sr = opt.stochastic_dy
    low = -(2**31) if opt.sr_mode == "fast_hash" else 0
    seed = int(torch.randint(low, 2**31, (), device="cpu")) if sr else 0
    if opt.group:
        # Groupwise dX quantizes dY on chip.
        q, s = dy, None
    elif opt.square:
        q, s = quant_block32(dy, stochastic=sr, seed=seed, sr_mode=opt.sr_mode)
    else:
        # sw indexes the contraction axis. Multiplying the GEMM output by sw is incorrect.
        q, s = quant_rows(dy, col_scale=sw, stochastic=sr, seed=seed, sr_mode=opt.sr_mode)
    if opt.wt_mode == "scratch":
        # Only the codes change layout. All backends (and their tuners) see W_T.
        with opt.scratch.transpose(w) as wt:
            return _dgrad(q, wt, s, sw, opt, "prepacked", seed, lora, out_dtype=out_dtype)
    return _dgrad(q, w, s, sw, opt, opt.wt_mode, seed, lora, out_dtype=out_dtype)


def _dgrad(q: Tensor, w: Tensor, s: Tensor | None, sw: Tensor, opt: Options,
           mode: str, seed: int, lora: tuple[Tensor, Tensor] | None,
           out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    sr, h = opt.stochastic_dy, opt.hadamard_group
    if q.device.type == "cpu":
        original = w.t() if mode == "prepacked" else w
        if opt.group:
            return ref.grouped_dx(q, original, sw, opt.group, sr, seed, opt.sr_mode)
        if opt.square:
            return ref.dequantize(q, s, True) @ ref.dequantize(original, sw, True)
        dx = ref.hadamard((q.float() @ original.float()) * s[:, None], h)
        return dx if lora is None else dx + lora[0].float() @ lora[1].float()
    if opt.group:
        from .triton_gemm import triton_groupwise_dgrad
        return triton_groupwise_dgrad(q.contiguous(), w, sw, group_size=opt.group, wt_mode=mode,
                                       stochastic=sr, seed=seed, quantize_dy=True, tuner_cache_dir=opt.cache,
                                       sr_mode=opt.sr_mode, out_dtype=out_dtype)
    if opt.square:
        from .tilelang_gemm import tilelang_k32_dgrad
        return tilelang_k32_dgrad(q, w, s, sw, wt_mode=mode, tuner_cache_dir=opt.cache, out_dtype=out_dtype)
    if lora is not None:
        if opt.backend == "cublaslt_int8":
            from .vendor_gemm import cublaslt_int8_dgrad_lora as run_dx_lora
        elif opt.backend == "int_mm":
            from .vendor_gemm import int_mm_dgrad_lora as run_dx_lora
        else:
            from .triton_gemm import triton_rowwise_dgrad_lora as run_dx_lora
        return run_dx_lora(q, w, s, *lora, wt_mode=mode, hadamard_group=h,
                           **({} if opt.backend in ("cublaslt_int8", "int_mm") else {"tuner_cache_dir": opt.cache}),
                           out_dtype=out_dtype)
    if opt.backend == "int_mm":
        from .vendor_gemm import int_mm_dgrad
        return int_mm_dgrad(q, w, s, wt_mode=mode, hadamard_group=h, out_dtype=out_dtype)
    if opt.backend == "cublaslt_int8":
        from .vendor_gemm import cublaslt_int8_dgrad
        return cublaslt_int8_dgrad(q, w, s, wt_mode=mode, hadamard_group=h, out_dtype=out_dtype)
    if opt.backend == "tilelang_rowwise":
        from .tilelang_gemm import tilelang_rowwise_dgrad
        return tilelang_rowwise_dgrad(q, w, s, wt_mode=mode, tuner_cache_dir=opt.cache, out_dtype=out_dtype)
    from .triton_gemm import triton_rowwise_dgrad
    return triton_rowwise_dgrad(q, w, s, wt_mode=mode, hadamard_group=h, tuner_cache_dir=opt.cache,
                                out_dtype=out_dtype)


class _FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, layer: nn.Linear, opt: Options, packed: Packed | None) -> Tensor:
        ctx.layer, ctx.opt, ctx.dtype = layer, opt, x.dtype
        q, sx = packed if packed is not None else opt.pack(x.reshape(-1, x.size(-1)))
        sw = _layer_scale(layer)
        y = _forward(q, sx, _layer_w(layer), sw, _layer_bias(layer), opt, out_dtype=_out_dtype(x.dtype))
        return y.view(*x.shape[:-1], layer.out_features).to(x.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: Tensor):
        layer = ctx.layer
        w = _layer_wt(layer) if ctx.opt.wt_mode == "prepacked" else _layer_w(layer)
        sw = _layer_scale(layer)
        dx = _backward(dy.reshape(-1, dy.size(-1)), w, sw, ctx.opt, out_dtype=_out_dtype(ctx.dtype))
        return dx.view(*dy.shape[:-1], layer.in_features).to(ctx.dtype), None, None, None


class _FrozenLinearLoRA(torch.autograd.Function):
    """Only the small rank projection crosses the GEMM boundary in either direction."""

    @staticmethod
    def forward(ctx, x, d, u, scale, layer, opt, packed, mask):
        rows = x.reshape(-1, layer.in_features)
        q, sx = packed if packed is not None else opt.pack(rows)
        w = _layer_w(layer)
        sw = _layer_scale(layer)
        bias = _layer_bias(layer)
        h = rows @ d.T
        if mask is not None:
            h = (h.view(*x.shape[:-1], h.size(1)) * mask).to(h.dtype).reshape_as(h)
        need_x, need_d, need_u = ctx.needs_input_grad[:3]
        ctx.layer, ctx.opt, ctx.scale = layer, opt, scale
        ctx.save_for_backward(rows if need_d else None, d if need_x else None,
                              u if need_x or need_d else None, h if need_u else None, mask)
        if x.device.type == "cpu":
            y = _forward(q, sx, w, sw, bias, opt) + scale * (h.float() @ u.float().T)
        else:
            if opt.backend == "cublaslt_int8":
                from .vendor_gemm import cublaslt_int8_fwd_lora as run_fwd_lora
            elif opt.backend == "int_mm":
                from .vendor_gemm import int_mm_fwd_lora as run_fwd_lora
            else:
                from .triton_gemm import triton_rowwise_fwd_lora as run_fwd_lora
            y = run_fwd_lora(q, w, sx, sw, bias, h, u, scale,
                             **({} if opt.backend in ("cublaslt_int8", "int_mm") else {"tuner_cache_dir": opt.cache}),
                             out_dtype=_out_dtype(x.dtype))
        return y.view(*x.shape[:-1], layer.out_features).to(x.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, d, u, h, mask = ctx.saved_tensors
        need_x, need_d, need_u = ctx.needs_input_grad[:3]
        layer, opt, scale = ctx.layer, ctx.opt, ctx.scale
        rows = dy.reshape(-1, layer.out_features)
        dx = dd = du = None
        if need_u:
            du = rows.T @ h
            if scale != 1.:
                du.mul_(scale)
        if need_d or need_x:
            dh = rows @ u
            if scale != 1.:
                dh.mul_(scale)
            if mask is not None:
                dh = (dh.view(*dy.shape[:-1], dh.size(1)) * mask).to(dh.dtype).reshape_as(dh)
            if need_d:
                dd = dh.T @ x
            if need_x:
                w = _layer_wt(layer) if opt.wt_mode == "prepacked" else _layer_w(layer)
                sw = _layer_scale(layer)
                dx = _backward(rows, w, sw, opt, (dh, d), out_dtype=_out_dtype(dy.dtype))
                dx = dx.view(*dy.shape[:-1], layer.in_features).to(dy.dtype)
        return dx, dd, du, None, None, None, None, None


def _projection_dtype(x: Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _input(layer: nn.Linear, x: Tensor, dtype: torch.dtype | None = None) -> tuple[Tensor, Packed | None]:
    if x.shape[-1] != layer.in_features or x.device != _layer_w(layer).device:
        raise ValueError("INT8 base and input must have compatible widths and devices")
    # Check the producer's carrier identity before any cast or reshape.
    shared = _prequant.get()
    packed = shared[1] if shared is not None and shared[0] is x else None
    dtype = dtype or _projection_dtype(x)
    return (x if x.dtype == dtype else x.to(dtype)), packed


def make_base(layer: nn.Linear, opt: Options) -> Callable[[Tensor], Tensor]:
    def forward(x: Tensor) -> Tensor:
        x, packed = _input(layer, x)
        return _FrozenLinear.apply(x, layer, opt, packed)

    return forward


def bind_lora(layer: nn.Linear, adapter: nn.Module, opt: Options) -> None:
    from networks.lora_modules.base import _has_lora_hooks, _lora_weight
    from networks.lora_modules.lora import LoRAModule

    if (type(adapter) is not LoRAModule or getattr(layer.forward, "__func__", None) is not LoRAModule.forward
            or not 1 <= adapter.lora_dim <= 64 or adapter.dropout or adapter.rank_dropout or adapter.module_dropout):
        return
    original, base = adapter.forward, adapter.org_forward

    def forward(self, x):
        down, up = self.lora_down, self.lora_up
        if (not self.enabled or self._fused or self.org_forward is not base or self._has_channel_scale
                or self.dropout or self.rank_dropout or self.module_dropout or x.ndim < 2
                or isinstance(self.multiplier, Tensor) or isinstance(self.scale, Tensor)
                or any(type(m) is not nn.Linear or m.bias is not None or _has_lora_hooks(m) for m in (down, up))):
            return original(x)
        # A fallback calls the base's _input itself. Check before casting the full activation.
        if x.device.type == "cpu" and torch.is_autocast_enabled("cpu"):
            return original(x)
        dtype = _projection_dtype(x)
        if dtype not in (torch.bfloat16, torch.float16) and not (x.device.type == "cpu" and dtype == torch.float32):
            return original(x)
        mask = self._timestep_mask if self.training and self._timestep_mask_active else None
        if mask is not None and mask.requires_grad:
            return original(x)
        value, packed = _input(layer, x, dtype)
        # Outside Function.forward so batch casts retain the gradient edges to FP32 masters.
        d = _lora_weight(down.weight, value.dtype).contiguous()
        u = _lora_weight(up.weight, value.dtype).contiguous()
        return _FrozenLinearLoRA.apply(value, d, u, float(self.multiplier * self.scale), layer, opt, packed, mask)

    # apply_to copied a bound method. Keep both entry points and batch-cast discovery in sync.
    adapter.forward = layer.forward = MethodType(forward, adapter)
