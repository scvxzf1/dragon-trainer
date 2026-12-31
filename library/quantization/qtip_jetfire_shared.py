"""Share a signed H64 activation and its inverse across frozen QTIP projections."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import MethodType
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from ._jetfire_cuda_ops import is_jetfire_cuda_loaded
from .jetfire_runtime import _has_hooks
from .jetfire_triton import _linear_product, _linear_quantize, _lora_up_backward
from .qtip_jetfire import (
    QtipJetfireLinear,
    _check_stochastic_rounding,
    _enabled_unpack_cache,
    _prequantized_lora_product,
    _unpack_weight,
    _validate_linear_inputs,
    rotate_and_quantize_activation,
)
from .qtip_trellis import QtipConfig, QtipTrellisTensor
from .qtip_triton import _apply_hadamard64, _sign_mask

if TYPE_CHECKING:
    from networks.lora_modules.lora import LoRAModule

_Provider = Callable[[], QtipTrellisTensor]
_Weight = QtipTrellisTensor | _Provider
_BASE_FORWARD = QtipJetfireLinear.forward


def _rotation_key(config: QtipConfig) -> tuple[int, str, int, bool, int]:
    # bits, L and seq_len affect only the individual weight decoders.
    return (config.hadamard_block_size, config.decoder_mode, config.V, config.two_sided, _sign_mask(config))


def _resolve(source: _Weight) -> QtipTrellisTensor:
    weight = source() if callable(source) else source
    if not isinstance(weight, QtipTrellisTensor):
        raise TypeError("QTIP weight or provider must supply a QtipTrellisTensor")
    return weight


@dataclass(frozen=True)
class _WeightRef:
    shape: tuple[int, int]
    config: QtipConfig
    source: int | _Provider

    def load(self, saved: tuple[torch.Tensor, ...], device: torch.device) -> QtipTrellisTensor:
        if isinstance(self.source, int):
            return QtipTrellisTensor(self.shape, saved[self.source], saved[self.source + 1], self.config)
        weight = _resolve(self.source)
        if weight.shape != self.shape:
            raise ValueError(
                f"QTIP provider changed shape from {self.shape} to {weight.shape} during backward"
            )
        if weight.config != self.config:
            raise ValueError("QTIP provider changed config or sign_mask during backward")
        if weight.packed_codes.device != device or weight.scales.device != device:
            raise ValueError("QTIP provider changed device during backward")
        return weight


class QtipJetfireSharedLinearFunction(torch.autograd.Function):
    """Frozen multi-output linear. Each bias is a separate autograd input."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        sources: tuple[_Weight, ...],
        scale_format: str,
        backward_scale_format: str,
        stochastic_rounding: bool,
        *biases: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        if not sources or len(sources) != len(biases):
            raise ValueError("Expected non-empty QTIP weights and the same number of biases")
        _check_stochastic_rounding(stochastic_rounding)
        weights = tuple(_resolve(source) for source in sources)
        config = weights[0].config
        needs_x = ctx.needs_input_grad[0] and x.numel() > 0
        saved: list[torch.Tensor] = []
        refs: list[_WeightRef] = []
        for source, weight, bias in zip(sources, weights, biases, strict=True):
            padded_cols = _validate_linear_inputs(x, weight, bias, scale_format, backward_scale_format)
            if _rotation_key(weight.config) != _rotation_key(config):
                raise ValueError("Shared QTIP weights must have matching rotation config and sign_mask")
            if bias is not None and bias.dtype != x.dtype:
                raise ValueError("QTIP bias dtype must match the input dtype")
            if needs_x:
                refs.append(
                    _WeightRef(weight.shape, weight.config, source if callable(source) else len(saved))
                )
                if not callable(source):
                    saved.extend((weight.packed_codes, weight.scales))

        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*saved)
        ctx.refs = refs
        ctx.bias_grads = ctx.needs_input_grad[-len(biases) :]
        ctx.x_shape, ctx.x_dtype = x.shape, x.dtype
        ctx.config = config
        ctx.scale_format = scale_format
        ctx.backward_scale_format = backward_scale_format
        ctx.stochastic_rounding = stochastic_rounding
        active_cache = _enabled_unpack_cache()
        ctx.unpack_cache = active_cache if ctx.needs_input_grad[0] else None
        shapes = [(*x.shape[:-1], weight.shape[0]) for weight in weights]
        if x.numel():
            x_2d = x.reshape(-1, x.shape[-1])
            if x_2d.is_cuda and 0 in x_2d.stride():
                x_2d = x_2d.contiguous()
            packed_x = rotate_and_quantize_activation(
                x_2d,
                config,
                padded_cols,
                scale_format=scale_format,
                # Match native Jetfire: RTN forward activations, Philox SR on backward dY only.
                stochastic_rounding=False,
            )
            outputs = tuple(
                _linear_product(
                    packed_x,
                    _unpack_weight(
                        weight,
                        scale_format=scale_format,
                        allow_cache=not callable(source),
                        cache=active_cache,
                    ),
                    transpose_right=True,
                    bias=bias,
                    dtype=x.dtype,
                ).reshape(shape)
                for source, weight, bias, shape in zip(sources, weights, biases, shapes, strict=True)
            )
        else:
            outputs = tuple(x.new_empty(shape) for shape in shapes)
        if not ctx.needs_input_grad[0]:
            ctx.mark_non_differentiable(
                *(y for y, need in zip(outputs, ctx.bias_grads, strict=True) if not need)
            )
        return outputs

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        saved = ctx.saved_tensors
        dx = dx_rot = None
        db: list[torch.Tensor | None] = [None] * len(grad_outputs)
        for i, grad in enumerate(grad_outputs):
            if grad is None:
                continue
            dy = grad.reshape(-1, grad.shape[-1])
            if ctx.bias_grads[i]:
                db[i] = dy.sum(0, dtype=torch.float32).to(ctx.x_dtype)
            if not ctx.needs_input_grad[0]:
                continue
            if not dy.numel():
                dx = dy.new_empty(ctx.x_shape, dtype=ctx.x_dtype)
                continue
            ref = ctx.refs[i]
            weight = ref.load(saved, dy.device)
            packed_dy = _linear_quantize(
                dy,
                scale_format=ctx.backward_scale_format,
                stochastic_rounding=ctx.stochastic_rounding,
            )
            # Accumulate in x_dtype (BF16 on CUDA) to halve GEMM output bandwidth
            # before the single inverse H64 crop back to the logical width.
            contribution = _linear_product(
                packed_dy,
                _unpack_weight(
                    weight,
                    scale_format=ctx.scale_format,
                    allow_cache=not callable(ref.source),
                    cache=ctx.unpack_cache,
                ),
                dtype=ctx.x_dtype,
            )
            dx_rot = contribution if dx_rot is None else dx_rot.add_(contribution)
            del contribution, packed_dy, weight
        if dx_rot is not None:
            dx = _apply_hadamard64(
                dx_rot,
                ctx.config,
                ctx.x_shape[-1],
                ctx.x_dtype,
                inverse=True,
            ).reshape(ctx.x_shape)
        return dx, None, None, None, None, *db


def qtip_jetfire_shared_linear(
    x: torch.Tensor,
    qweights_or_providers: Sequence[_Weight],
    biases: Sequence[torch.Tensor | None] | None = None,
    *,
    scale_format: str = "e8m0",
    backward_scale_format: str = "fp32",
    stochastic_rounding: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Project one input through a non-empty group with a common signed rotation.

    Biases match x's dtype and device. Providers must reproduce the frozen
    payload on demand for backward, including after block-swap placement.
    Stochastic rounding shares one activation draw across the group and
    quantizes each active output gradient independently.
    """
    sources = tuple(qweights_or_providers)
    if biases is None:
        biases = (None,) * len(sources)
    return QtipJetfireSharedLinearFunction.apply(
        x,
        sources,
        scale_format,
        backward_scale_format,
        stochastic_rounding,
        *biases,
    )


def _adapters(module: QtipJetfireLinear, x: torch.Tensor) -> tuple[LoRAModule, ...] | None:
    """Return base-to-outer adapters. Unknown forwards must execute intact."""
    registered = tuple(getattr(module, "_qtip_lora_modules", ()) or ())
    hooked = _has_hooks(module) or nn.modules.module._has_any_global_hook()
    forward = module.forward
    if not registered and "forward" not in vars(module):
        return None if hooked or QtipJetfireLinear.forward is not _BASE_FORWARD else ()

    from networks.lora_modules.lora import LoRAModule

    from .jetfire_fused_wiring import _use_chunked_fp32_adapter

    chain: list[LoRAModule] = []
    while isinstance(forward, MethodType) and forward.__func__ is LoRAModule.forward:
        adapter = forward.__self__
        if type(adapter) is not LoRAModule:
            break
        if adapter in chain:
            raise ValueError("Cyclic QTIP LoRA forward chain")
        chain.append(adapter)
        forward = getattr(adapter, "org_forward", None)
    if not (
        isinstance(forward, MethodType) and forward.__self__ is module and forward.__func__ is _BASE_FORWARD
    ):
        if registered:
            raise ValueError("Cannot verify registered QTIP LoRA adapters on a custom forward")
        return None
    chain.reverse()
    if registered and chain and tuple(chain) != registered:
        raise ValueError("QTIP LoRA registration disagrees with the forward chain")
    if hooked or _use_chunked_fp32_adapter(chain, x):
        if registered and not chain:
            raise ValueError("Cannot bypass hooks for registered QTIP LoRA adapters")
        return None
    adapters = tuple(chain) or registered
    for adapter in adapters:
        if (
            type(adapter) is not LoRAModule
            or adapter.org_module_ref != [module]
            or _has_hooks(adapter)
            or "forward_with_base" in vars(adapter)
            or getattr(adapter, "lora_A_moe", None) is not None
        ):
            if not chain:
                raise ValueError("Cannot safely apply registered QTIP LoRA adapter")
            return None
    return adapters


class QtipJetfireSharedLoraLinearFunction(torch.autograd.Function):
    """Shared signed H64 forward/backward with optional per-projection fused LoRA up."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        sources: tuple[_Weight, ...],
        scale_format: str,
        backward_scale_format: str,
        stochastic_rounding: bool,
        *rest: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        n = len(sources)
        biases = rest[:n]
        lora_hs = rest[n : 2 * n]
        lora_ws = rest[2 * n : 3 * n]
        if not sources:
            raise ValueError("Expected a non-empty group of QTIP projections")
        _check_stochastic_rounding(stochastic_rounding)
        weights = [source() if callable(source) else source for source in sources]
        config = weights[0].config
        key = _rotation_key(config)
        padded_cols = None
        refs: list[_WeightRef] = []
        saved: list[torch.Tensor | None] = []
        lora_h_shapes: list[torch.Size | None] = []
        need_x = bool(ctx.needs_input_grad[0])
        lora_h_grads = ctx.needs_input_grad[5 + n : 5 + 2 * n]
        lora_w_grads = ctx.needs_input_grad[5 + 2 * n : 5 + 3 * n]
        for source, weight, bias in zip(sources, weights, biases, strict=True):
            if _rotation_key(weight.config) != key:
                raise ValueError("Shared QTIP projections must share one rotation config")
            cols = _validate_linear_inputs(x, weight, bias, scale_format, backward_scale_format)
            padded_cols = cols if padded_cols is None else padded_cols
            if cols != padded_cols:
                raise ValueError("Shared QTIP projections must share one padded width")
            if need_x:
                refs.append(
                    _WeightRef(weight.shape, weight.config, source if callable(source) else len(saved))
                )
                if not callable(source):
                    saved.extend((weight.packed_codes, weight.scales))
        w_count = len(saved)
        for lh, lw, need_lh, need_lw in zip(lora_hs, lora_ws, lora_h_grads, lora_w_grads, strict=True):
            lora_h_shapes.append(lh.shape if lh is not None else None)
            saved.append(lh if (lh is not None and need_lw) else None)
            saved.append(lw if (lw is not None and need_lh) else None)

        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*saved)
        ctx.refs = refs
        ctx.w_count = w_count
        ctx.n_proj = n
        ctx.lora_h_shapes = lora_h_shapes
        ctx.bias_grads = ctx.needs_input_grad[5 : 5 + n]
        ctx.x_shape, ctx.x_dtype = x.shape, x.dtype
        ctx.config = config
        ctx.scale_format = scale_format
        ctx.backward_scale_format = backward_scale_format
        ctx.stochastic_rounding = stochastic_rounding
        active_cache = _enabled_unpack_cache()
        ctx.unpack_cache = active_cache if need_x else None
        shapes = [(*x.shape[:-1], weight.shape[0]) for weight in weights]
        if x.numel():
            x_2d = x.reshape(-1, x.shape[-1])
            if x_2d.is_cuda and 0 in x_2d.stride():
                x_2d = x_2d.contiguous()
            packed_x = rotate_and_quantize_activation(
                x_2d,
                config,
                padded_cols,
                scale_format=scale_format,
                # Match native Jetfire: RTN forward activations, Philox SR on backward dY only.
                stochastic_rounding=False,
            )
            outputs = []
            for source, weight, bias, lh, lw, shape in zip(
                sources, weights, biases, lora_hs, lora_ws, shapes, strict=True,
            ):
                pw = _unpack_weight(
                    weight, scale_format=scale_format, allow_cache=not callable(source), cache=active_cache,
                )
                if lh is not None and lw is not None:
                    out = _prequantized_lora_product(
                        x_2d, packed_x, pw, bias, lh, lw,
                        out_features=weight.shape[0], padded_cols=padded_cols,
                        scale_format=scale_format, backward_scale_format=backward_scale_format,
                        stochastic_rounding=stochastic_rounding, out_dtype=x.dtype,
                    )
                else:
                    out = _linear_product(
                        packed_x, pw, transpose_right=True, bias=bias, dtype=x.dtype,
                    )
                outputs.append(out.reshape(shape))
            outputs = tuple(outputs)
        else:
            outputs = tuple(x.new_empty(shape) for shape in shapes)
        if not need_x:
            ctx.mark_non_differentiable(
                *(
                    y
                    for y, nb, nl, nw in zip(outputs, ctx.bias_grads, lora_h_grads, lora_w_grads, strict=True)
                    if not (nb or nl or nw)
                )
            )
        return outputs

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        saved = ctx.saved_tensors
        w_saved = saved[: ctx.w_count]
        l_saved = saved[ctx.w_count :]
        n = ctx.n_proj
        dx = dx_rot = None
        db: list[torch.Tensor | None] = [None] * n
        dh: list[torch.Tensor | None] = [None] * n
        dw: list[torch.Tensor | None] = [None] * n
        for i, grad in enumerate(grad_outputs):
            if grad is None:
                continue
            dy = grad.reshape(-1, grad.shape[-1])
            if ctx.bias_grads[i]:
                db[i] = dy.sum(0, dtype=torch.float32).to(ctx.x_dtype)
            lh = l_saved[2 * i]
            lw = l_saved[2 * i + 1]
            if lh is not None or lw is not None:
                dhi, dwi = _lora_up_backward(dy, ctx.lora_h_shapes[i], lh, lw)
                dh[i], dw[i] = dhi, dwi
            if not ctx.needs_input_grad[0] or not dy.numel():
                if ctx.needs_input_grad[0] and not dy.numel():
                    dx = dy.new_empty(ctx.x_shape, dtype=ctx.x_dtype)
                continue
            ref = ctx.refs[i]
            weight = ref.load(w_saved, dy.device)
            packed_dy = _linear_quantize(
                dy,
                scale_format=ctx.backward_scale_format,
                stochastic_rounding=ctx.stochastic_rounding,
            )
            contribution = _linear_product(
                packed_dy,
                _unpack_weight(
                    weight,
                    scale_format=ctx.scale_format,
                    allow_cache=not callable(ref.source),
                    cache=ctx.unpack_cache,
                ),
                dtype=ctx.x_dtype,
            )
            dx_rot = contribution if dx_rot is None else dx_rot.add_(contribution)
            del contribution, packed_dy, weight
        if dx_rot is not None:
            dx = _apply_hadamard64(
                dx_rot,
                ctx.config,
                ctx.x_shape[-1],
                ctx.x_dtype,
                inverse=True,
            ).reshape(ctx.x_shape)
        return dx, None, None, None, None, *db, *dh, *dw


def _project_group(
    modules: list[QtipJetfireLinear],
    x: torch.Tensor,
    lora_pairs: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
) -> tuple[torch.Tensor, ...]:
    first = modules[0]
    weights = [module._weight_for_input(x.device, shared=True) for module in modules]
    biases = [
        module.bias.to(x.device) if module.is_block_swap_enabled and module.bias is not None else module.bias
        for module in modules
    ]
    if lora_pairs and any(pair is not None for pair in lora_pairs):
        lora_hs = tuple(pair[0] if pair is not None else None for pair in lora_pairs)
        lora_ws = tuple(pair[1] if pair is not None else None for pair in lora_pairs)
        return QtipJetfireSharedLoraLinearFunction.apply(
            x,
            tuple(weights),
            first.scale_format,
            first.backward_scale_format,
            first.stochastic_rounding,
            *biases,
            *lora_hs,
            *lora_ws,
        )
    return qtip_jetfire_shared_linear(
        x,
        weights,
        biases,
        scale_format=first.scale_format,
        backward_scale_format=first.backward_scale_format,
        stochastic_rounding=first.stochastic_rounding,
    )


def project_qtip_shared_input(modules: Sequence[nn.Module], x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Share compatible QTIP bases and run adapters and other consumers on the original input."""
    if not modules:
        raise ValueError("Expected a non-empty sequence of projections")
    groups: dict[tuple, dict[int, QtipJetfireLinear]] = {}
    chains: dict[int, tuple[LoRAModule, ...]] = {}
    for index, module in enumerate(modules):
        if type(module) is not QtipJetfireLinear:
            continue
        chain = _adapters(module, x)
        if chain is None:
            continue
        key = (
            _rotation_key(module.config),
            module.scale_format,
            module.backward_scale_format,
            module.stochastic_rounding,
            x.device if module.is_block_swap_enabled else module.scales.device,
        )
        groups.setdefault(key, {})[index] = module
        chains[index] = chain

    # Execute each group at its first occurrence to retain adapter/dropout order.
    starts = {next(iter(group)): group for group in groups.values()}
    bases: dict[int, torch.Tensor] = {}
    fused_indices: set[int] = set()
    cuda_lora_ready = x.is_cuda and x.dtype == torch.bfloat16 and is_jetfire_cuda_loaded(device=x.device)
    outputs = []
    for index, module in enumerate(modules):
        if index in starts:
            group = starts[index]
            group_indices = list(group.keys())
            group_modules = list(group.values())
            lora_pairs = None
            if cuda_lora_ready:
                candidate_pairs: list[tuple[torch.Tensor, torch.Tensor] | None] = []
                any_fused = False
                for g_idx in group_indices:
                    chain = chains[g_idx]
                    pair = None
                    if len(chain) == 1 and chain[0]._can_fuse_epilogue_up(x):
                        pair = chain[0]._prepare_fused_epilogue_inputs(x)
                        if pair is not None:
                            any_fused = True
                            fused_indices.add(g_idx)
                    candidate_pairs.append(pair)
                if any_fused:
                    lora_pairs = candidate_pairs
            bases.update(zip(group, _project_group(group_modules, x, lora_pairs), strict=True))
        if index not in bases:
            outputs.append(module(x))
            continue
        result = bases.pop(index)
        if index not in fused_indices:
            for adapter in chains[index]:
                result = adapter.forward_with_base(x, result)
        outputs.append(result)
    return tuple(outputs)


__all__ = ["QtipJetfireSharedLinearFunction", "project_qtip_shared_input", "qtip_jetfire_shared_linear"]
