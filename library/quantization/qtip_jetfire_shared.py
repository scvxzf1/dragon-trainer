"""Share a signed H64 activation and its inverse across frozen QTIP projections."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import MethodType
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from .jetfire_runtime import _has_hooks
from .jetfire_triton import _linear_product, _linear_quantize
from .qtip_jetfire import (
    QtipJetfireLinear,
    _check_stochastic_rounding,
    _enabled_unpack_cache,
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
                stochastic_rounding=stochastic_rounding,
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


def _project_group(modules: list[QtipJetfireLinear], x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    first = modules[0]
    weights = [module._weight_for_input(x.device, shared=True) for module in modules]
    biases = [
        module.bias.to(x.device) if module.is_block_swap_enabled and module.bias is not None else module.bias
        for module in modules
    ]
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
    outputs = []
    for index, module in enumerate(modules):
        if index in starts:
            group = starts[index]
            bases.update(zip(group, _project_group(list(group.values()), x), strict=True))
        if index not in bases:
            outputs.append(module(x))
            continue
        result = bases.pop(index)
        for adapter in chains[index]:
            result = adapter.forward_with_base(x, result)
        outputs.append(result)
    return tuple(outputs)


__all__ = ["QtipJetfireSharedLinearFunction", "project_qtip_shared_input", "qtip_jetfire_shared_linear"]
