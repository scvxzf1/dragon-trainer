"""Frozen QTIP reference linear with temporary dense reconstruction."""
from __future__ import annotations

from dataclasses import asdict

import torch
from torch import nn
from torch.nn import functional as F

from library.runtime.block_swap_payload import BlockSwapManagedTensor

from .qtip_trellis import (
    QtipConfig,
    QtipTrellisTensor,
    dequantize_qtip_trellis,
    quantize_qtip_trellis,
)

_SWAP_CODES = "_qtip_codes_payload"
_SWAP_SCALE_BITS = "_qtip_scale_bits_payload"
_SWAP_BIAS = "_qtip_bias_payload"
_SWAP_BUFFERS = {"packed_codes": _SWAP_CODES, "scale_bits": _SWAP_SCALE_BITS, "bias": _SWAP_BIAS}


class QtipReferenceLinear(nn.Module):
    """Keep only packed transitions, FP32 scales and optional frozen bias as buffers."""

    _is_lora_linear_target: bool = True

    def __init__(
        self, qweight: QtipTrellisTensor, bias: torch.Tensor | None = None, *, block_swap: bool = False,
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = qweight.shape
        self.config = qweight.config
        self.is_block_swap_enabled = bool(block_swap)
        if block_swap:
            self.add_module(_SWAP_CODES, BlockSwapManagedTensor(qweight.packed_codes.detach().to(torch.uint8).contiguous()))
            self.add_module(_SWAP_SCALE_BITS, BlockSwapManagedTensor(qweight.scales.detach().contiguous().view(torch.int32)))
            if bias is not None:
                self.add_module(_SWAP_BIAS, BlockSwapManagedTensor(bias.detach().clone()))
            else:
                self.register_buffer("bias", None)
        else:
            self.register_buffer("packed_codes", qweight.packed_codes.detach())
            self._buffers["scales"] = qweight.scales.detach()
            self.register_buffer("bias", bias.detach().clone() if bias is not None else None)

    def enable_block_swap(self) -> QtipReferenceLinear:
        if self.is_block_swap_enabled:
            return self
        for name in _SWAP_BUFFERS.values():
            payload = self._modules.get(name)
            if isinstance(payload, BlockSwapManagedTensor) and payload._block_swap_placement_active:
                raise RuntimeError("Cannot enable QTIP block swap after payload placement is active")
        codes, bits, bias = self._buffers.pop("packed_codes"), self._buffers.pop("scales"), self._buffers.pop("bias")
        self.add_module(_SWAP_CODES, BlockSwapManagedTensor(codes.detach().to(torch.uint8).contiguous()))
        self.add_module(_SWAP_SCALE_BITS, BlockSwapManagedTensor(bits.detach().contiguous().view(torch.int32)))
        if bias is not None:
            self.add_module(_SWAP_BIAS, BlockSwapManagedTensor(bias.detach().contiguous()))
        else:
            self.register_buffer("bias", None)
        self.is_block_swap_enabled = True
        return self

    def __getattr__(self, name):
        payload_name = _SWAP_BUFFERS.get(name)
        if payload_name is not None:
            modules = self.__dict__.get("_modules", {})
            payload = modules.get(payload_name)
            if isinstance(payload, BlockSwapManagedTensor):
                return payload.weight
        return super().__getattr__(name)

    @property
    def scales(self) -> torch.Tensor:
        if self.is_block_swap_enabled:
            return self._modules[_SWAP_SCALE_BITS].weight.view(torch.float32)
        return self._buffers["scales"]

    @property
    def scale_bits(self) -> torch.Tensor:
        if self.is_block_swap_enabled:
            return self._modules[_SWAP_SCALE_BITS].weight
        return self._buffers["scales"].view(torch.int32)

    @property
    def qweight(self) -> QtipTrellisTensor:
        return QtipTrellisTensor(
            (self.out_features, self.in_features), self.packed_codes, self.scales, self.config,
        )

    @classmethod
    def from_linear(cls, linear: nn.Linear, config: QtipConfig | None = None) -> QtipReferenceLinear:
        return cls(quantize_qtip_trellis(linear.weight, config), linear.bias)

    def get_extra_state(self) -> dict:
        return {"shape": (self.out_features, self.in_features), "config": asdict(self.config)}

    def set_extra_state(self, state: dict) -> None:
        if state != self.get_extra_state():
            raise RuntimeError("QTIP state dict shape or config does not match the destination")

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
    ):
        packed_key = f"{prefix}packed_codes"
        scale_key = f"{prefix}scales"
        bias_key = f"{prefix}bias"
        if self.is_block_swap_enabled and any(
            isinstance(payload, BlockSwapManagedTensor) and payload._block_swap_placement_active
            for payload in self._modules.values()
        ) and any(key in state_dict for key in (packed_key, scale_key, bias_key)):
            raise RuntimeError("Cannot load QTIP tensors while block-swap payload placement is active")
        if packed_key in state_dict or scale_key in state_dict or bias_key in state_dict:
            self.set_extra_state(state_dict.get(f"{prefix}_extra_state"))
        if self.is_block_swap_enabled:
            consumed = []
            for key, module_name, dtype in (
                (packed_key, _SWAP_CODES, torch.uint8),
                (scale_key, _SWAP_SCALE_BITS, torch.int32),
                (bias_key, _SWAP_BIAS, None),
            ):
                if key in state_dict and module_name in self._modules:
                    source = state_dict[key]
                    if key == scale_key:
                        source = source.contiguous().view(torch.int32)
                    target = self._modules[module_name].weight
                    target.copy_(source.to(device=target.device, dtype=dtype or target.dtype).view_as(target))
                    consumed.append(key)
            state_dict = state_dict.copy()
            for key in consumed:
                state_dict.pop(key, None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
        )

    def _apply(self, fn, recurse=True):
        """Move the FP32 scales as integer bits so module dtype casts preserve them."""
        def apply_buffer(tensor: torch.Tensor) -> torch.Tensor:
            return fn(tensor.view(torch.int32)).view(torch.float32) if tensor is self.scales else fn(tensor)

        return super()._apply(apply_buffer, recurse=recurse)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        qweight = self.qweight
        bias = self.bias
        if self.is_block_swap_enabled:
            if qweight.packed_codes.device != inputs.device or qweight.scales.device != inputs.device:
                qweight = QtipTrellisTensor(qweight.shape, qweight.packed_codes.to(inputs.device), qweight.scales.to(inputs.device), qweight.config)
            if bias is not None and bias.device != inputs.device:
                bias = bias.to(inputs.device)
        weight = dequantize_qtip_trellis(qweight).to(dtype=inputs.dtype)
        bias = bias.to(dtype=inputs.dtype) if bias is not None else None
        return F.linear(inputs, weight, bias)


def enable_qtip_block_swap(model: nn.Module) -> int:
    converted = 0
    for module in model.modules():
        if isinstance(module, QtipReferenceLinear):
            was_enabled = module.is_block_swap_enabled
            module.enable_block_swap()
            converted += not was_enabled
    return converted
