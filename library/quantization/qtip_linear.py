"""Frozen QTIP reference linear with temporary dense reconstruction."""
from __future__ import annotations

from dataclasses import asdict

import torch
from torch import nn
from torch.nn import functional as F

from .qtip_trellis import (
    QtipConfig,
    QtipTrellisTensor,
    dequantize_qtip_trellis,
    quantize_qtip_trellis,
)


class QtipReferenceLinear(nn.Module):
    """Keep only packed transitions, FP32 scales and optional frozen bias as buffers."""

    _is_lora_linear_target: bool = True

    def __init__(self, qweight: QtipTrellisTensor, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.out_features, self.in_features = qweight.shape
        self.config = qweight.config
        self.register_buffer("packed_codes", qweight.packed_codes.detach())
        self.register_buffer("scales", qweight.scales.detach())
        self.register_buffer("bias", bias.detach().clone() if bias is not None else None)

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
        if packed_key in state_dict or scale_key in state_dict:
            self.set_extra_state(state_dict.get(f"{prefix}_extra_state"))
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
        )

    def _apply(self, fn, recurse=True):
        """Move the FP32 scales as integer bits so module dtype casts preserve them."""
        def apply_buffer(tensor: torch.Tensor) -> torch.Tensor:
            return fn(tensor.view(torch.int32)).view(torch.float32) if tensor is self.scales else fn(tensor)

        return super()._apply(apply_buffer, recurse=recurse)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = dequantize_qtip_trellis(self.qweight).to(dtype=inputs.dtype)
        bias = self.bias.to(dtype=inputs.dtype) if self.bias is not None else None
        return F.linear(inputs, weight, bias)
