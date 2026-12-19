"""Conservative certificates for the experimental SM86 fixed-point GEMM."""
from __future__ import annotations

from dataclasses import dataclass

import torch


E8M0_MIN = 1
E8M0_MAX = 254
E8M0_BIAS_SUM = 254
MAX_DOT32 = 32 * 127 * 127
INT32_MAX = 2**31 - 1


@dataclass(frozen=True)
class FixedPointCertificate:
    """Pair-specific proof data for one packed A/B GEMM."""

    minimum_exponent: torch.Tensor
    maximum_exponent: torch.Tensor
    span: torch.Tensor
    segment_bound: torch.Tensor
    valid: torch.Tensor
    segment_k32: int

    @property
    def all_valid(self) -> bool:
        return bool(self.valid.all().item())

    @property
    def valid_fraction(self) -> float:
        return float(self.valid.float().mean().item()) if self.valid.numel() else 1.0


def certify_fixed_point_pair(
    left_scales: torch.Tensor,
    right_scales: torch.Tensor,
    *,
    segment_k32: int = 256,
    max_span: int = 4,
    max_accumulator: int = INT32_MAX,
) -> FixedPointCertificate:
    """Certify all A-row/B-column CTA pairs without reading code values."""
    if left_scales.dtype != torch.uint8 or right_scales.dtype != torch.uint8:
        raise ValueError("fixed-point certificates require E8M0 uint8 scales")
    if left_scales.ndim != 2 or right_scales.ndim != 2:
        raise ValueError("scales must be two-dimensional tile grids")
    if left_scales.device != right_scales.device:
        raise ValueError("scale grids must be on the same device")
    if left_scales.shape[1] != right_scales.shape[1]:
        raise ValueError("A and B scale grids must have the same K tile count")
    if segment_k32 <= 0 or max_span < 0 or max_accumulator <= 0:
        raise ValueError("certificate limits must be positive")

    left = left_scales.to(torch.int32)
    right = right_scales.to(torch.int32)
    normal_left = ((left >= E8M0_MIN) & (left <= E8M0_MAX)).all(dim=1)
    normal_right = ((right >= E8M0_MIN) & (right <= E8M0_MAX)).all(dim=1)
    combined = left[:, None, :] + right[None, :, :] - E8M0_BIAS_SUM
    minimum = combined.amin(dim=-1)
    maximum = combined.amax(dim=-1)
    span = maximum - minimum
    bound = MAX_DOT32 * segment_k32 * torch.bitwise_left_shift(
        torch.ones_like(span), span.clamp_min(0)
    )
    valid = normal_left[:, None] & normal_right[None, :]
    valid &= span <= max_span
    valid &= minimum >= -126
    valid &= maximum <= 127
    valid &= bound <= max_accumulator
    return FixedPointCertificate(
        minimum_exponent=minimum.to(torch.int16),
        maximum_exponent=maximum.to(torch.int16),
        span=span.to(torch.int16),
        segment_bound=bound.to(torch.int64),
        valid=valid,
        segment_k32=segment_k32,
    )
