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


def fixed_point_probe(left, right, certificate: FixedPointCertificate) -> torch.Tensor:
    """Reference fixed-point accumulation for a small CUDA correctness probe."""
    if not certificate.all_valid:
        raise ValueError("fixed-point probe requires an all-valid certificate")
    if left.scale_format != "e8m0" or right.scale_format != "e8m0":
        raise ValueError("fixed-point probe requires E8M0 packed matrices")
    if left.codes.device.type != "cuda" or right.codes.device != left.codes.device:
        raise ValueError("fixed-point probe requires packed CUDA matrices on one device")
    rows, k = left.shape
    columns, right_k = right.shape
    if k != right_k or k % 32:
        raise ValueError("probe matrices require matching K dimensions in 32-wide tiles")
    if certificate.minimum_exponent.shape != (left.scales.shape[0], right.scales.shape[0]):
        raise ValueError("certificate does not match packed matrix tile grids")
    accumulator = torch.zeros((rows, columns), dtype=torch.int64, device=left.codes.device)
    for kt in range(k // 32):
        dots = torch._int_mm(left.codes[:rows, kt * 32 : (kt + 1) * 32], right.codes[:columns, kt * 32 : (kt + 1) * 32].T).to(torch.int64)
        exponents = left.scales[:, kt].to(torch.int32)[:, None] + right.scales[:, kt].to(torch.int32)[None, :] - E8M0_BIAS_SUM
        shifts = exponents - certificate.minimum_exponent.to(torch.int32)
        for row_tile in range(left.scales.shape[0]):
            row_start, row_end = row_tile * 32, min(rows, (row_tile + 1) * 32)
            for col_tile in range(right.scales.shape[0]):
                col_start, col_end = col_tile * 32, min(columns, (col_tile + 1) * 32)
                accumulator[row_start:row_end, col_start:col_end] += dots[row_start:row_end, col_start:col_end] << shifts[row_tile, col_tile]
    scale = torch.exp2(certificate.minimum_exponent.to(torch.float32))
    output = torch.empty((rows, columns), dtype=torch.float32, device=left.codes.device)
    for row_tile in range(left.scales.shape[0]):
        row_start, row_end = row_tile * 32, min(rows, (row_tile + 1) * 32)
        for col_tile in range(right.scales.shape[0]):
            col_start, col_end = col_tile * 32, min(columns, (col_tile + 1) * 32)
            output[row_start:row_end, col_start:col_end] = accumulator[row_start:row_end, col_start:col_end].float() * scale[row_tile, col_tile]
    return output.to(torch.bfloat16)
