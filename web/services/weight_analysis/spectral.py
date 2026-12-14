"""CPU spectra of linear LoRA updates using only the triangular QR factors."""

from __future__ import annotations

from bisect import bisect_left
import math
from statistics import fmean, median
from typing import Any, Mapping

import torch


def validate_mode(mode: str) -> None:
    if mode not in ("basic", "spectral"):
        raise ValueError("mode 仅支持 basic 或 spectral")


def linear_spectrum(up: torch.Tensor, down: torch.Tensor, scale: float, *, zero: bool) -> dict[str, Any]:
    """Roy & Vetterli effective rank uses p_k = σ_k / Σσ_j, not squared energy shares."""
    rank = down.shape[0]
    if zero:
        return {
            "singular_values_top8": [0.0] * min(8, rank, up.shape[0], down.shape[1]),
            "effective_rank": 0.0, "stable_rank": 0.0, "rank_90": 0, "rank_95": 0,
            "top1_energy_ratio": 0.0, "rank_utilization": 0.0,
        }
    upper_up = torch.linalg.qr(up.double(), mode="r").R
    upper_down = torch.linalg.qr(down.T.double(), mode="r").R
    singular = torch.linalg.svdvals((upper_up @ upper_down.T).mul_(scale))
    if not torch.isfinite(singular).all().item():
        raise FloatingPointError("奇异值含 NaN / Inf")
    if not singular[0].item():
        return linear_spectrum(up, down, scale, zero=True)
    relative = singular / singular[0]
    probabilities = relative / relative.sum()
    probabilities = probabilities[probabilities > 0]
    effective = math.exp(-(probabilities * probabilities.log()).sum().item())
    cumulative = relative.square().cumsum(0).tolist()
    stable = cumulative[-1]
    return {
        "singular_values_top8": singular[:8].tolist(),
        "effective_rank": effective, "stable_rank": stable,
        "rank_90": bisect_left(cumulative, 0.90 * stable) + 1,
        "rank_95": bisect_left(cumulative, 0.95 * stable) + 1,
        "top1_energy_ratio": 1.0 / stable, "rank_utilization": min(1.0, effective / rank),
    }


def spectral_summary(layers: list[Mapping[str, Any]]) -> dict[str, Any] | None:
    spectra = [layer["spectral"] for layer in layers if layer.get("spectral")]
    if not spectra:
        return None
    metrics = ("effective_rank", "stable_rank", "rank_utilization", "top1_energy_ratio")
    return {
        "layer_count": len(spectra),
        **{f"mean_{key}": fmean(row[key] for row in spectra) for key in metrics},
        "median_rank_90": median(row["rank_90"] for row in spectra),
    }
