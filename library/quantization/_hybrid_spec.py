"""Dependency-free options and storage accounting for the CPU hybrid format."""
from __future__ import annotations

import sys
from dataclasses import dataclass

from .aqlora import AQLORA_BUDGET_MODES, AQLORA_METRICS, AQLORA_SCOPES
from .constants import NF4_BLOCKSIZE

HYBRID_POLICY = "aqlora-hybrid-v1"
HYBRID_QUANT_FORMATS = ("nf4", "higgs_2d4b")
HIGGS_CODEBOOK = "gaussian-lloyd-2d-256-v1"


@dataclass(frozen=True)
class HiggsConfig:
    """Independent FP32 scales over normalized row-wise Hadamard blocks."""

    block_size: int = 1024

    def __post_init__(self) -> None:
        size = self.block_size
        if type(size) is not int or not 2 <= size <= sys.maxsize or size & (size - 1):
            raise ValueError("HIGGS block_size must be a power of two >= 2 within the supported axis size")

    def as_dict(self) -> dict:
        return {"block_size": self.block_size, "codebook": HIGGS_CODEBOOK}


def finite_number(value) -> bool:
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def validate_hybrid_options(family, scope, metric, budget_mode, keep_bf16_ratio, alpha_attn) -> None:
    if not isinstance(family, str) or not family.strip():
        raise ValueError("family must be a non-empty name")
    if scope not in AQLORA_SCOPES:
        raise ValueError(f"Unsupported hybrid scope: {scope!r}")
    if metric not in AQLORA_METRICS:
        raise ValueError(f"Unsupported hybrid metric: {metric!r}")
    if budget_mode not in AQLORA_BUDGET_MODES:
        raise ValueError(f"Unsupported hybrid budget_mode: {budget_mode!r}")
    if not finite_number(keep_bf16_ratio) or not 0 <= keep_bf16_ratio < 1:
        raise ValueError("keep_bf16_ratio must be a finite number in [0.0, 1.0)")
    if not finite_number(alpha_attn) or alpha_attn <= 0:
        raise ValueError("alpha_attn must be a finite number > 0")


def resolve_higgs_config(quant_format: str, config: HiggsConfig | None) -> HiggsConfig | None:
    if quant_format not in HYBRID_QUANT_FORMATS:
        raise ValueError(f"Unsupported hybrid quant_format: {quant_format!r}")
    if quant_format == "higgs_2d4b":
        if config is not None and not isinstance(config, HiggsConfig):
            raise ValueError("higgs_config must be a HiggsConfig")
        return config if config is not None else HiggsConfig()
    if config is not None:
        raise ValueError("higgs_config only applies to higgs_2d4b")
    return None


def ceil_div(size: int, block_size: int) -> int:
    return (size + block_size - 1) // block_size


def estimate_weight_bytes(
    shape: tuple[int, int], quant_format: str, higgs_config: HiggsConfig | None = None,
) -> int:
    """Count weight payload plus per-block FP32 scales; exclude shared codebooks."""
    rows, cols = shape
    if any(type(dim) is not int or dim <= 0 for dim in (rows, cols)) or rows * cols > sys.maxsize // 2:
        raise ValueError("Weight shape must have two positive integer dimensions with a representable BF16 size")
    if quant_format == "bf16":
        return rows * cols * 2
    config = resolve_higgs_config(quant_format, higgs_config)
    if config is None:
        return ceil_div(rows * cols, NF4_BLOCKSIZE) * (NF4_BLOCKSIZE // 2 + 4)
    return rows * ceil_div(cols, config.block_size) * (config.block_size // 2 + 4)
