"""Zero-search AQLoRA mixed-NF4 reconstruction-error scorer and budget planner.

Implements the calibration-data-free, deterministic layer-ranking recipe from
AQLoRA (arXiv:2608.23816) on top of Dragon Trainer's canonical mixed-NF4
manifest format (`aqlora-nf4-v1`).  Heavy dependencies (`torch`,
`bitsandbytes`) are imported lazily so header-only manifest inspection keeps
its zero-bitsandbytes guarantee.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
from typing import Any

AQLORA_POLICY = "aqlora-nf4-v1"
AQLORA_SCOPES = ("main-blocks", "all-linear", "main-mlp")
def aqlora_allowed_scopes(family: str) -> tuple[str, ...]:
    from library.models.family_registry import MODEL_FAMILY_REGISTRY

    spec = MODEL_FAMILY_REGISTRY.get(family)
    return tuple(sorted(spec.topology.aqlora_allowed_scopes)) if spec else ()


AQLORA_METRICS = ("rel_l2", "mse", "frobenius")
AQLORA_BUDGET_MODES = ("layer_ratio", "param_ratio")


@dataclass(frozen=True)
class LayerErrorScore:
    """Per-layer NF4 reconstruction statistics for one candidate Linear."""

    module: str
    shape: tuple[int, int]
    numel: int
    bf16_bytes: int
    nf4_est_bytes: int
    rel_l2: float
    mse: float
    frobenius: float
    max_abs: float
    score: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "shape": list(self.shape),
            "numel": self.numel,
            "bf16_bytes": self.bf16_bytes,
            "nf4_est_bytes": self.nf4_est_bytes,
            "rel_l2": self.rel_l2,
            "mse": self.mse,
            "frobenius": self.frobenius,
            "max_abs": self.max_abs,
            "score": self.score,
        }


@dataclass(frozen=True)
class AQLoRAPlan:
    """Deterministic BF16/NF4 partition produced by AQLoRA zero-search scoring."""

    family: str
    scope: str
    metric: str
    budget_mode: str
    keep_bf16_ratio: float
    candidate_modules: tuple[str, ...]
    kept_bf16_modules: tuple[str, ...]
    quantized_modules: tuple[str, ...]
    layer_scores: tuple[LayerErrorScore, ...]
    estimated_bf16_bytes: int
    estimated_nf4_bytes: int
    candidate_bf16_bytes: int

    def to_manifest_section(self) -> dict[str, Any]:
        """Compact, canonical metadata stored under ``manifest['aqlora']``."""
        return {
            "scope": self.scope,
            "metric": self.metric,
            "budget_mode": self.budget_mode,
            "keep_bf16_ratio": float(self.keep_bf16_ratio),
            "candidate_count": len(self.candidate_modules),
            "kept_bf16_count": len(self.kept_bf16_modules),
            "quantized_count": len(self.quantized_modules),
            "kept_bf16_modules": list(self.kept_bf16_modules),
        }

    def to_report_dict(self) -> dict[str, Any]:
        """Full JSON-serializable report including per-layer scores."""
        return {
            "policy": AQLORA_POLICY,
            "family": self.family,
            **self.to_manifest_section(),
            "quantized_modules": list(self.quantized_modules),
            "candidate_bf16_bytes": self.candidate_bf16_bytes,
            "scope_ratio_basis": "eligible candidates in selected scope",
            "budget_underflow": (self.keep_bf16_ratio > 0 and not self.kept_bf16_modules),
            "budget_warning": (
                "The smallest eligible candidate exceeds the param_ratio byte budget; zero layers are retained."
                if self.keep_bf16_ratio > 0 and not self.kept_bf16_modules else None
            ),
            "estimated_bf16_bytes": self.estimated_bf16_bytes,
            "estimated_nf4_bytes": self.estimated_nf4_bytes,
            "estimated_total_bytes": self.estimated_bf16_bytes + self.estimated_nf4_bytes,
            "estimated_saving_ratio": (
                1.0 - (self.estimated_bf16_bytes + self.estimated_nf4_bytes) / self.candidate_bf16_bytes
                if self.candidate_bf16_bytes > 0
                else 0.0
            ),
            "layer_scores": [item.as_dict() for item in self.layer_scores],
        }


def estimate_nf4_weight_bytes(rows: int, cols: int) -> int:
    """Exact packed NF4 + double-quant metadata byte count for a (rows, cols) matrix."""
    from .constants import NF4_BLOCKSIZE
    numel = rows * cols
    packed = numel // 2
    blocks = numel // NF4_BLOCKSIZE
    nested_blocks = (blocks + 255) // 256
    # packed uint8 + absmax uint8 + nested_absmax fp32 + quant_map (16*4) + nested_quant_map (256*4)
    return packed + blocks + nested_blocks * 4 + 64 + 1024


def validate_aqlora_params(
    *,
    family: str,
    scope: str,
    metric: str,
    budget_mode: str,
    keep_bf16_ratio: float,
) -> None:
    allowed_scopes = aqlora_allowed_scopes(family)
    if scope not in allowed_scopes:
        raise ValueError(f"Unsupported AQLoRA scope for {family}: {scope!r} (expected one of {allowed_scopes})")
    if metric not in AQLORA_METRICS:
        raise ValueError(f"Unsupported AQLoRA metric: {metric!r} (expected one of {AQLORA_METRICS})")
    if budget_mode not in AQLORA_BUDGET_MODES:
        raise ValueError(
            f"Unsupported AQLoRA budget_mode: {budget_mode!r} (expected one of {AQLORA_BUDGET_MODES})"
        )
    if (
        isinstance(keep_bf16_ratio, bool)
        or not isinstance(keep_bf16_ratio, (int, float))
        or not math.isfinite(keep_bf16_ratio)
        or not (0.0 <= float(keep_bf16_ratio) < 1.0)
    ):
        raise ValueError("keep_bf16_ratio must be a finite number in [0.0, 1.0)")


def score_nf4_reconstruction_errors(
    weights: Mapping[str, Any],
    candidate_modules: Sequence[str],
    *,
    prefix: str = "",
    metric: str = "rel_l2",
    score_device: str = "cpu",
) -> list[LayerErrorScore]:
    """Run one deterministic, data-free NF4 roundtrip per candidate Linear."""
    if metric not in AQLORA_METRICS:
        raise ValueError(f"Unsupported AQLoRA metric: {metric!r}")
    import torch
    from .constants import NF4_BLOCKSIZE, NF4_COMPRESS_STATISTICS, NF4_QUANT_STORAGE, NF4_QUANT_TYPE
    from bitsandbytes.functional import dequantize_4bit, quantize_4bit

    device = torch.device(score_device)
    scores: list[LayerErrorScore] = []
    with torch.no_grad():
        for module_path in candidate_modules:
            key = f"{prefix}{module_path}.weight"
            if key not in weights:
                raise ValueError(f"Missing candidate weight tensor: {key}")
            w_cpu = weights[key]
            if not isinstance(w_cpu, torch.Tensor) or w_cpu.ndim != 2:
                raise ValueError(f"AQLoRA candidate weight must be a 2D tensor: {key}")
            if w_cpu.dtype != torch.bfloat16:
                raise ValueError(f"AQLoRA candidate weight must be BF16: {key}")
            rows, cols = int(w_cpu.shape[0]), int(w_cpu.shape[1])
            if rows % 64 or cols % 64:
                raise ValueError(f"NF4 dimensions must be divisible by 64: {module_path}")

            w_dev = w_cpu.to(device=device, dtype=torch.bfloat16)
            if not torch.isfinite(w_dev).all():
                raise ValueError(f"Nonfinite candidate weight tensor: {key}")
            packed, qstate = quantize_4bit(
                w_dev,
                blocksize=NF4_BLOCKSIZE,
                compress_statistics=NF4_COMPRESS_STATISTICS,
                quant_type=NF4_QUANT_TYPE,
                quant_storage=getattr(torch, NF4_QUANT_STORAGE),
            )
            w_hat = dequantize_4bit(packed, qstate)
            diff = w_dev.float() - w_hat.float()
            frob_err = float(torch.linalg.vector_norm(diff).item())
            w_norm = float(torch.linalg.vector_norm(w_dev.float()).item())
            rel_l2 = frob_err / w_norm if w_norm > 0.0 else 0.0
            mse = float((frob_err * frob_err) / diff.numel())
            max_abs = float(diff.abs().max().item())
            del w_dev, packed, qstate, w_hat, diff

            selected_score = {
                "rel_l2": rel_l2,
                "mse": mse,
                "frobenius": frob_err,
            }[metric]
            scores.append(
                LayerErrorScore(
                    module=module_path,
                    shape=(rows, cols),
                    numel=rows * cols,
                    bf16_bytes=rows * cols * 2,
                    nf4_est_bytes=estimate_nf4_weight_bytes(rows, cols),
                    rel_l2=rel_l2,
                    mse=mse,
                    frobenius=frob_err,
                    max_abs=max_abs,
                    score=selected_score,
                )
            )
    # Deterministic ranking: highest reconstruction error first, then module path.
    scores.sort(key=lambda item: (-item.score, item.module))
    return scores


def _select_budgeted_bf16(
    ranked: Sequence[tuple[str, int]], budget_mode: str, keep_bf16_ratio: float,
) -> set[str]:
    """Apply the shared AQLoRA budget to (module, BF16 bytes) in score order."""
    if budget_mode == "layer_ratio":
        keep_count = math.ceil(keep_bf16_ratio * len(ranked))
        if keep_count >= len(ranked):
            raise ValueError(
                f"keep_bf16_ratio={keep_bf16_ratio} leaves 0 layers to quantize "
                f"(candidates={len(ranked)})"
            )
        return {name for name, _ in ranked[:keep_count]}
    byte_budget = keep_bf16_ratio * sum(size for _, size in ranked)
    used_bytes = 0
    kept: set[str] = set()
    for name, size in ranked:
        if len(kept) + 1 >= len(ranked):
            break
        if used_bytes + size <= byte_budget:
            kept.add(name)
            used_bytes += size
    return kept


def select_aqlora_partition(
    scores: Sequence[LayerErrorScore],
    *,
    family: str,
    scope: str = "main-blocks",
    metric: str = "rel_l2",
    budget_mode: str = "layer_ratio",
    keep_bf16_ratio: float = 0.15,
) -> AQLoRAPlan:
    """Select protected BF16 layers vs quantized NF4 layers under budget."""
    validate_aqlora_params(
        family=family,
        scope=scope,
        metric=metric,
        budget_mode=budget_mode,
        keep_bf16_ratio=keep_bf16_ratio,
    )
    if not scores:
        raise ValueError("AQLoRA requires at least one candidate Linear layer")
    if len({item.module for item in scores}) != len(scores):
        raise ValueError("AQLoRA scores contain duplicate module paths")
    metric_value = lambda item: getattr(item, metric)
    ranked = [
        replace(item, score=float(metric_value(item)))
        for item in sorted(scores, key=lambda item: (-metric_value(item), item.module))
    ]
    total_bf16_bytes = sum(item.bf16_bytes for item in ranked)
    kept_set = _select_budgeted_bf16(
        [(item.module, item.bf16_bytes) for item in ranked], budget_mode, keep_bf16_ratio
    )
    kept_modules = tuple(sorted(kept_set))
    quantized_modules = tuple(sorted(item.module for item in ranked if item.module not in kept_set))
    if not quantized_modules:
        raise ValueError("AQLoRA partition must quantize at least one layer")

    est_bf16 = sum(item.bf16_bytes for item in ranked if item.module in kept_set)
    est_nf4 = sum(item.nf4_est_bytes for item in ranked if item.module not in kept_set)
    return AQLoRAPlan(
        family=family,
        scope=scope,
        metric=metric,
        budget_mode=budget_mode,
        keep_bf16_ratio=float(keep_bf16_ratio),
        candidate_modules=tuple(sorted(item.module for item in ranked)),
        kept_bf16_modules=kept_modules,
        quantized_modules=quantized_modules,
        layer_scores=tuple(ranked),
        estimated_bf16_bytes=est_bf16,
        estimated_nf4_bytes=est_nf4,
        candidate_bf16_bytes=total_bf16_bytes,
    )


def plan_aqlora_mixed_nf4(
    weights: Mapping[str, Any],
    candidate_modules: Sequence[str],
    *,
    family: str,
    scope: str = "main-blocks",
    metric: str = "rel_l2",
    budget_mode: str = "layer_ratio",
    keep_bf16_ratio: float = 0.15,
    prefix: str = "",
    score_device: str = "cpu",
) -> AQLoRAPlan:
    """Convenience entrypoint: score candidate weights and build an AQLoRAPlan."""
    validate_aqlora_params(
        family=family,
        scope=scope,
        metric=metric,
        budget_mode=budget_mode,
        keep_bf16_ratio=keep_bf16_ratio,
    )
    scores = score_nf4_reconstruction_errors(
        weights,
        candidate_modules,
        prefix=prefix,
        metric=metric,
        score_device=score_device,
    )
    return select_aqlora_partition(
        scores,
        family=family,
        scope=scope,
        metric=metric,
        budget_mode=budget_mode,
        keep_bf16_ratio=keep_bf16_ratio,
    )


def validate_aqlora_manifest_section(
    section: Any,
    *,
    family: str,
    quantized_modules: Sequence[str],
    expected_candidates: Sequence[str],
) -> None:
    """Header-only strict validation of ``manifest['aqlora']`` (no torch/bnb import)."""
    required_keys = {
        "scope",
        "metric",
        "budget_mode",
        "keep_bf16_ratio",
        "candidate_count",
        "kept_bf16_count",
        "quantized_count",
        "kept_bf16_modules",
    }
    if not isinstance(section, dict) or set(section) != required_keys:
        raise ValueError("Invalid AQLoRA manifest metadata fields")
    validate_aqlora_params(
        family=family,
        scope=section["scope"],
        metric=section["metric"],
        budget_mode=section["budget_mode"],
        keep_bf16_ratio=section["keep_bf16_ratio"],
    )
    kept = section["kept_bf16_modules"]
    if (
        not isinstance(kept, list)
        or any(not isinstance(item, str) or not item for item in kept)
        or kept != sorted(set(kept))
    ):
        raise ValueError("AQLoRA kept_bf16_modules must be a sorted unique list of module paths")
    q_list = list(quantized_modules)
    if q_list != sorted(set(q_list)) or not q_list:
        raise ValueError("AQLoRA quantized modules must be a non-empty sorted unique list")
    if set(q_list) & set(kept):
        raise ValueError("AQLoRA quantized modules and kept_bf16_modules must be disjoint")
    expected_sorted = sorted(expected_candidates)
    if sorted(q_list + kept) != expected_sorted:
        raise ValueError("AQLoRA partition does not match model candidate modules")
    if (
        type(section["candidate_count"]) is not int
        or type(section["kept_bf16_count"]) is not int
        or type(section["quantized_count"]) is not int
        or section["candidate_count"] != len(expected_sorted)
        or section["kept_bf16_count"] != len(kept)
        or section["quantized_count"] != len(q_list)
    ):
        raise ValueError("AQLoRA manifest counts disagree with module lists")
