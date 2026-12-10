"""Canonical JSON header for a CPU hybrid quantization plan (no weight payload)."""
from __future__ import annotations

import json
import math
import re
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from library.models.family_registry import MODEL_FAMILY_REGISTRY

from ._hybrid_codebooks import codebook_sha256
from ._hybrid_spec import (
    HIGGS_CODEBOOK,
    HYBRID_POLICY,
    HYBRID_QUANT_FORMATS,
    HiggsConfig,
    estimate_weight_bytes,
    validate_hybrid_options,
)
from .policy import static_scope_candidates

if TYPE_CHECKING:
    from .hybrid_scorer import HybridQuantPlan

HYBRID_MANIFEST_FORMAT = "dragon-trainer.hybrid-quantization"
HYBRID_MANIFEST_VERSION = 1
_MAX_HEADER_BYTES = 8 * 1024 * 1024
_REQUIRED_FIELDS = {
    "format", "version", "family", "policy", "quant_format", "scope", "metric", "budget_mode", "keep_bf16_ratio",
    "alpha_attn", "higgs_config", "candidate_modules", "kept_bf16_modules", "quantized_modules", "manifest_sha256",
}
_OPTIONAL_FIELDS = {"source_sha256", "codebook_sha256"}
_MODULE_FIELDS = {"module", "quant_format", "shape", "estimated_bytes"}


def _manifest_digest(manifest: dict) -> str:
    payload = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical_json.encode("utf-8")).hexdigest()


def _layer_entries(plan: HybridQuantPlan, modules: tuple[str, ...], quant_format: str) -> list[dict]:
    config = plan.higgs_config if quant_format == "higgs_2d4b" else None
    return [
        {
            "module": module,
            "quant_format": quant_format,
            "shape": list(plan.module_shapes[module]),
            "estimated_bytes": estimate_weight_bytes(plan.module_shapes[module], quant_format, config),
        }
        for module in modules
    ]


def build_hybrid_manifest(plan: HybridQuantPlan, *, source_sha256: str | None = None) -> dict:
    if set(plan.module_shapes) != set(plan.kept_bf16_modules) | set(plan.quantized_modules):
        raise ValueError("Hybrid plan partition does not cover the Linear inventory")
    manifest = {
        "format": HYBRID_MANIFEST_FORMAT,
        "version": HYBRID_MANIFEST_VERSION,
        "family": plan.family,
        "policy": HYBRID_POLICY,
        "quant_format": plan.quant_format,
        "scope": plan.scope,
        "metric": plan.metric,
        "budget_mode": plan.budget_mode,
        "keep_bf16_ratio": plan.keep_bf16_ratio,
        "alpha_attn": plan.alpha_attn,
        "higgs_config": plan.higgs_config.as_dict() if plan.higgs_config is not None else None,
        "candidate_modules": list(plan.candidate_modules),
        "kept_bf16_modules": _layer_entries(plan, plan.kept_bf16_modules, "bf16"),
        "quantized_modules": _layer_entries(plan, plan.quantized_modules, plan.quant_format),
        "codebook_sha256": codebook_sha256(plan.quant_format),
    }
    if source_sha256 is not None:
        manifest["source_sha256"] = source_sha256
    manifest["manifest_sha256"] = _manifest_digest(manifest)
    return validate_hybrid_manifest(manifest)


def _is_sha256(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _is_module_name(value) -> bool:
    return isinstance(value, str) and all(part and not any(char.isspace() for char in part) for part in value.split("."))


def _validate_sorted_names(names) -> None:
    if not isinstance(names, list) or any(not _is_module_name(name) for name in names) or names != sorted(set(names)):
        raise ValueError("Hybrid module paths must be a sorted, unique list of names")


def _validate_layers(layers, quant_format: str, config: HiggsConfig | None) -> dict[str, tuple[int, int]]:
    if not isinstance(layers, list) or (quant_format != "bf16" and not layers):
        raise ValueError(f"Invalid {quant_format} module records")
    names, shapes = [], {}
    for entry in layers:
        if not isinstance(entry, dict) or set(entry) != _MODULE_FIELDS or entry["quant_format"] != quant_format:
            raise ValueError(f"Invalid {quant_format} module fields or format")
        name, shape, size = entry["module"], entry["shape"], entry["estimated_bytes"]
        if not _is_module_name(name):
            raise ValueError("Invalid hybrid module name")
        if not isinstance(shape, list) or len(shape) != 2 or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError(f"Invalid hybrid module shape: {name}")
        if type(size) is not int or size != estimate_weight_bytes(tuple(shape), quant_format, config):
            raise ValueError(f"Incorrect estimated_bytes for {name}")
        names.append(name)
        shapes[name] = tuple(shape)
    _validate_sorted_names(names)
    return shapes


def _validate_partition(manifest: dict, config: HiggsConfig | None) -> None:
    kept = _validate_layers(manifest["kept_bf16_modules"], "bf16", None)
    quantized = _validate_layers(manifest["quantized_modules"], manifest["quant_format"], config)
    candidates = manifest["candidate_modules"]
    _validate_sorted_names(candidates)
    shapes = kept | quantized
    if kept.keys() & quantized.keys() or not quantized.keys() <= set(candidates) <= shapes.keys():
        raise ValueError("Invalid hybrid candidate or BF16/quantized partition")
    family, scope = manifest["family"], manifest["scope"]
    if ((scope == "all-linear" or family in MODEL_FAMILY_REGISTRY)
            and tuple(candidates) != static_scope_candidates(shapes, family, scope)):
        raise ValueError("Hybrid candidates do not match the declared scope")
    budgeted = kept.keys() & set(candidates)
    ratio = manifest["keep_bf16_ratio"]
    if manifest["budget_mode"] == "layer_ratio":
        if len(budgeted) != math.ceil(len(candidates) * ratio):
            raise ValueError("Hybrid BF16 layer count does not match the budget")
        return
    sizes = {name: estimate_weight_bytes(shapes[name], "bf16") for name in candidates}
    if sum(sizes[name] for name in budgeted) > sum(sizes.values()) * ratio:
        raise ValueError("Hybrid BF16 byte count exceeds the budget")


def _validate_higgs_header(quant_format, config) -> HiggsConfig | None:
    if quant_format == "nf4" and config is None:
        return None
    if (quant_format != "higgs_2d4b" or not isinstance(config, dict)
            or set(config) != {"block_size", "codebook"} or config["codebook"] != HIGGS_CODEBOOK):
        raise ValueError("Invalid higgs_config for the declared format")
    return HiggsConfig(block_size=config["block_size"])


def validate_hybrid_manifest(manifest: dict, *, expected_source_sha256: str | None = None) -> dict:
    """Validate schema, scope, partition, budget, and digests without touching tensors."""
    if not isinstance(manifest, dict) or not _REQUIRED_FIELDS <= manifest.keys() <= _REQUIRED_FIELDS | _OPTIONAL_FIELDS:
        raise ValueError("Invalid hybrid manifest fields")
    if (manifest["format"] != HYBRID_MANIFEST_FORMAT or type(manifest["version"]) is not int
            or manifest["version"] != HYBRID_MANIFEST_VERSION or manifest["policy"] != HYBRID_POLICY):
        raise ValueError("Unsupported hybrid manifest format, version, or policy")
    validate_hybrid_options(
        manifest["family"], manifest["scope"], manifest["metric"], manifest["budget_mode"],
        manifest["keep_bf16_ratio"], manifest["alpha_attn"],
    )
    quant_format = manifest["quant_format"]
    if quant_format not in HYBRID_QUANT_FORMATS:
        raise ValueError("Unsupported hybrid manifest quant_format")
    config = _validate_higgs_header(quant_format, manifest["higgs_config"])
    _validate_partition(manifest, config)
    for field in _OPTIONAL_FIELDS | {"manifest_sha256"}:
        if field in manifest and not _is_sha256(manifest[field]):
            raise ValueError(f"Invalid hybrid {field}")
    if expected_source_sha256 is not None and manifest.get("source_sha256") != expected_source_sha256:
        raise ValueError("Hybrid source_sha256 mismatch")
    if "codebook_sha256" in manifest and manifest["codebook_sha256"] != codebook_sha256(quant_format):
        raise ValueError("Hybrid codebook_sha256 mismatch")
    if manifest["manifest_sha256"] != _manifest_digest(manifest):
        raise ValueError("Hybrid manifest_sha256 mismatch")
    return manifest


def save_hybrid_manifest(manifest: dict, path: str | Path) -> None:
    """Write only the validated JSON header."""
    validate_hybrid_manifest(manifest)
    data = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if len(data) > _MAX_HEADER_BYTES:
        raise ValueError("Oversized hybrid manifest")
    Path(path).expanduser().write_bytes(data)


def _unique_object(pairs) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate hybrid manifest JSON key: {key}")
        result[key] = value
    return result


def inspect_hybrid_manifest(path: str | Path, *, expected_source_sha256: str | None = None) -> dict:
    """Read and validate only the bounded JSON header, using the standard library."""
    with Path(path).expanduser().open("rb") as stream:
        header = stream.read(_MAX_HEADER_BYTES + 1)
    if len(header) > _MAX_HEADER_BYTES:
        raise ValueError("Oversized hybrid manifest")
    manifest = json.loads(header, object_pairs_hook=_unique_object)
    return validate_hybrid_manifest(manifest, expected_source_sha256=expected_source_sha256)
