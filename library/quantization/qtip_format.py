"""Canonical, self-contained QTIP 1MAD safetensors manifest validation."""
from __future__ import annotations

import json
from pathlib import Path
import re

from safetensors import safe_open

from library.models.family_registry import MODEL_FAMILY_REGISTRY

from ._hybrid_spec import HYBRID_QUANT_FORMATS, ceil_div, validate_hybrid_options
from .aqlora import aqlora_allowed_scopes
from .format import DTYPES

QTIP_MANIFEST_KEY = "diffusion.qtip_1mad.manifest"
QTIP_AQLORA_POLICY = "aqlora-qtip-1mad-v1"
QTIP_RUNTIME_FAMILIES = frozenset(
    name for name, spec in MODEL_FAMILY_REGISTRY.items()
    if spec.quantization.supports_qtip_runtime
)

_BLOCK = 64
_MAX_HEADER_BYTES = 64 * 1024 * 1024
_MAX_MANIFEST_BYTES = 8_000_000
_REQUIRED_MANIFEST_FIELDS = frozenset({
    "version",
    "family",
    "policy",
    "compute_dtype",
    "qtip_config",
    "aqlora",
    "modules",
    "source_tensors",
    "source_sha256",
})
_OPTIONAL_MANIFEST_FIELDS = frozenset({"prefix"})
_REQUIRED_QTIP_CONFIG_FIELDS = frozenset({
    "bits",
    "L",
    "V",
    "decoder_mode",
    "hadamard_block_size",
    "seq_len",
    "seed",
    "two_sided",
})
_REQUIRED_AQLORA_FIELDS = frozenset({
    "scope",
    "metric",
    "budget_mode",
    "keep_bf16_ratio",
    "alpha_attn",
    "score_quant_format",
    "candidate_count",
    "kept_bf16_count",
    "quantized_count",
    "kept_bf16_modules",
})


def _estimate_1mad_sizes(shape: list[int], qcfg: dict) -> tuple[int, int]:
    rows, cols = shape
    padded_cols = ceil_div(cols, _BLOCK) * _BLOCK
    padded = rows * padded_cols
    code_bytes = ceil_div(padded * qcfg["bits"], 8)
    scale_count = padded // _BLOCK
    return code_bytes, scale_count


def _validate_qtip_config(qcfg: object) -> dict:
    if not isinstance(qcfg, dict) or set(qcfg) != _REQUIRED_QTIP_CONFIG_FIELDS:
        raise ValueError("Invalid QTIP config fields in manifest")
    bits = qcfg["bits"]
    L = qcfg["L"]
    V = qcfg["V"]
    decoder_mode = qcfg["decoder_mode"]
    block = qcfg["hadamard_block_size"]
    seq_len = qcfg["seq_len"]
    seed = qcfg["seed"]
    two_sided = qcfg["two_sided"]
    if (
        type(bits) is not int or bits not in (2, 3, 4)
        or type(V) is not int or V != 1
        or decoder_mode != "1mad"
        or type(L) is not int or not (bits <= L <= 12)
        or type(block) is not int or block != _BLOCK
        or type(seq_len) is not int or seq_len < 1
        or type(seed) is not int
        or two_sided is not False
    ):
        raise ValueError("Unsupported QTIP 1MAD config parameters in manifest")
    return qcfg


def _validate_aqlora_section(
    section: object,
    *,
    family: str,
    quantized_modules: list[str],
) -> None:
    if not isinstance(section, dict) or set(section) != _REQUIRED_AQLORA_FIELDS:
        raise ValueError("Invalid QTIP AQLoRA manifest metadata fields")
    validate_hybrid_options(
        family,
        section["scope"],
        section["metric"],
        section["budget_mode"],
        section["keep_bf16_ratio"],
        section["alpha_attn"],
    )
    allowed_scopes = aqlora_allowed_scopes(family)
    if allowed_scopes and section["scope"] not in allowed_scopes:
        raise ValueError(f"Unsupported AQLoRA scope for {family}: {section['scope']!r}")
    if section["score_quant_format"] not in HYBRID_QUANT_FORMATS:
        raise ValueError(f"Unsupported AQLoRA score_quant_format: {section['score_quant_format']!r}")
    kept = section["kept_bf16_modules"]
    if (
        not isinstance(kept, list)
        or any(not isinstance(item, str) or not item for item in kept)
        or kept != sorted(set(kept))
    ):
        raise ValueError("QTIP kept_bf16_modules must be a sorted unique list")
    if set(quantized_modules) & set(kept):
        raise ValueError("QTIP quantized modules and kept_bf16_modules must be disjoint")
    if (
        type(section["candidate_count"]) is not int
        or type(section["kept_bf16_count"]) is not int
        or type(section["quantized_count"]) is not int
        or section["kept_bf16_count"] != len(kept)
        or section["quantized_count"] != len(quantized_modules)
        or section["candidate_count"] != len(kept) + len(quantized_modules)
    ):
        raise ValueError("QTIP AQLoRA manifest counts disagree with module lists")


def _validate_manifest(manifest: object, family: str | None) -> dict:
    if (
        not isinstance(manifest, dict)
        or not _REQUIRED_MANIFEST_FIELDS <= set(manifest)
        or not set(manifest) <= (_REQUIRED_MANIFEST_FIELDS | _OPTIONAL_MANIFEST_FIELDS)
    ):
        raise ValueError("Invalid QTIP 1MAD manifest fields")
    prefix = manifest.get("prefix", "")
    if not isinstance(prefix, str) or (prefix and not prefix.endswith(".")):
        raise ValueError("Invalid QTIP tensor prefix")
    if (
        type(manifest["version"]) is not int
        or manifest["version"] != 1
        or manifest["family"] not in MODEL_FAMILY_REGISTRY
        or (family is not None and manifest["family"] != family)
        or manifest["policy"] != QTIP_AQLORA_POLICY
        or manifest["compute_dtype"] != "bfloat16"
        or not isinstance(manifest["source_sha256"], str)
        or not re.fullmatch(r"[0-9a-f]{64}", manifest["source_sha256"])
    ):
        raise ValueError("Unsupported QTIP 1MAD family, version, dtype or policy")

    _validate_qtip_config(manifest["qtip_config"])

    inventory = manifest["source_tensors"]
    if not isinstance(inventory, dict) or not inventory:
        raise ValueError("Invalid QTIP source_tensors inventory")
    if list(inventory) != sorted(inventory):
        raise ValueError("QTIP source_tensors inventory must be sorted")
    for key, entry in inventory.items():
        if (
            not isinstance(key, str) or not key or not isinstance(entry, dict)
            or set(entry) != {"shape", "dtype"}
            or entry["dtype"] not in DTYPES
            or not isinstance(entry["shape"], list)
            or not entry["shape"]
            or any(type(d) is not int or d <= 0 for d in entry["shape"])
        ):
            raise ValueError(f"Invalid QTIP source tensor entry: {key!r}")
        if entry["dtype"].startswith("float") and entry["dtype"] != "float32":
            raise ValueError("Retained floating tensors must be BF16 or FP32")

    modules = manifest["modules"]
    if (
        not isinstance(modules, list)
        or not modules
        or any(not isinstance(p, str) or not p for p in modules)
        or modules != sorted(set(modules))
    ):
        raise ValueError("QTIP quantized modules must be a non-empty sorted unique list")

    _validate_aqlora_section(
        manifest["aqlora"],
        family=manifest["family"],
        quantized_modules=modules,
    )

    for path in modules:
        entry = inventory.get(prefix + path + ".weight")
        if not isinstance(entry, dict):
            raise ValueError(f"Missing QTIP module weight in source_tensors: {path}")
        if len(entry["shape"]) != 2 or entry["dtype"] != "bfloat16":
            raise ValueError(f"QTIP quantized target must be a 2D BF16 matrix: {path}")
    return manifest


def inspect_qtip_checkpoint(path: str | Path, *, family: str | None = None) -> dict | None:
    """Inspect safetensors header without touching payloads; fail closed on unmarked packed data."""
    target = Path(path).expanduser()
    if not target.is_file():
        return None
    with target.open("rb") as stream:
        header_len_bytes = stream.read(8)
    if len(header_len_bytes) != 8 or not 0 < int.from_bytes(header_len_bytes, "little") <= _MAX_HEADER_BYTES:
        raise ValueError("Invalid or oversized safetensors header")
    with safe_open(str(target), framework="np") as handle:
        metadata, keys = handle.metadata() or {}, set(handle.keys())
        raw = metadata.get(QTIP_MANIFEST_KEY)
        if raw is None:
            if (
                any(str(k).startswith("diffusion.qtip") for k in metadata)
                or any(k.endswith(".packed_codes") for k in keys)
            ):
                raise ValueError("QTIP packed tensors require a canonical QTIP manifest")
            return None
        if not isinstance(raw, str) or len(raw) > _MAX_MANIFEST_BYTES:
            raise ValueError("Invalid or oversized QTIP 1MAD manifest")
        try:
            manifest = _validate_manifest(json.loads(raw), family)
        except (TypeError, KeyError, IndexError, ValueError) as exc:
            raise ValueError(f"Invalid QTIP 1MAD manifest: {exc}") from exc

        prefix = manifest.get("prefix", "")
        qcfg = manifest["qtip_config"]
        inventory = manifest["source_tensors"]
        targets = {prefix + path + ".weight" for path in manifest["modules"]}
        expected = set(inventory) - targets
        for path in manifest["modules"]:
            base = prefix + path
            expected.add(base + ".packed_codes")
            expected.add(base + ".scales")
        if keys != expected:
            raise ValueError("QTIP 1MAD tensor/payload inventory mismatch")

        for key, entry in inventory.items():
            if key in targets:
                continue
            sl = handle.get_slice(key)
            if sl.get_shape() != entry["shape"] or sl.get_dtype() != DTYPES[entry["dtype"]]:
                raise ValueError(f"QTIP retained tensor shape/dtype mismatch: {key}")

        for path in manifest["modules"]:
            base = prefix + path
            orig_shape = inventory[base + ".weight"]["shape"]
            code_bytes, scale_count = _estimate_1mad_sizes(orig_shape, qcfg)
            codes_slice = handle.get_slice(base + ".packed_codes")
            scales_slice = handle.get_slice(base + ".scales")
            if codes_slice.get_shape() != [code_bytes] or codes_slice.get_dtype() != "U8":
                raise ValueError(f"Invalid QTIP packed_codes header: {base}.packed_codes")
            if scales_slice.get_shape() != [scale_count] or scales_slice.get_dtype() != "F32":
                raise ValueError(f"Invalid QTIP scales header: {base}.scales")
        return manifest


def validate_qtip_payload(
    path: str | Path,
    *,
    family: str | None = None,
    manifest: dict | None = None,
) -> dict | None:
    """Validate serialized QTIP 1MAD tensors after header inspection."""
    import torch

    if manifest is None:
        manifest = inspect_qtip_checkpoint(path, family=family)
    if manifest is None:
        return None
    prefix = manifest.get("prefix", "")
    qcfg = manifest["qtip_config"]
    with safe_open(str(Path(path).expanduser()), framework="pt", device="cpu") as handle:
        for mod in manifest["modules"]:
            base = prefix + mod
            orig_shape = manifest["source_tensors"][base + ".weight"]["shape"]
            code_bytes, scale_count = _estimate_1mad_sizes(orig_shape, qcfg)
            codes = handle.get_tensor(base + ".packed_codes")
            scales = handle.get_tensor(base + ".scales")
            if codes.dtype != torch.uint8 or codes.shape != (code_bytes,) or not codes.is_contiguous():
                raise ValueError(f"Invalid QTIP packed_codes payload: {base}")
            if (
                scales.dtype != torch.float32
                or scales.shape != (scale_count,)
                or not scales.is_contiguous()
                or not torch.isfinite(scales).all()
            ):
                raise ValueError(f"Invalid or nonfinite QTIP scales payload: {base}")
    return manifest
