"""Shared fail-closed validation and reporting for QTIP inference."""
from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import SafetensorError

from .qtip_format import QTIP_RUNTIME_FAMILIES, inspect_qtip_checkpoint


def _arg(args, key, default=None):
    return args.get(key, default) if isinstance(args, Mapping) else getattr(args, key, default)


def inspect_qtip_inference_checkpoint(dit_path) -> tuple[dict | None, str | None]:
    if dit_path is None:
        return None, None
    target = Path(dit_path).expanduser()
    if not target.is_file() or target.suffix.lower() != ".safetensors":
        return None, None
    try:
        return inspect_qtip_checkpoint(str(target), family=None), None
    except ValueError as exc:
        if "QTIP" in str(exc):
            return None, str(exc)
        return None, None
    except (OSError, SafetensorError):
        return None, None


def _inspect_qtip_dit_manifest(args) -> tuple[dict | None, str | None]:
    return inspect_qtip_inference_checkpoint(_arg(args, "dit"))


def _truthy(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "none", "off"}
    return bool(value)


def _evaluate_qtip_inference(family: str, args) -> tuple[list[str], dict | None]:
    manifest, invalid_reason = _inspect_qtip_dit_manifest(args)
    if invalid_reason is not None:
        return [f"Invalid QTIP 1MAD checkpoint: {invalid_reason}"], None
    if manifest is None:
        return [], None
    if family not in QTIP_RUNTIME_FAMILIES:
        return [f"{family} does not support QTIP 1MAD inference"], manifest
    if manifest["family"] != family:
        return [
            f"QTIP 1MAD checkpoint belongs to family={manifest['family']!r}, not {family!r}"
        ], manifest
    errors = []
    if str(_arg(args, "runtime_dtype", "bf16") or "bf16").strip().lower() not in {"bf16", "bfloat16"}:
        errors.append("runtime dtype must be BF16")
    for name in ("dit_weight_dtype", "dtype"):
        value = _arg(args, name)
        if value is not None and value not in {torch.bfloat16, "bf16", "bfloat16"}:
            errors.append(f"{name} must be BF16")
    value = _arg(args, "base_compute")
    if value is not None and str(value).strip().lower() not in {"bf16", "bfloat16"}:
        errors.append("base_compute must be BF16")
    for name in ("compile", "compile_blocks"):
        if _truthy(_arg(args, name, False)):
            errors.append(f"--{name.replace('_', '-')}")
    for name in ("nf4", "nf4_path", "nf4_prequantized_path"):
        if _truthy(_arg(args, name, False)):
            errors.append(f"--{name.replace('_', '-')}")
    blocks_to_swap = _arg(args, "blocks_to_swap")
    if blocks_to_swap is not None and int(blocks_to_swap or 0) != 0:
        errors.append("blocks_to_swap=0")
    return errors, manifest


def qtip_inference_errors(family: str, args) -> list[str]:
    return _evaluate_qtip_inference(family, args)[0]


def validate_qtip_inference_args(args, family: str) -> dict | None:
    errors, manifest = _evaluate_qtip_inference(family, args)
    if errors:
        raise ValueError("QTIP 1MAD inference requires " + "; ".join(errors))
    return manifest


def log_qtip_inference_summary(
    model, *, family: str | None = None, logger_instance: logging.Logger | None = None
) -> dict | None:
    model_family = getattr(model, "_qtip_family", None)
    if model_family is None:
        return None
    family = family or model_family
    cfg = getattr(model, "_qtip_config", None)
    aqlora = getattr(model, "_qtip_aqlora", None) or {}
    quantized = aqlora.get("quantized_count")
    kept_bf16 = aqlora.get("kept_bf16_count")
    if quantized is None or kept_bf16 is None:
        from .qtip_triton import QtipTritonLinear

        if quantized is None:
            quantized = sum(isinstance(module, QtipTritonLinear) for module in model.modules())
        if kept_bf16 is None:
            kept_bf16 = len(aqlora.get("kept_bf16_modules", ()))
    summary = {
        "family": family,
        "bits": getattr(cfg, "bits", None),
        "L": getattr(cfg, "L", None),
        "quantized": quantized,
        "kept_bf16": kept_bf16,
    }
    (logger_instance or logging.getLogger(__name__)).info(
        "[qtip][inference] family=%s bits=%s L=%s quantized=%s kept_bf16=%s",
        summary["family"], summary["bits"], summary["L"], summary["quantized"], summary["kept_bf16"],
    )
    return summary
