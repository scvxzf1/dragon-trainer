"""Offline QTIP 1MAD checkpoint serialization and meta-model fast restoration."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from library.models.family_registry import MODEL_FAMILY_REGISTRY

from .qtip_aqlora import _cached_qweight, _snapshot_to_cpu
from .qtip_format import (
    QTIP_AQLORA_POLICY,
    QTIP_MANIFEST_KEY,
    inspect_qtip_checkpoint,
    validate_qtip_payload,
)
from .qtip_hessian import (
    QTIP_ENCODER_MODES,
    load_qtip_hessian,
    quantize_qtip_with_mode,
    resolve_hessian_file,
)
from .qtip_trellis import QtipConfig, QtipTrellisTensor, estimate_qtip_bytes
from .qtip_triton import QtipTritonLinear, _check_config


def _model_inventory(model: torch.nn.Module, *, conversion: bool, prefix: str = "") -> dict[str, dict]:
    params = dict(model.named_parameters())
    state = model.state_dict()
    if any(
        key.endswith(".packed_codes") or key.endswith(".scales") or "quant_state" in key or "lora_" in key
        for key in state
    ):
        raise ValueError("Expected ordinary model without packed weights or adapters")
    inventory: dict[str, dict] = {}
    for key in sorted(state):
        value = state[key]
        if conversion:
            if value.device.type != "cpu":
                raise ValueError("QTIP conversion requires a CPU model")
            if value.is_floating_point() and (
                (key in params and value.dtype != torch.bfloat16)
                or (key not in params and value.dtype not in (torch.bfloat16, torch.float32))
            ):
                raise ValueError(f"Invalid source floating tensor dtype: {key}")
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite source tensor: {key}")
        inventory[prefix + key] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype).removeprefix("torch."),
        }
    return inventory


def _validate_loaded_model_inventory(model: torch.nn.Module, manifest: dict) -> None:
    prefix = manifest.get("prefix", "")
    expected = _model_inventory(model, conversion=False, prefix=prefix)
    actual = manifest["source_tensors"]
    if set(expected) != set(actual) or any(expected[k]["shape"] != actual[k]["shape"] for k in expected):
        raise ValueError("QTIP 1MAD source inventory differs from model")
    params = dict(model.named_parameters())
    for key, entry in actual.items():
        model_key = key.removeprefix(prefix)
        if model_key in params and params[model_key].is_floating_point() and entry["dtype"] != "bfloat16":
            raise ValueError(f"QTIP 1MAD floating parameters must be BF16: {key}")
        if model_key not in params and expected[key]["dtype"] != entry["dtype"]:
            raise ValueError(f"QTIP 1MAD buffer dtype differs from model: {key}")


@torch.no_grad()
def save_qtip_checkpoint(
    model: torch.nn.Module,
    path: str | Path,
    *,
    family: str,
    source_sha256: str,
    qtip_config: QtipConfig,
    kept_bf16_modules: Sequence[str],
    quantized_modules: Sequence[str],
    aqlora_metadata: dict,
    prefix: str = "",
    metadata: dict[str, str] | None = None,
    quantize_device: str | torch.device = "cpu",
    cache_dir: str | Path | None = None,
    progress_every: int = 0,
    encoder_mode: str = "base",
    scale_refit_iters: int = 2,
    hessian_damp: float = 0.01,
    hessian_dir: str | Path | None = None,
    hessians: Mapping[str, tuple[torch.Tensor | None, torch.Tensor | None]] | None = None,
) -> dict:
    """Serialize a canonical self-contained QTIP 1MAD safetensors checkpoint atomically."""
    if family not in MODEL_FAMILY_REGISTRY:
        raise ValueError(f"Unsupported model family: {family!r}")
    _check_config(qtip_config)
    if encoder_mode not in QTIP_ENCODER_MODES:
        raise ValueError(f"Unsupported QTIP encoder_mode: {encoder_mode!r}")
    if int(scale_refit_iters) < 1:
        raise ValueError("scale_refit_iters must be >= 1")
    if float(hessian_damp) <= 0.0:
        raise ValueError("hessian_damp must be > 0")
    output = Path(path).expanduser()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    if not isinstance(source_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise ValueError("source_sha256 must be 64 lowercase hexadecimal characters")
    if prefix and not prefix.endswith("."):
        raise ValueError("prefix must be empty or end with '.'")

    kept = sorted(set(kept_bf16_modules))
    quantized = sorted(set(quantized_modules))
    if not quantized or len(quantized) != len(quantized_modules) or len(kept) != len(kept_bf16_modules):
        raise ValueError("QTIP quantized_modules and kept_bf16_modules must be unique (quantized non-empty)")
    if set(kept) & set(quantized):
        raise ValueError("QTIP quantized_modules and kept_bf16_modules must be disjoint")

    if encoder_mode in ("diag_h", "block_ldlq"):
        if hessians is None and hessian_dir is None:
            raise ValueError(f"hessians or hessian_dir is required for encoder_mode={encoder_mode!r}")
        for mod in quantized:
            if hessians is not None and mod in hessians:
                diag_h, h_rot = hessians[mod]
                if encoder_mode == "diag_h" and diag_h is None:
                    raise ValueError(f"Missing diag_h Hessian for module: {mod}")
                if encoder_mode == "block_ldlq" and h_rot is None:
                    raise ValueError(f"Missing h_rot Hessian for module: {mod}")
            elif hessian_dir is not None:
                h_file = resolve_hessian_file(hessian_dir, mod)
                if not h_file.is_file():
                    raise FileNotFoundError(f"Missing Hessian file for {mod}: {h_file}")
            else:
                raise ValueError(f"Missing Hessian entry for module: {mod}")

    inventory = _model_inventory(model, conversion=True, prefix=prefix)
    state = model.state_dict()
    for mod in quantized:
        module = model.get_submodule(mod)
        if type(module) is not torch.nn.Linear or "forward" in module.__dict__:
            raise ValueError(f"QTIP target must be ordinary unpatched Linear: {mod}")
        w_key = prefix + mod + ".weight"
        if w_key not in inventory or inventory[w_key]["dtype"] != "bfloat16" or len(inventory[w_key]["shape"]) != 2:
            raise ValueError(f"QTIP target weight must be 2D BF16: {mod}")

    cache_path = Path(cache_dir).expanduser() if cache_dir is not None else None
    manifest = {
        "version": 1,
        "family": family,
        "policy": QTIP_AQLORA_POLICY,
        "compute_dtype": "bfloat16",
        "qtip_config": asdict(qtip_config),
        "aqlora": dict(aqlora_metadata),
        "modules": quantized,
        "source_tensors": inventory,
        "source_sha256": source_sha256,
        **({"prefix": prefix} if prefix else {}),
    }

    payload: dict[str, torch.Tensor] = {prefix + k: v for k, v in state.items()}
    original_quant_bytes = 0
    packed_quant_bytes = 0
    total = len(quantized)
    for idx, mod in enumerate(quantized, 1):
        w_key = prefix + mod + ".weight"
        weight = payload.pop(w_key)
        if encoder_mode == "base":
            qweight = _cached_qweight(
                weight,
                qtip_config,
                name=mod,
                cache_dir=cache_path,
                quant_device=quantize_device,
                target_device=torch.device("cpu"),
            )
        else:
            diag_h: torch.Tensor | None = None
            h_rot: torch.Tensor | None = None
            if encoder_mode in ("diag_h", "block_ldlq"):
                if hessians is not None and mod in hessians:
                    diag_h, h_rot = hessians[mod]
                else:
                    assert hessian_dir is not None
                    diag_h, h_rot = load_qtip_hessian(resolve_hessian_file(hessian_dir, mod))
            qweight = quantize_qtip_with_mode(
                weight.to(quantize_device),
                qtip_config,
                encoder_mode=encoder_mode,
                diag_h=diag_h,
                h_rot=h_rot,
                scale_refit_iters=scale_refit_iters,
                hessian_damp=hessian_damp,
            )
        codes = qweight.packed_codes.cpu().contiguous()
        scales = qweight.scales.cpu().contiguous()
        if not torch.isfinite(scales).all():
            raise ValueError(f"Nonfinite QTIP scales produced for {mod}")
        payload[prefix + mod + ".packed_codes"] = codes
        payload[prefix + mod + ".scales"] = scales
        original_quant_bytes += weight.nbytes
        packed_quant_bytes += codes.nbytes + scales.nbytes
        if progress_every > 0 and (idx % progress_every == 0 or idx == total):
            print(f"[qtip-export] quantized {idx}/{total}: {mod}", flush=True)

    retained_bytes = sum(t.nbytes for k, t in payload.items() if not (k.endswith(".packed_codes") or k.endswith(".scales")))
    total_elements = sum(t.numel() for t in state.values())
    effective_bpw = 8.0 * (packed_quant_bytes + retained_bytes) / max(1, total_elements)

    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + output.name + ".", dir=output.parent)
    os.close(fd)
    try:
        out_metadata = dict(metadata or {})
        if QTIP_MANIFEST_KEY in out_metadata:
            raise ValueError(f"Existing metadata already contains {QTIP_MANIFEST_KEY}")
        out_metadata[QTIP_MANIFEST_KEY] = json.dumps(manifest, sort_keys=True)
        if encoder_mode != "base":
            out_metadata["diffusion.qtip_1mad.encoder"] = json.dumps(
                {
                    "mode": encoder_mode,
                    "scale_refit_iters": int(scale_refit_iters),
                    "hessian_damp": float(hessian_damp),
                },
                sort_keys=True,
            )
        save_file(payload, temporary, metadata=out_metadata)
        validated = inspect_qtip_checkpoint(temporary, family=family)
        if validated is None:
            raise ValueError("Canonical QTIP 1MAD manifest was not published")
        validate_qtip_payload(temporary, family=family, manifest=validated)
        os.link(temporary, output)
        return {
            "output": str(output),
            "family": family,
            "policy": QTIP_AQLORA_POLICY,
            "source_sha256": source_sha256,
            "bytes": output.stat().st_size,
            "quantized_weights": len(quantized),
            "kept_bf16_weights": len(kept),
            "original_quantized_bytes": original_quant_bytes,
            "packed_quantized_bytes": packed_quant_bytes,
            "effective_bpw": effective_bpw,
            "qtip_config": asdict(qtip_config),
            "aqlora": dict(aqlora_metadata),
            **({"encoder_mode": encoder_mode} if encoder_mode != "base" else {}),
        }
    finally:
        Path(temporary).unlink(missing_ok=True)


@torch.no_grad()
def load_qtip_into(
    model: torch.nn.Module,
    path: str | Path,
    *,
    family: str,
    dtype: torch.dtype,
    device: str | torch.device,
    block_swap: bool = False,
) -> torch.nn.Module:
    """Restore a canonical QTIP 1MAD checkpoint into a meta model cleanly and fast."""
    if dtype != torch.bfloat16:
        raise ValueError("QTIP 1MAD checkpoint loading requires BF16 compute")
    ckpt_path = Path(path).expanduser()
    manifest = inspect_qtip_checkpoint(ckpt_path, family=family)
    if manifest is None:
        raise ValueError("Not a canonical QTIP 1MAD checkpoint")
    if any(p.device.type != "meta" for p in model.parameters()):
        raise ValueError("QTIP 1MAD loading requires a meta model")
    _validate_loaded_model_inventory(model, manifest)

    cfg = QtipConfig(**manifest["qtip_config"])
    _check_config(cfg)
    dest = torch.device(device)
    prefix = manifest.get("prefix", "")
    paths = list(manifest["modules"])
    targets = {prefix + p + ".weight" for p in paths}
    biases = {prefix + p + ".bias" for p in paths if model.get_submodule(p).bias is not None}
    model_targets = {p + ".weight" for p in paths}
    model_biases = {p + ".bias" for p in paths if model.get_submodule(p).bias is not None}

    restored: dict[str, QtipTritonLinear] = {}
    retained: dict[str, torch.Tensor] = {}
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as handle:
        for p in paths:
            base = prefix + p
            target = model.get_submodule(p)
            if type(target) is not torch.nn.Linear:
                raise ValueError(f"Expected ordinary Linear placeholder at {p}")
            shape = (target.out_features, target.in_features)
            expected_sizes = estimate_qtip_bytes(shape, cfg)
            codes = handle.get_tensor(base + ".packed_codes")
            scales = handle.get_tensor(base + ".scales")
            if codes.dtype != torch.uint8 or codes.shape != (expected_sizes["code_bytes"],):
                raise ValueError(f"Invalid QTIP packed_codes payload at {p}")
            if (
                scales.dtype != torch.float32
                or scales.shape != (expected_sizes["scale_bytes"] // 4,)
                or not torch.isfinite(scales).all()
            ):
                raise ValueError(f"Invalid or nonfinite QTIP scales payload at {p}")
            bias = None
            if target.bias is not None:
                bias_t = handle.get_tensor(base + ".bias")
                bias = bias_t if dest.type == "cpu" else bias_t.to(dest)
            codes_dst = codes.contiguous() if dest.type == "cpu" else codes.to(dest).contiguous()
            scales_dst = scales.contiguous() if dest.type == "cpu" else scales.to(dest).contiguous()
            qweight = QtipTrellisTensor(shape, codes_dst, scales_dst, cfg)
            restored[p] = QtipTritonLinear.from_qtip_tensor(
                qweight, bias, compute_dtype=torch.bfloat16, block_swap=block_swap,
            )

        for key in manifest["source_tensors"]:
            if key not in (targets | biases):
                tensor = handle.get_tensor(key)
                retained[key.removeprefix(prefix)] = tensor if dest.type == "cpu" else tensor.to(dest)

    missing, unexpected = model.load_state_dict(retained, strict=False, assign=True)
    if set(missing) != (model_targets | model_biases) or unexpected:
        raise ValueError(f"QTIP 1MAD state mismatch: missing={missing}, unexpected={unexpected}")

    for p, module in restored.items():
        if "." in p:
            parent, attr = p.rsplit(".", 1)
            target_parent = model.get_submodule(parent)
        else:
            attr, target_parent = p, model
        setattr(target_parent, attr, module)

    model._qtip_family = family
    model._qtip_policy = manifest["policy"]
    model._qtip_config = cfg
    model._qtip_aqlora = manifest["aqlora"]
    return model
