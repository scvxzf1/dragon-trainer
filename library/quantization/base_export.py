"""Unified catalog, validation, and command construction for base exports."""
from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from library.models.family_registry import MODEL_FAMILY_REGISTRY
from library.quantization.aqlora import AQLORA_BUDGET_MODES, AQLORA_METRICS, AQLORA_SCOPES
from library.quantization.qtip_format import QTIP_RUNTIME_FAMILIES
from library.quantization.qtip_hessian import QTIP_ENCODER_MODES

BASE_QUANT_FORMATS: tuple[str, ...] = ("qtip_1mad", "mixed_nf4")
BASE_QUANT_ACTIONS: tuple[str, ...] = ("plan", "convert", "verify")

_QTIP_SOURCE_KINDS = {
    "krea2_raw": ["file"],
    "qwen_image_2_1": ["file"],
    "z_image": ["file", "dir"],
    "moss_image": ["dir"],
}


def _catalog_data() -> tuple[list[dict[str, Any]], list[str]]:
    qtip_families = sorted(QTIP_RUNTIME_FAMILIES)
    mixed_families = [
        family for family, spec in MODEL_FAMILY_REGISTRY.items()
        # guard-ok: MOSS-Image has no mixed-NF4 converter by contract.
        if spec.topology.mixed_nf4_mlp_spec is not None and family != "moss_image"
    ]
    qtip_capabilities = {
        family: {
            "source_kinds": list(_QTIP_SOURCE_KINDS[family]),
            "default_aqlora_scope": "main-blocks",
        }
        for family in qtip_families
    }
    mixed_capabilities = {}
    for family in mixed_families:
        topology = MODEL_FAMILY_REGISTRY[family].topology
        policies = ["main-mlp"]
        if topology.supports_all_linear_nf4:
            policies.append("all-linear")
        policies.append("aqlora")
        mixed_capabilities[family] = {
            "source_kinds": ["file"],
            "policies": policies,
            "default_aqlora_scope": topology.aqlora_default_scope,
        }
    qtip_presets = [
        {"id": "qtip_4b_base", "label": "4-bit 平衡推荐", "description": "通用 4-bit 基础配置。", "params": {"bits": 4, "L": 10, "encoder_mode": "base", "aqlora_scope": "main-blocks", "keep_bf16_ratio": 0.103}, "requires_hessian_dir": False},
        {"id": "qtip_3b_base", "label": "3-bit 极致显存", "description": "以更低存储换取精度空间。", "params": {"bits": 3, "L": 8, "encoder_mode": "base", "aqlora_scope": "main-blocks", "keep_bf16_ratio": 0.103}, "requires_hessian_dir": False},
        {"id": "qtip_3b_scale_refit", "label": "3-bit Scale Refit", "description": "启用迭代尺度重拟合。", "params": {"bits": 3, "L": 8, "encoder_mode": "scale_refit", "scale_refit_iters": 2, "keep_bf16_ratio": 0.103}, "requires_hessian_dir": False},
        {"id": "qtip_2b_diag_h", "label": "2-bit Diag-H 探索", "description": "使用对角 Hessian 编码。", "params": {"bits": 2, "L": 8, "encoder_mode": "diag_h", "keep_bf16_ratio": 0.103}, "requires_hessian_dir": True},
        {"id": "qtip_2b_block_ldlq", "label": "2-bit Block-LDLQ 探索", "description": "使用分块 LDLQ 编码。", "params": {"bits": 2, "L": 8, "encoder_mode": "block_ldlq", "keep_bf16_ratio": 0.103}, "requires_hessian_dir": True},
    ]
    mixed_presets = [
        {"id": "nf4_main_mlp", "label": "Main-MLP 标准混合 NF4", "description": "量化主干 MLP 投影层。", "params": {"policy": "main-mlp"}, "supported_families": mixed_families},
        {"id": "nf4_aqlora", "label": "AQLoRA 自适应保留 NF4", "description": "按误差预算保留 BF16 层。", "params": {"policy": "aqlora", "keep_bf16_ratio": 0.15}, "supported_families": mixed_families},
        {"id": "nf4_all_linear", "label": "All-Linear 全线性层 NF4", "description": "量化支持族的全部线性层。", "params": {"policy": "all-linear"}, "supported_families": [f for f in mixed_families if MODEL_FAMILY_REGISTRY[f].topology.supports_all_linear_nf4]},
    ]
    formats = [
        {"id": "qtip_1mad", "label": "QTIP 1MAD × AQLoRA", "description": "QTIP 1MAD 量化与 AQLoRA BF16 保留。", "supported_families": qtip_families, "family_capabilities": qtip_capabilities, "presets": qtip_presets, "defaults": {"bits": 4, "L": 10, "seq_len": 256, "seed": 0, "aqlora_scope": "main-blocks", "aqlora_metric": "rel_l2", "aqlora_budget_mode": "param_ratio", "keep_bf16_ratio": 0.103, "alpha_attn": 2.0, "score_quant_format": "nf4", "score_device": "cpu", "quantize_device": "cpu", "encoder_mode": "base", "scale_refit_iters": 2, "hessian_damp": 0.01}, "options": {"bits": [4, 3, 2], "encoder_modes": list(QTIP_ENCODER_MODES), "aqlora_scopes": list(AQLORA_SCOPES), "aqlora_metrics": list(AQLORA_METRICS), "aqlora_budget_modes": list(AQLORA_BUDGET_MODES), "score_quant_formats": ["nf4", "higgs_2d4b"], "devices": ["cpu", "cuda"]}},
        {"id": "mixed_nf4", "label": "Mixed NF4", "description": "NF4 量化与 BF16 线性层混合存储。", "supported_families": mixed_families, "family_capabilities": mixed_capabilities, "presets": mixed_presets, "defaults": {"policy": "main-mlp", "keep_bf16_ratio": 0.15, "aqlora_metric": "rel_l2", "aqlora_budget_mode": "layer_ratio", "score_device": "cpu", "quantize_device": "cpu"}, "options": {"policies": ["main-mlp", "all-linear", "aqlora"], "aqlora_scopes": list(AQLORA_SCOPES), "aqlora_metrics": ["rel_l2", "mse", "frobenius"], "aqlora_budget_modes": ["layer_ratio", "param_ratio"], "devices": ["cpu", "cuda"]}},
    ]
    return formats, list(MODEL_FAMILY_REGISTRY)


def get_base_quant_catalog() -> dict[str, Any]:
    formats, families = _catalog_data()
    return {
        "formats": formats,
        "families": [{"id": fid, "label": MODEL_FAMILY_REGISTRY[fid].display_name} for fid in families],
        "cpu_info": {"logical_cores": max(1, os.cpu_count() or 1)},
    }


def apply_cpu_thread_config(threads: int | None = None, interop_threads: int | None = None) -> None:
    """Apply PyTorch CPU intra-op and inter-op thread settings when specified."""
    import torch

    for label, value, setter in (
        ("threads", threads, torch.set_num_threads),
        ("interop_threads", interop_threads, torch.set_num_interop_threads),
    ):
        if value is None:
            continue
        if type(value) is not int or value <= 0:
            raise ValueError(f"{label} must be positive")
        try:
            setter(value)
        except RuntimeError:
            if label == "threads":
                raise


def _device_valid(value: Any) -> bool:
    if value in ("cpu", "cuda"):
        return True
    if isinstance(value, str) and value.startswith("cuda:"):
        index = value[5:]
        return index.isascii() and index.isdecimal()
    return False


def validate_base_quant_request(*, fmt: str, action: str, family: str, source: str | None, output: str | None, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if fmt not in BASE_QUANT_FORMATS:
        raise ValueError(f"Unknown base quant format: {fmt!r}")
    if action not in BASE_QUANT_ACTIONS:
        raise ValueError(f"Unknown base quant action: {action!r}")
    catalog = get_base_quant_catalog()
    format_spec = next(item for item in catalog["formats"] if item["id"] == fmt)
    if family not in format_spec["supported_families"]:
        raise ValueError(f"Unsupported family {family!r} for {fmt}")
    if action in ("plan", "convert") and not source:
        raise ValueError(f"source is required for {action}")
    if action in ("verify", "convert") and not output:
        raise ValueError(f"output is required for {action}")
    if action == "plan" and output is not None and not output:
        raise ValueError("output must be non-empty when provided")
    allowed_params = (
        {"bits", "L", "seq_len", "seed", "threads", "interop_threads", "encoder_mode", "scale_refit_iters", "hessian_damp", "hessian_dir", "cache_dir", "score_quant_format", "alpha_attn", "aqlora_scope", "aqlora_metric", "aqlora_budget_mode", "keep_bf16_ratio", "score_device", "quantize_device"}
        if fmt == "qtip_1mad" else
        {"policy", "threads", "interop_threads", "keep_bf16_ratio", "aqlora_scope", "aqlora_metric", "aqlora_budget_mode", "score_device", "quantize_device"}
    )
    unknown_params = set(params or ()) - allowed_params
    if unknown_params:
        raise ValueError(f"Unsupported parameters for {fmt}: {sorted(unknown_params)}")
    values = dict(format_spec["defaults"])
    values.update(params or {})
    if fmt == "qtip_1mad":
        bits = values.get("bits", 4)
        if type(bits) is not int or bits not in (2, 3, 4):
            raise ValueError("bits must be one of 2, 3, 4")
        level = values.get("L")
        if level is None or (params is not None and "L" not in params):
            level = 10 if bits == 4 else 8
        if type(level) is not int or not bits <= level <= 12:
            raise ValueError("L must satisfy bits <= L <= 12")
        values["L"] = level
        if type(values.get("seq_len")) is not int or values["seq_len"] < 1:
            raise ValueError("seq_len must be >= 1")
        if type(values.get("seed")) is not int:
            raise ValueError("seed must be an integer")
        if values.get("encoder_mode") not in QTIP_ENCODER_MODES:
            raise ValueError("invalid encoder_mode")
        for key, predicate, message in (("keep_bf16_ratio", lambda v: 0 <= v < 1, "keep_bf16_ratio must be in [0, 1)"), ("alpha_attn", lambda v: v > 0, "alpha_attn must be positive"), ("hessian_damp", lambda v: v > 0, "hessian_damp must be positive")):
            value = values.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not predicate(value):
                raise ValueError(message)
        if type(values.get("scale_refit_iters")) is not int or values["scale_refit_iters"] < 1:
            raise ValueError("scale_refit_iters must be >= 1")
        if values.get("aqlora_scope") not in AQLORA_SCOPES or values.get("aqlora_metric") not in AQLORA_METRICS or values.get("aqlora_budget_mode") not in AQLORA_BUDGET_MODES:
            raise ValueError("invalid QTIP AQLoRA option")
        if values.get("score_quant_format") not in ("nf4", "higgs_2d4b"):
            raise ValueError("invalid score_quant_format")
        for key in ("score_device", "quantize_device"):
            if not _device_valid(values.get(key)):
                raise ValueError(f"invalid {key}")
        if action == "convert" and values["encoder_mode"] in ("diag_h", "block_ldlq") and not values.get("hessian_dir"):
            raise ValueError("hessian_dir is required for this encoder_mode")
    else:
        topology = MODEL_FAMILY_REGISTRY[family].topology
        if values.get("policy") not in format_spec["options"]["policies"]:
            raise ValueError("invalid mixed_nf4 policy")
        if values["policy"] == "all-linear" and not topology.supports_all_linear_nf4:
            raise ValueError("all-linear is unsupported for this family")
        from library.quantization.aqlora import validate_aqlora_params
        if values["policy"] == "aqlora":
            scope = values.get("aqlora_scope") or topology.aqlora_default_scope
            validate_aqlora_params(family=family, scope=scope, metric=values.get("aqlora_metric"), budget_mode=values.get("aqlora_budget_mode"), keep_bf16_ratio=values.get("keep_bf16_ratio"))
            values["aqlora_scope"] = scope
        else:
            validate_aqlora_params(family=family, scope=topology.aqlora_default_scope, metric=values.get("aqlora_metric"), budget_mode=values.get("aqlora_budget_mode"), keep_bf16_ratio=values.get("keep_bf16_ratio"))
        for key in ("score_device", "quantize_device"):
            if not _device_valid(values.get(key)):
                raise ValueError(f"invalid {key}")
    for key in ("threads", "interop_threads"):
        thread_value = values.get(key)
        if thread_value is not None and (type(thread_value) is not int or thread_value <= 0):
            raise ValueError(f"{key} must be positive")
    return values


def suggest_output_filename(source: str | Path, *, fmt: str, family: str, params: Mapping[str, Any] | None = None) -> str:
    values = dict(params or {})
    path = Path(source)
    stem = path.name or "model" if path.is_dir() or path.suffix != ".safetensors" else path.stem
    if fmt == "qtip_1mad":
        bits_raw = values.get("bits")
        bits = 4 if bits_raw is None else int(bits_raw)
        level_raw = values.get("L")
        level = (10 if bits == 4 else 8) if level_raw in (None, "", "auto") else int(level_raw)
        mode = values.get("encoder_mode") or "base"
        suffix = f"_{mode}" if mode != "base" else ""
        return f"{stem}_qtip_{bits}b_l{level}{suffix}.safetensors"
    if fmt == "mixed_nf4":
        policy = values.get("policy") or "main-mlp"
        keep_raw = values.get("keep_bf16_ratio")
        keep_ratio = 0.15 if keep_raw is None else float(keep_raw)
        suffix = f"_r{round(keep_ratio * 100)}" if policy == "aqlora" else ""
        return f"{stem}_nf4_{policy.replace('-', '_')}{suffix}.safetensors"
    raise ValueError(f"Unknown base quant format: {fmt!r}")


def estimate_output_bytes(source_bytes: int, *, fmt: str, params: Mapping[str, Any] | None = None) -> int:
    values = dict(params or {})
    if fmt == "qtip_1mad":
        bits_raw = values.get("bits")
        bits = 4 if bits_raw is None else int(bits_raw)
        estimate = source_bytes * (bits / 16.0 + 0.15)
    elif fmt == "mixed_nf4":
        estimate = source_bytes * 0.65
    else:
        raise ValueError(f"Unknown base quant format: {fmt!r}")
    return max(64 * 1024 * 1024, int(estimate))


def build_converter_argv(*, fmt: str, action: str, family: str, source: str | None, output: str | None, params: Mapping[str, Any] | None = None, report_json: str | None = None) -> list[str]:
    values = validate_base_quant_request(fmt=fmt, action=action, family=family, source=source, output=output, params=params)
    script = "scripts/quantization/convert_qtip_1mad.py" if fmt == "qtip_1mad" else "scripts/quantization/convert_mixed_nf4.py"
    argv = [script, "--family", family]
    if source is not None:
        argv += ["--source", source]
    if output is not None:
        argv += ["--output", output]
    if report_json:
        argv += ["--report-json", report_json]
    if action == "plan":
        argv.append("--plan-only")
    elif action == "verify":
        argv.append("--verify-only")
        return argv
    names = ("bits", "L", "seq_len", "seed", "threads", "interop_threads", "aqlora_scope", "aqlora_metric", "aqlora_budget_mode", "keep_bf16_ratio", "alpha_attn", "score_quant_format", "score_device", "quantize_device", "cache_dir", "encoder_mode", "scale_refit_iters", "hessian_damp", "hessian_dir") if fmt == "qtip_1mad" else ("threads", "interop_threads", "policy", "keep_bf16_ratio", "aqlora_scope", "aqlora_metric", "aqlora_budget_mode", "score_device", "quantize_device")
    flags = {"seq_len": "--seq-len", "interop_threads": "--interop-threads", "keep_bf16_ratio": "--keep-bf16-ratio", "alpha_attn": "--alpha-attn", "score_quant_format": "--score-quant-format", "score_device": "--score-device", "quantize_device": "--quantize-device", "cache_dir": "--cache-dir", "encoder_mode": "--encoder-mode", "scale_refit_iters": "--scale-refit-iters", "hessian_damp": "--hessian-damp", "hessian_dir": "--hessian-dir", "aqlora_scope": "--aqlora-scope", "aqlora_metric": "--aqlora-metric", "aqlora_budget_mode": "--aqlora-budget-mode"}
    for name in names:
        value = values.get(name)
        if value is None:
            continue
        flag = flags.get(name, "--" + name.replace("_", "-"))
        argv += [flag, str(value)]
    return argv


def _source_stem(source: str | Path) -> str:
    path = Path(source)
    return path.name or "model" if path.is_dir() or path.suffix != ".safetensors" else path.stem


def suggest_hessian_dirname(source: str | Path, *, family: str, mode: str) -> str:
    if mode not in ("diag_h", "block_ldlq"):
        raise ValueError(f"Unsupported Hessian mode: {mode!r}")
    return f"{_source_stem(source)}_{family}_hessian_{mode}"


def estimate_hessian_bytes(source_bytes: int, *, mode: str, filtered: bool = False) -> int:
    if mode == "diag_h":
        return max(16 * 1024 * 1024, int(source_bytes * 0.002))
    if mode == "block_ldlq":
        factor = 0.25 if filtered else 2.2
        return max(512 * 1024 * 1024, int(source_bytes * factor))
    raise ValueError(f"Unsupported Hessian mode: {mode!r}")


def _validate_hessian_timesteps(raw: Any) -> str:
    text = str(raw or "0.2,0.5,0.8").strip()
    parts = [item.strip() for item in text.split(",") if item.strip()]
    try:
        values = [float(item) for item in parts]
    except ValueError as exc:
        raise ValueError("timesteps must be comma-separated floats") from exc
    if not values or any(not 0.0 < val < 1.0 for val in values):
        raise ValueError("all timesteps must be strictly between 0 and 1")
    return ",".join(parts)


def build_hessian_collector_argv(
    *,
    family: str,
    source: str,
    output_dir: str,
    params: Mapping[str, Any] | None = None,
) -> list[str]:
    if family not in QTIP_RUNTIME_FAMILIES:
        raise ValueError(f"Unsupported QTIP runtime family: {family!r}")
    if not source or not output_dir:
        raise ValueError("source and output_dir are required")
    values = dict(params or {})
    mode = str(values.get("mode") or "diag_h")
    if mode not in ("diag_h", "block_ldlq"):
        raise ValueError("mode must be 'diag_h' or 'block_ldlq'")
    synthetic = bool(values.get("synthetic", False))
    cache_dir = str(values.get("cache_dir") or "").strip() or None
    if not synthetic and not cache_dir:
        raise ValueError("cache_dir is required unless synthetic is enabled")
    num_samples = values.get("num_samples", 12)
    if type(num_samples) is not int or num_samples < 1:
        raise ValueError("num_samples must be a positive integer")
    timesteps = _validate_hessian_timesteps(values.get("timesteps", "0.2,0.5,0.8"))
    scope = str(values.get("aqlora_scope") or "main-blocks")
    if scope not in AQLORA_SCOPES:
        raise ValueError(f"Unsupported aqlora_scope: {scope!r}")
    bits = values.get("bits", 4)
    if type(bits) is not int or bits not in (2, 3, 4):
        raise ValueError("bits must be one of 2, 3, 4")
    level = values.get("L")
    if level is not None and (type(level) is not int or not bits <= level <= 12):
        raise ValueError("L must satisfy bits <= L <= 12")
    seq_len = values.get("seq_len", 256)
    seed = values.get("seed", 0)
    max_per_pass = values.get("max_modules_per_pass", 0)
    if type(seq_len) is not int or seq_len < 1 or type(seed) is not int or type(max_per_pass) is not int or max_per_pass < 0:
        raise ValueError("invalid seq_len, seed, or max_modules_per_pass")
    device = str(values.get("device") or "cpu")
    acc_device = str(values.get("acc_device") or device)
    if not _device_valid(device) or not _device_valid(acc_device):
        raise ValueError("invalid device or acc_device")
    for key in ("threads", "interop_threads"):
        t_val = values.get(key)
        if t_val is not None and (type(t_val) is not int or t_val <= 0):
            raise ValueError(f"{key} must be positive")
    argv = [
        "scripts/quantization/collect_qtip_hessian.py",
        "--family", family, "--source", source, "--output-dir", output_dir,
        "--mode", mode, "--num-samples", str(num_samples), "--timesteps", timesteps,
        "--aqlora-scope", scope, "--bits", str(bits), "--seq-len", str(seq_len),
        "--seed", str(seed), "--device", device, "--acc-device", acc_device, "--dtype", "bf16",
    ]
    if level is not None:
        argv += ["--L", str(level)]
    if max_per_pass > 0:
        argv += ["--max-modules-per-pass", str(max_per_pass)]
    if synthetic:
        argv.append("--synthetic")
    if cache_dir:
        argv += ["--cache-dir", cache_dir]
    module_filter = str(values.get("module_filter") or "").strip()
    if module_filter:
        argv += ["--module-filter", module_filter]
    if values.get("threads") is not None:
        argv += ["--threads", str(values["threads"])]
    if values.get("interop_threads") is not None:
        argv += ["--interop-threads", str(values["interop_threads"])]
    if values.get("stream_blocks"):
        argv.append("--stream-blocks")
    if values.get("resume", True):
        argv.append("--resume")
    return argv
