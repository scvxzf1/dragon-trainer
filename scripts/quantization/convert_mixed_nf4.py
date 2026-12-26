"""Convert a local BF16 transformer file or MOSS Diffusers directory to canonical mixed NF4."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from library.models.family_registry import MODEL_FAMILY_REGISTRY
from scripts.quantization.convert_qtip_1mad import _resolve_diffusers_component_files, _source_sha256

SUPPORTED_FAMILIES = tuple(
    family for family, spec in MODEL_FAMILY_REGISTRY.items()
    if spec.topology.mixed_nf4_mlp_spec is not None and spec.quantization.supports_mixed_nf4_export
)


def _load_source_model(family, source, dtype):
    if family == "krea2_raw":
        from library.models.krea2_raw.weights import load_krea2_dit
        return load_krea2_dit(source, dtype=dtype, device="cpu")
    if family == "z_image":
        from library.models.z_image.weights import load_z_image_transformer
        return load_z_image_transformer(str(source), dtype=dtype, device="cpu")
    if family == "qwen_image_2_1":
        from library.models.qwen_image_2_1.weights import load_qwen_image_2_1_transformer
        return load_qwen_image_2_1_transformer(str(source), dtype=dtype, device="cpu")
    if family == "moss_image":
        from library.models.moss_image.weights import load_moss_transformer
        return load_moss_transformer(source, dtype=dtype, device="cpu")
    raise ValueError(f"Unsupported family: {family}")


def _write_report(plan, report_json):
    if report_json is not None:
        report_path = Path(report_json).expanduser()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(plan.to_report_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def _convert_anima_aqlora(source, output, *, aqlora_scope, aqlora_metric, aqlora_budget_mode, keep_bf16_ratio, score_device, quantize_device, report_json, plan_only):
    from safetensors import safe_open
    from library.quantization.aqlora import plan_aqlora_mixed_nf4
    from library.quantization.mixed_nf4 import save_mixed_nf4_state_dict
    from library.quantization.policy import AQLORA_POLICY, aqlora_state_dict_candidates
    from library.anima.mixed_nf4.conversion import validate_model_shapes, validate_source
    scope = aqlora_scope or MODEL_FAMILY_REGISTRY["anima"].topology.aqlora_default_scope
    source_digest = _source_sha256(source)
    with safe_open(str(source), framework="pt", device="cpu") as handle:
        prefix, shapes = validate_source(handle)
        validate_model_shapes(shapes)
        metadata = dict(handle.metadata() or {})
        state = {key: handle.get_tensor(key) for key in handle.keys()}
    inventory = {
        key: {"shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch.")}
        for key, tensor in state.items()
    }
    if _source_sha256(source) != source_digest:
        raise ValueError("Source changed during conversion")
    candidates = aqlora_state_dict_candidates(inventory, "anima", scope=scope, prefix=prefix)
    plan = plan_aqlora_mixed_nf4(state, candidates, family="anima", scope=scope, metric=aqlora_metric, budget_mode=aqlora_budget_mode, keep_bf16_ratio=keep_bf16_ratio, prefix=prefix, score_device=score_device)
    _write_report(plan, report_json)
    if plan_only:
        return plan.to_report_dict()
    result = save_mixed_nf4_state_dict(state, output, family="anima", source_sha256=source_digest, modules=list(plan.quantized_modules), policy=AQLORA_POLICY, prefix=prefix, metadata=metadata, quantize_device=quantize_device, aqlora_metadata=plan.to_manifest_section())
    if _source_sha256(source) != source_digest:
        raise ValueError("Source changed before publication")
    result["aqlora"] = plan.to_manifest_section()
    return result


def _convert_model_aqlora(model, source, output, *, family, aqlora_scope, aqlora_metric, aqlora_budget_mode, keep_bf16_ratio, score_device, quantize_device, report_json, plan_only):
    from library.quantization.aqlora import plan_aqlora_mixed_nf4
    from library.quantization.mixed_nf4 import save_mixed_nf4
    from library.quantization.policy import AQLORA_POLICY, aqlora_candidate_paths
    scope = aqlora_scope or MODEL_FAMILY_REGISTRY[family].topology.aqlora_default_scope
    candidates = aqlora_candidate_paths(model, family, scope=scope)
    plan = plan_aqlora_mixed_nf4(model.state_dict(), candidates, family=family, scope=scope, metric=aqlora_metric, budget_mode=aqlora_budget_mode, keep_bf16_ratio=keep_bf16_ratio, score_device=score_device)
    _write_report(plan, report_json)
    if plan_only:
        return plan.to_report_dict()
    return save_mixed_nf4(model, output, family=family, source_sha256=_source_sha256(source), policy=AQLORA_POLICY, aqlora_scope=scope, aqlora_metric=aqlora_metric, aqlora_budget_mode=aqlora_budget_mode, keep_bf16_ratio=keep_bf16_ratio, quantize_device=quantize_device, aqlora_plan=plan)


def _read_source_shapes(files):
    from safetensors import safe_open
    from library.quantization.format import inspect_mixed_nf4

    shapes = {}
    for path in files:
        if inspect_mixed_nf4(path) is not None:
            raise ValueError("Source is already mixed NF4")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if any(tag in key.lower() for key in (handle.metadata() or {}) for tag in ("nf4", "quant", "qtip")):
                raise ValueError("Source must contain ordinary BF16/FP32 tensors, without quantization")
            for key in handle.keys():
                if key in shapes:
                    raise ValueError(f"Duplicate tensor across source shards: {key}")
                tensor = handle.get_slice(key)
                if tensor.get_dtype() not in ("BF16", "F32"):
                    raise ValueError("Source must contain ordinary BF16/FP32 tensors, without quantization")
                shapes[key] = tuple(tensor.get_shape())
    return shapes


def _static_linear_shapes(raw_shapes, family):
    from library.quantization.policy import FAMILIES

    root = FAMILIES[family][0]
    prefix = ""
    if not any(key.startswith(f"{root}.") for key in raw_shapes):
        prefixes = ("model.diffusion_model.", "transformer.")
        if family == "moss_image":
            prefixes += ("net.",)
        for candidate_prefix in prefixes:
            if any(key.startswith(f"{candidate_prefix}{root}.") for key in raw_shapes):
                prefix = candidate_prefix
                break
    linear_shapes = {}
    for key, shape in raw_shapes.items():
        if prefix and not key.startswith(prefix):
            continue
        trimmed = key[len(prefix):] if prefix else key
        if not trimmed.endswith(".weight") or len(shape) != 2:
            continue
        module_path = trimmed[:-7]
        if (
            family == "qwen_image_2_1"
            and module_path.startswith("transformer_blocks.")
            and module_path.endswith(".img_mlp.gate_up")
            and shape[0] % 2 == 0
        ):
            half_rows = shape[0] // 2
            base = module_path[:-len("gate_up")]
            linear_shapes[f"{base}gate_layer"] = (half_rows, shape[1])
            linear_shapes[f"{base}proj"] = (half_rows, shape[1])
            continue
        linear_shapes[module_path] = shape
    return linear_shapes


def _static_plan(source, family, policy, report_json, raw_shapes):
    from library.models.family_registry import MODEL_FAMILY_REGISTRY
    from library.quantization.policy import FAMILIES, POLICY, policy_paths

    if family == "anima":
        from safetensors import safe_open
        from library.anima.mixed_nf4.conversion import validate_model_shapes, validate_source
        from library.anima.mixed_nf4.format import quantized_paths
        if policy != "main-mlp":
            raise ValueError("Anima static planning supports only main-mlp")
        with safe_open(str(source), framework="pt", device="cpu") as handle:
            prefix, shapes = validate_source(handle)
            validate_model_shapes(shapes)
        candidates = tuple(sorted(
            key[len(prefix):-7] for key, shape in shapes.items()
            if key.startswith(prefix) and key.endswith(".weight") and len(shape) == 2
        ))
        quantized = tuple(quantized_paths())
    else:
        linear_shapes = _static_linear_shapes(raw_shapes, family)
        candidates = tuple(sorted(linear_shapes))
        if policy == "all-linear":
            spec = MODEL_FAMILY_REGISTRY.get(family)
            if spec is None or not spec.topology.supports_all_linear_nf4:
                raise ValueError("All-linear NF4 policy is supported only for qwen_image_2_1")
            quantized = tuple(sorted(
                path for path, shape in linear_shapes.items()
                if shape[0] % 64 == 0 and shape[1] % 64 == 0
            ))
            if not quantized:
                raise ValueError(f"{family} model has no mod-64 eligible Linear modules")
        else:
            root = FAMILIES[family][0]
            indices = {
                int(parts[1])
                for path in candidates
                if path.startswith(f"{root}.")
                for parts in (path.split("."),)
                if len(parts) >= 3 and parts[1].isascii() and parts[1].isdecimal()
            }
            if not indices or indices != set(range(len(indices))):
                raise ValueError("Expected complete main block collection")
            quantized = tuple(policy_paths(family, len(indices), POLICY))
            for path in quantized:
                shape = linear_shapes.get(path)
                if shape is None:
                    raise ValueError(f"Missing policy module: {path}")
                if shape[0] % 64 or shape[1] % 64:
                    raise ValueError(f"NF4 dimensions must be divisible by 64: {path}")
    if not quantized or not set(quantized).issubset(candidates):
        raise ValueError("Mixed NF4 plan targets do not match candidate Linear modules")
    kept = tuple(path for path in candidates if path not in set(quantized))
    report = {
        "family": family,
        "policy": policy,
        "candidate_count": len(candidates),
        "quantized_count": len(quantized),
        "kept_bf16_count": len(kept),
        "quantized_modules": list(quantized),
        "kept_bf16_modules": list(kept),
        "keep_bf16_ratio": len(kept) / len(candidates) if candidates else 0.0,
    }
    _write_report_dict(report, report_json)
    return report


def _write_report_dict(report, report_json):
    if report_json is not None:
        report_path = Path(report_json).expanduser()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def convert(
    *,
    family,
    source,
    output=None,
    threads=None,
    interop_threads=None,
    policy="main-mlp",
    keep_bf16_ratio=0.15,
    aqlora_scope=None,
    aqlora_metric="rel_l2",
    aqlora_budget_mode="layer_ratio",
    score_device="cpu",
    quantize_device="cpu",
    report_json=None,
    plan_only=False,
):
    import torch
    from library.quantization.base_export import apply_cpu_thread_config
    source = Path(source).expanduser()
    output = Path(output).expanduser() if output is not None else None
    files = _validate_conversion_args(family, source, output, policy, threads, plan_only)
    raw_shapes = _read_source_shapes(files)
    apply_cpu_thread_config(threads, interop_threads)
    if plan_only and policy in ("main-mlp", "all-linear"):
        return _static_plan(source, family, policy, report_json, raw_shapes)
    if family == "anima" and policy == "main-mlp":
        from library.anima.mixed_nf4 import convert_checkpoint
        return convert_checkpoint(source, output, device="cpu", threads=threads)
    if family == "anima" and policy == "aqlora":
        return _convert_anima_aqlora(source, output, aqlora_scope=aqlora_scope, aqlora_metric=aqlora_metric, aqlora_budget_mode=aqlora_budget_mode, keep_bf16_ratio=keep_bf16_ratio, score_device=score_device, quantize_device=quantize_device, report_json=report_json, plan_only=plan_only)
    model = _load_source_model(family, source, torch.bfloat16)
    if policy == "aqlora":
        return _convert_model_aqlora(model, source, output, family=family, aqlora_scope=aqlora_scope, aqlora_metric=aqlora_metric, aqlora_budget_mode=aqlora_budget_mode, keep_bf16_ratio=keep_bf16_ratio, score_device=score_device, quantize_device=quantize_device, report_json=report_json, plan_only=plan_only)
    from library.quantization.mixed_nf4 import save_mixed_nf4
    kwargs = {
        "family": family,
        "source_sha256": _source_sha256(source),
        "quantize_device": quantize_device,
    }
    if policy == "all-linear":
        kwargs["policy"] = "all-linear-nf4-v1"
    return save_mixed_nf4(model, output, **kwargs)


def _validate_conversion_args(family, source, output, policy, threads, plan_only):
    from library.models.family_registry import MODEL_FAMILY_REGISTRY
    if family not in SUPPORTED_FAMILIES:
        raise ValueError(f"Unsupported family: {family}")
    if policy not in ("main-mlp", "all-linear", "aqlora"):
        raise ValueError("policy must be main-mlp, all-linear, or aqlora")
    topology = MODEL_FAMILY_REGISTRY[family].topology
    if policy == "all-linear" and not topology.supports_all_linear_nf4:
        if family == "anima":
            raise ValueError("Anima supports only its fixed selective MLP policy (or aqlora with scope=main-mlp)")
        raise ValueError("all-linear policy is unsupported for this family")
    if policy == "main-mlp" and topology.mixed_nf4_mlp_spec is None:
        raise ValueError("main-mlp policy is unsupported for this family")
    if plan_only and policy not in ("main-mlp", "all-linear", "aqlora"):
        raise ValueError("--plan-only requires a supported mixed NF4 policy")
    if not plan_only and output is None:
        raise ValueError("output is required unless plan_only=True")
    if output is not None and output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    if threads is not None and threads <= 0:
        raise ValueError("threads must be positive")
    if family == "moss_image" and source.is_dir():
        component, shards = _resolve_diffusers_component_files(source)
        # The shared resolver checks indexed paths, but unindexed files come from glob().
        root = component.resolve()
        for shard in shards:
            if not shard.resolve().is_relative_to(root) or not shard.is_file():
                raise ValueError(f"Missing or invalid shard file: {shard.name!r}")
        return shards
    if not source.is_file() or source.suffix != ".safetensors":
        raise ValueError("Source must be a local single BF16 .safetensors file or MOSS Diffusers directory")
    return [source]


def verify(*, family, output, source=None):
    """Verify a canonical artifact without loading a model or rewriting it."""
    from library.quantization.format import (
        inspect_mixed_nf4,
        validate_mixed_nf4_payload,
    )

    output = Path(output).expanduser()
    if not output.is_file():
        raise FileNotFoundError(f"Mixed NF4 artifact does not exist: {output}")
    if family == "anima":
        from library.anima.mixed_nf4 import verify_checkpoint

        return verify_checkpoint(output, source)
    manifest = inspect_mixed_nf4(output, family=family)
    if manifest is None:
        raise ValueError(f"Not a canonical mixed NF4 artifact for {family}: {output}")
    validate_mixed_nf4_payload(output, family=family, manifest=manifest)
    if family == "moss_image" and source is not None:
        if manifest["source_sha256"] != _source_sha256(Path(source).expanduser()):
            raise ValueError("MOSS mixed NF4 source_sha256 mismatch")
    result = {
        "output": str(output),
        "family": family,
        "policy": manifest["policy"],
        "quantized_weights": len(manifest["modules"]),
        "source_sha256": manifest["source_sha256"],
    }
    if "aqlora" in manifest:
        result["aqlora"] = manifest["aqlora"]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=SUPPORTED_FAMILIES)
    parser.add_argument("--source")
    parser.add_argument("--output")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--interop-threads", type=int)
    parser.add_argument("--policy", choices=("main-mlp", "all-linear", "aqlora"), default="main-mlp")
    parser.add_argument("--keep-bf16-ratio", type=float, default=0.15, help="BF16 retention ratio within the selected AQLoRA scope candidates")
    from library.quantization.aqlora import AQLORA_SCOPES
    parser.add_argument("--aqlora-scope", choices=AQLORA_SCOPES)
    parser.add_argument("--aqlora-metric", choices=("rel_l2", "mse", "frobenius"), default="rel_l2")
    parser.add_argument("--aqlora-budget-mode", choices=("layer_ratio", "param_ratio"), default="layer_ratio")
    parser.add_argument("--score-device", default="cpu")
    parser.add_argument("--quantize-device", default="cpu")
    parser.add_argument("--report-json")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    if args.threads is not None and args.threads <= 0:
        parser.error("--threads must be positive")
    if args.family not in SUPPORTED_FAMILIES:
        parser.error(f"unsupported mixed NF4 family: {args.family}")
    if args.verify_only:
        if not args.output:
            parser.error("--output is required with --verify-only")
        result = verify(family=args.family, output=args.output, source=args.source)
    else:
        if not args.source:
            parser.error("--source is required unless --verify-only is used")
        if not args.plan_only and not args.output:
            parser.error("--output is required unless --plan-only is used")
        result = convert(
            family=args.family,
            source=args.source,
            output=args.output,
            threads=args.threads,
            interop_threads=args.interop_threads,
            policy=args.policy,
            keep_bf16_ratio=args.keep_bf16_ratio,
            aqlora_scope=args.aqlora_scope,
            aqlora_metric=args.aqlora_metric,
            aqlora_budget_mode=args.aqlora_budget_mode,
            score_device=args.score_device,
            quantize_device=args.quantize_device,
            report_json=args.report_json,
            plan_only=args.plan_only,
        )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
