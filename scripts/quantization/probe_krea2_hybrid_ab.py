"""Run one Krea-2 hybrid quantization arm. Run bf16_oracle first in the shared run directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.env import resolve_under_home
from library.quantization import (
    AQLORA_POLICY,
    HiggsConfig,
    inspect_mixed_nf4,
    save_mixed_nf4,
    validate_mixed_nf4_payload,
)
from library.quantization.aqlora import (
    AQLORA_BUDGET_MODES,
    AQLoRAPlan,
    aqlora_allowed_scopes,
    estimate_nf4_weight_bytes,
)
from library.quantization.hybrid_codecs import dequantize_higgs, quantize_higgs
from library.quantization.hybrid_scorer import HybridQuantPlan, plan_hybrid_quantization, reconstruction_tiles
from library.quantization.policy import aqlora_candidate_paths
from scripts.quantization.convert_mixed_nf4 import _source_sha256
from scripts.quantization.probe_krea2_aqlora_ab import (
    BUCKET_SUFFIX,
    DEFAULT_DATASET_DIR,
    DEFAULT_KREA2_BF16,
    EVAL_SIGMAS,
    SEED,
    _run_training_steps,
    attach_lora,
    capture_step0_lora_grads,
    compare_grads,
    compare_predictions,
    eval_velocities,
    load_krea2_dit,
    load_real_samples,
    make_fixed_noises,
    prepare_krea2_attention,
)

FAMILY = "krea2_raw"
MIB = 1024 ** 2


@dataclass(frozen=True)
class Arm:
    quant_format: str
    alpha_attn: float | None
    blocks_to_swap: int
    memory_mode: str

    @property
    def trains(self) -> bool:
        return self.quant_format == "nf4"


ARMS = {
    "bf16_oracle": Arm("bf16", None, 20, "bf16_oracle"),
    "nf4_aqlora_alpha1": Arm("nf4", 1.0, 0, "packed_bnb_nf4"),
    "nf4_aqlora_alpha2": Arm("nf4", 2.0, 0, "packed_bnb_nf4"),
    "higgs_weff_alpha1": Arm("higgs_2d4b", 1.0, 20, "weff_bf16_simulation_not_packed_vram"),
    "higgs_weff_alpha2": Arm("higgs_2d4b", 2.0, 20, "weff_bf16_simulation_not_packed_vram"),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=tuple(ARMS))
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--source", type=Path, default=DEFAULT_KREA2_BF16)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--scope", choices=aqlora_allowed_scopes(FAMILY), default="main-blocks")
    parser.add_argument("--keep-bf16-ratio", type=float, default=0.15)
    parser.add_argument("--budget-mode", choices=AQLORA_BUDGET_MODES, default="param_ratio")
    parser.add_argument("--alpha-attn", type=float, help="Override the arm's Attention multiplier")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--lora-dim", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=8.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--attn-mode", default="torch")
    parser.add_argument("--score-device", default="cuda:0", help="Device for codec scoring, HIGGS decoding and NF4 packing")
    parser.add_argument("--higgs-hadamard-size", type=int, default=64)
    args = parser.parse_args(argv)
    arm = ARMS[args.arm]
    if args.alpha_attn is None:
        args.alpha_attn = arm.alpha_attn
    if args.alpha_attn is not None and (not math.isfinite(args.alpha_attn) or args.alpha_attn <= 0):
        parser.error("--alpha-attn must be finite and positive")
    if not 0 <= args.keep_bf16_ratio < 1:
        parser.error("--keep-bf16-ratio must be in [0, 1)")
    if arm.trains and not 0 <= args.warmup_steps < args.steps:
        parser.error("NF4 arms require 0 <= --warmup-steps < --steps")
    if args.lora_dim < 1 or any(not math.isfinite(value) or value <= 0 for value in (args.lora_alpha, args.lr)):
        parser.error("--lora-dim, --lora-alpha and --lr must be positive")
    try:
        HiggsConfig(block_size=args.higgs_hadamard_size)
        score_device = torch.device(args.score_device)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    if score_device.type not in ("cpu", "cuda"):
        parser.error("--score-device must identify a CPU or CUDA device")
    return args


def score_model(model: torch.nn.Module, args: argparse.Namespace) -> HybridQuantPlan:
    arm = ARMS[args.arm]
    weights = {
        f"{path}.weight": module.weight
        for path, module in model.named_modules()
        if path and type(module) is torch.nn.Linear
    }
    candidates = aqlora_candidate_paths(model, FAMILY, scope=args.scope) if arm.trains else None
    config = HiggsConfig(args.higgs_hadamard_size) if arm.quant_format == "higgs_2d4b" else None
    return plan_hybrid_quantization(
        weights, family=FAMILY, quant_format=arm.quant_format, scope=args.scope,
        budget_mode=args.budget_mode, keep_bf16_ratio=args.keep_bf16_ratio,
        alpha_attn=args.alpha_attn, higgs_config=config, score_device=args.score_device,
        candidate_modules=candidates,
    )


@torch.no_grad()
def apply_higgs_weff(model: torch.nn.Module, plan: HybridQuantPlan, score_device: str = "cpu") -> None:
    """Install the HIGGS roundtrip in BF16 Linear weights before LoRA or block swap."""
    if plan.quant_format != "higgs_2d4b" or plan.higgs_config is None:
        raise ValueError("Expected a HIGGS plan with its codec configuration")
    for name in plan.quantized_modules:
        linear = model.get_submodule(name)
        if type(linear) is not torch.nn.Linear:
            raise ValueError(f"Expected an ordinary Linear for {name}")
        weight = linear.weight
        if weight.device.type != "cpu" or weight.dtype != torch.bfloat16 or tuple(weight.shape) != plan.module_shapes[name]:
            raise ValueError(f"Expected a CPU BF16 weight matching the plan for {name}")
        tile_elems = 4_194_304 if torch.device(score_device).type == "cuda" else 262_144
        for tile in reconstruction_tiles(weight, plan.higgs_config, tile_elems=tile_elems):
            encoded = quantize_higgs(tile.to(score_device), plan.higgs_config)
            restored = dequantize_higgs(encoded).to(dtype=weight.dtype)
            if not torch.isfinite(restored).all():
                raise ValueError(f"HIGGS decode produced nonfinite BF16 weights for {name}")
            tile.copy_(restored)


def _nf4_bundle_plan(plan: HybridQuantPlan) -> AQLoRAPlan:
    kept = tuple(sorted(set(plan.kept_bf16_modules).intersection(plan.candidate_modules)))
    return AQLoRAPlan(
        family=plan.family, scope=plan.scope, metric=plan.metric, budget_mode=plan.budget_mode,
        keep_bf16_ratio=plan.keep_bf16_ratio, candidate_modules=plan.candidate_modules,
        kept_bf16_modules=kept, quantized_modules=plan.quantized_modules, layer_scores=(),
        estimated_bf16_bytes=2 * sum(math.prod(plan.module_shapes[name]) for name in kept),
        estimated_nf4_bytes=sum(estimate_nf4_weight_bytes(*plan.module_shapes[name]) for name in plan.quantized_modules),
        candidate_bf16_bytes=2 * sum(math.prod(plan.module_shapes[name]) for name in plan.candidate_modules),
    )


def prepare_nf4_bundle(model, plan: HybridQuantPlan, args: argparse.Namespace, source_sha256: str) -> tuple[Path, dict]:
    import bitsandbytes

    bundle_plan = _nf4_bundle_plan(plan)
    section = bundle_plan.to_manifest_section()
    score_device = torch.device(args.score_device)
    packing_backend = {"torch_version": str(torch.__version__), "device_type": score_device.type}
    if score_device.type == "cuda":
        props = torch.cuda.get_device_properties(score_device)
        packing_backend.update(cuda_build=torch.version.cuda, gpu_uuid=str(props.uuid))
    expected = {
        "source_sha256": source_sha256, "bitsandbytes_version": bitsandbytes.__version__,
        "policy": AQLORA_POLICY, "aqlora": section, "modules": list(plan.quantized_modules),
    }
    cache_identity = {
        **expected, "packing_backend": packing_backend,
    }
    cache_key = hashlib.sha256(json.dumps(cache_identity, sort_keys=True).encode()).hexdigest()
    cache_dir = args.run_dir / "mixed_nf4" / args.arm
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{cache_key}.safetensors"
    cache_hit = path.is_file()
    if not cache_hit:
        try:
            save_mixed_nf4(
                model, path, family=FAMILY, source_sha256=source_sha256, policy=AQLORA_POLICY,
                aqlora_scope=plan.scope, aqlora_metric=plan.metric, aqlora_budget_mode=plan.budget_mode,
                keep_bf16_ratio=plan.keep_bf16_ratio, quantize_device=args.score_device, aqlora_plan=bundle_plan,
            )
        except FileExistsError:
            cache_hit = True
    manifest = inspect_mixed_nf4(path, family=FAMILY)
    if manifest is None or any(manifest[key] != value for key, value in expected.items()):
        raise ValueError(f"Mixed-NF4 checkpoint does not match this source and plan: {path}")
    validate_mixed_nf4_payload(path, family=FAMILY, manifest=manifest)
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        state_metadata_bytes = sum(
            handle.get_slice(f"{name}.weight.quant_state.bitsandbytes__nf4").get_shape()[0]
            for name in plan.quantized_modules
        )
    payload_bytes = (
        bundle_plan.estimated_nf4_bytes + state_metadata_bytes
        + 2 * sum(math.prod(plan.module_shapes[name]) for name in plan.kept_bf16_modules)
    )
    return path, {
        "policy": AQLORA_POLICY,
        "runtime_codec": "bitsandbytes_nf4_double_quant",
        "bitsandbytes_version": bitsandbytes.__version__, "packing_backend": packing_backend,
        "artifact": str(path), "artifact_bytes": path.stat().st_size, "cache_hit": cache_hit,
        "linear_payload_bytes": payload_bytes,
        "effective_bpw": 8 * payload_bytes / sum(math.prod(shape) for shape in plan.module_shapes.values()),
    }


def _plan_report(plan: HybridQuantPlan) -> dict:
    report = plan.to_report_dict()
    attention = {score.module for score in plan.layer_scores if score.is_attention}
    retained_attention = attention.intersection(plan.kept_bf16_modules)
    attention_params = sum(math.prod(plan.module_shapes[name]) for name in attention)
    return {
        **report,
        "ranking_codec": "reference_nf4_fp32_absmax" if plan.quant_format == "nf4" else "reference_higgs_before_bf16_cast",
        "candidate_modules": list(plan.candidate_modules),
        "kept_outside_candidate_pool_count": len(set(plan.kept_bf16_modules) - set(plan.candidate_modules)),
        "candidate_attention_count": len(attention),
        "kept_candidate_attention_count": len(retained_attention),
        "candidate_attention_retained_fraction": len(retained_attention) / len(attention) if attention else None,
        "candidate_attention_params_retained_fraction": (
            sum(math.prod(plan.module_shapes[name]) for name in retained_attention) / attention_params
            if attention_params else None
        ),
    }


def _prepare_model(args, source_sha256: str, device: torch.device):
    arm = ARMS[args.arm]
    model = load_krea2_dit(args.source, device="cpu", dtype=torch.bfloat16, eval=False)
    result = {"plan": {"policy": "bf16_oracle", "quant_format": "bf16", "effective_bpw": 16.0}}
    if arm.quant_format != "bf16":
        started = time.perf_counter()
        plan = score_model(model, args)
        result["plan"] = _plan_report(plan)
        result["scoring_s"] = time.perf_counter() - started
        started = time.perf_counter()
        if arm.trains:
            path, result["packed_nf4"] = prepare_nf4_bundle(model, plan, args, source_sha256)
            del model
            torch.cuda.empty_cache()
            model = load_krea2_dit(path, device=device, dtype=torch.bfloat16, eval=False)
        else:
            apply_higgs_weff(model, plan, args.score_device)
            torch.cuda.empty_cache()
            result["estimated_packed_bytes"] = plan.estimated_bytes
            result["estimated_packed_effective_bpw"] = plan.effective_bpw
        result["weight_preparation_s"] = time.perf_counter() - started
    prepare_krea2_attention(model, args.attn_mode, dtype=torch.bfloat16, compile_enabled=False, device=device)
    model.requires_grad_(False)
    network = attach_lora(model, lora_dim=args.lora_dim, lora_alpha=args.lora_alpha)
    if arm.blocks_to_swap:
        model.enable_block_swap(arm.blocks_to_swap, device)
        model.move_to_device_except_swap_blocks(device)
    network = network.to(device=device, dtype=torch.bfloat16)
    if arm.blocks_to_swap:
        model.switch_block_swap_for_training()
    model.enable_gradient_checkpointing()
    return model, network, result


def _sample_sha256(sample: dict) -> str:
    digest = hashlib.sha256()
    for key in ("latents_5d", "hiddens", "mask"):
        value = sample[key].contiguous()
        digest.update(f"{key}:{value.dtype}:{tuple(value.shape)}\n".encode())
        digest.update(memoryview(value.view(torch.uint8).numpy()))
    return digest.hexdigest()


def _comparison_config(args, train_samples, val_samples, source_sha256: str) -> dict:
    return {
        "source_sha256": source_sha256, "seed": SEED, "eval_sigmas": list(EVAL_SIGMAS), "step0_grad_sigma": 0.50,
        "bucket_suffix": BUCKET_SUFFIX, "train_stems": [sample["stem"] for sample in train_samples],
        "val_stems": [sample["stem"] for sample in val_samples],
        "sample_sha256": [_sample_sha256(sample) for sample in train_samples + val_samples],
        "lora_dim": args.lora_dim, "lora_alpha": args.lora_alpha, "attn_mode": args.attn_mode,
        "gradient_checkpointing": "full", "torch_compile": False,
    }


def _eval_once(model, network, train_samples, val_samples, device: torch.device) -> tuple[dict, dict]:
    train_noises = make_fixed_noises(train_samples, SEED + 1)
    val_noises = make_fixed_noises(val_samples, SEED + 2)
    evaluated = eval_velocities(model, train_samples + val_samples, train_noises + val_noises, device)
    val_mses = evaluated["mses"][-len(val_samples) * len(EVAL_SIGMAS):]
    step0_grads = capture_step0_lora_grads(model, network, train_samples[0], train_noises[0], device)
    if not step0_grads or any(not torch.isfinite(grad).all() for grad in step0_grads.values()):
        raise ValueError("Missing or nonfinite step-0 LoRA gradients")
    metrics = {
        "all_pre_mse": evaluated["mean_mse"], "all_pre_mses": evaluated["mses"], "val_pre_mses": val_mses,
        "val_pre_mse": statistics.mean(val_mses), "step0_grad_tensors": len(step0_grads),
    }
    snapshot = {"all_preds": evaluated["preds"], "val_pre_mse": metrics["val_pre_mse"], "step0_grads": step0_grads}
    return metrics, snapshot


def _training_report(model, network, args, train_samples, val_samples, device, gpu_uuid, val_pre_mse) -> dict:
    train_noises = make_fixed_noises(train_samples, SEED + 1)
    val_noises = make_fixed_noises(val_samples, SEED + 2)
    losses, times, telemetry, before_mib, peak_alloc_mib, peak_reserved_mib = _run_training_steps(
        model, network, args, train_samples, train_noises, device, telemetry_gpu_id=gpu_uuid,
    )
    post = eval_velocities(model, val_samples, val_noises, device)
    steady = times[args.warmup_steps:]
    return {
        "memory": {
            "allocated_before_train_mib": before_mib, "peak_allocated_mib": peak_alloc_mib,
            "peak_reserved_mib": peak_reserved_mib,
        },
        "telemetry_under_load": telemetry,
        "timing": {
            "steady_window": [args.warmup_steps, args.steps - 1],
            "steady_step_mean_s": statistics.mean(steady), "steady_step_median_s": statistics.median(steady),
            "steady_step_stdev_s": statistics.stdev(steady) if len(steady) > 1 else 0.0, "all_step_times_s": times,
        },
        "training": {
            "first5_loss_mean": statistics.mean(losses[:5]), "last5_loss_mean": statistics.mean(losses[-5:]),
            "losses": losses, "val_pre_mse": val_pre_mse, "val_post_mse": post["mean_mse"],
            "val_post_mses": post["mses"], "val_mse_delta": post["mean_mse"] - val_pre_mse,
        },
    }


def _write_result(args, result: dict, oracle: dict | None = None) -> None:
    report = json.dumps(result, indent=2, allow_nan=False)
    with TemporaryDirectory(dir=args.run_dir, prefix=f".{args.arm}-") as temporary:
        staging = Path(temporary)
        filename = f"{args.arm}.json"
        (staging / filename).write_text(report + "\n", encoding="utf-8")
        if oracle is not None:
            torch.save(oracle, staging / "oracle_ref.pt")
            (staging / "oracle_ref.pt").replace(args.run_dir / "oracle_ref.pt")
        (staging / filename).replace(args.run_dir / filename)
    print(report, flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from library.models.krea2_raw.quantize import inspect_nf4_checkpoint

    args.source = resolve_under_home(args.source).resolve()
    args.run_dir = args.run_dir.expanduser().resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if inspect_mixed_nf4(args.source, family=FAMILY) is not None or inspect_nf4_checkpoint(args.source).is_nf4:
        raise ValueError("--source must be the original BF16 checkpoint")
    arm = ARMS[args.arm]
    oracle_path = args.run_dir / "oracle_ref.pt"
    oracle = torch.load(oracle_path, map_location="cpu", weights_only=True) if arm.quant_format != "bf16" else None
    train_samples, val_samples = load_real_samples(args.dataset_dir.expanduser(), n_train=4, n_val=2)
    source_sha256 = _source_sha256(args.source)
    comparison = _comparison_config(args, train_samples, val_samples, source_sha256)
    if oracle is not None and oracle.get("comparison") != comparison:
        raise ValueError("Oracle source or comparison settings differ. Run bf16_oracle with matching inputs.")
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    model, network, prepared = _prepare_model(args, source_sha256, device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    metrics, snapshot = _eval_once(model, network, train_samples, val_samples, device)
    gpu = torch.cuda.get_device_properties(device)
    gpu_uuid = f"GPU-{str(gpu.uuid).removeprefix('GPU-')}"
    result = {
        "arm": args.arm, "memory_mode": arm.memory_mode, "source": str(args.source),
        "dataset_dir": str(args.dataset_dir.expanduser().resolve()),
        "gpu": {"name": gpu.name, "uuid": gpu_uuid, "total_memory_mib": gpu.total_memory / MIB},
        "config": {
            **comparison, "blocks_to_swap": arm.blocks_to_swap, "precision": "bf16",
            "alpha_attn": args.alpha_attn, "score_device": args.score_device,
            "higgs_hadamard_size": args.higgs_hadamard_size, "steps": args.steps if arm.trains else 0,
            "warmup_steps": args.warmup_steps if arm.trains else 0, "lr": args.lr if arm.trains else None,
        },
        "pre_eval_memory": {
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / MIB,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB,
        },
        **metrics, **prepared,
    }
    if oracle is not None:
        if len(snapshot["all_preds"]) != len(oracle["all_preds"]) or snapshot["step0_grads"].keys() != oracle["step0_grads"].keys():
            raise ValueError("Prediction count or LoRA gradient inventory differs from the oracle")
        result["forward_drift_vs_bf16_oracle"] = compare_predictions(snapshot["all_preds"], oracle["all_preds"])
        result["step0_lora_grad_vs_bf16_oracle"] = compare_grads(snapshot["step0_grads"], oracle["step0_grads"])
    if arm.trains:
        result.update(_training_report(
            model, network, args, train_samples, val_samples, device, gpu_uuid, metrics["val_pre_mse"],
        ))
    reference = {**snapshot, "comparison": comparison} if oracle is None else None
    _write_result(args, result, reference)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
