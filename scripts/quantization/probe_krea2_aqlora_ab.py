"""Controlled GA102 A/B benchmark for AQLoRA mixed-NF4 on real Krea-2 13B weights.

Each arm runs in its own clean process to isolate CUDA memory, peak VRAM, and
steady-state step timing.  Compares:
  - bf16_oracle:      exact BF16 reference (block-swapped on 20 GiB GPU)
  - full_nf4:         all 263 mod-64 Linears quantized NF4 (rho=0.0)
  - aqlora_rel_l2:    aqlora-nf4-v1 (metric=rel_l2, budget_mode=param_ratio/layer_ratio)
  - aqlora_frobenius: aqlora-nf4-v1 (metric=frobenius)
  - matched_random:   matched-budget random BF16 control (AQLoRA paper ablation)
  - main_mlp_nf4:     existing static Dragon Trainer main-mlp-nf4-v1 policy

Follows .agents/skills/gpu-experiment/references/comparison-rules.md:
all unit-bearing JSON fields include explicit suffixes (_mib, _gib, _s, _ms).
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import gc
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from library.models.krea2_raw.attention_backend import prepare_krea2_attention
from library.models.krea2_raw.family import Krea2TextEmbedding, forward_for_loss
from library.models.krea2_raw.lora_targets import krea2_target_kwargs
from library.models.krea2_raw.weights import load_krea2_dit
from library.quantization import (
    AQLORA_POLICY,
    POLICY as MAIN_MLP_POLICY,
    inspect_mixed_nf4,
    save_mixed_nf4,
    validate_mixed_nf4_payload,
)
from library.quantization.aqlora import (
    AQLoRAPlan,
    LayerErrorScore,
    plan_aqlora_mixed_nf4,
    score_nf4_reconstruction_errors,
    select_aqlora_partition,
)
from library.quantization.policy import aqlora_candidate_paths
from networks.lora_anima.config import LoRANetworkCfg
from networks.lora_anima.network import LoRANetwork
from networks.lora_modules.lora import LoRAModule

DEFAULT_KREA2_BF16 = ROOT / "models" / "diffusion_models" / "krea2_raw_bf16.safetensors"
DEFAULT_DATASET_DIR = ROOT / "post_image_dataset" / "lora"
EVAL_SIGMAS = (0.15, 0.35, 0.65, 0.85)
BUCKET_SUFFIX = "_0896x1200_anima.npz"
SEED = 20261207


def query_gpu_telemetry(gpu_id: str = "0") -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_id}",
                "--query-gpu=name,uuid,pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,"
                "pcie.link.width.current,pcie.link.width.max,temperature.gpu,clocks.sm,"
                "power.draw,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "uuid": parts[1],
            "pci_bus_id": parts[2],
            "pcie_gen_current": parts[3],
            "pcie_gen_max": parts[4],
            "pcie_width_current": parts[5],
            "pcie_width_max": parts[6],
            "temp_c": float(parts[7]),
            "sm_clock_mhz": float(parts[8]),
            "power_draw_w": float(parts[9]),
            "vram_used_mib": float(parts[10]),
            "vram_total_mib": float(parts[11]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def load_real_samples(dataset_dir: Path, n_train: int = 4, n_val: int = 2) -> tuple[list[dict], list[dict]]:
    """Load real 896x1200 (150x112 latent, 4200 tokens) cached Krea-2 pairs."""
    pairs = []
    for npz in sorted(dataset_dir.glob(f"*{BUCKET_SUFFIX}")):
        stem = npz.name.removesuffix(BUCKET_SUFFIX)
        te = dataset_dir / f"{stem}_krea2_te.safetensors"
        if not te.is_file():
            continue
        z = np.load(npz)
        lat_key = next(k for k in z.files if k.startswith("latents_"))
        lat = torch.from_numpy(z[lat_key]).to(torch.bfloat16)  # (16, 150, 112)
        te_data = load_file(str(te), device="cpu")
        pairs.append(
            {
                "stem": stem,
                "latents_5d": lat.unsqueeze(0).unsqueeze(2).contiguous(),  # (1, 16, 1, 150, 112)
                "hiddens": te_data["hiddens"].unsqueeze(0).to(torch.bfloat16).contiguous(),
                "mask": te_data["mask"].unsqueeze(0).contiguous(),
            }
        )
        if len(pairs) >= n_train + n_val:
            break
    if len(pairs) < n_train + n_val:
        raise RuntimeError(f"Found only {len(pairs)} matched {BUCKET_SUFFIX} samples in {dataset_dir}")
    return pairs[:n_train], pairs[n_train : n_train + n_val]


def make_fixed_noises(samples: list[dict], seed: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return [
        torch.randn(s["latents_5d"].shape, generator=gen, dtype=torch.bfloat16)
        for s in samples
    ]


def attach_lora(dit, *, lora_dim: int = 16, lora_alpha: float = 8.0) -> LoRANetwork:
    torch.manual_seed(SEED)
    kwargs = {
        **krea2_target_kwargs(),
        "model_family": "krea2_raw",
        "lora_dim": lora_dim,
        "alpha": lora_alpha,
    }
    cfg = LoRANetworkCfg.from_kwargs(
        kwargs,
        network_dim=lora_dim,
        network_alpha=lora_alpha,
        neuron_dropout=None,
        module_class=LoRAModule,
    )
    net = LoRANetwork(text_encoders=[], unet=dit, cfg=cfg, multiplier=1.0)
    net.apply_to(text_encoders=[], unet=dit, apply_text_encoder=False, apply_unet=True)
    return net


def eval_velocities(dit, samples: list[dict], noises: list[torch.Tensor], device: torch.device) -> dict:
    """Evaluate frozen/trained DiT velocity across samples x EVAL_SIGMAS."""
    preds = []
    mses = []
    for sample, noise in zip(samples, noises):
        lat = sample["latents_5d"].to(device)
        ns = noise.to(device)
        target = ns - lat
        text_emb = Krea2TextEmbedding(sample["hiddens"].to(device), sample["mask"].to(device))
        for sigma_val in EVAL_SIGMAS:
            sigma = torch.full((1,), sigma_val, device=device, dtype=torch.bfloat16)
            x_t = (1.0 - sigma) * lat + sigma * ns
            if (getattr(dit, "blocks_to_swap", 0) or 0) > 0:
                dit.prepare_block_swap_before_forward()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                vel = forward_for_loss(dit, x_t, text_emb, sigma)
            mse = float(torch.nn.functional.mse_loss(vel.float(), target.float()).item())
            mses.append(mse)
            preds.append(vel.detach().to("cpu", dtype=torch.bfloat16))
    return {"preds": preds, "mean_mse": float(statistics.mean(mses)), "mses": mses}


def capture_step0_lora_grads(dit, network, sample: dict, noise: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
    """Capture step-0 LoRA lora_up gradients (zero-init B => pure frozen-base forward & dX)."""
    network.zero_grad(set_to_none=True)
    lat = sample["latents_5d"].to(device)
    ns = noise.to(device)
    target = ns - lat
    text_emb = Krea2TextEmbedding(sample["hiddens"].to(device), sample["mask"].to(device))
    sigma = torch.full((1,), 0.50, device=device, dtype=torch.bfloat16)
    x_t = (1.0 - sigma) * lat + sigma * ns
    if (getattr(dit, "blocks_to_swap", 0) or 0) > 0:
        dit.prepare_block_swap_before_forward()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        vel = forward_for_loss(dit, x_t, text_emb, sigma)
        loss = torch.nn.functional.mse_loss(vel, target)
    loss.backward()
    grads = {}
    for name, param in network.named_parameters():
        if param.grad is not None and "lora_up" in name:
            grads[name] = param.grad.detach().to("cpu", dtype=torch.float32)
    network.zero_grad(set_to_none=True)
    return grads


def compare_predictions(preds: list[torch.Tensor], ref_preds: list[torch.Tensor]) -> dict:
    rel_l2s, cosines, max_abs_list = [], [], []
    per_sigma: dict[str, list[float]] = {str(s): [] for s in EVAL_SIGMAS}
    for idx, (p, r) in enumerate(zip(preds, ref_preds)):
        pf, rf = p.float(), r.float()
        diff = pf - rf
        rl2 = float(torch.linalg.vector_norm(diff).item() / max(torch.linalg.vector_norm(rf).item(), 1e-12))
        cos = float(torch.nn.functional.cosine_similarity(pf.flatten(), rf.flatten(), dim=0).item())
        ma = float(diff.abs().max().item())
        rel_l2s.append(rl2)
        cosines.append(cos)
        max_abs_list.append(ma)
        sigma_key = str(EVAL_SIGMAS[idx % len(EVAL_SIGMAS)])
        per_sigma[sigma_key].append(rl2)
    return {
        "mean_rel_l2": float(statistics.mean(rel_l2s)),
        "max_rel_l2": float(max(rel_l2s)),
        "mean_cosine": float(statistics.mean(cosines)),
        "min_cosine": float(min(cosines)),
        "max_abs": float(max(max_abs_list)),
        "per_sigma_mean_rel_l2": {k: float(statistics.mean(v)) for k, v in per_sigma.items()},
    }


def compare_grads(grads: dict[str, torch.Tensor], ref_grads: dict[str, torch.Tensor]) -> dict:
    layer_cos, layer_rel = [], []
    all_g, all_r = [], []
    for name in sorted(ref_grads):
        if name not in grads:
            continue
        g, r = grads[name].flatten(), ref_grads[name].flatten()
        rn = float(torch.linalg.vector_norm(r).item())
        if rn == 0.0:
            continue
        layer_cos.append(float(torch.nn.functional.cosine_similarity(g, r, dim=0).item()))
        layer_rel.append(float(torch.linalg.vector_norm(g - r).item() / rn))
        all_g.append(g)
        all_r.append(r)
    cat_g = torch.cat(all_g)
    cat_r = torch.cat(all_r)
    return {
        "compared_tensors": len(layer_cos),
        "global_cosine": float(torch.nn.functional.cosine_similarity(cat_g, cat_r, dim=0).item()),
        "global_rel_l2": float(torch.linalg.vector_norm(cat_g - cat_r).item() / max(torch.linalg.vector_norm(cat_r).item(), 1e-12)),
        "mean_layer_cosine": float(statistics.mean(layer_cos)),
        "min_layer_cosine": float(min(layer_cos)),
        "median_layer_rel_l2": float(statistics.median(layer_rel)),
    }


def build_matched_random_plan(
    scores: list[LayerErrorScore],
    *,
    budget_mode: str,
    keep_bf16_ratio: float,
    seed: int = SEED,
) -> AQLoRAPlan:
    rng = random.Random(seed)
    shuffled = list(scores)
    rng.shuffle(shuffled)
    # The planner sorts by its requested metric field, so encode random rank in rel_l2 too.
    n = len(shuffled)
    synthetic = [
        LayerErrorScore(
            module=item.module,
            shape=item.shape,
            numel=item.numel,
            bf16_bytes=item.bf16_bytes,
            nf4_est_bytes=item.nf4_est_bytes,
            rel_l2=float(n - idx),
            mse=item.mse,
            frobenius=item.frobenius,
            max_abs=item.max_abs,
            score=float(n - idx),
        )
        for idx, item in enumerate(shuffled)
    ]
    return select_aqlora_partition(
        synthetic,
        family="krea2_raw",
        scope="all-linear",
        metric="rel_l2",
        budget_mode=budget_mode,
        keep_bf16_ratio=keep_bf16_ratio,
    )


def _load_precomputed_scores(scores_json: str) -> list[LayerErrorScore] | None:
    if not scores_json or not Path(scores_json).is_file():
        return None
    raw_scores = json.loads(Path(scores_json).read_text(encoding="utf-8"))["layer_scores"]
    return [
        LayerErrorScore(
            module=s["module"], shape=tuple(map(int, s["shape"])),
            numel=int(s["numel"]), bf16_bytes=int(s["bf16_bytes"]),
            nf4_est_bytes=int(s["nf4_est_bytes"]), rel_l2=float(s["rel_l2"]),
            mse=float(s["mse"]), frobenius=float(s["frobenius"]),
            max_abs=float(s["max_abs"]), score=float(s["rel_l2"]),
        )
        for s in raw_scores
    ]


def _scores_for_metric(src_model, candidates, precomputed_scores, metric):
    if precomputed_scores is not None:
        return [
            LayerErrorScore(
                module=s.module, shape=s.shape, numel=s.numel,
                bf16_bytes=s.bf16_bytes, nf4_est_bytes=s.nf4_est_bytes,
                rel_l2=s.rel_l2, mse=s.mse, frobenius=s.frobenius,
                max_abs=s.max_abs, score=getattr(s, metric),
            )
            for s in precomputed_scores
        ]
    return score_nf4_reconstruction_errors(
        src_model.state_dict(), candidates, metric=metric, score_device="cuda:0"
    )


def _build_aqlora_plan(args, src_model):
    candidates = aqlora_candidate_paths(src_model, "krea2_raw", scope="all-linear")
    scores = _load_precomputed_scores(args.scores_json)
    score = lambda metric: _scores_for_metric(src_model, candidates, scores, metric)
    if args.arm == "full_nf4":
        return select_aqlora_partition(score("rel_l2"), family="krea2_raw", scope="all-linear", metric="rel_l2", budget_mode=args.budget_mode, keep_bf16_ratio=0.0)
    if args.arm in {"aqlora_rel_l2", "matched_random"}:
        ranked = score("rel_l2")
        if args.arm == "matched_random":
            return build_matched_random_plan(ranked, budget_mode=args.budget_mode, keep_bf16_ratio=args.keep_bf16_ratio, seed=SEED)
        metric = "rel_l2"
    elif args.arm == "aqlora_frobenius":
        metric, ranked = "frobenius", score("frobenius")
    elif args.arm == "dit_aqlora_main_blocks":
        candidates = aqlora_candidate_paths(src_model, "krea2_raw", scope="main-blocks")
        ranked = [item for item in score("rel_l2") if item.module in set(candidates)]
        return select_aqlora_partition(ranked, family="krea2_raw", scope="main-blocks", metric="rel_l2", budget_mode=args.budget_mode, keep_bf16_ratio=args.keep_bf16_ratio)
    else:
        raise ValueError(f"Unknown arm: {args.arm}")
    return select_aqlora_partition(ranked, family="krea2_raw", scope="all-linear", metric=metric, budget_mode=args.budget_mode, keep_bf16_ratio=args.keep_bf16_ratio)


def _save_arm_checkpoint(args, src_model, ckpt_path: Path, fake_sha: str) -> dict:
    if args.arm == "main_mlp_nf4":
        res = save_mixed_nf4(src_model, ckpt_path, family="krea2_raw", source_sha256=fake_sha, policy=MAIN_MLP_POLICY, quantize_device="cuda:0")
        return {"policy": MAIN_MLP_POLICY, "quantized_weights": res["quantized_weights"], "kept_bf16_count": 263-res["quantized_weights"], "artifact_mib": round(res["bytes"]/(1024**2), 2)}
    plan = _build_aqlora_plan(args, src_model)
    res = save_mixed_nf4(src_model, ckpt_path, family="krea2_raw", source_sha256=fake_sha, policy=AQLORA_POLICY, aqlora_scope=plan.scope, aqlora_metric=plan.metric, aqlora_budget_mode=plan.budget_mode, keep_bf16_ratio=plan.keep_bf16_ratio, quantize_device="cuda:0", aqlora_plan=plan)
    return {"policy": AQLORA_POLICY, "budget_mode": plan.budget_mode, "keep_bf16_ratio": plan.keep_bf16_ratio, "metric": plan.metric, "quantized_weights": res["quantized_weights"], "kept_bf16_count": len(plan.kept_bf16_modules), "kept_bf16_mib": round(plan.estimated_bf16_bytes/(1024**2), 2), "nf4_est_mib": round(plan.estimated_nf4_bytes/(1024**2), 2), "artifact_mib": round(res["bytes"]/(1024**2), 2), "kept_bf16_sample": list(plan.kept_bf16_modules[:15])}


def prepare_arm_model(args, run_dir: Path, device: torch.device):
    """Build or load the arm's DiT model, testing the production NF4 roundtrip."""
    if args.arm == "bf16_oracle":
        dit = load_krea2_dit(args.source, device="cpu", dtype=torch.bfloat16, eval=False)
        return dit, {"policy": "bf16_oracle", "quantized_weights": 0, "kept_bf16_count": 263}, None
    ckpt_path = run_dir / f"_tmp_{args.arm}.safetensors"
    ckpt_path.unlink(missing_ok=True)
    started = time.time()
    src_model = load_krea2_dit(args.source, device="cpu", dtype=torch.bfloat16, eval=False)
    plan_meta = _save_arm_checkpoint(args, src_model, ckpt_path, "0" * 64)
    del src_model
    gc.collect()
    torch.cuda.empty_cache()
    manifest = inspect_mixed_nf4(ckpt_path, family="krea2_raw")
    if manifest is None:
        raise ValueError("Mixed NF4 checkpoint was not created")
    validate_mixed_nf4_payload(ckpt_path, family="krea2_raw", manifest=manifest)
    plan_meta["build_and_verify_s"] = round(time.time() - started, 2)
    dit = load_krea2_dit(ckpt_path, device=device, dtype=torch.bfloat16, eval=False)
    return dit, plan_meta, ckpt_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        required=True,
        choices=("bf16_oracle", "full_nf4", "aqlora_rel_l2", "aqlora_frobenius", "matched_random", "main_mlp_nf4", "dit_aqlora_main_blocks"),
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--source", default=str(DEFAULT_KREA2_BF16))
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--keep-bf16-ratio", type=float, default=0.15, help="BF16 retention ratio within the selected scope candidates")
    parser.add_argument("--budget-mode", choices=("layer_ratio", "param_ratio"), default="param_ratio", help="param_ratio uses a byte cap; a smallest layer larger than the cap may leave zero BF16 layers retained")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--lora-dim", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=8.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--attn-mode", default="torch")
    parser.add_argument("--scores-json", default="")
    return parser.parse_args()


def _write_oracle_result(args, run_dir, plan_meta, train_samples, val_samples, pre_eval, val_pre_eval, step0_grads):
    torch.save({"all_preds": pre_eval["preds"], "val_pre_mse": val_pre_eval["mean_mse"], "step0_grads": step0_grads}, run_dir / "oracle_ref.pt")
    result = {"arm": args.arm, "telemetry": query_gpu_telemetry(), "plan": plan_meta,
        "train_stems": [s["stem"] for s in train_samples], "val_stems": [s["stem"] for s in val_samples],
        "val_pre_mse": val_pre_eval["mean_mse"], "all_pre_mse": pre_eval["mean_mse"],
        "step0_grad_tensors": len(step0_grads)}
    (run_dir / f"{args.arm}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return 0


def _run_training_steps(dit, network, args, train_samples, train_noises, device, *, telemetry_gpu_id="0"):
    opt = torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=0.0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    allocated_before_train_mib = torch.cuda.memory_allocated(device) / (1024 ** 2)
    losses, step_times_s = [], []
    telemetry_under_load = None
    step_rng = random.Random(SEED + 99)
    for step in range(args.steps):
        idx = step % len(train_samples)
        sample, noise = train_samples[idx], train_noises[idx]
        sigma_val = EVAL_SIGMAS[step % len(EVAL_SIGMAS)]
        lat, ns = sample["latents_5d"].to(device), noise.to(device)
        target = ns - lat
        text_emb = Krea2TextEmbedding(sample["hiddens"].to(device), sample["mask"].to(device))
        sigma = torch.full((1,), sigma_val, device=device, dtype=torch.bfloat16)
        x_t = (1.0 - sigma) * lat + sigma * ns
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vel = forward_for_loss(dit, x_t, text_emb, sigma)
            loss = torch.nn.functional.mse_loss(vel, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        step_times_s.append(time.perf_counter() - t0)
        _ = step_rng.random()
        lv = float(loss.item())
        losses.append(lv)
        if step == args.warmup_steps + 2:
            telemetry_under_load = query_gpu_telemetry(telemetry_gpu_id)
        if not np.isfinite(lv):
            raise RuntimeError(f"Non-finite loss at step {step}: {lv}")
    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    return losses, step_times_s, telemetry_under_load, allocated_before_train_mib, peak_alloc_mib, peak_res_mib


def _write_quantized_result(args, run_dir, plan_meta, val_pre_eval, val_post_eval, fwd_drift, grad_fidelity, telemetry_under_load, allocated_before_train_mib, peak_alloc_mib, peak_res_mib, losses, step_times_s):
    steady_times = step_times_s[args.warmup_steps:]
    result = {
        "arm": args.arm, "plan": plan_meta,
        "config": {"steps": args.steps, "warmup_steps": args.warmup_steps,
            "lora_dim": args.lora_dim, "lora_alpha": args.lora_alpha, "lr": args.lr,
            "attn_mode": args.attn_mode, "bucket": "896x1200 (150x112 latent, 4200 tokens)",
            "blocks_to_swap": 0, "gradient_checkpointing": "full"},
        "telemetry_under_load": telemetry_under_load,
        "memory": {"allocated_before_train_mib": round(allocated_before_train_mib, 2),
            "peak_allocated_mib": round(peak_alloc_mib, 2), "peak_reserved_mib": round(peak_res_mib, 2)},
        "timing": {"steady_window": f"{args.warmup_steps}..{args.steps - 1}",
            "steady_step_mean_s": round(float(statistics.mean(steady_times)), 4),
            "steady_step_median_s": round(float(statistics.median(steady_times)), 4),
            "steady_step_stdev_s": round(float(statistics.stdev(steady_times)), 4) if len(steady_times) > 1 else 0.0,
            "all_step_times_s": [round(x, 4) for x in step_times_s]},
        "forward_drift_vs_bf16_oracle": fwd_drift, "step0_lora_grad_vs_bf16_oracle": grad_fidelity,
        "training": {"first5_loss_mean": round(float(statistics.mean(losses[:5])), 6),
            "last5_loss_mean": round(float(statistics.mean(losses[-5:])), 6),
            "losses": [round(x, 6) for x in losses], "val_pre_mse": round(val_pre_eval["mean_mse"], 6),
            "val_post_mse": round(val_post_eval["mean_mse"], 6),
            "val_mse_delta": round(val_post_eval["mean_mse"] - val_pre_eval["mean_mse"], 6)}}
    (run_dir / f"{args.arm}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return 0


def main() -> int:
    args = _parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    train_samples, val_samples = load_real_samples(Path(args.dataset_dir), n_train=4, n_val=2)
    train_noises = make_fixed_noises(train_samples, SEED + 1)
    val_noises = make_fixed_noises(val_samples, SEED + 2)

    dit, plan_meta, tmp_ckpt = prepare_arm_model(args, run_dir, device)
    try:
        prepare_krea2_attention(dit, args.attn_mode, dtype=torch.bfloat16, compile_enabled=False)
        for p in dit.parameters():
            p.requires_grad_(False)
        network = attach_lora(dit, lora_dim=args.lora_dim, lora_alpha=args.lora_alpha)

        if args.arm == "bf16_oracle":
            dit.enable_block_swap(20, device)
            dit.move_to_device_except_swap_blocks(device)
            network = network.to(device).to(torch.bfloat16)
            dit.switch_block_swap_for_training()
        else:
            network = network.to(device).to(torch.bfloat16)
        dit.enable_gradient_checkpointing()

        # 1. Pure frozen-base forward evaluation & step-0 LoRA gradient capture.
        all_samples = train_samples + val_samples
        all_noises = train_noises + val_noises
        pre_eval = eval_velocities(dit, all_samples, all_noises, device)
        val_pre_eval = eval_velocities(dit, val_samples, val_noises, device)
        step0_grads = capture_step0_lora_grads(dit, network, train_samples[0], train_noises[0], device)

        if args.arm == "bf16_oracle":
            return _write_oracle_result(args, run_dir, plan_meta, train_samples, val_samples, pre_eval, val_pre_eval, step0_grads)

        oracle_path = run_dir / "oracle_ref.pt"
        oracle = torch.load(oracle_path, map_location="cpu", weights_only=True)
        fwd_drift = compare_predictions(pre_eval["preds"], oracle["all_preds"])
        grad_fidelity = compare_grads(step0_grads, oracle["step0_grads"])

        training = _run_training_steps(dit, network, args, train_samples, train_noises, device)
        losses, step_times_s, telemetry_under_load, allocated_before_train_mib, peak_alloc_mib, peak_res_mib = training

        # 3. Post-training held-out validation velocity MSE.
        val_post_eval = eval_velocities(dit, val_samples, val_noises, device)
        return _write_quantized_result(args, run_dir, plan_meta, val_pre_eval, val_post_eval,
            fwd_drift, grad_fidelity, telemetry_under_load, allocated_before_train_mib,
            peak_alloc_mib, peak_res_mib, losses, step_times_s)
    finally:
        if tmp_ckpt is not None and tmp_ckpt.exists():
            tmp_ckpt.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
