#!/usr/bin/env python3
"""Controlled 30-step LoRA energy-equalization & subspace A/B harness for Anima DiT.

Cross-validates the exact MOSS-Image findings on Anima (28 blocks, 196 adapted
Linear projections: self_attn.{qkv,output}_proj, cross_attn.{q,kv,output}_proj,
mlp.{layer1,layer2}) using real cached latents & max-padded T5/Qwen3 TE sidecars.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from bench.energy_equalization.run_moss_ab import (
    ArmSpec,
    EqualizedLoRALinear,
    _effective_rank_from_ab,
    _spectral_whiten_2d,
)


ANIMA_TARGET_SUFFIXES = (
    "self_attn.qkv_proj",
    "self_attn.output_proj",
    "cross_attn.q_proj",
    "cross_attn.kv_proj",
    "cross_attn.output_proj",
    "mlp.layer1",
    "mlp.layer2",
)


def _get_parent_and_attr(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    return parent, parts[-1]


def _load_anima_pair(npz_path: str, te_path: str, device: torch.device, dtype: torch.dtype) -> dict:
    z = np.load(npz_path)
    lat_key = [k for k in z.files if k.startswith("latents")][0]
    # 5D [B=1, C=16, T=1, H, W] per Invariant #6
    lat4 = torch.from_numpy(z[lat_key]).unsqueeze(0).to(device=device, dtype=dtype)
    lat5 = lat4.unsqueeze(2)
    te_sd = load_file(te_path)
    emb_key = "crossattn_emb" if "crossattn_emb" in te_sd else "prompt_embeds"
    prompt = te_sd[emb_key].unsqueeze(0).to(device=device, dtype=dtype)
    B, _, _, H, W = lat5.shape
    pad_mask = torch.zeros((B, 1, H, W), device=device, dtype=dtype)
    return {"lat4": lat4, "lat5": lat5, "prompt": prompt, "pad_mask": pad_mask}


@torch.no_grad()
def _eval_anima_fixed_grid(dit, sample: dict, eval_sigmas: list[float], seed: int):
    from library.training.flow_step import mix_latents

    lat4 = sample["lat4"]
    prompt = sample["prompt"]
    pad_mask = sample["pad_mask"]
    gen = torch.Generator(device=lat4.device).manual_seed(seed)
    losses = []
    preds = []
    for s_val in eval_sigmas:
        noise4 = torch.randn(lat4.shape, generator=gen, device=lat4.device, dtype=lat4.dtype)
        sigma = torch.full((lat4.shape[0],), s_val, device=lat4.device, dtype=torch.float32)
        noisy5 = mix_latents(lat4, noise4, sigma).unsqueeze(2).to(lat4.dtype)
        target5 = (noise4 - lat4).unsqueeze(2).float()
        pred5 = dit(noisy5, sigma.to(lat4.dtype), prompt, padding_mask=pad_mask).float()
        losses.append(float(F.mse_loss(pred5, target5).item()))
        preds.append(pred5.cpu())
    return float(np.mean(losses)), preds


def _precompute_anima_geometry(base_linears: dict[str, nn.Linear], stats_sd: dict[str, torch.Tensor], top_k_svd: int = 16):
    geom = {}
    all_layer_rms = []
    for name in base_linears:
        lora_key = "lora_unet_" + name.replace(".", "_")
        if lora_key in stats_sd:
            v = stats_sd[lora_key].float()
            all_layer_rms.append(float(v.pow(2).mean().sqrt().item()))
    global_med_rms = float(np.median(all_layer_rms)) if all_layer_rms else 1.0

    print(f"[Anima Geom] Computing base W_0 norms & top-{top_k_svd} SVD for {len(base_linears)} modules ...", flush=True)
    for name, mod in base_linears.items():
        W = mod.weight.detach().float()
        w_frob = float(W.norm().item())
        _, _, V = torch.svd_lowrank(W, q=top_k_svd + 8, niter=2)
        V_k = V[:, :top_k_svd].contiguous().cpu()

        lora_key = "lora_unet_" + name.replace(".", "_")
        if lora_key in stats_sd:
            rms = stats_sd[lora_key].float()
        else:
            rms = torch.ones((mod.in_features,), dtype=torch.float32)

        med = float(rms.median().item())
        super_mask = rms > (2.5 * med)
        if int(super_mask.sum().item()) == 0:
            k_sc = max(1, int(0.01 * rms.numel()))
            _, idx = torch.topk(rms, k=k_sc)
            super_mask = torch.zeros_like(rms, dtype=torch.bool)
            super_mask[idx] = True

        geom[name] = {
            "w_frob": w_frob,
            "V_k": V_k,
            "rms": rms,
            "layer_rms": float(rms.pow(2).mean().sqrt().item()),
            "global_med_rms": global_med_rms,
            "super_mask": super_mask,
        }
    return geom


def _attach_anima_arm(dit, base_linears: dict[str, nn.Linear], geom: dict, spec: ArmSpec, rank: int, alpha: float, seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    wrappers: dict[str, EqualizedLoRALinear] = {}
    med_wfrob = float(np.median([g["w_frob"] for g in geom.values()]))

    for name, base in base_linears.items():
        g = geom[name]
        rms = g["rms"]
        inv_scale = None
        if spec.channel_alpha > 0.0:
            if spec.safe_inv_norm:
                med = float(rms.median().item())
                floor = max(0.25 * med, 1e-6)
                s = rms.clamp_min(floor).pow(spec.channel_alpha)
                inv_scale = 1.0 / s
                inv_scale = inv_scale / inv_scale.pow(2).mean().sqrt().clamp_min(1e-12)
            else:
                s = rms.clamp_min(1e-6).pow(spec.channel_alpha)
                if spec.channel_global_norm:
                    ref = max(g["global_med_rms"], 1e-6) ** spec.channel_alpha
                    s = s / ref
                else:
                    s = s / s.mean().clamp_min(1e-12)
                inv_scale = 1.0 / s

        layer_scale = 1.0
        if spec.layer_wfrob_power != 0.0:
            layer_scale *= (g["w_frob"] / max(med_wfrob, 1e-6)) ** spec.layer_wfrob_power

        wrapper = EqualizedLoRALinear(
            base=base,
            name=name,
            rank=rank,
            alpha=alpha,
            inv_scale=inv_scale,
            layer_scale=layer_scale,
        )
        parent, attr = _get_parent_and_attr(dit, name)
        setattr(parent, attr, wrapper)
        wrappers[name] = wrapper
    return wrappers


def _restore_anima_base(dit, base_linears: dict[str, nn.Linear]):
    for name, base in base_linears.items():
        parent, attr = _get_parent_and_attr(dit, name)
        setattr(parent, attr, base)


def run_anima_arm(
    dit,
    base_linears: dict[str, nn.Linear],
    geom: dict,
    spec: ArmSpec,
    train_sample: dict,
    holdout_sample: dict,
    base_train_loss: float,
    base_holdout_loss: float,
    base_holdout_preds: list[torch.Tensor],
    eval_sigmas: list[float],
    steps: int,
    rank: int,
    alpha: float,
    seed: int,
):
    from library.training.flow_step import mix_latents

    t0 = time.time()
    wrappers = _attach_anima_arm(dit, base_linears, geom, spec, rank=rank, alpha=alpha, seed=seed)

    vk_gpu = {}
    if spec.subspace_proj:
        for name in wrappers:
            vk_gpu[name] = geom[name]["V_k"].to(device=base_linears[name].weight.device, dtype=torch.float32)

    params = []
    for w in wrappers.values():
        params.append(w.lora_down)
        params.append(w.lora_up)

    opt = torch.optim.AdamW(params, lr=spec.lr, betas=(0.9, 0.999), weight_decay=0.01)
    lat4 = train_sample["lat4"]
    prompt = train_sample["prompt"]
    pad_mask = train_sample["pad_mask"]
    step_gen = torch.Generator(device=lat4.device).manual_seed(seed + 1000)

    for _step in range(steps):
        opt.zero_grad(set_to_none=True)
        noise4 = torch.randn(lat4.shape, generator=step_gen, device=lat4.device, dtype=lat4.dtype)
        sigma = torch.rand((lat4.shape[0],), generator=step_gen, device=lat4.device, dtype=torch.float32).clamp(0.05, 0.95)
        noisy5 = mix_latents(lat4, noise4, sigma).unsqueeze(2).to(lat4.dtype)
        target5 = (noise4 - lat4).unsqueeze(2).float()
        pred5 = dit(noisy5, sigma.to(lat4.dtype), prompt, padding_mask=pad_mask).float()
        loss = F.mse_loss(pred5, target5)
        loss.backward()

        with torch.no_grad():
            if spec.subspace_proj:
                for name, w in wrappers.items():
                    if w.lora_down.grad is not None:
                        V = vk_gpu[name]
                        g = w.lora_down.grad
                        if w.inv_scale is not None:
                            g_orig = g * w.inv_scale.unsqueeze(0)
                            proj = (g_orig @ V) @ V.T
                            w.lora_down.grad.copy_((g_orig - proj) / w.inv_scale.unsqueeze(0).clamp_min(1e-6))
                        else:
                            w.lora_down.grad.sub_((g @ V) @ V.T)
            if spec.spectral_eq_beta > 0.0:
                for name, w in wrappers.items():
                    if w.lora_down.grad is not None:
                        w.lora_down.grad.copy_(_spectral_whiten_2d(w.lora_down.grad, spec.spectral_eq_beta))
                    if w.lora_up.grad is not None:
                        w.lora_up.grad.copy_(_spectral_whiten_2d(w.lora_up.grad, spec.spectral_eq_beta))

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if spec.subspace_proj:
            with torch.no_grad():
                for name, w in wrappers.items():
                    V = vk_gpu[name]
                    A = w.lora_down
                    if w.inv_scale is not None:
                        A_orig = A * w.inv_scale.unsqueeze(0)
                        A_orig.sub_((A_orig @ V) @ V.T)
                        A.copy_(A_orig / w.inv_scale.unsqueeze(0).clamp_min(1e-6))
                    else:
                        A.sub_((A @ V) @ V.T)

    post_train_loss, _ = _eval_anima_fixed_grid(dit, train_sample, eval_sigmas, seed=seed + 500)
    post_holdout_loss, post_holdout_preds = _eval_anima_fixed_grid(dit, holdout_sample, eval_sigmas, seed=seed + 700)

    train_loss_drop_pct = 100.0 * (post_train_loss - base_train_loss) / max(base_train_loss, 1e-12)
    abs_loss_drop = base_train_loss - post_train_loss

    drifts, cosines = [], []
    for p_base, p_lora in zip(base_holdout_preds, post_holdout_preds):
        diff = p_lora - p_base
        drifts.append(float(diff.norm().item() / max(float(p_base.norm().item()), 1e-12)))
        cosines.append(float(F.cosine_similarity(p_lora.flatten().unsqueeze(0), p_base.flatten().unsqueeze(0)).item()))
    holdout_drift = float(np.mean(drifts))
    holdout_cos = float(np.mean(cosines))
    l_over_d = abs_loss_drop / max(holdout_drift, 1e-12)

    all_eranks, late_eranks, sub_aligns = [], [], []
    block_dw_sq = defaultdict(float)
    block_w_sq = defaultdict(float)
    b27_super_e, b27_tot_e = 0.0, 0.0
    b27_base_super_e, b27_base_tot_e = 0.0, 0.0
    all_super_e, all_tot_e = 0.0, 0.0
    all_base_super_e, all_base_tot_e = 0.0, 0.0

    with torch.no_grad():
        for name, w in wrappers.items():
            g = geom[name]
            B_eff, A_eff = w.effective_ab_factors()
            frob, erank = _effective_rank_from_ab(B_eff, A_eff)
            all_eranks.append(erank)

            b_idx = int(re.match(r"^blocks\.(\d+)\.", name).group(1))
            if b_idx >= 18:
                late_eranks.append(erank)

            dw_sq = frob * frob
            block_dw_sq[b_idx] += dw_sq
            block_w_sq[b_idx] += g["w_frob"] * g["w_frob"]

            if dw_sq > 1e-24:
                V_k = g["V_k"].to(device=A_eff.device, dtype=torch.float32)
                AV = A_eff @ V_k
                proj_sq = float((B_eff @ AV).pow(2).sum().item())
                sub_aligns.append(proj_sq / dw_sq)

            dw = (B_eff @ A_eff).cpu()
            col_e = (dw * dw).sum(dim=0)
            sc_e = float(col_e[g["super_mask"]].sum().item())
            tot_e = float(col_e.sum().item())
            all_super_e += sc_e
            all_tot_e += tot_e

            w_base = base_linears[name].weight.detach().float().cpu()
            wb_col_e = (w_base * w_base).sum(dim=0)
            wb_sc = float(wb_col_e[g["super_mask"]].sum().item())
            wb_tot = float(wb_col_e.sum().item())
            all_base_super_e += wb_sc
            all_base_tot_e += wb_tot

            if b_idx == 27:
                b27_super_e += sc_e
                b27_tot_e += tot_e
                b27_base_super_e += wb_sc
                b27_base_tot_e += wb_tot

    block_rels = [math.sqrt(block_dw_sq[b] / max(block_w_sq[b], 1e-12)) for b in sorted(block_dw_sq.keys())]
    rel_max_min = max(block_rels) / max(min(block_rels), 1e-12)
    b27_super_pct = 100.0 * b27_super_e / max(b27_tot_e, 1e-12)
    b27_base_super_pct = 100.0 * b27_base_super_e / max(b27_base_tot_e, 1e-12)
    all_super_pct = 100.0 * all_super_e / max(all_tot_e, 1e-12)
    all_base_super_pct = 100.0 * all_base_super_e / max(all_base_tot_e, 1e-12)

    elapsed = time.time() - t0
    _restore_anima_base(dit, base_linears)
    del wrappers, opt, vk_gpu
    torch.cuda.empty_cache()

    res = {
        "arm": spec.name,
        "lr": spec.lr,
        "train_loss_base": round(base_train_loss, 5),
        "train_loss_post": round(post_train_loss, 5),
        "train_loss_drop_pct": round(train_loss_drop_pct, 2),
        "holdout_loss_base": round(base_holdout_loss, 5),
        "holdout_loss_post": round(post_holdout_loss, 5),
        "holdout_drift": round(holdout_drift, 5),
        "holdout_cos": round(holdout_cos, 5),
        "L_over_D": round(l_over_d, 4),
        "erank_all": round(float(np.mean(all_eranks)), 3),
        "erank_late_18_27": round(float(np.mean(late_eranks)), 3),
        "sub_align_pct": round(100.0 * float(np.mean(sub_aligns)), 3),
        "b27_super_pct": round(b27_super_pct, 2),
        "b27_base_super_pct": round(b27_base_super_pct, 2),
        "all_super_pct": round(all_super_pct, 2),
        "all_base_super_pct": round(all_base_super_pct, 2),
        "rel_max_min": round(rel_max_min, 3),
        "block_rels": [round(x, 6) for x in block_rels],
        "elapsed_s": round(elapsed, 1),
    }
    print(
        f"[{spec.name:20s}] drop={res['train_loss_drop_pct']:+6.2f}% | "
        f"drift={res['holdout_drift']:.4f} | cos={res['holdout_cos']:.4f} | "
        f"L/D={res['L_over_D']:.3f} | erank={res['erank_all']:.2f}({res['erank_late_18_27']:.2f}) | "
        f"sub={res['sub_align_pct']:.2f}% | B27_sc={res['b27_super_pct']:.2f}%(base {res['b27_base_super_pct']:.2f}%) | "
        f"all_sc={res['all_super_pct']:.2f}%(base {res['all_base_super_pct']:.2f}%) | "
        f"rel={res['rel_max_min']:.2f}x | {res['elapsed_s']:.0f}s",
        flush=True,
    )
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--train_npz", required=True)
    p.add_argument("--train_te", required=True)
    p.add_argument("--holdout_npz", required=True)
    p.add_argument("--holdout_te", required=True)
    p.add_argument("--channel_stats", default="networks/calibration/channel_stats.safetensors")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--seed", type=int, default=20261211)
    p.add_argument("--arms", default="all")
    args = p.parse_args()

    from library.anima import weights as anima_weights

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    print(f"[Anima A/B] Loading DiT from {args.model} ...", flush=True)
    dit = anima_weights.load_anima_model(
        device=device,
        dit_path=args.model,
        attn_mode="torch",
        loading_device=device,
        dit_weight_dtype=dtype,
    )
    dit.train()
    dit.requires_grad_(False)
    dit.enable_gradient_checkpointing()

    train_sample = _load_anima_pair(args.train_npz, args.train_te, device, dtype)
    holdout_sample = _load_anima_pair(args.holdout_npz, args.holdout_te, device, dtype)
    eval_sigmas = [0.2, 0.4, 0.6, 0.8]

    base_linears: dict[str, nn.Linear] = {}
    for name, mod in dit.named_modules():
        if isinstance(mod, nn.Linear) and name.startswith("blocks.") and any(name.endswith(sfx) for sfx in ANIMA_TARGET_SUFFIXES):
            base_linears[name] = mod

    stats_sd = load_file(args.channel_stats)
    geom = _precompute_anima_geometry(base_linears, stats_sd, top_k_svd=16)

    print("[Anima A/B] Evaluating base model on fixed train & holdout grids ...", flush=True)
    base_train_loss, _ = _eval_anima_fixed_grid(dit, train_sample, eval_sigmas, seed=args.seed + 500)
    base_holdout_loss, base_holdout_preds = _eval_anima_fixed_grid(dit, holdout_sample, eval_sigmas, seed=args.seed + 700)
    print(f"[Anima A/B] Base train_loss={base_train_loss:.5f}, holdout_loss={base_holdout_loss:.5f}", flush=True)

    arms = [
        ArmSpec("B0_baseline", lr=1e-4),
        ArmSpec("B0_half_lr", lr=5e-5),
        ArmSpec("E1_chan_local_a05", lr=1e-4, channel_alpha=0.5, channel_global_norm=False),
        ArmSpec("U1c_true_eq_w05", lr=1e-4, channel_alpha=0.5, channel_global_norm=False, layer_wfrob_power=0.5, spectral_eq_beta=0.35),
        ArmSpec("U1d_true_eq_w10", lr=1e-4, channel_alpha=0.5, channel_global_norm=False, layer_wfrob_power=1.0, spectral_eq_beta=0.35),
        ArmSpec("U2_subspace_only", lr=1e-4, subspace_proj=True),
        ArmSpec("U1e_safe_eq_w05", lr=1e-4, channel_alpha=0.5, safe_inv_norm=True, layer_wfrob_power=0.5, spectral_eq_beta=0.35),
        ArmSpec("U1f_safe_eq_w10", lr=1e-4, channel_alpha=0.5, safe_inv_norm=True, layer_wfrob_power=1.0, spectral_eq_beta=0.35),
    ]
    if args.arms != "all":
        want = set(args.arms.split(","))
        arms = [a for a in arms if a.name in want]

    results = []
    out_json = os.path.join(args.out_dir, "anima_ab_results.json")
    for spec in arms:
        res = run_anima_arm(
            dit=dit,
            base_linears=base_linears,
            geom=geom,
            spec=spec,
            train_sample=train_sample,
            holdout_sample=holdout_sample,
            base_train_loss=base_train_loss,
            base_holdout_loss=base_holdout_loss,
            base_holdout_preds=base_holdout_preds,
            eval_sigmas=eval_sigmas,
            steps=args.steps,
            rank=args.rank,
            alpha=args.alpha,
            seed=args.seed,
        )
        results.append(res)
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\n[Anima A/B] Completed {len(results)} arms. Saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
