#!/usr/bin/env python3
"""Controlled 30-step LoRA energy-equalization & subspace A/B harness for MOSS-Image.

Loads the 5.08B MOSS-Image DiT ONCE in BF16 on GA102 20GB, then runs multiple
controlled LoRA arms with identical seed, identical train/holdout split, and
identical fixed-grid evaluation to measure all 8 energy-distribution metrics:
  1. 30-step train loss drop (%)
  2. Holdout velocity drift ||v_lora - v_base|| / ||v_base||
  3. Holdout cosine similarity cos(v_lora, v_base) & delta-cosine
  4. L/D = (loss_0 - loss_30) / holdout_drift
  5. ΔW effective rank (all layers & late layers L28..41)
  6. sub_align (fraction of ΔW energy in top-k right singular subspace of W_0)
  7. L41 super-channel energy share (vs base model W_0 share)
  8. rel_max/min (max_layer / min_layer of ||ΔW_l||_F / ||W_l||_F)
"""
from __future__ import annotations

import argparse
import glob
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


# ---------------------------------------------------------------------------
# Lightweight instrumented LoRA wrapper (keeps base DiT frozen & untouched)
# ---------------------------------------------------------------------------

class EqualizedLoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with LoRA + optional channel/layer equalization."""

    def __init__(
        self,
        base: nn.Linear,
        name: str,
        rank: int = 16,
        alpha: float = 16.0,
        inv_scale: torch.Tensor | None = None,
        layer_scale: float = 1.0,
        lr_mult: float = 1.0,
    ):
        super().__init__()
        self.base = base
        self.name = name
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = self.alpha / float(rank)
        self.layer_scale = float(layer_scale)
        self.lr_mult = float(lr_mult)
        self.compute_dtype = base.weight.dtype

        in_f = base.in_features
        out_f = base.out_features
        dev = base.weight.device

        self.lora_down = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=torch.float32))
        self.lora_up = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_down, a=math.sqrt(5))

        if inv_scale is not None:
            inv_s = inv_scale.detach().to(device=dev, dtype=torch.float32).contiguous()
            # Absorb s = 1/inv_s into lora_down? Note: since lora_up=0 at init,
            # absorbing s into lora_down keeps initial A*x scale invariant;
            # OR keeping Kaiming-init on normalized x_tilde = x * inv_scale
            # ensures equalized gradient AND equalized forward Δh scale!
            self.register_buffer("inv_scale", inv_s)
        else:
            self.inv_scale = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_f = x.float()
        if self.inv_scale is not None:
            x_f = x_f * self.inv_scale
        h = F.linear(x_f, self.lora_down)
        delta = F.linear(h, self.lora_up) * (self.scale * self.layer_scale)
        return base_out + delta.to(base_out.dtype)

    @torch.no_grad()
    def effective_delta_w(self) -> torch.Tensor:
        """Return effective ΔW in original input/output coordinates (float32, CPU)."""
        A = self.lora_down.detach().float()
        if self.inv_scale is not None:
            A = A * self.inv_scale.unsqueeze(0)
        B = self.lora_up.detach().float()
        return (B @ A) * (self.scale * self.layer_scale)

    @torch.no_grad()
    def effective_ab_factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (B_eff, A_eff) such that ΔW = B_eff @ A_eff."""
        A = self.lora_down.detach().float()
        if self.inv_scale is not None:
            A = A * self.inv_scale.unsqueeze(0)
        B = self.lora_up.detach().float() * (self.scale * self.layer_scale)
        return B, A


def _effective_rank_from_ab(B: torch.Tensor, A: torch.Tensor) -> tuple[float, float]:
    """Compute (frob_norm, effective_rank) of ΔW = B @ A via thin QR + r×r SVD."""
    # B: [out, r], A: [r, in]
    _, rb = torch.linalg.qr(B, mode="reduced")
    _, ra = torch.linalg.qr(A.T, mode="reduced")
    M = rb @ ra.T  # [r, r]
    sv = torch.linalg.svdvals(M).clamp_min(0.0)
    frob = float(sv.norm().item())
    e = sv * sv
    tot = float(e.sum().item())
    if tot <= 1e-24:
        return 0.0, 0.0
    p = (e / tot).clamp_min(1e-12)
    erank = math.exp(float(-(p * p.log()).sum().item()))
    return frob, erank


def _load_moss_samples(cache_dir: str, device: torch.device, dtype: torch.dtype):
    npz_files = sorted(glob.glob(os.path.join(cache_dir, "*_moss_image.npz")))
    if len(npz_files) < 4:
        raise RuntimeError(f"Expected >=4 cached MOSS samples in {cache_dir}, got {len(npz_files)}")
    samples = []
    for npz_path in npz_files:
        base = os.path.basename(npz_path)
        stem = re.sub(r"_\d+x\d+_moss_image\.npz$", "", base)
        te_path = os.path.join(cache_dir, f"{stem}_moss_image_te_bf16.safetensors")
        z = np.load(npz_path)
        lat_key = [k for k in z.files if k.startswith("latents")][0]
        lat = torch.from_numpy(z[lat_key]).unsqueeze(0).to(device=device, dtype=dtype)
        te_sd = load_file(te_path)
        hiddens = te_sd["hiddens"].unsqueeze(0).to(device=device, dtype=dtype)
        mask = torch.ones((1, hiddens.shape[1]), dtype=torch.bool, device=device)
        samples.append({"stem": stem, "lat": lat, "hiddens": hiddens, "mask": mask})
    return samples


def _pack_batch(sample_list: list[dict]):
    lats = torch.cat([s["lat"] for s in sample_list], dim=0)
    max_s = max(s["hiddens"].shape[1] for s in sample_list)
    B = len(sample_list)
    D = sample_list[0]["hiddens"].shape[2]
    dev = lats.device
    dtype = lats.dtype
    hiddens = torch.zeros((B, max_s, D), device=dev, dtype=dtype)
    mask = torch.zeros((B, max_s), device=dev, dtype=torch.bool)
    for i, s in enumerate(sample_list):
        L = s["hiddens"].shape[1]
        hiddens[i, :L] = s["hiddens"][0]
        mask[i, :L] = True
    return lats, hiddens, mask


@torch.no_grad()
def _eval_fixed_grid(dit, sample_list, eval_sigmas, seed: int):
    from library.models.moss_image.family import forward_for_loss
    from library.training.flow_step import mix_latents

    lats, hiddens, mask = _pack_batch(sample_list)
    gen = torch.Generator(device=lats.device).manual_seed(seed)
    losses = []
    preds = []
    for s_val in eval_sigmas:
        noise = torch.randn(lats.shape, generator=gen, device=lats.device, dtype=lats.dtype)
        sigma = torch.full((lats.shape[0],), s_val, device=lats.device, dtype=torch.float32)
        noisy = mix_latents(lats, noise, sigma).to(lats.dtype)
        target = (noise - lats).float()
        pred = forward_for_loss(dit, noisy, (hiddens, mask), sigma).float()
        loss = F.mse_loss(pred, target).item()
        losses.append(loss)
        preds.append(pred.cpu())
    return float(np.mean(losses)), preds


def _precompute_base_geometry(base_linears: dict[str, nn.Linear], rms_sd: dict[str, torch.Tensor], top_k_svd: int = 16):
    """Precompute W_0 norms, top-k right singular vectors V_k, and L41 super-channel mask."""
    geom = {}
    all_layer_rms = []
    for name, mod in base_linears.items():
        lora_key = "lora_unet_" + name.replace(".", "_")
        rms = rms_sd[lora_key].float()
        all_layer_rms.append(float(rms.pow(2).mean().sqrt().item()))
    global_med_rms = float(np.median(all_layer_rms))

    print(f"[Geom] Computing base W_0 norms & top-{top_k_svd} SVD for {len(base_linears)} modules (global_med_rms={global_med_rms:.4f}) ...", flush=True)
    for name, mod in base_linears.items():
        W = mod.weight.detach().float()
        w_frob = float(W.norm().item())
        # Fast randomized SVD on GPU for top-k right singular subspace V_k: [in, k]
        _, _, V = torch.svd_lowrank(W, q=top_k_svd + 8, niter=2)
        V_k = V[:, :top_k_svd].contiguous().cpu()  # [in, k]

        lora_key = "lora_unet_" + name.replace(".", "_")
        rms = rms_sd[lora_key].float()
        # Super-channel mask: channels with rms > 2.5 * median(rms)
        med = float(rms.median().item())
        super_mask = rms > (2.5 * med)
        if int(super_mask.sum().item()) == 0:
            # fallback top-1% channels
            k_sc = max(1, int(0.01 * rms.numel()))
            _, idx = torch.topk(rms, k=k_sc)
            super_mask = torch.zeros_like(rms, dtype=torch.bool)
            super_mask[idx] = True
        w_col_e = (W * W).sum(dim=0).cpu()
        base_super_share = float(w_col_e[super_mask].sum().item() / max(float(w_col_e.sum().item()), 1e-12))

        geom[name] = {
            "w_frob": w_frob,
            "V_k": V_k,
            "rms": rms,
            "layer_rms": float(rms.pow(2).mean().sqrt().item()),
            "global_med_rms": global_med_rms,
            "super_mask": super_mask,
            "base_super_share": base_super_share,
            "n_super_ch": int(super_mask.sum().item()),
        }
    return geom


@dataclass
class ArmSpec:
    name: str
    lr: float = 1e-4
    channel_alpha: float = 0.0
    channel_global_norm: bool = False  # False = per-layer mean=1 (current repo); True = global ref
    layer_rms_power: float = 0.0       # Extra 1/(layer_rms / global_med)^p scaling
    layer_wfrob_power: float = 0.0     # Scale by (w_frob / med_wfrob)^p
    subspace_proj: bool = False        # Project out base top-k V_k from grad & lora_down
    spectral_eq_beta: float = 0.0      # Per-step Newton-Schulz / spectral whitening blend on lora_down grad
    safe_inv_norm: bool = False        # Clamp floor at 0.25*median & RMS-normalize inv_scale == 1.0


def _attach_arm(dit, base_linears: dict[str, nn.Linear], geom: dict, spec: ArmSpec, rank: int, alpha: float, seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    wrappers: dict[str, EqualizedLoRALinear] = {}
    med_wfrob = float(np.median([g["w_frob"] for g in geom.values()]))

    for name, base in base_linears.items():
        g = geom[name]
        rms = g["rms"]
        inv_scale = None
        if spec.channel_alpha > 0.0:
            s = rms.clamp_min(1e-6).pow(spec.channel_alpha)
            if spec.channel_global_norm:
                ref = max(g["global_med_rms"], 1e-6) ** spec.channel_alpha
                s = s / ref
            else:
                s = s / s.mean().clamp_min(1e-12)
            inv_scale = 1.0 / s

        layer_scale = 1.0
        if spec.layer_rms_power > 0.0:
            layer_scale *= (g["global_med_rms"] / max(g["layer_rms"], 1e-6)) ** spec.layer_rms_power
        if spec.layer_wfrob_power != 0.0:
            layer_scale *= (g["w_frob"] / max(med_wfrob, 1e-6)) ** spec.layer_wfrob_power

        # Replace module in dit.layers[i].proj[p]
        m = re.match(r"^layers\.(\d+)\.proj\.(.+)$", name)
        l_idx, proj_name = int(m.group(1)), m.group(2)
        wrapper = EqualizedLoRALinear(
            base=base,
            name=name,
            rank=rank,
            alpha=alpha,
            inv_scale=inv_scale,
            layer_scale=layer_scale,
        )
        dit.layers[l_idx].proj[proj_name] = wrapper
        wrappers[name] = wrapper
    return wrappers


def _restore_base(dit, base_linears: dict[str, nn.Linear]):
    for name, base in base_linears.items():
        m = re.match(r"^layers\.(\d+)\.proj\.(.+)$", name)
        l_idx, proj_name = int(m.group(1)), m.group(2)
        dit.layers[l_idx].proj[proj_name] = base


def _spectral_whiten_2d(G: torch.Tensor, beta: float) -> torch.Tensor:
    """Blend raw gradient G with its polar factor U @ V^T (Muon-style spectral equalization)."""
    if beta <= 0.0:
        return G
    orig_norm = G.norm().clamp_min(1e-12)
    U, _, Vh = torch.linalg.svd(G.float(), full_matrices=False)
    polar = U @ Vh
    polar = polar * (orig_norm / polar.norm().clamp_min(1e-12))
    return ((1.0 - beta) * G + beta * polar).to(G.dtype)


def run_arm(
    dit,
    base_linears: dict[str, nn.Linear],
    geom: dict,
    spec: ArmSpec,
    train_samples: list[dict],
    holdout_samples: list[dict],
    base_train_loss: float,
    base_holdout_loss: float,
    base_holdout_preds: list[torch.Tensor],
    eval_sigmas: list[float],
    steps: int,
    rank: int,
    alpha: float,
    seed: int,
):
    from library.models.moss_image.family import forward_for_loss, sample_moss_flow

    t0 = time.time()
    wrappers = _attach_arm(dit, base_linears, geom, spec, rank=rank, alpha=alpha, seed=seed)

    # Pre-move V_k to GPU if subspace_proj is enabled
    vk_gpu = {}
    if spec.subspace_proj:
        for name in wrappers:
            vk_gpu[name] = geom[name]["V_k"].to(device=base_linears[name].weight.device, dtype=torch.float32)

    params = []
    for w in wrappers.values():
        params.append(w.lora_down)
        params.append(w.lora_up)

    opt = torch.optim.AdamW(params, lr=spec.lr, betas=(0.9, 0.999), weight_decay=0.01)
    train_lats, train_hiddens, train_mask = _pack_batch(train_samples)
    step_gen = torch.Generator(device=train_lats.device).manual_seed(seed + 1000)

    step_losses = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        noise, sigmas, noisy = sample_moss_flow(train_lats, generator=step_gen)
        target = (noise - train_lats).float()
        pred = forward_for_loss(dit, noisy.to(train_lats.dtype), (train_hiddens, train_mask), sigmas).float()
        loss = F.mse_loss(pred, target)
        loss.backward()

        # Optional gradient interventions
        with torch.no_grad():
            if spec.subspace_proj:
                for name, w in wrappers.items():
                    if w.lora_down.grad is not None:
                        V = vk_gpu[name]
                        g = w.lora_down.grad
                        if w.inv_scale is not None:
                            # Project in original input coordinates: g_orig = g * inv_scale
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

        # Optional post-step subspace cleanup so weight stays strictly orthogonal to V_k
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

        step_losses.append(float(loss.item()))

    # Evaluate on fixed train & holdout grids
    post_train_loss, _ = _eval_fixed_grid(dit, train_samples, eval_sigmas, seed=seed + 500)
    post_holdout_loss, post_holdout_preds = _eval_fixed_grid(dit, holdout_samples, eval_sigmas, seed=seed + 700)

    train_loss_drop_pct = 100.0 * (post_train_loss - base_train_loss) / max(base_train_loss, 1e-12)
    abs_loss_drop = base_train_loss - post_train_loss

    # Holdout drift & cosine
    drifts = []
    cosines = []
    for p_base, p_lora in zip(base_holdout_preds, post_holdout_preds):
        diff = p_lora - p_base
        drifts.append(float(diff.norm().item() / max(float(p_base.norm().item()), 1e-12)))
        cosines.append(float(F.cosine_similarity(p_lora.flatten().unsqueeze(0), p_base.flatten().unsqueeze(0)).item()))
    holdout_drift = float(np.mean(drifts))
    holdout_cos = float(np.mean(cosines))
    l_over_d = abs_loss_drop / max(holdout_drift, 1e-12)

    # Analyze ΔW geometry across all 168 modules
    all_eranks = []
    late_eranks = []
    sub_aligns = []
    layer_dw_sq = defaultdict(float)
    layer_w_sq = defaultdict(float)
    l41_super_e = 0.0
    l41_tot_e = 0.0
    l41_base_super_e = 0.0
    l41_base_tot_e = 0.0

    with torch.no_grad():
        for name, w in wrappers.items():
            g = geom[name]
            B_eff, A_eff = w.effective_ab_factors()
            frob, erank = _effective_rank_from_ab(B_eff, A_eff)
            all_eranks.append(erank)

            m = re.match(r"^layers\.(\d+)\.proj\.(.+)$", name)
            l_idx = int(m.group(1))
            if l_idx >= 28:
                late_eranks.append(erank)

            dw_sq = frob * frob
            layer_dw_sq[l_idx] += dw_sq
            layer_w_sq[l_idx] += g["w_frob"] * g["w_frob"]

            # sub_align = ||ΔW V_k||_F^2 / ||ΔW||_F^2 = ||B_eff (A_eff V_k)||_F^2 / ||ΔW||_F^2
            if dw_sq > 1e-24:
                V_k = g["V_k"].to(device=A_eff.device, dtype=torch.float32)
                AV = A_eff @ V_k  # [r, k]
                proj_sq = float((B_eff @ AV).pow(2).sum().item())
                sub_aligns.append(proj_sq / dw_sq)

            # L41 super-channel energy share
            if l_idx == 41:
                dw = (B_eff @ A_eff).cpu()  # [out, in]
                col_e = (dw * dw).sum(dim=0)
                l41_super_e += float(col_e[g["super_mask"]].sum().item())
                l41_tot_e += float(col_e.sum().item())
                w_base = base_linears[name].weight.detach().float().cpu()
                wb_col_e = (w_base * w_base).sum(dim=0)
                l41_base_super_e += float(wb_col_e[g["super_mask"]].sum().item())
                l41_base_tot_e += float(wb_col_e.sum().item())

    layer_rels = [
        math.sqrt(layer_dw_sq[l] / max(layer_w_sq[l], 1e-12))
        for l in sorted(layer_dw_sq.keys())
    ]
    rel_max_over_min = max(layer_rels) / max(min(layer_rels), 1e-12)
    l41_super_pct = 100.0 * l41_super_e / max(l41_tot_e, 1e-12)
    l41_base_super_pct = 100.0 * l41_base_super_e / max(l41_base_tot_e, 1e-12)

    elapsed = time.time() - t0
    _restore_base(dit, base_linears)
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
        "erank_late_28_41": round(float(np.mean(late_eranks)), 3),
        "sub_align_pct": round(100.0 * float(np.mean(sub_aligns)), 3),
        "l41_super_pct": round(l41_super_pct, 2),
        "l41_base_super_pct": round(l41_base_super_pct, 2),
        "rel_max_min": round(rel_max_over_min, 3),
        "layer_rel_min": round(min(layer_rels), 6),
        "layer_rel_max": round(max(layer_rels), 6),
        "layer_rels": [round(x, 6) for x in layer_rels],
        "elapsed_s": round(elapsed, 1),
    }
    print(
        f"[{spec.name:20s}] drop={res['train_loss_drop_pct']:+6.2f}% | "
        f"drift={res['holdout_drift']:.4f} | cos={res['holdout_cos']:.4f} | "
        f"L/D={res['L_over_D']:.3f} | erank={res['erank_all']:.2f}({res['erank_late_28_41']:.2f}) | "
        f"sub={res['sub_align_pct']:.2f}% | L41_sc={res['l41_super_pct']:.2f}%(base {res['l41_base_super_pct']:.2f}%) | "
        f"rel={res['rel_max_min']:.2f}x | {res['elapsed_s']:.0f}s",
        flush=True,
    )
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--rms_stats", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--seed", type=int, default=20261211)
    p.add_argument("--arms", default="all")
    args = p.parse_args()

    from library.models.moss_image.weights import load_moss_transformer

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    print(f"[MOSS A/B] Loading transformer from {args.model} ...", flush=True)
    dit = load_moss_transformer(args.model, dtype=dtype, device=device)
    dit.eval()
    dit.requires_grad_(False)
    for layer in dit.layers:
        layer.gradient_checkpointing = True

    samples = _load_moss_samples(args.cache_dir, device, dtype)
    train_samples = samples[:2]
    holdout_samples = samples[2:4]
    eval_sigmas = [0.2, 0.4, 0.6, 0.8]

    base_linears: dict[str, nn.Linear] = {}
    for l_idx, layer in enumerate(dit.layers):
        for proj_name in ("q", "k", "v", "o"):
            base_linears[f"layers.{l_idx}.proj.{proj_name}"] = layer.proj[proj_name]

    rms_sd = load_file(args.rms_stats)
    geom = _precompute_base_geometry(base_linears, rms_sd, top_k_svd=16)

    print("[MOSS A/B] Evaluating base model on fixed train & holdout grids ...", flush=True)
    base_train_loss, _ = _eval_fixed_grid(dit, train_samples, eval_sigmas, seed=args.seed + 500)
    base_holdout_loss, base_holdout_preds = _eval_fixed_grid(dit, holdout_samples, eval_sigmas, seed=args.seed + 700)
    print(f"[MOSS A/B] Base train_loss={base_train_loss:.5f}, holdout_loss={base_holdout_loss:.5f}", flush=True)

    all_arms = [
        ArmSpec("B0_baseline", lr=1e-4),
        ArmSpec("B0_half_lr", lr=5e-5),
        ArmSpec("E1_chan_local_a05", lr=1e-4, channel_alpha=0.5, channel_global_norm=False),
        ArmSpec("U1a_global_eq_a05", lr=1e-4, channel_alpha=0.5, channel_global_norm=True),
        ArmSpec("U1b_tuned_eq_spec", lr=1e-4, channel_alpha=0.5, channel_global_norm=True, spectral_eq_beta=0.5),
        ArmSpec("U2_subspace_only", lr=1e-4, subspace_proj=True),
        ArmSpec("U3_full_stack", lr=1e-4, channel_alpha=0.5, channel_global_norm=True, spectral_eq_beta=0.5, subspace_proj=True),
        ArmSpec("U1c_true_eq_w05", lr=1e-4, channel_alpha=0.5, channel_global_norm=False, layer_wfrob_power=0.5, spectral_eq_beta=0.35),
        ArmSpec("U1d_true_eq_w10", lr=1e-4, channel_alpha=0.5, channel_global_norm=False, layer_wfrob_power=1.0, spectral_eq_beta=0.35),
    ]
    if args.arms != "all":
        want = set(args.arms.split(","))
        all_arms = [a for a in all_arms if a.name in want]

    results = []
    out_json = os.path.join(args.out_dir, "moss_ab_results.json")
    for spec in all_arms:
        res = run_arm(
            dit=dit,
            base_linears=base_linears,
            geom=geom,
            spec=spec,
            train_samples=train_samples,
            holdout_samples=holdout_samples,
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

    print(f"\n[MOSS A/B] Completed {len(results)} arms. Saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
