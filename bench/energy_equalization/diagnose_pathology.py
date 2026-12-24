#!/usr/bin/env python3
"""Diagnose activation super-channels and weight spectral structure in MOSS-Image and Anima."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file


def _effective_rank_from_sv(s: torch.Tensor) -> float:
    s = s.float().clamp_min(0.0)
    e = s * s
    total = float(e.sum().item())
    if total <= 0.0:
        return 0.0
    p = (e / total).clamp_min(1e-12)
    entropy = float(-(p * p.log()).sum().item())
    return math.exp(entropy)


def _load_moss_samples(cache_dir: str, device: torch.device, dtype: torch.dtype):
    npz_files = sorted(glob.glob(os.path.join(cache_dir, "*_moss_image.npz")))
    if not npz_files:
        raise FileNotFoundError(f"No *_moss_image.npz found in {cache_dir}")
    samples = []
    for npz_path in npz_files:
        base = os.path.basename(npz_path)
        stem = re.sub(r"_\d+x\d+_moss_image\.npz$", "", base)
        te_path = os.path.join(cache_dir, f"{stem}_moss_image_te_bf16.safetensors")
        if not os.path.isfile(te_path):
            te_path = os.path.join(cache_dir, f"{stem}_moss_image_te_nf4.safetensors")
        if not os.path.isfile(te_path):
            raise FileNotFoundError(f"Missing TE cache for {stem}")
        z = np.load(npz_path)
        lat_key = [k for k in z.files if k.startswith("latents")][0]
        lat = torch.from_numpy(z[lat_key]).unsqueeze(0).to(device=device, dtype=dtype)
        te_sd = load_file(te_path)
        hiddens = te_sd["hiddens"].unsqueeze(0).to(device=device, dtype=dtype)
        mask = torch.ones((1, hiddens.shape[1]), dtype=torch.bool, device=device)
        samples.append((stem, lat, hiddens, mask))
    return samples


def _load_anima_samples(inputs_path: str, device: torch.device, dtype: torch.dtype):
    sd = load_file(inputs_path)
    # heldout-4200-inputs.safetensors style or directory
    return sd


@torch.no_grad()
def analyze_moss(model_path: str, cache_dir: str, out_dir: str, sigmas: list[float]):
    from library.models.moss_image.weights import load_moss_transformer
    from library.models.moss_image.family import forward_for_loss
    from library.training.flow_step import mix_latents

    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    print(f"[MOSS] Loading transformer from {model_path} ...", flush=True)
    dit = load_moss_transformer(model_path, dtype=dtype, device=device)
    dit.eval()
    samples = _load_moss_samples(cache_dir, device, dtype)
    print(f"[MOSS] Loaded {len(samples)} cached samples, running {len(sigmas)} sigmas ...", flush=True)

    # Hook all proj.{q,k,v,o,ffn_up_gate,ffn_down} in layers.0..41
    in_abs_sum: dict[str, torch.Tensor] = {}
    in_sq_sum: dict[str, torch.Tensor] = {}
    in_max: dict[str, torch.Tensor] = {}
    in_count: dict[str, int] = defaultdict(int)
    out_sq_sum: dict[str, torch.Tensor] = {}
    out_count: dict[str, int] = defaultdict(int)

    hooks = []
    target_linears: dict[str, nn.Linear] = {}
    for name, mod in dit.named_modules():
        if isinstance(mod, nn.Linear) and re.match(r"^layers\.\d+\.proj\.(q|k|v|o|ffn_up_gate|ffn_down)$", name):
            target_linears[name] = mod

            def _make_hook(mod_name: str):
                def _hook(_m, inputs, output):
                    x = inputs[0].detach().float()
                    x2 = x.reshape(-1, x.shape[-1])
                    abs_x = x2.abs()
                    if mod_name not in in_abs_sum:
                        in_abs_sum[mod_name] = abs_x.sum(dim=0).cpu()
                        in_sq_sum[mod_name] = (x2 * x2).sum(dim=0).cpu()
                        in_max[mod_name] = abs_x.amax(dim=0).cpu()
                    else:
                        in_abs_sum[mod_name] += abs_x.sum(dim=0).cpu()
                        in_sq_sum[mod_name] += (x2 * x2).sum(dim=0).cpu()
                        in_max[mod_name] = torch.maximum(in_max[mod_name], abs_x.amax(dim=0).cpu())
                    in_count[mod_name] += int(x2.shape[0])

                    y = output.detach().float()
                    y2 = y.reshape(-1, y.shape[-1])
                    if mod_name not in out_sq_sum:
                        out_sq_sum[mod_name] = (y2 * y2).sum(dim=0).cpu()
                    else:
                        out_sq_sum[mod_name] += (y2 * y2).sum(dim=0).cpu()
                    out_count[mod_name] += int(y2.shape[0])

                return _hook

            hooks.append(mod.register_forward_hook(_make_hook(name)))

    gen = torch.Generator(device=device).manual_seed(20261211)
    for stem, lat, hiddens, mask in samples:
        for s_val in sigmas:
            noise = torch.randn(lat.shape, generator=gen, device=device, dtype=lat.dtype)
            sigma = torch.tensor([s_val], device=device, dtype=torch.float32)
            noisy = mix_latents(lat, noise, sigma).to(dtype)
            _ = forward_for_loss(dit, noisy, (hiddens, mask), sigma)

    for h in hooks:
        h.remove()

    # Compute per-module stats + channel stats safetensors
    channel_stats_sd: dict[str, torch.Tensor] = {}
    channel_rms_sd: dict[str, torch.Tensor] = {}
    per_layer_summary = {}
    all_mod_stats = {}

    for name, mod in sorted(target_linears.items()):
        cnt = max(1, in_count[name])
        mean_abs = in_abs_sum[name] / cnt
        rms_in = (in_sq_sum[name] / cnt).sqrt()
        rms_out = (out_sq_sum[name] / max(1, out_count[name])).sqrt()
        max_abs = in_max[name]

        med = float(mean_abs.median().item())
        dom = float(mean_abs.max().item() / max(med, 1e-12))
        top_idx = int(mean_abs.argmax().item())
        p2m = float(max_abs[top_idx].item() / max(float(mean_abs[top_idx].item()), 1e-12))

        # Input energy concentration
        in_e = rms_in * rms_in
        in_e_tot = float(in_e.sum().item())
        top1_in_share = float(in_e.max().item() / max(in_e_tot, 1e-12))
        top5_in_vals, top5_in_idx = torch.topk(in_e, k=min(5, in_e.numel()))
        top5_in_share = float(top5_in_vals.sum().item() / max(in_e_tot, 1e-12))

        # Output energy concentration
        out_e = rms_out * rms_out
        out_e_tot = float(out_e.sum().item())
        top1_out_share = float(out_e.max().item() / max(out_e_tot, 1e-12))
        top5_out_vals, top5_out_idx = torch.topk(out_e, k=min(5, out_e.numel()))
        top5_out_share = float(top5_out_vals.sum().item() / max(out_e_tot, 1e-12))

        # Base weight analysis
        W = mod.weight.detach().float().cpu()
        w_frob = float(W.norm().item())
        w_col_e = (W * W).sum(dim=0)
        w_row_e = (W * W).sum(dim=1)
        w_tot_e = float(w_col_e.sum().item())
        w_super_in_share = float(w_col_e[top5_in_idx].sum().item() / max(w_tot_e, 1e-12))
        w_super_out_share = float(w_row_e[top5_out_idx].sum().item() / max(w_tot_e, 1e-12))

        # Save channel stats keyed by LoRA name (lora_unet_layers_0_proj_q)
        lora_key = "lora_unet_" + name.replace(".", "_")
        channel_stats_sd[lora_key] = mean_abs.contiguous()
        channel_rms_sd[lora_key] = rms_in.contiguous()

        m = re.match(r"^layers\.(\d+)\.proj\.(.+)$", name)
        layer_idx = int(m.group(1))
        proj_name = m.group(2)

        stat = {
            "layer": layer_idx,
            "proj": proj_name,
            "in_dom_max_over_med": round(dom, 3),
            "in_top1_idx": top_idx,
            "in_top1_p2m": round(p2m, 3),
            "in_rms_mean": round(float(rms_in.mean().item()), 4),
            "in_rms_norm": round(float(in_e_tot ** 0.5), 4),
            "in_top1_energy_share": round(top1_in_share, 5),
            "in_top5_energy_share": round(top5_in_share, 5),
            "in_top5_idx": [int(i) for i in top5_in_idx.tolist()],
            "out_top1_energy_share": round(top1_out_share, 5),
            "out_top5_energy_share": round(top5_out_share, 5),
            "out_top5_idx": [int(i) for i in top5_out_idx.tolist()],
            "w_frob": round(w_frob, 4),
            "w_super_in5_share": round(w_super_in_share, 5),
            "w_super_out5_share": round(w_super_out_share, 5),
        }
        all_mod_stats[name] = stat
        per_layer_summary.setdefault(layer_idx, {})[proj_name] = stat

    save_file(channel_stats_sd, os.path.join(out_dir, "moss_channel_mean_abs.safetensors"))
    save_file(channel_rms_sd, os.path.join(out_dir, "moss_channel_rms.safetensors"))

    # Print key findings
    print("\n=== MOSS-Image Layer Profile (q/k/v/o attention projections) ===")
    print(f"{'Layer':>5} | {'q_dom':>7} | {'q_inT5%':>7} | {'o_dom':>7} | {'o_outT5%':>8} | {'q_inRMS':>8} | {'o_W_frob':>8} | {'q_top1_ch':>9}")
    for l_idx in sorted(per_layer_summary.keys()):
        if l_idx in (0, 1, 5, 10, 15, 20, 25, 28, 32, 36, 38, 39, 40, 41):
            qs = per_layer_summary[l_idx]["q"]
            os_ = per_layer_summary[l_idx]["o"]
            print(
                f"L{l_idx:02d}   | {qs['in_dom_max_over_med']:7.2f} | "
                f"{100*qs['in_top5_energy_share']:6.2f}% | {os_['in_dom_max_over_med']:7.2f} | "
                f"{100*os_['out_top5_energy_share']:7.2f}% | {qs['in_rms_norm']:8.2f} | "
                f"{os_['w_frob']:8.2f} | ch{qs['in_top1_idx']:<4d}(p2m={qs['in_top1_p2m']:.1f})"
            )

    # Specifically inspect L41
    print("\n=== MOSS-Image L41 Detailed Super-Channel Profile ===")
    for p in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
        st = per_layer_summary[41][p]
        print(
            f"L41.{p:11s}: dom={st['in_dom_max_over_med']:6.2f}x | "
            f"in_T1={100*st['in_top1_energy_share']:5.2f}% in_T5={100*st['in_top5_energy_share']:5.2f}% {st['in_top5_idx']} | "
            f"out_T1={100*st['out_top1_energy_share']:5.2f}% out_T5={100*st['out_top5_energy_share']:5.2f}% {st['out_top5_idx']} | "
            f"W_in5={100*st['w_super_in5_share']:5.2f}% W_out5={100*st['w_super_out5_share']:5.2f}%"
        )

    out_json = os.path.join(out_dir, "moss_base_pathology.json")
    with open(out_json, "w") as f:
        json.dump(all_mod_stats, f, indent=2)
    print(f"\n[MOSS] Wrote {out_json} and channel stats safetensors.")


@torch.no_grad()
def analyze_anima(model_path: str, inputs_path: str, out_dir: str, sigmas: list[float]):
    from library.anima import weights as anima_weights
    from library.training.flow_step import mix_latents

    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    print(f"[Anima] Loading DiT from {model_path} ...", flush=True)
    dit = anima_weights.load_anima_model(
        device=device,
        dit_path=model_path,
        attn_mode="torch",
        loading_device=device,
        dit_weight_dtype=dtype,
    )
    dit.eval()

    sd = load_file(inputs_path)
    lat = sd["latents"].to(device=device, dtype=dtype)
    prompt = sd["prompt"].to(device=device, dtype=dtype)

    in_abs_sum: dict[str, torch.Tensor] = {}
    in_sq_sum: dict[str, torch.Tensor] = {}
    in_max: dict[str, torch.Tensor] = {}
    in_count: dict[str, int] = defaultdict(int)
    out_sq_sum: dict[str, torch.Tensor] = {}
    out_count: dict[str, int] = defaultdict(int)

    hooks = []
    target_linears: dict[str, nn.Linear] = {}
    for name, mod in dit.named_modules():
        if isinstance(mod, nn.Linear) and re.match(r"^blocks\.\d+\.", name):
            target_linears[name] = mod

            def _make_hook(mod_name: str):
                def _hook(_m, inputs, output):
                    x = inputs[0].detach().float()
                    x2 = x.reshape(-1, x.shape[-1])
                    abs_x = x2.abs()
                    if mod_name not in in_abs_sum:
                        in_abs_sum[mod_name] = abs_x.sum(dim=0).cpu()
                        in_sq_sum[mod_name] = (x2 * x2).sum(dim=0).cpu()
                        in_max[mod_name] = abs_x.amax(dim=0).cpu()
                    else:
                        in_abs_sum[mod_name] += abs_x.sum(dim=0).cpu()
                        in_sq_sum[mod_name] += (x2 * x2).sum(dim=0).cpu()
                        in_max[mod_name] = torch.maximum(in_max[mod_name], abs_x.amax(dim=0).cpu())
                    in_count[mod_name] += int(x2.shape[0])

                    y = output.detach().float()
                    y2 = y.reshape(-1, y.shape[-1])
                    if mod_name not in out_sq_sum:
                        out_sq_sum[mod_name] = (y2 * y2).sum(dim=0).cpu()
                    else:
                        out_sq_sum[mod_name] += (y2 * y2).sum(dim=0).cpu()
                    out_count[mod_name] += int(y2.shape[0])

                return _hook

            hooks.append(mod.register_forward_hook(_make_hook(name)))

    B, _, _, H, W = lat.shape
    padding_mask = torch.zeros((B, 1, H, W), device=device, dtype=dtype)
    gen = torch.Generator(device=device).manual_seed(20261211)
    for s_val in sigmas:
        noise = torch.randn(lat.shape, generator=gen, device=device, dtype=lat.dtype)
        sigma = torch.tensor([s_val], device=device, dtype=torch.float32)
        noisy = mix_latents(lat.squeeze(2), noise.squeeze(2), sigma).unsqueeze(2).to(dtype)
        _ = dit(noisy, sigma.to(dtype), prompt, padding_mask=padding_mask)

    for h in hooks:
        h.remove()

    per_block = {}
    all_mod_stats = {}
    for name, mod in sorted(target_linears.items()):
        cnt = max(1, in_count[name])
        mean_abs = in_abs_sum[name] / cnt
        rms_in = (in_sq_sum[name] / cnt).sqrt()
        rms_out = (out_sq_sum[name] / max(1, out_count[name])).sqrt()
        max_abs = in_max[name]
        med = float(mean_abs.median().item())
        dom = float(mean_abs.max().item() / max(med, 1e-12))
        top_idx = int(mean_abs.argmax().item())
        p2m = float(max_abs[top_idx].item() / max(float(mean_abs[top_idx].item()), 1e-12))
        in_e = rms_in * rms_in
        in_e_tot = float(in_e.sum().item())
        top1_in_share = float(in_e.max().item() / max(in_e_tot, 1e-12))
        top5_in_vals, top5_in_idx = torch.topk(in_e, k=min(5, in_e.numel()))
        top5_in_share = float(top5_in_vals.sum().item() / max(in_e_tot, 1e-12))
        out_e = rms_out * rms_out
        out_e_tot = float(out_e.sum().item())
        top5_out_vals, top5_out_idx = torch.topk(out_e, k=min(5, out_e.numel()))
        top5_out_share = float(top5_out_vals.sum().item() / max(out_e_tot, 1e-12))
        W = mod.weight.detach().float().cpu()
        w_frob = float(W.norm().item())

        m = re.match(r"^blocks\.(\d+)\.(.+)$", name)
        b_idx = int(m.group(1))
        sub = m.group(2)
        stat = {
            "block": b_idx,
            "sub": sub,
            "in_dom_max_over_med": round(dom, 3),
            "in_top1_idx": top_idx,
            "in_top1_p2m": round(p2m, 3),
            "in_rms_norm": round(float(in_e_tot ** 0.5), 4),
            "in_top1_energy_share": round(top1_in_share, 5),
            "in_top5_energy_share": round(top5_in_share, 5),
            "in_top5_idx": [int(i) for i in top5_in_idx.tolist()],
            "out_top5_energy_share": round(top5_out_share, 5),
            "w_frob": round(w_frob, 4),
        }
        all_mod_stats[name] = stat
        per_block.setdefault(b_idx, {})[sub] = stat

    print("\n=== Anima Block Profile (self_attn.q_proj / mlp.layer1) ===")
    print(f"{'Block':>5} | {'sa_dom':>7} | {'sa_T5%':>7} | {'sa_inRMS':>8} | {'mlp_dom':>7} | {'mlp_T5%':>7} | {'mlp_inRMS':>9} | {'sa_top1'}")
    for b_idx in sorted(per_block.keys()):
        if b_idx in (0, 1, 2, 5, 10, 14, 17, 20, 24, 25, 26, 27):
            q_key = "self_attn.q_proj" if "self_attn.q_proj" in per_block[b_idx] else "self_attn.qkv_proj"
            m_key = "mlp.layer1"
            qs = per_block[b_idx].get(q_key)
            ms = per_block[b_idx].get(m_key)
            if qs and ms:
                print(
                    f"B{b_idx:02d}   | {qs['in_dom_max_over_med']:7.2f} | "
                    f"{100*qs['in_top5_energy_share']:6.2f}% | {qs['in_rms_norm']:8.2f} | "
                    f"{ms['in_dom_max_over_med']:7.2f} | {100*ms['in_top5_energy_share']:6.2f}% | "
                    f"{ms['in_rms_norm']:9.2f} | ch{qs['in_top1_idx']}(p2m={qs['in_top1_p2m']:.1f})"
                )

    out_json = os.path.join(out_dir, "anima_base_pathology.json")
    with open(out_json, "w") as f:
        json.dump(all_mod_stats, f, indent=2)
    print(f"\n[Anima] Wrote {out_json}.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--family", choices=["moss", "anima"], default="moss")
    p.add_argument("--model", required=True)
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--sigmas", default="0.1,0.3,0.5,0.7,0.9")
    args = p.parse_args()
    sigmas = [float(x) for x in args.sigmas.split(",")]
    if args.family == "moss":
        analyze_moss(args.model, args.cache_dir, args.out_dir, sigmas)
    else:
        analyze_anima(args.model, args.cache_dir, args.out_dir, sigmas)


if __name__ == "__main__":
    main()
