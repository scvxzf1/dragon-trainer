"""Five-family channel input statistics calibration CLI for energy equalization.

Reads only preprocessed disk latent/TE caches and the base DiT (never loads
TE or VAE weights). Hooks the exact plain-LoRA target ``nn.Linear`` layers
for the requested family, accumulates streaming per-input-channel RMS or
mean-absolute magnitude in FP32 on CPU, and writes a safetensors file stamped
with ``ss_model_family`` and ``stat_kind`` compatible with
``networks.lora_anima.factory._load_channel_scales``.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from library.models.family_registry import dispatch_model_family
from library.training.flow_step import mix_latents
from networks.lora_anima.config import _DEFAULT_EXCLUDE
from networks.lora_anima.energy_eq import compute_safe_channel_scales
from networks.lora_anima.targeting import (
    collect_lora_target_candidates,
    compile_lora_target_patterns,
)

FAMILIES = ("anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image")
STAT_KINDS = ("rms", "mean_abs")
_DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


@dataclass(frozen=True)
class CachedSample:
    stem: str
    latent_path: Path
    te_path: Path
    latent_shape: tuple[int, ...]
    te_kind: str


def _parse_sigmas(raw: str) -> list[float]:
    sigmas: list[float] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        val = float(token)
        if not (0.0 <= val <= 1.0) or not np.isfinite(val):
            raise ValueError(f"sigma must be finite and in [0, 1], got {token!r}")
        sigmas.append(val)
    if not sigmas:
        raise ValueError("at least one sigma value is required")
    return sigmas


def _sidecar_spec(family: str) -> tuple[str, str, tuple[str, ...]]:
    """Return (latent_suffix, stem_regex, candidate_te_suffixes) for a family."""
    return dispatch_model_family(
        family,
        operation="channel stats cache schema",
        handlers={
            "anima": lambda: ("_anima.npz", r"_\d+x\d+_anima\.npz$", ("_anima_te.safetensors",)),
            "krea2_raw": lambda: ("_anima.npz", r"_\d+x\d+_anima\.npz$", ("_krea2_te.safetensors",)),
            "z_image": lambda: ("_z_image.npz", r"_\d+x\d+_z_image\.npz$", ("_z_image_te.safetensors",)),
            "qwen_image_2_1": lambda: (
                "_qwen_image_2_1.npz",
                r"_\d+x\d+_qwen_image_2_1\.npz$",
                ("_qwen_image_2_1_te.safetensors",),
            ),
            "moss_image": lambda: (
                "_moss_image.npz",
                r"_\d+x\d+_moss_image\.npz$",
                ("_moss_image_te_bf16.safetensors", "_moss_image_te_nf4.safetensors"),
            ),
        },
    )()


def _load_latent_array(npz_path: Path) -> np.ndarray:
    with np.load(npz_path) as data:
        keys = [k for k in data.files if k.startswith("latents")]
        if not keys:
            raise ValueError(f"No latents* array found in {npz_path}")
        return np.asarray(data[keys[0]])


def discover_cached_samples(
    family: str,
    cache_dir: str | Path,
    *,
    limit: int = 4,
) -> list[CachedSample]:
    """Discover paired latent/TE cache files using the exact family schema."""
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")
    cache_root = Path(cache_dir)
    if not cache_root.is_dir():
        raise FileNotFoundError(f"cache_dir does not exist: {cache_root}")
    lat_suffix, stem_re, te_suffixes = _sidecar_spec(family)
    npz_paths = sorted(glob.glob(str(cache_root / f"*{lat_suffix}")))
    if not npz_paths:
        raise FileNotFoundError(f"No *{lat_suffix} files found in {cache_root}")

    samples: list[CachedSample] = []
    for raw_path in npz_paths[:limit]:
        lat_path = Path(raw_path)
        stem = re.sub(stem_re, "", lat_path.name)
        te_path = None
        te_kind = ""
        for suffix in te_suffixes:
            candidate = cache_root / f"{stem}{suffix}"
            if candidate.is_file():
                te_path = candidate
                te_kind = suffix
                break
        if te_path is None:
            expected = " or ".join(f"{stem}{s}" for s in te_suffixes)
            raise FileNotFoundError(f"Missing TE cache for {stem} (expected {expected})")
        lat_arr = _load_latent_array(lat_path)
        samples.append(
            CachedSample(
                stem=stem,
                latent_path=lat_path,
                te_path=te_path,
                latent_shape=tuple(int(d) for d in lat_arr.shape),
                te_kind=te_kind,
            )
        )
    return samples


def _family_target_kwargs(family: str) -> dict:
    """Reuse the live family LoRA target kwargs without duplicating regexes."""
    from networks.lora_anima.network import LoRANetwork

    def _anima() -> dict:
        return {
            "unet_target_replace_modules": list(LoRANetwork.ANIMA_TARGET_REPLACE_MODULE),
            "exclude_patterns": [],
            "include_patterns": None,
        }

    def _krea2() -> dict:
        from library.models.krea2_raw.lora_targets import krea2_target_kwargs

        return krea2_target_kwargs()

    def _z_image() -> dict:
        from library.models.z_image.lora_targets import z_image_target_kwargs

        return z_image_target_kwargs()

    def _qwen() -> dict:
        from library.models.qwen_image_2_1.lora_targets import qwen_image_2_1_target_kwargs

        return qwen_image_2_1_target_kwargs()

    def _moss() -> dict:
        from library.models.moss_image.lora_targets import moss_image_target_kwargs

        return moss_image_target_kwargs()

    return dispatch_model_family(
        family,
        operation="channel stats target specification",
        handlers={
            "anima": _anima,
            "krea2_raw": _krea2,
            "z_image": _z_image,
            "qwen_image_2_1": _qwen,
            "moss_image": _moss,
        },
    )()


def match_target_linears(model: nn.Module, family: str) -> dict[str, nn.Linear]:
    """Return ``{lora_unet_key: nn.Linear}`` matching live plain-LoRA targets."""
    spec = _family_target_kwargs(family)
    excludes = list(spec.get("exclude_patterns") or []) + [_DEFAULT_EXCLUDE]
    includes = spec.get("include_patterns")
    candidates = collect_lora_target_candidates(
        root_module=model,
        prefix="lora_unet",
        target_replace_modules=spec.get("unet_target_replace_modules"),
        exclude_patterns=compile_lora_target_patterns(excludes),
        include_patterns=compile_lora_target_patterns(includes),
        is_unet=True,
        layer_start=None,
        layer_end=None,
        modules_dim=None,
        modules_alpha=None,
        reg_dims=None,
        reg_alphas=None,
        default_dim=16,
        lora_dim=16,
        alpha=16.0,
    )
    matched: dict[str, nn.Linear] = {}
    for cand in candidates:
        if isinstance(cand.child_module, nn.Linear):
            matched[cand.lora_name] = cand.child_module
    if not matched:
        raise ValueError(f"No plain-LoRA target nn.Linear modules matched for family={family!r}")
    return matched


def _load_te_dict(path: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return {k: handle.get_tensor(k) for k in handle.keys()}


def _load_sample_tensors(family: str, sample: CachedSample) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    lat = torch.from_numpy(_load_latent_array(sample.latent_path))
    if lat.ndim != 3:
        raise ValueError(f"Expected 3D latent [C,H,W] in {sample.latent_path}, got {tuple(lat.shape)}")
    te_sd = _load_te_dict(sample.te_path)
    return lat.unsqueeze(0), te_sd


def _run_family_forward(
    family: str,
    model: nn.Module,
    noisy_4d: torch.Tensor,
    te_sd: Mapping[str, torch.Tensor],
    sigma: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Invoke the live family forward boundary with explicit 4D/5D shapes."""
    if family == "anima":
        prompt = te_sd["crossattn_emb"].unsqueeze(0).to(device=device, dtype=dtype)
        pad_mask = te_sd.get("t5_attn_mask")
        if pad_mask is not None:
            pad_mask = pad_mask.unsqueeze(0).to(device=device)
        else:
            pad_mask = torch.ones(prompt.shape[:2], device=device, dtype=torch.int32)
        noisy_5d = noisy_4d.unsqueeze(2)
        return model(noisy_5d, sigma.to(dtype), prompt, padding_mask=pad_mask)
    if family == "krea2_raw":
        from library.models.krea2_raw.family import forward_for_loss

        hiddens = te_sd["hiddens"].unsqueeze(0).to(device=device, dtype=dtype)
        mask = te_sd["mask"].unsqueeze(0).to(device=device, dtype=torch.bool)
        return forward_for_loss(model, noisy_4d.unsqueeze(2), (hiddens, mask), sigma)
    if family == "z_image":
        from library.models.z_image.family import forward_for_loss

        hiddens = te_sd["hiddens"].to(device=device, dtype=dtype)
        if "mask" in te_sd:
            valid = te_sd["mask"].to(device=device, dtype=torch.bool)
            if valid.any() and not valid.all():
                hiddens = hiddens[valid]
        return forward_for_loss(model, noisy_4d.unsqueeze(2), [hiddens], sigma)
    if family == "qwen_image_2_1":
        from library.models.qwen_image_2_1.family import forward_for_loss

        hiddens = te_sd["hiddens"].unsqueeze(0).to(device=device, dtype=dtype)
        mask = te_sd["mask"].unsqueeze(0).to(device=device, dtype=torch.bool)
        return forward_for_loss(model, noisy_4d, hiddens, mask, sigma)
    if family == "moss_image":
        from library.models.moss_image.family import forward_for_loss

        hiddens = te_sd["hiddens"].unsqueeze(0).to(device=device, dtype=dtype)
        mask = te_sd["mask"].unsqueeze(0).to(device=device, dtype=torch.bool)
        return forward_for_loss(model, noisy_4d, (hiddens, mask), sigma)
    raise ValueError(f"Unsupported family: {family!r}")


def _load_family_dit(family: str, model_path: str, *, dtype: torch.dtype, device: torch.device) -> nn.Module:
    def _anima() -> nn.Module:
        from library.anima.weights import load_anima_model

        return load_anima_model(
            device=device,
            dit_path=model_path,
            attn_mode="torch",
            loading_device="cpu",
            dit_weight_dtype=dtype,
        )

    def _krea2() -> nn.Module:
        from library.models.krea2_raw.weights import load_krea2_dit

        return load_krea2_dit(model_path, device=device, dtype=dtype, eval=True)

    def _z_image() -> nn.Module:
        from library.models.z_image.weights import load_z_image_transformer

        return load_z_image_transformer(model_path, dtype=dtype, device=device)

    def _qwen() -> nn.Module:
        from library.models.qwen_image_2_1.weights import load_qwen_image_2_1_transformer

        return load_qwen_image_2_1_transformer(model_path, dtype=dtype, device=device)

    def _moss() -> nn.Module:
        from library.models.moss_image.weights import load_moss_transformer

        return load_moss_transformer(model_path, dtype=dtype, device=device)

    model = dispatch_model_family(
        family,
        operation="channel stats DiT loader",
        handlers={
            "anima": _anima,
            "krea2_raw": _krea2,
            "z_image": _z_image,
            "qwen_image_2_1": _qwen,
            "moss_image": _moss,
        },
    )()
    model.eval()
    return model


def compute_channel_stats_from_hooks(
    sums: Mapping[str, torch.Tensor],
    counts: Mapping[str, int],
    *,
    stat_kind: str,
) -> dict[str, torch.Tensor]:
    """Finalize streaming FP32 channel accumulators into finite non-negative vectors."""
    if stat_kind not in STAT_KINDS:
        raise ValueError(f"stat_kind must be one of {STAT_KINDS}, got {stat_kind!r}")
    stats: dict[str, torch.Tensor] = {}
    for key in sorted(sums):
        count = int(counts.get(key, 0))
        if count <= 0:
            raise ValueError(f"Target {key} received zero input tokens during calibration")
        mean_val = sums[key].float() / float(count)
        vec = mean_val.sqrt() if stat_kind == "rms" else mean_val
        vec = vec.contiguous()
        if not torch.isfinite(vec).all() or (vec < 0).any():
            raise ValueError(f"Non-finite or negative channel stats computed for {key}")
        # Smoke-check compatibility with EnergyEq safe scaling formula.
        _ = compute_safe_channel_scales(vec, 0.5)
        stats[key] = vec
    return stats


@torch.no_grad()
def calibrate_model(
    model: nn.Module,
    family: str,
    samples: Sequence[CachedSample],
    *,
    sigmas: Sequence[float] = (0.25, 0.5, 0.75),
    stat_kind: str = "rms",
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    forward_fn: Callable | None = None,
) -> dict[str, torch.Tensor]:
    """Run forward-only calibration over cached samples and return per-target vectors."""
    if stat_kind not in STAT_KINDS:
        raise ValueError(f"stat_kind must be one of {STAT_KINDS}, got {stat_kind!r}")
    targets = match_target_linears(model, family)
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks = []
    runner = forward_fn or _run_family_forward

    def _make_hook(lora_key: str):
        def _hook(_mod, inputs):
            x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            reduced = (x * x).sum(dim=0).cpu() if stat_kind == "rms" else x.abs().sum(dim=0).cpu()
            if lora_key not in sums:
                sums[lora_key] = reduced
                counts[lora_key] = int(x.shape[0])
            else:
                sums[lora_key].add_(reduced)
                counts[lora_key] += int(x.shape[0])

        return _hook

    try:
        for lora_key, module in targets.items():
            hooks.append(module.register_forward_pre_hook(_make_hook(lora_key)))

        gen = torch.Generator(device=device).manual_seed(int(seed))
        for sample in samples:
            lat_4d_cpu, te_sd = _load_sample_tensors(family, sample)
            lat_4d = lat_4d_cpu.to(device=device, dtype=dtype)
            for s_val in sigmas:
                noise = torch.randn(lat_4d.shape, generator=gen, device=device, dtype=dtype)
                sigma = torch.tensor([float(s_val)], device=device, dtype=torch.float32)
                noisy_4d = mix_latents(lat_4d, noise, sigma).to(dtype=dtype)
                runner(family, model, noisy_4d, te_sd, sigma, device=device, dtype=dtype)
    finally:
        for handle in hooks:
            handle.remove()

    missing = sorted(set(targets) - set(sums))
    if missing:
        raise RuntimeError(f"Targets never executed during calibration ({len(missing)}): {missing[:5]}")
    return compute_channel_stats_from_hooks(sums, counts, stat_kind=stat_kind)


def save_channel_stats(
    stats: Mapping[str, torch.Tensor],
    out_path: str | Path,
    *,
    family: str,
    stat_kind: str,
    samples: int,
    sigmas: Sequence[float],
    overwrite: bool = False,
) -> tuple[str, dict[str, str]]:
    """Save stamped channel stats safetensors, refusing overwrite unless requested."""
    dest = Path(out_path)
    if dest.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file without --overwrite: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "ss_model_family": str(family),
        "stat_kind": str(stat_kind),
        "samples": str(int(samples)),
        "sigmas": ",".join(f"{float(s):g}" for s in sigmas),
    }
    tensors = {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in sorted(stats.items())}
    save_file(tensors, str(dest), metadata=metadata)
    sha12 = hashlib.sha256(dest.read_bytes()).hexdigest()[:12]
    return sha12, metadata


def _summarize_stats(stats: Mapping[str, torch.Tensor]) -> dict[str, float]:
    mins = [float(v.min().item()) for v in stats.values()]
    maxs = [float(v.max().item()) for v in stats.values()]
    meds = [float(v.median().item()) for v in stats.values()]
    return {
        "min_stat": min(mins),
        "max_stat": max(maxs),
        "median_stat": float(np.median(meds)),
    }


_BLOCK_LIST_ATTRS = ("blocks", "layers", "transformer_blocks", "context_refiner", "noise_refiner")


def enable_sequential_block_offload(model: nn.Module, device: torch.device) -> list:
    """Keep transformer blocks on CPU and stream one block at a time to ``device``.

    Allows calibrating models larger than VRAM (e.g. Krea-2 13B / Qwen 2.1 14B
    BF16) without modifying training block-swap machinery.
    """
    block_ids: set[int] = set()
    offloaded: list[nn.Module] = []
    for attr in _BLOCK_LIST_ATTRS:
        container = getattr(model, attr, None)
        if isinstance(container, nn.ModuleList):
            block_ids.add(id(container))
            for block in container:
                offloaded.append(block)
    if not offloaded:
        raise ValueError("No top-level block ModuleList found for --cpu-offload-blocks")

    for name, child in model.named_children():
        if id(child) not in block_ids:
            child.to(device)
    for mod_name, param in model.named_parameters(recurse=False):
        param.data = param.data.to(device)
    for buf_name, buf in model.named_buffers(recurse=False):
        buf.data = buf.data.to(device)

    handles = []
    for block in offloaded:
        def _pre(mod, _inputs):
            mod.to(device)

        def _post(mod, _inputs, _outputs):
            mod.to("cpu")

        handles.append(block.register_forward_pre_hook(_pre, prepend=True))
        handles.append(block.register_forward_hook(_post))
    return handles


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument("--model-path", required=True, help="Base DiT safetensors file or model directory")
    parser.add_argument("--cache-dir", required=True, help="Directory with family-isolated latent/TE caches")
    parser.add_argument("--out", required=True, help="Output .safetensors path")
    parser.add_argument("--stat-kind", default="rms", choices=STAT_KINDS)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--sigmas", default="0.25,0.5,0.75")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bf16", choices=tuple(_DTYPE_MAP))
    parser.add_argument("--audit-json", default=None, help="Optional JSON summary path")
    parser.add_argument("--cpu-offload-blocks", action="store_true", help="Stream one DiT block at a time to --device (for models larger than VRAM)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Discover and validate caches without loading weights")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    args = _build_parser().parse_args(argv)
    sigmas = _parse_sigmas(args.sigmas)
    samples = discover_cached_samples(args.family, args.cache_dir, limit=args.limit)

    if args.dry_run:
        summary = {
            "dry_run": True,
            "family": args.family,
            "stat_kind": args.stat_kind,
            "model_path": args.model_path,
            "cache_dir": args.cache_dir,
            "out": args.out,
            "samples": len(samples),
            "sigmas": sigmas,
            "matched_files": [
                {
                    "stem": s.stem,
                    "latent": s.latent_path.name,
                    "latent_shape": list(s.latent_shape),
                    "te": s.te_path.name,
                }
                for s in samples
            ],
        }
        if args.audit_json:
            audit_path = Path(args.audit_json)
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0

    out_path = Path(args.out)
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file without --overwrite: {out_path}")

    device = torch.device(args.device)
    dtype = _DTYPE_MAP[args.dtype]
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    load_device = torch.device("cpu") if args.cpu_offload_blocks else device
    model = _load_family_dit(args.family, args.model_path, dtype=dtype, device=load_device)
    offload_handles = []
    try:
        if args.cpu_offload_blocks:
            offload_handles = enable_sequential_block_offload(model, device)
        stats = calibrate_model(
            model,
            args.family,
            samples,
            sigmas=sigmas,
            stat_kind=args.stat_kind,
            seed=args.seed,
            device=device,
            dtype=dtype,
        )
    finally:
        for handle in offload_handles:
            handle.remove()
    sha12, metadata = save_channel_stats(
        stats,
        out_path,
        family=args.family,
        stat_kind=args.stat_kind,
        samples=len(samples),
        sigmas=sigmas,
        overwrite=args.overwrite,
    )
    audit = {
        "family": args.family,
        "stat_kind": args.stat_kind,
        "out": str(out_path.resolve()),
        "sha12": sha12,
        "keys": len(stats),
        "samples": len(samples),
        "sigmas": sigmas,
        "metadata": metadata,
        **_summarize_stats(stats),
        "elapsed_s": round(time.time() - t0, 2),
    }
    if device.type == "cuda":
        audit["allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 2)
        audit["reserved_mib"] = round(torch.cuda.max_memory_reserved(device) / 2**20, 2)
    if args.audit_json:
        audit_path = Path(args.audit_json)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
