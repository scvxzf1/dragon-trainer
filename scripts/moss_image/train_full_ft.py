#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-device dense MOSS-Image flow matching from offline latent and BF16 text caches.

For a CPU smoke run use --synthetic_dry_run --device cpu --max_steps 4 --output_dir DIR.
Dataset TOML supplies identity settings for one cache root. Training visits all pairs
in sorted order, without the general trainer's sampler or augmentations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library import cache_identity
from library.models.component_loader_utils import (
    is_prequantized_hf_dir,
    read_hf_config,
    resolve_weight_files_in_dir,
)
from library.models.moss_image import triton_ops
from library.models.moss_image.cache_policy import MOSS_MAX_LENGTH, resolve_text_token_cap
from library.models.moss_image.dit import MOSSImageTransformer
from library.models.moss_image.family import forward_for_loss, resolve_moss_sigma_policy, sample_moss_flow
from library.models.moss_image.full_ft_io import (
    WeightDeltaTracker,
    save_moss_full_ft_checkpoint,
    verify_moss_full_ft_checkpoint,
)
from library.models.moss_image.full_ft_optim import (
    BF16AdamWSR,
    MossParamGroups,
    MuonAdamW,
    apply_final_qk_norm_decay_to_one,
    estimate_moss_full_ft_memory,
    partition_moss_full_ft_params,
)
from library.models.moss_image.strategy import MossImageLatentCache, MossImageTextCache
from library.models.moss_image.weights import load_moss_transformer
from library.ops.fusion_config import pack_fusion_enabled, rope_fusion_enabled
from library.training.flow_step import velocity_target

TINY_CONFIG = dict(dim=64, ffn_dim=128, num_heads=2, num_layers=2, text_dim=64, freq_dim=32, latent_channels=128)
_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
_OPTIMIZERS = ("muon_adamw", "bf16_adamw_sr", "adafactor_fp32")
_ENV_KEYS = (
    "DRAGON_DIT_TRITON_FUSION", "MOSS_TRITON_FUSION", "DRAGON_MOSS_HIP_TRITON_FUSION",
    "DRAGON_BW_INT8_BACKEND", "DRAGON_BW_HIP_SHARE_QKV_QUANT", "DRAGON_BW_INT8_FUSE_LORA",
    "DRAGON_BW_INT8_FUSE_LORA_BWD", "DRAGON_BW_HIP_FUSE_NORM_QUANT", "DRAGON_BW_HIP_FUSE_SITU_QUANT",
    "DRAGON_BW_HIP_FUSE_ROPE", "DRAGON_BW_HIP_FUSE_SITU", "DRAGON_BW_HIP_FUSE_RESIDUAL",
    "DRAGON_BW_HIP_SITU_VARIANT", "DRAGON_HIP_FA2_CUSTOMOP",
)
Batch = tuple[Tensor, Tensor, Tensor]
Params = dict[str, nn.Parameter]


def _parser() -> argparse.ArgumentParser:
    """Keep this CLI separate from LoRA defaults and reject abbreviated options."""
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--dit", type=Path, help="Dense local Diffusers transformer or safetensors")
    p.add_argument("--cache_dir", type=Path, help="Root containing paired MOSS latent and BF16 text sidecars")
    p.add_argument("--dataset_config", type=Path, help="TOML identity settings for the selected cache root")
    p.add_argument("--vae", type=Path, help="Local VAE path for identity checks only")
    p.add_argument("--max_token_length", type=int, default=MOSS_MAX_LENGTH)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--output_name", default="moss_full_ft")
    p.add_argument("--optimizer", choices=_OPTIMIZERS, default="muon_adamw")
    p.add_argument("--dtype", choices=_DTYPES, default="bf16")
    p.add_argument("--attn_mode", choices=("torch", "sdpa", "flash"), default="torch")
    p.add_argument("--gradient_checkpointing", choices=("full", "every_other", "off"), default="full")
    freeze = p.add_mutually_exclusive_group()
    freeze.add_argument("--freeze_text_embedder", action="store_true")
    freeze.add_argument("--no_freeze_text_embedder", dest="freeze_text_embedder", action="store_false")
    p.set_defaults(freeze_text_embedder=False)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=4, help="Absolute optimizer step to stop at")
    p.add_argument("--save_every", type=int, default=0, help="Intermediate export interval, 0 for final step only")
    p.add_argument("--save_state", action="store_true", help="Include resumable state at each export")
    p.add_argument("--resume", type=Path, help="Previously published state-step directory")
    p.add_argument("--lr", type=float, help="Default 1e-4, or 1e-2 for visible tiny smoke updates")
    p.add_argument("--adamw_lr", type=float, help="Override AdamW branch LR in muon_adamw")
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--max_grad_norm", type=float, default=1.0, help="0 disables clipping")
    p.add_argument("--timestep_sampling", choices=("uniform", "logit_normal"), default="uniform")
    p.add_argument("--discrete_flow_shift", type=float, default=1.0, help="Both MOSS sampling policies require 1")
    p.add_argument("--final_qk_norm_decay", type=float, default=0.0, help="Per-step pull toward one in [0, 1]")
    p.add_argument("--muon_ns_steps", type=int, default=5)
    p.add_argument("--momentum_dtype", choices=_DTYPES, default="bf16")
    p.add_argument("--state_dtype", choices=_DTYPES, default="bf16")
    p.add_argument("--seed", type=int, default=936)
    p.add_argument("--synthetic_dry_run", action="store_true")
    p.add_argument("--tiny_config", help="JSON object or file overriding synthetic model dimensions")
    p.add_argument("--no_verify_export", action="store_true")
    p.add_argument("--device", help="cpu or cuda[:index], defaults to cpu for synthetic and cuda otherwise")
    return p


def _validate(args: argparse.Namespace) -> None:
    """Reject unsupported data, precision and sampling combinations before allocation."""
    if args.batch_size != 1:
        raise ValueError("batch_size must be 1")
    if args.lr is None:
        args.lr = 1e-2 if args.synthetic_dry_run else 1e-4
    for key in ("max_steps", "grad_accum", "muon_ns_steps"):
        if getattr(args, key) < 1:
            raise ValueError(f"{key} must be positive")
    if args.save_every < 0 or not 0 <= args.seed < 2**64:
        raise ValueError("Invalid save_every or seed")
    for key in ("lr", "adamw_lr", "weight_decay", "max_grad_norm"):
        value = getattr(args, key)
        if value is not None and not 0 <= value <= torch.finfo(torch.float32).max:
            raise ValueError(f"Invalid {key}")
    if args.lr == 0 or args.adamw_lr == 0 or not 0 <= args.final_qk_norm_decay <= 1:
        raise ValueError("Learning rates must be positive and final_qk_norm_decay in [0, 1]")
    if args.adamw_lr is not None and args.optimizer != "muon_adamw":
        raise ValueError("adamw_lr only applies to muon_adamw")
    if Path(args.output_name).name != args.output_name or args.output_name in ("", ".", ".."):
        raise ValueError("output_name must be a single filename stem")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser())
    resolve_text_token_cap(args.max_token_length)
    resolve_moss_sigma_policy(args)
    if args.synthetic_dry_run:
        if any((args.dit, args.cache_dir, args.dataset_config, args.vae)):
            raise ValueError("synthetic_dry_run does not accept real model or cache paths")
    elif args.tiny_config or not (args.dit or args.resume) or not args.cache_dir or not (args.vae or args.dataset_config):
        raise ValueError("Real mode requires --dit (or --resume), --cache_dir and --vae or --dataset_config")
    args.device = args.device or ("cpu" if args.synthetic_dry_run else "cuda")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cpu" and device.index is not None):
        raise ValueError("Use cpu or a single cuda[:index] device")
    if args.attn_mode == "flash" and (device.type != "cuda" or args.dtype != "bf16"):
        raise ValueError("flash requires BF16 on GPU")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested GPU unavailable")
    if pack_fusion_enabled():
        raise ValueError("Disable DRAGON_DIT_TRITON_FUSION packing for full FT")


def _tiny_config(raw: str | None) -> dict[str, int]:
    """Accept only shape overrides compatible with the real 128-channel flow."""
    config = TINY_CONFIG.copy()
    if raw is not None:
        data = json.loads(raw if raw.lstrip().startswith("{") else Path(raw).expanduser().read_text("utf-8"))
        if not isinstance(data, dict) or data.keys() - config.keys():
            raise ValueError("Invalid tiny_config fields")
        config.update(data)
    if any(type(v) is not int or v <= 0 for v in config.values()) or config["latent_channels"] != 128:
        raise ValueError("Expected positive tiny dimensions with latent_channels=128")
    if config["num_layers"] > 42 or max(config.values()) > 32_768:
        raise ValueError("tiny_config exceeds the synthetic model limits")
    with torch.device("meta"):
        template = MOSSImageTransformer(**config)
    if sum(p.numel() for p in template.parameters()) > 32_000_000:
        raise ValueError("tiny_config exceeds 32M parameters")
    return config


def _dataset_options(root: Path, path: Path | None) -> dict[str, Any]:
    """Resolve a single matching TOML subset for cache and caption identity."""
    if path is None:
        return {}
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    common = cfg | cfg.get("general", {})
    matches = []
    for dataset in cfg.get("datasets", [{}]):
        for subset in dataset.get("subsets", [{}]):
            row = common | dataset | subset
            location = Path(os.path.expandvars(str(row.get("cache_dir", root)))).expanduser()
            if location.resolve() == root.resolve():
                matches.append(row)
    if len(matches) != 1 or not any(k in matches[0] for k in ("vae", "cache_dir", "image_dir")):
        raise ValueError("dataset_config must identify one subset for cache_dir")
    options = matches[0]
    if any(options.get(k) for k in ("caption_dropout_rate", "flip_aug", "alpha_mask", "random_crop")):
        raise ValueError("Offline full FT does not support dropout, flip, alpha or random crops")
    return options


def _source_images(options: dict[str, Any]) -> dict[Path, Path]:
    """Match captions.json by the original filename, including its extension."""
    if "image_dir" not in options:
        return {}
    from library.preprocess._dataset import walk_images

    root = Path(os.path.expandvars(options["image_dir"])).expanduser()
    images = walk_images(root, recursive=True, pattern=options.get("path_pattern"))
    if not images:
        raise ValueError(f"Missing source images for caption validation: {root}")
    return {path.relative_to(root).with_suffix(""): path for path in images}


def _caption_contract(relative: Path, options: dict[str, Any], images: dict[Path, Path]) -> dict[str, Any]:
    """Check the preprocessor's caption digest when a source tree is specified."""
    expected = {f"expected_{k}": options[k] for k in (
        "caption_shuffle_variants", "caption_tag_dropout_rate", "keep_tokens_separator"
    ) if k in options}
    if "image_dir" in options:
        from library.preprocess.captions import read_caption_source
        from library.preprocess.text import caption_source_sha256

        root = Path(os.path.expandvars(options["image_dir"])).expanduser()
        if relative not in images:
            raise ValueError(f"Missing source image for caption validation: {relative}")
        source = read_caption_source(
            images[relative], captions_root=root,
            prefer_json_caption=options.get("prefer_json_caption", False),
            caption_source_mode=options.get("caption_source_mode"),
            caption_extension=options.get("caption_extension", ".txt"),
        )
        expected["expected_caption_sha256"] = caption_source_sha256(source)
    return expected


def _latent_bucket(path: Path, options: dict[str, Any]) -> tuple[int, int]:
    """The filename records original WH. The tensor key records latent HW."""
    with np.load(path, allow_pickle=False) as data:
        buckets = []
        for key in data.files:
            match = re.fullmatch(r"latents_(\d+)x(\d+)", key)
            if match:
                height, width = map(int, match.groups())
                buckets.append((16 * width, 16 * height))
    if "resolution" in options and not options.get("enable_bucket", False):
        res = options["resolution"]
        target = (res, res) if isinstance(res, int) else tuple(res)
        buckets = [size for size in buckets if size == target]
    if len(buckets) != 1 or min(buckets[0]) <= 0:
        raise ValueError(f"Missing or ambiguous MOSS latent bucket: {path}")
    return buckets[0]


def _max_text_tokens(path: Path, mask: Tensor) -> int:
    """Preflight every variant, including ones not drawn during the index scan."""
    maximum = int(mask.sum())
    with safe_open(path, "pt", device="cpu") as handle:
        if "num_variants" not in handle.keys():
            return maximum
        for i in range(int(handle.get_tensor("num_variants"))):
            valid = int(handle.get_tensor(f"mask_v{i}").sum())
            if not valid or not torch.isfinite(handle.get_tensor(f"hiddens_v{i}")).all():
                raise ValueError(f"Invalid MOSS text variant {i}: {path}")
            maximum = max(maximum, valid)
    return maximum


class OfflineCache:
    """Read and preflight a bounded-memory index, without instantiating TE or VAE."""

    def __init__(
        self, root: Path, *, vae: Path | None, max_token_length: int, dataset_config: Path | None = None
    ) -> None:
        options = _dataset_options(root, dataset_config)
        cap = resolve_text_token_cap(max_token_length)
        if resolve_text_token_cap(options.get("max_token_length", cap)) != cap:
            raise ValueError("dataset_config max_token_length mismatch")
        self.text = MossImageTextCache(
            True, 1, False, quantization="bf16", max_text_tokens=cap, require_cache_identity=True,
            use_shuffled_caption_variants=bool(options.get("use_shuffled_caption_variants")),
        )
        files = sorted(root.rglob("*_moss_image.npz"))
        if not files or not (vae or dataset_config):
            raise ValueError("Expected MOSS latent caches and --vae or --dataset_config")
        if options.get("vae"):
            configured = Path(os.path.expandvars(options["vae"])).expanduser()
            if vae and vae.absolute() != configured.absolute():
                raise ValueError("dataset_config VAE mismatch")
            vae = configured
        if vae is None:
            # A dataset-only run pins all files to the same recorded VAE identity.
            with np.load(files[0], allow_pickle=False) as data:
                recorded = (cache_identity.read_npz_stamp(data) or {}).get("vae")
            if not isinstance(recorded, dict) or not recorded.get("exists") or not recorded.get("path"):
                raise ValueError("Missing VAE identity in dataset cache")
            identity = cache_identity.latent_cache_identity(family="moss_image") | {"vae": recorded}
        else:
            if not vae.exists():
                raise ValueError(f"Missing VAE identity path: {vae}")
            identity = cache_identity.latent_cache_identity(family="moss_image", vae=vae)
        self.latent = MossImageLatentCache(True, 1, False, cache_identity=identity, require_cache_identity=True)
        self.pairs: list[tuple[Path, Path, tuple[int, int], tuple[int, int]]] = []
        remaining = set(root.rglob(f"*{self.text.cache_suffix}"))
        images = _source_images(options)
        manifest = hashlib.sha256(dataset_config.read_bytes() if dataset_config else b"")
        maximum = 0
        for path in files:
            match = re.fullmatch(r"(.+)_(\d{4,})x(\d{4,})_moss_image\.npz", path.name)
            if not match:
                raise ValueError(f"Bad MOSS cache name: {path}")
            original = (int(match[2]), int(match[3]))
            text = path.with_name(match[1] + self.text.cache_suffix)
            if text not in remaining:
                raise ValueError(f"Missing or ambiguous MOSS text cache: {text}")
            remaining.remove(text)
            expected = _caption_contract(path.relative_to(root).with_name(match[1]), options, images)
            if not self.text.is_disk_cached_outputs_expected(str(text), **expected):
                raise ValueError(f"Invalid MOSS BF16 text cache (schema, max_token_length or caption): {text}")
            bucket = _latent_bucket(path, options)
            if not self.latent.is_disk_cached_latents_expected(bucket, str(path), False, False):
                raise ValueError(f"Invalid MOSS latent cache or VAE identity: {path}")
            self.pairs.append((path, text, bucket, original))
            x, _, mask = self[len(self.pairs) - 1]
            maximum = max(maximum, x.shape[-2] * x.shape[-1] + _max_text_tokens(text, mask))
            for item in (path, text):
                stat = item.stat()
                manifest.update(json.dumps([str(item.relative_to(root)), stat.st_size, stat.st_mtime_ns]).encode())
        if remaining:
            raise ValueError(f"Unpaired MOSS text cache: {min(remaining)}")
        self.manifest = manifest.hexdigest()
        print(f"cache_pairs={len(self.pairs)} max_joint_tokens={maximum}")

    def __getitem__(self, cursor: int) -> Batch:
        """Cycle in relative path order and retain real-length text and binary mask."""
        path, text, bucket, original = self.pairs[cursor % len(self.pairs)]
        x, size, crop, _, _ = self.latent.load_latents_from_disk(str(path), bucket)
        if (tuple(size) != original or min(original) <= 0 or len(crop) != 4 or not np.isfinite(crop).all()
                or crop[2] <= crop[0] or crop[3] <= crop[1] or x.dtype != np.float32
                or x.shape != (128, bucket[1] // 16, bucket[0] // 16) or not np.isfinite(x).all()):
            raise ValueError(f"Invalid MOSS latent, original size or crop: {path}")
        h, mask, rate = self.text.load_outputs_npz(str(text))
        if rate.item() != 0 or not mask.any() or not torch.isfinite(h).all():
            raise ValueError(f"Non-finite text, empty mask or unsupported caption dropout: {text}")
        return torch.from_numpy(x)[None], h[None], mask[None]


def _synthetic_batch(args: argparse.Namespace, cursor: int, text_dim: int) -> Batch:
    """Draw deterministic CPU examples independently of optimizer and flow RNG."""
    rng = torch.Generator().manual_seed((args.seed + 1 + cursor) % 2**64)
    length = min(5, args.max_token_length)
    return (
        torch.randn(1, 128, 4, 4, generator=rng),
        torch.randn(1, length, text_dim, generator=rng),
        torch.ones(1, length, dtype=torch.bool),
    )


def _dense_config(path: Path) -> dict[str, int] | None:
    """Reject packed, quantized or colliding keys before dispatch to the shared loader."""
    if path.is_dir() and is_prequantized_hf_dir(path, component="transformer", strict=True):
        raise ValueError("Quantized MOSS components are not supported")
    files = [path] if path.is_file() else resolve_weight_files_in_dir(path, component="transformer")
    if not files or any(f.suffix != ".safetensors" for f in files):
        raise ValueError(f"Expected dense MOSS safetensors: {path}")
    shapes = {}
    config = None
    for shard in files:
        with safe_open(shard, "pt", device="cpu") as handle:
            meta = handle.metadata() or {}
            if path.is_file() and "moss_shape_config" in meta:
                verify_moss_full_ft_checkpoint(path, check_finite=False)
                config = json.loads(meta["moss_shape_config"])
            for key in handle.keys():
                name = re.sub(r"^(model\.diffusion_model\.|transformer\.|net\.)", "", key)
                descriptor = handle.get_slice(key)
                if name in shapes or descriptor.get_dtype() not in ("BF16", "F16", "F32"):
                    raise ValueError(f"Invalid dense MOSS key or dtype: {key}")
                shapes[name] = tuple(descriptor.get_shape())
    dimensions = config or read_hf_config(path, component="transformer", strict=True) or {}
    with torch.device("meta"):
        template = MOSSImageTransformer(**{k: dimensions[k] for k in TINY_CONFIG if k in dimensions})
    expected = {k: tuple(v.shape) for k, v in template.state_dict().items()}
    if "rope.bands" not in shapes:
        expected.pop("rope.bands")
    if shapes != expected:
        raise ValueError("Expected complete dense MOSS keys and shapes, without adapters or quantization")
    return config


def _model(args: argparse.Namespace, tiny: dict[str, int] | None) -> MOSSImageTransformer:
    """Materialize dense weights before partitioning or making any master copy."""
    dtype = _DTYPES[args.dtype]
    if args.resume:
        path = args.resume / "model.safetensors"
        info = verify_moss_full_ft_checkpoint(path)
        config = json.loads(info["metadata"]["moss_shape_config"])
        if tiny is not None and tiny != config:
            raise ValueError("Resume tiny_config mismatch")
        model = load_moss_transformer(path, dtype=dtype, device=args.device, config=config)
    elif tiny is not None:
        model = MOSSImageTransformer(**tiny).to(device=args.device, dtype=dtype)
    else:
        config = _dense_config(args.dit)
        model = load_moss_transformer(args.dit, dtype=dtype, device=args.device, config=config)
    if model.config.latent_channels != 128 or (tiny is None and model.config.text_dim != 4096):
        raise ValueError("Invalid MOSS latent or offline text dimensions")
    seen = set()
    for name, p in model.named_parameters(remove_duplicate=False):
        if p in seen or p.is_meta or not p.numel() or p.dtype != dtype or "lora_" in name.lower():
            raise ValueError(f"Invalid dense MOSS parameter: {name}")
        seen.add(p)
    model.train().requires_grad_(True)
    model.set_attn_mode(args.attn_mode)
    if args.gradient_checkpointing == "full":
        model.enable_gradient_checkpointing()
    else:
        model.enable_selective_checkpointing(args.gradient_checkpointing)
    return model


def _banner(args: argparse.Namespace, groups: MossParamGroups) -> None:
    """Correct the BF16 planning estimate for frozen weights, precision and masters."""
    counts = groups.counts
    count = counts["trainable"]
    muon = args.optimizer == "muon_adamw"
    master = args.optimizer == "adafactor_fp32"
    estimate = estimate_moss_full_ft_memory(
        count, muon_param_fraction=counts["muon"] / count, ema_mode="off",
        optim_mode="muon_adamw" if muon else "adamw_sr",
        state_dtype=args.momentum_dtype if muon else args.state_dtype,
        gckpt=args.gradient_checkpointing == "full",
    )
    size = _DTYPES[args.dtype].itemsize
    state = estimate["optim_state_bytes"]
    if master:
        # Adafactor stores row and column factors for matrices, full second moments for vectors.
        state = 4 * sum(
            (sum(p.shape) if p.ndim == 2 else p.numel()) + 1
            for group in (groups.muon_params, groups.adamw_decay_params, groups.adamw_nodecay_params)
            for _, p in group
        )
    base = size * counts["total"] + state + (4 * count if master else 0)
    backward = base + size * count + estimate["activation_est_bytes"]
    update = base + (4 if master else size) * count
    flags = dict(situ=triton_ops.situ_fusion_enabled(), norm=triton_ops.norm_fusion_enabled(),
                 rope=rope_fusion_enabled(), pack=pack_fusion_enabled())
    print(f"MOSS full FT optimizer={args.optimizer} device={args.device} dtype={args.dtype} "
          f"attn_mode={args.attn_mode} gradient_checkpointing={args.gradient_checkpointing} "
          "disabled=quantization,LoRA,PP,compile,block_swap")
    print(f"groups={counts} memory_estimate_gib backward={backward / 2**30:.3f} update={update / 2**30:.3f} "
          "(planning only, excludes workspace and allocator)")
    print("fusion=", flags, "environment=", {k: os.environ.get(k) for k in _ENV_KEYS}, flush=True)


def _optimizer(
    args: argparse.Namespace, groups: MossParamGroups, trainable: Params
) -> tuple[torch.optim.Optimizer, Params]:
    """Only Adafactor uses persistent FP32 master parameters in model order."""
    if args.optimizer == "muon_adamw":
        return MuonAdamW(
            groups, lr=args.lr, adamw_lr=args.adamw_lr, weight_decay=args.weight_decay,
            momentum_dtype=args.momentum_dtype, ns_steps=args.muon_ns_steps,
        ), {}
    if args.optimizer == "bf16_adamw_sr":
        param_groups = []
        for named, decay in (
            (groups.muon_params + groups.adamw_decay_params, args.weight_decay),
            (groups.adamw_nodecay_params, 0.0),
        ):
            if named:
                param_groups.append(dict(params=[p for _, p in named], param_names=[n for n, _ in named],
                                         weight_decay=decay))
        return BF16AdamWSR(param_groups, lr=args.lr, state_dtype=args.state_dtype), {}
    if args.optimizer == "adafactor_fp32":
        masters = {name: nn.Parameter(p.detach().to(torch.float32, copy=True)) for name, p in trainable.items()}
        optimizer = torch.optim.Adafactor(
            [{"params": list(masters.values()), "param_names": list(masters)}],
            lr=args.lr, weight_decay=args.weight_decay, foreach=False, eps=(1e-16, 1e-3),
        )
        return optimizer, masters
    raise ValueError(f"Unknown optimizer: {args.optimizer}")


def _qk_names(model: MOSSImageTransformer) -> tuple[str, str]:
    """Identify the last joint block, independent of the synthetic depth."""
    prefix = f"layers.{len(model.layers) - 1}"
    return f"{prefix}.q_norm.weight", f"{prefix}.k_norm.weight"


def _decay(model: MOSSImageTransformer, masters: Params, decay: float) -> None:
    """Temporarily expose master gains to the helper before the single BF16 writeback."""
    if not masters:
        apply_final_qk_norm_decay_to_one(model, decay=decay)
        return
    last = model.layers[-1]
    q, k = _qk_names(model)
    original = last.q_norm.weight, last.k_norm.weight
    try:
        last.q_norm.weight, last.k_norm.weight = masters[q], masters[k]
        apply_final_qk_norm_decay_to_one(model, decay=decay)
    finally:
        last.q_norm.weight, last.k_norm.weight = original


@torch.no_grad()
def _update(
    args: argparse.Namespace, model: MOSSImageTransformer, optimizer: torch.optim.Optimizer,
    trainable: Params, masters: Params,
) -> float:
    """Preflight all gradients, then release each compute grad as its master takes ownership."""
    norms = []
    for name, p in trainable.items():
        if p.grad is None:
            raise FloatingPointError(f"Missing gradient: {name}")
        norms.append(torch.linalg.vector_norm(p.grad, dtype=torch.float32))
    norm = torch.linalg.vector_norm(torch.stack(norms))
    if not torch.isfinite(norm):
        raise FloatingPointError("Non-finite MOSS gradient or total gradient norm")
    for name, master in masters.items():
        p = trainable[name]
        master.grad = p.grad.float()
        p.grad = None
    if args.max_grad_norm > 0:
        scale = (args.max_grad_norm / (norm + 1e-6)).clamp(max=1)
        for p in (masters or trainable).values():
            p.grad.mul_(scale)
    optimizer.step()
    if args.final_qk_norm_decay:
        _decay(model, masters, args.final_qk_norm_decay)
    for name, master in masters.items():
        trainable[name].copy_(master)
        master.grad = None
    optimizer.zero_grad(set_to_none=True)
    return norm.item()


def _backward(args: argparse.Namespace, model: MOSSImageTransformer, batch: Batch) -> float:
    """Keep flow interpolation, sigma and the velocity objective in FP32."""
    x, h, mask = batch
    x = x.to(args.device, dtype=torch.float32)
    text = h.to(args.device, dtype=_DTYPES[args.dtype]), mask.to(args.device)
    noise, sigma, z = sample_moss_flow(x, **resolve_moss_sigma_policy(args))
    pred = forward_for_loss(model, z, text, sigma)
    loss = nn.functional.mse_loss(pred.float(), velocity_target(noise, x))
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite MOSS loss")
    (loss / args.grad_accum).backward()
    return loss.item()


def _tracker(model: MOSSImageTransformer) -> WeightDeltaTracker:
    """Sample projections and both final gains within the tracker's CPU budget."""
    layers = len(model.layers)
    names = ["video_embedder.weight", "final_linear_video.weight", *_qk_names(model)]
    names.extend(f"layers.{i}.proj.q.weight" for i in sorted({0, layers // 2, layers - 1}))
    return WeightDeltaTracker(names=names)


def _report(model: MOSSImageTransformer, tracker: WeightDeltaTracker, masters: Params, step: int) -> None:
    """Report cumulative compute and FP32 master gain changes from the original baseline."""
    report = tracker.report(model)
    qk = {}
    for name in _qk_names(model):
        before = tracker._snapshot[name].float()
        diff = model.get_parameter(name).detach().cpu().float() - before
        stats = {"changed_elements": int(diff.count_nonzero()), "max_abs_delta": diff.abs().max().item()}
        if masters:
            change = masters[name].detach().cpu() - before
            stats["master_changed_elements"] = int(change.count_nonzero())
            stats["master_max_abs_delta"] = change.abs().max().item()
        qk[name] = stats
    print(json.dumps(dict(step=step, **report, final_qk_norm=qk), allow_nan=False), flush=True)


def _rng_state(device: torch.device) -> dict[str, Any]:
    """Keep CPU and single-device RNGs, including Python caption variant selection."""
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _config(args: argparse.Namespace, tiny: dict[str, int] | None) -> dict[str, Any]:
    """Store primitive values only, so torch.load can use weights_only=True."""
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["tiny_config"] = tiny
    return config


def _load_state(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    """Validate optimizer semantics and the completed-step boundary before model allocation."""
    state = torch.load(args.resume / "trainer_state.pt", map_location="cpu", weights_only=True, mmap=True)
    mutable = {"dit", "resume", "save_every", "save_state", "output_dir", "output_name", "max_steps", "no_verify_export"}
    saved = state["config"]
    for key in config.keys() - mutable:
        if key not in saved or saved[key] != config[key]:
            raise ValueError(f"Resume {key} mismatch: {saved.get(key)!r} vs {config[key]!r}")
    step, cursor = state["step"], state["data_cursor"]
    if type(step) is not int or not 0 < step < args.max_steps:
        raise ValueError("Resume step must be positive and below max_steps")
    if type(cursor) is not int or cursor != step * args.grad_accum:
        raise ValueError("Invalid resume data_cursor")
    with safe_open(args.resume / "model.safetensors", "pt", device="cpu") as handle:
        if (handle.metadata() or {}).get("step") != str(step):
            raise ValueError("Resume model step mismatch")
    return state


@torch.no_grad()
def _restore(
    state: dict[str, Any], model: MOSSImageTransformer, tracker: WeightDeltaTracker,
    optimizer: torch.optim.Optimizer, masters: Params,
) -> None:
    """Restore full precision, validate the BF16 counterpart and resume RNG last."""
    if state["master_params"].keys() != masters.keys():
        raise ValueError("Resume master_params mismatch")
    params = dict(model.named_parameters())
    fp32 = {k: p for k, p in params.items() if p.dtype == torch.float32 and k not in masters}
    if state["fp32_params"].keys() != fp32.keys():
        raise ValueError("Resume FP32 parameter mismatch")
    for table, saved in ((masters, state["master_params"]), (fp32, state["fp32_params"])):
        for name, param in table.items():
            value = saved[name]
            if value.dtype != torch.float32 or value.shape != param.shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid resume FP32 weight: {name}")
            if not torch.equal(value.bfloat16(), params[name].detach().cpu().bfloat16()):
                raise ValueError(f"Resume master/model mismatch: {name}")
            param.copy_(value)
            if name in masters:
                params[name].copy_(param)
    opt = state["optimizer_state"]
    for src, dst in zip(opt["param_groups"], optimizer.state_dict()["param_groups"], strict=True):
        if src != dst or any(index not in opt["state"] for index in dst["params"]):
            raise ValueError("Resume optimizer groups or moments mismatch")
    optimizer.load_state_dict(opt)
    # WeightDeltaTracker currently has capture/report but no state_dict API.
    tracker._snapshot = state["delta_snapshot"]
    tracker.report(model)
    rng = state["rng_state"]
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch"])
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)


def _save_state(
    destination: Path, exported: Path, config: dict[str, Any], model: MOSSImageTransformer,
    optimizer: torch.optim.Optimizer, masters: Params, tracker: WeightDeltaTracker, step: int, cursor: int,
) -> None:
    """Atomically publish the model and restart data together on the output filesystem."""
    state = {
        "step": step, "data_cursor": cursor, "config": config,
        "optimizer_state": optimizer.state_dict(),
        "master_params": {k: p.detach() for k, p in masters.items()},
        "fp32_params": {k: p.detach() for k, p in model.named_parameters()
                        if p.dtype == torch.float32 and k not in masters},
        "rng_state": _rng_state(next(model.parameters()).device),
        "delta_snapshot": tracker._snapshot,
    }
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp") as tmp:
        staged = Path(tmp)
        # Exports are immutable. A future atomic replacement cannot modify the linked checkpoint.
        os.link(exported, staged / "model.safetensors")
        torch.save(state, staged / "trainer_state.pt")
        os.replace(staged, destination)


def _save(
    args: argparse.Namespace, config: dict[str, Any], model: MOSSImageTransformer,
    optimizer: torch.optim.Optimizer, masters: Params, tracker: WeightDeltaTracker, step: int, cursor: int,
) -> None:
    """Keep versioned exports independent of resume and publish a final inference path."""
    _report(model, tracker, masters, step)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    dest = root / f"state-step{step:08d}"
    path = root / f"{args.output_name}-step{step:08d}.safetensors"
    final = root / f"{args.output_name}.safetensors"
    if path.exists() or (args.save_state and dest.exists()):
        raise FileExistsError(f"Refusing to replace an existing step in {root}")
    if step == args.max_steps and final.exists():
        if not args.resume or not final.samefile(args.resume / "model.safetensors"):
            raise FileExistsError(f"Refusing to replace an unrelated existing model: {final}")
    budget = 2 * sum(p.numel() for p in model.parameters()) + (1 << 20)
    if args.save_state:
        budget += sum(t.nbytes for row in optimizer.state.values() for t in row.values() if isinstance(t, Tensor))
        budget += sum(p.nbytes for p in masters.values()) + sum(t.nbytes for t in tracker._snapshot.values())
        budget += sum(p.nbytes for n, p in model.named_parameters() if p.dtype == torch.float32 and n not in masters)
    if shutil.disk_usage(root).free < 2 * budget:
        raise OSError(f"Need at least {2 * budget} free bytes before writing checkpoint")
    save_moss_full_ft_checkpoint(
        model, path, metadata={"step": step, "optimizer": args.optimizer}, verify=not args.no_verify_export,
    )
    if args.save_state:
        _save_state(dest, path, config, model, optimizer, masters, tracker, step, cursor)
    if step == args.max_steps:
        with tempfile.TemporaryDirectory(dir=root, suffix=".tmp") as tmp:
            staged = Path(tmp) / final.name
            os.link(path, staged)
            os.replace(staged, final)


def _run(args: argparse.Namespace) -> None:
    """Run a single deterministic stream and save only at optimizer boundaries."""
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    tiny = _tiny_config(args.tiny_config) if args.synthetic_dry_run else None
    config = _config(args, tiny)
    data = None if tiny else OfflineCache(
        args.cache_dir, vae=args.vae, dataset_config=args.dataset_config, max_token_length=args.max_token_length,
    )
    config["cache_manifest"] = data.manifest if data is not None else None
    state = _load_state(args, config) if args.resume else None
    model = _model(args, tiny)
    groups = partition_moss_full_ft_params(model, freeze_text_embedder=args.freeze_text_embedder)
    _banner(args, groups)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    optimizer, masters = _optimizer(args, groups, trainable)
    tracker = _tracker(model)
    step = cursor = 0
    if state is not None:
        _restore(state, model, tracker, optimizer, masters)
        step, cursor = state["step"], state["data_cursor"]
        del state
    else:
        tracker.capture(model)
    while step < args.max_steps:
        loss = 0.0
        for _ in range(args.grad_accum):
            batch = data[cursor] if data is not None else _synthetic_batch(args, cursor, model.config.text_dim)
            loss += _backward(args, model, batch) / args.grad_accum
            cursor += 1
        norm = _update(args, model, optimizer, trainable, masters)
        step += 1
        print(json.dumps(dict(step=step, data_cursor=cursor, loss=loss, grad_norm=norm), allow_nan=False), flush=True)
        if step == args.max_steps or (args.save_every and step % args.save_every == 0):
            _save(args, config, model, optimizer, masters, tracker, step, cursor)


def main(argv: list[str] | None = None) -> int:
    """Standalone CLI with explicit option and runtime validation."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        _validate(args)
        _run(args)
    except (ValueError, OSError, FloatingPointError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
