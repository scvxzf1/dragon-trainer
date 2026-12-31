#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-device BF16 Z-Image full fine-tuning from paired offline caches.

Run --dry_run_cpu to partition the official 30-layer architecture without weights.
For training, pass --dit PATH --cache_dir DIR --export_dir /tmp/runs/zimg.
Each state-stepNNNNNNNN directory can be passed to --resume or to inference
as --dit. The transformer subdirectory is a standalone Diffusers component.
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
import uuid
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.models.z_image import family, weights
from library.training import full_ft_core as ft

_OPTIMIZERS = ("muon_adamw", "bf16_adamw_sr", "adafactor_fp32")
_WEIGHTS = "diffusion_pytorch_model.safetensors"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--dit", type=Path, help="Dense local transformer directory or official safetensors")
    p.add_argument("--cache_dir", type=Path, help="Root of paired Z-Image latent and Qwen3 caches")
    p.add_argument("--export_dir", type=Path, default=Path("/tmp/runs/z_image_full_ft"))
    p.add_argument("--device", default="cuda", help="Single cuda[:index] (including HIP) or cpu")
    p.add_argument("--dry_run_cpu", action="store_true", help="Shape-only build and partition, no weights or training")
    p.add_argument("--optimizer", choices=_OPTIMIZERS, default="muon_adamw")
    p.add_argument("--gradient_checkpointing", choices=("full", "every_other", "off"), default="full")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--adamw_lr", type=float, help="Optional AdamW branch LR for muon_adamw")
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--max_grad_norm", type=float, default=1.0, help="0 disables clipping")
    p.add_argument("--final_qk_norm_decay", type=float, default=0.0, help="Per-step pull towards one in [0, 1]")
    p.add_argument("--discrete_flow_shift", type=float, default=family.Z_IMAGE_FLOW_SHIFT)
    p.add_argument("--grad_accum", type=int, default=1, help="Single-image microbatches per update")
    p.add_argument("--max_train_steps", type=int, default=4, help="Absolute optimizer step to stop at")
    p.add_argument("--save_every_n_steps", type=int, default=0, help="0 saves only at the final step")
    p.add_argument("--save_state", action=argparse.BooleanOptionalAction, default=True,
                   help="Include optimizer and RNG state at each export (default enabled)")
    p.add_argument("--resume", type=Path, help="Previously published state-stepNNNNNNNN directory")
    p.add_argument("--seed", type=int, default=936)
    return p


def _validate(args: argparse.Namespace) -> None:
    if args.grad_accum < 1 or args.max_train_steps < 1 or args.save_every_n_steps < 0:
        raise ValueError("Require positive grad_accum and max_train_steps, nonnegative save_every_n_steps")
    if not 0 <= args.seed < 2**64 or not 0 <= args.final_qk_norm_decay <= 1:
        raise ValueError("Invalid seed or final_qk_norm_decay")
    for name in ("lr", "adamw_lr", "weight_decay", "max_grad_norm", "discrete_flow_shift"):
        value = getattr(args, name)
        if value is not None and not 0 <= value <= torch.finfo(torch.float32).max:
            raise ValueError(f"Invalid {name}")
    if not args.lr or args.adamw_lr == 0 or not args.discrete_flow_shift:
        raise ValueError("Learning rates and discrete_flow_shift must be positive")
    if args.adamw_lr is not None and args.optimizer != "muon_adamw":
        raise ValueError("adamw_lr requires muon_adamw")
    if args.dry_run_cpu:
        if args.resume:
            raise ValueError("dry_run_cpu cannot restore a checkpoint")
        args.device = "cpu"
        return
    if not args.cache_dir or not (args.dit or args.resume):
        raise ValueError("Training requires --cache_dir and --dit or --resume")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cpu" and device.index is not None):
        raise ValueError("Use cpu or a single cuda[:index] device")


def _latent_bucket(path: Path, stride: int) -> tuple[int, int]:
    # Filename dimensions are original WH. The cache key records encoded HW.
    with np.load(path, allow_pickle=False) as archive:
        sizes = [m.groups() for key in archive.files if (m := re.fullmatch(r"latents_(\d+)x(\d+)", key))]
    if len(sizes) != 1:
        raise ValueError(f"Missing or ambiguous Z-Image latent bucket: {path}")
    height, width = map(int, sizes[0])
    if min(height, width) <= 0 or height % 2 or width % 2:
        raise ValueError(f"Expected positive even latent dimensions: {path}")
    return width * stride, height * stride


class OfflineCache:
    """One deterministic pass over sorted sidecar pairs, repeated at EOF."""

    def __init__(self, root: Path):
        from library.models.z_image.strategy import (
            ZImageLatentsCachingStrategy,
            ZImageTextEncoderOutputsCachingStrategy,
        )

        self.latents = ZImageLatentsCachingStrategy(True, 1, False)
        self.text = ZImageTextEncoderOutputsCachingStrategy()
        self.pairs = []
        manifest = hashlib.sha256()
        for latent in sorted(root.rglob("*_z_image.npz")):
            match = re.fullmatch(r"(.+)_\d+x\d+_z_image\.npz", latent.name)
            if not match:
                raise ValueError(f"Invalid Z-Image latent filename: {latent}")
            text = latent.with_name(match[1] + "_z_image_te.safetensors")
            if not text.is_file():
                raise ValueError(f"Missing paired Z-Image text cache: {text}")
            for path in (latent, text):
                stat = path.stat()
                manifest.update(json.dumps([str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns]).encode())
            self.pairs.append((latent, text))
        if not self.pairs:
            raise ValueError(f"No paired Z-Image caches in {root}")
        self.manifest = manifest.hexdigest()

    def __getitem__(self, cursor: int) -> tuple[Tensor, list[Tensor]]:
        latent, text = self.pairs[cursor % len(self.pairs)]
        bucket = _latent_bucket(latent, self.latents.latents_stride)
        array, *_ = self.latents.load_latents_from_disk(str(latent), bucket)
        hiddens, mask, dropout = self.text.load_outputs_npz(str(text))
        if hiddens.shape[-1] != weights.Z_IMAGE_TEXT_WIDTH or dropout.item() != 0:
            raise ValueError(f"Expected 2560-wide text cache and zero caption_dropout_rate: {text}")
        prompts = family.prepare_prompt_embeds(hiddens.unsqueeze(0), mask.unsqueeze(0))
        batch = torch.from_numpy(array).unsqueeze(0)
        return batch.unsqueeze(2) if batch.ndim == 4 else batch, prompts


def _check_dense(path: Path) -> None:
    from library.models.component_loader_utils import is_prequantized_hf_dir, resolve_weight_files_in_dir

    files = [path] if path.is_file() else resolve_weight_files_in_dir(path, component="transformer")
    if not files or (path.is_dir() and is_prequantized_hf_dir(path, component="transformer", strict=True)):
        raise ValueError(f"Expected local dense Z-Image weights: {path}")
    for shard in files:
        if shard.suffix != ".safetensors":
            raise ValueError(f"Expected dense safetensors: {shard}")
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if handle.get_slice(key).get_dtype() not in {"BF16", "F16", "F32"}:
                    raise ValueError(f"Unsupported non-dense or quantized tensor: {key}")


def _checkpointing(model: nn.Module, mode: str) -> None:
    from torch.utils.checkpoint import checkpoint

    if mode == "off":
        model.disable_gradient_checkpointing()
        return
    if mode == "full":
        model.enable_gradient_checkpointing()
        return

    # Restart the alternating pattern in each stack, including both refiners.
    selected = {layer for stack in (model.noise_refiner, model.context_refiner, model.layers) for layer in stack[::2]}

    def alternating(layer, *inputs):
        if layer in selected:
            return checkpoint(layer, *inputs, use_reentrant=False)
        return layer(*inputs)

    model.enable_gradient_checkpointing(gradient_checkpointing_func=alternating)


def _model(args: argparse.Namespace) -> nn.Module:
    if args.dry_run_cpu:
        from diffusers import ZImageTransformer2DModel

        config = ZImageTransformer2DModel.load_config(str(weights.CONFIG_ROOT / "transformer"))
        with torch.device("meta"):
            return ZImageTransformer2DModel.from_config(config).bfloat16()

    from library.models.z_image.attention_backend import prepare_z_image_attention
    from library.ops import pack_fusion_enabled

    if pack_fusion_enabled():
        raise ValueError("Disable DRAGON_DIT_TRITON_FUSION packing for full FT")
    source = args.resume if args.resume else args.dit
    _check_dense(source)
    model = weights.load_z_image_transformer(str(source), dtype=torch.bfloat16, device=args.device)
    if (len(model.layers), len(model.noise_refiner), len(model.context_refiner)) != (30, 2, 2):
        raise ValueError("Expected 30 Z-Image layers and two layers per refiner")
    prepare_z_image_attention(model, "torch", dtype=torch.bfloat16)
    _checkpointing(model, args.gradient_checkpointing)
    return model.train()


def _qk_names(model: nn.Module) -> tuple[str, str]:
    prefix = f"layers.{len(model.layers) - 1}.attention"
    return f"{prefix}.norm_q.weight", f"{prefix}.norm_k.weight"


def _partition(model: nn.Module) -> ft.FullFtParamGroups:
    groups = ft.partition_full_ft_params(model, **ft.full_ft_policy("z_image"))
    for name in _qk_names(model):
        if name not in dict(groups.adamw_nodecay_params):
            raise ValueError(f"Missing trainable Z-Image Q/K norm: {name}")
    return groups


def _backward(args: argparse.Namespace, model: nn.Module, batch: tuple[Tensor, list[Tensor]]) -> float:
    latents, prompts = batch
    clean = latents.to(device=args.device, dtype=torch.float32)
    text = [p.to(device=args.device, dtype=torch.bfloat16) for p in prompts]
    sigmas = family.shifted_uniform_sigmas(
        clean.shape[0], device=clean.device, dtype=torch.float32, shift=args.discrete_flow_shift,
    )
    noise = torch.randn_like(clean)
    noisy = torch.lerp(clean, noise, sigmas.view(-1, 1, 1, 1, 1))
    pred = family.forward_for_loss(model, noisy.bfloat16(), text, sigmas)
    if pred.shape != clean.shape:
        raise ValueError(f"Z-Image velocity shape mismatch: {pred.shape} vs {clean.shape}")
    loss = nn.functional.mse_loss(pred.float(), noise - clean)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite Z-Image loss")
    (loss / args.grad_accum).backward()
    return loss.item()


def _tracker(model: nn.Module) -> ft.WeightDeltaTracker:
    names = ["all_x_embedder.2-1.weight", "all_final_layer.2-1.linear.weight", *_qk_names(model)]
    for idx in sorted({0, len(model.layers) // 2, len(model.layers) - 1}):
        names.append(f"layers.{idx}.attention.to_q.weight")
    return ft.WeightDeltaTracker(names=names)


def _config(args: argparse.Namespace, data: OfflineCache) -> dict:
    return {
        "family": "z_image", "cache_manifest": data.manifest, "device_type": torch.device(args.device).type,
        "optimizer": args.optimizer, "lr": args.lr, "adamw_lr": args.adamw_lr, "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm, "final_qk_norm_decay": args.final_qk_norm_decay,
        "grad_accum": args.grad_accum, "gradient_checkpointing": args.gradient_checkpointing,
        "discrete_flow_shift": args.discrete_flow_shift, "seed": args.seed,
    }


def _load_state(args: argparse.Namespace, config: dict) -> dict:
    state = torch.load(args.resume / "trainer_state.pt", weights_only=True, map_location="cpu", mmap=True)
    if state["config"] != config:
        raise ValueError("Resume training config or cache manifest mismatch")
    step, cursor = state["step"], state["data_cursor"]
    if type(step) is not int or not 0 < step < args.max_train_steps:
        raise ValueError("Resume step must be positive and below max_train_steps")
    if type(cursor) is not int or cursor != step * args.grad_accum:
        raise ValueError("Invalid resume data_cursor")
    with safe_open(args.resume / "transformer" / _WEIGHTS, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    expected = {"ss_model_family": "z_image", "step": str(step), "checkpoint_id": state["checkpoint_id"]}
    if not expected.items() <= metadata.items():
        raise ValueError("Resume model and trainer state mismatch")
    return state


def _tensor_bytes(value) -> int:
    if isinstance(value, Tensor):
        return value.nbytes
    if isinstance(value, dict):
        return sum(_tensor_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_tensor_bytes(v) for v in value)
    return 0


def _save(args, model, optimizer, masters, tracker, config, step, cursor) -> Path:
    """Publish the model and optional restart data as a single immutable directory."""
    root = args.export_dir
    root.mkdir(parents=True, exist_ok=True)
    dest = root / f"state-step{step:08d}"
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {dest}")
    checkpoint_id = uuid.uuid4().hex
    state = {}
    if args.save_state:
        state = ft.full_ft_state_dict(model, optimizer, masters)
        state.update(config=config, step=step, data_cursor=cursor, checkpoint_id=checkpoint_id,
                     delta_snapshot=tracker._snapshot)
    budget = sum(2 * p.numel() for p in model.state_dict().values()) + _tensor_bytes(state) + (4 << 20)
    if shutil.disk_usage(root).free < 2 * budget:
        raise OSError(f"Need at least {2 * budget} free bytes before writing checkpoint")
    with tempfile.TemporaryDirectory(dir=root, prefix=f".{dest.name}.") as tmp:
        staged = Path(tmp)
        component = staged / "transformer"
        model.save_config(component)
        ft.save_full_ft_safetensors(
            model, component / _WEIGHTS, verify=True, readback_finite=False,
            metadata={"format": "pt", "ss_model_family": "z_image", "step": step,
                      "optimizer": args.optimizer, "checkpoint_id": checkpoint_id},
        )
        if args.save_state:
            torch.save(state, staged / "trainer_state.pt")
        os.rename(staged, dest)
    return dest


def _finish(root: Path, dest: Path, metrics: dict, delta: dict) -> None:
    status = {
        **metrics, "status": "completed", "model_family": "z_image", "verification": "header-only",
        "dit": str(dest / "transformer"), "resume": str(dest) if (dest / "trainer_state.pt").exists() else None,
    }
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for name, payload in (("weight_delta.json", delta), ("STATUS.json", status)):
            path = Path(tmp) / name
            path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            os.replace(path, root / name)
    print(json.dumps(status, allow_nan=False), flush=True)


def _train(args: argparse.Namespace, data: OfflineCache) -> None:
    config = _config(args, data)
    state = _load_state(args, config) if args.resume else None
    model = _model(args)
    groups = _partition(model)
    print(json.dumps(dict(optimizer=args.optimizer, **groups.counts)), flush=True)
    optimizer, masters = ft.build_full_ft_optimizer(
        model, groups, optimizer=args.optimizer, lr=args.lr, adamw_lr=args.adamw_lr, weight_decay=args.weight_decay,
    )
    tracker = _tracker(model)
    step = cursor = 0
    if state is None:
        tracker.capture(model)
    else:
        ft.load_full_ft_state_dict(state, model, optimizer, masters)
        tracker._snapshot = state["delta_snapshot"]
        tracker.report(model)  # Validate saved names, shapes, dtype and finite values before resuming.
        step, cursor = state["step"], state["data_cursor"]
        del state
    while step < args.max_train_steps:
        loss = 0.0
        for _ in range(args.grad_accum):
            loss += _backward(args, model, data[cursor]) / args.grad_accum
            cursor += 1
        norm = ft.step_full_ft_optimizer(
            model, optimizer, masters, max_grad_norm=args.max_grad_norm,
            final_qk_norm_decay=args.final_qk_norm_decay, qk_names=_qk_names(model),
        )
        step += 1
        metrics = dict(step=step, data_cursor=cursor, loss=loss, grad_norm=norm)
        print(json.dumps(metrics, allow_nan=False), flush=True)
        if step == args.max_train_steps or (args.save_every_n_steps and step % args.save_every_n_steps == 0):
            dest = _save(args, model, optimizer, masters, tracker, config, step, cursor)
            if step == args.max_train_steps:
                _finish(args.export_dir, dest, metrics, {"step": step, **tracker.report(model)})


def _run(args: argparse.Namespace) -> None:
    if args.dry_run_cpu:
        model = _model(args)
        groups = _partition(model)
        print(json.dumps(dict(dry_run_cpu=True, layers=len(model.layers), optimizer=args.optimizer, **groups.counts)))
        return

    device = torch.device(args.device)
    random.seed(args.seed)
    torch.random.default_generator.manual_seed(args.seed)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("Requested GPU unavailable")
        if device.index is not None:
            torch.cuda.set_device(device)
        torch.cuda.manual_seed(args.seed)

    _train(args, OfflineCache(args.cache_dir))


def main(argv: list[str] | None = None) -> int:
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
