#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-device eager BF16 full FT for Qwen Image 2.1 T2I (native CFG=1).

Use --dit DIR_OR_SAFETENSORS --cache_dir DIR with preprocessed Qwen caches.
Each microbatch is one image, visited in sorted order. For a CPU smoke test:
    python scripts/qwen_image_2_1/train_full_ft.py --dry_run_cpu --export_dir /tmp/runs/qwen21-smoke
Resume with the same training options, --resume DIR/state-step00000004 and a
larger --max_train_steps. Only production exports have the 32-layer inference layout.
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
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from torch.utils.checkpoint import checkpoint

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library import cache_identity
from library.models.component_loader_utils import (
    is_prequantized_hf_dir,
    resolve_weight_files_in_dir,
)
from library.models.qwen_image_2_1.family import forward_for_loss, sample_sigmas
from library.models.qwen_image_2_1.strategy import (
    QwenImage21LatentCache,
    QwenImage21TextCache,
)
from library.models.qwen_image_2_1.weights import load_qwen_image_2_1_transformer
from library.training import full_ft_core as ft
from library.training.flow_step import mix_latents, velocity_target

FAMILY = "qwen_image_2_1"
TINY_CONFIG = {
    "num_layers": 2, "num_attention_heads": 2, "attention_head_dim": 16,
    "axes_dims_rope": (4, 6, 6), "mlp_ratio": 2,
}
OPTIMIZERS = ("muon_adamw", "bf16_adamw_sr", "adafactor_fp32")
FINAL_NAME = "qwen_image_2_1_full_ft.safetensors"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dit", type=Path, help="Local dense Diffusers transformer or safetensors file")
    source.add_argument("--resume", type=Path, help="Published state-step directory with model and trainer state")
    parser.add_argument("--cache_dir", type=Path, help="Root of paired Qwen Image 2.1 T2I sidecars")
    parser.add_argument("--export_dir", type=Path, default=Path("/tmp/runs/qwen21_full_ft"))
    parser.add_argument("--dry_run_cpu", action="store_true", help="Tiny Qwen DiT with synthetic inputs on CPU")
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="muon_adamw")
    parser.add_argument("--lr", "--learning_rate", type=float, default=5e-6, help="Default 5e-6, typical range 5e-6 to 1e-5")
    parser.add_argument("--gradient_checkpointing", choices=("full", "every_other", "off"), default="full")
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--max_train_steps", type=int, default=4, help="Absolute number of optimizer steps")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="0 disables clipping")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--final_qk_norm_decay", type=float, default=0.0, help="Per-step pull toward one")
    parser.add_argument("--cfg_dropout", "--caption_dropout_rate", type=float, default=0.0, help="Must be 0 for CFG=1")
    parser.add_argument("--seed", type=int, default=936)
    parser.add_argument("--save_every", type=int, default=0, help="Step interval, 0 saves only the final step")
    state = parser.add_mutually_exclusive_group()
    state.add_argument("--save_state", action="store_true", default=True, help="Save restart data (default)")
    state.add_argument("--no_save_state", dest="save_state", action="store_false", help="Omit optimizer restart data")
    return parser


def _validate(args: argparse.Namespace) -> None:
    if args.cfg_dropout != 0.0:
        raise ValueError("Qwen Image 2.1 requires --cfg_dropout 0 (caption_dropout_rate=0)")
    if args.max_train_steps < 1 or args.grad_accum < 1 or args.save_every < 0:
        raise ValueError("max_train_steps and grad_accum must be positive, save_every must be nonnegative")
    if not 0 <= args.final_qk_norm_decay <= 1 or not 0 <= args.seed < 2**64:
        raise ValueError("Invalid final_qk_norm_decay or seed")
    if args.lr == 0 or any(not 0 <= x <= torch.finfo(torch.float32).max
                           for x in (args.lr, args.max_grad_norm, args.weight_decay)):
        raise ValueError("Invalid lr, max_grad_norm or weight_decay")
    for name, path in vars(args).items():
        if isinstance(path, Path):
            setattr(args, name, path.expanduser().absolute())
    if args.dry_run_cpu:
        if args.dit or args.cache_dir:
            raise ValueError("--dry_run_cpu does not accept --dit or --cache_dir")
    elif not (args.dit or args.resume) or not args.cache_dir:
        raise ValueError("Training requires --cache_dir and either --dit or --resume")


def _latent_bucket(path: Path, stride: int) -> tuple[int, int]:
    # The filename contains original WH, while the multi-resolution key contains latent HW.
    with np.load(path, allow_pickle=False) as data:
        stamp = cache_identity.read_npz_stamp(data)
        if stamp is not None and stamp.get("family") != FAMILY:
            raise ValueError(f"Wrong latent cache family: {path}")
        sizes = [m.groups() for key in data.files if (m := re.fullmatch(r"latents_(\d+)x(\d+)", key))]
    if len(sizes) != 1:
        raise ValueError(f"Missing or ambiguous Qwen latent bucket: {path}")
    h, w = map(int, sizes[0])
    if min(h, w) < 2 or h % 2 or w % 2:
        raise ValueError(f"Qwen latent H/W must be positive and even: {path}")
    return w * stride, h * stride


class OfflineCache:
    """Validate paired sidecars without loading a VAE or text encoder."""

    def __init__(self, root: Path):
        self.latents = QwenImage21LatentCache(True, 1, False)
        self.text = QwenImage21TextCache()
        self.pairs = []
        digest = hashlib.sha256()
        for path in sorted(root.rglob("*_qwen_image_2_1.npz")):
            match = re.fullmatch(r"(.+)_\d+x\d+_qwen_image_2_1\.npz", path.name)
            if not match:
                raise ValueError(f"Invalid Qwen latent filename: {path}")
            text = path.with_name(match[1] + "_qwen_image_2_1_te.safetensors")
            if not self.text.is_disk_cached_outputs_expected(str(text)):
                raise ValueError(f"Missing or invalid Qwen T2I text cache: {text}")
            with safe_open(text, framework="pt", device="cpu") as handle:
                if handle.get_tensor("caption_dropout_rate").item() != 0.0:
                    raise ValueError(f"Qwen requires caption_dropout_rate=0: {text}")
            bucket = _latent_bucket(path, self.latents.latents_stride)
            self.pairs.append((path, text, bucket))
            for file in (path, text):
                stat = file.stat()
                digest.update(f"{file}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
        if not self.pairs:
            raise ValueError(f"No Qwen Image 2.1 caches under {root}")
        self.manifest = digest.hexdigest()

    def __getitem__(self, cursor: int):
        path, text, bucket = self.pairs[cursor % len(self.pairs)]
        latent, *_ = self.latents.load_latents_from_disk(str(path), bucket)
        hidden, mask, rate = self.text.load_outputs_npz(str(text))
        if rate.item() != 0.0:
            raise ValueError(f"Qwen requires caption_dropout_rate=0: {text}")
        if hidden.shape[-1] != 4096 or not mask.any():
            raise ValueError(f"Invalid Qwen text width or empty mask: {text}")
        return torch.from_numpy(latent).unsqueeze(0), hidden.unsqueeze(0), mask.unsqueeze(0)


def _checkpointing(model: nn.Module, mode: str) -> None:
    if mode == "off":
        model.disable_gradient_checkpointing()
    elif mode == "full":
        model.enable_gradient_checkpointing()
    else:
        selected = frozenset(model.transformer_blocks[::2])

        def alternate(block, *inputs):
            if block in selected:
                return checkpoint(block, *inputs, use_reentrant=False)
            return block(*inputs)

        model.enable_gradient_checkpointing(gradient_checkpointing_func=alternate)


def _qk_names(model: nn.Module) -> tuple[str, str]:
    prefix = f"transformer_blocks.{len(model.transformer_blocks) - 1}.attn"
    return f"{prefix}.norm_q.weight", f"{prefix}.norm_k.weight"


def _tracker(model: nn.Module) -> ft.WeightDeltaTracker:
    # Three BF16 4096x4096 projections and both image projections fit the 128 MiB budget.
    count = len(model.transformer_blocks)
    names = ["img_in.weight", "proj_out.weight", *_qk_names(model)]
    names.extend(f"transformer_blocks.{i}.attn.to_q.weight" for i in sorted({0, count // 2, count - 1}))
    return ft.WeightDeltaTracker(names=names)


def _shapes(model: nn.Module) -> dict[str, torch.Size]:
    return {name: value.shape for name, value in model.state_dict().items()}


def _check_dense_source(path: Path, expected: dict[str, torch.Size]) -> None:
    """Diffusers directory loading can silently initialize missing or discard extra tensors."""
    if path.is_dir() and is_prequantized_hf_dir(path, component="transformer", strict=True):
        raise ValueError("Full FT requires a dense Qwen Image 2.1 transformer")
    files = resolve_weight_files_in_dir(path, "transformer") if path.is_dir() else [path]
    shapes = {}
    for file in files:
        if file.suffix != ".safetensors" or not file.is_file():
            raise ValueError(f"Expected local dense safetensors: {file}")
        with safe_open(file, framework="pt", device="cpu") as handle:
            for name in sorted(handle.keys()):
                tensor = handle.get_slice(name)
                if name in shapes or tensor.get_dtype() not in {"BF16", "F16", "F32"}:
                    raise ValueError(f"Duplicate or non-dense weight: {name}")
                shapes[name] = torch.Size(tensor.get_shape())
    # The single-file loader strictly checks and converts packed ComfyUI projections itself.
    if path.is_dir() and shapes != expected:
        raise ValueError("Qwen Diffusers weights do not match the full single-file inference schema")


def _model(args: argparse.Namespace) -> nn.Module:
    from diffusers import QwenImage21Transformer2DModel

    source = args.resume / "model.safetensors" if args.resume else args.dit
    if args.dry_run_cpu:
        model = QwenImage21Transformer2DModel(**TINY_CONFIG).bfloat16()
        if source:
            model.load_state_dict(load_file(source, device="cpu"), strict=True)
    else:
        # The inference loader constructs the default architecture for a single file.
        with torch.device("meta"):
            reference = QwenImage21Transformer2DModel()
        expected = _shapes(reference)
        _check_dense_source(source, expected)
        model = load_qwen_image_2_1_transformer(str(source), dtype=torch.bfloat16, device="cpu")
        if _shapes(model) != expected or len(model.transformer_blocks) != 32:
            raise ValueError("Expected the dense 32-block Qwen Image 2.1 DiT")
        for key in ("num_attention_heads", "attention_head_dim", "causal_condition", "eps"):
            if model.config[key] != reference.config[key]:
                raise ValueError(f"Qwen single-file inference requires default {key}")
        if tuple(model.config.axes_dims_rope) != tuple(reference.config.axes_dims_rope):
            raise ValueError("Qwen single-file inference requires default axes_dims_rope")
        model.to(device="cuda")
    _checkpointing(model, args.gradient_checkpointing)
    return model.train()


def _synthetic_batch():
    return torch.randn(1, 64, 4, 4), torch.randn(1, 5, 4096), torch.ones(1, 5, dtype=torch.bool)


def _backward(model: nn.Module, batch, grad_accum: int) -> float:
    param = next(model.parameters())
    latent, hidden, mask = batch
    x = latent.to(device=param.device, dtype=torch.float32)
    noise = torch.randn_like(x)
    sigmas = sample_sigmas(x.shape[0], x.shape[2] * x.shape[3], device=x.device)
    noisy = mix_latents(x, noise, sigmas)
    prediction = forward_for_loss(model, noisy.to(param.dtype), hidden.to(param), mask.to(x.device), sigmas)
    loss = nn.functional.mse_loss(prediction.float(), velocity_target(noise, x))
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite Qwen Image 2.1 loss")
    (loss / grad_accum).backward()
    return loss.item()


def _config(args: argparse.Namespace, data: OfflineCache | None) -> dict:
    fields = ("optimizer", "lr", "max_grad_norm", "weight_decay", "final_qk_norm_decay", "grad_accum",
              "cfg_dropout", "gradient_checkpointing", "seed", "dry_run_cpu")
    return {**{key: getattr(args, key) for key in fields}, "family": FAMILY,
            "cache_manifest": data.manifest if data is not None else None}


def _metadata(config: dict, step: int, checkpoint_id: str) -> dict:
    return {
        "ss_model_family": FAMILY, "step": step, "optimizer": config["optimizer"],
        "checkpoint_id": checkpoint_id, "dry_run_cpu": config["dry_run_cpu"],
        "caption_dropout_rate": config["cfg_dropout"],
    }


def _read_resume(args: argparse.Namespace, config: dict) -> dict:
    state = torch.load(args.resume / "trainer_state.pt", map_location="cpu", weights_only=True, mmap=True)
    if state["config"] != config:
        raise ValueError("Resume training options or cache manifest mismatch")
    step = state["step"]
    if type(step) is not int or not 0 < step < args.max_train_steps:
        raise ValueError("Resume step must be positive and below max_train_steps")
    if state["data_cursor"] != step * args.grad_accum:
        raise ValueError("Invalid resume data_cursor")
    ft.verify_safetensors_header(
        args.resume / "model.safetensors", metadata=_metadata(config, step, state["checkpoint_id"]),
    )
    return state


def _check_space(root: Path, model: nn.Module, state: dict | None) -> None:
    budget = sum(p.nbytes for p in model.state_dict().values()) + (1 << 20)
    if state is not None:
        moments = state["optimizer_state"]["state"].values()
        budget += sum(t.nbytes for row in moments for t in row.values() if isinstance(t, torch.Tensor))
        for key in ("master_params", "fp32_params", "delta_snapshot"):
            budget += sum(p.nbytes for p in state[key].values())
    if shutil.disk_usage(root).free < 2 * budget:
        raise OSError(f"Need at least {2 * budget} free bytes before writing checkpoint")


def _write_json(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _save(args, config, model, optimizer, masters, tracker, shapes, metrics) -> None:
    """Publish each completed step atomically. The final model is a hard link, never a second payload."""
    step = metrics["step"]
    root = args.export_dir
    dest = root / f"state-step{step:08d}"
    if dest.exists():
        raise FileExistsError(f"Refusing to replace an existing step: {dest}")
    checkpoint_id = os.urandom(16).hex()
    state = None
    if args.save_state:
        state = dict(ft.full_ft_state_dict(model, optimizer, masters), step=step, config=config,
                     data_cursor=metrics["data_cursor"], delta_snapshot=tracker._snapshot,
                     checkpoint_id=checkpoint_id)
    _check_space(root, model, state)
    delta = dict(step=step, **tracker.report(model))
    with tempfile.TemporaryDirectory(dir=root, suffix=".tmp") as tmp:
        staged = Path(tmp) / dest.name
        staged.mkdir()
        result = ft.save_full_ft_safetensors(
            model, staged / "model.safetensors", expected_shapes=shapes,
            metadata=_metadata(config, step, checkpoint_id), verify=True, readback_finite=False,
        )
        if state is not None:
            torch.save(state, staged / "trainer_state.pt")
        _write_json(staged / "weight_delta.json", delta)
        staged.rename(dest)
        if step == args.max_train_steps:
            final = root / FINAL_NAME
            os.link(dest / "model.safetensors", Path(tmp) / FINAL_NAME)
            _write_json(Path(tmp) / "weight_delta.json", delta)
            _write_json(Path(tmp) / "STATUS.json", dict(
                status="completed", **metrics, **config, model=str(final), resume=str(dest) if state else None,
                verified="header-only", num_tensors=result["num_tensors"], num_bytes=result["num_bytes"],
            ))
            for filename in (FINAL_NAME, "weight_delta.json", "STATUS.json"):
                os.replace(Path(tmp) / filename, root / filename)


def _run(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.random.default_generator.manual_seed(args.seed)
    if not args.dry_run_cpu:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("Full FT requires one BF16-capable GPU, use --dry_run_cpu for a CPU smoke test")
        torch.cuda.manual_seed(args.seed)
    root = args.export_dir
    root.mkdir(parents=True, exist_ok=True)
    final = root / FINAL_NAME
    has_results = any((root / name).exists() for name in (FINAL_NAME, "STATUS.json", "weight_delta.json"))
    if has_results and not (args.resume and final.is_file() and final.samefile(args.resume / "model.safetensors")):
        raise FileExistsError(f"Refusing to replace unrelated results in {root}")
    data = None if args.dry_run_cpu else OfflineCache(args.cache_dir)
    config = _config(args, data)
    state = _read_resume(args, config) if args.resume else None
    model = _model(args)
    shapes = _shapes(model)
    groups = ft.partition_full_ft_params(model, **ft.full_ft_policy(FAMILY))
    optimizer, masters = ft.build_full_ft_optimizer(
        model, groups, optimizer=args.optimizer, lr=args.lr, weight_decay=args.weight_decay,
    )
    print(json.dumps(dict(**config, parameters=groups.counts)), flush=True)
    tracker = _tracker(model)
    step = cursor = 0
    if state is None:
        tracker.capture(model)
    else:
        ft.load_full_ft_state_dict(state, model, optimizer, masters)
        step, cursor = state["step"], state["data_cursor"]
        tracker._snapshot = state["delta_snapshot"]
        tracker.report(model)  # Validate the original baseline before taking a step.
        del state
    while step < args.max_train_steps:
        loss = 0.0
        for _ in range(args.grad_accum):
            batch = data[cursor] if data is not None else _synthetic_batch()
            loss += _backward(model, batch, args.grad_accum) / args.grad_accum
            cursor += 1
        norm = ft.step_full_ft_optimizer(
            model, optimizer, masters, max_grad_norm=args.max_grad_norm,
            final_qk_norm_decay=args.final_qk_norm_decay, qk_names=_qk_names(model),
        )
        step += 1
        metrics = {"step": step, "data_cursor": cursor, "loss": loss, "grad_norm": norm}
        print(json.dumps(metrics, allow_nan=False), flush=True)
        if step == args.max_train_steps or (args.save_every and step % args.save_every == 0):
            _save(args, config, model, optimizer, masters, tracker, shapes, metrics)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    threads = torch.get_num_threads()
    try:
        _validate(args)
        if args.dry_run_cpu:
            torch.set_num_threads(1)
        _run(args)
    except (ValueError, OSError, FloatingPointError) as exc:
        parser.error(str(exc))
    finally:
        if args.dry_run_cpu:
            torch.set_num_threads(threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
