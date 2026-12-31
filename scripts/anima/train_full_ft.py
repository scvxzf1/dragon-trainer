#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-device BF16 full fine-tuning for the 28-block Anima DiT.

Use --dit MODEL.safetensors --cache_dir DIR for paired offline Anima caches
or --dry_run_cpu for a two-block synthetic smoke test. Each microbatch is one
image. Steps count optimizer updates. Resume from a state-step directory with
the same training options and a larger --max_train_steps.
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
import time
import uuid
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.training import full_ft_core as core
from library.training.flow_step import mix_latents, velocity_target

_OPTIMIZERS = ("bf16_adamw_sr", "muon_adamw", "adafactor_fp32")
_MODEL_NAME = "anima_full_ft.safetensors"


class Batch(NamedTuple):
    latents: Tensor
    prompt: Tensor
    source_mask: Tensor
    t5_ids: Tensor
    t5_mask: Tensor


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dit", type=Path, help="Dense Anima 2B safetensors file")
    p.add_argument("--cache_dir", type=Path, help="Tree of *_anima.npz and *_anima_te.safetensors pairs")
    p.add_argument("--export_dir", type=Path, default=Path("/tmp/runs/anima_full_ft"), help="Run directory")
    p.add_argument("--dry_run_cpu", action="store_true", help="Use a tiny model and synthetic data only")
    p.add_argument("--optimizer", choices=_OPTIMIZERS, default=_OPTIMIZERS[0], help="Full FT optimizer")
    p.add_argument("--lr", type=float, default=5e-6, help="Constant learning rate")
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--max_grad_norm", type=float, default=1.0, help="Use 0 to disable clipping")
    p.add_argument("--final_qk_norm_decay", type=float, default=0.0, help="Pull final self-attention Q/K gains toward 1")
    p.add_argument("--gradient_checkpointing", choices=("full", "every_other", "off"), default="full")
    p.add_argument("--grad_accum", type=int, default=1, help="Microbatches per update")
    p.add_argument("--max_train_steps", type=int, default=4, help="Absolute final optimizer step")
    p.add_argument("--seed", type=int, default=936)
    p.add_argument("--allow_unfreeze_llm_adapter", action="store_true",
                   help="DANGER: train the Qwen3 to T5 adapter at --lr. This can damage alignment.")
    p.add_argument("--resume", type=Path, help="Saved state-step directory or completed run directory")
    p.add_argument("--save_every", type=int, default=0, help="Save intermediate restart states every N steps")
    p.add_argument("--no_save_state", dest="save_state", action="store_false", help="Export final weights only")
    return p


def _validate(args: argparse.Namespace) -> None:
    if args.max_train_steps < 1 or args.grad_accum < 1 or not 0 <= args.seed < 2**64:
        raise ValueError("Expected positive max_train_steps and grad_accum, and a uint64 seed")
    if args.save_every < 0 or (args.save_every and not args.save_state):
        raise ValueError("save_every must be nonnegative and requires saving state")
    if not 0 <= args.final_qk_norm_decay <= 1 or args.lr <= 0:
        raise ValueError("Expected final_qk_norm_decay in [0, 1] and positive lr")
    for key in ("lr", "weight_decay", "max_grad_norm"):
        if not 0 <= getattr(args, key) <= torch.finfo(torch.float32).max:
            raise ValueError(f"Invalid {key}")
    if args.dry_run_cpu:
        if args.dit or args.cache_dir:
            raise ValueError("--dry_run_cpu cannot use real model or cache paths")
    elif not args.cache_dir or not (args.dit or args.resume):
        raise ValueError("Real mode requires --cache_dir and --dit or --resume")
    if args.resume and args.dit:
        raise ValueError("--resume supplies its own model, omit --dit")
    if args.resume and (args.resume / "STATUS.json").is_file():
        status = json.loads((args.resume / "STATUS.json").read_text(encoding="utf-8"))
        args.resume = args.resume / f"state-step{status['step']:08d}"
    final = args.export_dir / _MODEL_NAME
    if any((args.export_dir / name).exists() for name in (_MODEL_NAME, "STATUS.json", "weight_delta.json")):
        if not args.resume or not final.samefile(args.resume / "model.safetensors"):
            raise FileExistsError(f"Refusing to overwrite an unrelated run in {args.export_dir}")


class OfflineCache:
    """Cycle through paired sidecars without loading a VAE, tokenizer or text encoder."""

    def __init__(self, root: Path):
        from library.anima.strategy import AnimaLatentsCachingStrategy, AnimaTextEncoderOutputsCachingStrategy

        self.latent = AnimaLatentsCachingStrategy(True, 1, False)
        # Always run the live adapter, even when a cache includes post-adapter features.
        self.text = AnimaTextEncoderOutputsCachingStrategy(True, 1, False, cache_llm_adapter_outputs=False)
        self.pairs = []
        digest = hashlib.sha256()
        remaining = set(root.rglob("*_anima_te.safetensors"))
        for path in sorted(root.rglob("*_anima.npz")):
            match = re.fullmatch(r"(.+)_(\d+)x(\d+)_anima\.npz", path.name)
            if not match:
                raise ValueError(f"Invalid Anima latent filename: {path}")
            text = path.with_name(match[1] + "_anima_te.safetensors")
            if text not in remaining or not self.text.is_disk_cached_outputs_expected(str(text)):
                raise ValueError(f"Missing, ambiguous or invalid Anima text cache: {text}")
            remaining.remove(text)
            with np.load(path, allow_pickle=False) as data:
                sizes = [re.fullmatch(r"latents_(\d+)x(\d+)", key) for key in data.files]
            buckets = [(int(m[2]) * 8, int(m[1]) * 8) for m in sizes if m]
            if len(buckets) != 1 or any(d <= 0 or d % 16 for d in buckets[0]):
                raise ValueError(f"Expected one patch-aligned Anima latent bucket: {path}")
            self.pairs.append((path, text, buckets[0], (int(match[2]), int(match[3]))))
            for item in (path, text):
                stat = item.stat()
                digest.update(json.dumps([str(item.relative_to(root)), stat.st_size, stat.st_mtime_ns]).encode())
        if not self.pairs or remaining:
            raise ValueError(f"Expected paired Anima latent and text caches under {root}")
        self.manifest = digest.hexdigest()

    def __getitem__(self, cursor: int) -> Batch:
        path, text, bucket, original = self.pairs[cursor % len(self.pairs)]
        x, size, _, _, _ = self.latent.load_latents_from_disk(str(path), bucket)
        if tuple(size) != original or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Invalid Anima latents or original size: {path}")
        latents = torch.from_numpy(x)[None]
        if latents.ndim == 5:
            latents = latents.squeeze(2)
        h, source, ids, target, rate = self.text.load_outputs_npz(str(text))
        if (source.ndim != 1 or target.ndim != 1 or h.shape != (source.numel(), 1024)
                or ids.shape != target.shape or ids.dtype != torch.long or not torch.isfinite(h).all()
                or not h.is_floating_point() or not 0 <= rate.item() <= 1):
            raise ValueError(f"Invalid Anima text features: {text}")
        for mask in (source, target):
            if not mask.any() or not ((mask == 0) | (mask == 1)).all():
                raise ValueError(f"Invalid text mask: {text}")
        if ids.min() < 0 or ids.max() >= 32128:
            raise ValueError(f"Invalid T5 IDs: {text}")
        # Dropout mutates its arguments, so never hand it mmap-backed tensors.
        if rate.item():
            from library.anima.strategy import AnimaTextEncodingStrategy

            h, source, ids, target = (t.clone() for t in (h, source, ids, target))
            AnimaTextEncodingStrategy().apply_caption_dropout_inplace(
                rate.reshape(1), prompt_embeds=h[None], attn_mask=source[None],
                t5_input_ids=ids[None], t5_attn_mask=target[None],
            )
        return Batch(latents, h[None], source[None], ids[None], target[None])


def _synthetic_batch(seed: int, cursor: int) -> Batch:
    rng = torch.Generator().manual_seed((seed + cursor + 1) % 2**64)
    mask = torch.arange(8)[None] < 3
    return Batch(
        torch.randn(1, 16, 4, 4, generator=rng),
        torch.randn(1, 8, 32, generator=rng) * mask.unsqueeze(-1),
        mask, torch.tensor([[4, 7, 1, 0, 0, 0, 0, 0]]), mask.clone(),
    )


def _tiny_model() -> nn.Module:
    from library.anima.models import Anima, LLMAdapter

    model = Anima(
        max_img_h=8, max_img_w=8, max_frames=1, in_channels=16, out_channels=16,
        patch_spatial=2, patch_temporal=1, model_channels=64, num_blocks=2, num_heads=2,
        adaln_lora_dim=16, crossattn_emb_channels=32, use_llm_adapter=False,
    )
    model.llm_adapter = LLMAdapter(
        32, 32, 32, num_layers=1, num_heads=2, embed=nn.Embedding(64, 32), self_attn=True,
    )
    model.use_llm_adapter = True
    return model.bfloat16()


def _export_weights(model: nn.Module) -> dict[str, Tensor]:
    """Invert the Anima loader's block fusions. RoPE buffers and inactive guidance are regenerated."""
    from library.anima.weights import _ADALN_BRANCH_ORDER
    from networks.attn_fuse import ATTN_FUSE_SPECS

    weights = {k: p.detach() for k, p in model.named_parameters() if not k.startswith("pooled_text_proj.")}
    for index in range(len(model.blocks)):
        prefix = f"blocks.{index}."
        for spec in ATTN_FUSE_SPECS:
            attn = prefix + spec.attn_type + "."
            fused = weights.pop(attn + spec.fused_letters + "_proj.weight")
            chunks = fused.chunk(len(spec.component_letters), dim=0)
            for letter, chunk in zip(spec.component_letters, chunks, strict=True):
                weights[attn + letter + "_proj.weight"] = chunk
        downs = weights.pop(prefix + "adaln_fused_down.1.weight").chunk(len(_ADALN_BRANCH_ORDER), dim=0)
        for name, down in zip(_ADALN_BRANCH_ORDER, downs, strict=True):
            weights[prefix + f"adaln_modulation_{name}.1.weight"] = down
            weights[prefix + f"adaln_modulation_{name}.2.weight"] = weights.pop(prefix + f"adaln_up_{name}.weight")
    return weights


def _dense_layout(path: Path, *, allow_unfreeze: bool):
    from library.anima.checkpoint import inspect_anima_checkpoint

    if not path.is_file() or path.suffix != ".safetensors":
        raise ValueError("Expected one dense Anima .safetensors file")
    layout = inspect_anima_checkpoint(path)
    if layout.num_blocks != 28:
        raise ValueError("This benchmark requires a 28-block Anima 2B checkpoint")
    with safe_open(path, "pt", device="cpu") as handle:
        for name in handle.keys():
            dtype = handle.get_slice(name).get_dtype()
            if dtype not in ("BF16", "F16", "F32"):
                raise ValueError(f"Expected dense Anima weights: {name}")
            # Protect frozen alignment even across the initial conversion to the benchmark dtype.
            if not allow_unfreeze and dtype != "BF16" and name.startswith(layout.key_prefix + "llm_adapter."):
                weight = handle.get_tensor(name)
                if not torch.equal(weight, weight.bfloat16().to(weight.dtype)):
                    raise ValueError(f"BF16 conversion would change frozen llm_adapter weight: {name}")
    return layout


def _load_model(args: argparse.Namespace) -> nn.Module:
    path = args.resume / "model.safetensors" if args.resume else args.dit
    if args.dry_run_cpu:
        model = _tiny_model()
        if path:
            from safetensors.torch import load_file
            from library.anima.weights import _transform_anima_state_dict

            core.verify_safetensors_header(path, expected_shapes=_export_weights(model))
            weights = _transform_anima_state_dict(load_file(path), dit_weight_dtype=None, target_device="cpu")
            model.load_state_dict(model.state_dict() | weights, strict=True)
    else:
        from library.anima.weights import load_anima_model

        layout = _dense_layout(path, allow_unfreeze=args.allow_unfreeze_llm_adapter)
        model = load_anima_model(
            device="cuda", dit_path=str(path.resolve()), attn_mode="torch", loading_device="cuda",
            dit_weight_dtype=torch.bfloat16, checkpoint_layout=layout,
        )
        # Non-persistent buffers such as llm_adapter.rotary_emb.inv_freq aren't assigned from disk.
        model.to(device="cuda", dtype=torch.bfloat16)
    model.train()
    if args.gradient_checkpointing == "full":
        model.enable_gradient_checkpointing()
    else:
        model.enable_selective_checkpointing(args.gradient_checkpointing)
    return model


def _partition(model: nn.Module, *, allow_unfreeze_llm_adapter: bool = False) -> core.FullFtParamGroups:
    policy = core.full_ft_policy("anima", llm_adapter_lr=0)
    if allow_unfreeze_llm_adapter:
        print("DANGER: llm_adapter is trainable. Qwen3 to T5 alignment can change.", file=sys.stderr)
        policy["frozen_prefixes"] = ()
    # The loader reinitializes this optional distillation head. It is absent from the base DiT forward.
    if hasattr(model, "pooled_text_proj"):
        policy["frozen_prefixes"] += ("pooled_text_proj",)
    groups = core.partition_full_ft_params(model, **policy)
    adapter = [p for name, p in model.named_parameters() if name.startswith("llm_adapter.")]
    if not adapter or any(p.requires_grad != allow_unfreeze_llm_adapter for p in adapter):
        raise ValueError("Missing llm_adapter parameters or invalid freeze policy")
    return groups


def _qk_names(model: nn.Module) -> tuple[str, str]:
    prefix = f"blocks.{len(model.blocks) - 1}.self_attn."
    return prefix + "q_norm.weight", prefix + "k_norm.weight"


def forward_for_loss(model: nn.Module, noisy: Tensor, batch: Batch, sigma: Tensor) -> Tensor:
    """Only the text adapter receives token masks. All T5 positions reach DiT cross-attention."""
    if noisy.ndim != 5 or noisy.shape[1:3] != (16, 1):
        raise ValueError("Anima expects (B, 16, 1, H, W) latents")
    dtype = next(model.parameters()).dtype
    device = noisy.device
    padding = torch.zeros(noisy.size(0), 1, *noisy.shape[-2:], device=device, dtype=dtype)
    prediction = model(
        noisy.to(dtype), sigma.to(device=device, dtype=dtype), batch.prompt.to(device=device, dtype=dtype),
        padding_mask=padding, target_input_ids=batch.t5_ids.to(device),
        target_attention_mask=batch.t5_mask.to(device), source_attention_mask=batch.source_mask.to(device),
    )
    if prediction.shape != noisy.shape:
        raise ValueError(f"Unexpected Anima prediction shape: {prediction.shape}")
    return prediction.squeeze(2)


def _backward(model: nn.Module, batch: Batch, grad_accum: int) -> float:
    x = batch.latents.to(device=next(model.parameters()).device, dtype=torch.float32)
    noise = torch.randn_like(x)
    sigma = torch.rand(x.shape[0], device=x.device, dtype=torch.float32)
    noisy = mix_latents(x, noise, sigma).unsqueeze(2)
    prediction = forward_for_loss(model, noisy, batch, sigma)
    loss = nn.functional.mse_loss(prediction.float(), velocity_target(noise, x))
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite Anima loss")
    (loss / grad_accum).backward()
    return loss.item()


def _tracker(model: nn.Module) -> core.WeightDeltaTracker:
    """Track every adapter tensor plus representative backbone projections and final gains."""
    n = len(model.blocks)
    names = ["x_embedder.proj.1.weight", "final_layer.linear.weight", *_qk_names(model)]
    names.extend(f"blocks.{i}.self_attn.qkv_proj.weight" for i in sorted({0, n // 2, n - 1}))
    return core.WeightDeltaTracker(names, prefixes=("llm_adapter.",), max_snapshot_bytes=512 << 20)


def _delta(model: nn.Module, tracker: core.WeightDeltaTracker, allow_unfreeze: bool) -> dict:
    report = tracker.report(model)
    adapter = {name for name in report["rms_delta_by_name"] if name.startswith("llm_adapter.")}
    changed = adapter.difference(report["zero_delta_names"])
    report.update(llm_adapter_checked=len(adapter), llm_adapter_changed=len(changed))
    if not adapter or (changed and not allow_unfreeze):
        raise RuntimeError(f"Frozen llm_adapter check failed: llm_adapter_changed={len(changed)} {sorted(changed)}")
    return report


def _config(args: argparse.Namespace, data: OfflineCache | None) -> dict:
    keys = ("optimizer", "lr", "weight_decay", "max_grad_norm", "final_qk_norm_decay", "gradient_checkpointing",
            "grad_accum", "seed", "dry_run_cpu", "allow_unfreeze_llm_adapter")
    return {k: getattr(args, k) for k in keys} | {
        "cache_manifest": data.manifest if data is not None else None,
        "llm_adapter_lr": args.lr if args.allow_unfreeze_llm_adapter else 0.0,
    }


def _metadata(config: dict, step: int, checkpoint_id: str) -> dict:
    return dict(family="anima", step=step, checkpoint_id=checkpoint_id, optimizer=config["optimizer"],
                dry_run_cpu=config["dry_run_cpu"], llm_adapter_lr=config["llm_adapter_lr"])


def _load_state(args: argparse.Namespace, config: dict) -> dict:
    state = torch.load(args.resume / "trainer_state.pt", map_location="cpu", weights_only=True, mmap=True)
    if state["config"] != config:
        raise ValueError("Resume training configuration, adapter freeze policy or cache manifest mismatch")
    step = state["step"]
    if type(step) is not int or not 0 < step < args.max_train_steps:
        raise ValueError("Resume step must be positive and below max_train_steps")
    if type(state["data_cursor"]) is not int or state["data_cursor"] != step * args.grad_accum:
        raise ValueError("Invalid resume data_cursor")
    core.verify_safetensors_header(
        args.resume / "model.safetensors", metadata=_metadata(config, step, state["checkpoint_id"]),
    )
    return state


def _check_disk(root: Path, model: nn.Module, state: dict | None) -> None:
    size = sum(t.nbytes for t in model.parameters()) + (1 << 20)
    if state:
        for key in ("delta_snapshot", "master_params", "fp32_params"):
            size += sum(t.nbytes for t in state[key].values())
        for row in state["optimizer_state"]["state"].values():
            size += sum(t.nbytes for t in row.values() if isinstance(t, Tensor))
    if shutil.disk_usage(root).free < 2 * size:
        raise OSError(f"Need at least {2 * size} free bytes to save the checkpoint")


def _save(args, config, model, optimizer, masters, tracker, step, cursor, metrics) -> None:
    root = args.export_dir
    dest = root / f"state-step{step:08d}"
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}")
    delta = _delta(model, tracker, args.allow_unfreeze_llm_adapter)
    print(f"step={step} llm_adapter_changed={delta['llm_adapter_changed']}", flush=True)
    checkpoint_id = uuid.uuid4().hex
    state = None
    if args.save_state:
        # The shared tracker has no state_dict. Preserve its original CPU baseline across restarts.
        state = core.full_ft_state_dict(model, optimizer, masters) | dict(
            step=step, data_cursor=cursor, config=config, checkpoint_id=checkpoint_id, delta_snapshot=tracker._snapshot,
        )
    root.mkdir(parents=True, exist_ok=True)
    _check_disk(root, model, state)
    with tempfile.TemporaryDirectory(dir=root, prefix=".anima-") as tmp:
        staged = Path(tmp)
        export = staged / "model.safetensors"
        info = core.save_full_ft_safetensors(
            _export_weights(model), export, metadata=_metadata(config, step, checkpoint_id),
            verify=True, readback_finite=False,
        )
        if not args.dry_run_cpu:
            from library.anima.checkpoint import inspect_anima_checkpoint

            inspect_anima_checkpoint(export)
        if state:
            torch.save(state, staged / "trainer_state.pt")
            os.replace(staged, dest)
            export = dest / export.name
        if step == args.max_train_steps:
            status = dict(
                status="completed", step=step, data_cursor=cursor, config=config, **metrics,
                llm_adapter_changed=delta["llm_adapter_changed"], export=_MODEL_NAME,
                num_tensors=info["num_tensors"], num_bytes=info["num_bytes"], verification="header-only",
                resume=dest.name if state else None,
            )
            with tempfile.TemporaryDirectory(dir=root, prefix=".final-") as work:
                final = Path(work) / _MODEL_NAME
                os.link(export, final)
                os.replace(final, root / final.name)
                for name, payload in (("weight_delta.json", delta), ("STATUS.json", status)):
                    file = Path(work) / name
                    file.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
                    os.replace(file, root / name)


def _run(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.default_generator.manual_seed(args.seed)
    if not args.dry_run_cpu:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("Real Anima full FT requires a GPU with native BF16 support")
        torch.cuda.manual_seed(args.seed)
    data = None if args.dry_run_cpu else OfflineCache(args.cache_dir)
    config = _config(args, data)
    state = _load_state(args, config) if args.resume else None
    model = _load_model(args)
    groups = _partition(model, allow_unfreeze_llm_adapter=args.allow_unfreeze_llm_adapter)
    print(f"Anima full FT optimizer={args.optimizer} groups={groups.counts} llm_adapter_lr={config['llm_adapter_lr']}")
    optimizer, masters = core.build_full_ft_optimizer(
        model, groups, optimizer=args.optimizer, lr=args.lr, weight_decay=args.weight_decay,
    )
    tracker = _tracker(model)
    step = cursor = 0
    if state:
        core.load_full_ft_state_dict(state, model, optimizer, masters)
        tracker._snapshot = state["delta_snapshot"]
        _delta(model, tracker, args.allow_unfreeze_llm_adapter)
        step, cursor = state["step"], state["data_cursor"]
        del state
    else:
        tracker.capture(model)
    while step < args.max_train_steps:
        start = time.perf_counter()
        loss = 0.0
        for _ in range(args.grad_accum):
            batch = data[cursor] if data is not None else _synthetic_batch(args.seed, cursor)
            loss += _backward(model, batch, args.grad_accum) / args.grad_accum
            cursor += 1
        norm = core.step_full_ft_optimizer(
            model, optimizer, masters, max_grad_norm=args.max_grad_norm,
            final_qk_norm_decay=args.final_qk_norm_decay, qk_names=_qk_names(model),
        )
        step += 1
        metrics = dict(loss=loss, grad_norm=norm, step_seconds=time.perf_counter() - start)
        print(json.dumps(dict(step=step, data_cursor=cursor, **metrics), allow_nan=False), flush=True)
        if step == args.max_train_steps or (args.save_every and step % args.save_every == 0):
            _save(args, config, model, optimizer, masters, tracker, step, cursor, metrics)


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
