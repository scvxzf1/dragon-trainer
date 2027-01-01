#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-device Krea-2-Raw dense BF16 flow matching with offline Anima latents and Krea text.

64 GiB: --dit krea2_raw_bf16.safetensors --cache_dir DIR --cpu_offload_optimizer
        --max_train_steps 100 --export_dir /tmp/runs/krea2 --save_state
CPU smoke: --dry_run_cpu --max_train_steps 1
Resume: replace --dit with --resume DIR/state-step00000100 and increase --max_train_steps.
Use 512/1024 buckets, avoid 768. FP8 and quantized inputs are unsupported.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import shutil
import sys
import tempfile
import uuid
import warnings
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor, nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.datasets.buckets import make_constant_token_bucket_resolutions
from library.models.krea2_raw.attention_backend import prepare_krea2_attention
from library.models.krea2_raw.dit import SingleMMDiTConfig, SingleStreamDiT
from library.models.krea2_raw.family import forward_for_loss
from library.models.krea2_raw.strategy import Krea2TextEncoderOutputsCachingStrategy, Krea2TextEncodingStrategy
from library.models.latent_space import ANIMA_F8C16_P2
from library.strategies.latent_geometry import validate_latent_shape
from library.training import full_ft_core as core
from library.training.flow_step import mix_latents, velocity_target

FAMILY = "krea2_raw"
EXPORT_NAME = "krea2_raw_bf16.safetensors"
TINY_CONFIG = SingleMMDiTConfig(
    features=32, heads=2, kvheads=1, tdim=32, multiplier=2, layers=2, channels=16, patch=2,
    txtdim=32, txtlayers=12, txtheads=2, txtkvheads=2,
)
Batch = tuple[Tensor, Tensor, Tensor]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--dit", type=Path, help="Single dense BF16 Krea-2-Raw safetensors")
    p.add_argument("--cache_dir", type=Path, help="Root of paired *_anima.npz and *_krea2_te.safetensors")
    p.add_argument("--strict_buckets", action="store_true", help="Reject buckets outside the 512/1024 tiers")
    p.add_argument("--optimizer", choices=("bf16_adamw_sr", "muon_adamw", "adafactor_fp32"), default="bf16_adamw_sr")
    p.add_argument("--cpu_offload_optimizer", action="store_true",
                   help="Offload optimizer state to CPU. Required on 64 GiB HBM.")
    p.add_argument("--offload_mode", choices=("auto", "state_only", "replica"), default="auto",
                   help="auto uses state_only for muon_adamw/bf16_adamw_sr (no CPU model copy) and replica for adafactor_fp32")
    p.add_argument("--gradient_checkpointing", choices=("full", "every_other", "off"), default="full")
    p.add_argument("--attn_mode", choices=("auto", "flash", "torch"), default="auto",
                   help="auto picks torch for --dry_run_cpu and flash on GPU")
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--max_grad_norm", type=float, default=1.0, help="0 disables clipping")
    p.add_argument("--final_qk_norm_decay", type=float, default=0.0, help="Per-step decay of final Q/K offsets to 0")
    p.add_argument("--grad_accum", type=int, default=1, help="Microbatches of one image per update")
    p.add_argument("--max_train_steps", type=int, default=1, help="Absolute optimizer step to stop at")
    p.add_argument("--seed", type=int, default=936)
    p.add_argument("--export_dir", type=Path, help="Default: a fresh directory under /tmp/runs")
    p.add_argument("--save_every", type=int, default=0, help="Intermediate export interval, 0 saves only at the end")
    p.add_argument("--save_state", action="store_true", help="Also save resumable optimizer state at each export")
    p.add_argument("--resume", type=Path, help="Previously saved state-step directory")
    p.add_argument("--dry_run_cpu", action="store_true", help="Use a tiny Krea DiT and synthetic CPU inputs")
    return p


def _validate(args: argparse.Namespace) -> None:
    if min(args.max_train_steps, args.grad_accum) < 1 or args.save_every < 0 or not 0 <= args.seed < 2**64:
        raise ValueError("Invalid max_train_steps, grad_accum, save_every or seed")
    for key in ("lr", "weight_decay", "max_grad_norm"):
        if not 0 <= getattr(args, key) <= torch.finfo(torch.float32).max:
            raise ValueError(f"Invalid {key}")
    if args.lr == 0 or not 0 <= args.final_qk_norm_decay <= 1:
        raise ValueError("lr must be positive and final_qk_norm_decay in [0, 1]")
    if args.resume and args.dit:
        raise ValueError("Use --resume without --dit")
    if args.dry_run_cpu:
        if args.dit or args.cache_dir:
            raise ValueError("--dry_run_cpu does not accept real weights or caches")
    elif not args.cache_dir or not (args.dit or args.resume):
        raise ValueError("Real training requires --cache_dir and --dit or --resume")
    if args.export_dir is None:
        args.export_dir = Path("/tmp/runs") / f"krea2_full_ft-{uuid.uuid4().hex[:12]}"
    for key, value in vars(args).items():
        if isinstance(value, Path):
            path = value.expanduser().resolve()
            if ".SYNC_STATE" in path.parts:
                raise ValueError("Reserved sync path")
            setattr(args, key, path)


def _check_input(path: Path) -> None:
    """Reject FP8 before the family loader can silently convert it to BF16."""
    if path.suffix != ".safetensors" or not path.is_file():
        raise ValueError(f"Expected one dense Krea safetensors file: {path}")
    with safe_open(path, "pt", device="cpu") as handle:
        types = {handle.get_slice(key).get_dtype() for key in handle.keys()}
        if "BF16" not in types or types - {"BF16", "F32"}:
            raise ValueError(f"Expected BF16 weights, FP8 and quantization are forbidden: {types}")


def _model(args: argparse.Namespace) -> SingleStreamDiT:
    """Load on CPU before creating any optional host optimizer copy."""
    config = TINY_CONFIG if args.dry_run_cpu else SingleMMDiTConfig.krea2_raw()
    if args.resume or args.dit:
        from library.models.krea2_raw.weights import load_krea2_dit

        path = args.resume / "model.safetensors" if args.resume else args.dit
        _check_input(path)
        model = load_krea2_dit(path, config=config, device="cpu", dtype=torch.bfloat16, eval=False)
    else:
        model = SingleStreamDiT(config).bfloat16()
    if any(p.is_meta or p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError("Expected materialized BF16 DiT parameters")
    model.train().requires_grad_(True)
    attn_mode = ("torch" if args.dry_run_cpu else "flash") if args.attn_mode == "auto" else args.attn_mode
    prepare_krea2_attention(
        model,
        attn_mode,
        dtype=torch.bfloat16,
        device="cpu" if args.dry_run_cpu else "cuda",
    )
    if args.gradient_checkpointing == "full":
        model.enable_gradient_checkpointing()
    else:
        model.enable_selective_checkpointing(args.gradient_checkpointing)
    # The block toggle handles its MLP but leaves long-sequence QKV recomputation enabled.
    for block in model.blocks:
        block.attn.gradient_checkpointing = block.gradient_checkpointing
    return model


def _qk_names(model: SingleStreamDiT) -> tuple[str, str]:
    prefix = f"blocks.{len(model.blocks) - 1}.attn.qknorm"
    return f"{prefix}.qnorm.scale", f"{prefix}.knorm.scale"


@torch.no_grad()
def _decay_qk(model: SingleStreamDiT, masters: dict[str, nn.Parameter], rate: float) -> None:
    # Krea RMSNorm multiplies by 1 + scale. Pull the gain to one by shrinking the offset.
    for name in _qk_names(model):
        weight = model.get_parameter(name)
        if masters:
            weight.copy_(masters[name].mul_(1 - rate))
        else:
            weight.copy_(core.stochastic_round_fp32_to_bf16(weight.float().mul_(1 - rate)))


def _partition(model: SingleStreamDiT) -> core.FullFtParamGroups:
    return core.partition_full_ft_params(model, **core.full_ft_policy(FAMILY))


def _resolve_offload_mode(args: argparse.Namespace) -> str:
    if not args.cpu_offload_optimizer:
        return "none"
    if args.offload_mode != "auto":
        if args.offload_mode == "state_only" and args.optimizer == "adafactor_fp32":
            raise ValueError("--offload_mode state_only supports muon_adamw and bf16_adamw_sr only; use replica for adafactor_fp32")
        return args.offload_mode
    return "replica" if args.optimizer == "adafactor_fp32" else "state_only"


def _read_cgroup_int(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw or raw == "max":
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if 0 < value < (1 << 60) else None


def _read_host_memory_limit_bytes() -> int | None:
    """Return effective container/host RAM limit (cgroup v2, cgroup v1, or /proc/meminfo)."""
    limits: list[int] = []
    for path in (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        value = _read_cgroup_int(path)
        if value is not None:
            limits.append(value)
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                if kb > 0:
                    limits.append(kb * 1024)
                break
    except (OSError, ValueError, IndexError):
        pass
    return min(limits) if limits else None


def _check_memory(args: argparse.Namespace, model: SingleStreamDiT) -> str:
    offload_mode = _resolve_offload_mode(args)
    groups = _partition(model)
    count = groups.counts["trainable"]
    weight_bytes = 2 * count
    if args.optimizer == "adafactor_fp32":
        state = count * 4  # FP32 masters alone, before factored statistics.
    else:
        state = core.estimate_param_group_bytes(groups, optim_mode=args.optimizer, ema_mode="off")["optim_state_bytes"]
    device_required = 4 * count + (0 if offload_mode != "none" else state)
    if offload_mode == "replica":
        host_train = 2 * weight_bytes + state  # deepcopy weights + full host.grad + optimizer state
        host_export = host_train + weight_bytes
    elif offload_mode == "state_only":
        host_train = state
        host_export = state + weight_bytes
    else:
        host_train = 0
        host_export = weight_bytes
    host_limit = _read_host_memory_limit_bytes()
    limit_str = f"{host_limit / 2**30:.2f}" if host_limit is not None else "unknown"
    print(
        f"Krea full FT: params={count} optimizer={args.optimizer} cpu_offload={args.cpu_offload_optimizer} "
        f"offload_mode={offload_mode} device_min_gib={device_required / 2**30:.2f} "
        f"host_train_gib={host_train / 2**30:.2f} host_export_gib={host_export / 2**30:.2f} "
        f"host_limit_gib={limit_str} (excludes activations and workspaces)",
        flush=True,
    )
    if not args.dry_run_cpu and device_required > torch.cuda.get_device_properties(0).total_memory:
        raise ValueError("Insufficient device memory for weights, gradients and state. Use --cpu_offload_optimizer")
    if not args.dry_run_cpu and host_limit is not None and max(host_train, host_export) > host_limit:
        raise ValueError(
            f"Insufficient container/host RAM for {args.optimizer} ({offload_mode}): "
            f"need train={host_train / 2**30:.2f} GiB export={host_export / 2**30:.2f} GiB "
            f"but limit={host_limit / 2**30:.2f} GiB. Use --optimizer muon_adamw --cpu_offload_optimizer "
            f"--offload_mode state_only or raise container memory limit."
        )
    return offload_mode


class Update:
    """One synchronous optimizer step with optional state-only or replica CPU offload."""

    def __init__(self, model: SingleStreamDiT, args: argparse.Namespace):
        self.offload_mode = _check_memory(args, model)
        self.args = args
        if self.offload_mode == "replica":
            self.target = copy.deepcopy(model)
            self.model = model.to("cpu" if args.dry_run_cpu else "cuda")
        else:
            self.model = model.to("cpu" if args.dry_run_cpu else "cuda")
            self.target = self.model
        self.optimizer, self.masters = core.build_full_ft_optimizer(
            self.target, _partition(self.target), optimizer=args.optimizer, lr=args.lr, weight_decay=args.weight_decay,
        )

    @torch.no_grad()
    def _step_state_only(self) -> float:
        import math
        from library.training.full_ft_core import optim as core_optim

        trainable = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        norms = []
        for name, p in trainable:
            if p.grad is None:
                raise FloatingPointError(f"Missing gradient: {name}")
            norms.append(torch.linalg.vector_norm(p.grad, dtype=torch.float32))
        norm = torch.linalg.vector_norm(torch.stack(norms))
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite gradient or total gradient norm")
        scale = (self.args.max_grad_norm / (norm + 1e-6)).clamp(max=1) if self.args.max_grad_norm > 0 else None
        stochastic = isinstance(self.optimizer, core.BF16AdamWSR)
        for group in self.optimizer.param_groups:
            dtype = torch.bfloat16 if group["state_dtype"] == "bf16" else torch.float32
            limit = torch.finfo(dtype).max
            if group["kind"] == "adamw":
                limit = math.sqrt(limit)
            for p in group["params"]:
                if p.grad is None:
                    continue
                if scale is not None:
                    p.grad.mul_(scale)
                if not bool(torch.isfinite(torch.linalg.vector_norm(p, ord=math.inf)).item()) or not bool(
                    (torch.linalg.vector_norm(p.grad, ord=math.inf).float() <= limit).item()
                ):
                    raise FloatingPointError("Non-finite or out-of-range gradient or parameter.")
                host_state = self.optimizer.state[p]
                dev_state = {
                    k: (v.to(device=p.device, dtype=dtype, non_blocking=False) if isinstance(v, Tensor) else v)
                    for k, v in host_state.items()
                }
                if group["kind"] == "muon":
                    core_optim._muon_update(p, p.grad, dev_state, group)
                else:
                    core_optim._adamw_update(p, p.grad, dev_state, group, stochastic)
                for k, v in dev_state.items():
                    if isinstance(v, Tensor):
                        if k in host_state and host_state[k].device.type == "cpu":
                            host_state[k].copy_(v)
                        else:
                            host_state[k] = v.to(device="cpu", copy=True)
                    else:
                        host_state[k] = v
                del dev_state
                p.grad = None
        if self.args.final_qk_norm_decay:
            _decay_qk(self.model, self.masters, self.args.final_qk_norm_decay)
        return norm.item()

    @torch.no_grad()
    def step(self) -> float:
        if self.offload_mode == "state_only":
            return self._step_state_only()
        if self.target is not self.model:
            for p, host in zip(self.model.parameters(), self.target.parameters(), strict=True):
                host.grad = None if p.grad is None else p.grad.detach().to("cpu", copy=True)
                p.grad = None
        norm = core.step_full_ft_optimizer(
            self.target, self.optimizer, self.masters, max_grad_norm=self.args.max_grad_norm,
        )
        if self.args.final_qk_norm_decay:
            _decay_qk(self.target, self.masters, self.args.final_qk_norm_decay)
        if self.target is not self.model:
            for p, host in zip(self.model.parameters(), self.target.parameters(), strict=True):
                p.copy_(host)
        return norm


def _latent_bucket(path: Path) -> tuple[str, tuple[int, int]]:
    # The filename stores the original WH, while the NPZ uses latent HW.
    with np.load(path, allow_pickle=False) as archive:
        keys = [k for k in archive.files if re.fullmatch(r"latents_\d+x\d+", k)]
        if not keys and "latents" in archive:
            key = "latents"
            h, w = archive[key].shape[-2:]
        elif len(keys) == 1:
            key = keys[0]
            h, w = map(int, key.removeprefix("latents_").split("x"))
        else:
            raise ValueError(f"Missing or ambiguous latent bucket: {path}")
    if min(h, w) <= 0 or h % ANIMA_F8C16_P2.patch_spatial or w % ANIMA_F8C16_P2.patch_spatial:
        raise ValueError(f"Invalid patch geometry in {path}: {h}x{w}")
    stride = ANIMA_F8C16_P2.vae_spatial_compression
    return key, (w * stride, h * stride)


class OfflineCache:
    """A deterministic stream of paired sidecars. Never instantiate a VAE or text encoder."""

    def __init__(self, root: Path, strict: bool = False):
        self.samples = []
        self.manifest = []
        self.text = Krea2TextEncoderOutputsCachingStrategy()
        self.encoding = Krea2TextEncodingStrategy()
        recommended = {(512, 512), (1024, 1024)}
        for side in (512, 1024):
            recommended.update(make_constant_token_bucket_resolutions((side, side)))
        other = set()
        for path in sorted(root.rglob("*_anima.npz")):
            match = re.fullmatch(r"(.+)_\d+x\d+_anima\.npz", path.name)
            if not match:
                raise ValueError(f"Invalid Anima latent filename: {path}")
            text = path.with_name(match[1] + "_krea2_te.safetensors")
            if not text.is_file():
                raise ValueError(f"Missing paired Krea text cache: {text}")
            key, bucket = _latent_bucket(path)
            if bucket not in recommended:
                other.add(bucket)
            self.samples.append((path, text, key, bucket))
            for source in (path, text):
                stat = source.stat()
                self.manifest.append((str(source.relative_to(root)), stat.st_size, stat.st_mtime_ns))
        if not self.samples:
            raise ValueError(f"No paired Krea caches under {root}")
        if other:
            message = f"Unexpected buckets {sorted(other)}. Prefer 512/1024 buckets and avoid the 768 tier."
            if strict:
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)

    def __getitem__(self, cursor: int) -> Batch:
        path, text, key, bucket = self.samples[cursor % len(self.samples)]
        with np.load(path, allow_pickle=False) as archive:
            latents = torch.from_numpy(archive[key])
        validate_latent_shape(latents.shape, bucket, ANIMA_F8C16_P2, label=str(path))
        if latents.ndim == 3:
            latents = latents.unsqueeze(1)
        hidden, mask, rate = self.text.load_outputs_npz(str(text))
        if hidden.shape[1:] != (12, 2560) or not hidden.shape[0] or not 0 <= rate.item() <= 1:
            raise ValueError(f"Invalid Krea text features or dropout rate: {text}")
        hidden, mask = hidden.unsqueeze(0), mask.unsqueeze(0)
        if rate.item():
            self.encoding.apply_caption_dropout_inplace(rate, hiddens=hidden, mask=mask)
        return latents.unsqueeze(0), hidden, mask


def _synthetic_batch() -> Batch:
    return (
        torch.randn(1, 16, 1, 8, 8),
        torch.randn(1, 4, TINY_CONFIG.txtlayers, TINY_CONFIG.txtdim, dtype=torch.bfloat16),
        torch.tensor([[True, True, True, False]]),
    )


def _backward(model: SingleStreamDiT, batch: Batch, grad_accum: int) -> float:
    latents, hiddens, mask = batch
    x = latents.to(model.device, dtype=torch.float32).squeeze(2)
    noise = torch.randn_like(x)
    sigma = torch.rand(x.shape[0], device=x.device)
    noisy = mix_latents(x, noise, sigma).unsqueeze(2).bfloat16()
    text = hiddens.to(x.device), mask.to(x.device)
    pred = forward_for_loss(model, noisy, text, sigma)
    loss = nn.functional.mse_loss(pred.float(), velocity_target(noise, x).unsqueeze(2))
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite Krea loss")
    (loss / grad_accum).backward()
    return loss.item()


def _tracker(model: SingleStreamDiT) -> core.WeightDeltaTracker:
    # One 6144² BF16 gate is 72 MiB. Keep the complete sample below the 128 MiB limit.
    names = ["first.weight", "last.linear.weight", "txtfusion.projector.weight",
             "blocks.0.attn.gate.weight", *_qk_names(model)]
    return core.WeightDeltaTracker(names=names)


def _config(args: argparse.Namespace, data: OfflineCache | None) -> dict:
    mutable = {"dit", "resume", "export_dir", "max_train_steps", "save_state", "save_every", "strict_buckets", "offload_mode"}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in mutable}
    return dict(config, family=FAMILY, manifest=data.manifest if data else None)


def _load_state(args: argparse.Namespace, config: dict) -> dict:
    state = torch.load(args.resume / "trainer_state.pt", map_location="cpu", mmap=True, weights_only=True)
    if state["config"] != config:
        raise ValueError("Resume configuration or cache manifest mismatch")
    step = state["step"]
    if type(step) is not int or not 0 < step < args.max_train_steps or state["data_cursor"] != step * args.grad_accum:
        raise ValueError("Invalid resume step or data cursor")
    header = core.verify_safetensors_header(args.resume / "model.safetensors")
    tags = header["metadata"]
    if tags.get("step") != str(step) or tags.get("checkpoint_id") != state["checkpoint_id"]:
        raise ValueError("Resume model and trainer state mismatch")
    return state


def _save(args: argparse.Namespace, config: dict, update: Update, tracker: core.WeightDeltaTracker, step: int) -> None:
    root = args.export_dir
    root.mkdir(parents=True, exist_ok=True)
    final = step == args.max_train_steps
    path = root / (EXPORT_NAME if final else f"krea2_raw-step{step:08d}.safetensors")
    dest = root / f"state-step{step:08d}"
    if path.exists() and not (final and args.resume and path.samefile(args.resume / "model.safetensors")):
        raise FileExistsError(f"Refusing to replace an unrelated model: {path}")
    if args.save_state and dest.exists():
        raise FileExistsError(f"State already exists: {dest}")
    model = update.model
    delta = dict(step=step, **tracker.report(model))
    checkpoint_id = uuid.uuid4().hex
    tags = dict(ss_model_family=FAMILY, step=step, optimizer=args.optimizer, checkpoint_id=checkpoint_id)
    budget = sum(p.nbytes for p in model.parameters()) + (4 << 20)
    if args.save_state:
        budget += sum(t.nbytes for row in update.optimizer.state.values() for t in row.values() if isinstance(t, Tensor))
        budget += sum(t.nbytes for t in update.masters.values()) + sum(t.nbytes for t in tracker._snapshot.values())
    if shutil.disk_usage(root).free < 2 * budget:
        raise OSError(f"Need at least {2 * budget} free bytes before writing checkpoint")
    with tempfile.TemporaryDirectory(dir=root, suffix=".tmp") as tmp:
        staged = Path(tmp)
        export = core.save_full_ft_safetensors(
            model, staged / path.name, metadata=tags, verify=True, readback_finite=False, compute_sha256=False,
        )
        export["path"] = export["verify_report"]["path"] = str(path)
        if args.save_state:
            state_dir = staged / dest.name
            state_dir.mkdir()
            os.link(staged / path.name, state_dir / "model.safetensors")
            # Capture the compute device RNG even when moments and masters reside on the host.
            state = core.full_ft_state_dict(model, update.optimizer, update.masters)
            state.update(step=step, data_cursor=step * args.grad_accum, config=config,
                         delta_snapshot=tracker._snapshot, checkpoint_id=checkpoint_id)
            torch.save(state, state_dir / "trainer_state.pt")
            os.replace(state_dir, dest)
        os.replace(staged / path.name, path)
        if final:
            status = dict(status="completed", step=step, export=export, weight_delta="weight_delta.json",
                          resume=str(dest) if args.save_state else None)
            for filename, report in (("weight_delta.json", delta), ("STATUS.json", status)):
                output = staged / filename
                output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                os.replace(output, root / filename)
    print(f"Saved {path} changed_samples={delta['changed_count']}", flush=True)


def _run(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.random.default_generator.manual_seed(args.seed)
    if not args.dry_run_cpu:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("Real training requires a visible device with native BF16 support")
        torch.cuda.manual_seed(args.seed)
    data = None if args.dry_run_cpu else OfflineCache(args.cache_dir, args.strict_buckets)
    config = _config(args, data)
    state = _load_state(args, config) if args.resume else None
    update = Update(_model(args), args)
    tracker = _tracker(update.model)
    step = cursor = 0
    if state is None:
        tracker.capture(update.model)
    else:
        core.load_full_ft_state_dict(state, update.model, update.optimizer, update.masters)
        if update.offload_mode == "state_only":
            for entry in update.optimizer.state.values():
                for key, value in entry.items():
                    if isinstance(value, Tensor) and value.device.type != "cpu":
                        entry[key] = value.cpu()
        tracker._snapshot = state["delta_snapshot"]
        tracker.report(update.model)
        step, cursor = state["step"], state["data_cursor"]
        del state
    while step < args.max_train_steps:
        loss = 0.0
        for _ in range(args.grad_accum):
            batch = _synthetic_batch() if data is None else data[cursor]
            loss += _backward(update.model, batch, args.grad_accum) / args.grad_accum
            cursor += 1
        norm = update.step()
        step += 1
        print(json.dumps(dict(step=step, data_cursor=cursor, loss=loss, grad_norm=norm), allow_nan=False), flush=True)
        if step == args.max_train_steps or (args.save_every and step % args.save_every == 0):
            _save(args, config, update, tracker, step)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    threads = torch.get_num_threads()
    try:
        _validate(args)
        if args.dry_run_cpu:
            torch.set_num_threads(1)
        _run(args)
    except (OSError, ValueError, FloatingPointError) as exc:
        parser.error(str(exc))
    finally:
        if args.dry_run_cpu:
            torch.set_num_threads(threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
