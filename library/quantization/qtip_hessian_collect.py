"""Offline QTIP Hessian collection for supported runtime model families."""
from __future__ import annotations

import fnmatch
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np
from safetensors.torch import load_file
import torch

from library.models.family_registry import MODEL_FAMILY_REGISTRY

from .policy import qtip_candidate_paths
from .qtip_format import QTIP_RUNTIME_FAMILIES
from .qtip_hessian import (
    HessianAccumulator,
    load_qtip_hessian,
    resolve_hessian_file,
    save_qtip_hessian,
)
from .qtip_trellis import QtipConfig


def _parse_timesteps(value: str | Iterable[float]) -> list[float]:
    if isinstance(value, str):
        values = [item.strip() for item in value.split(",") if item.strip()]
    else:
        values = list(value)
    try:
        result = [float(item) for item in values]
    except (TypeError, ValueError) as exc:
        raise ValueError("timesteps must be comma-separated floats") from exc
    if not result or any(not 0.0 < item < 1.0 for item in result):
        raise ValueError("all timesteps must be strictly between 0 and 1")
    return result


def _patterns(value: str | Iterable[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


def _matches(name: str, patterns: list[str]) -> bool:
    return not patterns or any(pattern in name or fnmatch.fnmatch(name, pattern) for pattern in patterns)


def _block_filtered(name: str, family: str, block_indices: Iterable[int] | None) -> bool:
    if block_indices is None:
        return True
    wanted = {int(index) for index in block_indices}
    root = MODEL_FAMILY_REGISTRY[family].topology.block_container
    parts = name.split(".")
    try:
        index = int(parts[parts.index(root) + 1])
    except (ValueError, IndexError):
        return False
    return index in wanted


def _latent_files(cache_dir: Path, family: str) -> list[Path]:
    suffix = {
        "krea2_raw": "_anima.npz",
        "z_image": "_z_image.npz",
        "qwen_image_2_1": "_qwen_image_2_1.npz",
        "moss_image": "_moss_image.npz",
    }[family]
    return sorted(path for path in cache_dir.rglob(f"*{suffix}") if path.is_file())


def _load_cache_sample(path: Path, family: str) -> tuple[torch.Tensor, Any]:
    with np.load(path) as archive:
        keys = sorted(key for key in archive.files if key.startswith("latents"))
        if not keys:
            raise ValueError(f"latent cache has no latents key: {path}")
        latent = torch.from_numpy(np.asarray(archive[keys[0]])).float()
    if latent.ndim == 3:
        latent = latent.unsqueeze(0)
    if family in ("krea2_raw", "z_image") and latent.ndim == 4:
        latent = latent.unsqueeze(2)
    suffixes = {
        "krea2_raw": ("_krea2_te.safetensors",),
        "z_image": ("_z_image_te.safetensors",),
        "qwen_image_2_1": ("_qwen_image_2_1_te.safetensors",),
        "moss_image": ("_moss_image_te_nf4.safetensors", "_moss_image_te_bf16.safetensors"),
    }[family]
    latent_suffix = {
        "krea2_raw": "_anima.npz",
        "z_image": "_z_image.npz",
        "qwen_image_2_1": "_qwen_image_2_1.npz",
        "moss_image": "_moss_image.npz",
    }[family]
    stem = path.name[: -len(latent_suffix)]
    stem = re.sub(r"_\d{4}x\d{4}$", "", stem)
    text_path = next(
        (path.with_name(stem + suffix) for suffix in suffixes
         if path.with_name(stem + suffix).is_file()),
        None,
    )
    if text_path is None:
        candidates = [path.parent / f"{path.stem}{suffix}" for suffix in suffixes]
        raise FileNotFoundError(f"text sidecar missing for {path}; looked in {candidates}")
    text = load_file(str(text_path), device="cpu")
    hiddens, mask = text.get("hiddens"), text.get("mask")
    if hiddens is None or mask is None:
        raise ValueError(f"text sidecar requires hiddens and mask: {text_path}")
    hiddens = hiddens.float()
    mask = mask.bool()
    if family in ("krea2_raw", "qwen_image_2_1", "moss_image"):
        if hiddens.ndim == 2:
            hiddens = hiddens.unsqueeze(0)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        text_value: Any = (hiddens, mask)
    else:
        prompts = [hiddens[i][mask[i]] for i in range(hiddens.shape[0])] if hiddens.ndim == 3 else [hiddens]
        text_value = prompts
    return latent, text_value


def _synthetic_samples(model: torch.nn.Module, family: str, count: int, dtype: torch.dtype, seed: int):
    config = getattr(model, "config", None)
    hidden_width = {
        "krea2_raw": 2560,
        "z_image": int(getattr(config, "cap_feat_dim", 2560)) if config is not None else 2560,
        "qwen_image_2_1": 4096,
        "moss_image": int(getattr(config, "text_dim", 4096)) if config is not None else 4096,
    }[family]
    if family == "krea2_raw":
        shape = (1, 16, 1, 8, 8)
        text = (torch.randn((1, 8, 12, 2560), dtype=dtype), torch.ones((1, 8), dtype=torch.bool))
    elif family == "z_image":
        shape = (1, 16, 1, 8, 8)
        text = [torch.randn((8, hidden_width), dtype=dtype)]
    elif family == "qwen_image_2_1":
        shape = (1, 64, 8, 8)
        text = (torch.randn((1, 8, hidden_width), dtype=dtype), torch.ones((1, 8), dtype=torch.bool))
    else:
        shape = (1, 128, 8, 8)
        text = (torch.randn((1, 8, hidden_width), dtype=dtype), torch.ones((1, 8), dtype=torch.bool))
    samples = []
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(count):
        samples.append((torch.randn(shape, generator=generator, dtype=dtype), text))
    return samples


def _family_forward(family: str, model: torch.nn.Module, latent: torch.Tensor, text: Any, sigma: torch.Tensor):
    if family == "krea2_raw":
        from library.models.krea2_raw.family import forward_for_loss
        return forward_for_loss(model, latent, text, sigma)
    if family == "z_image":
        from library.models.z_image.family import forward_for_loss
        return forward_for_loss(model, latent, text, sigma)
    if family == "qwen_image_2_1":
        from library.models.qwen_image_2_1.family import forward_for_loss
        return forward_for_loss(model, latent, text[0], text[1], sigma)
    from library.models.moss_image.family import forward_for_loss
    return forward_for_loss(model, latent, text, sigma)


def _move_text(text: Any, family: str, device: str | torch.device, dtype: torch.dtype) -> Any:
    if family == "z_image":
        return [item.to(device=device, dtype=dtype) for item in text]
    hiddens, mask = text
    return hiddens.to(device=device, dtype=dtype), mask.to(device=device, dtype=torch.bool)


def _collect_chunk(
    model: torch.nn.Module,
    family: str,
    chunk: list[str],
    samples: list[tuple[torch.Tensor, Any]],
    timesteps: list[float],
    qcfg: QtipConfig,
    mode: str,
    *,
    device: str | torch.device,
    acc_device: str | torch.device,
    dtype: torch.dtype,
    seed: int,
    files: dict[str, Path],
) -> None:
    accumulators = {}
    handles = []
    try:
        for name in chunk:
            module = model.get_submodule(name)
            accumulator = HessianAccumulator(
                module.in_features, qcfg, full=mode == "block_ldlq", device=acc_device
            )
            accumulators[name] = accumulator

            def capture(_module, args, kwargs, *, target=name):
                values = args[0] if args else kwargs.get("hidden_states", kwargs.get("x"))
                if values is None:
                    raise ValueError(f"cannot capture activation for module {target}")
                accumulators[target].update(values.detach())

            handles.append(module.register_forward_pre_hook(capture, with_kwargs=True))
        with torch.no_grad():
            for sample_index, (x0, text) in enumerate(samples):
                x0 = x0.to(device=device, dtype=dtype)
                text = _move_text(text, family, device, dtype)
                for timestep_index, timestep in enumerate(timesteps):
                    generator = torch.Generator(device="cpu").manual_seed(
                        seed + sample_index * 1009 + timestep_index
                    )
                    noise = torch.randn(x0.shape, generator=generator, dtype=dtype)
                    sigma = torch.tensor([timestep], device=device, dtype=torch.float32)
                    _family_forward(
                        family, model, (1.0 - timestep) * x0 + timestep * noise, text, sigma
                    )
        for name, accumulator in accumulators.items():
            diag, full = accumulator.finalize()
            save_qtip_hessian(
                files[name], diag_h=diag, h_rot=full, n_tokens=accumulator.n_tokens
            )
    finally:
        for handle in handles:
            handle.remove()
        accumulators.clear()


def _prepare_samples(
    model: torch.nn.Module,
    family: str,
    cache_dir: str | Path | None,
    synthetic: bool,
    num_samples: int,
    dtype: torch.dtype,
    seed: int,
) -> list[tuple[torch.Tensor, Any]]:
    if cache_dir is None and not synthetic:
        raise ValueError("one of cache_dir or synthetic is required")
    if cache_dir is not None:
        files = _latent_files(Path(cache_dir).expanduser(), family)
        if not files:
            raise FileNotFoundError(f"no {family} latent sidecars found under {cache_dir}")
        return [_load_cache_sample(path, family) for path in files[:num_samples]]
    return _synthetic_samples(model, family, num_samples, dtype, seed)


def collect_qtip_hessian(
    *,
    model: torch.nn.Module,
    family: str,
    output_dir: str | Path,
    mode: str = "diag_h",
    cache_dir: str | Path | None = None,
    synthetic: bool = False,
    num_samples: int = 12,
    timesteps: str | Iterable[float] = "0.2,0.5,0.8",
    aqlora_scope: str = "main-blocks",
    module_filter: str | Iterable[str] | None = None,
    block_indices: Iterable[int] | None = None,
    max_modules_per_pass: int = 0,
    bits: int = 4,
    L: int | None = None,
    seq_len: int = 256,
    seed: int = 0,
    device: str | torch.device = "cpu",
    acc_device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    resume: bool = False,
    dry_run: bool = False,
) -> dict:  # guard-ok: orchestration facade delegates filtering and chunk collection
    if family not in QTIP_RUNTIME_FAMILIES:
        raise ValueError(f"Unsupported QTIP runtime family: {family!r}")
    if mode not in ("diag_h", "block_ldlq"):
        raise ValueError("mode must be 'diag_h' or 'block_ldlq'")
    if num_samples < 1 or max_modules_per_pass < 0:
        raise ValueError("num_samples must be positive and max_modules_per_pass must be >= 0")
    if cache_dir is None and not synthetic:
        raise ValueError("one of cache_dir or synthetic is required")
    steps = _parse_timesteps(timesteps)
    qcfg = QtipConfig(bits=bits, L=(10 if bits == 4 else 8) if L is None else int(L), seq_len=seq_len, seed=seed)
    candidates = qtip_candidate_paths(model, family, scope=aqlora_scope)
    patterns = _patterns(module_filter)
    selected = [name for name in candidates if _matches(name, patterns) and _block_filtered(name, family, block_indices)]
    if not selected:
        raise ValueError("no QTIP Hessian target modules remain after filtering")
    output_path = Path(output_dir).expanduser()
    output_path.mkdir(parents=True, exist_ok=True)
    files = {name: resolve_hessian_file(output_path, name) for name in selected}
    if not resume:
        existing = [str(path) for path in files.values() if path.exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite Hessian files: {existing}")
    pending, skipped = [], []
    for name in selected:
        if resume and files[name].is_file():
            try:
                diag, full = load_qtip_hessian(files[name])
                if diag is not None and (mode != "block_ldlq" or full is not None):
                    skipped.append(name)
                    continue
            except (OSError, ValueError, RuntimeError):
                pass
        pending.append(name)
    sample_count = 0
    if not dry_run and pending:
        samples = _prepare_samples(model, family, cache_dir, synthetic, num_samples, dtype, seed)
        sample_count = len(samples)
        model.to(device=device, dtype=dtype).eval()
        chunk_size = max_modules_per_pass or len(pending)
        for start in range(0, len(pending), chunk_size):
            _collect_chunk(
                model, family, pending[start : start + chunk_size], samples, steps, qcfg, mode,
                device=device, acc_device=acc_device, dtype=dtype, seed=seed, files=files,
            )
    return {
        "family": family,
        "output_dir": str(output_path),
        "mode": mode,
        "full_hessian": mode == "block_ldlq",
        "collected": len(pending) if not dry_run else 0,
        "skipped": len(skipped),
        "total_modules": len(selected),
        "module_names": selected,
        "pending_modules": pending,
        "num_samples": sample_count if not dry_run else (num_samples if (cache_dir is not None or synthetic) else 0),
        "timesteps": steps,
        "dry_run": dry_run,
    }


collect = collect_qtip_hessian
