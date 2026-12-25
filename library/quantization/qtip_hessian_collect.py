"""Offline QTIP Hessian collection for supported runtime model families."""
from __future__ import annotations

from contextlib import contextmanager
import errno
import fnmatch
import logging
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Any, Callable, Iterable

import numpy as np
from safetensors.torch import load_file
import torch

from library.models.family_registry import MODEL_FAMILY_REGISTRY, dispatch_model_family

from .policy import qtip_candidate_paths
from .qtip_format import QTIP_RUNTIME_FAMILIES
from .qtip_hessian import (
    HessianAccumulator,
    load_qtip_hessian,
    resolve_hessian_file,
    save_qtip_hessian,
)
from .qtip_trellis import QtipConfig

logger = logging.getLogger(__name__)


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
    items = [value] if isinstance(value, str) else value
    return [token.strip() for item in items for token in str(item).split(",") if token.strip()]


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


@dataclass(frozen=True)
class _QtipHessianFamilySpec:
    expand_4d_latent: bool
    unbatched_text_rank: int
    pack_text_tuple: bool
    latent_suffix: str
    text_suffixes: tuple[str, ...]
    latent_shape: Callable[[Any], tuple[int, ...]]
    synthetic_text: Callable[[Any, torch.Generator, torch.dtype], Any]
    forward: Callable[[torch.nn.Module, torch.Tensor, Any, torch.Tensor], Any]
    move_text: Callable[[Any, str | torch.device, torch.dtype], Any]


def _move_text_tuple(text: Any, device: str | torch.device, dtype: torch.dtype) -> Any:
    hiddens, mask = text
    return hiddens.to(device=device, dtype=dtype), mask.to(device=device, dtype=torch.bool)


def _move_text_list(text: Any, device: str | torch.device, dtype: torch.dtype) -> Any:
    return [item.to(device=device, dtype=dtype) for item in text]


def _krea2_latent_shape(config: Any) -> tuple[int, ...]:
    channels = _cfg_int(config, "channels", 16)
    patch = max(1, _cfg_int(config, "patch", 2))
    side = 8 if 8 % patch == 0 else patch * 4
    return (1, channels, 1, side, side)


def _krea2_synthetic_text(config: Any, generator: torch.Generator, dtype: torch.dtype) -> Any:
    txtdim = _cfg_int(config, "txtdim", 2560)
    txtlayers = _cfg_int(config, "txtlayers", 12)
    return (
        torch.randn((1, 8, txtlayers, txtdim), generator=generator, dtype=dtype),
        torch.ones((1, 8), dtype=torch.bool),
    )


def _krea2_forward(model: torch.nn.Module, latent: torch.Tensor, text: Any, sigma: torch.Tensor):
    from library.models.krea2_raw.family import forward_for_loss
    return forward_for_loss(model, latent, text, sigma)


def _z_image_forward(model: torch.nn.Module, latent: torch.Tensor, text: Any, sigma: torch.Tensor):
    from library.models.z_image.family import forward_for_loss
    return forward_for_loss(model, latent, text, sigma)


def _qwen_forward(model: torch.nn.Module, latent: torch.Tensor, text: Any, sigma: torch.Tensor):
    from library.models.qwen_image_2_1.family import forward_for_loss
    return forward_for_loss(model, latent, text[0], text[1], sigma)


def _moss_forward(model: torch.nn.Module, latent: torch.Tensor, text: Any, sigma: torch.Tensor):
    from library.models.moss_image.family import forward_for_loss
    return forward_for_loss(model, latent, text, sigma)


def _tuple_synthetic_text(
    hidden_width_fn: Callable[[Any], int],
) -> Callable[[Any, torch.Generator, torch.dtype], Any]:
    def _build(config: Any, generator: torch.Generator, dtype: torch.dtype) -> Any:
        width = hidden_width_fn(config)
        return (
            torch.randn((1, 8, width), generator=generator, dtype=dtype),
            torch.ones((1, 8), dtype=torch.bool),
        )

    return _build


_FAMILY_SPECS: dict[str, _QtipHessianFamilySpec | None] = {
    "anima": None,
    "krea2_raw": _QtipHessianFamilySpec(
        expand_4d_latent=True,
        unbatched_text_rank=3,
        pack_text_tuple=True,
        latent_suffix="_anima.npz",
        text_suffixes=("_krea2_te.safetensors",),
        latent_shape=_krea2_latent_shape,
        synthetic_text=_krea2_synthetic_text,
        forward=_krea2_forward,
        move_text=_move_text_tuple,
    ),
    "z_image": _QtipHessianFamilySpec(
        expand_4d_latent=True,
        unbatched_text_rank=2,
        pack_text_tuple=False,
        latent_suffix="_z_image.npz",
        text_suffixes=("_z_image_te.safetensors",),
        latent_shape=lambda config: (1, _cfg_int(config, "in_channels", 16), 1, 8, 8),
        synthetic_text=lambda config, gen, dt: [
            torch.randn((8, _cfg_int(config, "cap_feat_dim", 2560)), generator=gen, dtype=dt)
        ],
        forward=_z_image_forward,
        move_text=_move_text_list,
    ),
    "qwen_image_2_1": _QtipHessianFamilySpec(
        expand_4d_latent=False,
        unbatched_text_rank=2,
        pack_text_tuple=True,
        latent_suffix="_qwen_image_2_1.npz",
        text_suffixes=("_qwen_image_2_1_te.safetensors",),
        latent_shape=lambda _config: (1, 64, 8, 8),
        synthetic_text=_tuple_synthetic_text(lambda _config: 4096),
        forward=_qwen_forward,
        move_text=_move_text_tuple,
    ),
    "moss_image": _QtipHessianFamilySpec(
        expand_4d_latent=False,
        unbatched_text_rank=2,
        pack_text_tuple=True,
        latent_suffix="_moss_image.npz",
        text_suffixes=("_moss_image_te_nf4.safetensors", "_moss_image_te_bf16.safetensors"),
        latent_shape=lambda config: (1, _cfg_int(config, "in_channels", 128), 8, 8),
        synthetic_text=_tuple_synthetic_text(lambda config: _cfg_int(config, "text_dim", 4096)),
        forward=_moss_forward,
        move_text=_move_text_tuple,
    ),
}


def _family_spec(family: str) -> _QtipHessianFamilySpec:
    spec = dispatch_model_family(family, operation="qtip_hessian_collect", handlers=_FAMILY_SPECS)
    if spec is None:
        raise ValueError(
            f"QTIP Hessian collection does not support model_family={family!r}; "
            f"expected one of {sorted(QTIP_RUNTIME_FAMILIES)}"
        )
    return spec


def _load_cache_sample(path: Path, family: str) -> tuple[torch.Tensor, Any]:
    spec = _family_spec(family)
    with np.load(path) as archive:
        keys = sorted(
            key for key in archive.files
            if key.startswith("latents") and not key.startswith("latents_flipped")
        )
        if not keys:
            raise ValueError(f"latent cache has no latents key: {path}")
        latent = torch.from_numpy(np.asarray(archive[keys[0]])).float()
    if latent.ndim == 3:
        latent = latent.unsqueeze(0)
    if spec.expand_4d_latent and latent.ndim == 4:
        latent = latent.unsqueeze(2)
    suffixes = spec.text_suffixes
    latent_suffix = spec.latent_suffix
    stem = path.name[: -len(latent_suffix)]
    stem = re.sub(r"_\d+x\d+$", "", stem)
    text_path = next(
        (path.with_name(stem + suffix) for suffix in suffixes
         if path.with_name(stem + suffix).is_file()),
        None,
    )
    if text_path is None:
        candidates = [path.parent / f"{stem}{suffix}" for suffix in suffixes]
        raise FileNotFoundError(f"text sidecar missing for {path}; looked in {candidates}")
    text = load_file(str(text_path), device="cpu")
    hiddens, mask = text.get("hiddens"), text.get("mask")
    if hiddens is None or mask is None:
        raise ValueError(f"text sidecar requires hiddens and mask: {text_path}")
    hiddens = hiddens.float()
    mask = mask.bool()
    if hiddens.ndim == spec.unbatched_text_rank:
        hiddens = hiddens.unsqueeze(0)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0)
    if spec.pack_text_tuple:
        text_value: Any = (hiddens, mask)
    else:
        text_value = [hiddens[i][mask[i]] for i in range(hiddens.shape[0])]
    return latent, text_value


def _cfg_int(config: Any, key: str, default: int) -> int:
    if config is None:
        return default
    value = config.get(key, default) if isinstance(config, dict) else getattr(config, key, default)
    return default if value is None else int(value)


def _synthetic_latent_shape(family: str, config: Any) -> tuple[int, ...]:
    return _family_spec(family).latent_shape(config)


def _synthetic_text(family: str, config: Any, generator: torch.Generator, dtype: torch.dtype) -> Any:
    return _family_spec(family).synthetic_text(config, generator, dtype)


def _synthetic_samples(model: torch.nn.Module, family: str, count: int, dtype: torch.dtype, seed: int):
    config = getattr(model, "config", None)
    shape = _synthetic_latent_shape(family, config)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return [
        (
            torch.randn(shape, generator=generator, dtype=dtype),
            _synthetic_text(family, config, generator, dtype),
        )
        for _ in range(count)
    ]


def _family_forward(family: str, model: torch.nn.Module, latent: torch.Tensor, text: Any, sigma: torch.Tensor):
    return _family_spec(family).forward(model, latent, text, sigma)


def _move_text(text: Any, family: str, device: str | torch.device, dtype: torch.dtype) -> Any:
    return _family_spec(family).move_text(text, device, dtype)


def _log_progress(message: str) -> None:
    print(f"[qtip-hessian] {message}", file=sys.stderr, flush=True)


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
    pass_index: int = 1,
    total_passes: int = 1,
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
                    noise = torch.randn(x0.shape, generator=generator, dtype=dtype).to(device=device)
                    sigma = torch.tensor([timestep], device=device, dtype=torch.float32)
                    _family_forward(
                        family, model, (1.0 - timestep) * x0 + timestep * noise, text, sigma
                    )
                _log_progress(
                    f"pass {pass_index}/{total_passes} sample {sample_index + 1}/{len(samples)} done"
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


def _pin_cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.numel() > 0 and tensor.device.type == "cpu" and not tensor.is_pinned():
        try:
            return tensor.pin_memory()
        except RuntimeError:
            return tensor
    return tensor


def _collect_block_stream_slots(
    block: torch.nn.Module,
) -> tuple[
    list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor]],
    list[tuple[torch.nn.Module, str, torch.Tensor, torch.Tensor]],
]:
    """Collect original CPU tensors and pinned staging copies for one block."""
    param_slots: list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor]] = []
    buffer_slots: list[tuple[torch.nn.Module, str, torch.Tensor, torch.Tensor]] = []
    seen_modules: set[int] = set()
    seen_params: set[int] = set()
    for submod in block.modules():
        if id(submod) in seen_modules:
            continue
        seen_modules.add(id(submod))
        for param in submod._parameters.values():
            if param is None or id(param) in seen_params:
                continue
            seen_params.add(id(param))
            orig = param.data
            param_slots.append((param, orig, _pin_cpu_tensor(orig)))
        for buf_name, buf in submod._buffers.items():
            if buf is None:
                continue
            buffer_slots.append((submod, buf_name, buf, _pin_cpu_tensor(buf)))
    return param_slots, buffer_slots


@contextmanager
def _cuda_async_block_stream(blocks: Any, target_device: torch.device):
    """Stream transformer blocks onto CUDA using pinned H2D double buffering."""
    block_list = list(blocks)
    block_slots = [_collect_block_stream_slots(block) for block in block_list]
    copy_stream = torch.cuda.Stream(device=target_device)
    inflight: dict[int, tuple[torch.cuda.Event, list[torch.Tensor], list[torch.Tensor]]] = {}
    active_depth: dict[int, int] = {}
    handles = []

    def _start_prefetch(idx: int) -> None:
        if idx < 0 or idx >= len(block_slots) or idx in inflight or active_depth.get(idx, 0) > 0:
            return
        param_slots, buf_slots = block_slots[idx]
        with torch.cuda.stream(copy_stream):
            gpu_params = [src.to(device=target_device, non_blocking=True) for _p, _o, src in param_slots]
            gpu_bufs = [src.to(device=target_device, non_blocking=True) for _m, _k, _o, src in buf_slots]
            ready = torch.cuda.Event()
            ready.record(copy_stream)
        inflight[idx] = (ready, gpu_params, gpu_bufs)

    def _restore_block(idx: int) -> None:
        param_slots, buf_slots = block_slots[idx]
        for param, orig, _src in param_slots:
            param.data = orig
        for submod, buf_name, orig, _src in buf_slots:
            submod._buffers[buf_name] = orig

    def _make_pre_hook(idx: int):
        def _pre_hook(_mod: torch.nn.Module, _args: Any) -> None:
            depth = active_depth.get(idx, 0)
            if depth == 0:
                if idx not in inflight:
                    _start_prefetch(idx)
                ready, gpu_params, gpu_bufs = inflight.pop(idx)
                # Drop stale unconsumed prefetches on non-linear jumps to cap VRAM usage.
                inflight.clear()
                compute_stream = torch.cuda.current_stream(target_device)
                compute_stream.wait_event(ready)
                for gpu_t in gpu_params:
                    gpu_t.record_stream(compute_stream)
                for gpu_t in gpu_bufs:
                    gpu_t.record_stream(compute_stream)
                param_slots, buf_slots = block_slots[idx]
                for (param, _orig, _src), gpu_t in zip(param_slots, gpu_params):
                    param.data = gpu_t
                for (submod, buf_name, _orig, _src), gpu_t in zip(buf_slots, gpu_bufs):
                    submod._buffers[buf_name] = gpu_t
            active_depth[idx] = depth + 1
            _start_prefetch(idx + 1)

        return _pre_hook

    def _make_post_hook(idx: int):
        def _post_hook(_mod: torch.nn.Module, _args: Any, _out: Any) -> None:
            depth = active_depth.get(idx, 0)
            if depth <= 1:
                active_depth.pop(idx, None)
                _restore_block(idx)
            else:
                active_depth[idx] = depth - 1

        return _post_hook

    body_ok = False
    try:
        for idx, block in enumerate(block_list):
            handles.append(block.register_forward_pre_hook(_make_pre_hook(idx)))
            handles.append(block.register_forward_hook(_make_post_hook(idx)))
        yield
        body_ok = True
    finally:
        for handle in handles:
            handle.remove()
        try:
            copy_stream.synchronize()
            torch.cuda.current_stream(target_device).synchronize()
        except Exception:
            if body_ok:
                raise
        finally:
            for idx in range(len(block_slots)):
                _restore_block(idx)
            inflight.clear()
            active_depth.clear()
            block_slots.clear()


@contextmanager
def _prepare_model_device(
    model: torch.nn.Module,
    family: str,
    device: str | torch.device,
    dtype: torch.dtype,
    stream_blocks: bool,
):
    model.eval()
    target_device = torch.device(device)
    if not stream_blocks or target_device.type == "cpu":
        model.to(device=target_device, dtype=dtype)
        yield
        return
    root = MODEL_FAMILY_REGISTRY[family].topology.block_container
    blocks = getattr(model, root, None)
    if blocks is None:
        raise ValueError(f"Model for {family!r} is missing block container {root!r} for stream_blocks")
    model.to(device="cpu", dtype=dtype)
    for name, child in model.named_children():
        if name != root:
            child.to(device=target_device)
    for param in model.parameters(recurse=False):
        param.data = param.data.to(device=target_device)
    for buf in model.buffers(recurse=False):
        buf.data = buf.data.to(device=target_device)
    if target_device.type == "cuda":
        with _cuda_async_block_stream(blocks, target_device):
            yield
        return
    handles = []
    def _move_to_target(mod: torch.nn.Module, _args: Any) -> None:
        mod.to(device=target_device)

    def _move_to_cpu(mod: torch.nn.Module, _args: Any, _out: Any) -> None:
        mod.to(device="cpu")

    try:
        for block in blocks:
            handles.append(block.register_forward_pre_hook(_move_to_target))
            handles.append(block.register_forward_hook(_move_to_cpu))
        yield
    finally:
        for handle in handles:
            handle.remove()
        for block in blocks:
            block.to(device="cpu")


def _prepare_samples(
    model: torch.nn.Module,
    family: str,
    latent_files: list[Path] | None,
    num_samples: int,
    dtype: torch.dtype,
    seed: int,
) -> list[tuple[torch.Tensor, Any]]:
    if latent_files is not None:
        return [_load_cache_sample(path, family) for path in latent_files[:num_samples]]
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
    stream_blocks: bool = False,
    resume: bool = False,
    dry_run: bool = False,
) -> dict:  # guard-ok: orchestration facade delegates filtering and chunk collection
    if family not in QTIP_RUNTIME_FAMILIES:
        raise ValueError(f"Unsupported QTIP runtime family: {family!r}")
    if mode not in ("diag_h", "block_ldlq"):
        raise ValueError("mode must be 'diag_h' or 'block_ldlq'")
    if dtype != torch.bfloat16:
        raise ValueError("QTIP Hessian collection requires dtype=torch.bfloat16")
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
    latent_files = _latent_files(Path(cache_dir).expanduser(), family) if cache_dir is not None else None
    if latent_files is not None and not latent_files:
        raise FileNotFoundError(f"no {family} latent sidecars found under {cache_dir}")
    planned_samples = min(num_samples, len(latent_files)) if latent_files is not None else num_samples
    output_path = Path(output_dir).expanduser()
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
            except (MemoryError, torch.OutOfMemoryError):
                raise
            except (OSError, ValueError, RuntimeError) as exc:
                # Some allocators report OOM as a plain OS or runtime error.
                if isinstance(exc, OSError) and exc.errno == errno.ENOMEM:
                    raise
                if isinstance(exc, RuntimeError) and re.search(
                    r"\boom\b|out of memory|can't allocate memory|cannot allocate memory",
                    str(exc),
                    re.IGNORECASE,
                ):
                    raise
                logger.warning(
                    "Cannot read cached Hessian for %s (%s), scheduling recollection",
                    name,
                    type(exc).__name__,
                )
        pending.append(name)
    sample_count = 0
    if not dry_run and pending:
        output_path.mkdir(parents=True, exist_ok=True)
        samples = _prepare_samples(model, family, latent_files, num_samples, dtype, seed)
        sample_count = len(samples)
        chunk_size = max_modules_per_pass or len(pending)
        total_passes = (len(pending) + chunk_size - 1) // chunk_size
        _log_progress(
            f"family={family} mode={mode} pending={len(pending)} skipped={len(skipped)} "
            f"samples={sample_count} passes={total_passes} device={device} stream_blocks={bool(stream_blocks)}"
        )
        done = 0
        with _prepare_model_device(model, family, device, dtype, stream_blocks):
            for pass_index, start in enumerate(range(0, len(pending), chunk_size), start=1):
                chunk = pending[start : start + chunk_size]
                _collect_chunk(
                    model, family, chunk, samples, steps, qcfg, mode,
                    device=device, acc_device=acc_device, dtype=dtype, seed=seed, files=files,
                    pass_index=pass_index, total_passes=total_passes,
                )
                done += len(chunk)
                _log_progress(f"pass {pass_index}/{total_passes} saved {len(chunk)} modules ({done}/{len(pending)})")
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
        "num_samples": planned_samples if dry_run else sample_count,
        "timesteps": steps,
        "stream_blocks": bool(stream_blocks),
        "dry_run": dry_run,
    }


collect = collect_qtip_hessian
