"""Persistent safetensors cache for frozen pre-quantized INT8 base weights."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

_LOG = logging.getLogger(__name__)
_SCHEMA_VERSION = 1


def _tensor_sample_digest(h: hashlib._Hash, path: str, w: Tensor) -> None:
    flat = w.detach().reshape(-1)
    n = flat.numel()
    h.update(f"{path}:{tuple(w.shape)}:{w.dtype}:".encode())
    if n == 0:
        return
    if n <= 192:
        sample = flat
    else:
        mid = n // 2
        sample = torch.cat((flat[:64], flat[mid - 32 : mid + 32], flat[-64:]))
    raw = sample.to(device="cpu", dtype=torch.float32).contiguous().view(torch.uint8).numpy().tobytes()
    h.update(raw)


def compute_weight_fingerprint(
    targets: list[tuple[str, nn.Linear]],
    *,
    hadamard_group: int,
    group: int,
    square: bool,
) -> str:
    """Fast deterministic fingerprint over target paths, shapes, sampled values, and quant contract."""
    h = hashlib.sha256()
    h.update(f"schema={_SCHEMA_VERSION}|h={hadamard_group}|g={group}|sq={int(square)}|".encode())
    for path, layer in targets:
        _tensor_sample_digest(h, path, layer.weight)
    return h.hexdigest()


def load_cached_weights(
    cache_dir: str | Path,
    targets: list[tuple[str, nn.Linear]],
    fingerprint: str,
) -> dict[str, tuple[Tensor, Tensor]] | None:
    """Return {path: (w_int8_cpu, scale_fp32_cpu)} on exact manifest match, else None."""
    root = Path(cache_dir)
    manifest_p = root / "manifest.json"
    weights_p = root / "weights_int8.safetensors"
    scales_p = root / "scales_fp32.safetensors"
    if not (manifest_p.is_file() and weights_p.is_file() and scales_p.is_file()):
        return None
    try:
        manifest = json.loads(manifest_p.read_text())
    except (OSError, ValueError) as exc:
        _LOG.warning("Ignoring unreadable weight cache manifest at %s: %s", manifest_p, exc)
        return None
    if (
        manifest.get("schema") != _SCHEMA_VERSION
        or manifest.get("fingerprint") != fingerprint
        or manifest.get("layers") != [[p, list(layer.weight.shape)] for p, layer in targets]
    ):
        return None
    try:
        weights = load_file(str(weights_p), device="cpu")
        scales = load_file(str(scales_p), device="cpu")
    except Exception as exc:
        _LOG.warning("Ignoring corrupt weight cache safetensors at %s: %s", root, exc)
        return None
    loaded: dict[str, tuple[Tensor, Tensor]] = {}
    for path, layer in targets:
        w = weights.get(path)
        s = scales.get(path)
        if w is None or s is None or w.dtype != torch.int8 or s.dtype != torch.float32:
            return None
        if tuple(w.shape) != tuple(layer.weight.shape):
            return None
        loaded[path] = (w.contiguous(), s.contiguous())
    return loaded


def save_cached_weights(
    cache_dir: str | Path,
    layer_shapes: list[list],
    packed: dict[str, tuple[Tensor, Tensor]],
    fingerprint: str,
    *,
    hadamard_group: int,
    group: int,
    square: bool,
) -> None:
    """Atomically write weights_int8.safetensors, scales_fp32.safetensors, and manifest.json."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    w_dict = {p: packed[p][0].detach().to("cpu").contiguous() for p, _ in layer_shapes}
    s_dict = {p: packed[p][1].detach().to("cpu").contiguous() for p, _ in layer_shapes}
    w_tmp = root / f".weights_int8.{os.getpid()}.tmp.safetensors"
    s_tmp = root / f".scales_fp32.{os.getpid()}.tmp.safetensors"
    try:
        save_file(w_dict, str(w_tmp))
        save_file(s_dict, str(s_tmp))
        os.replace(w_tmp, root / "weights_int8.safetensors")
        os.replace(s_tmp, root / "scales_fp32.safetensors")
        manifest = {
            "schema": _SCHEMA_VERSION,
            "fingerprint": fingerprint,
            "hadamard_group": hadamard_group,
            "group": group,
            "square": square,
            "layers": layer_shapes,
        }
        with NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
            json.dump(manifest, f, indent=2)
            m_tmp = f.name
        os.replace(m_tmp, root / "manifest.json")
    except Exception:
        for tmp in (w_tmp, s_tmp):
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        raise
