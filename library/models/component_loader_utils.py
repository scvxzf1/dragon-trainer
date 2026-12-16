"""Shared helpers for loading standard, single-file, and prequantized model components."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def resolve_hf_component_dir(path: str | Path, component: str) -> Path | None:
    """Return local HF/Diffusers directory containing ``config.json``, or ``None``."""
    if not path:
        return None
    root = Path(path).expanduser()
    if not root.is_dir():
        return None
    sub = root / component
    if (sub / "config.json").is_file():
        return sub
    if (root / "config.json").is_file():
        return root
    return None


def read_hf_config(path: str | Path, component: str = "text_encoder") -> dict[str, Any] | None:
    """Parse ``config.json`` from a local HF directory or component subdirectory."""
    component_dir = resolve_hf_component_dir(path, component=component)
    config_file = (
        component_dir / "config.json"
        if component_dir is not None
        else Path(path).expanduser() / "config.json"
    )
    if not config_file.is_file():
        return None
    try:
        data = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_hf_quantization_config(
    path: str | Path, component: str = "text_encoder"
) -> dict[str, Any] | None:
    """Return non-empty ``quantization_config`` from top-level or nested ``text_config``."""
    cfg = read_hf_config(path, component=component)
    if not cfg:
        return None
    qcfg = cfg.get("quantization_config")
    if isinstance(qcfg, dict) and qcfg:
        return qcfg
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict):
        nested = text_cfg.get("quantization_config")
        if isinstance(nested, dict) and nested:
            return nested
    return None


def is_prequantized_hf_dir(path: str | Path, component: str = "text_encoder") -> bool:
    """Return True if ``path`` points to a local HF dir carrying ``quantization_config``."""
    return read_hf_quantization_config(path, component=component) is not None


def is_quantized_hf_model(model: Any) -> bool:
    """Return True if a loaded Transformers/Diffusers model has quantized weights/metadata."""
    if bool(getattr(model, "is_quantized", False)):
        return True
    if getattr(model, "hf_quantizer", None) is not None:
        return True
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    qcfg = getattr(cfg, "quantization_config", None)
    if isinstance(qcfg, dict) and qcfg:
        return True
    text_cfg = getattr(cfg, "text_config", None)
    nested = getattr(text_cfg, "quantization_config", None) if text_cfg is not None else None
    return isinstance(nested, dict) and bool(nested)


def hf_pretrained_load_kwargs(
    path: str | Path,
    *,
    dtype: torch.dtype,
    device: Any = None,
    component: str = "text_encoder",
    dtype_kwarg: str = "torch_dtype",
    low_cpu_mem_usage: bool = True,
) -> dict[str, Any]:
    """Build ``from_pretrained`` kwargs supporting both unquantized and prequantized HF dirs."""
    kwargs: dict[str, Any] = {"local_files_only": True}
    if low_cpu_mem_usage:
        kwargs["low_cpu_mem_usage"] = True
    if is_prequantized_hf_dir(path, component=component):
        kwargs[dtype_kwarg] = "auto"
        if device is not None:
            resolved = torch.device(device)
            if resolved.type == "cuda":
                kwargs["device_map"] = {"": str(resolved)}
    else:
        kwargs[dtype_kwarg] = dtype
    return kwargs


def place_loaded_module(model: Any, *, device: Any, dtype: torch.dtype | None = None) -> Any:
    """Move ``model`` to target device/dtype without casting quantized weights."""
    if is_quantized_hf_model(model):
        if not getattr(model, "hf_device_map", None) and device is not None:
            model = model.to(device=device)
        return model
    if dtype is not None and device is not None:
        return model.to(device=device, dtype=dtype)
    if dtype is not None:
        return model.to(dtype=dtype)
    if device is not None:
        return model.to(device=device)
    return model


def _load_sharded_from_index(index_path: Path) -> list[Path] | None:
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    weight_map = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        return None
    seen: list[Path] = []
    seen_set: set[Path] = set()
    for shard_name in weight_map.values():
        shard = (index_path.parent / str(shard_name)).resolve()
        if shard not in seen_set and shard.is_file():
            seen.append(shard)
            seen_set.add(shard)
    return seen or None


def resolve_weight_files_in_dir(path: str | Path, component: str | None = None) -> list[Path]:
    """Resolve local weight shard files inside a directory (or its component subdir)."""
    root = Path(path).expanduser()
    if not root.is_dir():
        return []
    candidates = [root / component, root] if component else [root]
    for directory in candidates:
        if not directory.is_dir():
            continue
        for index_file in sorted(directory.glob("*.safetensors.index.json")):
            shards = _load_sharded_from_index(index_file)
            if shards:
                return shards
        st_files = sorted(directory.glob("*.safetensors"))
        if st_files:
            return st_files
        for index_file in sorted(directory.glob("*.bin.index.json")):
            shards = _load_sharded_from_index(index_file)
            if shards:
                return shards
        for pattern in ("*.bin", "*.pt", "*.pth", "*.ckpt"):
            files = sorted(directory.glob(pattern))
            if files:
                return files
    return []


def _load_single_weight_file(file_path: Path, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    if file_path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(file_path), device=str(device))
    loaded = torch.load(str(file_path), map_location=str(device), weights_only=True)
    if isinstance(loaded, dict) and isinstance(loaded.get("state_dict"), dict):
        return loaded["state_dict"]
    if not isinstance(loaded, dict):
        raise ValueError(f"Checkpoint did not contain a state_dict mapping: {file_path}")
    return loaded


def load_state_dict_from_path(
    path: str | Path,
    *,
    component: str | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Load a state dict from a single file or a local component directory."""
    target = Path(path).expanduser()
    if target.is_file():
        return _load_single_weight_file(target, device=device)
    if target.is_dir():
        files = resolve_weight_files_in_dir(target, component=component)
        if not files:
            raise FileNotFoundError(f"No weight files found under {target}")
        state_dict: dict[str, torch.Tensor] = {}
        for shard in files:
            state_dict.update(_load_single_weight_file(shard, device=device))
        return state_dict
    raise FileNotFoundError(f"Model path does not exist: {target}")
