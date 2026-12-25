"""Shared helpers for loading standard, single-file, and prequantized model components."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)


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


def read_hf_config(
    path: str | Path, component: str = "text_encoder", *, strict: bool = False
) -> dict[str, Any] | None:
    """Parse ``config.json`` from a local HF directory or component subdirectory."""
    component_dir = resolve_hf_component_dir(path, component=component)
    config_file = (
        component_dir / "config.json"
        if component_dir is not None
        else Path(path).expanduser() / "config.json"
    )
    try:
        raw = config_file.read_text(encoding="utf-8")
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return None
    except OSError as exc:
        logger.warning("Failed to read HF config %s: %s", config_file, exc)
        if strict:
            raise ValueError(f"Unreadable HF config {config_file}: {exc}") from exc
        return None
    try:
        data = json.loads(raw)
    except ValueError as exc:
        logger.warning("Failed to parse HF config %s: %s", config_file, exc)
        if strict:
            raise ValueError(f"Corrupt HF config {config_file}: {exc}") from exc
        return None
    if not isinstance(data, dict):
        logger.warning(
            "HF config %s must be a JSON object, got %s",
            config_file,
            type(data).__name__,
        )
        if strict:
            raise ValueError(
                f"Invalid HF config {config_file}: expected JSON object, "
                f"got {type(data).__name__}"
            )
        return None
    return data


def read_hf_quantization_config(
    path: str | Path, component: str = "text_encoder", *, strict: bool = False
) -> dict[str, Any] | None:
    """Return non-empty ``quantization_config`` from top-level or nested ``text_config``."""
    cfg = read_hf_config(path, component=component, strict=strict)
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


def is_prequantized_hf_dir(
    path: str | Path, component: str = "text_encoder", *, strict: bool = False
) -> bool:
    """Return True if ``path`` points to a local HF dir carrying ``quantization_config``."""
    return read_hf_quantization_config(path, component=component, strict=strict) is not None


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


def _load_sharded_from_index(index_path: Path) -> list[Path]:
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError) as exc:
        raise ValueError(f"Invalid checkpoint index JSON: {index_path}: {exc}") from exc
    weight_map = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Checkpoint index has no non-empty weight_map: {index_path}")
    root = index_path.parent.resolve()
    seen: list[Path] = []
    seen_set: set[Path] = set()
    for shard_name in weight_map.values():
        if not isinstance(shard_name, str) or not shard_name:
            raise ValueError(f"Invalid shard path in checkpoint index {index_path}: {shard_name!r}")
        relative = Path(shard_name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Shard path escapes checkpoint index directory: {shard_name!r}")
        shard = (root / relative).resolve()
        try:
            shard.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Shard path escapes checkpoint index directory: {shard_name!r}") from exc
        if shard not in seen_set:
            if not shard.is_file():
                raise FileNotFoundError(f"Checkpoint index references missing shard: {shard}")
            seen.append(shard)
            seen_set.add(shard)
    return seen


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
            return _load_sharded_from_index(index_file)
        st_files = sorted(directory.glob("*.safetensors"))
        if st_files:
            return st_files
        for index_file in sorted(directory.glob("*.bin.index.json")):
            return _load_sharded_from_index(index_file)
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
            shard_state = _load_single_weight_file(shard, device=device)
            duplicate_keys = state_dict.keys() & shard_state.keys()
            if duplicate_keys:
                raise ValueError(
                    f"Duplicate tensor keys across checkpoint shards under {target}: "
                    f"{sorted(duplicate_keys)[:5]}"
                )
            state_dict.update(shard_state)
        return state_dict
    raise FileNotFoundError(f"Model path does not exist: {target}")


def is_quant_aux_key(key: str) -> bool:
    """Return whether ``key`` is an explicitly recognized quantization auxiliary tensor.

    These keys carry scales, packing metadata, or quantizer state rather than model
    parameters.  The list is intentionally explicit so a misspelled model parameter
    cannot be hidden by a broad ``quant`` substring match.
    """
    return (
        key.endswith((
            ".weight_scale", ".input_scale", ".weight_packed",
            ".weight_zero_point", ".weight_g_idx",
            ".weight_global_scale", ".input_global_scale",
            "_quant_scale", "extra_quant_scale",
        ))
        or key.startswith("quant_state")
        or ".quant_state" in key
    )


def validate_loaded_state_dict(
    model: Any,
    state_dict: dict[str, torch.Tensor],
    info: Any,
    *,
    component: str,
    path: str | Path,
    allowed_missing_fn: Any = None,
    allowed_unexpected_fn: Any = None,
) -> None:
    """Fail loudly on missing, unexpected, or shape-incompatible checkpoint keys."""
    state_fn = getattr(model, "state_dict", None)
    expected = state_fn() if callable(state_fn) else {}
    mismatched = []
    for key in set(expected).intersection(state_dict):
        expected_shape = getattr(expected[key], "shape", None)
        actual_shape = getattr(state_dict[key], "shape", None)
        if expected_shape is not None and actual_shape is not None and tuple(expected_shape) != tuple(actual_shape):
            mismatched.append((key, tuple(actual_shape), tuple(expected_shape)))
    if mismatched:
        raise ValueError(f"{component} checkpoint shape mismatch in {path}: {mismatched[:5]}")
    if info is None:
        missing, unexpected = [], []
    elif isinstance(info, (tuple, list)) and len(info) == 2:
        missing, unexpected = list(info[0]), list(info[1])
    else:
        missing = list(getattr(info, "missing_keys", info.get("missing_keys", []) if isinstance(info, dict) else []))
        unexpected = list(getattr(info, "unexpected_keys", info.get("unexpected_keys", []) if isinstance(info, dict) else []))
    allow_missing = allowed_missing_fn or (lambda _key: False)
    allow_unexpected = allowed_unexpected_fn or (lambda _key: False)
    missing = [key for key in missing if not allow_missing(key)]
    unexpected = [key for key in unexpected if not allow_unexpected(key)]
    if missing:
        raise ValueError(f"{component} checkpoint missing required keys in {path}: {missing[:10]}")
    if unexpected:
        raise ValueError(f"{component} checkpoint has unknown unexpected keys in {path}: {unexpected[:10]}")
