"""Local model structure and loaded swap capacity without model downloads."""

from __future__ import annotations

import json
from itertools import chain
from pathlib import Path

from library.env import resolve_model_family
from library.models.family_registry import (
    MODEL_FAMILY_REGISTRY,
    dispatch_model_family,
    get_model_family_spec,
)


class HostLimitReached(RuntimeError):
    """The measured host budget cannot support the requested swap count."""


def model_swap_limit(block_count: int) -> int:
    if type(block_count) is not int or block_count < 3:
        raise ValueError(f"Invalid swappable model block count: {block_count!r}")
    return block_count - 2


def _unsupported_capacity(path, family: str, spec) -> int:
    del path, spec
    raise ValueError(f"Adaptive swap capacity does not support model_family={family!r}")


def _anima_capacity(path, family: str, spec) -> int:
    del family, spec
    from library.anima.checkpoint import inspect_anima_checkpoint

    if not path:
        raise ValueError("Anima checkpoint path is required for adaptive retry")
    return inspect_anima_checkpoint(path).num_blocks


def _krea2_capacity(path, family: str, spec) -> int:
    del family, spec
    from library.models.krea2_raw.dit import SingleMMDiTConfig

    if not path or not Path(path).expanduser().is_file():
        raise ValueError("Local Krea-2 checkpoint is required for adaptive retry")
    return SingleMMDiTConfig.krea2_raw().layers


def _z_image_capacity(path, family: str, spec) -> int:
    del family
    from library.models.z_image.weights import validate_z_image_single_file

    if not path:
        raise ValueError("Z-Image transformer path is required for adaptive retry")
    root = Path(path).expanduser()
    if root.is_file():
        validate_z_image_single_file(str(root), "transformer")
        return spec.topology.default_num_blocks
    config = root / "transformer" / "config.json"
    if not config.is_file():
        config = root / "config.json"
    try:
        data = json.loads(config.read_text(encoding="utf-8"))
        return data["n_layers"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid local Z-Image transformer config: {config}") from exc


_PRELOAD_CAPACITY_HANDLERS = {
    "anima": _anima_capacity,
    "krea2_raw": _krea2_capacity,
    "z_image": _z_image_capacity,
    "qwen_image_2_1": _unsupported_capacity,
    "moss_image": _unsupported_capacity,
}


def _preload_capacity_handler_for(family: str):
    return dispatch_model_family(
        family,
        operation="adaptive swap capacity preload",
        handlers=_PRELOAD_CAPACITY_HANDLERS,
    )


def preload_model_capacity(args) -> dict:
    """Read local checkpoint metadata only; fail closed on unknown structure."""
    family = resolve_model_family(args)
    spec = get_model_family_spec(family)
    path = getattr(args, "pretrained_model_name_or_path", None)
    count = _preload_capacity_handler_for(family)(path, family, spec)
    return {"model_family": family, "block_count": count,
            "model_limit": model_swap_limit(count)}


def loaded_blocks(model, family: str):
    spec = MODEL_FAMILY_REGISTRY.get(family)
    if spec is None or not spec.topology.supports_adaptive_swap_capacity:
        raise ValueError(f"Adaptive swap capacity does not support model_family={family!r}")
    return getattr(model, spec.topology.block_container)


def loaded_model_limit(model, family: str) -> int:
    return model_swap_limit(len(loaded_blocks(model, family)))


def loaded_host_capacity(args, model, expected: dict) -> dict:
    """Only a CPU-resident model permits the incremental host-master budget."""
    from .policy import host_swap_limit
    from .probe import model_block_bytes
    from .resources import host_memory

    family = expected["model_family"]
    count = len(loaded_blocks(model, family))
    if count != expected["block_count"] or model_swap_limit(count) != expected["model_limit"]:
        raise ValueError("Adaptive swap model structure drifted after preload")
    blocks = loaded_blocks(model, family)
    if any(tensor.device.type != "cpu" for block in blocks
           for tensor in chain(block.parameters(), block.buffers())):
        return {"host_limit": None, "host_budget_reason": "model_not_cpu_resident"}
    sizes = model_block_bytes(model, family)
    if len(sizes) != count:
        raise ValueError("Adaptive swap loaded block inventory drifted")
    memory = host_memory()
    limit = host_swap_limit(sizes, memory.available, memory.reserve)
    return {"host_limit": limit, "host_budget_reason": "measured_cpu_model",
            "host_after_model_load": memory.to_dict()}
