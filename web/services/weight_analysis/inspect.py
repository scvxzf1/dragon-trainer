"""Public inspect entrypoints for file and upload analysis."""

from __future__ import annotations

from contextlib import nullcontext
import io
from pathlib import Path
from typing import Any, Mapping

import torch

from web.services.weight_analysis.adapters import PARTIAL_TYPES, UploadTensors, adapter_diagnostics
from web.services.weight_analysis.cache import SCHEMA_VERSION, inspect_cached
from web.services.weight_analysis.constants import MAX_UPLOAD_WEIGHT_BYTES, WEIGHT_EXTS
from web.services.weight_analysis.context import call
from web.services.weight_analysis.diagnostics import diagnostics, export_safe_metadata
from web.services.weight_analysis.io import open_tensors
from library.models.component_loader_utils import load_state_dict_from_path
from web.services.weight_analysis.spectral import validate_mode
from web.services.weight_analysis.topology import resolve_topology


def inspect_weight(path: str, *, task: dict[str, Any] | None = None, training_service: Any = None,
                   mode: str = "basic") -> dict[str, Any]:
    """Inspect one safetensors file and summarize static ΔW energy."""

    weight_path = call("resolve_analysis_weight", path, task=task, training_service=training_service)
    return inspect_cached(weight_path, mode)


def _inspect_file(weight_path: Path, mode: str = "basic") -> dict[str, Any]:
    if weight_path.suffix.lower() == ".safetensors":
        metadata, keys = call("_read_safetensors_header", weight_path)
        metadata_source = "safetensors_header"
        load_state = lambda: open_tensors(weight_path)
    else:
        try:
            state_dict = load_state_dict_from_path(weight_path, device="cpu")
        except Exception as exc:
            raise ValueError(f"读取权重失败 ({weight_path}): {exc}") from exc
        if not isinstance(state_dict, Mapping):
            raise ValueError(f"权重必须是 state_dict 映射: {weight_path}")
        metadata, keys, metadata_source = {}, [str(key) for key in state_dict], "unavailable"
        load_state = lambda: state_dict
    adapter_type, unsupported = call("_detect_adapter_type", keys, metadata, weight_path.name)
    base_payload = call("_base_payload", weight_path, metadata, adapter_type, unsupported)
    base_payload["metadata_source"] = metadata_source
    return call(
        "_inspect_loaded_weight",
        file_name=weight_path.name,
        keys=keys,
        mode=mode,
        metadata=metadata,
        adapter_type=adapter_type,
        unsupported=unsupported,
        base_payload=base_payload,
        load_state=load_state,
    )


def inspect_weight_bytes(data: bytes, *, filename: str = "uploaded.safetensors", mode: str = "basic") -> dict[str, Any]:
    """Inspect an uploaded safetensors file without persisting it to outputs."""
    return _inspect_upload_source(data, filename, mode)[0]


def _inspect_upload_source(data: bytes, filename: str, mode: str = "basic"):
    validate_mode(mode)
    clean_name = Path(str(filename or "uploaded.safetensors").replace("\\", "/")).name
    if Path(clean_name).suffix.lower() not in WEIGHT_EXTS:
        raise ValueError("只支持 .safetensors、.pt、.pth、.bin 或 .ckpt 权重文件")
    if len(data) > MAX_UPLOAD_WEIGHT_BYTES:
        raise ValueError(f"拖入文件过大，最大支持 {MAX_UPLOAD_WEIGHT_BYTES // (1024 * 1024)} MiB")
    if Path(clean_name).suffix.lower() == ".safetensors":
        metadata, keys = call("_read_safetensors_header_bytes", data)
        metadata_source = "safetensors_header"
    else:
        try:
            state_dict = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ValueError(f"读取上传权重失败: {exc}") from exc
        if isinstance(state_dict, dict) and isinstance(state_dict.get("state_dict"), dict):
            state_dict = state_dict["state_dict"]
        if not isinstance(state_dict, Mapping):
            raise ValueError("上传权重必须是 state_dict 映射")
        metadata, keys, metadata_source = {}, [str(key) for key in state_dict], "unavailable"
    adapter_type, unsupported = call("_detect_adapter_type", keys, metadata, clean_name)
    base_payload = call("_uploaded_base_payload", clean_name, len(data), metadata, adapter_type, unsupported)
    base_payload["metadata_source"] = metadata_source
    state = {}
    if adapter_type in PARTIAL_TYPES:
        state = UploadTensors(data) if metadata_source == "safetensors_header" else state_dict
    elif not unsupported.get("unsupported"):
        state = call("_load_safetensors_tensors_bytes", data) if metadata_source == "safetensors_header" else state_dict
    payload = call(
        "_inspect_loaded_weight",
        file_name=clean_name,
        keys=keys,
        mode=mode,
        metadata=metadata,
        adapter_type=adapter_type,
        unsupported=unsupported,
        base_payload=base_payload,
        load_state=lambda: state,
    )
    return payload, state


def _inspect_loaded_weight(
    *,
    file_name: str,
    metadata: Mapping[str, str],
    adapter_type: str,
    unsupported: Mapping[str, Any],
    base_payload: dict[str, Any],
    load_state: Any,
    keys: list[str],
    mode: str,
) -> dict[str, Any]:
    layer_rows = []
    level, details = "metadata_only", {}
    if adapter_type == "ReFT":
        details = {"reft": {"kind": "reft", "tensor_count": len(keys)}}
    elif not unsupported.get("unsupported") or adapter_type in PARTIAL_TYPES:
        source = load_state()
        with (nullcontext(source) if isinstance(source, Mapping) else source) as state:
            if adapter_type in PARTIAL_TYPES:
                level, details = adapter_diagnostics(adapter_type, state, metadata)
            else:
                level = "full"
                layer_rows = call("_compute_layers", state, adapter_type, metadata, mode=mode)
        if level == "full" and not layer_rows:
            base_payload["unsupported"] = {
                "unsupported": True,
                "reason": "没有找到可重建 ΔW 的 LoRA / LoHa / LoKr 层。",
            }

    layers = call("_finalize_layer_contributions", layer_rows)
    topology = resolve_topology(metadata, keys)
    valid = [layer for layer in layers if layer["status"] in {"valid", "zero"}]
    branches = {layer["branch"] for layer in valid} & {"llm_adapter", "refiner"}
    return {
        **base_payload,
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "analysis_level": level,
        "adapter_details": details,
        "model_family": topology.family,
        "architecture": topology.architecture,
        "export_safe_metadata": export_safe_metadata(metadata),
        "diagnostics": diagnostics(layers),
        "summary": call("_summary", file_name, adapter_type, metadata, layers),
        "layers": layers,
        "component_summary": call("_component_summary", valid),
        "block_summary": call("_block_summary", valid),
        "style_top20": call("_top_candidates", valid, kind="style"),
        "character_top20": call("_top_candidates", valid, kind="character"),
        "heatmap": call("_heatmap", valid) if layers else call("_empty_heatmap"),
        "branch_heatmaps": {branch: call("_heatmap", valid, branch=branch) for branch in sorted(branches)},
    }
