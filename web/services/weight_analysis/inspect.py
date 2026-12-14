"""Public inspect entrypoints for file and upload analysis."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping

from web.services.weight_analysis.cache import SCHEMA_VERSION, inspect_cached
from web.services.weight_analysis.constants import MAX_UPLOAD_WEIGHT_BYTES, WEIGHT_EXTS
from web.services.weight_analysis.context import call
from web.services.weight_analysis.diagnostics import diagnostics, export_safe_metadata
from web.services.weight_analysis.io import open_tensors
from web.services.weight_analysis.topology import resolve_topology


def inspect_weight(path: str, *, task: dict[str, Any] | None = None, training_service: Any = None) -> dict[str, Any]:
    """Inspect one safetensors file and summarize static ΔW energy."""

    weight_path = call("resolve_analysis_weight", path, task=task, training_service=training_service)
    return inspect_cached(weight_path)


def _inspect_file(weight_path: Path) -> dict[str, Any]:
    metadata, keys = call("_read_safetensors_header", weight_path)
    adapter_type, unsupported = call("_detect_adapter_type", keys, metadata)
    base_payload = call("_base_payload", weight_path, metadata, adapter_type, unsupported)
    return call(
        "_inspect_loaded_weight",
        file_name=weight_path.name,
        metadata=metadata,
        adapter_type=adapter_type,
        unsupported=unsupported,
        base_payload=base_payload,
        load_state=lambda: open_tensors(weight_path),
    )


def inspect_weight_bytes(data: bytes, *, filename: str = "uploaded.safetensors") -> dict[str, Any]:
    """Inspect an uploaded safetensors file without persisting it to outputs."""
    return _inspect_upload_source(data, filename)[0]


def _inspect_upload_source(data: bytes, filename: str):
    clean_name = Path(str(filename or "uploaded.safetensors").replace("\\", "/")).name
    if Path(clean_name).suffix.lower() not in WEIGHT_EXTS:
        raise ValueError("只支持 .safetensors 权重文件")
    if len(data) > MAX_UPLOAD_WEIGHT_BYTES:
        raise ValueError(f"拖入文件过大，最大支持 {MAX_UPLOAD_WEIGHT_BYTES // (1024 * 1024)} MiB")
    metadata, keys = call("_read_safetensors_header_bytes", data)
    adapter_type, unsupported = call("_detect_adapter_type", keys, metadata)
    base_payload = call("_uploaded_base_payload", clean_name, len(data), metadata, adapter_type, unsupported)
    state = {} if unsupported.get("unsupported") else call("_load_safetensors_tensors_bytes", data)
    payload = call(
        "_inspect_loaded_weight",
        file_name=clean_name,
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
) -> dict[str, Any]:
    layer_rows = []
    if not unsupported.get("unsupported"):
        source = load_state()
        with (nullcontext(source) if isinstance(source, Mapping) else source) as state:
            layer_rows = call("_compute_layers", state, adapter_type, metadata)
        if not layer_rows:
            base_payload["unsupported"] = {
                "unsupported": True,
                "reason": "没有找到可重建 ΔW 的 LoRA / LoHa / LoKr 层。",
            }

    layers = call("_finalize_layer_contributions", layer_rows)
    topology = resolve_topology(metadata, (layer["name"] for layer in layers))
    valid = [layer for layer in layers if layer["status"] in {"valid", "zero"}]
    branches = {layer["branch"] for layer in valid} & {"llm_adapter", "refiner"}
    return {
        **base_payload,
        "schema_version": SCHEMA_VERSION,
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
