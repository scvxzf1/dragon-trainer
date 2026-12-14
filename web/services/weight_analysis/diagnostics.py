"""Diagnostic categories and strict export metadata policy."""

from __future__ import annotations

import math
import re
from statistics import median
from typing import Any, Mapping

from web.services.weight_analysis.topology import architecture_family, registered_family


_NUMERIC_KEYS = {
    "ss_network_dim", "ss_network_alpha", "ss_epoch", "ss_steps", "ss_learning_rate",
    "ss_anima_num_blocks", "ss_num_epochs", "ss_max_train_steps", "ss_anima_model_channels",
}


def export_safe_metadata(metadata: Mapping[str, str]) -> dict[str, str]:
    safe = {}
    for key, value in metadata.items():
        if key in _NUMERIC_KEYS and re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", value):
            if math.isfinite(float(value)):
                safe[key] = value
        elif key == "ss_network_spec" and value.lower() in {"lora", "loha", "lokr", "dora", "vera"}:
            safe[key] = value
        elif key == "ss_model_family" and registered_family(value) != "unknown":
            safe[key] = value
        elif key == "modelspec.architecture" and architecture_family(value) != "unknown":
            if re.fullmatch(r"(?:anima|krea[-_ ]?2(?:[-_]raw)?|z[-_ ]?image|qwen[-_ ]?image[-_ ]2[._]?1|moss[-_ ]image)(?:[-_](?:28|40))?", value, re.I):
                safe[key] = value
    return safe


def diagnostics(layers: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {key: [] for key in ("nonfinite", "zero", "missing_pair", "invalid_shape", "unsupported", "outlier")}
    positive = [layer["rms"] for layer in layers if layer["status"] == "valid"]
    threshold = 10 * median(positive) if positive else math.inf
    for layer in layers:
        status = layer["status"]
        if status == "valid":
            if layer["rms"] <= threshold:
                continue
            status = "outlier"
        groups[status].append({"name": layer["name"], "error": layer["error"], "rms": layer["rms"]})
    return {
        **{f"{status}_layers": entries for status, entries in groups.items()},
        "counts": {status: len(entries) for status, entries in groups.items()},
    }
