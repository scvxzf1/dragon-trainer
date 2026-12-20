"""Layer-local CPU diagnostics for adapters without a static, complete ΔW."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import json
import math
import re
from typing import Iterator, Mapping

import torch

from web.services.weight_analysis.constants import TOP_LAYER_LIMIT
from web.services.weight_analysis.layers import Row, State, _alpha_value, linear_inner
from web.services.weight_analysis.topology import parse_layer_name, resolve_topology

PARTIAL_TYPES = {"DoRA", "VeRA", "Hydra/Chimera"}
_EXPERT = re.compile(r"(.+)\.lora_(up|down)s\.(\d{1,9})\.weight$")
_SCALES = (".dora_scale", ".dora_magnitude", ".dora_scale.weight")


class UploadTensors(Mapping[str, torch.Tensor]):
    """Decode one upload tensor at a time with the safetensors dtype and shape checks."""

    def __init__(self, data: bytes):
        start = 8 + int.from_bytes(data[:8], "little")
        self.header = json.loads(data[8:start])
        self.header.pop("__metadata__", None)
        self.body = memoryview(data)[start:]

    def __iter__(self) -> Iterator[str]:
        return iter(self.header)

    def __len__(self) -> int:
        return len(self.header)

    def __contains__(self, key: object) -> bool:
        return key in self.header

    def __getitem__(self, key: str) -> torch.Tensor:
        from safetensors.torch import load

        entry = self.header[key]
        try:
            start, end = entry["data_offsets"]
            if type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(self.body):
                raise ValueError("数据偏移越界")
            header = json.dumps({key: {**entry, "data_offsets": [0, end - start]}}).encode()
            header += b" " * (-len(header) % 8)
            return load(len(header).to_bytes(8, "little") + header + self.body[start:end])[key]
        except Exception as exc:
            raise ValueError(f"读取上传张量 {key} 失败: {exc}") from exc


def _finite(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and tensor.numel() > 0 and torch.isfinite(tensor).all().item()


def _direction(state: State, name: str, up: torch.Tensor | None, down: torch.Tensor | None):
    if not _finite(up) or not _finite(down) or up.ndim != 2 or down.ndim != 2 or up.shape[1] != down.shape[0]:
        return None
    rank = down.shape[0]
    try:
        scale = _alpha_value(state, name, default=rank) / rank
    except (RuntimeError, FloatingPointError):
        return None
    energy = linear_inner(up, down, up, down)
    norm = math.sqrt(max(0.0, energy)) * abs(scale)
    if math.isfinite(energy) and math.isfinite(norm):
        return norm, scale
    return None


def _dora(state: State, metadata: Mapping[str, str]) -> Row:
    suffixes = (*_SCALES, ".lora_up.weight", ".lora_down.weight")
    names = {key.removesuffix(suffix) for key in state for suffix in suffixes if key.endswith(suffix)}
    topology = resolve_topology(metadata, names)
    rows = []
    count = 0
    mean = squared = 0.0
    minimum, maximum = math.inf, -math.inf
    failed_layer_count = 0
    failure_reasons = []
    for name in sorted(names):
        scale = next((state[name + suffix] for suffix in _SCALES if name + suffix in state), None)
        scale_mean = None
        if _finite(scale):
            values = scale.double()
            size = values.numel()
            scale_mean = values.mean().item()
            difference = scale_mean - mean
            squared += values.var(correction=0).item() * size + difference**2 * count * size / (count + size)
            mean += difference * size / (count + size)
            count += size
            minimum = min(minimum, values.min().item())
            maximum = max(maximum, values.max().item())
        result = _direction(state, name, state.get(name + ".lora_up.weight"), state.get(name + ".lora_down.weight"))
        if result is not None:
            parsed = parse_layer_name(name, topology)
            rows.append({"name": name, "block": parsed["block"], "component": parsed["component"],
                         "direction_fro_norm": result[0], "scale_mean": scale_mean})
        else:
            failed_layer_count += 1
            failure_reasons.append({"layer": name, "reason": "DoRA direction factors are missing, non-finite, or shape-incompatible"})
    rows.sort(key=lambda row: row["direction_fro_norm"], reverse=True)
    total = math.fsum(row["direction_fro_norm"] for row in rows)
    return {
        "kind": "dora", "layer_count": len(names),
        "failed_layer_count": failed_layer_count,
        "failure_reasons": failure_reasons[:TOP_LAYER_LIMIT],
        "failure_level": "warning" if failed_layer_count else "ok",
        "scale_stats": {"count": count, "mean": mean if count else None,
                        "std": math.sqrt(squared / count) if count else None,
                        "min": minimum if count else None, "max": maximum if count else None},
        "direction_norm_summary": {"total_fro_norm": total, "mean_fro_norm": total / len(rows) if rows else 0.0,
                                   "top_layers": rows[:TOP_LAYER_LIMIT]},
    }


def _vera(state: State) -> Row:
    names = set()
    result = {"kind": "vera"}
    for label in ("lambda_b", "lambda_d"):
        suffix = f".vera_{label}"
        count = 0
        total = 0.0
        for key in sorted(state):
            if key.endswith(suffix):
                names.add(key.removesuffix(suffix))
                tensor = state[key]
                if _finite(tensor):
                    count += tensor.numel()
                    total += tensor.double().abs().sum().item()
        result[f"{label}_count"] = count
        result[f"{label}_mean_abs"] = total / count if count else None
    return {**result, "layer_count": len(names)}


def _expert_factors(state: State, name: str, indexed: dict[int, dict[str, str]]):
    shared = {side: state.get(f"{name}.lora_{side}.weight") for side in ("up", "down")}
    stacked = {side: state.get(f"{name}.lora_{side}_weight") for side in shared}
    indices = set(indexed)
    for tensor in stacked.values():
        if tensor is not None and tensor.ndim == 3:
            indices.update(range(len(tensor)))
    for index in sorted(indices):
        pair = shared.copy()
        for side, tensor in stacked.items():
            if side in indexed.get(index, {}):
                pair[side] = state[indexed[index][side]]
            elif tensor is not None and tensor.ndim == 3 and index < len(tensor):
                pair[side] = tensor[index]
        up, down = pair["up"], pair["down"]
        result = _direction(state, name, up, down)
        if result is not None:
            yield index, up, down, *result


def _moe(state: State) -> Row:
    """Average pairwise direction cosines within layers, skipping zero experts."""
    groups = defaultdict(lambda: defaultdict(dict))
    routers = []
    for key in sorted(state):
        if "router" in key.lower():
            routers.append(key)
        elif match := _EXPERT.fullmatch(key):
            name, side, index = match.groups()
            groups[name][int(index)][side] = key
        elif key.endswith((".lora_up_weight", ".lora_down_weight")):
            groups.setdefault(key.rsplit(".", 1)[0], defaultdict(dict))
    experts = {}
    rejected_expert_count = 0
    rejected_experts = []
    cosine_total = 0.0
    cosine_count = 0
    for name, indexed in groups.items():
        factors = list(_expert_factors(state, name, indexed))
        expected_indices = set(indexed)
        for tensor in (state.get(f"{name}.lora_up_weight"), state.get(f"{name}.lora_down_weight")):
            if tensor is not None and tensor.ndim == 3:
                expected_indices.update(range(len(tensor)))
        valid_indices = {factor[0] for factor in factors}
        invalid_indices = sorted(expected_indices - valid_indices)
        rejected_expert_count += len(invalid_indices)
        rejected_experts.extend({"layer": name, "expert_index": index, "reason": "expert factors are missing, non-finite, or shape-incompatible"} for index in invalid_indices)
        for index, _, _, norm, _ in factors:
            expert = experts.setdefault(index, {"index": index, "fro_norm": 0.0, "layer_count": 0})
            expert["fro_norm"] = math.hypot(expert["fro_norm"], norm)
            expert["layer_count"] += 1
        for left, right in combinations(factors, 2):
            _, up_a, down_a, norm_a, scale_a = left
            _, up_b, down_b, norm_b, scale_b = right
            if not norm_a or not norm_b or up_a.shape[0] != up_b.shape[0] or down_a.shape[1] != down_b.shape[1]:
                continue
            cosine = linear_inner(up_a, down_a, up_b, down_b) * scale_a / norm_a * scale_b / norm_b
            if math.isfinite(cosine):
                cosine_total += max(-1.0, min(1.0, cosine))
                cosine_count += 1
    return {
        "kind": "moe", "layer_count": len(groups), "expert_count": len(experts),
        "rejected_expert_count": rejected_expert_count,
        "rejected_experts": rejected_experts[:TOP_LAYER_LIMIT],
        "failure_level": "warning" if rejected_expert_count else "ok",
        "experts": [experts[index] for index in sorted(experts)],
        "mean_expert_cosine": cosine_total / cosine_count if cosine_count else None,
        "router_summary": {"key_count": len(routers), "router_keys_sample": routers[:TOP_LAYER_LIMIT]},
    }


def adapter_diagnostics(adapter_type: str, state: State, metadata: Mapping[str, str]) -> tuple[str, Row]:
    if adapter_type == "DoRA":
        details = _dora(state, metadata)
        partial = details["scale_stats"]["count"] or details["direction_norm_summary"]["top_layers"] or details["failed_layer_count"]
    elif adapter_type == "VeRA":
        details = _vera(state)
        partial = details["lambda_b_count"] or details["lambda_d_count"]
    else:
        details = _moe(state)
        partial = details["expert_count"] or details["router_summary"]["key_count"] or details["rejected_expert_count"]
    return ("partial" if partial else "metadata_only"), {details["kind"]: details}
