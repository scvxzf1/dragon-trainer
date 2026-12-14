"""CPU-only comparison of two static adapter deltas, oriented from A to B."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import nullcontext
from functools import partial
from itertools import zip_longest
import math
from typing import Any

import torch

from web.services.weight_analysis import inspect, layers
from web.services.weight_analysis.cache import SCHEMA_VERSION
from web.services.weight_analysis.constants import FACTOR_SUFFIXES
from web.services.weight_analysis.context import call
from web.services.weight_analysis.io import open_tensors
from web.services.weight_analysis.layers import Row, State
from web.services.weight_analysis.summary import _ordered_components
from web.services.weight_analysis.topology import _normalize_component


def compare_weights(path_a: str, path_b: str, *, task_a: Row | None = None, task_b: Row | None = None,
                    training_service: Any = None, mode: str = "basic") -> Row:
    return compare_weight_sources(
        {"path": path_a, "task": task_a}, {"path": path_b, "task": task_b},
        training_service=training_service, mode=mode,
    )


def _inspect_source(source: Row, training_service: Any):
    if not isinstance(source, dict) or ("bytes" in source) == ("path" in source):
        raise ValueError("每侧只能指定一个权重文件或路径")
    if "bytes" in source:
        if not isinstance(source["bytes"], bytes):
            raise ValueError("上传权重必须为 bytes")
        payload, state = inspect._inspect_upload_source(source["bytes"], source.get("filename"))
        return payload, partial(nullcontext, state)
    task = source.get("task")
    weight_path = call("resolve_analysis_weight", source["path"], task=task, training_service=training_service)
    payload = call("inspect_weight", weight_path.as_uri(), task=task, training_service=training_service)
    return payload, partial(open_tensors, weight_path)


def _compatibility(primary: Row, comparison: Row) -> Row:
    family_a, family_b = primary["model_family"], comparison["model_family"]
    same_family = family_a == family_b
    same_architecture = (
        same_family and primary["architecture"] == comparison["architecture"]
        and primary["summary"]["depth_profile"]["total_blocks"] == comparison["summary"]["depth_profile"]["total_blocks"]
    )
    base_a, base_b = (item["metadata"].get("ss_base_model_version", "").strip() for item in (primary, comparison))
    base_match = "unknown"
    if base_a and base_b:
        base_match = "matched" if base_a == base_b else "mismatch"
    reasons = []
    for side, item in (("A", primary), ("B", comparison)):
        if item["unsupported"]["unsupported"]:
            reasons.append(f"权重 {side} 不支持比较：{item['unsupported']['reason']}")
    if not same_family and "unknown" not in (family_a, family_b):
        reasons.append(f"模型族不同（{family_a} 与 {family_b}），不支持跨族逐层比较")
    return {
        "same_family": same_family, "same_architecture": same_architecture, "base_model_match": base_match,
        "comparable": not reasons, "reason": "；".join(reasons),
    }


def _by_logical_name(payload: Row) -> dict[tuple, dict[tuple, Row]]:
    groups = defaultdict(dict)
    for layer in payload["layers"]:
        key = (layer["branch"], layer["block"], layer["refiner_block"], layer["component"],
               _normalize_component(layer["name"]))
        groups[key][layer["name"], layer["adapter_type"]] = layer
    return groups


def _aligned_layers(primary: Row, comparison: Row):
    """Prefer same-adapter pairs when a single tensor prefix has multiple adapters."""
    groups_a, groups_b = _by_logical_name(primary), _by_logical_name(comparison)
    for key in sorted(groups_a.keys() | groups_b.keys(), key=str):
        left, right = groups_a.get(key, {}), groups_b.get(key, {})
        for pair in sorted(left.keys() & right.keys()):
            yield left.pop(pair), right.pop(pair)
        yield from zip_longest((left[pair] for pair in sorted(left)), (right[pair] for pair in sorted(right)))


def _factors(state: State, layer: Row) -> State:
    prefix = layer["name"]
    return {suffix: state[prefix + suffix] for suffix in FACTOR_SUFFIXES[layer["adapter_type"]]
            if prefix + suffix in state}


def _linear_pair(factors_a: State, factors_b: State, scale_a: float, scale_b: float) -> tuple[float, float]:
    down_a, up_a = (factors_a[key].double() for key in FACTOR_SUFFIXES["LoRA"])
    down_b, up_b = (factors_b[key].double() for key in FACTOR_SUFFIXES["LoRA"])
    inner = ((up_b.T @ up_a) * (down_a @ down_b.T).T).sum().item() * scale_a * scale_b
    up_cat = torch.cat((scale_b * up_b, -scale_a * up_a), dim=1)
    down_cat = torch.cat((down_b, down_a), dim=0)
    upper_up = torch.linalg.qr(up_cat, mode="r").R
    upper_down = torch.linalg.qr(down_cat.T, mode="r").R
    distance = torch.linalg.vector_norm(upper_up @ upper_down.T).item()
    return inner, distance


def _pair_metrics(left: Row, right: Row, state_a: State, state_b: State) -> tuple[float, float]:
    scale_a, scale_b = left["alpha"] / left["rank"], right["alpha"] / right["rank"]
    if not scale_a or not scale_b:
        return 0.0, right["fro_norm"] if not scale_a else left["fro_norm"]
    factors_a, factors_b = _factors(state_a, left), _factors(state_b, right)
    if left["adapter_type"] == right["adapter_type"] == "LoRA" and len(left["shape"]) == 2:
        return _linear_pair(factors_a, factors_b, scale_a, scale_b)
    shape, read_a = layers.delta_reader(left["adapter_type"], factors_a, scale_a)
    _, read_b = layers.delta_reader(right["adapter_type"], factors_b, scale_b)
    inner = distance_sq = 0.0
    for rows, cols in layers.delta_tiles(shape):
        tile_a, tile_b = read_a(rows, cols), read_b(rows, cols)
        inner += (tile_a * tile_b).sum().item()
        distance_sq += (tile_b - tile_a).square().sum().item()
    return inner, math.sqrt(distance_sq)


def _cosine(inner: float, norm_a: float, norm_b: float) -> float | None:
    denominator = norm_a * norm_b
    return max(-1.0, min(1.0, inner / denominator)) if denominator else None


def _compare_layer(left: Row | None, right: Row | None, state_a: State, state_b: State) -> Row:
    layer = left or right
    row = {
        **{key: layer[key] for key in ("name", "branch", "block", "refiner_block", "component")},
        "match_status": "incompatible", "reason": "", "norm_delta": None, "delta_distance": None,
        "cosine_similarity": None, "relative_distance": None, "energy_share_delta": None,
    }
    for side, item in (("a", left), ("b", right)):
        row[f"fro_{side}"] = item["fro_norm"] if item else None
        for key in ("rms", "adapter_type", "shape"):
            row[f"{key}_{side}"] = item[key] if item else None
    if not left or not right:
        row["match_status"] = "only_a" if left else "only_b"
        return row
    for side, item in (("A", left), ("B", right)):
        if item["status"] not in {"valid", "zero"}:
            row["reason"] = f"{side} 层无法重建：{item['status']} {item['error']}"
            return row
    if left["shape"] != right["shape"]:
        row["reason"] = f"ΔW 形状不一致：{left['shape']} 与 {right['shape']}"
        return row
    inner, distance = _pair_metrics(left, right, state_a, state_b)
    norm_a, norm_b = row["fro_a"], row["fro_b"]
    row.update(
        match_status="matched", _inner=inner, norm_delta=norm_b - norm_a, delta_distance=distance,
        cosine_similarity=_cosine(inner, norm_a, norm_b), relative_distance=distance / norm_a if norm_a else None,
        energy_share_delta=right["energy_contribution"] - left["energy_contribution"],
    )
    return row


def _coverage(rows: list[Row], primary: Row, comparison: Row) -> Row:
    counts = Counter(row["match_status"] for row in rows)
    return {
        "total_a": len(primary["layers"]), "total_b": len(comparison["layers"]),
        **{key: counts[key] for key in ("matched", "only_a", "only_b", "incompatible")},
        "coverage_ratio": counts["matched"] / len(rows) if rows else 0.0,
    }


def _aggregate(rows: list[Row]) -> Row:
    """Compute vector metrics over the common subspace of reconstructible layers."""
    matched = [row for row in rows if row["match_status"] == "matched"]
    if not matched:
        return dict.fromkeys(("fro_a", "fro_b", "norm_delta", "delta_distance", "cosine_similarity",
                              "relative_distance", "energy_share_delta"))
    norm_a = math.hypot(*(row["fro_a"] for row in matched))
    norm_b = math.hypot(*(row["fro_b"] for row in matched))
    distance = math.hypot(*(row["delta_distance"] for row in matched))
    inner = math.fsum(row["_inner"] for row in matched)
    return {
        "fro_a": norm_a, "fro_b": norm_b, "norm_delta": norm_b - norm_a,
        "delta_distance": distance, "cosine_similarity": _cosine(inner, norm_a, norm_b),
        "relative_distance": distance / norm_a if norm_a else None,
        "energy_share_delta": math.fsum(row["energy_share_delta"] for row in matched),
    }


def _summary(rows: list[Row], primary: Row, comparison: Row, comparable: bool) -> Row:
    norm_a, norm_b = (item["summary"]["global_fro_norm"] for item in (primary, comparison))
    metrics = _aggregate(rows)
    cosines = [row["cosine_similarity"] for row in rows if row["cosine_similarity"] is not None]
    return {
        "global_norm_a": norm_a, "global_norm_b": norm_b, "global_norm_delta": norm_b - norm_a,
        "global_distance": (metrics["delta_distance"] or 0.0) if comparable else None,
        "global_cosine": metrics["cosine_similarity"], "relative_distance": metrics["relative_distance"],
        "mean_cosine": math.fsum(cosines) / len(cosines) if cosines else None,
        "flipped_layer_count": sum(value < 0 for value in cosines),
    }


def _group_diff(rows: list[Row], key: str) -> list[Row]:
    groups = defaultdict(list)
    for row in rows:
        if key == "block" and row["branch"] != "main":
            continue
        groups[row[key]].append(row)
    result = []
    for label, items in sorted(groups.items(), key=lambda pair: (pair[0] is None, pair[0] if pair[0] is not None else "")):
        metrics = _aggregate(items)
        if metrics["delta_distance"] is None:
            for side in ("a", "b"):
                values = [item[f"fro_{side}"] for item in items if item[f"fro_{side}"] is not None]
                metrics[f"fro_{side}"] = math.hypot(*values) if values else None
        result.append({
            key: label,
            "label": "其他" if label is None else str(label),
            "layer_count": len(items),
            "matched_count": sum(item["match_status"] == "matched" for item in items),
            "only_a": sum(item["match_status"] == "only_a" for item in items),
            "only_b": sum(item["match_status"] == "only_b" for item in items),
            **metrics,
        })
    return result


def _cell(items: list[Row]) -> Row:
    metrics = _aggregate(items)
    statuses = {item["match_status"] for item in items}
    if "matched" in statuses:
        status = "zero" if metrics["cosine_similarity"] is None else "matched"
    else:
        status = statuses.pop() if len(statuses) == 1 else "incompatible"
    return {
        "status": status, "norm_delta": metrics["norm_delta"],
        "distance": metrics["delta_distance"], "cosine": metrics["cosine_similarity"],
    }


def _heatmap(rows: list[Row]) -> Row:
    groups = defaultdict(list)
    for row in rows:
        if row["branch"] == "main" and isinstance(row["block"], int):
            groups[row["block"], row["component"]].append(row)
    cells = {key: _cell(items) for key, items in groups.items()}
    blocks = sorted({block for block, _ in cells})
    components = _ordered_components(component for _, component in cells)
    missing = {"status": "missing", "norm_delta": None, "distance": None, "cosine": None}
    matrices = {
        f"{key}_matrix": [[cells.get((block, component), missing)[key] for component in components] for block in blocks]
        for key in missing
    }
    return {
        "blocks": blocks, "components": components, **matrices,
        "max_abs_norm_delta": max((abs(cell["norm_delta"] or 0.0) for cell in cells.values()), default=0.0),
        "max_distance": max((cell["distance"] or 0.0 for cell in cells.values()), default=0.0),
    }


def compare_weight_sources(source_a: Row, source_b: Row, *, training_service: Any = None, mode: str = "basic") -> Row:
    """Compare server paths and/or in-memory uploads without persisting tensors."""
    if mode != "basic":
        raise ValueError("权重比较仅支持 basic 模式")
    primary, open_a = _inspect_source(source_a, training_service)
    comparison, open_b = _inspect_source(source_b, training_service)
    compatibility = _compatibility(primary, comparison)
    rows = []
    if compatibility["comparable"]:
        with open_a() as state_a, open_b() as state_b:
            rows = [_compare_layer(left, right, state_a, state_b) for left, right in _aligned_layers(primary, comparison)]
    result = {
        "ok": True, "schema_version": SCHEMA_VERSION, "primary": primary, "comparison": comparison,
        "compatibility": compatibility, "coverage": _coverage(rows, primary, comparison),
        "summary": _summary(rows, primary, comparison, compatibility["comparable"]), "layers": rows,
        "component_diff": _group_diff(rows, "component"), "block_diff": _group_diff(rows, "block"),
        "heatmap": _heatmap(rows),
    }
    for row in rows:
        row.pop("_inner", None)
    return result
