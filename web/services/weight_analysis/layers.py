"""Per-layer ΔW statistics for LoRA / LoHa / LoKr."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import torch

from web.services.weight_analysis.constants import CHARACTER_PRIORITY, FACTOR_SUFFIXES, STYLE_PRIORITY
from web.services.weight_analysis.spectral import linear_spectrum
from web.services.weight_analysis.topology import _normalize_component as _normalize_component
from web.services.weight_analysis.topology import parse_layer_name, resolve_topology


State = Mapping[str, torch.Tensor]
Row = dict[str, Any]


def _compute_layers(state: State, adapter_type: str, metadata: Mapping[str, str], *, mixed: bool = True,
                    mode: str = "basic") -> list[Row]:
    if adapter_type not in FACTOR_SUFFIXES:
        return []
    groups = set()
    for key in state:
        for adapter, suffixes in FACTOR_SUFFIXES.items():
            if (mixed or adapter == adapter_type) and key.endswith(suffixes):
                suffix = next(item for item in suffixes if key.endswith(item))
                groups.add((key.removesuffix(suffix), adapter))
    topology = resolve_topology(metadata, (prefix for prefix, _ in groups))
    rows = []
    for prefix, adapter in sorted(groups):
        row = _compute_one(state, prefix, adapter, metadata, mode)
        row.update(parse_layer_name(prefix, topology))
        row["heuristic_supported"] = topology.heuristic_supported and row["branch"] == "main"
        rows.append(row)
    return rows


def _compute_lora_layers(state: State, metadata: Mapping[str, str]) -> list[Row]:
    return _compute_layers(state, "LoRA", metadata, mixed=False)


def _compute_loha_layers(state: State, metadata: Mapping[str, str]) -> list[Row]:
    return _compute_layers(state, "LoHa", metadata, mixed=False)


def _compute_lokr_layers(state: State, metadata: Mapping[str, str]) -> list[Row]:
    return _compute_layers(state, "LoKr", metadata, mixed=False)


def _compute_one(state: State, prefix: str, adapter: str, metadata: Mapping[str, str], mode: str) -> Row:
    suffixes = FACTOR_SUFFIXES[adapter]
    if adapter == "LoKr":
        suffixes = tuple(
            suffix for base in (".lokr_w1", ".lokr_w2")
            for suffix in ((base,) if prefix + base in state else (base + "_a", base + "_b"))
        )
    factors = {suffix: state[prefix + suffix] for suffix in suffixes if prefix + suffix in state}
    tensors = list(factors.values())
    missing = [suffix for suffix in suffixes if suffix not in factors]
    if missing:
        return _layer_error(prefix, adapter, "缺少 " + ", ".join(missing), tensors, status="missing_pair")
    try:
        if any(not tensor.numel() for tensor in tensors):
            raise ValueError("权重张量为空")
        if not all(torch.isfinite(tensor).all().item() for tensor in tensors):
            raise FloatingPointError("权重含 NaN / Inf")
        if adapter == "LoRA":
            down, up = tensors
            rank = max(1, _rank_from_down(down, metadata))
            alpha = _alpha_value(state, prefix, default=rank)
            if up.ndim == down.ndim == 2:
                row = _linear_stats(prefix, up, down, alpha, rank)
                if mode == "spectral":
                    row["spectral"] = linear_spectrum(up, down, alpha / rank, zero=row["status"] == "zero")
                return row
        elif adapter == "LoHa":
            first_a, first_b, second_a, second_b = tensors
            if any(tensor.ndim != 2 for tensor in tensors):
                return _layer_error(prefix, adapter, "仅支持二维 LoHa 因子", tensors, status="unsupported")
            rank = _rank_from_loha(first_a, first_b)
            alpha = _alpha_value(state, prefix, default=rank)
        else:
            dim = _metadata_network_dim(metadata)
            first_factor = factors.get(".lokr_w1")
            if first_factor is None:
                first_factor = factors.get(".lokr_w1_a")
            default_rank = max(1, first_factor.shape[0]) if first_factor is not None and first_factor.ndim >= 1 else 1
            alpha = _alpha_value(state, prefix, default=dim or default_rank)
            rank = dim or (max(1, int(round(alpha))) if f"{prefix}.alpha" in state else default_rank)
            return _lokr_stats(prefix, factors, alpha, rank)
        return _chunked_stats(prefix, adapter, factors, alpha, rank)
    except (FloatingPointError, OverflowError) as exc:
        return _layer_error(prefix, adapter, str(exc), tensors, status="nonfinite")
    except (ValueError, RuntimeError) as exc:
        return _layer_error(prefix, adapter, str(exc), tensors)


def linear_inner(up_a: torch.Tensor, down_a: torch.Tensor, up_b: torch.Tensor, down_b: torch.Tensor) -> float:
    up64, down64 = up_a.double(), down_a.double()
    other_up = up64 if up_b is up_a else up_b.double()
    other_down = down64 if down_b is down_a else down_b.double()
    return (up64.T @ other_up).mul_(down64 @ other_down.T).sum().item()


def _linear_stats(name: str, up: torch.Tensor, down: torch.Tensor, alpha: float, rank: int) -> Row:
    if up.shape[1] != down.shape[0]:
        raise ValueError(f"LoRA rank 不匹配: up={tuple(up.shape)}, down={tuple(down.shape)}")
    scale = alpha / rank
    shape = [up.shape[0], down.shape[1]]
    energy = max(0.0, linear_inner(up, down, up, down) * scale**2)
    abs_sum = maximum = 0.0
    chunk_rows = max(1, min(512, 2**20 // shape[1]))
    for up_chunk in up.split(chunk_rows):
        for down_start in range(0, down.shape[1], chunk_rows):
            down_chunk = down[:, down_start:down_start + chunk_rows]
            values = (up_chunk.double() @ down_chunk.double()).mul_(scale).abs_()
            abs_sum += values.sum(dtype=torch.float64).item()
            maximum = max(maximum, values.max().item())
            del values
    if maximum == 0:
        energy = 0.0
    return _metrics(name, "LoRA", [down, up], alpha, rank, shape, energy, abs_sum / math.prod(shape), maximum)


def _lokr_factor(factors: State, key: str) -> torch.Tensor:
    if key in factors:
        return factors[key]
    left, right = factors[key + "_a"], factors[key + "_b"]
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError(f"{key} 分解因子需要二维矩阵")
    return left.double() @ right.double()


def _lokr_stats(name: str, factors: State, alpha: float, rank: int) -> Row:
    first = _lokr_factor(factors, ".lokr_w1")
    second = _lokr_factor(factors, ".lokr_w2")
    if first.ndim != 2 or second.ndim not in (2, 4):
        raise ValueError(f"LoKr 因子维度错误: {first.shape}, {second.shape}")
    shape = [first.shape[0] * second.shape[0], first.shape[1] * second.shape[1], *second.shape[2:]]
    norm = mean = maximum = abs(alpha / rank)
    for factor in (first, second):
        norm *= torch.linalg.vector_norm(factor, dtype=torch.float64).item()
        absolute = factor.abs()
        mean *= absolute.mean(dtype=torch.float64).item()
        maximum *= absolute.max().item()
    return _metrics(name, "LoKr", factors.values(), alpha, rank, shape, norm**2, mean, maximum)


def delta_tiles(shape: list[int]):
    spatial = math.prod(shape[2:])
    width = max(1, min(shape[1], 512, 262144 // spatial))
    height = max(1, min(512, 262144 // (width * spatial)))
    for start in range(0, shape[0], height):
        for offset in range(0, shape[1], width):
            yield slice(start, min(start + height, shape[0])), slice(offset, min(offset + width, shape[1]))


def _kron_tile(first, second, rows, cols):
    row_ids = torch.arange(rows.start, rows.stop)
    col_ids = torch.arange(cols.start, cols.stop)
    outer = first[(row_ids // second.shape[0])[:, None], col_ids // second.shape[1]].double()
    inner = second[(row_ids % second.shape[0])[:, None], col_ids % second.shape[1]].double()
    if second.ndim == 4:
        outer = outer[:, :, None, None]
    return inner.mul_(outer)


def delta_reader(adapter: str, factors: State, scale: float):
    """Return the output shape and a float64 reader for channel tiles of ΔW."""
    if adapter == "LoKr":
        first = _lokr_factor(factors, ".lokr_w1")
        second = _lokr_factor(factors, ".lokr_w2")
        shape = [first.shape[0] * second.shape[0], first.shape[1] * second.shape[1], *second.shape[2:]]
        return shape, lambda rows, cols: _kron_tile(first, second, rows, cols).mul_(scale)
    if adapter == "LoHa":
        first_left, first_right, second_left, second_right = (factors[key] for key in FACTOR_SUFFIXES[adapter])
        shape = [first_left.shape[0], first_right.shape[1]]
        if shape != [second_left.shape[0], second_right.shape[1]]:
            raise ValueError("LoHa 乘积形状不一致")

        def read_loha(rows, cols):
            first = first_left[rows].double() @ first_right[:, cols].double()
            second = second_left[rows].double() @ second_right[:, cols].double()
            return first.mul_(second).mul_(scale)

        return shape, read_loha
    down, up = (factors[key] for key in FACTOR_SUFFIXES[adapter])
    if up.ndim != down.ndim or up.ndim not in (2, 4):
        raise ValueError(f"暂不支持的 LoRA 张量维度: up={tuple(up.shape)}, down={tuple(down.shape)}")
    shape = [up.shape[0], down.shape[1]]
    if up.ndim == 2:
        return shape, lambda rows, cols: (up[rows].double() @ down[:, cols].double()).mul_(scale)
    shape.extend(size - kernel + 1 for size, kernel in zip(down.shape[2:], up.shape[2:]))
    if min(shape) < 1:
        raise ValueError("LoRA 卷积核尺寸不匹配")

    def read_conv(rows, cols):
        result = torch.nn.functional.conv2d(down[:, cols].double().transpose(0, 1), up[rows].double())
        return result.transpose(0, 1).mul_(scale)

    return shape, read_conv


def _chunked_stats(name: str, adapter: str, factors: State, alpha: float, rank: int) -> Row:
    shape, read_tile = delta_reader(adapter, factors, alpha / rank)
    energy = abs_sum = maximum = 0.0
    for rows, cols in delta_tiles(shape):
        values = read_tile(rows, cols).abs_()
        energy += values.square().sum().item()
        abs_sum += values.sum().item()
        maximum = max(maximum, values.max().item())
    return _metrics(name, adapter, factors.values(), alpha, rank, shape, energy, abs_sum / math.prod(shape), maximum)


def _lora_delta(up: torch.Tensor, down: torch.Tensor, alpha: float, rank: int) -> torch.Tensor:
    scale = alpha / max(rank, 1)
    if down.ndim == up.ndim == 2:
        return (up.float() @ down.float()).mul_(scale)
    if down.ndim == up.ndim == 4:
        result = torch.nn.functional.conv2d(down.float().permute(1, 0, 2, 3), up.float())
        return result.permute(1, 0, 2, 3).mul_(scale)
    raise ValueError(f"暂不支持的 LoRA 张量维度: up={tuple(up.shape)}, down={tuple(down.shape)}")


def _alpha_value(state: State, prefix: str, *, default: int | float) -> float:
    tensor = state.get(f"{prefix}.alpha")
    alpha = float(default) if tensor is None else float(tensor.item())
    if not math.isfinite(alpha):
        raise FloatingPointError("alpha 含 NaN / Inf")
    return alpha


def _rank_from_down(down: torch.Tensor, metadata: Mapping[str, str]) -> int:
    return down.shape[0] if down.ndim else _metadata_network_dim(metadata) or 1


def _rank_from_loha(w1_a: torch.Tensor, w1_b: torch.Tensor) -> int:
    return w1_a.shape[1] if w1_a.ndim == 2 else (w1_b.shape[0] if w1_b.ndim == 2 else 1)


def _metadata_network_dim(metadata: Mapping[str, str]) -> int | None:
    try:
        value = int(float(metadata.get("ss_network_dim") or ""))
    except (TypeError, ValueError, OverflowError):
        return None
    return value if value > 0 else None


def _layer_stats(name: str, adapter_type: str, delta: torch.Tensor, source_tensors: Iterable[torch.Tensor],
                 *, alpha: float, rank: int) -> Row:
    if not torch.isfinite(delta).all().item():
        raise FloatingPointError("ΔW 含 NaN / Inf")
    absolute = delta.float().abs()
    return _metrics(
        name, adapter_type, source_tensors, alpha, rank, list(delta.shape),
        torch.linalg.vector_norm(absolute, dtype=torch.float64).item() ** 2,
        absolute.mean(dtype=torch.float64).item(), absolute.max().item(),
    )


def _metrics(name: str, adapter: str, tensors: Iterable[torch.Tensor], alpha: float, rank: int,
             shape: list[int], energy: float, mean: float, maximum: float) -> Row:
    if not all(map(math.isfinite, (energy, mean, maximum))):
        raise FloatingPointError("ΔW 含 NaN / Inf")
    norm = math.sqrt(max(0.0, energy))
    count = math.prod(shape) if shape else 0
    return {
        "name": name, "adapter_type": adapter, **parse_layer_name(name),
        "status": "valid" if norm else "zero", "error": "", "notes": [],
        "fro_norm": norm, "fro_norm_sq": energy, "rms": norm / math.sqrt(count) if count else 0.0,
        "mean_abs": mean, "max_abs": maximum,
        "param_count": sum(tensor.numel() for tensor in tensors), "delta_param_count": count,
        "shape": shape, "alpha": alpha, "rank": rank,
        "contribution": 0.0, "energy_contribution": 0.0, "style_score": 0.0, "character_score": 0.0,
    }


def _layer_error(name: str, adapter_type: str, error: str, source_tensors: Iterable[torch.Tensor],
                 *, status: str = "invalid_shape") -> Row:
    row = _metrics(name, adapter_type, source_tensors, 0.0, 0, [], 0.0, 0.0, 0.0)
    row.update(status=status, error=error, notes=[f"该层 ΔW 重建失败: {error}"])
    return row


def _finalize_layer_contributions(rows: list[Row]) -> list[Row]:
    total_fro = sum(row["fro_norm"] for row in rows)
    total_energy = sum(row["fro_norm_sq"] for row in rows)
    for row in rows:
        energy = row.pop("fro_norm_sq")
        row["contribution"] = row["fro_norm"] / total_fro if total_fro else 0.0
        row["energy_contribution"] = energy / total_energy if total_energy else 0.0
        row["style_score"] = _candidate_score(row, kind="style")
        row["character_score"] = _candidate_score(row, kind="character")
        row["notes"] = _layer_notes(row)
    return sorted(rows, key=lambda item: item["fro_norm"], reverse=True)


def _candidate_score(row: Mapping[str, Any], *, kind: str) -> float:
    if not row.get("heuristic_supported") or row.get("error"):
        return 0.0
    component, block = row["component"], row["block"]
    if kind == "style":
        weight = STYLE_PRIORITY.get(component, 0.72)
        if 13 <= block <= 18:
            weight *= 1.24
        elif 25 <= block <= 26:
            weight *= 1.20
        elif 9 <= block <= 24:
            weight *= 1.08
        elif block <= 8:
            weight *= 0.84
    else:
        weight = CHARACTER_PRIORITY.get(component, 0.76)
        if block <= 8:
            weight *= 1.24
        elif block <= 18:
            weight *= 1.12
        elif block >= 25:
            weight *= 0.86
    return row["fro_norm"] * weight


def _layer_notes(row: Mapping[str, Any]) -> list[str]:
    notes = list(row.get("notes") or [])
    if row.get("error"):
        return notes or [row["error"]]
    if not row.get("heuristic_supported"):
        return notes
    component, block = row["component"], row["block"]
    if component in {"mlp_layer1", "cross_attn_k_proj", "cross_attn_v_proj", "self_attn_output_proj"}:
        notes.append("风格候选高权重层类型")
    if component in {"self_attn_q_proj", "self_attn_v_proj", "cross_attn_q_proj", "cross_attn_k_proj", "cross_attn_v_proj"}:
        notes.append("角色/结构候选注意力层")
    if 13 <= block <= 18 or 25 <= block <= 26:
        notes.append("中后段重点 block")
    if 0 <= block <= 8:
        notes.append("早期 block，通常更偏结构基础")
    return notes
