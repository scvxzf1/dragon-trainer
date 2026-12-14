"""Build inert CLI and TOML suggestions from a selection of main blocks."""

from __future__ import annotations

import math
from typing import Any, Mapping

from library.inference.selective_lora import (
    ANIMA_SELECTIVE_STRENGTH_MAX,
    ANIMA_SELECTIVE_STRENGTH_MIN,
    blocks_for_anima_depth,
)
from library.models.family_registry import MODEL_FAMILY_REGISTRY


def _number(value: Any, key: str) -> float:
    if type(value) not in (float, int):
        raise ValueError(f"{key} 必须为有限数值")
    try:
        if math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"{key} 必须为有限数值")


def _selective(depth: int, selected: list[int], strength: float) -> dict[str, Any]:
    names = blocks_for_anima_depth(depth)
    blocks = [names[index] for index in selected]
    snippet = (
        "--anima_selective_lora --anima_selective_preset custom "
        f"--anima_selective_blocks {' '.join(blocks)} --anima_selective_strength {strength}"
    )
    explicit = " ".join(f"{name}={int(strength > 0)}" for name in blocks)
    return {
        "supported": True, "blocks": blocks, "strength": strength, "preset_name": "custom",
        "scaling_note": "apply_anima_selective_lora 对选中层的因子逐张量缩放，双因子 LoRA 的实际输出倍率约为 "
                        "strength²，并非严格线性倍率。",
        "cli_snippet": snippet,
        "cli_note": "当前推理入口优先使用预设强度，请用 explicit_cli_snippet 显式指定逐块强度以确保选层生效。",
        "explicit_cli_snippet": f"{snippet} --anima_selective_block_strengths {explicit}",
    }


def _training_override(container: str, selected: list[int], dim: int, learning_rate: float) -> dict[str, Any]:
    patterns = [rf"{container}\.{index}\..*" for index in selected]
    dims = ",".join(f"{pattern}={dim}" for pattern in patterns)
    rates = ",".join(f"{pattern}={learning_rate}" for pattern in patterns)
    return {
        "supported": True, "network_reg_dims": dims, "network_reg_lrs": rates,
        "toml_snippet": f"network_reg_dims = '{dims}'\nnetwork_reg_lrs = '{rates}'",
        "notes": ["仅覆盖选中主干块的 rank 与学习率，未选中层仍沿用原配置。",
                  "合并到已有规则前请检查顺序，训练使用首个完整匹配的正则。草稿不会写入配置或启动任务。"],
    }


def generate_analysis_draft(request: Mapping[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
    """Accept a JSON object or service keyword arguments without touching runtime state."""
    data = {**(request or {}), **fields}
    family = data.get("model_family")
    if not isinstance(family, str) or not family.strip():
        raise ValueError("model_family 必须为非空字符串")
    family = family.strip().lower()
    blocks = data.get("selected_blocks")
    if not isinstance(blocks, list) or not blocks or any(type(index) is not int or index < 0 for index in blocks):
        raise ValueError("selected_blocks 必须为非空的非负整数数组")
    selected = sorted(set(blocks))
    depth = data.get("num_blocks")
    if depth is not None and (type(depth) is not int or depth <= 0):
        raise ValueError("num_blocks 必须为正整数或 null")
    spec = MODEL_FAMILY_REGISTRY.get(family)
    if spec:
        maximum = max(spec.topology.known_num_blocks)
        if depth is not None and depth > maximum:
            raise ValueError(f"{family} 的 num_blocks 不能超过 {maximum}")
        depth = depth or (spec.topology.default_num_blocks if selected[-1] < spec.topology.default_num_blocks else maximum)
    if depth is not None and selected[-1] >= depth:
        raise ValueError("selected_blocks 超出模型深度")
    branches = data.get("branches", ["main"])
    if not isinstance(branches, list) or not all(isinstance(branch, str) for branch in branches):
        raise ValueError("branches 必须为字符串数组")
    strength = _number(data.get("strength", 1.0), "strength")
    if not ANIMA_SELECTIVE_STRENGTH_MIN <= strength <= ANIMA_SELECTIVE_STRENGTH_MAX:
        raise ValueError("strength 必须在 0 到 2 之间")
    dim = data.get("target_dim", 16)
    if type(dim) is not int or dim <= 0:
        raise ValueError("target_dim 必须为正整数")
    learning_rate = _number(data.get("target_lr", 1e-4), "target_lr")
    if learning_rate <= 0:
        raise ValueError("target_lr 必须为正数")
    if branches and "main" not in branches:
        reason = "仅支持生成主干块草稿，请选择 main 分支。"
        selective = {"supported": False, "reason": reason}
        override = {"supported": False, "notes": [reason]}
    else:
        if spec and spec.supports_anima_selective_lora:
            selective = _selective(depth, selected, strength)
        else:
            selective = {"supported": False, "reason": "选择性 LoRA 推理仅支持 Anima 模型族。"}
        override = (_training_override(spec.topology.block_container, selected, dim, learning_rate) if spec else
                    {"supported": False, "notes": ["模型族未注册，无法确定训练模块前缀。"]})
    return {"ok": True, "model_family": family, "num_blocks": depth, "selected_blocks": selected,
            "selective_lora": selective, "training_override": override}
