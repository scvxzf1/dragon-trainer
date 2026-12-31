"""Five-family VRAM budget planner & legality-filtered configuration recommender.

Pure-Python estimation calibrated against GA102 measurements across all five
registered model families (`anima`, `krea2_raw`, `z_image`, `qwen_image_2_1`,
`moss_image`), filtered strictly through :func:`check_training_compat` and
quantization training contracts so no illegal combination can be recommended.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from library.models.capability_specs import VramPlannerCapabilitySpec
from library.models.family_registry import (
    ModelFamilySpec,
    get_model_family_spec,
    normalize_registered_family,
)
from library.quantization.qtip_format import QTIP_RUNTIME_FAMILIES
from library.quantization.training import (
    mixed_nf4_training_errors,
    qtip_training_errors,
)
from library.training.compat_matrix import (
    NATIVE_BF16_TENSOR_CORE_MIN_MAJOR,
    check_training_compat,
)

_QUANT_PROFILES: dict[str, dict[str, Any]] = {
    "bf16": {"weight_mult": 1.00, "extra_gib": 0.0, "base_speed": 1.00, "prequant": False},
    "w8a8_jetfire": {"weight_mult": 0.52, "extra_gib": 0.35, "base_speed": 1.00, "prequant": False},
    "mixed_nf4": {"weight_mult": 0.56, "extra_gib": 0.25, "base_speed": 0.88, "prequant": True},
    "nf4": {"weight_mult": 0.33, "extra_gib": 0.35, "base_speed": 0.72, "prequant": False},
    "qtip_4bit": {"weight_mult": 0.31, "extra_gib": 0.45, "base_speed": 0.84, "prequant": True},
    "qtip_3bit": {"weight_mult": 0.25, "extra_gib": 0.45, "base_speed": 0.80, "prequant": True},
    "qtip_2bit": {"weight_mult": 0.19, "extra_gib": 0.45, "base_speed": 0.76, "prequant": True},
}


def parse_sm_capability(sm: tuple[int, int] | list[int] | str | None) -> tuple[int, int]:
    """Parse GPU SM capability such as ``(8, 6)``, ``'8.6'``, ``'sm86'``, or ``'86'``."""
    if sm is None:
        return (8, 6)
    if isinstance(sm, (tuple, list)):
        if len(sm) != 2 or any(isinstance(v, bool) for v in sm):
            raise ValueError(f"invalid SM capability tuple: {sm!r}")
        major, minor = int(sm[0]), int(sm[1])
    elif isinstance(sm, str):
        text = sm.strip().lower().removeprefix("sm_").removeprefix("sm")
        if "." in text:
            parts = text.split(".")
            if len(parts) != 2 or not all(p.isdigit() for p in parts):
                raise ValueError(f"invalid SM capability string: {sm!r}")
            major, minor = int(parts[0]), int(parts[1])
        elif re.fullmatch(r"\d{2,3}", text):
            major, minor = int(text[:-1]), int(text[-1])
        else:
            raise ValueError(f"invalid SM capability string: {sm!r}")
    else:
        raise ValueError(f"unsupported SM capability value: {sm!r}")
    if major < 3 or minor < 0 or minor > 9:
        raise ValueError(f"out-of-range SM capability: {(major, minor)!r}")
    return (major, minor)


def detect_local_gpu_budget(device_index: int = 0) -> dict[str, Any] | None:
    """Safely inspect local CUDA device memory and SM capability when available."""
    import torch

    if not torch.cuda.is_available():
        return None
    count = torch.cuda.device_count()
    if device_index < 0 or device_index >= count:
        return None
    try:
        props = torch.cuda.get_device_properties(device_index)
    except Exception as exc:
        raise RuntimeError(
            f"Unable to probe CUDA device {device_index} for VRAM/SM capability"
        ) from exc
    return {
        "device_index": device_index,
        "name": str(props.name),
        "vram_gib": round(float(props.total_memory) / float(1024**3), 2),
        "sm": (int(props.major), int(props.minor)),
    }


def resolve_family_block_count(canonical_family: str, num_blocks: int | None) -> int:
    """Return structural block count and max swappable range for a registered family."""
    spec = get_model_family_spec(canonical_family)
    count = spec.topology.default_num_blocks if num_blocks is None else int(num_blocks)
    if count < 2:
        raise ValueError(f"num_blocks must be >= 2 for {canonical_family}; got {count}")
    if spec.topology.known_num_blocks and count not in spec.topology.known_num_blocks:
        raise ValueError(
            f"num_blocks={count} is not valid for {canonical_family} "
            f"(expected one of {sorted(spec.topology.known_num_blocks)})"
        )
    return count


def _estimate_candidate_metrics(
    *,
    mem: VramPlannerCapabilitySpec,
    quant_mode: str,
    num_blocks: int,
    blocks_to_swap: int,
    gradient_checkpointing: bool,
    eager_fusion: bool,
    resolution: int,
    batch_size: int,
    lora_rank: int,
    task: str | None,
) -> tuple[float, float, dict[str, float]]:
    qprof = _QUANT_PROFILES[quant_mode]
    per_block = mem.per_block_bf16_gib * qprof["weight_mult"]
    resident_blocks = num_blocks - blocks_to_swap + (1 if blocks_to_swap > 0 else 0)
    resident_weights_gib = mem.non_block_bf16_gib + resident_blocks * per_block + qprof["extra_gib"]

    res_scale = (float(resolution) / 1024.0) ** 2
    act_base = mem.act_base_ckpt_on_gib
    if task == "edit":
        act_base += mem.edit_act_overhead_gib
    if not gradient_checkpointing:
        act_base += mem.act_extra_ckpt_off_gib
    lora_extra = max(0.0, (int(lora_rank) - 16) * 0.008)
    activations_gib = act_base * res_scale * float(batch_size) + lora_extra
    peak_gib = resident_weights_gib + activations_gib

    speed = qprof["base_speed"]
    if quant_mode == "w8a8_jetfire":
        speed *= mem.jetfire_speedup
    if eager_fusion:
        speed *= mem.eager_fusion_speedup
    if not gradient_checkpointing:
        speed *= 1.18
    speed /= 1.0 + mem.swap_step_penalty * float(blocks_to_swap)

    breakdown = {
        "resident_weights_gib": round(resident_weights_gib, 2),
        "activations_and_state_gib": round(activations_gib, 2),
        "per_block_resident_gib": round(per_block, 3),
        "resident_blocks": int(resident_blocks),
    }
    return round(peak_gib, 2), round(speed, 3), breakdown


def _minimum_fitting_swap(
    *,
    usable_vram_gib: float,
    max_swap: int,
    mem: VramPlannerCapabilitySpec,
    quant_mode: str,
    num_blocks: int,
    gradient_checkpointing: bool,
    eager_fusion: bool,
    resolution: int,
    batch_size: int,
    lora_rank: int,
    task: str | None,
) -> int:
    for swap in range(0, max_swap + 1):
        peak, _, _ = _estimate_candidate_metrics(
            mem=mem,
            quant_mode=quant_mode,
            num_blocks=num_blocks,
            blocks_to_swap=swap,
            gradient_checkpointing=gradient_checkpointing,
            eager_fusion=eager_fusion,
            resolution=resolution,
            batch_size=batch_size,
            lora_rank=lora_rank,
            task=task,
        )
        if peak <= usable_vram_gib:
            return swap
    return max_swap


def _fusion_patch(mem: VramPlannerCapabilitySpec, *, enable: bool, quant_mode: str) -> dict[str, Any]:
    active = enable and quant_mode in {"bf16", "w8a8_jetfire"}
    if mem.planner_forces_eager_fusion_off:
        return {"moss_triton_fusion": "all" if active else "off", "dit_triton_fusion": "off"}
    return {"dit_triton_fusion": "auto" if active else "off"}


def _make_candidate_template(
    *,
    spec: ModelFamilySpec,
    mem: VramPlannerCapabilitySpec,
    supports_bf16: bool,
    attn_mode: str,
    base_mixed: str,
    usable_vram_gib: float,
    num_blocks: int,
    resolution: int,
    batch_size: int,
    lora_rank: int,
    task: str | None,
    profile_id: str,
    label: str,
    quant_mode: str,
    gradient_checkpointing: bool,
    eager_fusion: bool,
    prequantized_format: str | None,
    extra_patch: dict[str, Any],
    notes: list[str],
) -> dict[str, Any]:
    swap = _minimum_fitting_swap(
        max_swap=spec.topology.swap_limit_for(num_blocks),
        usable_vram_gib=usable_vram_gib,
        mem=mem,
        quant_mode=quant_mode,
        num_blocks=num_blocks,
        gradient_checkpointing=gradient_checkpointing,
        eager_fusion=eager_fusion,
        resolution=resolution,
        batch_size=batch_size,
        lora_rank=lora_rank,
        task=task,
    )
    peak_gib, speed, breakdown = _estimate_candidate_metrics(
        mem=mem,
        quant_mode=quant_mode,
        num_blocks=num_blocks,
        blocks_to_swap=swap,
        gradient_checkpointing=gradient_checkpointing,
        eager_fusion=eager_fusion,
        resolution=resolution,
        batch_size=batch_size,
        lora_rank=lora_rank,
        task=task,
    )
    adaptive = mem.supports_non_bf16_adaptive_fp16_fp32 and not supports_bf16
    patch: dict[str, Any] = {
        "model_family": spec.name,
        "mixed_precision": base_mixed,
        "base_compute": "w8a8_jetfire" if quant_mode == "w8a8_jetfire" else (
            "nf4" if quant_mode == "nf4" else "bf16"
        ),
        "attn_mode": attn_mode,
        "torch_compile": False,
        "gradient_checkpointing": gradient_checkpointing,
        "selective_checkpoint": "off",
        "blocks_to_swap": swap,
        "block_swap_transfer_dtype": "bf16",
        "adaptive_precision": "fp16_fp32" if adaptive else "off",
    }
    if adaptive:
        patch["max_data_loader_n_workers"] = 0
        patch["block_swap_restore_mode"] = "foreach"
    if spec.training_task_key is not None and task is not None:
        patch[spec.training_task_key] = task
    patch.update(_fusion_patch(mem, enable=eager_fusion, quant_mode=quant_mode))
    patch.update(extra_patch)
    return {
        "id": profile_id,
        "label": label,
        "quant_mode": quant_mode,
        "prequantized_format": prequantized_format,
        "fits_vram": peak_gib <= usable_vram_gib,
        "estimated_peak_vram_gib": peak_gib,
        "headroom_gib": round(usable_vram_gib - peak_gib, 2),
        "estimated_relative_speed": speed,
        "breakdown": breakdown,
        "config_patch": patch,
        "notes": notes,
    }


def _build_prequantized_templates(
    *,
    spec: ModelFamilySpec,
    include_experimental: bool,
    common: dict[str, Any],
) -> list[dict[str, Any]]:
    specs: list[tuple[str, str, str, str, str]] = []
    if spec.topology.mixed_nf4_mlp_spec is not None:
        specs.append((
            "prequant_mixed_nf4",
            "预量化 Mixed-NF4（main-mlp-nf4-v1）",
            "mixed_nf4",
            "main-mlp-nf4-v1",
            "需先通过 convert-mixed-nf4 生成 MLP NF4 权重文件。",
        ))
    if spec.name in QTIP_RUNTIME_FAMILIES:
        specs.extend([
            (
                "prequant_qtip_4bit",
                "预量化 QTIP 1MAD 4-bit",
                "qtip_4bit",
                "qtip_1mad_v1_4bit",
                "需先通过 convert-qtip 生成 4-bit QTIP 权重；支持异步 pin 块搬运。",
            ),
            (
                "prequant_qtip_3bit",
                "预量化 QTIP 1MAD 3-bit",
                "qtip_3bit",
                "qtip_1mad_v1_3bit",
                "3-bit 极限压显存档位，需先通过 convert-qtip 转换底模。",
            ),
        ])
        if include_experimental:
            specs.append((
                "prequant_qtip_2bit",
                "预量化 QTIP 1MAD 2-bit（实验）",
                "qtip_2bit",
                "qtip_1mad_v1_2bit",
                "2-bit 实验探针，建议配合 Hessian 敏感度加权使用。",
            ))
    return [
        _make_candidate_template(
            **common,
            profile_id=pid,
            label=label,
            quant_mode=qmode,
            gradient_checkpointing=True,
            eager_fusion=False,
            prequantized_format=fmt,
            extra_patch={},
            notes=[note],
        )
        for pid, label, qmode, fmt, note in specs
    ]


def _build_runtime_quant_templates(
    *,
    mem: VramPlannerCapabilitySpec,
    supports_bf16: bool,
    supports_jetfire: bool,
    include_experimental: bool,
    prefer_eager: bool,
    common: dict[str, Any],
) -> list[dict[str, Any]]:
    templates: list[dict[str, Any]] = []
    if supports_jetfire:
        jetfire_patch: dict[str, Any] = {
            "jetfire_fused_nonlinear": not (mem.jetfire_prefers_unfused_nonlinear_on_eager and prefer_eager),
        }
        note = "8-bit 分块 INT8 动态量化，大幅降权重量并保持 BF16 精度域。"
        if not supports_bf16:
            jetfire_patch["jetfire_mode"] = "bidirectional_int8"
            note = "SM75 使用双向分块 INT8 和 FP16 混合精度。"
        templates.append(_make_candidate_template(
            **common,
            profile_id="w8a8_jetfire_eager",
            label="W8A8 Jetfire + DiT Triton 融合" if prefer_eager else "W8A8 Jetfire",
            quant_mode="w8a8_jetfire",
            gradient_checkpointing=True,
            eager_fusion=prefer_eager,
            prequantized_format=None,
            extra_patch=jetfire_patch,
            notes=[note],
        ))
    if supports_bf16 and mem.supports_runtime_nf4:
        templates.append(_make_candidate_template(
            **common,
            profile_id="krea2_runtime_nf4",
            label="Krea-2 运行时 NF4",
            quant_mode="nf4",
            gradient_checkpointing=True,
            eager_fusion=False,
            prequantized_format=None,
            extra_patch={"mixed_precision": "bf16"},
            notes=["无需预量化产物，显著压缩 Krea-2 13B 驻留显存。"],
        ))
    elif not supports_bf16 and include_experimental and mem.supports_sm7x_nf4_dir1:
        templates.append(_make_candidate_template(
            **common,
            profile_id="krea2_sm7x_nf4_dir1",
            label="Krea-2 pre-Ampere NF4 (nf4_dir1 + attn_fp16)",
            quant_mode="nf4",
            gradient_checkpointing=True,
            eager_fusion=False,
            prequantized_format=None,
            extra_patch={"mixed_precision": "bf16", "attn_mode": "torch", "nf4_dir1": True, "krea2_attn_fp16": True},
            notes=["V100/Turing 实验开关：保持外层 BF16，内层启用 FP16 Tensor Core。"],
        ))
    return templates


def _build_candidate_templates(
    *,
    spec: ModelFamilySpec,
    mem: VramPlannerCapabilitySpec,
    supports_bf16: bool,
    supports_jetfire: bool,
    usable_vram_gib: float,
    num_blocks: int,
    resolution: int,
    batch_size: int,
    lora_rank: int,
    task: str | None,
    include_prequantized: bool,
    include_experimental: bool,
    prefer_eager: bool,
) -> list[dict[str, Any]]:
    attn_mode = mem.default_attn_mode if supports_bf16 else "torch"
    base_mixed = "bf16" if supports_bf16 else "fp16"
    common = {
        "spec": spec,
        "mem": mem,
        "supports_bf16": supports_bf16,
        "attn_mode": attn_mode,
        "base_mixed": base_mixed,
        "usable_vram_gib": usable_vram_gib,
        "num_blocks": num_blocks,
        "resolution": resolution,
        "batch_size": batch_size,
        "lora_rank": lora_rank,
        "task": task,
    }
    templates: list[dict[str, Any]] = []

    no_ckpt_peak, _, _ = _estimate_candidate_metrics(
        mem=mem,
        quant_mode="bf16",
        num_blocks=num_blocks,
        blocks_to_swap=0,
        gradient_checkpointing=False,
        eager_fusion=prefer_eager,
        resolution=resolution,
        batch_size=batch_size,
        lora_rank=lora_rank,
        task=task,
    )
    if no_ckpt_peak <= usable_vram_gib:
        templates.append(_make_candidate_template(
            **common,
            profile_id=f"{base_mixed}_eager_no_ckpt",
            label=f"{base_mixed.upper()} Eager（无重计算）",
            quant_mode="bf16",
            gradient_checkpointing=False,
            eager_fusion=prefer_eager,
            prequantized_format=None,
            extra_patch={},
            notes=["无激活重计算，适合显存宽裕时追求最快吞吐。"],
        ))
    templates.append(_make_candidate_template(
        **common,
        profile_id=f"{base_mixed}_eager_balanced",
        label=f"{base_mixed.upper()} Eager（标准）",
        quant_mode="bf16",
        gradient_checkpointing=True,
        eager_fusion=prefer_eager,
        prequantized_format=None,
        extra_patch={},
        notes=["原生全权重量精度，兼容全部适配器与常规微调。"],
    ))
    templates.extend(_build_runtime_quant_templates(
        mem=mem,
        supports_bf16=supports_bf16,
        supports_jetfire=supports_jetfire,
        include_experimental=include_experimental,
        prefer_eager=prefer_eager,
        common=common,
    ))
    if include_prequantized and supports_bf16:
        templates.extend(_build_prequantized_templates(
            spec=spec, include_experimental=include_experimental, common=common,
        ))
    return templates


def _validate_candidate_legality(
    candidate: dict[str, Any],
    *,
    spec: ModelFamilySpec,
    sm_tuple: tuple[int, int],
    unverified_policy: str,
    base_config: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    merged = dict(base_config or {})
    merged.update(candidate["config_patch"])
    merged.setdefault("use_vae_cache", True)
    merged.setdefault("use_text_cache", True)
    if (
        spec.training_task_key is not None
        and "edit" in spec.supported_tasks
        and str(merged.get(spec.training_task_key, "t2i") or "t2i").strip().lower() == "edit"
        and not merged.get("dataset_config")
        and not merged.get("datasets")
    ):
        merged["dataset_config"] = "<vram-planner-edit-placeholder>"
    compat = check_training_compat(
        merged,
        world_size=1,
        unverified_policy=unverified_policy,
        cuda_available=True,
        device_capability=sm_tuple,
        selected_device_capabilities=(sm_tuple,),
    )
    if not compat.ok:
        return None, "; ".join(issue.message for issue in compat.errors)

    # Apply compat mutations cleanly so returned patch matches normalized config.
    for mutation in compat.mutations:
        candidate["config_patch"][mutation.key] = mutation.value

    prequant = candidate["prequantized_format"]
    if prequant == "main-mlp-nf4-v1":
        errors = mixed_nf4_training_errors(spec.name, merged, allow_compile=False)
        if errors:
            return None, "; ".join(errors)
    elif prequant and prequant.startswith("qtip_1mad_v1"):
        errors = qtip_training_errors(spec.name, merged)
        if errors:
            return None, "; ".join(errors)

    candidate["compat"] = {
        "ok": True,
        "warnings": [issue.code for issue in compat.warnings],
        "relaxed": sorted(set(compat.relaxed)),
    }
    return candidate, None


def _select_diverse_top_k(legal: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    # Primary sort: fits_vram first, non-swap preference, fastest relative speed, lowest peak VRAM.
    ranked = sorted(
        legal,
        key=lambda item: (
            not item["fits_vram"],
            item["config_patch"]["blocks_to_swap"] > 0,
            -item["estimated_relative_speed"],
            item["estimated_peak_vram_gib"],
        ),
    )
    # Assign semantic tiers and preserve diversity across runtime vs prequantized when possible.
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    runtime_items = [item for item in ranked if item["prequantized_format"] is None]
    prequant_items = [item for item in ranked if item["prequantized_format"] is not None]

    for pool in (runtime_items, prequant_items, ranked):
        for item in pool:
            if len(selected) >= top_k:
                break
            if item["id"] not in seen_ids:
                selected.append(item)
                seen_ids.add(item["id"])
        if len(selected) >= top_k:
            break

    selected = sorted(
        selected,
        key=lambda item: (
            not item["fits_vram"],
            item["config_patch"]["blocks_to_swap"] > 0,
            -item["estimated_relative_speed"],
            item["estimated_peak_vram_gib"],
        ),
    )
    for idx, item in enumerate(selected):
        if not item["fits_vram"]:
            item["tier"] = "best_effort_exceeds_budget"
        elif idx == 0:
            item["tier"] = "recommended_fastest"
        elif item["prequantized_format"] is not None:
            item["tier"] = "low_vram_prequantized"
        else:
            item["tier"] = "balanced"
    return selected[:top_k]


def _validate_planner_request(
    *,
    model_family: str,
    vram_gib: float,
    sm: tuple[int, int] | list[int] | str | None,
    resolution: int,
    batch_size: int,
    lora_rank: int,
    task: str | None,
    num_blocks: int | None,
    top_k: int,
) -> tuple[ModelFamilySpec, VramPlannerCapabilitySpec, float, tuple[int, int], int, str | None]:
    canonical_family = normalize_registered_family(
        model_family, source="vram_planner model_family", allow_aliases=True
    )
    spec = get_model_family_spec(canonical_family)
    if spec.vram_planner is None:
        raise ValueError(f"no VRAM budget model registered for {canonical_family!r}")
    if isinstance(vram_gib, bool) or not math.isfinite(float(vram_gib)) or float(vram_gib) <= 0:
        raise ValueError(f"vram_gib must be a positive finite number; got {vram_gib!r}")
    if isinstance(resolution, bool) or int(resolution) < 256:
        raise ValueError(f"resolution must be >= 256; got {resolution!r}")
    if isinstance(batch_size, bool) or int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1; got {batch_size!r}")
    if isinstance(lora_rank, bool) or int(lora_rank) < 1:
        raise ValueError(f"lora_rank must be >= 1; got {lora_rank!r}")
    if isinstance(top_k, bool) or int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1; got {top_k!r}")

    sm_tuple = parse_sm_capability(sm)
    block_count = resolve_family_block_count(canonical_family, num_blocks)
    normalized_task = str(task).strip().lower() if task is not None else None
    if spec.training_task_key is not None:
        normalized_task = normalized_task or "t2i"
        if normalized_task not in spec.supported_tasks:
            raise ValueError(
                f"invalid task {normalized_task!r} for {canonical_family}; expected {sorted(spec.supported_tasks)}"
            )
    elif normalized_task is not None and normalized_task not in spec.supported_tasks:
        raise ValueError(f"task={normalized_task!r} is not supported for {canonical_family}")
    return spec, spec.vram_planner, float(vram_gib), sm_tuple, block_count, normalized_task


def plan_vram_profiles(
    *,
    model_family: str,
    vram_gib: float,
    sm: tuple[int, int] | list[int] | str | None = (8, 6),
    resolution: int = 1024,
    batch_size: int = 1,
    lora_rank: int = 16,
    task: str | None = None,
    num_blocks: int | None = None,
    safety_margin_ratio: float = 0.10,
    min_reserve_gib: float = 1.0,
    include_prequantized: bool = True,
    include_experimental: bool = False,
    prefer_eager: bool = True,
    top_k: int = 3,
    unverified_policy: str = "warn",
    base_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Recommend legality-checked Top-K VRAM profiles across all five model families."""
    spec, mem, vram_val, sm_tuple, block_count, normalized_task = _validate_planner_request(
        model_family=model_family,
        vram_gib=vram_gib,
        sm=sm,
        resolution=resolution,
        batch_size=batch_size,
        lora_rank=lora_rank,
        task=task,
        num_blocks=num_blocks,
        top_k=top_k,
    )
    supports_bf16 = sm_tuple >= (NATIVE_BF16_TENSOR_CORE_MIN_MAJOR, 0)
    # FP16/FP32 islands require a BF16 base. Only native FP16 can pair with Jetfire on SM75.
    supports_sm75_fp16 = (
        sm_tuple == (7, 5)
        and spec.adaptive_runtime.supports_native_fp16
        and "fp16" in spec.quantization.mixed_precisions
    )
    supports_jetfire = (supports_bf16 or supports_sm75_fp16) and "w8a8_jetfire" in spec.quantization.runtime_base_compute
    reserve_gib = max(vram_val * float(safety_margin_ratio), float(min_reserve_gib))
    usable_vram_gib = max(0.5, round(vram_val - reserve_gib, 2))

    templates = _build_candidate_templates(
        spec=spec,
        mem=mem,
        supports_bf16=supports_bf16,
        supports_jetfire=supports_jetfire,
        usable_vram_gib=usable_vram_gib,
        num_blocks=block_count,
        resolution=int(resolution),
        batch_size=int(batch_size),
        lora_rank=int(lora_rank),
        task=normalized_task,
        include_prequantized=bool(include_prequantized),
        include_experimental=bool(include_experimental),
        prefer_eager=bool(prefer_eager),
    )

    legal: list[dict[str, Any]] = []
    rejected_reasons: list[dict[str, str]] = []
    for candidate in templates:
        valid, reason = _validate_candidate_legality(
            candidate,
            spec=spec,
            sm_tuple=sm_tuple,
            unverified_policy=unverified_policy,
            base_config=base_config,
        )
        if valid is not None:
            legal.append(valid)
        else:
            rejected_reasons.append({"id": candidate["id"], "reason": reason or "rejected"})

    recommendations = _select_diverse_top_k(legal, int(top_k))
    return {
        "model_family": spec.name,
        "display_name": spec.display_name,
        "num_blocks": block_count,
        "max_swappable_blocks": spec.topology.swap_limit_for(block_count),
        "hardware": {
            "vram_gib": round(vram_val, 2),
            "usable_vram_gib": usable_vram_gib,
            "reserve_gib": round(reserve_gib, 2),
            "sm": list(sm_tuple),
            "supports_bf16": supports_bf16,
        },
        "workload": {
            "resolution": int(resolution),
            "batch_size": int(batch_size),
            "lora_rank": int(lora_rank),
            "task": normalized_task,
        },
        "recommendations": recommendations,
        "rejected_count": len(rejected_reasons),
        "rejected": rejected_reasons,
    }
