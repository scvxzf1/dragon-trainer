"""Pure image-test option validation and request projections."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from library.models.family_registry import ModelFamilySpec


def _validate_sampling_options(family_spec: ModelFamilySpec, sampler: str, flow_shift: float) -> None:
    if sampler not in family_spec.supported_inference_samplers:
        supported = ", ".join(
            "Euler" if value == "euler" else value
            for value in sorted(family_spec.supported_inference_samplers)
        )
        raise ValueError(
            f"{family_spec.display_name} 推理不支持采样器 {sampler!r}；"
            f"当前仅支持 {supported}"
        )
    if family_spec.automatic_flow_shift and not math.isclose(
        flow_shift, family_spec.image_test_flow_shift_default, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError(
            f"{family_spec.display_name} 使用自动 mu shift；请勿设置 Anima Flow Shift"
        )


def _normalize_attention_mode(family_spec: ModelFamilySpec, attn_mode: str, runtime_dtype: str) -> str:
    if attn_mode not in family_spec.supported_attention_modes:
        raise ValueError(
            f"{family_spec.display_name} 注意力后端不支持 {attn_mode!r}"
        )
    if family_spec.sdpa_aliases_to_torch and attn_mode == "sdpa":
        attn_mode = "torch"
    if (
        attn_mode == "flash"
        and family_spec.flash_runtime_dtypes is not None
        and runtime_dtype not in family_spec.flash_runtime_dtypes
    ):
        dtype_order = ("fp16", "bf16")
        supported_dtypes = " 或 ".join(
            [value for value in dtype_order if value in family_spec.flash_runtime_dtypes]
            + sorted(family_spec.flash_runtime_dtypes - set(dtype_order))
        )
        raise ValueError(
            f"{family_spec.display_name} FlashAttention 仅支持 "
            f"{supported_dtypes} 推理精度"
        )
    return attn_mode


def _parse_image_test_references(payload: dict[str, Any]) -> list[str]:
    reference = payload.get("reference_image")
    if reference is not None and not isinstance(reference, str):
        raise ValueError("reference_image 须为参考图路径字符串")
    reference = (reference or "").strip()
    references = payload.get("reference_images", [])
    if reference and references:
        raise ValueError("reference_image 与 reference_images 不能同时设置")
    if not isinstance(references, list) or any(
        not isinstance(path, str) or not path.strip() for path in references
    ):
        raise ValueError("reference_images 须为参考图路径列表，且每项为非空字符串")
    return [reference] if reference else references


def _normalize_image_test_gpu_selection(
    value: Any,
    *,
    available_gpus: list[dict[str, Any]] | None = None,
) -> tuple[str | None, int | None, str]:
    raw = "" if value is None else str(value).strip().lower()
    if not raw or raw in {"auto", "default"}:
        return None, None, "自动"
    try:
        index = int(raw)
    except ValueError as exc:
        raise ValueError("GPU 选择不合法") from exc
    if index < 0:
        raise ValueError("GPU 选择不合法")
    matched = None
    if available_gpus is not None:
        matched = next(
            (
                item
                for item in available_gpus
                if int(item.get("index", -1)) == index
            ),
            None,
        )
        if matched is None:
            raise ValueError(f"当前未检测到 GPU {index}")
    label = str((matched or {}).get("label") or f"GPU {index}")
    return "cuda", index, label


def _normalize_image_test_weight_value(value: str) -> str:
    clean = str(value or "").strip().strip('"').strip("'").strip()
    if clean.startswith("file://"):
        parsed = urlparse(clean)
        clean = unquote(parsed.path or "")
        if clean.startswith("/") and len(clean) >= 4 and clean[2] == ":":
            clean = clean[1:]
    else:
        clean = unquote(clean)
    return clean.replace("\\", "/").strip()


def _is_image_test_weight_file_name_only(path: Path) -> bool:
    return not path.is_absolute() and len(path.parts) == 1


def _request_summary(request: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt": request["prompt"],
        "negative_prompt": request["negative_prompt"],
        "width": request["width"],
        "height": request["height"],
        "infer_steps": request["infer_steps"],
        "guidance_scale": request["guidance_scale"],
        "flow_shift": request["flow_shift"],
        "sampler": request["sampler"],
        "attn_mode": request["attn_mode"],
        "model_family": request["model_family"],
        "runtime_dtype": request["runtime_dtype"],
        "text_encoder_dtype": request["text_encoder_dtype"],
        "device": request["device"],
        "gpu_index": request["gpu_index"],
        "gpu_label": request["gpu_label"],
        "seed": request["seed"],
        "weight_path": request["weight_path"],
        "lora_multiplier": request["lora_multiplier"],
        "anima_selective_lora": request["anima_selective_lora"],
        "anima_selective_preset": request["anima_selective_preset"],
        "anima_selective_strength": request["anima_selective_strength"],
        "anima_selective_blocks": request["anima_selective_blocks"],
        "anima_selective_block_count": len(request["anima_selective_blocks"]),
        "anima_selective_block_strengths": {
            block: request["anima_selective_block_strengths"].get(block, 0.0)
            for block in request["anima_selective_blocks"]
        },
        **{
            key: request[key]
            for key in ("qwen_image_2_1_task", "reference_images", "moss_te_quantization")
            if key in request
        },
    }


def _normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _build_selective_lora_argv(request: dict[str, Any]) -> list[str]:
    if not request.get("anima_selective_lora"):
        return []
    argv = [
        "--anima_selective_lora",
        "--anima_selective_preset",
        str(request["anima_selective_preset"]),
    ]
    if float(request.get("anima_selective_strength", 1.0) or 1.0) != 1.0:
        argv.extend([
            "--anima_selective_strength",
            str(request["anima_selective_strength"]),
        ])
    argv.append("--anima_selective_block_strengths")
    argv.extend(
        f"{block}={request['anima_selective_block_strengths'].get(block, 0.0):.2f}"
        for block in request.get("anima_selective_block_strengths", {})
    )
    return argv


def _normalize_choice(value: Any, allowed: set[str], label: str) -> str:
    normalized = str(value or "").strip().lower()
    if normalized not in allowed:
        raise ValueError(f"{label} 不支持: {value}")
    return normalized


def _normalize_positive_int(value: Any, *, default: int, label: str) -> int:
    raw = "" if value is None else str(value).strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ValueError(f"{label} 必须是整数") from exc
    if parsed <= 0:
        raise ValueError(f"{label} 必须大于 0")
    return parsed


def _normalize_optional_int(value: Any) -> int | None:
    raw = "" if value is None else str(value).strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError("随机种子必须是整数") from exc


def _normalize_float(value: Any, *, default: float, label: str) -> float:
    raw = "" if value is None else str(value).strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{label} 必须是数字") from exc
