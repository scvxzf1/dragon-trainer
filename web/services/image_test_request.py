"""Normalize WebUI image-test requests and validate family-specific options.

Resolve the service's bindings at call time so existing monkeypatches on
image_test_service still apply, including calls between the extracted helpers.
"""

from __future__ import annotations

from typing import Any

from aiohttp import web

from library.models.family_registry import ModelFamilySpec


def _normalize_image_test_request(  # guard-ok: Preserve the original validation order and error messages during extraction.
    payload: dict[str, Any],
    *,
    app: web.Application | None = None,
    available_gpus: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    from web.services.image_test_service import (
        ALLOWED_ATTN_MODES,
        ALLOWED_SAMPLERS,
        _apply_global_model_path_defaults,
        _normalize_attention_mode,
        _normalize_bool,
        _normalize_choice,
        _normalize_float,
        _normalize_image_test_family_options,
        _normalize_image_test_gpu_selection,
        _normalize_optional_int,
        _normalize_positive_int,
        _normalize_runtime_dtype,
        _normalize_text_encoder_dtype,
        _resolve_image_test_model_family,
        _resolve_image_test_model_paths,
        _resolve_image_test_weight_path,
        _validate_sampling_options,
        enabled_blocks_from_anima_selective_strengths,
        get_model_family_spec,
        normalize_anima_selective_block_strengths,
        normalize_anima_selective_blocks,
        normalize_anima_selective_preset,
        resolve_image_test_save_root,
    )

    if (
        app is not None
        and available_gpus is None
        and payload.get("gpu_index") not in (None, "", "auto", "default")
    ):
        raise RuntimeError("无法探测 GPU，不能校验 gpu_index：training_service 不可用")
    raw_cfg = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    cfg = _apply_global_model_path_defaults(dict(raw_cfg or {}))
    cfg = _resolve_image_test_model_paths(cfg)

    prompt = str(payload.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("请输入正向提示词")

    model_family = _resolve_image_test_model_family(cfg)
    family_spec = get_model_family_spec(model_family)
    if not family_spec.supported_inference_modes:
        raise ValueError(
            f"{family_spec.display_name} 当前仅接入训练，尚未接入 Web 生图测试"
        )
    sampler = _normalize_choice(payload.get("sampler") or cfg.get("sample_sampler") or "euler", ALLOWED_SAMPLERS, "采样器")
    attn_mode = _normalize_choice(payload.get("attn_mode") or cfg.get("attn_mode") or "flash", ALLOWED_ATTN_MODES, "注意力后端")
    seed = _normalize_optional_int(payload.get("seed"))
    width = _normalize_positive_int(payload.get("width"), default=1024, label="宽度")
    height = _normalize_positive_int(payload.get("height"), default=1024, label="高度")
    infer_steps = _normalize_positive_int(payload.get("infer_steps"), default=28, label="采样步数")
    guidance_scale = _normalize_float(payload.get("guidance_scale"), default=4.0, label="CFG")
    raw_flow_shift = payload.get("flow_shift")
    flow_shift = _normalize_float(
        raw_flow_shift,
        default=family_spec.image_test_flow_shift_default,
        label="Flow Shift",
    )
    lora_multiplier = _normalize_float(payload.get("lora_multiplier"), default=1.0, label="LoRA 强度")
    runtime_dtype = _normalize_runtime_dtype(payload.get("runtime_dtype"), cfg)
    text_encoder_dtype = _normalize_text_encoder_dtype(payload.get("text_encoder_dtype"))
    _validate_sampling_options(family_spec, sampler, flow_shift)
    weight_path_raw = str(payload.get("weight_path") or "").strip()
    family_options = _normalize_image_test_family_options(
        payload,
        cfg,
        family_spec,
        runtime_dtype=runtime_dtype,
        text_encoder_dtype=text_encoder_dtype,
        width=width,
        height=height,
    )
    attn_mode = _normalize_attention_mode(family_spec, attn_mode, runtime_dtype)
    device, gpu_index, gpu_label = _normalize_image_test_gpu_selection(
        payload.get("gpu_index"),
        available_gpus=available_gpus,
    )
    weight_path = str(_resolve_image_test_weight_path(weight_path_raw, app=app)) if weight_path_raw else ""
    anima_selective_lora = _normalize_bool(payload.get("anima_selective_lora"))
    anima_selective_preset = normalize_anima_selective_preset(
        payload.get("anima_selective_preset")
    )
    anima_selective_strength = _normalize_float(
        payload.get("anima_selective_strength"),
        default=1.0,
        label="分层倍率",
    )
    anima_selective_block_strengths = (
        normalize_anima_selective_block_strengths(
            payload.get("anima_selective_block_strengths"),
            preset=anima_selective_preset,
        )
        if anima_selective_lora
        else {}
    )
    anima_selective_blocks = (
        enabled_blocks_from_anima_selective_strengths(
            anima_selective_block_strengths,
            preset=anima_selective_preset,
        )
        if anima_selective_lora
        else []
    )
    if anima_selective_lora and not anima_selective_blocks:
        anima_selective_blocks = normalize_anima_selective_blocks(
            payload.get("anima_selective_blocks"),
            preset=anima_selective_preset,
        )
    if anima_selective_lora and not weight_path:
        raise ValueError("启用 LoRA 分层加载时，需要先选择一个 LoRA 权重")
    if anima_selective_lora and not family_spec.supports_anima_selective_lora:
        raise ValueError(
            f"{family_spec.display_name} 暂不支持 Anima LoRA 分层加载"
        )

    dit = str(cfg.get("pretrained_model_name_or_path") or "").strip()
    text_encoder = str(cfg.get("qwen3") or "").strip()
    vae = str(cfg.get("vae") or "").strip()
    if not dit:
        raise ValueError("当前配置缺少基础模型路径")
    if not text_encoder:
        raise ValueError("当前配置缺少 Qwen3 文本编码器路径")
    if not vae:
        raise ValueError("当前配置缺少 VAE 路径")

    return {
        "prompt": prompt,
        "negative_prompt": str(payload.get("negative_prompt") or ""),
        "width": width,
        "height": height,
        "infer_steps": infer_steps,
        "guidance_scale": guidance_scale,
        "flow_shift": flow_shift,
        "sampler": sampler,
        "attn_mode": attn_mode,
        "model_family": model_family,
        "runtime_dtype": runtime_dtype,
        "text_encoder_dtype": text_encoder_dtype,
        "device": device,
        "gpu_index": gpu_index,
        "gpu_label": gpu_label,
        "seed": seed,
        "weight_path": weight_path,
        "lora_multiplier": lora_multiplier,
        "anima_selective_lora": anima_selective_lora,
        "anima_selective_preset": anima_selective_preset,
        "anima_selective_strength": anima_selective_strength,
        "anima_selective_blocks": anima_selective_blocks,
        "anima_selective_block_strengths": anima_selective_block_strengths,
        "save_path": (
            str(payload.get("save_path") or "").strip()
            or resolve_image_test_save_root()
        ),
        "config": cfg,
        **family_options,
    }


def _normalize_image_test_family_options(
    payload: dict[str, Any],
    cfg: dict[str, Any],
    family_spec: ModelFamilySpec,
    *,
    runtime_dtype: str,
    text_encoder_dtype: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    from web.services.image_test_service import (
        _normalize_moss_image_test_options,
        _normalize_qwen_image_test_options,
        dispatch_model_family,
    )

    def moss_options() -> dict[str, str]:
        return _normalize_moss_image_test_options(
            payload,
            cfg,
            runtime_dtype=runtime_dtype,
            text_encoder_dtype=text_encoder_dtype,
            width=width,
            height=height,
        )

    normalize_options = dispatch_model_family(
        family_spec.name,
        operation="image test options",
        handlers={
            "anima": dict,
            "krea2_raw": dict,
            "z_image": dict,
            "qwen_image_2_1": dict,
            "moss_image": moss_options,
        },
    )
    if "qwen_reference" in family_spec.supported_inference_option_groups:
        return _normalize_qwen_image_test_options(
            payload, cfg, family_spec, runtime_dtype=runtime_dtype, width=width, height=height
        )
    if (
        str(payload.get("reference_image") or "").strip()
        or payload.get("reference_images")
        or str(payload.get("qwen_image_2_1_task") or "").strip().lower() == "edit"
    ):
        raise ValueError(f"{family_spec.display_name} 暂不支持参考图编辑推理")
    return normalize_options()


def _normalize_qwen_image_test_options(
    payload: dict[str, Any],
    cfg: dict[str, Any],
    family_spec: ModelFamilySpec,
    *,
    runtime_dtype: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    from web.services.image_test_service import (
        _normalize_choice,
        _parse_image_test_references,
    )

    task = _normalize_choice(
        payload.get("qwen_image_2_1_task") or cfg.get("qwen_image_2_1_task") or "t2i",
        {"t2i", "edit"},
        "Qwen Image 2.1 任务",
    )
    references = _parse_image_test_references(payload)
    if runtime_dtype != "bf16":
        raise ValueError("Qwen Image 2.1 生图测试仅支持 bf16 推理精度")
    if width % 32 or height % 32:
        raise ValueError("Qwen Image 2.1 分辨率必须为 32 的倍数")

    options: dict[str, Any] = {"qwen_image_2_1_task": task}
    if task == "t2i":
        if references:
            raise ValueError("Qwen Image 2.1 文生图模式不能携带参考图")
        return options
    if not references:
        raise ValueError("Qwen Image 2.1 Edit 需要 1–4 张参考图")
    if len(references) > family_spec.max_preview_references:
        raise ValueError(f"Qwen Image 2.1 Edit 最多支持 {family_spec.max_preview_references} 张参考图")

    from library.training.preview_spec import read_reference, reference_path

    resolved_references: list[str] = []
    for reference in references:
        path = reference_path(reference)
        image = read_reference(path)
        try:
            resolved_references.append(str(path))
        finally:
            image.close()
    options["reference_images"] = resolved_references
    return options


def _normalize_moss_image_test_options(
    payload: dict[str, Any],
    cfg: dict[str, Any],
    *,
    runtime_dtype: str,
    text_encoder_dtype: str,
    width: int,
    height: int,
) -> dict[str, str]:
    from web.services.image_test_service import _normalize_choice

    quantization = _normalize_choice(
        payload.get("moss_te_quantization") or cfg.get("moss_te_quantization") or "nf4",
        {"nf4", "bf16", "auto"},
        "MOSS-Image 文本编码器量化",
    )
    if runtime_dtype != "bf16":
        raise ValueError("MOSS-Image 生图测试仅支持 bf16 推理精度")
    effective_text_encoder_dtype = runtime_dtype if text_encoder_dtype == "same" else text_encoder_dtype
    if effective_text_encoder_dtype != "bf16":
        raise ValueError("MOSS-Image 文本编码器仅支持 bf16 计算精度")
    if width % 16 or height % 16:
        raise ValueError("MOSS-Image 分辨率必须为 16 的倍数")
    return {"moss_te_quantization": quantization}


def _resolve_image_test_model_family(cfg: dict[str, Any]) -> str:
    from web.services.image_test_service import (
        normalize_model_family,
        resolve_model_family,
        settings_service,
    )

    config_family = cfg.get("model_family")
    if config_family is not None:
        return normalize_model_family(
            config_family, source="image-test config.model_family"
        )
    global_family = settings_service.get_global_settings().get("model_family")
    # Only the settings service uses "" to request the environment/default chain.
    if global_family not in (None, ""):
        return normalize_model_family(
            global_family, source="image-test global model_family"
        )
    return resolve_model_family()


def _normalize_runtime_dtype(value: Any, cfg: dict[str, Any]) -> str:
    from web.services.image_test_service import (
        ALLOWED_RUNTIME_DTYPES,
        _normalize_choice,
        normalize_runtime_dtype,
    )

    raw = str(value or "").strip()
    if raw:
        return _normalize_choice(raw, ALLOWED_RUNTIME_DTYPES, "推理精度")
    cfg_value = str(cfg.get("precision_preference") or "").strip().lower()
    if cfg_value in ALLOWED_RUNTIME_DTYPES:
        return cfg_value
    return normalize_runtime_dtype("bf16")


def _normalize_text_encoder_dtype(value: Any) -> str:
    from web.services.image_test_service import (
        ALLOWED_TEXT_ENCODER_DTYPES,
        _normalize_choice,
        normalize_text_encoder_dtype,
    )

    raw = str(value or "").strip()
    if not raw:
        return normalize_text_encoder_dtype("same")
    return _normalize_choice(raw, ALLOWED_TEXT_ENCODER_DTYPES, "文本编码器精度")
