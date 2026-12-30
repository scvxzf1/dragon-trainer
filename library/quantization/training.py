"""Shared preflight and runtime contracts for prequantized NF4 and QTIP training."""
from collections.abc import Mapping

from library.config.normalize import is_flag_enabled, parse_bool
from library.models.family_registry import (
    MODEL_FAMILY_REGISTRY,
    ModelFamilyHandlerError,
    dispatch_model_family,
)

from .qtip_format import QTIP_RUNTIME_FAMILIES

QTIP_JETFIRE_SCALES = ("e8m0", "fp32", "e8m0_k128")
QTIP_JETFIRE_BACKWARD_SCALES = ("fp32", "e8m0")

COMPILE_RISK_FAMILIES = frozenset(
    name for name, spec in MODEL_FAMILY_REGISTRY.items()
    if spec.quantization.mixed_nf4_compile_risk
)
COMPILE_RISK_MESSAGE = (
    "默认 Mixed NF4 + torch.compile 路径未通过完整权重数值验收；Qwen-Image 2.1 默认路径已观察到梯度差异，"
    "受验联合策略需显式启用 qwen_nf4_compile_experiment。"
    "Krea-2 mixed NF4 的编译训练范围尚未验证。确认风险仅允许尝试，不代表数值问题已修复。"
)
_PLAIN_LORA_FORBIDDEN_FLAGS = (
    "use_ip_adapter",
    "use_easycontrol",
    "use_byg",
    "use_lokr",
    "use_loha",
    "use_glora",
    "use_vera",
    "use_ortho",
    "use_chimera_hydra",
    "use_timestep_mask",
    "add_reft",
    "train_llm_adapter",
    "dora_wd",
    "train_adaln",
)
_FALSY_STRINGS = frozenset({"false", "0", "none", "off", ""})


def _merge_network_args(values: dict, label: str) -> None:
    network_args = values.get("network_args", None) or []
    if isinstance(network_args, Mapping):
        values.update(network_args)
        return
    for item in network_args:
        if "=" not in item:
            raise ValueError(f"{label} requires valid plain LoRA network_args")
        key, value = item.split("=", 1)
        values[key] = value


def _non_plain_lora_errors(values: Mapping, *, label: str) -> list[str]:
    merged = dict(values)
    _merge_network_args(merged, label)
    errors: list[str] = []
    for key in _PLAIN_LORA_FORBIDDEN_FLAGS:
        if str(merged.get(key, False)).strip().lower() not in _FALSY_STRINGS:
            errors.append("plain LoRA")
    if (
        str(merged.get("router_source", "none") or "none").lower() != "none"
        or str(merged.get("use_moe_style", False)).lower() not in _FALSY_STRINGS
        or int(merged.get("step_expert_K", 1) or 1) > 1
    ):
        errors.append("plain LoRA without routing")
    return errors


def _common_prequant_bf16_errors(
    values: Mapping, *, qtip_jetfire: bool = False, retain_attention: bool = False,
) -> list[str]:
    get = values.get
    errors = []
    required = {
        "base_compute": "bf16",
        "mixed_precision": "bf16",
        "adaptive_precision": "off",
        "block_swap_transfer_dtype": "bf16",
        "selective_checkpoint": "retain_attention" if retain_attention else "off",
        "network_module": "networks.lora_anima",
    }
    for key, expected in required.items():
        value = get(key, expected)
        if not qtip_jetfire or key not in ("base_compute", "mixed_precision"):
            value = value or expected
        if str(value).strip().lower() != expected:
            if qtip_jetfire and key == "base_compute":
                errors.append("base_compute=bf16 (use --base_compute bf16 --qtip_jetfire to avoid double quantization)")
            else:
                errors.append(f"{key}={expected}")
    if retain_attention:
        # Selective checkpointing replaces full checkpointing. MOSS swap requires full.
        if get("gradient_checkpointing"):
            errors.append("gradient_checkpointing=false with retain_attention")
        if int(get("blocks_to_swap") or 0) or is_flag_enabled(get("auto_block_swap")):
            errors.append("blocks_to_swap=0 and auto_block_swap=false with retain_attention")
        if str(get("selective_checkpoint_blocks") or "").strip():
            errors.append("selective_checkpoint_blocks empty with retain_attention")
    elif not get("gradient_checkpointing", False):
        errors.append("full gradient_checkpointing")
    for key in (
        "full_fp16",
        "adaptive_oom_retry",
        "adaptive_fp32_modules",
        "nf4_prequantized_path",
        "cpu_offload_checkpointing",
        "unsloth_offload_checkpointing",
    ):
        if get(key, False):
            errors.append(f"{key} disabled")
    return errors


def _projection_errors(family: str, values: Mapping, *, qtip: bool) -> list[str]:
    try:
        check_qwen_projections = dispatch_model_family(
            family,
            operation="prequantized training projection checks",
            handlers={
                "anima": False,
                "krea2_raw": False,
                "z_image": False,
                "qwen_image_2_1": True,
                "moss_image": False,
            },
        )
    except ValueError as exc:
        raise ModelFamilyHandlerError(str(exc)) from exc
    if not check_qwen_projections:
        return []

    errors = []
    if str(values.get("qwen_fused_projections", "off") or "off").lower() != "off":
        errors.append("qwen_fused_projections=off")
    disabled_keys = (
        "qwen_saved_projection_blocks",
        "qwen_projection_budget_mib",
        "qwen_segmented_training",
    )
    if qtip:
        disabled_keys += ("qwen_nf4_compile_experiment",)
    errors.extend(f"{key} disabled" for key in disabled_keys if values.get(key, False))
    return errors


def mixed_nf4_training_errors(family, args, *, allow_compile=False):
    """Shared CPU-only rules for preflight and the model runtime guard."""
    values = dict(args) if isinstance(args, Mapping) else vars(args).copy()
    get = values.get
    errors = _common_prequant_bf16_errors(values)
    if get("torch_compile", False) and not (allow_compile and family in COMPILE_RISK_FAMILIES):
        errors.append("torch_compile disabled")
    errors.extend(_non_plain_lora_errors(values, label="Mixed NF4"))
    errors.extend(_projection_errors(family, values, qtip=False))
    return list(dict.fromkeys(errors))


def qtip_jetfire_enabled(args) -> bool:
    """Check the opt-in independently of any dormant tuning options."""
    value = args.get("qtip_jetfire") if isinstance(args, Mapping) else getattr(args, "qtip_jetfire", None)
    return parse_bool(value, strict=True, field="qtip_jetfire")


def resolve_qtip_jetfire_options(args) -> dict:
    """Normalize CLI or config options without importing the Jetfire kernels."""
    values = args if isinstance(args, Mapping) else vars(args)

    def flag(key: str, default: bool = False) -> bool:
        return parse_bool(values.get(key), default, strict=True, field=key)

    def scale(key: str, choices: tuple[str, ...]) -> str:
        value = str(values.get(key, choices[0])).strip().lower()
        if value not in choices:
            raise ValueError(f"{key} must be one of {choices}, got {value!r}")
        return value

    cache_mib = values.get("qtip_jetfire_cache_mib", 0)
    if isinstance(cache_mib, str) and cache_mib.strip().isdecimal():
        cache_mib = int(cache_mib)
    if type(cache_mib) is not int or cache_mib < 0:
        raise ValueError(f"qtip_jetfire_cache_mib must be a nonnegative integer, got {cache_mib!r}")
    return {
        "enabled": qtip_jetfire_enabled(values),
        "scale_format": scale("qtip_jetfire_scale", QTIP_JETFIRE_SCALES),
        "backward_scale_format": scale("qtip_jetfire_backward_scale", QTIP_JETFIRE_BACKWARD_SCALES),
        "stochastic_rounding": flag("qtip_jetfire_stochastic_rounding"),
        "shared_qkv": flag("qtip_jetfire_shared_qkv", True),
        "cache_mib": cache_mib,
    }


def qtip_training_errors(family, args):
    """Shared CPU-only rules for QTIP 1MAD preflight and runtime validation."""
    values = dict(args) if isinstance(args, Mapping) else vars(args).copy()
    get = values.get
    errors: list[str] = []
    if family not in QTIP_RUNTIME_FAMILIES:
        errors.append(f"supported QTIP runtime family (got {family!r})")
    try:
        jetfire = qtip_jetfire_enabled(values)
        if jetfire:
            resolve_qtip_jetfire_options(values)
            values["gradient_checkpointing"] = parse_bool(
                get("gradient_checkpointing"), strict=True, field="gradient_checkpointing",
            )
    except ValueError as exc:
        return [*errors, str(exc)]
    retain_attention = (
        jetfire and family == "moss_image"
        and str(get("selective_checkpoint", "off")).strip().lower() == "retain_attention"
    )
    errors.extend(_common_prequant_bf16_errors(values, qtip_jetfire=jetfire, retain_attention=retain_attention))
    if get("torch_compile", False):
        errors.append("torch_compile disabled")
    if int(get("blocks_to_swap", 0) or 0) < 0:
        errors.append("blocks_to_swap>=0")
    if get("pipeline_parallel", False):
        errors.append("pipeline_parallel disabled")
    merged = dict(values)
    _merge_network_args(merged, "QTIP 1MAD")
    errors.extend(_non_plain_lora_errors(merged, label="QTIP 1MAD"))
    if jetfire and any(is_flag_enabled(merged.get(k)) for k in ("route_per_layer", "num_registers", "use_dora")):
        errors.append("plain LoRA without routing, register tokens or DoRA")
    if str(merged.get("down_init", "kaiming") or "kaiming").strip().lower() == "weight_svd":
        errors.append("down_init!=weight_svd")
    errors.extend(_projection_errors(family, values, qtip=True))
    return list(dict.fromkeys(errors))


def validate_qtip_training(model, args):
    """Fail closed before hooks/offloading if a QTIP 1MAD model violates runtime rules."""
    family = getattr(model, "_qtip_family", None)
    if family is None:
        if qtip_jetfire_enabled(args):
            raise ValueError("--qtip_jetfire requires a prequantized qtip_1mad_v1 checkpoint")
        return
    errors = qtip_training_errors(family, args)
    if errors:
        raise ValueError("QTIP 1MAD training requires " + "; ".join(errors))


def validate_mixed_nf4_training(model, args):
    """Validate before installing precision, attention, checkpoint or swap hooks."""
    family = getattr(model, "_mixed_nf4_family", None)
    spec = MODEL_FAMILY_REGISTRY.get(family)
    values = dict(args) if isinstance(args, Mapping) else vars(args)
    experiment = values.get("qwen_nf4_compile_experiment") is True
    if experiment:
        from .qwen_nf4_compile_policy import qwen_nf4_compile_experiment_errors
        if spec is None or not spec.topology.supports_all_linear_nf4:
            raise ValueError("Qwen NF4 compile experiment requires actual mixed NF4 weights")
        policy = getattr(model, "_mixed_nf4_policy", None)
        errors = qwen_nf4_compile_experiment_errors(family, args, policy=policy)
        if errors:
            raise ValueError("Qwen NF4 compile experiment requires " + "; ".join(errors))
    if family is None:
        return
    allow = values.get("allow_unverified_nf4_compile") is True
    errors = mixed_nf4_training_errors(family, args, allow_compile=allow or experiment)
    if errors:
        raise ValueError("Mixed NF4 training requires " + "; ".join(errors))
    if allow and values.get("torch_compile") and family in COMPILE_RISK_FAMILIES:
        import logging
        logging.getLogger(__name__).warning(COMPILE_RISK_MESSAGE)
