"""Family-specific native AMP guards, separate from shared scaler identity."""
from collections.abc import Callable
from typing import NamedTuple

from library.models.family_registry import (
    MODEL_FAMILY_REGISTRY,
    normalize_registered_family,
)

ANIMA_FP32_BUFFERS = MODEL_FAMILY_REGISTRY["anima"].adaptive_runtime.fp32_buffer_names


def _install_anima(model):
    model.enable_fp32_residual()


def _install_krea2(model):
    from library.models.krea2_raw.dit import SingleMMDiTConfig
    from library.models.krea2_raw.native_precision import enable_native_guards

    if getattr(model, "config", None) != SingleMMDiTConfig.krea2_raw():
        raise ValueError("Native Krea-2 requires the official checkpoint structure")
    enable_native_guards(model)


def _execution_anima(model, blocks):
    if len(blocks) not in {28, 40}:
        raise ValueError("precision_contract_mismatch: native Anima requires 28 or 40 blocks")
    return {"blocks": len(blocks), "fp32_residual":
            all(getattr(b, "fp32_residual", None) is True for b in blocks)
            and getattr(getattr(model, "final_layer", None), "fp32_residual", None) is True}


def _execution_krea2(model, blocks):
    from library.models.krea2_raw.dit import SingleMMDiTConfig
    from library.models.krea2_raw.native_precision import observe_guards

    if getattr(model, "config", None) != SingleMMDiTConfig.krea2_raw():
        raise ValueError("precision_contract_mismatch: native Krea-2 official structure required")
    if len(blocks) != model.config.layers:
        raise ValueError("precision_contract_mismatch: native Krea-2 block count drifted")
    guards = observe_guards(model)
    if any(getattr(m, "attn_mode", "torch") != "torch" for m in model.modules()):
        raise ValueError("precision_contract_mismatch: native Krea-2 attention drifted")
    return guards


def _report_anima(model):
    blocks = list(getattr(model, "blocks", ()))
    return {"evidence": "observed Anima fp32_residual runtime attributes, not inferred from requested mode",
            "blocks_observed": len(blocks),
            "blocks_enabled": sum(getattr(b, "fp32_residual", False) is True for b in blocks),
            "final_layer_enabled": getattr(getattr(model, "final_layer", None), "fp32_residual", None)}


def _report_krea2(model):
    from library.models.krea2_raw.native_precision import observe_guards

    return {"evidence": "observed Krea-2 runtime guard attributes", **observe_guards(model)}


class _GuardHandlers(NamedTuple):
    install: Callable
    execution: Callable
    report: Callable


_GUARD_HANDLERS = {
    "anima_fp32_residual": _GuardHandlers(_install_anima, _execution_anima, _report_anima),
    "krea2_native_guards": _GuardHandlers(_install_krea2, _execution_krea2, _report_krea2),
}


def _guard_handlers(spec):
    runtime = spec.adaptive_runtime
    if not runtime.supported or not runtime.supports_native_fp16:
        raise ValueError("native FP16 training supports only Anima and explicit Krea-2")
    handlers = _GUARD_HANDLERS.get(runtime.native_guard_policy)
    if handlers is None:
        raise ValueError(f"Unknown native_guard_policy={runtime.native_guard_policy!r} for model_family={spec.name!r}")
    return handlers


def _family_spec(family):
    raw = "anima" if family is None else family
    family = normalize_registered_family(raw, source="native FP16 model_family",
                                         allow_aliases=True)
    return MODEL_FAMILY_REGISTRY[family]


def _native_spec(family):
    spec = _family_spec(family)
    _guard_handlers(spec)
    return spec


def native_family(family="anima"):
    return _native_spec(family).name


def fp32_buffers(family):
    return _native_spec(family).adaptive_runtime.fp32_buffer_names


def install_guards(model, family):
    _guard_handlers(_family_spec(family)).install(model)


def execution_guards(model, family):
    handlers = _guard_handlers(_family_spec(family))
    blocks = getattr(model, "blocks", ())
    guards = handlers.execution(model, blocks)
    if any(value is not True for key, value in guards.items() if key not in {"family", "blocks"}):
        raise ValueError("precision_contract_mismatch: native FP32 residual guards missing")
    if any(getattr(b, "gradient_checkpointing", None) is not True
           or getattr(b, "cpu_offload_checkpointing", False)
           or getattr(b, "unsloth_offload_checkpointing", False) for b in blocks):
        raise ValueError("precision_contract_mismatch: native full checkpoint policy drifted")
    return guards


def report_guards(model, family):
    raw = "anima" if family is None else family
    family = normalize_registered_family(raw, source="precision report", allow_aliases=True)
    spec = MODEL_FAMILY_REGISTRY[family]
    runtime = spec.adaptive_runtime
    if not runtime.supported or not runtime.supports_native_fp16:
        return {"family": family, "evidence": "no native guard policy registered"}
    return _guard_handlers(spec).report(model)
