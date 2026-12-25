from __future__ import annotations

from dataclasses import replace

import pytest

from library.models.family_registry import (
    MODEL_FAMILY_REGISTRY,
    ModelFamilyHandlerError,
    get_model_family_spec,
)
from library.quantization import qtip_format, training as quant_training
from library.quantization.qwen_nf4_compile_policy import qwen_nf4_compile_experiment_errors
from library.ops import fusion_config
from library.training.compat import quant_checks
from library.training.compat.policy import _CompatBuilder


def _future_spec(source_family: str, name: str, **changes):
    source = get_model_family_spec(source_family)
    return replace(source, name=name, aliases=frozenset({name}), **changes)


def _qtip_result(monkeypatch, spec):
    monkeypatch.setattr(
        quant_checks,
        "_inspect_qtip_weights_manifest",
        lambda config: ({"family": spec.name}, None),
    )
    monkeypatch.setattr(quant_training, "qtip_training_errors", lambda family, config: [])
    out = _CompatBuilder()
    quant_checks._check_qtip_checkpoint_compat(out, {}, spec)
    return out.build()


def _codes(result) -> set[str]:
    return {issue.code for issue in result.errors}


def test_qtip_runtime_capability_matches_derived_family_set() -> None:
    capability_families = frozenset(
        family
        for family, spec in MODEL_FAMILY_REGISTRY.items()
        if spec.quantization.supports_qtip_runtime
    )
    assert capability_families == qtip_format.QTIP_RUNTIME_FAMILIES


def test_qtip_check_accepts_synthetic_family_and_fails_closed(monkeypatch) -> None:
    future = _future_spec("z_image", "r32_sixth_qtip_family")
    assert not _qtip_result(monkeypatch, future).errors

    disabled = replace(
        future,
        quantization=replace(future.quantization, supports_qtip_runtime=False),
    )
    assert "qtip_unsupported_family" in _codes(_qtip_result(monkeypatch, disabled))

    monkeypatch.setattr(
        quant_checks,
        "_inspect_qtip_weights_manifest",
        lambda config: ({"family": "r32_unknown_family"}, None),
    )
    out = _CompatBuilder()
    quant_checks._check_qtip_checkpoint_compat(out, {}, None)
    assert "qtip_unsupported_family" in _codes(out.build())


def test_dynamic_qtip_registration_stays_fail_closed_without_handlers(monkeypatch) -> None:
    future = _future_spec("z_image", "r32_dynamic_qtip_family")
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, future.name, future)
    assert future.quantization.supports_qtip_runtime is True
    args = {
        "base_compute": "bf16",
        "mixed_precision": "bf16",
        "adaptive_precision": "off",
        "block_swap_transfer_dtype": "bf16",
        "selective_checkpoint": "off",
        "network_module": "networks.lora_anima",
        "gradient_checkpointing": True,
    }
    with pytest.raises(ModelFamilyHandlerError, match="missing=r32_dynamic_qtip_family"):
        quant_training.qtip_training_errors(future.name, args)


def test_fp8_moss_gate_uses_planner_capability(monkeypatch) -> None:
    monkeypatch.setattr(fusion_config, "dit_triton_fusion_mode", lambda: "off")
    monkeypatch.setattr(fusion_config, "effective_moss_fusion_flags", lambda: (True,))
    source = get_model_family_spec("moss_image")
    future = _future_spec(
        "moss_image",
        "r32_sixth_moss_family",
        vram_planner=replace(source.vram_planner, planner_forces_eager_fusion_off=True),
    )
    out = _CompatBuilder()
    quant_checks._check_fp8_compat(
        out,
        {},
        future,
        "w8a8_fp8",
        block_swap_enabled=False,
        transfer_dtype="bf16",
        torch_compile=False,
        pipeline_parallel=False,
        dit_fusion="off",
        moss_fusion="off",
    )
    assert "fp8_moss_triton_fusion" in _codes(out.build())

    ordinary = replace(
        future,
        vram_planner=replace(future.vram_planner, planner_forces_eager_fusion_off=False),
    )
    out = _CompatBuilder()
    quant_checks._check_fp8_compat(
        out,
        {},
        ordinary,
        "w8a8_fp8",
        block_swap_enabled=False,
        transfer_dtype="bf16",
        torch_compile=False,
        pipeline_parallel=False,
        dit_fusion="off",
        moss_fusion="off",
    )
    assert "fp8_moss_triton_fusion" not in _codes(out.build())

    no_planner = replace(future, vram_planner=None)
    out = _CompatBuilder()
    quant_checks._check_fp8_compat(
        out,
        {},
        no_planner,
        "w8a8_fp8",
        block_swap_enabled=False,
        transfer_dtype="bf16",
        torch_compile=False,
        pipeline_parallel=False,
        dit_fusion="off",
        moss_fusion="off",
    )
    assert "fp8_moss_triton_fusion" not in _codes(out.build())


def test_qwen_compile_policy_keeps_runtime_specific_guard_and_capability_gates(monkeypatch) -> None:
    monkeypatch.setattr(quant_training, "mixed_nf4_training_errors", lambda *args, **kwargs: [])
    future = _future_spec("qwen_image_2_1", "r32_sixth_compile_family")
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, future.name, future)

    errors = qwen_nf4_compile_experiment_errors(
        future.name,
        {"qwen_nf4_compile_experiment": True},
    )
    assert "model_family=qwen_image_2_1" in errors

    no_risk = replace(
        future,
        quantization=replace(future.quantization, mixed_nf4_compile_risk=False),
    )
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, no_risk.name, no_risk)
    assert "quantization.mixed_nf4_compile_risk=true" in qwen_nf4_compile_experiment_errors(
        no_risk.name,
        {"qwen_nf4_compile_experiment": True},
    )

    no_all_linear = replace(
        future,
        topology=replace(future.topology, supports_all_linear_nf4=False),
    )
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, no_all_linear.name, no_all_linear)
    assert "topology.supports_all_linear_nf4=true" in qwen_nf4_compile_experiment_errors(
        no_all_linear.name,
        {"qwen_nf4_compile_experiment": True},
    )

    assert qwen_nf4_compile_experiment_errors(
        "r32_unknown_family",
        {"qwen_nf4_compile_experiment": True},
    ) == ["unknown model_family='r32_unknown_family'"]
