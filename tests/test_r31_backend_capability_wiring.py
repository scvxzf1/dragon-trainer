from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from library.models.family_registry import MODEL_FAMILY_REGISTRY, get_model_family_spec
from library.quantization import mixed_nf4
from library.quantization import policy as quant_policy
from library.quantization.policy import ALL_LINEAR_POLICY, ANIMA_SELECTIVE_POLICY, policy_paths
from library.quantization.training import validate_mixed_nf4_training
from library.training.compat.fp16_inner import _check_fp16_inner_path_flags
from library.training.compat.policy import _CompatBuilder
from library.training.compat_matrix import check_training_compat
from library.training.precision_policy import resolve_mixed_precision


def _codes(result) -> set[str]:
    return {item.code for item in (*result.errors, *result.warnings, *result.infos)}


def _future_spec(source_family: str, name: str, **changes):
    source = get_model_family_spec(source_family)
    return replace(
        source,
        name=name,
        aliases=frozenset({name}),
        **changes,
    )


def test_compile_seq_bands_uses_compile_capability() -> None:
    anima = check_training_compat(
        {
            "model_family": "anima",
            "compile_dynamic_seq": False,
            "compile_seq_bands": True,
        }
    )
    qwen = check_training_compat(
        {
            "model_family": "qwen_image_2_1",
            "compile_dynamic_seq": False,
            "compile_seq_bands": True,
        }
    )

    assert "compile_seq_bands_requires_dynamic_seq" in _codes(anima)
    assert "compile_seq_bands_requires_dynamic_seq" not in _codes(qwen)


def test_fp16_inner_uses_vram_capability_for_a_future_family() -> None:
    spec = _future_spec("krea2_raw", "future_nf4_family")
    out = _CompatBuilder()

    _check_fp16_inner_path_flags(
        out,
        {
            "nf4_dir1": True,
            "base_compute": "nf4",
            "mixed_precision": "bf16",
            "attn_mode": "torch",
        },
        spec=spec,
        nf4_active=True,
        cuda_available=True,
        device_capability=(7, 5),
    )
    result = out.build()

    assert {item.code for item in result.infos} == {"nf4_fp16_inner_pairing"}
    assert "krea2_attn_fp16_ignored" not in _codes(result)


def test_fp16_inner_false_and_missing_capabilities_fail_closed() -> None:
    no_dir1 = _future_spec(
        "krea2_raw",
        "future_without_dir1",
        vram_planner=replace(
            get_model_family_spec("krea2_raw").vram_planner,
            supports_sm7x_nf4_dir1=False,
        ),
    )
    out = _CompatBuilder()
    _check_fp16_inner_path_flags(
        out,
        {"krea2_attn_fp16": True, "base_compute": "nf4", "attn_mode": "torch"},
        spec=no_dir1,
        nf4_active=True,
        cuda_available=True,
        device_capability=(7, 5),
    )
    result = out.build()

    assert "krea2_attn_fp16_ignored" in _codes(result)
    assert "nf4_fp16_inner_pairing" not in _codes(result)

    with pytest.raises(ValueError, match="Missing model family capability spec"):
        _check_fp16_inner_path_flags(
            _CompatBuilder(),
            {},
            spec=None,
            nf4_active=True,
            cuda_available=True,
            device_capability=(7, 5),
        )

    no_planner = _future_spec("krea2_raw", "future_without_vram_planner", vram_planner=None)
    empty = _CompatBuilder()
    _check_fp16_inner_path_flags(
        empty,
        {},
        spec=no_planner,
        nf4_active=True,
        cuda_available=True,
        device_capability=(7, 5),
    )
    assert not empty.build().errors


def test_selective_nf4_wiring_uses_topology_capability(monkeypatch, tmp_path) -> None:
    with pytest.raises(ValueError, match="Anima selective NF4 policy"):
        policy_paths("krea2_raw", 1, ANIMA_SELECTIVE_POLICY)

    spec = _future_spec("anima", "future_selective_family")
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, spec.name, spec)
    captured = {}

    def fake_writer(state_dict, path, **kwargs):
        captured.update(kwargs)
        return {"output": str(path)}

    monkeypatch.setattr(mixed_nf4, "_write_mixed_nf4_state_dict", fake_writer)

    assert policy_paths(spec.name, 1, ANIMA_SELECTIVE_POLICY)
    mixed_nf4.save_mixed_nf4_state_dict(
        {},
        tmp_path / "future-selective.safetensors",
        family=spec.name,
        source_sha256="0" * 64,
        modules=["blocks.0.mlp.layer1"],
    )

    assert captured["policy"] == ANIMA_SELECTIVE_POLICY


def test_mixed_nf4_unknown_family_fails_before_writer(tmp_path) -> None:
    with pytest.raises(ValueError, match="Unsupported mixed NF4 family"):
        mixed_nf4.save_mixed_nf4_state_dict(
            {},
            tmp_path / "unknown-family.safetensors",
            family="unknown_future_family",
            source_sha256="0" * 64,
            modules=[],
        )


def test_all_linear_nf4_true_and_false_capabilities(monkeypatch) -> None:
    future = _future_spec("qwen_image_2_1", "future_all_linear_family")
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, future.name, future)
    monkeypatch.setattr(quant_policy, "model_linear_paths", lambda model: ["linear.weight"])
    model = SimpleNamespace(named_modules=lambda: ())

    assert quant_policy.model_paths(model, future.name, ALL_LINEAR_POLICY) == ["linear.weight"]
    with pytest.raises(ValueError, match="All-linear NF4 policy"):
        quant_policy.model_paths(model, "krea2_raw", ALL_LINEAR_POLICY)


def test_all_linear_nf4_guard_remains_fail_closed_for_unknown_family() -> None:
    model = SimpleNamespace(_mixed_nf4_family="unknown_future_family")
    args = {"qwen_nf4_compile_experiment": True}

    with pytest.raises(ValueError, match="actual mixed NF4"):
        validate_mixed_nf4_training(model, args)


def test_precision_exemption_uses_vram_capability(monkeypatch) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    future = _future_spec("krea2_raw", "future_precision_family")
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, future.name, future)
    args = SimpleNamespace(
        model_family=future.name,
        base_compute="nf4",
        mixed_precision="bf16",
    )

    resolve_mixed_precision(args, get_capability=lambda: (7, 0))

    assert args.mixed_precision == "bf16"
