"""Regression tests for adaptive precision admission and native guard dispatch."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from library.models.capability_specs import AdaptiveRuntimeCapabilitySpec
from library.models.family_registry import MODEL_FAMILY_REGISTRY
from library.training.adaptive_runtime import (
    native_family,
    native_precision,
    precision,
    training_config,
)

ANIMA_BUFFERS = frozenset(
    {
        "pos_embedder.seq",
        "pos_embedder.dim_spatial_range",
        "pos_embedder.dim_temporal_range",
        "_mod_guidance_delta",
        "_mod_guidance_schedule",
        "_mod_guidance_final_w",
    }
)


def _register(monkeypatch, runtime):
    spec = replace(
        MODEL_FAMILY_REGISTRY["anima"],
        name="sixth",
        display_name="Sixth",
        aliases=frozenset({"sixth"}),
        adaptive_runtime=runtime,
    )
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, spec.name, spec)
    return spec.name


def test_adaptive_families_registry_order():
    expected = tuple(
        name for name, spec in MODEL_FAMILY_REGISTRY.items() if spec.adaptive_runtime.supported is True
    )
    assert training_config.ADAPTIVE_FAMILIES == expected == ("anima", "krea2_raw", "z_image")


@pytest.mark.parametrize(
    "family,fp16_mode",
    [
        ("anima", "native_fp16"),
        ("krea2_raw", "fp16_fp32"),
        ("z_image", "fp16_fp32"),
    ],
)
@pytest.mark.parametrize(
    "capability,mixed,candidate",
    [
        (None, "fp16", "fp16"),
        ((7, 0), "fp16", "fp16"),
        ((6, 0), "fp16", "fp16"),
        ((8, 0), "bf16", "bf16"),
        ((6, 1), "no", "fp32"),
    ],
)
def test_auto_resolution(family, fp16_mode, capability, mixed, candidate):
    config = {
        "model_family": family,
        "adaptive_precision": "auto",
        "mixed_precision": mixed,
    }
    expected = fp16_mode if candidate == "fp16" else candidate
    assert training_config.resolved_mode(config) == expected
    assert training_config.configuration_errors(config) == []

    args = SimpleNamespace(**config, attn_mode="flash", block_swap_restore_mode="slab")
    if capability is not None:
        args.mixed_precision = "no" if mixed != "no" else "bf16"
    assert precision.resolve_adaptive_precision(args, get_capability=lambda: capability) == expected
    assert (args.adaptive_candidate, args.adaptive_resolved_mode) == (
        candidate,
        expected,
    )
    assert args.mixed_precision == mixed
    assert args.attn_mode == ("flash" if candidate == "bf16" else "torch")
    assert args.block_swap_restore_mode == ("foreach" if expected == "fp16_fp32" else "slab")
    assert training_config.configuration_errors(args) == []
    assert (
        precision.resolve_adaptive_precision(args, get_capability=lambda: pytest.fail("re-probed"))
        == expected
    )


@pytest.mark.parametrize(
    "family,allowed,error",
    [
        ("anima", {"torch", "sdpa", "flash"}, None),
        (
            "krea2_raw",
            {"torch"},
            "Krea-2 FP16/FP32 training requires attn_mode='torch'",
        ),
        (
            "z_image",
            {"torch", "sdpa"},
            "Z-Image FP16/FP32 training requires attn_mode='torch' or 'sdpa'",
        ),
    ],
)
def test_island_attention(family, allowed, error):
    for attn in ("torch", "sdpa", "flash"):
        config = {
            "model_family": family,
            "adaptive_precision": "fp16_fp32",
            "mixed_precision": "fp16",
            "attn_mode": f" {attn.upper()} ",
        }
        assert training_config.configuration_errors(config) == ([] if attn in allowed else [error])


@pytest.mark.parametrize(
    "family,buffers",
    [
        ("anima", ANIMA_BUFFERS),
        ("krea2_raw", frozenset()),
        ("z_image", None),
        ("qwen_image_2_1", None),
        ("moss_image", None),
    ],
)
def test_native_admission_and_buffers(family, buffers):
    config = {
        "model_family": family,
        "adaptive_precision": "native_fp16",
        "mixed_precision": "fp16",
    }
    if buffers is None:
        assert training_config.configuration_errors(config) == [
            "native FP16 training supports only Anima and explicit Krea-2"
        ]
        with pytest.raises(ValueError, match="native FP16"):
            native_family.fp32_buffers(family)
        assert native_family.report_guards(object(), family) == {
            "family": family,
            "evidence": "no native guard policy registered",
        }
        return
    assert native_family.native_family(family) == family
    assert native_family.fp32_buffers(family) == buffers
    assert training_config.configuration_errors(config) == []
    assert training_config.configuration_errors(dict(config, attn_mode="sdpa")) == [
        "native FP16 training requires attn_mode='torch'"
    ]


@pytest.mark.parametrize("family", ["qwen_image_2_1", "moss_image", "sixth"])
def test_unsupported_runtime_fails_closed(monkeypatch, family):
    if family == "sixth":
        _register(monkeypatch, AdaptiveRuntimeCapabilitySpec())
    for options in (
        {"adaptive_precision": "auto"},
        {
            "adaptive_precision": "auto",
            "adaptive_resolved_mode": "bf16",
            "adaptive_candidate": "bf16",
        },
        {"adaptive_precision": "fp16_fp32"},
        {"adaptive_precision": "native_fp16"},
    ):
        config = dict(model_family=family, mixed_precision="fp16", **options)
        assert training_config.configuration_errors(config)
        with pytest.raises(ValueError, match="does not support|native FP16"):
            training_config.resolved_mode(config)
        args = SimpleNamespace(**config)
        with pytest.raises(ValueError, match="does not support|native FP16"):
            precision.resolve_adaptive_precision(args, get_capability=lambda: pytest.fail("probed"))
        assert vars(args) == config
    with pytest.raises(ValueError, match="native FP16"):
        native_family.native_family(family)
    for operation in (native_family.install_guards, native_family.execution_guards):
        with pytest.raises(ValueError, match="native FP16"):
            operation(object(), family)


@pytest.mark.parametrize("policy", [None, "unknown_guard"])
def test_invalid_native_policy_never_dispatches(monkeypatch, policy):
    runtime = replace(MODEL_FAMILY_REGISTRY["anima"].adaptive_runtime, native_guard_policy=policy)
    family = _register(monkeypatch, runtime)
    config = {
        "model_family": family,
        "adaptive_precision": "auto",
        "mixed_precision": "fp16",
    }
    assert "native_guard_policy" in training_config.configuration_errors(config)[0]
    with pytest.raises(ValueError, match="native_guard_policy"):
        precision.resolve_adaptive_precision(SimpleNamespace(**config), get_capability=(7, 0))
    for operation in (
        native_family.install_guards,
        native_family.execution_guards,
        native_family.report_guards,
    ):
        with pytest.raises(ValueError, match="native_guard_policy"):
            operation(object(), family)


@pytest.mark.parametrize("auto_mode,error", [(None, "auto_fp16_mode"), ("native_fp16", "native FP16")])
def test_incomplete_auto_spec_fails_even_with_cached_mode(monkeypatch, auto_mode, error):
    runtime = AdaptiveRuntimeCapabilitySpec(supported=True, auto_fp16_mode=auto_mode)
    family = _register(monkeypatch, runtime)
    for cached in (
        {},
        {"adaptive_resolved_mode": auto_mode or "fp16_fp32", "adaptive_candidate": "fp16"},
    ):
        args = SimpleNamespace(model_family=family, adaptive_precision="auto", mixed_precision="fp16", **cached)
        assert error in training_config.configuration_errors(args)[0]
        with pytest.raises(ValueError, match=error):
            training_config.resolved_mode(args)
        with pytest.raises(ValueError, match=error):
            precision.resolve_adaptive_precision(args, get_capability=(7, 0))


def test_krea2_native_restrictions():
    config = {
        "model_family": "krea2",
        "adaptive_precision": "auto",
        "adaptive_resolved_mode": "native_fp16",
        "mixed_precision": "fp16",
        "pipeline_parallel": True,
        "adaptive_oom_retry": True,
        "seed": 1,
    }
    assert native_precision.configuration_errors(config)[:3] == [
        "Krea-2 native FP16 requires explicit adaptive_precision='native_fp16'",
        "Krea-2 native FP16 startup OOM retry is not yet supported",
        "Krea-2 native FP16 does not support pipeline_parallel",
    ]
    with pytest.raises(ValueError, match="official checkpoint structure"):
        native_family.install_guards(object(), "krea2_raw")
    with pytest.raises(ValueError, match="official structure required"):
        native_family.execution_guards(object(), "krea2_raw")


def test_native_guards_follow_policy_not_family_name(monkeypatch):
    runtime = replace(
        MODEL_FAMILY_REGISTRY["anima"].adaptive_runtime,
        fp32_buffer_names=frozenset({"custom_buffer"}),
    )
    family = _register(monkeypatch, runtime)
    assert native_family.fp32_buffers(family) == frozenset({"custom_buffer"})
    args = SimpleNamespace(model_family=family, adaptive_precision="auto", mixed_precision="fp16")
    assert training_config.resolved_mode(args) == "native_fp16"
    assert precision.resolve_adaptive_precision(args, get_capability=(7, 0)) == "native_fp16"
    blocks = [SimpleNamespace(gradient_checkpointing=True) for _ in range(28)]
    model = SimpleNamespace(blocks=blocks, final_layer=SimpleNamespace())

    def enable():
        for layer in [*blocks, model.final_layer]:
            layer.fp32_residual = True

    model.enable_fp32_residual = enable
    native_family.install_guards(model, family)
    assert native_family.execution_guards(model, family) == {
        "blocks": 28,
        "fp32_residual": True,
    }
    assert native_family.report_guards(model, family)["blocks_enabled"] == 28
    blocks[0].gradient_checkpointing = False
    with pytest.raises(ValueError, match="full checkpoint policy drifted"):
        native_family.execution_guards(model, family)
    model.final_layer.fp32_residual = False
    with pytest.raises(ValueError, match="residual guards missing"):
        native_family.execution_guards(model, family)
