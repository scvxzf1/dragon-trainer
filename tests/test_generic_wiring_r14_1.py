"""Family coverage for standalone LoRA and prequantized training policies."""

from dataclasses import replace

import pytest

from library.models import family_registry
from library.quantization import policy

FAMILIES = family_registry.known_model_families()


@pytest.mark.parametrize("family", FAMILIES)
def test_default_lora_targets(family):
    from library.inference.plain_lora import _default_unet_target_replace_modules

    expected = {
        "anima": None,
        "krea2_raw": None,
        "z_image": ["ZImageTransformerBlock"],
        "qwen_image_2_1": ["QwenImage21TransformerBlock"],
        "moss_image": ["_Block"],
    }
    assert _default_unet_target_replace_modules(family) == expected[family]


@pytest.mark.parametrize("family", FAMILIES)
def test_static_mlp_paths(family):
    root = family_registry.get_model_family_spec(family).topology.block_container
    standard = {
        "anima": ("mlp.layer1", "mlp.layer2"),
        "krea2_raw": ("mlp.gate", "mlp.up", "mlp.down"),
        "z_image": ("feed_forward.w1", "feed_forward.w2", "feed_forward.w3"),
        "qwen_image_2_1": ("img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out"),
        "moss_image": ("proj.ffn_up_gate", "proj.ffn_down"),
    }[family]
    extra = ("img_mlp.gate_up",) if family == "qwen_image_2_1" else ()
    assert policy._extra_mlp_paths(family) == extra
    paths = [f"{root}.0.{name}" for name in (*standard, "img_mlp.gate_up", "attn.q")]
    expected = tuple(sorted(f"{root}.0.{name}" for name in (*standard, *extra)))
    assert policy.static_scope_candidates(paths, family, "main-mlp") == expected
    assert policy.static_scope_candidates(paths, family, "main-blocks") == tuple(
        sorted(paths)
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_training_projection_checks(family):
    from library.quantization import training

    args = {
        "gradient_checkpointing": True,
        "qwen_fused_projections": "on",
        "qwen_saved_projection_blocks": 1,
        "qwen_projection_budget_mib": 64,
        "qwen_segmented_training": True,
        "qwen_nf4_compile_experiment": True,
    }
    mixed_errors = []
    qtip_errors = []
    if family == "qwen_image_2_1":
        mixed_errors = [
            "qwen_fused_projections=off",
            "qwen_saved_projection_blocks disabled",
            "qwen_projection_budget_mib disabled",
            "qwen_segmented_training disabled",
        ]
        qtip_errors = [*mixed_errors, "qwen_nf4_compile_experiment disabled"]
    elif family == "anima":
        qtip_errors = ["supported QTIP runtime family (got 'anima')"]
    assert training.mixed_nf4_training_errors(family, args) == mixed_errors
    assert training.qtip_training_errors(family, args) == qtip_errors


@pytest.mark.parametrize("off", [None, "", "OFF"])
def test_qwen_disabled_projections(off):
    from library.quantization import training

    args = {"gradient_checkpointing": True, "qwen_fused_projections": off}
    assert training.mixed_nf4_training_errors("qwen_image_2_1", args) == []
    assert training.qtip_training_errors("qwen_image_2_1", args) == []


@pytest.fixture(params=["unknown", "sixth_family", "anima"])
def unhandled_family(request, monkeypatch):
    if request.param == "unknown":
        return "sixth_family", "sixth_family"
    # A missing handler must block even known families. Keep the original registry intact.
    registry = family_registry.MODEL_FAMILY_REGISTRY
    sixth = replace(registry["anima"], name="sixth_family", aliases=frozenset())
    monkeypatch.setattr(
        family_registry, "MODEL_FAMILY_REGISTRY", {**registry, sixth.name: sixth}
    )
    return request.param, "missing=sixth_family"


def test_lora_rejects_unhandled_family(unhandled_family):
    from library.inference.plain_lora import _default_unet_target_replace_modules

    family, match = unhandled_family
    with pytest.raises(family_registry.ModelFamilyHandlerError, match=match):
        _default_unet_target_replace_modules(family)


@pytest.mark.parametrize("scope", ["main-mlp", "main-blocks", "all-linear"])
def test_static_scope_rejects_unregistered_and_reads_registry_for_sixth_family(monkeypatch, scope):
    with pytest.raises(family_registry.ModelFamilyHandlerError, match="Unknown model_family"):
        policy.static_scope_candidates([], "unregistered_family", scope)
    sixth = replace(family_registry.MODEL_FAMILY_REGISTRY["anima"], name="sixth_family")
    monkeypatch.setitem(family_registry.MODEL_FAMILY_REGISTRY, sixth.name, sixth)
    assert policy.static_scope_candidates([], sixth.name, scope) == ()


def test_training_rejects_unhandled_family(unhandled_family):
    from library.quantization import training

    family, match = unhandled_family
    for check in (training.mixed_nf4_training_errors, training.qtip_training_errors):
        with pytest.raises(family_registry.ModelFamilyHandlerError, match=match):
            check(family, {"gradient_checkpointing": True})
