from __future__ import annotations

import json
from dataclasses import replace

import pytest

from library.models.family_registry import (
    MODEL_FAMILY_REGISTRY,
    ModelFamilyHandlerError,
    TextCacheSpec,
    get_model_family_spec,
)
from library.training import preview_spec, text_encoder_cache
from library.training.auto_block_swap import capacity, probe

FAMILIES = tuple(MODEL_FAMILY_REGISTRY)


def _register_sixth_family(monkeypatch):
    spec = replace(
        get_model_family_spec("krea2_raw"),
        name="sixth_family",
        display_name="Sixth Family",
        aliases=frozenset({"sixth_family"}),
        text_cache=TextCacheSpec("_sixth_te.safetensors", "sixth_te_v1"),
    )
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, spec.name, spec)


@pytest.mark.parametrize(
    ("helper", "handlers"),
    [
        (preview_spec._preview_validator_for, preview_spec._PREVIEW_VALIDATORS),
        (
            text_encoder_cache._text_encoder_cache_spec_for,
            text_encoder_cache._TEXT_ENCODER_CACHE_SPECS,
        ),
        (capacity._preload_capacity_handler_for, capacity._PRELOAD_CAPACITY_HANDLERS),
        (probe._caption_dropout_allowed, probe._ALLOW_CAPTION_DROPOUT_IN_PROBE),
    ],
)
def test_dispatch_tables_cover_registered_families_and_reject_sixth(
    monkeypatch, helper, handlers
):
    assert set(handlers) == set(FAMILIES)
    for family in FAMILIES:
        helper(family)

    _register_sixth_family(monkeypatch)
    with pytest.raises(ModelFamilyHandlerError, match="missing=sixth_family"):
        helper("sixth_family")


@pytest.mark.parametrize("raw_family", [None, "missing"])
def test_preview_file_defaults_missing_or_none_family_to_anima(tmp_path, raw_family):
    prompt_path = tmp_path / "prompts.json"
    prompt_path.write_text(json.dumps([{"prompt": "test"}]), encoding="utf-8")
    config = {"sample_at_first": True, "sample_prompts": str(prompt_path)}
    if raw_family != "missing":
        config["model_family"] = raw_family

    preview_spec.validate_preview_file(config)


@pytest.mark.parametrize("raw_family", ["", "   "])
def test_preview_file_rejects_explicit_blank_family(tmp_path, raw_family):
    prompt_path = tmp_path / "prompts.json"
    prompt_path.write_text(json.dumps([{"prompt": "test"}]), encoding="utf-8")

    with pytest.raises(ValueError, match=r"model_family must be one of"):
        preview_spec.validate_preview_file(
            {
                "sample_at_first": True,
                "sample_prompts": str(prompt_path),
                "model_family": raw_family,
            }
        )


def test_moss_and_qwen_preview_validation_parity():
    with pytest.raises(ValueError, match="MOSS-Image 采样宽高须为正整数且为 16 的倍数"):
        preview_spec.validate_preview_prompt(
            {"prompt": "test", "width": 15}, "moss_image"
        )
    with pytest.raises(ValueError, match="Qwen 采样宽高须为 64..2048 范围内的 32 倍数"):
        preview_spec.validate_preview_prompt(
            {"prompt": "test", "width": 63}, "qwen_image_2_1"
        )
    with pytest.raises(ValueError, match="Qwen Image 2.1 采样仅支持 Euler"):
        preview_spec.validate_preview_prompt(
            {"prompt": "test", "sample_sampler": "heun"}, "qwen_image_2_1"
        )


def test_text_encoder_cache_capability_and_guard_policy():
    expected = {
        "anima": ("cache", False),
        "krea2_raw": ("cache", False),
        "z_image": ("cache", False),
        "qwen_image_2_1": ("qwen_preview_text", True),
        "moss_image": ("cache", False),
    }
    actual = {
        family: (
            text_encoder_cache._text_encoder_cache_spec_for(family).capability,
            text_encoder_cache._text_encoder_cache_spec_for(family).distributed_guard,
        )
        for family in FAMILIES
    }
    assert actual == expected


def test_capacity_policy_preserves_supported_and_unsupported_families():
    for family in FAMILIES:
        handler = capacity._preload_capacity_handler_for(family)
        spec = get_model_family_spec(family)
        if spec.topology.supports_adaptive_swap_capacity:
            assert handler is not capacity._unsupported_capacity
        else:
            with pytest.raises(ValueError, match="does not support"):
                handler(None, family, spec)


def test_probe_caption_dropout_policy_preserves_family_behavior():
    assert {family: probe._caption_dropout_allowed(family) for family in FAMILIES} == {
        "anima": True,
        "krea2_raw": False,
        "z_image": False,
        "qwen_image_2_1": False,
        "moss_image": False,
    }
