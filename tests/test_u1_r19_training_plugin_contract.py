from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from library.inference import plain_lora
from library.models import family_plugins, family_registry
from library.models.family_registry import MODEL_FAMILY_REGISTRY, ModelFamilyHandlerError


def test_all_registered_families_provide_training_plugin_capability():
    for family in MODEL_FAMILY_REGISTRY:
        plugin = family_plugins.get_family_plugin(family, capability="training")
        assert callable(plugin.load_text_encoder)
        assert callable(plugin.load_vae)
        assert callable(plugin.default_lora_target_kwargs)


def test_plain_lora_targets_match_all_five_families():
    assert plain_lora._default_unet_target_replace_modules("anima") is None
    assert plain_lora._default_unet_target_replace_modules("krea2_raw") is None
    for fam in ("z_image", "qwen_image_2_1", "moss_image"):
        targets = plain_lora._default_unet_target_replace_modules(fam)
        assert isinstance(targets, list) and targets


def test_synthetic_sixth_family_training_capability_wires_and_fails_closed(monkeypatch):
    sixth = replace(
        MODEL_FAMILY_REGISTRY["anima"],
        name="sixth_train_family",
        plugin_module="tests.fake_sixth_train_plugin",
    )
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, sixth.name, sixth)
    stub = SimpleNamespace(
        family=sixth.name,
        load_text_encoder=lambda args, dtype: "te",
        load_vae=lambda args, dtype: "vae",
        default_lora_target_kwargs=lambda: {"unet_target_replace_modules": ["FakeBlock"]},
    )
    monkeypatch.setitem(family_plugins._PLUGINS, sixth.name, stub)
    assert plain_lora._default_unet_target_replace_modules(sixth.name) == ["FakeBlock"]

    monkeypatch.setitem(family_plugins._PLUGINS, sixth.name, SimpleNamespace(family=sixth.name))
    with pytest.raises(ModelFamilyHandlerError):
        plain_lora._default_unet_target_replace_modules(sixth.name)
