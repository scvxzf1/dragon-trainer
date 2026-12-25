"""Registry and lazy plugin contracts that run without model dependencies."""

import json
import subprocess
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest

from library.models import family_plugins
from library.models.family_registry import (
    MODEL_FAMILY_REGISTRY,
    ModelFamilyHandlerError,
    get_family_plugin,
    get_model_family_spec,
    model_family_capability_catalog,
)


def test_registry_and_catalog_do_not_import_torch_or_plugins():
    code = """
import sys

class BlockRuntimeImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {"torch", "safetensors"} or fullname.endswith(".plugin"):
            raise AssertionError(f"unexpected runtime import: {fullname}")

sys.meta_path.insert(0, BlockRuntimeImports())
from library.models.family_registry import model_family_capability_catalog
assert model_family_capability_catalog()
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True, timeout=15)


def _unexpected_call(*args, **kwargs):
    pytest.fail("Loading a plugin must not execute its hooks")


def _install_plugin(monkeypatch, spec):
    module = ModuleType(spec.plugin_module)
    module.PLUGIN = SimpleNamespace(
        family=spec.name,
        text_preprocess_spec=family_plugins.TextPreprocessSpec(runner="module"),
        build_tokenize_strategy=_unexpected_call,
        build_text_encoding_strategy=_unexpected_call,
        build_latent_cache_strategy=_unexpected_call,
        build_text_cache_strategy=_unexpected_call,
        encode_vae=_unexpected_call,
        load_preprocess_vae=_unexpected_call,
        compute_noise_pred_and_target=_unexpected_call,
        sample_sigmas=_unexpected_call,
        prepare_conditions=_unexpected_call,
        forward_velocity_4d=_unexpected_call,
        build_inference_runner=_unexpected_call,
        decode_preview_samples=_unexpected_call,
        decode_pending_samples=_unexpected_call,
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(family_plugins, "_PLUGINS", {})
    return module.PLUGIN


@pytest.mark.parametrize(
    ("family", "module_name"),
    [
        ("anima", "library.anima.plugin"),
        ("krea2_raw", "library.models.krea2_raw.plugin"),
        ("z_image", "library.models.z_image.plugin"),
        ("qwen_image_2_1", "library.models.qwen_image_2_1.plugin"),
        ("moss_image", "library.models.moss_image.plugin"),
    ],
)
def test_registered_plugin_uses_spec_module(monkeypatch, family, module_name):
    spec = get_model_family_spec(family)
    assert spec.plugin_module == module_name
    plugin = _install_plugin(monkeypatch, spec)
    assert get_family_plugin(family) is plugin

    # A fresh lookup must honor a changed spec even for a built-in family.
    redirected = replace(spec, plugin_module=f"redirected_{family}_plugin")
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, family, redirected)
    replacement = _install_plugin(monkeypatch, redirected)
    assert get_family_plugin(family) is replacement


def test_capability_catalog_exposes_json_safe_task_and_inference_fields():
    rows = json.loads(json.dumps(model_family_capability_catalog()))
    catalog = {row["name"]: row for row in rows}
    for family, spec in MODEL_FAMILY_REGISTRY.items():
        assert catalog[family]["training_task_key"] == spec.training_task_key
        assert catalog[family]["supported_inference_option_groups"] == sorted(
            spec.supported_inference_option_groups
        )


@pytest.fixture
def sixth_family(monkeypatch):
    spec = replace(
        get_model_family_spec("z_image"),
        name="sixth",
        display_name="Sixth",
        aliases=frozenset({"sixth"}),
        plugin_module="synthetic_sixth_plugin",
        training_task_key="sixth_task",
        supported_inference_option_groups=frozenset({"reference", "control"}),
    )
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, spec.name, spec)
    return spec, _install_plugin(monkeypatch, spec)


def test_sixth_family_is_discovered_and_cached_hooks_are_revalidated(sixth_family):
    spec, plugin = sixth_family
    catalog = {row["name"]: row for row in model_family_capability_catalog()}
    assert catalog[spec.name]["training_task_key"] == "sixth_task"
    assert catalog[spec.name]["supported_inference_option_groups"] == ["control", "reference"]
    assert get_family_plugin(spec.name) is plugin

    del plugin.forward_velocity_4d
    with pytest.raises(family_plugins.FamilyPluginContractError, match="forward_velocity_4d"):
        get_family_plugin(spec.name)


@pytest.mark.parametrize("cached", [False, True])
def test_missing_module_fails_before_import_or_cache_lookup(monkeypatch, sixth_family, cached):
    spec, plugin = sixth_family
    if cached:
        assert get_family_plugin(spec.name) is plugin
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, spec.name, replace(spec, plugin_module=None))
    monkeypatch.setattr(family_plugins, "importlib", SimpleNamespace(import_module=_unexpected_call))
    with pytest.raises(ModelFamilyHandlerError, match="plugin_module.*sixth"):
        get_family_plugin(spec.name)
