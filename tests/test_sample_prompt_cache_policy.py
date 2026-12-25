from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from library.models.family_registry import (
    MODEL_FAMILY_REGISTRY,
    ModelFamilyHandlerError,
)
from library.training import sample_prompt_cache as cache


@pytest.fixture
def load_cache(monkeypatch):
    loader = Mock(return_value=([{"prompt": "test"}], {"test": (object(),)}))
    monkeypatch.setattr(cache, "load_sample_prompt_cache", loader)
    return loader


def test_restore_policies_cover_all_families():
    policies = cache.SAMPLE_PROMPT_CACHE_RESTORE_POLICIES
    assert policies.keys() == MODEL_FAMILY_REGISTRY.keys()
    assert policies == {
        "anima": True,
        "krea2_raw": True,
        "z_image": True,
        "qwen_image_2_1": False,
        "moss_image": True,
    }


def test_qwen_skips_text_only_cache(load_cache):
    trainer = SimpleNamespace()
    args = SimpleNamespace(model_family="qwen_image_2_1")
    assert cache.restore_sample_prompt_cache(trainer, args) is False
    load_cache.assert_not_called()
    assert vars(trainer) == {}


@pytest.mark.parametrize("family", ["anima", "krea2_raw", "z_image", "moss_image"])
def test_text_cache_hit_restores_trainer(family, load_cache):
    trainer = SimpleNamespace()
    args = SimpleNamespace(model_family=family)
    assert cache.restore_sample_prompt_cache(trainer, args, cache_root="cache") is True
    load_cache.assert_called_once_with(args, cache_root="cache")
    assert trainer.sample_prompts_snapshot is load_cache.return_value[0]
    assert trainer.sample_prompts_te_outputs is load_cache.return_value[1]


def test_text_cache_miss_leaves_trainer_unchanged(load_cache):
    load_cache.return_value = None
    trainer = SimpleNamespace()
    args = SimpleNamespace(model_family="krea2")
    assert cache.restore_sample_prompt_cache(trainer, args) is False
    load_cache.assert_called_once_with(args, cache_root=None)
    assert vars(trainer) == {}


def test_unknown_family_rejected_before_cache_lookup(load_cache):
    args = SimpleNamespace(model_family="sixth_family")
    with pytest.raises(ModelFamilyHandlerError, match="sixth_family"):
        cache.restore_sample_prompt_cache(SimpleNamespace(), args)
    load_cache.assert_not_called()


@pytest.mark.parametrize("family", ["sixth_family", "anima"])
def test_missing_restore_policy_blocks_dispatch(monkeypatch, family, load_cache):
    spec = replace(
        MODEL_FAMILY_REGISTRY["anima"], name="sixth_family", aliases=frozenset()
    )
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, spec.name, spec)
    args = SimpleNamespace(model_family=family)
    with pytest.raises(ModelFamilyHandlerError, match="missing=sixth_family"):
        cache.restore_sample_prompt_cache(SimpleNamespace(), args)
    load_cache.assert_not_called()
