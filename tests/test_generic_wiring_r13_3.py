"""Family dispatch at the PP, caption dropout, CMMD and preview boundaries."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from library.models import family_registry
from library.models.pipeline_parallel import validate_pipeline_parallel_config
from library.training import extra_args, train_session, validation

FAMILIES = ("anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image")


@pytest.mark.parametrize("fields", [{}, {"model_family": None}])
def test_pp_defaults_to_anima_only_for_unset_family(fields):
    config = {"pipeline_parallel": True, **fields}
    assert validate_pipeline_parallel_config(config).enabled
    config["pipeline_parallel_blocks_to_swap"] = 1
    with pytest.raises(ValueError, match="model_family='anima'"):
        validate_pipeline_parallel_config(config)


@pytest.mark.parametrize("family", ["", " \t ", "unregistered"])
def test_pp_rejects_invalid_explicit_family(family):
    with pytest.raises(ValueError, match="pipeline_parallel model_family"):
        validate_pipeline_parallel_config(
            SimpleNamespace(pipeline_parallel=True, model_family=family)
        )


def test_pp_swap_diagnostic_tracks_registry(monkeypatch):
    config = {"pipeline_parallel": True, "pipeline_parallel_blocks_to_swap": 1}
    with pytest.raises(ValueError, match="krea2/krea2_raw.*or use krea2_raw"):
        validate_pipeline_parallel_config(config)

    registry = family_registry.MODEL_FAMILY_REGISTRY.copy()
    registry["krea2_raw"] = replace(registry["krea2_raw"], pipeline_parallel=None)
    monkeypatch.setattr(family_registry, "MODEL_FAMILY_REGISTRY", registry)
    with pytest.raises(ValueError, match="not implemented for any registered family"):
        validate_pipeline_parallel_config(config)

    for family in ("z_image", "moss_image"):
        spec = registry[family]
        registry[family] = replace(
            spec,
            pipeline_parallel=replace(
                spec.pipeline_parallel, supports_stage_block_swap=True
            ),
        )
    with pytest.raises(ValueError, match="pipeline_parallel_blocks_to_swap") as exc:
        validate_pipeline_parallel_config(config)
    message = str(exc.value)
    assert "z_image" in message and "moss_image" in message
    assert "krea2" not in message and "qwen" not in message


def _dataset_group(rate):
    subset = SimpleNamespace(caption_dropout_rate=rate)
    return SimpleNamespace(
        datasets=[SimpleNamespace(subsets=[subset])], verify_bucket_reso_steps=Mock()
    )


def _check_dropout(family, train_rate=0.2, val_rate=0.0):
    args = SimpleNamespace(
        model_family=family,
        cache_text_encoder_outputs_to_disk=False,
        cache_text_encoder_outputs=False,
        network_train_unet_only=True,
    )
    compat = SimpleNamespace(warnings=(), errors=(), mutations=())
    with (
        patch.object(extra_args, "check_training_compat", return_value=compat),
        patch.object(extra_args, "apply_training_compat_mutations"),
    ):
        extra_args.assert_training_extra_args(
            args, _dataset_group(train_rate), _dataset_group(val_rate)
        )
    return args.model_family


@pytest.mark.parametrize("family", FAMILIES)
def test_caption_dropout_policy(family):
    if family == "z_image":
        with pytest.raises(ValueError, match="Z-Image caption dropout"):
            _check_dropout(family)
    else:
        assert _check_dropout(family) == family


def test_z_image_dropout_checks_validation_subsets_and_accepts_zero():
    assert _check_dropout("zimage", train_rate=0) == "z_image"
    with pytest.raises(ValueError, match="caption_dropout_rate=0"):
        _check_dropout("zimage", train_rate=0, val_rate=0.1)


@pytest.mark.parametrize("family", (*FAMILIES, "qwen21"))
def test_cmmd_support(family):
    args = SimpleNamespace(model_family=family)
    assert validation.is_cmmd_supported_family(args) is (family == "anima")


@pytest.mark.parametrize("fields", [{}, {"model_family": None}])
def test_cmmd_defaults_to_anima_for_unset_family(fields):
    assert validation.is_cmmd_supported_family(SimpleNamespace(**fields)) is True


@pytest.mark.parametrize("family", ["", " \t "])
def test_cmmd_rejects_blank_family(family):
    with pytest.raises(ValueError, match="model_family"):
        validation.is_cmmd_supported_family(SimpleNamespace(model_family=family))


@pytest.mark.parametrize("family", (*FAMILIES, "qwen21", " QWEN_IMAGE_21 "))
def test_preview_references_only_for_qwen(monkeypatch, family):
    cache = Mock()
    monkeypatch.setitem(
        sys.modules,
        "library.models.qwen_image_2_1.preview_conditions",
        SimpleNamespace(cache_preview_references=cache),
    )
    args = SimpleNamespace(model_family=family)
    trainer, accelerator, vae = object(), object(), object()
    train_session._cache_preview_references(trainer, args, accelerator, vae)
    if family in ("qwen_image_2_1", "qwen21", " QWEN_IMAGE_21 "):
        cache.assert_called_once_with(trainer, args, accelerator, vae)
    else:
        cache.assert_not_called()


@pytest.mark.parametrize("registered", [False, True])
def test_training_dispatch_rejects_unknown_and_unhandled_families(
    monkeypatch, registered
):
    family = "synthetic_sixth"
    error = ValueError
    if registered:
        registry = family_registry.MODEL_FAMILY_REGISTRY.copy()
        registry[family] = replace(
            registry["anima"], name=family, aliases=frozenset({family})
        )
        monkeypatch.setattr(family_registry, "MODEL_FAMILY_REGISTRY", registry)
        error = family_registry.ModelFamilyHandlerError

    args = SimpleNamespace(model_family=family)
    with pytest.raises(error, match=family):
        _check_dropout(family)
    with pytest.raises(error, match=family):
        validation.is_cmmd_supported_family(args)
    with pytest.raises(error, match=family):
        train_session._cache_preview_references(None, args, None, None)
