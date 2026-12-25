"""R32 contract tests for the bootstrap helper split."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

import library.training.bootstrap as bootstrap
import library.training.bootstrap_helpers as helpers
from library.training.bootstrap import TrainingBootstrap


REEXPORTED_HELPERS = (
    "_anima_lora_target_kwargs",
    "_krea2_lora_target_kwargs",
    "_z_image_lora_target_kwargs",
    "_moss_lora_target_kwargs",
    "_qwen_image_2_1_lora_target_kwargs",
    "_validate_lora_target_defaults",
)


@pytest.mark.parametrize("name", REEXPORTED_HELPERS)
def test_bootstrap_reexports_moved_lora_helpers(name):
    assert getattr(bootstrap, name) is getattr(helpers, name)


def test_helper_reuses_bootstrap_logger_identity():
    assert helpers.logger is bootstrap.logger


def test_delegated_static_methods_keep_helper_signatures():
    for name in (
        "maybe_enable_qtip_block_swap",
        "apply_train_batch_size_to_user_config",
        "validate_qwen_dataset_config",
        "maybe_enable_fp32_residual",
        "maybe_enable_nf4_dir1",
        "maybe_enable_krea2_attn_fp16",
        "maybe_apply_convrot_base",
        "maybe_apply_jetfire_base",
        "maybe_apply_fp8_base",
        "should_auto_enable_lora_fp32_compute",
    ):
        assert inspect.signature(getattr(TrainingBootstrap, name)) == inspect.signature(
            getattr(helpers, name)
        )


@pytest.mark.parametrize(
    ("method_name", "helper_name", "args", "kwargs"),
    [
        (
            "maybe_enable_qtip_block_swap",
            "maybe_enable_qtip_block_swap",
            (object(),),
            {"unet": object()},
        ),
        (
            "apply_train_batch_size_to_user_config",
            "apply_train_batch_size_to_user_config",
            ({}, object()),
            {},
        ),
        ("validate_qwen_dataset_config", "validate_qwen_dataset_config", (object(), {}), {}),
        (
            "maybe_enable_fp32_residual",
            "maybe_enable_fp32_residual",
            (object(), object()),
            {"anima_cls": object},
        ),
        (
            "maybe_enable_nf4_dir1",
            "maybe_enable_nf4_dir1",
            (object(),),
            {"device": object()},
        ),
        (
            "maybe_enable_krea2_attn_fp16",
            "maybe_enable_krea2_attn_fp16",
            (object(),),
            {"device": object()},
        ),
        (
            "maybe_apply_convrot_base",
            "maybe_apply_convrot_base",
            (object(), object()),
            {"unet": object()},
        ),
        (
            "maybe_apply_jetfire_base",
            "maybe_apply_jetfire_base",
            (object(), object()),
            {"unet": object(), "accelerator": object()},
        ),
        (
            "maybe_apply_fp8_base",
            "maybe_apply_fp8_base",
            (object(), object()),
            {"unet": object(), "accelerator": object()},
        ),
        (
            "should_auto_enable_lora_fp32_compute",
            "should_auto_enable_lora_fp32_compute",
            (object(), object(), {}),
            {},
        ),
    ],
)
def test_training_bootstrap_static_entry_delegates_to_helper(
    monkeypatch, method_name, helper_name, args, kwargs
):
    marker = object()
    seen = {}

    def fake_helper(*received_args, **received_kwargs):
        seen["args"] = received_args
        seen["kwargs"] = received_kwargs
        return marker

    monkeypatch.setattr(helpers, helper_name, fake_helper)

    assert getattr(TrainingBootstrap, method_name)(*args, **kwargs) is marker
    assert seen == {"args": args, "kwargs": kwargs}


def test_lora_target_validation_keeps_family_contract():
    assert helpers._anima_lora_target_kwargs() == {}
    helpers._validate_lora_target_defaults("anima", {})
    helpers._validate_lora_target_defaults(
        "krea2_raw", {"unet_target_replace_modules": "['Linear']"}
    )
    helpers._validate_lora_target_defaults(
        "z_image", {"unet_target_replace_modules": "Attention"}
    )

    with pytest.raises(ValueError, match="must provide non-empty"):
        helpers._validate_lora_target_defaults("moss_image", {})


def test_batch_size_helper_preserves_in_place_update():
    user_config = {"datasets": [{"batch_size": 1}, {"subsets": []}]}

    TrainingBootstrap.apply_train_batch_size_to_user_config(
        user_config, SimpleNamespace(train_batch_size=3)
    )

    assert [dataset["batch_size"] for dataset in user_config["datasets"]] == [3, 3]
