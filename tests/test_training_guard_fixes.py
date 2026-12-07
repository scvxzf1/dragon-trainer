"""Regression tests for over-defensive compatibility and checkpoint cadence guards."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from library.training.checkpoints import CheckpointSaver
from library.training.compat_matrix import check_training_compat
from library.training.bootstrap import TrainingBootstrap
from library.datasets.dataset_cache import DatasetCacheMixin
from library.training.extra_args import assert_training_extra_args


def _moss_base(**overrides):
    config = {
        "model_family": "moss_image",
        "mixed_precision": "bf16",
        "base_compute": "bf16",
        "moss_te_quantization": "nf4",
        "attn_mode": "torch",
        "selective_checkpoint": "off",
        "adaptive_precision": "off",
        "timestep_sampling": "uniform",
        "weighting_scheme": "none",
        "loss_type": "l2",
        "sampler": "default",
        "sample_sampler": "euler",
        "block_swap_transfer_dtype": "bf16",
        "gradient_checkpointing": True,
        "network_train_unet_only": True,
        "use_vae_cache": True,
        "use_text_cache": True,
        "discrete_flow_shift": 1.0,
        "max_token_length": 4096,
        "blocks_to_swap": 0,
        "min_snr_gamma": 5.0,
        "p2_gamma": 1.0,
    }
    config.update(overrides)
    return config


def test_moss_compat_ignores_unused_loss_weighting_gammas_when_none():
    report = check_training_compat(_moss_base())
    codes = {issue.code for issue in report.errors}
    assert "moss_image_min_snr_gamma" not in codes
    assert "moss_image_p2_gamma" not in codes

    snr_report = check_training_compat(_moss_base(weighting_scheme="min_snr"))
    assert "moss_image_min_snr_gamma" in {issue.code for issue in snr_report.errors}

    p2_report = check_training_compat(_moss_base(weighting_scheme="p2"))
    assert "moss_image_p2_gamma" in {issue.code for issue in p2_report.errors}


def test_moss_sigma_range_and_swap_checkpointing_contract():
    assert not check_training_compat(_moss_base(t_min=0.1, t_max=0.9)).errors
    assert not check_training_compat(_moss_base(t_min=None, t_max="")).errors
    assert "moss_image_t_min/t_max" in {
        issue.code for issue in check_training_compat(_moss_base(t_min=0.8, t_max=0.2)).errors
    }
    assert "moss_image_t_min/t_max" in {
        issue.code for issue in check_training_compat(_moss_base(t_max=1.5)).errors
    }
    assert not check_training_compat(
        _moss_base(blocks_to_swap=0, gradient_checkpointing=False)
    ).errors
    assert "moss_image_gradient_checkpointing" in {
        issue.code for issue in check_training_compat(
            _moss_base(blocks_to_swap=4, gradient_checkpointing=False)
        ).errors
    }


def test_convrot_dora_guard_parses_boolean_and_top_level_flags(monkeypatch):
    from library.runtime.convrot import apply

    monkeypatch.setattr(
        apply,
        "apply_convrot_to_lora_network",
        lambda *args, **kwargs: SimpleNamespace(
            group_size=256, patched_count=0, skipped_count=0, min_in_features=0,
            largest_in_features_only=False, large_layer_mode=None,
        ),
    )
    base = dict(base_compute="w8a16_convrot", network_args=["dora_wd=False"])
    assert TrainingBootstrap.maybe_apply_convrot_base(SimpleNamespace(**base), object())
    for updates in (
        {"network_args": ["dora_wd=True"]},
        {"network_args": [], "dora_wd": True},
    ):
        with pytest.raises(ValueError, match="ConvRot is not supported with DoRA"):
            TrainingBootstrap.maybe_apply_convrot_base(
                SimpleNamespace(**{**base, **updates}), object()
            )


def test_text_encoder_cache_allows_tag_dropout_only_with_shuffled_variants():
    class Dataset(DatasetCacheMixin):
        def __init__(self, *, caption_dropout_rate=0, caption_tag_dropout_rate=0, token_warmup_step=0):
            self.subsets = [SimpleNamespace(
                caption_dropout_rate=caption_dropout_rate,
                caption_tag_dropout_rate=caption_tag_dropout_rate,
                token_warmup_step=token_warmup_step,
            )]

    def check(dataset, shuffled=False):
        args = SimpleNamespace(
            cache_text_encoder_outputs_to_disk=False,
            cache_text_encoder_outputs=True,
            network_train_unet_only=True,
            cache_llm_adapter_outputs=False,
            network_args=None,
            selective_checkpoint="off",
            selective_checkpoint_blocks="",
            block_swap_transfer_dtype="bf16",
            block_swap_restore_mode="slab",
            model_family="anima",
            use_shuffled_caption_variants=shuffled,
        )
        group = SimpleNamespace(
            datasets=[dataset],
            is_text_encoder_output_cacheable=dataset.is_text_encoder_output_cacheable,
            verify_bucket_reso_steps=lambda _align: None,
        )
        return assert_training_extra_args(args, group, None)

    assert check(Dataset(caption_dropout_rate=0.1)) is None
    with pytest.raises(AssertionError):
        check(Dataset(caption_tag_dropout_rate=0.2))
    assert check(Dataset(caption_tag_dropout_rate=0.2), shuffled=True) is None
    with pytest.raises(AssertionError):
        check(Dataset(token_warmup_step=10), shuffled=True)


def test_checkpoint_saver_treats_non_positive_intervals_as_disabled(tmp_path):
    for interval in (0, -1):
        args = SimpleNamespace(
            save_every_n_steps=interval,
            save_every_n_epochs=interval,
            save_model_as="safetensors",
            save_state=False,
            output_dir=str(tmp_path),
            output_name="demo",
        )
        accelerator = SimpleNamespace(
            wait_for_everyone=MagicMock(),
            is_main_process=True,
            register_save_state_pre_hook=MagicMock(),
            register_load_state_pre_hook=MagicMock(),
        )
        saver = CheckpointSaver(
            args=args,
            accelerator=accelerator,
            save_dtype=None,
            metadata={},
            minimum_metadata={},
            get_sai_model_spec_fn=lambda _args: {},
            current_epoch=SimpleNamespace(value=0),
            current_step=SimpleNamespace(value=0),
        )
        saver.save = MagicMock()

        saver.maybe_save_step(network=None, global_step=1, epoch=0)
        saver.maybe_save_epoch(network=None, global_step=1, epoch=0, num_train_epochs=1)

        saver.save.assert_not_called()
        accelerator.wait_for_everyone.assert_not_called()
