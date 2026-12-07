"""Regression tests for over-defensive compatibility and checkpoint cadence guards."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from library.training.checkpoints import CheckpointSaver
from library.training.compat_matrix import check_training_compat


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
