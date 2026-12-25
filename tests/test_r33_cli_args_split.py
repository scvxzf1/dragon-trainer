"""Regression coverage for the training CLI verification split."""

import argparse
import logging
from importlib import import_module
from unittest.mock import Mock

import pytest

from library import training
from library.training import cli_args, cli_args_verification


def test_training_and_cli_reexport_the_same_functions():
    config_cli = import_module("library.config.cli_args")
    for name in (
        "get_sanitized_config_or_none",
        "verify_command_line_training_args",
        "enable_high_vram",
        "verify_training_args",
        "add_dataset_arguments",
        "add_sd_saving_arguments",
    ):
        assert name in training.__all__
        assert (
            getattr(training, name)
            is getattr(cli_args, name)
            is getattr(config_cli, name)
            is getattr(cli_args_verification, name)
        )


def test_training_parser_defaults_and_dataset_registration(monkeypatch):
    register = Mock(wraps=cli_args.add_dataset_arguments)
    monkeypatch.setattr(cli_args, "add_dataset_arguments", register)
    parser = cli_args.setup_parser()
    register.assert_called_once_with(parser, True, True, True)

    args = parser.parse_args([])
    assert args.model_family is None
    assert args.caption_separator == ","
    assert args.caption_extension == ".caption"
    assert args.caption_extention is None
    assert args.caption_dropout_rate == 0.0
    assert args.dataset_repeats == args.vae_batch_size == 1
    assert args.use_vae_cache is args.use_text_cache is True
    assert args.blocks_to_swap is None
    assert args.save_model_as == "safetensors"


@pytest.mark.parametrize("family", ["", "   ", "unknown_family"])
def test_cli_rejects_explicit_invalid_model_family(family, capsys):
    parser = cli_args.setup_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args([f"--model_family={family}"])
    assert exc.value.code == 2
    assert "--model_family" in capsys.readouterr().err.splitlines()[-1]


@pytest.mark.parametrize("family", ["", "   "])
def test_blank_family_in_namespace_fails_before_high_vram(family, monkeypatch):
    args = cli_args.setup_parser().parse_args(["--highvram", "--blocks_to_swap", "-1"])
    args.model_family = family
    enable = Mock()
    monkeypatch.setattr(cli_args, "enable_high_vram", enable)

    with pytest.raises(ValueError, match="model_family must not be empty"):
        training.verify_training_args(args)
    enable.assert_not_called()
    assert args.model_family == family


def test_unknown_family_in_namespace_reaches_compat_without_fallback():
    from library.training.compat_matrix import check_training_compat

    args = cli_args.setup_parser().parse_args([])
    args.model_family = "unknown_family"
    training.verify_training_args(args)

    assert args.model_family == "unknown_family"
    errors = check_training_compat(args).errors
    assert any(
        error.code == "invalid_model_family" and error.key == "model_family" for error in errors
    )


@pytest.mark.parametrize(
    ("flags", "extra"),
    [
        ((False, False, False), []),
        ((True, False, False), ["reg_data_dir"]),
        ((False, True, False), ["in_json", "dataset_repeats"]),
        (
            (False, False, True),
            ["caption_dropout_rate", "caption_dropout_every_n_epochs", "caption_tag_dropout_rate"],
        ),
    ],
)
def test_dataset_switches_and_saving_options(flags, extra):
    parser = argparse.ArgumentParser()
    titles = [group.title for group in parser._action_groups]
    cli_args.add_dataset_arguments(parser, *flags)
    cli_args.add_sd_saving_arguments(parser)

    args = parser.parse_args([])
    assert args.save_model_as == "safetensors"
    assert args.use_safetensors is False
    names = list(vars(args))
    assert names[names.index("path_pattern") + 1 :] == [*extra, "save_model_as", "use_safetensors"]
    assert [group.title for group in parser._action_groups] == titles
    help_text = " ".join(parser.format_help().split())
    assert "extension of caption files (backward compatibility)" in help_text
    assert "format to save the model (default is .safetensors)" in help_text


def test_verify_training_normalizes_flags_and_calls_original_hook(monkeypatch, caplog):
    verify = import_module("library.config.cli_args").verify_training_args
    enable = Mock()
    monkeypatch.setattr("library.training.cli_args.enable_high_vram", enable)
    args = cli_args.setup_parser().parse_args(
        ["--no-use_vae_cache", "--sample_every_n_epochs", "-1", "--sample_every_n_steps", "0"]
    )
    verify(args)
    enable.assert_called_once_with(args)
    assert (
        "library.training.cli_args",
        logging.WARNING,
        "sample_every_n_steps is less than or equal to 0, so it will be disabled",
    ) in caplog.record_tuples
    assert args.cache_latents is args.cache_latents_to_disk is False
    assert args.cache_text_encoder_outputs is args.cache_text_encoder_outputs_to_disk is True
    assert args.sample_every_n_epochs is args.sample_every_n_steps is None


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--blocks_to_swap", "-1"], "blocks_to_swap must be greater than or equal to 0"),
        (["--adaptive_noise_scale", "0.5"], "adaptive_noise_scale requires noise_offset"),
    ],
)
def test_verify_training_rejects_invalid_combinations(options, message):
    args = cli_args.setup_parser().parse_args(options)
    with pytest.raises(ValueError, match=message):
        cli_args.verify_training_args(args)


def test_high_vram_respects_original_module_patches(monkeypatch):
    dataset = Mock()
    logger = Mock()
    monkeypatch.setattr(cli_args, "_datasets_base", dataset)
    monkeypatch.setattr(cli_args, "logger", logger)
    cli_args.enable_high_vram(argparse.Namespace(highvram=False))
    dataset.enable_high_vram.assert_not_called()
    cli_args.enable_high_vram(argparse.Namespace(highvram=True))
    dataset.enable_high_vram.assert_called_once_with()
    logger.info.assert_called_once_with("highvram is enabled")


def test_config_filtering_and_command_line_logging(monkeypatch):
    args = argparse.Namespace(log_config=False, train_data_dir="images", tags=["cat"])
    assert cli_args.get_sanitized_config_or_none(args) is None
    args.log_config = True
    assert cli_args.get_sanitized_config_or_none(args) == {"log_config": True, "tags": "['cat']"}

    logger = Mock()
    monkeypatch.setattr(cli_args, "logger", logger)
    args.log_with = "tensorboard"
    cli_args.verify_command_line_training_args(args)
    logger.info.assert_not_called()
    args.log_with = "wandb"
    args.huggingface_repo_id = None
    path = Mock()
    path.isabs.return_value = True
    monkeypatch.setattr(cli_args, "os", Mock(path=path))
    cli_args.verify_command_line_training_args(args)
    path.isabs.assert_called_once_with(args.train_data_dir)
    logger.info.assert_called_once()
    assert "train_data_dir" in logger.info.call_args.args[0]
