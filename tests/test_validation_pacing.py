from types import SimpleNamespace

import pytest

from library.training.validation_pacing import (
    epoch_validation_due,
    normalize_validation_pacing_args,
    single_sample_epoch_warning,
    step_validation_due,
)


@pytest.mark.parametrize("value", [0, -1, -100])
def test_nonpositive_step_interval_never_raises_or_fires(value):
    args = SimpleNamespace(validate_every_n_steps=value)
    assert step_validation_due(args, 10) is False


def test_step_interval_cadence_is_preserved():
    args = SimpleNamespace(validate_every_n_steps=5)
    assert step_validation_due(args, 10)
    assert not step_validation_due(args, 11)


@pytest.mark.parametrize("value", [None, 0, -1])
def test_nonpositive_epoch_interval_means_each_epoch(value):
    assert epoch_validation_due(SimpleNamespace(validate_every_n_epochs=value), 0)
    assert epoch_validation_due(SimpleNamespace(validate_every_n_epochs=value), 1)


def test_epoch_interval_cadence_is_preserved():
    args = SimpleNamespace(validate_every_n_epochs=3)
    assert epoch_validation_due(args, 2)
    assert not epoch_validation_due(args, 1)


def test_normalize_nonpositive_validation_intervals():
    args = SimpleNamespace(validate_every_n_steps=0, validate_every_n_epochs=-2)
    messages = normalize_validation_pacing_args(args)
    assert args.validate_every_n_steps is None
    assert args.validate_every_n_epochs is None
    assert len(messages) == 2


def test_normalize_keeps_positive_validation_intervals():
    args = SimpleNamespace(validate_every_n_steps=4, validate_every_n_epochs=2)
    assert normalize_validation_pacing_args(args) == []
    assert args.validate_every_n_steps == 4
    assert args.validate_every_n_epochs == 2


def test_single_update_epoch_warns_without_changing_args():
    message = single_sample_epoch_warning(
        updates_per_epoch=1,
        validation_enabled=True,
        sampling_every_epoch=False,
        train_images=1,
    )
    assert "every optimizer step ends an epoch" in message
    assert "validation" in message
    assert "not modified" in message


def test_single_update_epoch_is_silent_without_epoch_work():
    assert single_sample_epoch_warning(
        updates_per_epoch=1,
        validation_enabled=False,
        sampling_every_epoch=False,
    ) == ""


def test_cli_zero_intervals_reach_loop_with_default_cadence():
    from library.training import loop
    from library.training.cli_args import setup_parser, verify_training_args

    args = setup_parser().parse_args(["--validate_every_n_steps", "0", "--validate_every_n_epochs", "0"])
    verify_training_args(args)
    assert args.validate_every_n_steps is None
    assert args.validate_every_n_epochs is None
    assert not loop.step_validation_due(args, 1)
    assert loop.epoch_validation_due(args, 0)
