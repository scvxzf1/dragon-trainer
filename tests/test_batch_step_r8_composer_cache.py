"""CPU-only checks for the trainer's loss composer cache."""

import importlib.util
import sys
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest


class _SlottedTrainer:
    __slots__ = ()
    _adapters = ()
    _state = SimpleNamespace(extras_for_step={})


@pytest.fixture
def batch_step(repo_root):
    # Run the real batch orchestration without loading torch or a model.
    build = Mock()
    losses = SimpleNamespace(
        LossContext=SimpleNamespace,
        build_loss_composer=build,
        get_huber_threshold_if_needed=lambda *_: None,
    )
    spec = importlib.util.spec_from_file_location(
        "r8_batch_step", repo_root / "library/training/batch_step.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {
        "torch": object(),
        "library.training": SimpleNamespace(numerical_observation=None),
        "library.training.losses": losses,
        "library.training.method_adapter": SimpleNamespace(ComputeLossCtx=None),
        "library.training.contexts": SimpleNamespace(TrainCtx=None),
    }):
        spec.loader.exec_module(module)

    module._prepare_latents = Mock()
    module._get_noise_pred_and_target = Mock(return_value=(1, 0, 1, None))
    ctx = Mock(args=SimpleNamespace(), network=object(), train_text_encoder=False)
    batch = {"text_encoder_outputs_list": [object()], "loss_weights": [1]}
    return partial(module.process_batch_inner, ctx=ctx, batch=batch), build


def test_writable_trainer_reuses_composer(batch_step):
    class Trainer(_SlottedTrainer):
        pass

    run, build = batch_step
    trainer = Trainer()
    run(trainer)
    run(trainer)

    build.assert_called_once()
    assert trainer._cached_loss_composer[1] is build.return_value
    assert build.return_value.compose.call_count == 2


def test_slotted_trainer_reports_unwritable_cache(batch_step):
    run, _ = batch_step
    with pytest.raises(AttributeError, match="_cached_loss_composer"):
        run(_SlottedTrainer())


def test_cache_write_runtime_error_propagates(batch_step):
    class Trainer(_SlottedTrainer):
        def __setattr__(self, name, value):
            if name == "_cached_loss_composer":
                raise RuntimeError("cache write failed")
            super().__setattr__(name, value)

    run, _ = batch_step
    with pytest.raises(RuntimeError, match="cache write failed"):
        run(Trainer())
