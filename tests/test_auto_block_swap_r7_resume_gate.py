"""CPU-only checks for the AUTO launch gate with real checkpoint discovery."""

import json
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.fixture
def validate_launch(repo_root, monkeypatch):
    # Skip the torch-dependent training package initializer and hardware probes.
    training = ModuleType("library.training")
    training.__path__ = [str(repo_root / "library/training")]
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr("library.env.load_dotenv", lambda: {})
    with patch.dict(sys.modules, {
        "library.training": training,
        "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
        "psutil": ModuleType("psutil"),
    }):
        from library.training.auto_block_swap.coordinator import _validate_launch

        yield _validate_launch


@pytest.fixture
def args(tmp_path):
    return SimpleNamespace(
        auto_block_swap=True, model_family="anima", checkpointing_epochs=1,
        output_dir=str(tmp_path), output_name="demo", resume=None, max_train_steps=20,
    )


def _state(args, step, *, latest=False):
    root = Path(args.output_dir)
    state = root / ("demo-checkpoint-000002-state" if latest else "demo-checkpoint-state")
    state.mkdir()
    (state / "train_state.json").write_text(json.dumps({"current_step": step}))
    if latest:
        (root / "demo-checkpoint-latest.json").write_text(json.dumps({"state_dir": str(state)}))


def test_no_candidates_allows_calibration(validate_launch, args):
    validate_launch(args)


@pytest.mark.parametrize("step", [20, 21])
def test_completed_checkpoint_allows_calibration(validate_launch, args, caplog, step):
    _state(args, step)
    with caplog.at_level(logging.INFO):
        validate_launch(args)
    assert "max_train_steps=20" in caplog.text
    assert args.resume is None


@pytest.mark.parametrize("completed_latest", [False, True])
def test_any_unfinished_checkpoint_blocks_calibration(validate_launch, args, completed_latest):
    _state(args, 19)
    if completed_latest:
        _state(args, 20, latest=True)
    with pytest.raises(ValueError) as exc:
        validate_launch(args)
    assert str(exc.value) == "AUTO v1 cannot calibrate a run with an existing auto-resume checkpoint"


@pytest.mark.parametrize("valid_legacy", [False, True])
def test_read_errors_take_priority(validate_launch, args, valid_legacy):
    marker = Path(args.output_dir) / "demo-checkpoint-latest.json"
    marker.write_text("{")
    if valid_legacy:
        _state(args, 19)
    with pytest.raises(ValueError) as exc:
        validate_launch(args)
    assert str(marker) in str(exc.value)
    assert "JSONDecodeError" in str(exc.value)


def test_explicit_resume_still_rejected_by_config(validate_launch, args):
    args.resume = "state"
    with pytest.raises(ValueError, match="AUTO v1 does not support resume or stage schedules"):
        validate_launch(args)
