"""CPU-only checks for checkpoint discovery and auto-resume decisions."""

import importlib.util
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Load the real module without importing the torch-dependent training package.
_spec = importlib.util.spec_from_file_location(
    "r6_checkpoints", Path(__file__).parents[1] / "library/training/checkpoints.py"
)
ckpt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ckpt)


@pytest.fixture
def saver(tmp_path):
    args = SimpleNamespace(
        output_dir=str(tmp_path),
        output_name="demo",
        checkpointing_epochs=1,
        resume=None,
        max_train_steps=20,
        skip_until_initial_step=False,
    )
    return ckpt.CheckpointSaver(
        args=args,
        accelerator=None,
        save_dtype=None,
        metadata={},
        minimum_metadata={},
        get_sai_model_spec_fn=lambda _: {},
        current_epoch=None,
        current_step=None,
    )


def _state(saver, step=3, *, latest=False):
    path = Path(ckpt.get_checkpoint_state_dir(saver.args, 2 if latest else None))
    path.mkdir()
    (path / "train_state.json").write_text(json.dumps({"current_step": step}))
    if latest:
        marker = Path(ckpt.get_checkpoint_latest_state_file(saver.args))
        marker.write_text(json.dumps({"state_dir": str(path)}))
    return path


def _assert_warning(caplog, path, reason):
    assert any(
        record.levelno == logging.WARNING
        and str(path) in record.getMessage()
        and reason in record.getMessage()
        for record in caplog.records
    ), caplog.text


def test_missing_candidates_are_quiet_even_with_retained_epochs(saver, caplog):
    caplog.set_level(logging.INFO, logger=ckpt.logger.name)
    assert ckpt._checkpoint_state_candidates(saver.args) == []
    assert saver.auto_resume() is None
    _state(saver, latest=True)
    Path(ckpt.get_checkpoint_latest_state_file(saver.args)).unlink()
    assert saver.auto_resume() is None
    assert saver.args.resume is None
    assert not saver.args.skip_until_initial_step
    assert not caplog.records


@pytest.mark.parametrize("legacy", [False, True])
def test_corrupt_marker_falls_back_or_stops(saver, caplog, legacy):
    marker = Path(ckpt.get_checkpoint_latest_state_file(saver.args))
    marker.write_text("{")
    if legacy:
        state = _state(saver)
        saver.auto_resume()
        assert saver.args.resume == str(state)
        assert saver.args.skip_until_initial_step
    else:
        with pytest.raises(RuntimeError, match="refusing to start fresh"):
            saver.auto_resume()
        assert saver.args.resume is None
        assert not saver.args.skip_until_initial_step
    _assert_warning(caplog, marker, "JSONDecodeError")


@pytest.mark.parametrize(
    "content,reason",
    [
        ("{", "JSONDecodeError"),
        ("[]", "ValueError"),
        ("{}", "current_step"),
    ],
)
def test_bad_train_state_stops_restart(saver, caplog, content, reason):
    path = _state(saver, latest=True) / "train_state.json"
    path.write_text(content)
    with pytest.raises(RuntimeError, match="train_state.json"):
        saver.auto_resume()
    _assert_warning(caplog, path, reason)
    assert saver.args.resume is None


def test_unreadable_latest_state_warns_and_uses_legacy(saver, caplog, monkeypatch):
    legacy = _state(saver)
    path = _state(saver, 8, latest=True) / "train_state.json"

    def guarded_open(filename, *args, **kwargs):
        if Path(filename) == path:
            raise PermissionError("access denied")
        return open(filename, *args, **kwargs)

    monkeypatch.setattr(ckpt, "open", guarded_open, raising=False)
    saver.auto_resume()
    _assert_warning(caplog, path, "PermissionError")
    _assert_warning(caplog, legacy, "step 3")
    assert saver.args.resume == str(legacy)
    assert saver.args.skip_until_initial_step


class SafetensorError(Exception):
    pass


@pytest.fixture
def loader(monkeypatch):
    loader = SimpleNamespace()
    monkeypatch.setitem(
        sys.modules, "safetensors", SimpleNamespace(SafetensorError=SafetensorError)
    )
    monkeypatch.setitem(sys.modules, "safetensors.torch", loader)
    return loader


@pytest.mark.parametrize(
    "failure", [SafetensorError("bad header"), RuntimeError("loader failed")]
)
def test_model_corruption_and_runtime_failures(saver, caplog, loader, failure):
    legacy = _state(saver)
    (legacy / "model.safetensors").touch()
    model = _state(saver, 8, latest=True) / "model.safetensors"
    model.touch()

    def load_file(path, *, device):
        assert device == "cpu"
        if Path(path) == model:
            raise failure
        return {"weight": None}

    loader.load_file = load_file
    network = SimpleNamespace(state_dict=lambda: {"weight": None})
    if isinstance(failure, RuntimeError):
        with pytest.raises(RuntimeError, match="loader failed"):
            saver.auto_resume(network)
        assert saver.args.resume is None
    else:
        saver.auto_resume(network)
        assert saver.args.resume == str(legacy)
    _assert_warning(caplog, model, str(failure))


def test_incompatible_latest_model_does_not_select_older_weights(saver, loader):
    (_state(saver) / "model.safetensors").touch()
    model = _state(saver, 8, latest=True) / "model.safetensors"
    model.touch()
    loader.load_file = lambda path, device: {
        "other" if Path(path) == model else "weight": None
    }
    saver.auto_resume(SimpleNamespace(state_dict=lambda: {"weight": None}))
    assert saver.args.resume is None
    assert not saver.args.skip_until_initial_step


def test_missing_dependency_is_not_an_absent_checkpoint(saver, loader, monkeypatch):
    (_state(saver) / "model.safetensors").touch()
    monkeypatch.setitem(sys.modules, "safetensors.torch", None)
    with pytest.raises(ModuleNotFoundError, match="safetensors"):
        saver.auto_resume(object())
    assert saver.args.resume is None
