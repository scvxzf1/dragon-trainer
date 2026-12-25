"""CPU-only checks for progress scalar conversion and live JSONL reads."""

import importlib.util
import io
import logging
from pathlib import Path

import numpy as np
import pytest

# Keep the standalone progress reader testable without the training dependencies.
_spec = importlib.util.spec_from_file_location(
    "r8_progress", Path(__file__).parents[1] / "library/training/progress.py"
)
progress = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(progress)


class BrokenScalar:
    def __init__(self, error):
        self.error = error

    def item(self):
        raise self.error


def test_scalar_and_bool_semantics():
    scalar = np.array(0.25)
    assert progress._flatten_logs({"loss": scalar, "ok": True}) == {"loss": 0.25, "ok": True}
    assert progress._jsonable(scalar) == progress._scalar_number(scalar) == 0.25
    assert progress._find_cmmd({"val_cmmd": scalar}) == 0.25
    assert progress._scalar_number(True) is None
    assert progress._scalar_number(np.array(False)) is None
    assert progress._find_cmmd({"val_cmmd": True}) == 1.0


def test_cpu_tensor():
    torch = pytest.importorskip("torch")
    tensor = torch.tensor(0.5, device="cpu")
    assert progress._scalar_number(tensor) == 0.5
    assert progress._flatten_logs({"loss": tensor}) == {"loss": 0.5}
    with pytest.raises(torch.OutOfMemoryError, match="allocation failed"):
        progress._scalar_number(BrokenScalar(torch.OutOfMemoryError("allocation failed")))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_metrics_are_filtered(value):
    assert progress._scalar_number(np.array(value)) is None
    assert progress._find_cmmd({"val_cmmd": value}) is None
    assert progress._flatten_logs({"loss/average": value, "loss/current": 0.5})["loss"] == 0.5


@pytest.mark.parametrize("error", [TypeError, ValueError, RuntimeError])
def test_conversion_failure_warns_once_for_repeated_metrics(error, monkeypatch, caplog):
    monkeypatch.setattr(progress, "_last_scalar_warning", -float("inf"), raising=False)
    value = BrokenScalar(error("not a scalar"))
    with caplog.at_level(logging.WARNING, logger=progress.logger.name):
        assert progress._flatten_logs({"bad": value, "ok": 3}) == {"ok": 3}
        assert progress._find_cmmd({"val_cmmd": value}) is None
        assert progress._scalar_number(value) is None
        assert progress._jsonable(value) == str(value)
    assert len(caplog.records) == 1
    assert "not a scalar" in caplog.text


def test_float_conversion_preserves_device_errors(monkeypatch, caplog):
    class FailedFloat:
        def __float__(self):
            raise RuntimeError("CUDA error")

    monkeypatch.setattr(progress, "_last_scalar_warning", -float("inf"))
    assert progress._scalar_number("not numeric") is None
    assert "ValueError" in caplog.text
    with pytest.raises(RuntimeError, match="CUDA error"):
        progress._scalar_number(FailedFloat())


@pytest.mark.parametrize(
    "error",
    [
        MemoryError(),
        RuntimeError("Out of memory"),
        RuntimeError("OOM"),
        RuntimeError("CUDA error"),
        RuntimeError("device-side assert triggered"),
        LookupError("unexpected"),
    ],
)
def test_scalar_failures_propagate_through_sink(error):
    sink = progress.ProgressSink("unused", run="test", method=None, preset=None)
    sink._fh = io.StringIO()
    value = BrokenScalar(error)
    for key in ("loss", "val_cmmd", "val_loss"):
        with pytest.raises(type(error)) as caught:
            sink.log({key: value}, global_step=1, epoch=0)
        assert caught.value is error
    with pytest.raises(type(error)) as caught:
        sink._emit("step", loss=value)  # json.dumps default hook
    assert caught.value is error


def test_read_status_warns_only_for_complete_corrupt_lines(tmp_path, caplog):
    path = tmp_path / "progress.jsonl"
    path.write_text('{"ev":"run_start"}\nbroken\n{"ev":"step","global_step":2}\n{"ev":')
    assert progress.read_status(str(path))["global_step"] == 2
    assert len(caplog.records) == 1
    assert "line 2" in caplog.text


def test_read_status_propagates_unexpected_decoder_errors(tmp_path, monkeypatch):
    path = tmp_path / "progress.jsonl"
    path.write_text("{}\n")

    def fail(line):
        raise MemoryError("decoder failed")

    monkeypatch.setattr(progress.json, "loads", fail)
    with pytest.raises(MemoryError, match="decoder failed"):
        progress.read_status(str(path))
