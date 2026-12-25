"""CPU-only checks for metric collection and parameter diagnostics."""

import importlib.util
import logging
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch


def _load_module(name):
    # Avoid importing the full training package and its dataset dependencies.
    path = Path(__file__).parents[1] / "library" / "training" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"r8_{name}", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: module}):
        spec.loader.exec_module(module)
    return module


metrics = _load_module("metrics")
memory_probe = _load_module("memory_probe")
CTX = metrics.MetricContext(args=None, network=None)


class Healthy:
    def metrics(self, ctx):
        assert ctx is CTX and not torch.is_grad_enabled()
        return {"loss": 0.25}


def test_normal_metrics_and_module_summary_are_unchanged(caplog):
    assert metrics.collect_metrics([Healthy()], CTX) == {"loss": 0.25}
    module = torch.nn.Linear(2, 1, device="cpu", dtype=torch.float32)
    module.bias.requires_grad_(False)
    assert memory_probe._module_summary(module) == {
        "type": "Linear",
        "param_count": 3,
        "trainable_param_count": 2,
        "param_bytes": 12,
        "trainable_param_bytes": 8,
        "devices": {"cpu": 3},
        "dtypes": {"float32": 3},
    }
    assert not caplog.records


def test_failures_warn_once_per_type_and_keep_collecting(caplog):
    class BadValue:
        def metrics(self, ctx):
            raise ValueError("invalid value")

    class MissingState:
        def metrics(self, ctx):
            raise RuntimeError("state missing")

    with caplog.at_level(logging.WARNING, logger=metrics.__name__):
        for _ in range(2):
            producers = [BadValue(), MissingState(), Healthy()]
            assert metrics.collect_metrics(producers, CTX) == {"loss": 0.25}
    first, second = caplog.records
    assert first.levelno == second.levelno == logging.WARNING
    assert "BadValue" in first.message and "invalid value" in first.message
    assert "MissingState" in second.message and "state missing" in second.message


@pytest.mark.parametrize("error", [
    MemoryError("allocation failed"),
    torch.OutOfMemoryError("allocation failed"),
    RuntimeError("Out Of Memory"),
    RuntimeError("CuDa driver failure"),
])
def test_fatal_errors_propagate_even_after_a_warning(error):
    class Failing:
        def metrics(self, ctx):
            raise self.error

    producer = Failing()
    producer.error = ValueError("first failure")
    assert metrics.collect_metrics([producer], CTX) == {}
    producer.error = error
    with pytest.raises(type(error)) as caught:
        metrics.collect_metrics([producer], CTX)
    assert caught.value is error


def test_unavailable_parameters_are_distinct_from_an_empty_module(caplog):
    class BrokenModule:
        def parameters(self, recurse):
            assert recurse is True
            raise RuntimeError("enumeration failed")

    empty = memory_probe._module_summary(torch.nn.Identity())
    assert "parameters_status" not in empty
    with caplog.at_level(logging.WARNING, logger=memory_probe.__name__):
        summary = memory_probe._module_summary(BrokenModule())
    assert summary == {**empty, "type": "BrokenModule", "parameters_status": "unavailable"}
    warning, = caplog.records
    assert warning.levelno == logging.WARNING
    assert "BrokenModule" in warning.message and "enumeration failed" in warning.message
