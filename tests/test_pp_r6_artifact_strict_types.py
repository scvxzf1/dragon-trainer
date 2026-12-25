"""Validate raw PP checkpoint fields before rank agreement, without a process group."""

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from library.training.pp import checkpoint_artifacts as artifacts
from library.training.pp.errors import CODE_CHECKPOINT_STATE_MISMATCH, PipelineParallelError


@pytest.fixture
def payload():
    return {
        "optimizer": {"param_groups": [{"params": [0]}], "state": {}},
        "scale": 8.0,
        "growth_tracker": 3,
        "last_skip": False,
    }


def _read(monkeypatch, payload, *, weights_only=False):
    topology = {"family": "anima", "stages": 2, "num_blocks": 4}
    runtime = SimpleNamespace(
        topology=lambda: topology, stage_module=SimpleNamespace(adapter_modules=())
    )
    manifest = {"plan": {**topology, "ranges": [[0, 2], [2, 4]]}}
    artifact = (0, {"topology": topology}, Path("stage.pt"))
    monkeypatch.setattr(artifacts, "read_manifest", Mock(return_value=manifest))
    monkeypatch.setattr(artifacts, "_resolve_artifact", Mock(return_value=artifact))
    monkeypatch.setattr(
        artifacts, "_read_payload", Mock(return_value={"topology": topology, "step": 1, **payload})
    )
    return artifacts.read_stage_checkpoint("run", runtime, weights_only=weights_only)


@pytest.mark.parametrize(
    "scale, tracker, last_skip", [(8.0, 3, False), (2.0, 1, True), (1, 0, None)]
)
def test_valid_training_state(monkeypatch, payload, scale, tracker, last_skip):
    payload.update(scale=scale, growth_tracker=tracker, last_skip=last_skip)
    state = _read(monkeypatch, payload)
    assert type(state.scale) is float and state.scale == scale
    assert type(state.growth_tracker) is int and state.growth_tracker == tracker
    assert state.last_skip is last_skip


def test_missing_last_skip_is_optional(monkeypatch, payload):
    del payload["last_skip"]
    assert _read(monkeypatch, payload).last_skip is None


@pytest.mark.parametrize("field", ["scale", "growth_tracker"])
def test_missing_required_field(monkeypatch, payload, field):
    del payload[field]
    with pytest.raises(PipelineParallelError) as exc:
        _read(monkeypatch, payload)
    assert exc.value.code == CODE_CHECKPOINT_STATE_MISMATCH


@pytest.mark.parametrize("field, value", [
    ("growth_tracker", None),
    ("growth_tracker", "3"),
    ("growth_tracker", False),
    ("growth_tracker", True),
    ("growth_tracker", 3.0),
    ("growth_tracker", 3.7),
    ("growth_tracker", -1),
    ("scale", None),
    ("scale", "1.0"),
    ("scale", True),
    ("scale", math.nan),
    ("scale", math.inf),
    ("scale", 0.0),
    ("scale", -1.0),
    ("last_skip", 0),
    ("last_skip", 1),
    ("last_skip", "False"),
])
def test_invalid_training_field(monkeypatch, payload, field, value):
    payload[field] = value
    with pytest.raises(PipelineParallelError) as exc:
        _read(monkeypatch, payload)
    assert exc.value.code == CODE_CHECKPOINT_STATE_MISMATCH


@pytest.mark.parametrize("fields", [
    {},
    {"scale": 8.0, "growth_tracker": 3, "last_skip": True},
    {"scale": "1.0", "growth_tracker": False, "last_skip": 1},
])
def test_weights_only_ignores_training_fields(monkeypatch, fields):
    state = _read(monkeypatch, fields, weights_only=True)
    assert state.scale is None
    assert state.growth_tracker == 0
    assert state.last_skip is None
