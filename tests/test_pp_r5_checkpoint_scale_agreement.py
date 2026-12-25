"""PP restore negotiation with an in-memory peer and no process group."""

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from library.training.pp import checkpoint
from library.training.pp.errors import (
    CODE_CHECKPOINT_STATE_MISMATCH,
    CODE_SCALER_DECISION_ASYMMETRY,
    PipelineParallelError,
)


@pytest.fixture
def rank_pair(monkeypatch):
    adapter = Mock(lora_name="adapter")
    adapter.state_dict.return_value = {}
    runtime = SimpleNamespace(
        stage_module=SimpleNamespace(adapter_modules=(adapter,)),
        optimizer=Mock(param_groups=[{"params": [object()]}]),
        transaction=SimpleNamespace(scaler=None, restore=Mock()),
    )
    state = checkpoint.PpResumeState(
        root=Path("run"), path=Path("run/stage.pt"), rank=0, step=3,
        topology={}, identity={}, adapters={"adapter": {}},
        optimizer={"param_groups": [{"params": [0]}], "state": {}},
        scaler=None, scale=1.0, growth_tracker=1, last_skip=False,
        manifest={"ranks": [{"rank": 0, "sha256": "a" * 64}, {"rank": 1, "sha256": "b" * 64}]},
    )
    peer = dict(
        rank=1, step=state.step, identity=state.identity, sha256="b" * 64,
        scale=state.scale, growth_tracker=state.growth_tracker, last_skip=state.last_skip,
    )

    def gather(value, group=None):
        return [value, peer if "step" in value else dict(value, rank=1)]

    monkeypatch.setattr(checkpoint, "_resolve_rank", lambda rank, group: 0)
    monkeypatch.setattr(checkpoint, "read_stage_checkpoint", Mock(return_value=state))
    monkeypatch.setattr(checkpoint, "content_hash_file", lambda path: "a" * 64)
    monkeypatch.setattr(checkpoint, "_all_gather_object", gather)
    return runtime, peer


def test_exact_restore_agrees(rank_pair):
    runtime, _ = rank_pair
    checkpoint.load_distributed_checkpoint("run", runtime)
    runtime.transaction.restore.assert_called_once_with(
        scale=1.0, growth_tracker=1, last_skip=False, where="pp_checkpoint_rank0"
    )


@pytest.mark.parametrize("field, value", [
    ("scale", math.nextafter(1.0, math.inf)),
    ("growth_tracker", 0),
])
def test_exact_restore_refuses_drift_before_apply(rank_pair, field, value):
    runtime, peer = rank_pair
    peer[field] = value
    with pytest.raises(PipelineParallelError, match=field) as exc:
        checkpoint.load_distributed_checkpoint("run", runtime)
    assert exc.value.code == CODE_SCALER_DECISION_ASYMMETRY
    runtime.stage_module.adapter_modules[0].load_state_dict.assert_not_called()
    runtime.optimizer.load_state_dict.assert_not_called()
    runtime.transaction.restore.assert_not_called()


@pytest.mark.parametrize("field, value", [
    ("scale", None),
    ("scale", True),
    ("scale", "1"),
    ("scale", []),
    ("scale", -1),
    ("scale", 0.0),
    ("scale", math.inf),
    ("scale", math.nan),
    ("growth_tracker", None),
    ("growth_tracker", True),
    ("growth_tracker", "1"),
    ("growth_tracker", []),
    ("growth_tracker", -1),
    ("growth_tracker", 1.0),
])
def test_exact_restore_rejects_invalid_peer_state(rank_pair, field, value):
    runtime, peer = rank_pair
    peer[field] = value
    with pytest.raises(PipelineParallelError) as exc:
        checkpoint.load_distributed_checkpoint("run", runtime)
    assert exc.value.code == CODE_CHECKPOINT_STATE_MISMATCH
    runtime.optimizer.load_state_dict.assert_not_called()


@pytest.mark.parametrize("field", ["scale", "growth_tracker"])
def test_exact_restore_rejects_missing_peer_field(rank_pair, field):
    runtime, peer = rank_pair
    del peer[field]
    with pytest.raises(PipelineParallelError) as exc:
        checkpoint.load_distributed_checkpoint("run", runtime)
    assert exc.value.code == CODE_CHECKPOINT_STATE_MISMATCH


def test_weights_only_ignores_fp16_state(rank_pair):
    runtime, peer = rank_pair
    peer.update(scale=None, growth_tracker=0, last_skip=None)
    checkpoint.load_distributed_checkpoint("run", runtime, weights_only=True)
    runtime.stage_module.adapter_modules[0].load_state_dict.assert_called_once_with({}, strict=True)
    runtime.optimizer.load_state_dict.assert_not_called()
    runtime.transaction.restore.assert_not_called()
