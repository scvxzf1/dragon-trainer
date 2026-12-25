"""Bind each PP manifest artifact to its rank and run root on CPU."""

from types import SimpleNamespace

import pytest

from library.training.pp import checkpoint_artifacts as artifacts
from library.training.pp.checkpoint import save_distributed_checkpoint
from library.training.pp.errors import (
    CODE_CHECKPOINT_IDENTITY_MISMATCH,
    PipelineParallelError,
)


@pytest.fixture
def checkpoint(tmp_path):
    runtime = SimpleNamespace(
        topology=lambda: {
            "family": "anima",
            "stages": 2,
            "num_blocks": 4,
            "stage_index": 0,
            "block_range": [0, 2],
        },
        stage_module=SimpleNamespace(adapter_modules=(), trainable_parameters=lambda: ()),
        optimizer=SimpleNamespace(state_dict=lambda: {"param_groups": [{"params": []}]}),
        transaction=SimpleNamespace(scaler=None, scale=8.0, growth_tracker=0, last_skip=False),
    )
    saved = save_distributed_checkpoint(tmp_path / "run", runtime, step=3)
    return saved, runtime


def test_saved_rank_file_roundtrips(checkpoint):
    saved, runtime = checkpoint
    assert saved.manifest["ranks"][0]["file"] == "pp_stage-rank0.pt"
    state = artifacts.read_stage_checkpoint(saved.root, runtime, rank=0)
    assert state.path == saved.files[0]
    assert state.step == saved.step


def _assert_rejected_before_hash(saved, runtime, monkeypatch):
    def unexpected_hash(path):
        pytest.fail("invalid manifest path reached content hashing")

    artifacts._write_manifest(saved.root, saved.manifest)
    monkeypatch.setattr(artifacts, "content_hash_file", unexpected_hash)
    with pytest.raises(PipelineParallelError, match="rank 0.*file") as error:
        artifacts.read_stage_checkpoint(saved.root, runtime, rank=0)
    assert error.value.code == CODE_CHECKPOINT_IDENTITY_MISMATCH


@pytest.mark.parametrize(
    "raw_file",
    [
        "../escape.pt",
        r"..\escape.pt",
        "./pp_stage-rank0.pt",
        "pp_stage-rank1.pt",
        "",
        None,
        0,
        False,
        [],
    ],
)
def test_reject_invalid_rank_file(checkpoint, monkeypatch, raw_file):
    saved, runtime = checkpoint
    saved.manifest["ranks"][0]["file"] = raw_file
    _assert_rejected_before_hash(saved, runtime, monkeypatch)


def test_reject_missing_file_field(checkpoint, monkeypatch):
    saved, runtime = checkpoint
    del saved.manifest["ranks"][0]["file"]
    _assert_rejected_before_hash(saved, runtime, monkeypatch)


def test_reject_absolute_path_even_to_correct_file(checkpoint, monkeypatch):
    saved, runtime = checkpoint
    saved.manifest["ranks"][0]["file"] = str(saved.files[0].resolve())
    _assert_rejected_before_hash(saved, runtime, monkeypatch)


def test_reject_rank_symlink_outside_root(checkpoint, monkeypatch):
    saved, runtime = checkpoint
    path = saved.files[0]
    outside = path.rename(saved.root.parent / "escape.pt")
    path.symlink_to(outside)
    _assert_rejected_before_hash(saved, runtime, monkeypatch)
