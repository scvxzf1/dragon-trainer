"""CPU-only fault injection for PP checkpoint publication."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from library.training.pp import bundle_io, checkpoint, checkpoint_artifacts as artifacts
from library.training.pp import trainer_resume, trainer_session
from library.training.pp.checkpoint_state import PpStageSnapshot
from library.training.pp.errors import (
    CODE_CHECKPOINT_INCOMPLETE,
    CODE_CHECKPOINT_RUN_ROOT_NOT_NEW,
    CODE_CHECKPOINT_STATE_MISMATCH,
    PipelineParallelError,
)


def _fail_save(payload, handle):
    if isinstance(handle, (str, os.PathLike)):
        Path(handle).write_bytes(b"partial")
    else:
        handle.write(b"partial")
    raise OSError("save failed")


def _fail_dump(payload, handle, **kwargs):
    handle.write('{"partial":')
    raise OSError("dump failed")


def _fail_replace(source, target):
    source, target = Path(source), Path(target)
    assert source.parent == target.parent
    assert source.name.startswith(f".{target.name}.") and source.suffix == ".tmp"
    assert source.stat().st_size > 0
    raise OSError("replace failed")


def test_trainer_resume_roundtrip(tmp_path):
    path = trainer_resume.trainer_state_path(tmp_path, 1)
    path.write_bytes(b"old state")
    state = torch.arange(6, device="cpu", dtype=torch.float16).view(2, 3).t()
    payload = {"rank": 1, "global_step": 7, "state": state}
    assert trainer_resume.save_trainer_resume(tmp_path, rank=1, payload=payload) == str(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    torch.testing.assert_close(saved.pop("state"), state, rtol=0, atol=0, check_stride=True)
    assert saved == {"rank": 1, "global_step": 7}
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("failure", ["save", "replace", "interrupt"])
def test_trainer_resume_preserves_previous_state(tmp_path, monkeypatch, failure):
    path = trainer_resume.trainer_state_path(tmp_path, 1)
    path.write_bytes(b"old state")
    if failure == "interrupt":
        monkeypatch.setattr(torch, "save", Mock(side_effect=KeyboardInterrupt("save interrupted")))
        with pytest.raises(KeyboardInterrupt, match="save interrupted"):
            trainer_resume.save_trainer_resume(tmp_path, rank=1, payload={})
    else:
        if failure == "save":
            monkeypatch.setattr(torch, "save", _fail_save)
        else:
            monkeypatch.setattr(os, "replace", _fail_replace)
        with pytest.raises(PipelineParallelError, match=f"{failure} failed") as exc:
            trainer_resume.save_trainer_resume(tmp_path, rank=1, payload={})
        assert exc.value.code == CODE_CHECKPOINT_INCOMPLETE
    assert path.read_bytes() == b"old state"
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("deny_unlink", [False, True])
def test_trainer_serialization_failure_keeps_rank_error_code(tmp_path, monkeypatch, deny_unlink):
    class Unserializable:
        def __reduce__(self):
            raise PipelineParallelError(CODE_CHECKPOINT_STATE_MISMATCH, "payload rejected")

    def gather(entries, local, *, group):
        entries[:] = [{"rank": 0, "error": None}, local]

    group = object()
    dist = SimpleNamespace(
        is_available=lambda: True, is_initialized=lambda: True,
        get_world_size=lambda group: 2, all_gather_object=Mock(side_effect=gather),
    )
    monkeypatch.setattr(trainer_resume, "dist", dist)
    path = trainer_resume.trainer_state_path(tmp_path, 1)
    torch.save({"step": 6}, str(path))
    previous = path.read_bytes()
    with monkeypatch.context() as patch:
        if deny_unlink:
            patch.setattr(Path, "unlink", Mock(side_effect=PermissionError("unlink denied")))
        with pytest.raises(PipelineParallelError, match="rank 1: .*payload rejected") as exc:
            trainer_resume.save_trainer_resume(tmp_path, rank=1, payload={"bad": Unserializable()}, group=group)
    assert exc.value.code == CODE_CHECKPOINT_STATE_MISMATCH
    dist.all_gather_object.assert_called_once()
    assert dist.all_gather_object.call_args.kwargs["group"] is group
    assert path.read_bytes() == previous
    if deny_unlink:
        leftover, = tmp_path.glob("*.tmp")
        leftover.unlink()
        assert "unlink denied" in exc.value.detail
    assert not list(tmp_path.glob("*.tmp"))


@pytest.fixture
def save_bundle(tmp_path, monkeypatch):
    # Isolate publication from distributed saving and RNG capture.
    result = SimpleNamespace(root=tmp_path / "pp_runs" / "run-step7", step=7)
    monkeypatch.setattr(checkpoint, "save_distributed_checkpoint", Mock(return_value=result))
    monkeypatch.setattr(trainer_resume, "capture_trainer_payload", Mock(return_value={}))
    monkeypatch.setattr(trainer_resume, "save_trainer_resume", Mock())

    def save():
        return bundle_io.save_pp_bundle(
            SimpleNamespace(output_dir=tmp_path),
            SimpleNamespace(layout=SimpleNamespace(stage_index=0)),
            counters=trainer_session.PpLoopCounters(global_step=7),
            scheduler=None, run_id="run", accelerator=SimpleNamespace(is_main_process=True),
        )

    return save


@pytest.mark.parametrize("override", [trainer_session, bundle_io], ids=["facade", "local"])
@pytest.mark.parametrize("failure", [None, "dump", "replace"])
def test_latest_publication(tmp_path, monkeypatch, save_bundle, override, failure):
    pointer = tmp_path / "pp_runs" / "LATEST.json"
    root = pointer.parent / "run-step7"
    previous = b'{"step": 6}'
    if failure:
        pointer.parent.mkdir()
        pointer.write_bytes(previous)

    def replace(source, target):
        assert json_module.dump.call_args.args[1].closed
        if failure == "replace":
            _fail_replace(source, target)
        os.replace(source, target)

    os_module = SimpleNamespace(path=os.path, makedirs=Mock(wraps=os.makedirs), replace=Mock(side_effect=replace))
    json_module = SimpleNamespace(dump=Mock(wraps=json.dump))
    if override is bundle_io:
        monkeypatch.setattr(trainer_session, "os", None)
        monkeypatch.setattr(trainer_session, "json", None)
    monkeypatch.setattr(override, "os", os_module)
    monkeypatch.setattr(override, "json", json_module)
    if failure == "dump":
        json_module.dump.side_effect = _fail_dump

    if failure:
        with pytest.raises(OSError, match=f"{failure} failed"):
            save_bundle()
        assert pointer.read_bytes() == previous
    else:
        assert save_bundle() == str(root)
        assert json.loads(pointer.read_text()) == {"run_id": "run", "root": str(root), "step": 7}
    os_module.makedirs.assert_called_once_with(str(pointer.parent), exist_ok=True)
    json_module.dump.assert_called_once()
    assert json_module.dump.call_args.args[1].closed
    assert os_module.replace.call_count == (0 if failure == "dump" else 1)
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("partial", [
    SimpleNamespace(path=os.path, makedirs=os.makedirs),
    SimpleNamespace(path=SimpleNamespace(join=os.path.join)),
], ids=["no-replace", "join-only"])
def test_latest_supports_legacy_partial_os(tmp_path, monkeypatch, save_bundle, partial):
    monkeypatch.setattr(trainer_session, "os", partial)
    root = save_bundle()
    pointer = tmp_path / "pp_runs" / "LATEST.json"
    assert json.loads(pointer.read_text()) == {"run_id": "run", "root": root, "step": 7}
    assert not list(tmp_path.rglob("*.tmp"))


def test_latest_preserves_directory_permission_error(tmp_path, monkeypatch, save_bundle):
    pointer = tmp_path / "pp_runs" / "LATEST.json"
    pointer.parent.mkdir()
    pointer.write_bytes(b"old pointer")
    denied = PermissionError("directory denied")
    partial = SimpleNamespace(path=os.path, makedirs=Mock(side_effect=denied), replace=Mock())
    monkeypatch.setattr(trainer_session, "os", partial)
    with pytest.raises(PermissionError, match="directory denied") as exc:
        save_bundle()
    assert exc.value is denied
    partial.replace.assert_not_called()
    assert pointer.read_bytes() == b"old pointer"
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("failure", ["save", "replace"])
def test_stage_failure_preserves_existing_rank(tmp_path, monkeypatch, failure):
    snapshot = PpStageSnapshot(
        step=7, topology={}, identity={}, adapters={}, optimizer={},
        scaler=None, scale=None, growth_tracker=0, last_skip=None,
    )
    existing = artifacts.save_stage_checkpoint(tmp_path, snapshot, rank=0)
    previous = existing.read_bytes()
    if failure == "save":
        monkeypatch.setattr(torch, "save", _fail_save)
    else:
        monkeypatch.setattr(os, "replace", _fail_replace)
    with pytest.raises(PipelineParallelError) as exc:
        artifacts.save_stage_checkpoint(tmp_path, snapshot, rank=0)
    assert exc.value.code == CODE_CHECKPOINT_RUN_ROOT_NOT_NEW
    with pytest.raises(OSError, match=f"{failure} failed"):
        artifacts.save_stage_checkpoint(tmp_path, snapshot, rank=1)
    assert existing.read_bytes() == previous
    assert not artifacts.stage_path(tmp_path, 1).exists()
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("failure", ["dump", "flush", "replace"])
def test_manifest_failure_preserves_previous_manifest(tmp_path, monkeypatch, failure):
    path = artifacts._write_manifest(tmp_path, {"step": 6})
    previous = path.read_bytes()

    def fail_flush(payload, handle, **kwargs):
        handle.write("{}")
        monkeypatch.setattr(handle, "flush", Mock(side_effect=OSError("flush failed")))

    if failure == "dump":
        monkeypatch.setattr(json, "dump", _fail_dump)
    elif failure == "flush":
        monkeypatch.setattr(json, "dump", fail_flush)
    else:
        monkeypatch.setattr(os, "replace", _fail_replace)
    with pytest.raises(OSError, match=f"{failure} failed"):
        artifacts._write_manifest(tmp_path, {"step": 7})
    assert path.read_bytes() == previous
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("cleanup", ["close", "unlink"])
def test_manifest_cleanup_does_not_mask_original_error(tmp_path, monkeypatch, cleanup):
    path = artifacts._write_manifest(tmp_path, {"step": 6})
    previous = path.read_bytes()
    original = ValueError("invalid manifest")
    denied = PermissionError(f"{cleanup} denied")

    def fail_dump(payload, handle, **kwargs):
        handle.write("{")
        if cleanup == "close":
            # Closing a text stream flushes buffered data and can itself fail.
            monkeypatch.setattr(handle.file, "flush", Mock(side_effect=denied))
        raise original

    monkeypatch.setattr(json, "dump", fail_dump)
    with monkeypatch.context() as patch:
        if cleanup == "unlink":
            patch.setattr(Path, "unlink", Mock(side_effect=denied))
        with pytest.raises(ValueError, match="invalid manifest") as exc:
            artifacts._write_manifest(tmp_path, {"step": 7})
    assert exc.value is original
    assert any(str(denied) in note for note in original.__notes__)
    assert path.read_bytes() == previous
    if cleanup == "unlink":
        # Only the caller can remove this file once permission has been restored.
        leftover, = tmp_path.glob("*.tmp")
        leftover.unlink()
    assert not list(tmp_path.glob("*.tmp"))


def test_relative_target_stays_in_original_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    target = Path("foo.json")
    unrelated = other / target
    unrelated.write_bytes(b"unrelated")
    with artifacts._atomic_checkpoint_file(target) as handle:
        temporary = Path(handle.name)
        assert temporary.parent == tmp_path
        if os.name == "posix":
            assert temporary.stat().st_mode & 0o077 == 0
        handle.write("{}")
        monkeypatch.chdir(other)
    assert handle.closed
    assert unrelated.read_bytes() == b"unrelated"
    assert (tmp_path / target).read_text() == "{}"
    assert not list(tmp_path.rglob("*.tmp"))
