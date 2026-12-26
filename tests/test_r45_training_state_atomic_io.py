"""CPU-only regression tests for training-state atomic JSON publication."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from library.training import checkpoint_resume, checkpoints
from library.training.multigpu import agreement, identity, rank_digest, resume_protocol
from library.training.pp import checkpoint_artifacts


def _tmp_files(directory: Path) -> list[Path]:
    return [path for path in directory.iterdir() if path.name.endswith(".tmp")]


class _FailingTemporary:
    def __init__(self, handle):
        self._handle = handle

    def __enter__(self):
        self._handle.__enter__()
        return self

    def __exit__(self, *args):
        return self._handle.__exit__(*args)

    @property
    def name(self):
        return self._handle.name

    def write(self, value):
        self._handle.write(value[:1])
        raise OSError("write failed")

    def flush(self):
        return self._handle.flush()


class _CloseFailingTemporary(_FailingTemporary):
    def __exit__(self, *args):
        self._handle.__exit__(*args)
        raise OSError("close failed")


def _inject_failure(monkeypatch, module, failure: str) -> None:
    if failure == "dump":
        def fail_dump(payload, handle, **kwargs):
            handle.write("{")
            raise OSError("dump failed")

        monkeypatch.setattr(module.json, "dump", fail_dump)
    elif failure == "write":
        factory = module.tempfile.NamedTemporaryFile

        def failing_factory(*args, **kwargs):
            return _FailingTemporary(factory(*args, **kwargs))

        monkeypatch.setattr(module.tempfile, "NamedTemporaryFile", failing_factory)
    elif failure == "replace":
        def fail_replace(source, target):
            raise OSError("replace failed")

        monkeypatch.setattr(module.os, "replace", fail_replace)
    else:  # pragma: no cover - test helper misuse
        raise AssertionError(failure)


class _SaveAccelerator:
    is_main_process = True

    def unwrap_model(self, model):
        return model

    def register_save_state_pre_hook(self, hook):
        self.save_hook = hook

    def register_load_state_pre_hook(self, hook):
        self.load_hook = hook


def _checkpoint_save_hook():
    accelerator = _SaveAccelerator()
    saver = checkpoints.CheckpointSaver(
        args=SimpleNamespace(output_dir="unused"),
        accelerator=accelerator,
        save_dtype=None,
        metadata={},
        minimum_metadata={},
        get_sai_model_spec_fn=lambda args: {},
        current_epoch=SimpleNamespace(value=3),
        current_step=SimpleNamespace(value=8),
    )
    saver.register_hooks(object())
    return accelerator.save_hook


def test_checkpoints_train_state_success_and_failure_are_atomic(tmp_path, monkeypatch):
    target = tmp_path / "train_state.json"
    target.write_bytes(b'{"old":true}\n')
    _checkpoint_save_hook()([], [], str(tmp_path))
    assert json.loads(target.read_text()) == {"current_epoch": 3, "current_step": 9}
    assert not _tmp_files(tmp_path)

    previous = target.read_bytes()
    for failure in ("dump", "replace"):
        _inject_failure(monkeypatch, checkpoints, failure)
        with pytest.raises(OSError, match=failure):
            _checkpoint_save_hook()([], [], str(tmp_path))
        assert target.read_bytes() == previous
        assert not _tmp_files(tmp_path)
        monkeypatch.undo()


def test_checkpoints_close_failure_preserves_previous_bytes_and_cleans_tmp(
    tmp_path, monkeypatch
):
    target = tmp_path / "train_state.json"
    target.write_bytes(b"old train state")
    factory = checkpoints.tempfile.NamedTemporaryFile

    def failing_factory(*args, **kwargs):
        return _CloseFailingTemporary(factory(*args, **kwargs))

    monkeypatch.setattr(checkpoints.tempfile, "NamedTemporaryFile", failing_factory)
    with pytest.raises(OSError, match="close failed"):
        _checkpoint_save_hook()([], [], str(tmp_path))
    assert target.read_bytes() == b"old train state"
    assert not _tmp_files(tmp_path)


@pytest.mark.parametrize("failure", ["dump", "write", "replace"])
def test_rank_cursor_preserves_previous_bytes_and_cleans_tmp(tmp_path, monkeypatch, failure):
    target = tmp_path / checkpoint_resume.RANK_CURSOR_FILE.format(rank=0)
    target.write_bytes(b"old cursor")
    _inject_failure(monkeypatch, checkpoint_resume, failure)
    with pytest.raises(OSError, match=failure):
        checkpoint_resume._write_rank_cursor(str(tmp_path), {"rank": 0, "epoch": 2})
    assert target.read_bytes() == b"old cursor"
    assert not _tmp_files(tmp_path)


def test_rank_cursor_success_has_no_tmp(tmp_path):
    name = checkpoint_resume._write_rank_cursor(str(tmp_path), {"rank": 1, "epoch": 2})
    assert name == checkpoint_resume.RANK_CURSOR_FILE.format(rank=1)
    assert json.loads((tmp_path / name).read_text()) == {"rank": 1, "epoch": 2}
    assert not _tmp_files(tmp_path)


def _bundle():
    return {"version": 1, "world_size": 1, "rank_devices": {"0": {"type": "cpu"}}}


@pytest.mark.parametrize("failure", ["dump", "write", "replace"])
def test_resume_bundle_preserves_previous_bytes_and_cleans_tmp(tmp_path, monkeypatch, failure):
    target = tmp_path / resume_protocol.BUNDLE_FILENAME
    target.write_bytes(b"old bundle")
    _inject_failure(monkeypatch, resume_protocol, failure)
    with pytest.raises(OSError, match=failure):
        resume_protocol.write_bundle(_bundle(), str(tmp_path))
    assert target.read_bytes() == b"old bundle"
    assert not _tmp_files(tmp_path)


def test_resume_bundle_success_and_non_main_contract(tmp_path):
    assert resume_protocol.write_bundle(_bundle(), str(tmp_path), is_main=False) is None
    target = resume_protocol.write_bundle(_bundle(), str(tmp_path))
    assert target == str(tmp_path / resume_protocol.BUNDLE_FILENAME)
    assert json.loads(Path(target).read_text()) == _bundle()
    assert not _tmp_files(tmp_path)


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_rank_digest_preserves_previous_bytes_and_cleans_tmp(tmp_path, monkeypatch, failure):
    target = tmp_path / rank_digest.FILE.format(rank=0)
    target.write_bytes(b"old digest")
    _inject_failure(monkeypatch, rank_digest, failure)
    with pytest.raises(OSError, match=failure):
        rank_digest.write({"rank": 0, "global_step": 4}, str(tmp_path))
    assert target.read_bytes() == b"old digest"
    assert not _tmp_files(tmp_path)


def test_rank_digest_success_has_no_tmp(tmp_path):
    name = rank_digest.write({"rank": 0, "global_step": 4}, str(tmp_path))
    assert name == rank_digest.FILE.format(rank=0)
    assert json.loads((tmp_path / name).read_text())["global_step"] == 4
    assert not _tmp_files(tmp_path)


def _decision():
    return SimpleNamespace(
        exact=True,
        codes=("resume_exact",),
        code="resume_exact",
        message="ok",
        bundle={"version": 1},
        rng_recheck=None,
    )


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_identity_resume_outcome_preserves_previous_bytes_and_cleans_tmp(
    tmp_path, monkeypatch, failure
):
    target = tmp_path / identity.RESUME_MANIFEST_NAME
    target.write_bytes(b"old identity")
    _inject_failure(monkeypatch, identity, failure)
    with pytest.raises(OSError, match=failure):
        identity.record_resume_outcome(tmp_path, decision=_decision())
    assert target.read_bytes() == b"old identity"
    assert not _tmp_files(tmp_path)


def test_identity_resume_outcome_success_has_no_tmp(tmp_path):
    target = identity.record_resume_outcome(tmp_path, decision=_decision())
    assert target == tmp_path / identity.RESUME_MANIFEST_NAME
    assert json.loads(target.read_text())["resume_exact"] is True
    assert not _tmp_files(tmp_path)


def test_identity_resume_outcome_resolves_relative_target_before_cwd_change(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    original_dumps = identity.json.dumps

    def dumps_then_chdir(*args, **kwargs):
        os.chdir(other)
        return original_dumps(*args, **kwargs)

    monkeypatch.setattr(identity.json, "dumps", dumps_then_chdir)
    identity.record_resume_outcome(Path("relative"), decision=_decision())
    assert (tmp_path / "relative" / identity.RESUME_MANIFEST_NAME).is_file()
    assert not _tmp_files(tmp_path / "relative")


def test_identity_cleanup_failure_keeps_original_replace_error(tmp_path, monkeypatch):
    def fail_replace(source, target):
        raise OSError("replace failed")

    def fail_unlink(self, missing_ok=False):
        raise OSError("unlink failed")

    monkeypatch.setattr(identity.os, "replace", fail_replace)
    monkeypatch.setattr(Path, "unlink", fail_unlink)
    with pytest.raises(OSError, match="replace failed") as excinfo:
        identity.record_resume_outcome(tmp_path, decision=_decision())
    assert any("unlink failed" in note for note in excinfo.value.__notes__)
    leftovers = list(tmp_path.glob("*.tmp"))
    monkeypatch.undo()
    for leftover in leftovers:
        leftover.unlink()
    assert not _tmp_files(tmp_path)


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_identity_gradient_sync_is_best_effort_and_atomic(tmp_path, monkeypatch, failure):
    target = tmp_path / "identity.json"
    target.write_text(json.dumps({"evidence": {}}), encoding="utf-8")
    monkeypatch.setattr(identity, "_MANIFEST_PATH", target)
    monkeypatch.setattr(identity, "_EVIDENCE", {})
    _inject_failure(monkeypatch, identity, failure)
    identity.note_gradient_sync(
        SimpleNamespace(
            bucket_count=2,
            reduced_parameter_count=3,
            materialized_gradient_count=3,
        )
    )
    assert target.read_bytes() == b'{"evidence": {}}'
    assert not _tmp_files(tmp_path)


def test_identity_gradient_sync_success_has_no_tmp(tmp_path, monkeypatch):
    target = tmp_path / "identity.json"
    target.write_text(json.dumps({"evidence": {}}), encoding="utf-8")
    monkeypatch.setattr(identity, "_MANIFEST_PATH", target)
    monkeypatch.setattr(identity, "_EVIDENCE", {})
    identity.note_gradient_sync(
        SimpleNamespace(
            bucket_count=2,
            reduced_parameter_count=3,
            materialized_gradient_count=3,
        )
    )
    assert json.loads(target.read_text())["gradient_buckets"] == 2
    assert not _tmp_files(tmp_path)


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_runtime_identity_manifest_preserves_previous_bytes_and_cleans_tmp(
    tmp_path, monkeypatch, failure
):
    target = tmp_path / "identity.json"
    target.write_bytes(b"old runtime identity")
    monkeypatch.setattr(agreement, "agree_any", lambda accelerator, flags: flags)
    _inject_failure(monkeypatch, identity, failure)
    accelerator = SimpleNamespace(num_processes=1, process_index=0)
    assert identity.write_runtime_identity(accelerator, {"process_index": 0}, target) is None
    assert target.read_bytes() == b"old runtime identity"
    assert not _tmp_files(tmp_path)


def test_runtime_identity_manifest_success_has_no_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(agreement, "agree_any", lambda accelerator, flags: flags)
    accelerator = SimpleNamespace(num_processes=1, process_index=0)
    target = tmp_path / "identity.json"
    assert identity.write_runtime_identity(accelerator, {"process_index": 0}, target) == target
    assert json.loads(target.read_text())["process_index"] == 0
    assert not _tmp_files(tmp_path)


@pytest.mark.parametrize("failure", ["dump", "replace"])
def test_pp_failed_marker_preserves_previous_bytes_and_cleans_tmp(tmp_path, monkeypatch, failure):
    target = tmp_path / checkpoint_artifacts.FAILED_MARKER_FILENAME
    target.write_bytes(b"old failure marker")
    _inject_failure(monkeypatch, checkpoint_artifacts, failure)
    checkpoint_artifacts._mark_failed(tmp_path, "save failed")
    assert target.read_bytes() == b"old failure marker"
    assert not _tmp_files(tmp_path)


def test_pp_failed_marker_success_has_no_tmp(tmp_path):
    checkpoint_artifacts._mark_failed(tmp_path, "save failed")
    target = tmp_path / checkpoint_artifacts.FAILED_MARKER_FILENAME
    assert json.loads(target.read_text())["error"] == "save failed"
    assert not _tmp_files(tmp_path)


def test_pp_failed_marker_missing_root_is_best_effort(tmp_path):
    root = tmp_path / "missing-root"
    checkpoint_artifacts._mark_failed(root, "save failed")
    assert not root.exists()
