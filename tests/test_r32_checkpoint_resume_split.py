"""CPU contracts for the checkpoint resume split and the original import paths."""

from argparse import Namespace
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from library import training
from library.training import checkpoint_resume, checkpoints
from library.training.multigpu import checkpoint_protocol, resume_protocol
from library.training.pp.errors import PipelineParallelError


PACKAGE_EXPORTS = (
    "EPOCH_STATE_NAME",
    "LAST_STATE_NAME",
    "DEFAULT_EPOCH_NAME",
    "DEFAULT_LAST_OUTPUT_NAME",
    "DEFAULT_STEP_NAME",
    "STEP_STATE_NAME",
    "default_if_none",
    "get_checkpoint_state_dir",
    "save_and_remove_state_on_epoch_end",
    "save_and_remove_state_stepwise",
    "save_checkpoint_state",
    "save_state_on_train_end",
)
MODULE_EXPORTS = (
    "CHECKPOINT_STATE_NAME",
    "CHECKPOINT_EPOCH_STATE_NAME",
    "CHECKPOINT_LATEST_STATE_FILE_NAME",
    "RANK_CURSOR_FILE",
    "ResumeStartPlan",
    "resume_skip_plan",
    "plan_resume_start",
    "get_checkpoint_latest_state_file",
    "_save_last_keep_count",
    "_remove_path",
    "_abs_path_key",
    "_record_created_path",
    "_path_created_in_current_run",
    "_recover_checkpoint_state_dirs",
    "_replace_latest_marker",
    "_write_checkpoint_latest_state_marker",
    "_write_rank_cursor",
    "_read_rank_cursors",
    "_rank_digest_payload",
    "publish_state_with_bundle",
)


@pytest.mark.parametrize("name", PACKAGE_EXPORTS + MODULE_EXPORTS)
def test_original_paths_reexport_the_same_object(name):
    moved = getattr(checkpoint_resume, name)
    assert getattr(checkpoints, name) is moved
    if callable(moved):
        assert moved.__module__ == checkpoint_resume.__name__
    if name in PACKAGE_EXPORTS:
        assert name in training.__all__
        assert getattr(training, name) is moved


def test_resume_import_is_independent_of_training_package(tmp_path):
    # A fresh interpreter avoids the package imports already cached by pytest.
    module_dir = Path(checkpoint_resume.__file__).parent
    probe = """
import sys
sys.path.insert(0, sys.argv[1])
import checkpoint_resume

assert checkpoint_resume.resume_skip_plan(4, 5, 2) == (1, 2)
unexpected = {"checkpoints", "library.training", "library.training.checkpoints", "torch"}
assert unexpected.isdisjoint(sys.modules)
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", probe, str(module_dir)],
        cwd=tmp_path,
        check=True,
        timeout=15,
    )


def test_facade_open_intercepts_cursor_and_resume_reads(tmp_path, monkeypatch):
    state = str(tmp_path)
    (tmp_path / "train_state.json").write_text('{"current_step": 4}', encoding="utf-8")
    opened = []

    def record_open(path, mode, **kwargs):
        opened.append((Path(path).name, mode))
        return open(path, mode, **kwargs)

    monkeypatch.setattr(checkpoints, "open", record_open, raising=False)
    cursor = {"rank": 0, "epoch": 1}
    name = checkpoint_resume._write_rank_cursor(state, cursor)
    assert checkpoint_resume._read_rank_cursors(state, 1) == {"0": cursor}
    assert checkpoints._read_checkpoint_train_state(state) == {"current_step": 4}
    assert opened == [(name, "r"), ("train_state.json", "r")]
    assert not list(tmp_path.glob("*.tmp"))


def test_facade_replace_intercepts_cursor_and_latest_marker(tmp_path, monkeypatch):
    args = Namespace(output_dir=str(tmp_path), output_name="demo")
    accelerator = Namespace(save_state=lambda directory: Path(directory).mkdir())
    marker = Path(checkpoints.get_checkpoint_latest_state_file(args))
    cursor = checkpoints.RANK_CURSOR_FILE.format(rank=0)
    replace = checkpoints.os.replace
    replaced = []

    def record_replace(src, dst, **kwargs):
        if Path(dst).name in (cursor, marker.name):
            replaced.append((Path(src).name, Path(dst).name))
        return replace(src, dst, **kwargs)

    monkeypatch.setattr(checkpoints.os, "replace", record_replace)
    published = checkpoint_resume.save_checkpoint_state(args, accelerator, epoch_no=1)
    assert len(replaced) == 2
    cursor_tmp, cursor_target = replaced[0]
    assert cursor_target == cursor
    assert cursor_tmp.startswith(f".{cursor}.") and cursor_tmp.endswith(".tmp")
    assert replaced[1] == (marker.name + ".tmp", marker.name)
    assert json.loads(marker.read_bytes()) == {"state_dir": published, "epoch": 1}


def test_resume_uses_prepared_batches_and_original_logger(caplog):
    args = Namespace(
        resume="state",
        initial_step=None,
        initial_epoch=None,
        skip_until_initial_step=False,
        gradient_accumulation_steps=2,
        max_train_steps=5,
    )
    plan = checkpoints.plan_resume_start(
        args, steps_from_state=4, batches_per_epoch=5, num_processes=2
    )
    assert plan == checkpoint_resume.ResumeStartPlan(
        initial_step=2, epoch_to_start=1, global_step=4
    )
    assert args.skip_until_initial_step is True
    assert any(
        record.name == checkpoints.logger.name
        and "--skip_until_initial_step" in record.getMessage()
        for record in caplog.records
    )
    with pytest.raises(ValueError, match="max_train_steps"):
        checkpoints.plan_resume_start(
            args, steps_from_state=5, batches_per_epoch=5, num_processes=2
        )


def test_step_publish_tracks_only_committed_state(tmp_path):
    args = Namespace(output_dir=str(tmp_path), output_name="demo")
    accelerator = Namespace(save_state=lambda directory: Path(directory).mkdir())
    state = str(tmp_path / "demo-step00000004-state")
    created = set()
    cursor = {"epoch": 2, "sampler_position": 7}
    with pytest.raises(checkpoint_protocol.CheckpointPublishError, match="cursors disagree"):
        checkpoints.publish_state_with_bundle(
            args,
            accelerator,
            state,
            epoch_no=1,
            global_step=4,
            loader_cursor=cursor,
            created_state_dirs=created,
        )
    assert not created
    assert not list(tmp_path.iterdir())

    published = checkpoints.publish_state_with_bundle(
        args,
        accelerator,
        state,
        epoch_no=None,
        global_step=4,
        loader_cursor=cursor,
        created_state_dirs=created,
    )
    assert published == state
    assert created == {state}
    assert not Path(checkpoints.get_checkpoint_latest_state_file(args)).exists()
    bundle = resume_protocol.read_bundle(state)
    assert bundle["global_step"] == 4
    assert bundle["extra"]["epoch"] == 2
    assert bundle["extra"]["rank_cursors"] == checkpoints._read_rank_cursors(state, 1)
    assert bundle["rank_local_keys"] == {"0": ["multigpu_cursor_rank0.json"]}


@pytest.mark.parametrize("previous", [None, b'{"epoch": 1}\n'])
def test_peer_rejection_after_publish_restores_latest_marker(tmp_path, previous):
    args = Namespace(output_dir=str(tmp_path), output_name="demo")
    marker = Path(checkpoints.get_checkpoint_latest_state_file(args))
    state = Path(checkpoints.get_checkpoint_state_dir(args, 2))
    if previous is not None:
        marker.write_bytes(previous)

    def save_state(directory):
        Path(directory).mkdir()
        checkpoints._write_rank_cursor(directory, {"rank": 1, "epoch": 2})

    def reduce(tensor, *, reduction):
        # The capture and publish votes share the same flags. Reject only once
        # the new directory, bundle and marker have actually been published.
        assert reduction == "sum"
        if not state.exists():
            return tensor * 2
        assert resume_protocol.read_bundle(str(state))["extra"]["epoch"] == 2
        assert json.loads(marker.read_bytes()) == {"epoch": 2, "state_dir": str(state)}
        peer = checkpoint_protocol.agreement_flags(publish_failed=True)
        return tensor + tensor.new_tensor(list(peer.values()))

    accelerator = Namespace(
        num_processes=2, device=torch.device("cpu"), save_state=save_state, reduce=reduce
    )
    with pytest.raises(checkpoint_protocol.CheckpointPublishError, match="peer reported failure"):
        checkpoints.save_checkpoint_state(args, accelerator, epoch_no=2)
    assert (marker.read_bytes() if marker.exists() else None) == previous
    assert not state.exists()


def test_pipeline_parallel_refuses_before_save(tmp_path):
    args = Namespace(pipeline_parallel=True, output_dir=str(tmp_path), output_name="demo")
    with pytest.raises(
        PipelineParallelError, match=r"checkpoints\.publish_state_with_bundle"
    ) as error:
        checkpoints.save_checkpoint_state(args, object(), epoch_no=1)
    assert error.value.code == "pp_accelerate_checkpoint_unsupported"
    assert not list(tmp_path.iterdir())
