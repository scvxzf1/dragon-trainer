"""R33 contracts for the PP session bundle-IO split."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import library.training.pp.bundle_io as bundle_io
import library.training.pp.trainer_resume as trainer_resume
from library.training.pp import trainer_session as session
from library.training.pp.errors import PipelineParallelError


MOVED_NAMES = (
    "_bundle_root",
    "_should_skip_pp_bundle",
    "save_pp_bundle",
    "resume_pp_bundle",
    "_gather_final_adapter_state",
    "save_final_lora",
)


@pytest.mark.parametrize("name", MOVED_NAMES)
def test_trainer_session_reexports_moved_object(name):
    moved = getattr(bundle_io, name)
    assert getattr(session, name) is moved
    assert moved.__module__ == bundle_io.__name__


def test_session_facade_stays_under_one_thousand_lines():
    line_count = len(Path(session.__file__).read_text(encoding="utf-8").splitlines())
    assert line_count < 1000


def test_historical_facade_monkeypatches_and_logger_are_used(monkeypatch, tmp_path):
    root = str(tmp_path / "patched-root")
    skip = Mock(return_value=True)
    logger = Mock()
    monkeypatch.setattr(session, "_bundle_root", Mock(return_value=root))
    monkeypatch.setattr(session, "_should_skip_pp_bundle", skip)
    monkeypatch.setattr(session, "logger", logger)

    args = SimpleNamespace(output_dir=str(tmp_path), seed=3)
    runtime = SimpleNamespace(process_group=object())
    counters = SimpleNamespace(global_step=7)
    accelerator = SimpleNamespace(is_main_process=False)

    assert session.save_pp_bundle(
        args,
        runtime,
        counters=counters,
        scheduler=None,
        run_id="run",
        accelerator=accelerator,
    ) == root
    skip.assert_called_once_with(root, allow_existing=True, group=runtime.process_group)
    logger.info.assert_called_once_with(
        "PP bundle for step %s already exists at %s; skipping", 7, root
    )


def test_legacy_and_moved_logger_are_the_same_object():
    assert bundle_io.logger is session.logger
    assert bundle_io.logger.name == session.__name__


@pytest.mark.parametrize("family", ["", "unknown_family"])
def test_save_refuses_invalid_family_before_existing_bundle_skip(monkeypatch, tmp_path, family):
    skip = Mock(side_effect=AssertionError("family must be checked before skip"))
    monkeypatch.setattr(session, "_should_skip_pp_bundle", skip)

    with pytest.raises(ValueError, match="must be one of|Unsupported PP trainer resume"):
        session.save_pp_bundle(
            SimpleNamespace(output_dir=str(tmp_path), seed=3),
            SimpleNamespace(process_group=object()),
            counters=SimpleNamespace(global_step=7),
            scheduler=None,
            run_id="run",
            accelerator=SimpleNamespace(is_main_process=False),
            family=family,
        )
    skip.assert_not_called()


def test_resume_refuses_invalid_family_before_weights_only_path(monkeypatch, tmp_path):
    require_mode = Mock(side_effect=AssertionError("family must be checked first"))
    monkeypatch.setattr(trainer_resume, "require_exact_resume_or_opt_in", require_mode)

    with pytest.raises(ValueError, match="must be one of|Unsupported PP trainer resume"):
        session.resume_pp_bundle(
            SimpleNamespace(resume=str(tmp_path), seed=3),
            SimpleNamespace(layout=SimpleNamespace(stage_index=0)),
            scheduler=None,
            run_id="run",
            family="unknown_family",
        )
    require_mode.assert_not_called()


def test_incomplete_bundle_remains_fail_closed(monkeypatch, tmp_path):
    root = tmp_path / "pp_runs" / "run-step7"
    root.mkdir(parents=True)
    (root / "pp_checkpoint.json").write_text("{}", encoding="utf-8")
    (root / "pp_stage-rank0.pt").touch()
    (root / "trainer_state_rank0.pt").touch()

    dist = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: False,
    )
    monkeypatch.setattr(session, "dist", dist)

    with pytest.raises(PipelineParallelError) as error:
        session._should_skip_pp_bundle(str(root), allow_existing=True, group=None)

    assert error.value.code == "pp_checkpoint_incomplete"
    assert "trainer_state_rank1.pt" in str(error.value)
