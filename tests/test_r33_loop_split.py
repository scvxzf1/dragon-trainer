from __future__ import annotations

import logging
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from library.training import loop, loop_controls


MOVED_SYMBOLS = (
    "_memory_probe_for_step",
    "_async_gradient_sync_for_step",
    "_peak_probe_for_step",
    "_gradient_flow_probe_for_step",
    "_probe_exception_fields",
    "_probe_step",
    "_sample_probe_snapshot",
    "_run_sample_with_probe",
    "_median_positive_finite",
    "_record_recent_step_seconds",
    "_recent_step_seconds",
    "_guard_nonfinite_grads",
    "_commit_step_boundary",
    "_maybe_auto_block_swap",
    "_step_lr_scheduler",
    "_maybe_scale_norm",
    "_sample_at_step",
    "_profiler_step_begin",
    "_profiler_step_end",
)


def test_control_helpers_are_reexported_from_loop() -> None:
    for name in MOVED_SYMBOLS:
        exported = getattr(loop, name)
        moved = getattr(loop_controls, name)
        assert exported is moved
        assert exported.__module__ == "library.training.loop_controls"


def test_controls_import_without_importing_loop() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import library.training.loop_controls; "
            "assert 'library.training.loop' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stderr == ""


def test_standalone_controls_keep_commit_notifications(monkeypatch) -> None:
    from library.training import precision_report

    monkeypatch.delitem(sys.modules, loop.__name__)
    assert loop_controls.logger.name == "library.training.loop"
    runtime = Mock()
    trainer = SimpleNamespace(_adaptive_training_runtime=runtime)
    state = SimpleNamespace(
        args=SimpleNamespace(), lr_scheduler=SimpleNamespace(step=Mock()), optimizer=Mock()
    )
    report = Mock(enabled=True)
    token = precision_report._current.set(report)
    try:
        loop_controls._commit_step_boundary(trainer, state, object())
    finally:
        precision_report._current.reset(token)

    runtime.after_optimizer.assert_called_once_with(state)
    assert report.optimizer.call_args_list == [
        call(state),
        call(state, after=True, skipped=False),
    ]


def test_recent_step_seconds_uses_loop_median_and_restores_it(monkeypatch) -> None:
    state = SimpleNamespace(recent_step_seconds=[1.0, 3.0])
    with monkeypatch.context() as patch:
        patch.setattr(loop, "_median_positive_finite", lambda values: 42.0)
        assert loop._recent_step_seconds(state) == 42.0
    assert loop._recent_step_seconds(state) == 2.0


def test_runtime_profiler_uses_loop_dependencies(monkeypatch, caplog) -> None:
    # The R8 test runs the source compatibility body. Exercise the re-export too.
    cuda = Mock()
    streams = Mock()
    exit_process = Mock(side_effect=SystemExit(0))
    monkeypatch.setattr(loop_controls, "torch", None)
    monkeypatch.setattr(loop_controls, "os", None)  # Never use a real hard exit.
    monkeypatch.setattr(loop, "os", SimpleNamespace(_exit=exit_process))
    monkeypatch.setattr(loop, "sys", streams)
    monkeypatch.setattr(loop, "torch", SimpleNamespace(cuda=cuda))
    flush = Mock(side_effect=OSError("disk full"))
    state = SimpleNamespace(
        profile_range=(1, 2),
        profile_started=False,
        global_step=1,
        accelerator=Mock(),
        unet=SimpleNamespace(flush_block_swap_profile=flush),
    )
    loop._profiler_step_begin(state)
    cuda.profiler.start.assert_called_once_with()
    state.global_step = 2
    with caplog.at_level(logging.WARNING), pytest.raises(SystemExit, match="^0$"):
        loop._profiler_step_end(state)
    cuda.profiler.stop.assert_called_once_with()
    flush.assert_called_once_with(blocking=True)
    assert caplog.record_tuples == [
        (
            "library.training.loop",
            logging.WARNING,
            "block swap profiler flush failed (OSError: disk full)",
        )
    ]
    assert state.profile_started is False and state.profile_range is None
    streams.stdout.flush.assert_called_once_with()
    streams.stderr.flush.assert_called_once_with()
    exit_process.assert_called_once_with(0)


def test_missing_sample_schedule_is_diagnosed_through_loop_logger(monkeypatch) -> None:
    logger = Mock()
    monkeypatch.setattr(loop, "logger", logger)
    trainer = SimpleNamespace(memory_probe=Mock())
    assert not loop._sample_probe_snapshot(
        trainer, object(), SimpleNamespace(), None, 1, "sample_before"
    )
    logger.debug.assert_called_once()
    trainer.memory_probe.snapshot.assert_not_called()


def test_commit_boundary_keeps_loop_monkeypatch_seams(monkeypatch) -> None:
    calls: list[object] = []
    monkeypatch.setattr(
        loop, "_step_lr_scheduler", lambda state, loss: calls.append("scheduler")
    )
    monkeypatch.setattr(
        loop,
        "adaptive_notify",
        lambda trainer, event, state: calls.append(("adaptive", event)),
    )
    monkeypatch.setattr(
        loop,
        "precision_observe",
        lambda *args, **kwargs: calls.append(("precision", args, kwargs)),
    )
    monkeypatch.setattr(
        loop, "_maybe_auto_block_swap", lambda state: calls.append("block_swap")
    )

    optimizer = SimpleNamespace(
        zero_grad=lambda **kwargs: calls.append(("zero_grad", kwargs))
    )
    state = SimpleNamespace(
        update_skipped=False,
        optimizer=optimizer,
    )

    loop._commit_step_boundary(object(), state, object())

    assert calls == [
        "scheduler",
        ("adaptive", "after_optimizer"),
        ("precision", ("optimizer", state), {}),
        ("precision", ("optimizer", state), {"after": True, "skipped": False}),
        ("zero_grad", {"set_to_none": True}),
        "block_swap",
    ]


def test_sampling_helper_keeps_probe_monkeypatch_seam(monkeypatch) -> None:
    labels: list[str] = []

    def snapshot(_trainer, _accelerator, _args, _epoch, _steps, label, **_fields):
        labels.append(label)
        return True

    monkeypatch.setattr(loop, "_sample_probe_snapshot", snapshot)
    callback_calls: list[str] = []

    loop._run_sample_with_probe(
        object(),
        SimpleNamespace(device="cpu"),
        SimpleNamespace(),
        None,
        3,
        lambda: callback_calls.append("sample"),
    )

    assert callback_calls == ["sample"]
    assert labels == ["sample_before", "sample_after"]


def test_nonfinite_guard_reads_loop_dependency_patches(monkeypatch) -> None:
    class Finiteness:
        bad = True
        scaler_owned = False
        must_skip_step = True

    state = SimpleNamespace(nonfinite_grad_skips=0)
    accelerator = SimpleNamespace(
        sync_gradients=True,
        unwrap_model=lambda network: network,
    )
    seen = []
    monkeypatch.setattr(loop, "debug_finite_enabled", lambda _args: True)
    monkeypatch.setattr(
        loop,
        "inspect_grad_ownership",
        lambda _accelerator, _network: Finiteness(),
    )
    monkeypatch.setattr(
        loop, "log_skipped_step", lambda finiteness: seen.append(finiteness)
    )

    result = loop._guard_nonfinite_grads(
        accelerator, state, object(), SimpleNamespace()
    )

    assert result is seen[0]
    assert state.nonfinite_grad_skips == 1
