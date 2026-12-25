from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from library.training import loop, loop_reporting

ROOT = Path(__file__).resolve().parents[1]


REPORTING_SYMBOLS = (
    "_cuda_memory_logs",
    "_log_step",
    "_maybe_run_step_validation",
    "_run_epoch_validation",
    "_log_epoch_average",
    "_run_adapter_epoch_hooks",
)


def test_loop_reexports_reporting_helpers_from_the_split_module() -> None:
    for name in REPORTING_SYMBOLS:
        exported = getattr(loop, name)
        moved = getattr(loop_reporting, name)
        assert exported is moved
        assert exported.__module__ == "library.training.loop_reporting"


def test_six_moved_functions_match_the_baseline_ast_and_signature() -> None:
    baseline = subprocess.check_output(
        ["git", "show", "62afe290:library/training/loop.py"],
        cwd=ROOT,
        text=True,
    )
    current = (ROOT / "library" / "training" / "loop_reporting.py").read_text(
        encoding="utf-8"
    )

    def functions(source: str) -> dict[str, ast.FunctionDef]:
        tree = ast.parse(source)
        return {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }

    baseline_functions = functions(baseline)
    current_functions = functions(current)
    # R34 narrowed broad exception handling in _cuda_memory_logs; keep signature
    # parity there and full AST parity for the other moved helpers.
    intentionally_updated = {"_cuda_memory_logs"}
    for name in REPORTING_SYMBOLS:
        baseline_node = baseline_functions[name]
        current_node = current_functions[name]
        if name in intentionally_updated:
            assert ast.dump(baseline_node.args, include_attributes=False) == ast.dump(
                current_node.args, include_attributes=False
            )
            assert ast.dump(baseline_node.returns, include_attributes=False) == ast.dump(
                current_node.returns, include_attributes=False
            )
            continue
        assert ast.dump(baseline_node, include_attributes=False) == ast.dump(
            current_node, include_attributes=False
        )


def test_reporting_module_imports_without_loop_cycle() -> None:
    code = (
        "import sys\n"
        "import library.training.loop_reporting\n"
        "assert 'library.training.loop' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stderr == ""


def test_cuda_memory_logs_keep_cpu_path_empty() -> None:
    assert loop._cuda_memory_logs("cpu") == {}


def test_log_step_keeps_loop_monkeypatch_seams(monkeypatch) -> None:
    class ProgressBar:
        def __init__(self) -> None:
            self.postfix = None

        def set_postfix(self, *, refresh, **kwargs) -> None:
            self.postfix = {"refresh": refresh, **kwargs}

    state = SimpleNamespace(
        args=SimpleNamespace(log_every_n_steps=1, max_train_steps=10),
        accelerator=SimpleNamespace(
            sync_gradients=True,
            device="cpu",
            unwrap_model=lambda network: network,
        ),
        global_step=2,
        loss_recorder=SimpleNamespace(moving_average=0.5),
        progress_bar=ProgressBar(),
        network=SimpleNamespace(),
        is_tracking=False,
    )
    trainer = SimpleNamespace(
        progress_sink=None,
        _state=SimpleNamespace(personalization_observer={}),
    )
    loss = SimpleNamespace(detach=lambda: SimpleNamespace(item=lambda: 0.5))

    monkeypatch.setattr(loop, "_recent_step_seconds", lambda _state: 1.25)
    monkeypatch.setattr(loop, "_current_stage_fields", lambda _state: {"stage": "test"})
    monkeypatch.setattr(loop, "personalization_metrics", lambda _observer: {})

    loop._log_step(
        trainer,
        state,
        loss=loss,
        step=1,
        epoch=0,
        keys_scaled=None,
        mean_norm=None,
        maximum_norm=None,
        max_mean_logs={},
    )

    assert state.progress_bar.postfix == {
        "refresh": False,
        "recent_s_per_step": "1.25",
        "avr_loss": 0.5,
        "stage": "test",
    }


def test_loop_dependency_monkeypatch_restores_original_proxy_target(monkeypatch) -> None:
    state = SimpleNamespace(stage_index=-1, args=SimpleNamespace())
    original = loop._current_stage_fields
    replacement = lambda _state: {"stage": "patched"}

    monkeypatch.setattr(loop, "_current_stage_fields", replacement)
    assert loop_reporting._current_stage_fields(state) == {"stage": "patched"}

    monkeypatch.undo()
    assert loop._current_stage_fields is original
    assert loop_reporting._current_stage_fields(state) == {}


def test_tracked_log_step_uses_loop_metric_monkeypatches(monkeypatch) -> None:
    logged = []
    metric_calls = []

    class ProgressBar:
        def set_postfix(self, *, refresh, **kwargs) -> None:
            assert refresh is False
            assert kwargs["avr_loss"] == 0.5

    state = SimpleNamespace(
        args=SimpleNamespace(log_every_n_steps=1, max_train_steps=10),
        accelerator=SimpleNamespace(
            sync_gradients=True,
            device="cpu",
            unwrap_model=lambda network: network,
        ),
        global_step=2,
        loss_recorder=SimpleNamespace(moving_average=0.5),
        progress_bar=ProgressBar(),
        network=SimpleNamespace(),
        is_tracking=True,
        lr_scheduler=object(),
        lr_descriptions=[],
        optimizer=object(),
        recent_step_seconds=[],
        stage_index=-1,
    )
    trainer = SimpleNamespace(
        progress_sink=None,
        _adapters=[],
        _state=SimpleNamespace(personalization_observer={}),
        generate_step_logs=lambda *_args: {"base/key": 1.0},
        step_logging=lambda _accelerator, logs, step, epoch: logged.append(
            (logs, step, epoch)
        ),
    )
    loss = SimpleNamespace(detach=lambda: SimpleNamespace(item=lambda: 0.5))

    monkeypatch.setattr(loop, "_recent_step_seconds", lambda _state: None)
    monkeypatch.setattr(loop, "_current_stage_fields", lambda _state: {})
    monkeypatch.setattr(loop, "personalization_metrics", lambda _observer: {})
    monkeypatch.setattr(
        loop,
        "MetricContext",
        lambda **kwargs: metric_calls.append(kwargs) or SimpleNamespace(**kwargs),
    )
    monkeypatch.setattr(
        loop,
        "collect_metrics",
        lambda producers, context: {"metric/key": len(producers)},
    )

    loop._log_step(
        trainer,
        state,
        loss=loss,
        step=1,
        epoch=0,
        keys_scaled=None,
        mean_norm=None,
        maximum_norm=None,
        max_mean_logs={},
    )

    assert len(metric_calls) == 1
    assert logged == [
        ({"base/key": 1.0, "metric/key": 1}, 2, 1),
    ]


def test_reporting_boundaries_skip_uncommitted_step_and_empty_epoch_validation(
    monkeypatch,
) -> None:
    seen = []
    monkeypatch.setattr(
        loop,
        "run_validation",
        lambda *_args, **kwargs: seen.append(kwargs),
    )
    trainer = SimpleNamespace(step_logging=lambda *_args, **_kwargs: None)
    step_state = SimpleNamespace(
        args=SimpleNamespace(validate_every_n_steps=1),
        accelerator=SimpleNamespace(sync_gradients=True),
        global_step=3,
        window_boundary_committed=False,
        validation_steps=1,
        train_ctx=object(),
        val_ctx=object(),
        val_step_loss_recorder=object(),
        progress_bar=object(),
    )

    loop._maybe_run_step_validation(trainer, step_state, epoch=2)
    assert seen == []

    epoch_state = SimpleNamespace(
        args=SimpleNamespace(validate_every_n_epochs=None),
        val_ctx=SimpleNamespace(dataloader=[]),
    )
    loop._run_epoch_validation(trainer, epoch_state, epoch=0)
    assert seen == []


def test_step_validation_keeps_loop_monkeypatch_seam(monkeypatch) -> None:
    seen = []
    state = SimpleNamespace(
        args=SimpleNamespace(validate_every_n_steps=1),
        accelerator=SimpleNamespace(sync_gradients=True),
        global_step=3,
        window_boundary_committed=True,
        validation_steps=1,
        train_ctx=object(),
        val_ctx=object(),
        val_step_loss_recorder=object(),
        progress_bar=object(),
    )
    trainer = SimpleNamespace(step_logging=lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        loop,
        "run_validation",
        lambda *_args, **kwargs: seen.append(kwargs),
    )

    loop._maybe_run_step_validation(trainer, state, epoch=2)

    assert len(seen) == 1
    assert seen[0]["global_step"] == 3
    assert seen[0]["progress_desc"] == "validation steps"


def test_epoch_validation_reports_expected_keys(monkeypatch) -> None:
    seen = []
    trainer = SimpleNamespace(epoch_logging=lambda *_args, **_kwargs: None)
    state = SimpleNamespace(
        args=SimpleNamespace(validate_every_n_epochs=2),
        val_ctx=SimpleNamespace(dataloader=[object()]),
        train_ctx=object(),
        val_epoch_loss_recorder=object(),
        global_step=4,
        progress_bar=object(),
    )
    monkeypatch.setattr(
        loop,
        "run_validation",
        lambda *_args, **kwargs: seen.append(kwargs),
    )

    loop._run_epoch_validation(trainer, state, epoch=1)

    assert len(seen) == 1
    assert seen[0]["progress_desc"] == "epoch validation steps"
    assert seen[0]["log_avg_key"] == "loss/validation/epoch_average"
    assert seen[0]["log_div_key"] == "loss/validation/epoch_divergence"
