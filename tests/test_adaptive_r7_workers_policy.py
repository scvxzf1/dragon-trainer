"""CPU-only checks for the FP16/FP32 islands DataLoader policy."""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

# Load the real validator without the torch-dependent library.training imports.
_config = Path(__file__).parents[1] / "library/training/adaptive_runtime/training_config.py"
configuration_errors = run_path(str(_config))["configuration_errors"]


@pytest.mark.parametrize("workers", [0, 1, 4])
def test_plain_islands_allow_loader_workers(workers):
    config = dict(adaptive_precision="fp16_fp32", max_data_loader_n_workers=workers,
                  resume="", checkpointing_epochs=0, adaptive_oom_retry=False)
    assert configuration_errors(config) == []


def test_auto_islands_with_block_swap_still_require_one_training_process():
    args = SimpleNamespace(adaptive_precision="auto", adaptive_resolved_mode="fp16_fp32",
                           blocks_to_swap=2, max_data_loader_n_workers=2)
    assert configuration_errors(args) == []
    assert any("one process" in error for error in configuration_errors(args, world_size=2))


@pytest.mark.parametrize("workers", [-1, False, True, 0.0, 1.5, "2", None])
def test_islands_require_nonnegative_integer_workers(workers):
    errors = configuration_errors(dict(adaptive_precision="fp16_fp32", max_data_loader_n_workers=workers))
    assert any("max_data_loader_n_workers" in error and "integer" in error for error in errors)


@pytest.mark.parametrize("options", [
    {"adaptive_oom_retry": True},
    {"adaptive_oom_retry": True, "adaptive_oom_retry_resume": True},
    {"adaptive_oom_retry": False, "_adaptive_training_worker": {"directory": "attempt-000"}},
    {"resume": "checkpoint"},
    {"checkpointing_epochs": 1},
])
def test_retry_and_resume_require_zero_workers(options):
    config = dict(adaptive_precision="fp16_fp32", seed=42, **options)
    assert configuration_errors(config) == []
    assert configuration_errors(dict(config, max_data_loader_n_workers=0)) == []
    errors = configuration_errors(dict(config, max_data_loader_n_workers=2))
    assert any("max_data_loader_n_workers=0" in error for error in errors)


def test_exact_cursor_flag_alone_rejects_workers_at_preflight():
    errors = configuration_errors(dict(adaptive_precision="fp16_fp32", adaptive_oom_retry_resume=True,
                                       max_data_loader_n_workers=1))
    assert any("max_data_loader_n_workers=0" in error for error in errors)
