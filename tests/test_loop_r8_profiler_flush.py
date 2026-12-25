from __future__ import annotations

import ast
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def _load_profiler_step_end(cuda, exit_process):
    # Run the real function without importing the training stack or probing CUDA.
    path = Path("library/training/loop.py")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_profiler_step_end"
    ]
    namespace = {
        "torch": SimpleNamespace(cuda=cuda),
        "os": SimpleNamespace(_exit=exit_process),
        "sys": Mock(),
        "logger": logging.getLogger("library.training.loop"),
    }
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace["_profiler_step_end"]


@pytest.mark.parametrize(
    ("error", "warnings"),
    [
        (None, []),
        (OSError("disk full"), ["block swap profiler flush failed (OSError: disk full)"]),
    ],
)
def test_profiler_flush_before_exit(error, warnings, caplog):
    cuda = Mock()
    exit_process = Mock(side_effect=SystemExit("mock exit"))
    step_end = _load_profiler_step_end(cuda, exit_process)
    flush = Mock(side_effect=error)
    state = SimpleNamespace(
        profile_started=True,
        profile_range=(1, 2),
        global_step=2,
        unet=SimpleNamespace(flush_block_swap_profile=flush),
        accelerator=Mock(),
    )

    with caplog.at_level(logging.WARNING), pytest.raises(SystemExit, match="mock exit"):
        step_end(state)

    cuda.nvtx.range_pop.assert_called_once_with()
    cuda.synchronize.assert_called_once_with()
    cuda.profiler.stop.assert_called_once_with()
    flush.assert_called_once_with(blocking=True)
    assert caplog.record_tuples == [
        ("library.training.loop", logging.WARNING, message) for message in warnings
    ]
    assert state.profile_started is False
    assert state.profile_range is None
    exit_process.assert_called_once_with(0)
