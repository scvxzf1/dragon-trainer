"""CPU-only checks for training diagnostics and best-effort writes."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from web.services.training import gpu, history_ops, launcher_job, resume, service_state

PRIVATE = "private-test-marker"


def _check_log(caplog, module, level, error_type, message):
    [record] = [r for r in caplog.records if r.name == module.__name__]
    assert record.levelno == level
    assert error_type.__name__ in record.getMessage()
    assert message in record.getMessage()
    assert PRIVATE not in caplog.text
    assert record.exc_info is None


def test_gpu_unavailable_is_diagnostic_only(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger=gpu.__name__)
    missing = FileNotFoundError(errno.ENOENT, PRIVATE, str(tmp_path / PRIVATE))
    stats = asyncio.run(gpu.get_gpu_stats(create_subprocess_exec=AsyncMock(side_effect=missing)))
    assert stats == {}
    _check_log(caplog, gpu, logging.DEBUG, FileNotFoundError, os.strerror(errno.ENOENT))
    assert str(tmp_path) not in caplog.text


def test_gpu_processing_error_is_not_a_probe_failure(monkeypatch):
    proc = SimpleNamespace(communicate=AsyncMock(return_value=(b"0,1,2,3,4", None)))
    monkeypatch.setattr(gpu, "aggregate_gpu_stats_rows", Mock(side_effect=ValueError("bad aggregate")))
    with pytest.raises(ValueError, match="bad aggregate"):
        asyncio.run(gpu.get_gpu_stats(create_subprocess_exec=AsyncMock(return_value=proc)))


def test_history_missing_directory_logs_without_disclosing_path(tmp_path, caplog):
    task = SimpleNamespace(current_task_dir=tmp_path / PRIVATE)
    history_ops._append_history_jsonl(task, "logs.jsonl", {"line": PRIVATE})
    _check_log(caplog, history_ops, logging.WARNING, FileNotFoundError, os.strerror(errno.ENOENT))
    assert str(tmp_path) not in caplog.text


@pytest.mark.parametrize("error_type", [TypeError, RuntimeError])
def test_history_failure_does_not_prevent_next_record(tmp_path, caplog, monkeypatch, error_type):
    task = SimpleNamespace(current_task_dir=tmp_path)
    with monkeypatch.context() as patch:
        if error_type is RuntimeError:
            patch.setattr(history_ops, "_json_safe_training_payload", Mock(side_effect=RuntimeError(PRIVATE)))
        history_ops._append_history_jsonl(task, "logs.jsonl", {PRIVATE: object()})
    _check_log(caplog, history_ops, logging.WARNING, error_type, "JSONL")

    history_ops._append_history_jsonl(task, "logs.jsonl", {"loss": float("nan")})
    assert json.loads((tmp_path / "logs.jsonl").read_text(encoding="utf-8")) == {"loss": "NaN"}


@pytest.mark.parametrize(("operation", "error_type", "level"), [
    ("write", BrokenPipeError, logging.DEBUG),
    ("flush", ValueError, logging.DEBUG),
    ("write", RuntimeError, logging.WARNING),
])
def test_terminal_failure_does_not_interrupt_output(monkeypatch, caplog, operation, error_type, level):
    caplog.set_level(logging.DEBUG, logger=launcher_job.__name__)
    stream = Mock()
    getattr(stream, operation).side_effect = error_type(PRIVATE)
    monkeypatch.setattr(launcher_job, "sys", SimpleNamespace(stdout=stream))
    launcher_job._write_terminal(None, PRIVATE)
    _check_log(caplog, launcher_job, level, error_type, "stdout")


def _diagnose(tmp_path, error):
    return resume._resume_checkpoint_diagnostic(
        {"output_dir": "run"},
        resolve_display_path=lambda _: tmp_path,
        display_project_path=lambda _: "run",
        path_exists=Path.exists,
        float_or_none=float,
        resolve_output_root=Mock(side_effect=error),
        path_is_relative_to=Path.is_relative_to,
        is_web_runtime_dir=lambda _: False,
    )


@pytest.mark.parametrize("error_type", [OSError, ValueError])
def test_resume_path_failure_uses_existing_reason(tmp_path, caplog, error_type):
    caplog.set_level(logging.DEBUG, logger=resume.__name__)
    diagnostic = _diagnose(tmp_path, error_type(PRIVATE))
    assert diagnostic["reason"].startswith("输出目录里没有完整续训状态目录")
    _check_log(caplog, resume, logging.DEBUG, error_type, "output root")


def test_resume_unexpected_error_propagates(tmp_path):
    with pytest.raises(RuntimeError, match="unexpected"):
        _diagnose(tmp_path, RuntimeError("unexpected"))


@pytest.mark.parametrize("restore", [True, False])
@pytest.mark.parametrize("error_type", [PermissionError, RuntimeError])
def test_queue_secondary_write_failure_preserves_state(tmp_path, monkeypatch, caplog, restore, error_type):
    primary = tmp_path / "queue.json"
    backup = tmp_path / "queue.json.bak"
    monkeypatch.setattr(service_state, "_queue_file", lambda: primary)
    payload = {"items": [{"id": PRIVATE}]}
    write = service_state._write_json_atomic

    def fail_one_write(path, data):
        if path == (primary if restore else backup):
            raise error_type(PRIVATE)
        write(path, data)

    monkeypatch.setattr(service_state, "_write_json_atomic", fail_one_write)
    if restore:
        primary.write_text("{broken", encoding="utf-8")
        write(backup, payload)
        assert service_state._read_training_queue_state() == payload
        assert primary.read_text(encoding="utf-8") == "{broken"
    else:
        service_state._write_training_queue_state(payload)
        assert json.loads(primary.read_text(encoding="utf-8")) == payload
    _check_log(caplog, service_state, logging.WARNING, error_type, "restore failed" if restore else "backup failed")


def test_queue_primary_write_failure_still_propagates(tmp_path, monkeypatch):
    primary = tmp_path / "queue.json"
    monkeypatch.setattr(service_state, "_queue_file", lambda: primary)
    write = Mock(side_effect=OSError("primary failed"))
    monkeypatch.setattr(service_state, "_write_json_atomic", write)
    with pytest.raises(OSError, match="primary failed"):
        service_state._write_training_queue_state({})
    write.assert_called_once_with(primary, {})
