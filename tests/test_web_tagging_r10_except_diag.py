"""CPU-only checks for local tagging cleanup and stderr diagnostics."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from web.services import tagging
from web.services.tagging import local_worker
from web.services.tagging.providers import LocalTaggingError, factory, onnx_base

_PRIVATE = "private-diagnostic-marker"


@pytest.fixture(autouse=True)
def _check_logs(caplog):
    caplog.set_level(logging.DEBUG, logger=tagging.__name__)
    yield
    for record in caplog.get_records("call"):
        if record.name.startswith(tagging.__name__):
            assert _PRIVATE not in record.getMessage()
            assert record.exc_info is None


def _test_provider(monkeypatch, close):
    async def inline(func):
        return func()

    tagger = SimpleNamespace(is_available=lambda: (True, "ready"), close=close)
    monkeypatch.setattr(tagging, "asyncio", SimpleNamespace(to_thread=inline))
    monkeypatch.setattr(tagging, "load_settings", lambda: {"provider": "wd14", "api_key": _PRIVATE})
    monkeypatch.setattr(tagging, "get_tagger", lambda *_: tagger)
    service = tagging.TaggingService.__new__(tagging.TaggingService)
    result = asyncio.run(service.test_provider())
    assert result["ok"] and result["message"] == "ready"


def _run_worker(monkeypatch, close):
    stream = io.StringIO()
    request = {"provider": "wd14", "settings": {"device": "cpu"}, "images": ["sample.png"]}
    tagger = SimpleNamespace(prepare=lambda: None, tag=lambda *_a, **_kw: [{"tags": []}], close=close)
    monkeypatch.setattr(local_worker, "_arm_parent_death_signal", lambda: None)
    monkeypatch.setattr(local_worker, "_protocol_stream", lambda: contextlib.nullcontext(stream))
    monkeypatch.setattr(local_worker, "_read_request", lambda: request)
    monkeypatch.setattr(factory, "get_tagger", lambda *_: tagger)
    assert local_worker.run() == 0
    assert [json.loads(line)["type"] for line in stream.getvalue().splitlines()] == [
        "ready",
        "result",
        "complete",
    ]


def _cpu_session(monkeypatch, close=None):
    session = SimpleNamespace(
        get_providers=lambda: ["CPUExecutionProvider"],
        get_inputs=lambda: [SimpleNamespace(name="input")],
        get_outputs=lambda: [],
        close=close,
    )
    ort = SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        InferenceSession=Mock(return_value=session),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    return ort


def _reject_session(monkeypatch, close):
    ort = _cpu_session(monkeypatch, close)
    tagger = onnx_base.OnnxTaggerBase({"device": "cuda", "gpu_index": 2})
    with pytest.raises(LocalTaggingError, match="GPU 2 未能启用 CUDAExecutionProvider"):
        tagger._create_session(Path("model.onnx"))
    ort.InferenceSession.assert_called_once()
    assert tagger._session is None


def _replace_session(monkeypatch, close):
    ort = _cpu_session(monkeypatch)
    tagger = onnx_base.OnnxTaggerBase()
    tagger._model_path = Path("model.onnx")
    tagger._session = SimpleNamespace(close=close)
    assert tagger._fallback_to_cpu_session()
    assert tagger._session is ort.InferenceSession.return_value


_CLOSE_CASES = [_test_provider, _run_worker, _reject_session, _replace_session]


@pytest.mark.parametrize("run", _CLOSE_CASES)
@pytest.mark.parametrize("error", [OSError, RuntimeError])
def test_close_preserves_outcome_and_logs_only_error_type(monkeypatch, caplog, run, error):
    close = Mock(side_effect=error(_PRIVATE))
    run(monkeypatch, close)
    close.assert_called_once_with()
    assert any("close" in msg and error.__name__ in msg for msg in caplog.messages)


@pytest.mark.parametrize("run", _CLOSE_CASES)
def test_close_propagates_programming_error(monkeypatch, run):
    with pytest.raises(TypeError, match="close bug"):
        run(monkeypatch, Mock(side_effect=TypeError("close bug")))


def test_missing_embedded_stderr_is_optional(monkeypatch, caplog):
    monkeypatch.setattr(onnx_base, "sys", SimpleNamespace(stderr=None))
    with onnx_base.silenced_fd_stderr():
        assert "stderr" in caplog.text


@pytest.mark.parametrize("error", [OSError, ValueError])
def test_stderr_flush_failure_preserves_cpu_fallback(monkeypatch, caplog, error):
    stderr = SimpleNamespace(flush=Mock(side_effect=error(_PRIVATE)))
    monkeypatch.setattr(onnx_base, "sys", SimpleNamespace(stderr=stderr))
    ort = _cpu_session(monkeypatch)
    tagger = onnx_base.OnnxTaggerBase({"device": "auto"})
    tagger._create_session(Path("model.onnx"))
    ort.InferenceSession.assert_called_once()
    assert not tagger._using_gpu and "CPU" in tagger.runtime_warning
    assert any("stderr" in msg and error.__name__ in msg for msg in caplog.messages)


def test_stderr_flush_bug_does_not_trigger_provider_fallback(monkeypatch):
    stderr = SimpleNamespace(flush=Mock(side_effect=TypeError("flush bug")))
    monkeypatch.setattr(onnx_base, "sys", SimpleNamespace(stderr=stderr))
    ort = _cpu_session(monkeypatch)
    with pytest.raises(TypeError, match="flush bug"):
        onnx_base.OnnxTaggerBase()._create_session(Path("model.onnx"))
    ort.InferenceSession.assert_not_called()
