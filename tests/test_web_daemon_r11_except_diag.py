"""Diagnostics for recoverable WebUI and daemon failures."""

from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from safetensors import SafetensorError

from scripts.daemon import gpu, manager
from tests.web_config_test_support import (
    _patch_config_service_paths,
    _write_minimal_config_tree,
)
from web.services import config_service, data_management_service, model_file_service
from web.services.config import merge, preflight
from web.services.tagging import download_jobs, tag_dictionary

PRIVATE = "private-marker"
DOWNLOAD_SERVICES = [
    download_jobs.ModelDownloadService,
    tag_dictionary.TagDictionaryService,
]


def _assert_diagnostic(caplog, logger_name, level, *fragments):
    records = [record for record in caplog.records if record.name == logger_name]
    assert len(records) == 1
    record = records[0]
    assert record.levelno == level
    assert all(fragment in record.getMessage() for fragment in fragments)
    assert record.exc_info is None
    assert PRIVATE not in caplog.text


@pytest.mark.parametrize("service_type", DOWNLOAD_SERVICES)
@pytest.mark.parametrize("outcome", ["success", "cancel", "failure"])
def test_download_task_completion(service_type, outcome, caplog):
    async def download():
        if outcome == "failure":
            raise RuntimeError(f"token={PRIVATE}")

    async def run():
        service = service_type()
        task = asyncio.create_task(download())
        service._tasks.add(task)
        if outcome == "cancel":
            task.cancel()
        await asyncio.wait([task])
        service._task_done(task)
        assert task not in service._tasks

    with caplog.at_level(logging.DEBUG, logger=service_type.__module__):
        asyncio.run(run())
    if outcome == "failure":
        _assert_diagnostic(
            caplog, service_type.__module__, logging.WARNING, "download", "RuntimeError"
        )
    else:
        assert not [r for r in caplog.records if r.name == service_type.__module__]


@pytest.mark.parametrize("service_type", DOWNLOAD_SERVICES)
def test_download_task_exception_retrieval_failure(service_type, caplog):
    task = Mock()
    task.exception.side_effect = ValueError(PRIVATE)
    service_type()._task_done(task)
    _assert_diagnostic(
        caplog, service_type.__module__, logging.WARNING, "retrieve", "ValueError"
    )


@pytest.mark.parametrize(
    ("failure", "detail"),
    [
        (subprocess.TimeoutExpired(PRIVATE, 5), "within 5s"),
        (PermissionError(PRIVATE), "reap"),
    ],
)
def test_monitor_logs_wait_failure_and_finalizes(failure, detail, caplog):
    worker = manager.JobManager()
    job = SimpleNamespace(id=PRIVATE)
    popen = Mock()
    popen.poll.return_value = 0
    popen.wait.side_effect = failure
    worker._popens[job.id] = popen
    with patch.object(worker, "_finalize_from_exit") as finalize:
        worker._monitor(job, popen=popen)
    popen.wait.assert_called_once_with(timeout=5)
    assert job.id not in worker._popens
    finalize.assert_called_once_with(job, popen)
    _assert_diagnostic(
        caplog,
        manager.logger.name,
        logging.WARNING,
        "process",
        type(failure).__name__,
        detail,
    )


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_monitor_propagates_wait_interrupt(interrupt):
    popen = Mock()
    popen.poll.return_value = 0
    popen.wait.side_effect = interrupt()
    with pytest.raises(interrupt) as caught:
        manager.JobManager()._monitor(SimpleNamespace(id="test"), popen=popen)
    assert caught.value is popen.wait.side_effect


@pytest.mark.parametrize(
    ("probe", "empty"), [(gpu._gpu_mem_nvml, (0, 0)), (gpu._gpu_pids_nvml, set())]
)
@pytest.mark.parametrize("interrupted", [False, True])
def test_nvml_shutdown_preserves_probe_outcome(
    probe, empty, interrupted, monkeypatch, caplog
):
    nvml = Mock()
    nvml.nvmlDeviceGetCount.return_value = 0
    nvml.nvmlShutdown.side_effect = RuntimeError(PRIVATE)
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    with caplog.at_level(logging.DEBUG, logger=gpu.logger.name):
        if interrupted:
            primary = KeyboardInterrupt()
            nvml.nvmlDeviceGetCount.side_effect = primary
            with pytest.raises(KeyboardInterrupt) as caught:
                probe()
            assert caught.value is primary
        else:
            assert probe() == empty
    nvml.nvmlShutdown.assert_called_once_with()
    _assert_diagnostic(
        caplog, gpu.logger.name, logging.DEBUG, "nvmlShutdown", "RuntimeError"
    )


@pytest.mark.parametrize(
    ("family", "label"), [("z_image", "Z-Image"), ("moss_image", "MOSS-Image")]
)
@pytest.mark.parametrize("error_type", [OSError, SafetensorError])
def test_preflight_header_warning_keeps_component_checks(
    family, label, error_type, tmp_path, monkeypatch, caplog
):
    configs, _ = _write_minimal_config_tree(tmp_path)
    _patch_config_service_paths(monkeypatch, tmp_path)
    key = "pretrained_model_name_or_path"
    model = tmp_path / f"{PRIVATE}.safetensors"
    model.touch()
    (configs / "imported" / "header.toml").write_text(
        f'model_family = "{family}"\n{key} = "{model.name}"\n', encoding="utf-8"
    )
    with (
        patch(
            "library.quantization.qtip_format.inspect_qtip_checkpoint",
            side_effect=error_type(PRIVATE),
        ),
        patch(
            "library.models.z_image.weights.validate_z_image_single_file"
        ) as validate,
        patch.object(preflight, "check_mixed_nf4") as check_nf4,
    ):
        result = config_service.preflight_training_config(
            "lora", "default", "imported", config_file="configs/imported/header.toml"
        )

    if family == "z_image":
        validate.assert_called_once_with(str(model), "transformer")
    check_nf4.assert_called_once()
    assert [item["level"] for item in result["checks"] if item["key"] == key] == ["ok"]
    _assert_diagnostic(
        caplog,
        preflight.__name__,
        logging.WARNING,
        label,
        "transformer",
        "header",
        error_type.__name__,
    )


def test_method_scan_failure_returns_empty_list(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(config_service, "CONFIGS_DIR", tmp_path)
    (tmp_path / "methods").mkdir()
    with patch.object(Path, "glob", side_effect=PermissionError(PRIVATE)):
        assert merge.list_methods() == []
    _assert_diagnostic(
        caplog, merge.__name__, logging.WARNING, "methods", "PermissionError"
    )


@pytest.mark.parametrize("error_type", [OSError, RuntimeError, ValueError])
def test_bad_runtime_path_is_skipped(error_type, caplog):
    service = data_management_service.DataManagementService(None)
    with (
        caplog.at_level(logging.DEBUG, logger=data_management_service.__name__),
        patch.object(Path, "expanduser", side_effect=error_type(PRIVATE)),
    ):
        assert service._known_paths(PRIVATE) == []
    _assert_diagnostic(
        caplog,
        data_management_service.__name__,
        logging.DEBUG,
        "runtime path",
        error_type.__name__,
    )


@pytest.mark.parametrize("failure_at", ["resolve", "is_dir"])
def test_bad_model_hint_keeps_fallback_root(failure_at, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(model_file_service, "anima_home", lambda: tmp_path)
    monkeypatch.setattr(model_file_service, "_model_roots", list)
    resolve = Mock()
    if failure_at == "resolve":
        resolve.side_effect = OSError(PRIVATE)
    else:
        resolve.return_value.is_file.return_value = False
        resolve.return_value.is_dir.side_effect = OSError(PRIVATE)
    monkeypatch.setattr(model_file_service, "_resolve_path", resolve)
    with caplog.at_level(logging.DEBUG, logger=model_file_service.__name__):
        assert model_file_service._collect_locate_roots(PRIVATE) == [tmp_path.resolve()]
    _assert_diagnostic(
        caplog, model_file_service.__name__, logging.DEBUG, "hint", "OSError"
    )
