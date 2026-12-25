"""Failure boundaries for cache audits and optional WebUI training helpers."""

import io
import json
import logging
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from library.datasets import cache_governance as cache
from web.services import settings_service, training_service
from web.services.data_management_cache import DataManagementCacheService
from web.services.training import gpu, history_config_chips, history_store, launch_support, runtime_common


@pytest.mark.parametrize(
    "name,content,reason,error",
    [
        ("a_anima_te.safetensors", struct.pack("<Q", 1) + b"{", "corrupt_safetensors_header", "JSONDecodeError"),
        ("a_anima_te.safetensors", struct.pack("<Q", 1) + b"\xff", "corrupt_safetensors_header", "UnicodeDecodeError"),
        ("a_512x512_anima.npz", b"bad archive", "corrupt_npz_header", "BadZipFile"),
    ],
)
def test_cache_audit_preserves_corruption_reason(tmp_path, caplog, name, content, reason, error):
    (tmp_path / name).write_bytes(content)
    with caplog.at_level(logging.DEBUG, logger=cache.__name__):
        (item,) = cache.audit_cache_directory(tmp_path, active_family="anima")["items"]
    assert (item["status"], item["reason"]) == ("schema_drifted", reason)
    assert f"reason={reason} error={error}" in caplog.text
    assert name not in caplog.text


@pytest.mark.parametrize(
    "name,reader,method",
    [
        ("a_anima_te.safetensors", Path, "open"),
        ("a_512x512_anima.npz", cache.zipfile, "ZipFile"),
    ],
)
@pytest.mark.parametrize("error", [PermissionError, RuntimeError, MemoryError, KeyboardInterrupt, SystemExit])
def test_unreadable_cache_cannot_enter_cleanup_plan(tmp_path, name, reader, method, error):
    (tmp_path / name).write_bytes(b"12345678")
    with patch.object(reader, method, side_effect=error("read failed")), pytest.raises(error, match="read failed"):
        cache.build_cache_cleanup_plan(tmp_path, active_family="anima", categories=["schema_drifted"])


def test_confirmed_cleanup_aborts_if_archive_becomes_unreadable(tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMA_HOME", str(tmp_path))
    monkeypatch.setattr(settings_service, "resolve_output_root", lambda: tmp_path / "runs")
    archive = tmp_path / "post_image_dataset" / "a_512x512_anima.npz"
    archive.parent.mkdir()
    archive.write_bytes(b"bad archive")
    service = DataManagementCacheService({"training_service": SimpleNamespace(status="idle", _queue={"items": []})})
    scope = {"root_id": "postprocessed-dataset", "model_family": "anima", "categories": ["schema_drifted"]}
    plan = service.preview_cleanup(**scope)
    assert plan["expected_items"] == [archive.name] and not plan["blocked"]
    with patch.object(cache.zipfile, "ZipFile", side_effect=PermissionError("access revoked")):
        with pytest.raises(PermissionError, match="access revoked"):
            service.cleanup(
                **scope, confirmed=True, expected_items=plan["expected_items"], plan_revision=plan["plan_revision"]
            )
    assert archive.read_bytes() == b"bad archive"


def test_zip_directory_io_failure_is_not_a_corrupt_header(tmp_path):
    archive = tmp_path / "a_512x512_anima.npz"
    archive.write_bytes(b"x" * 64)
    failure = OSError("directory read failed")
    stream = io.BytesIO(archive.read_bytes())
    with patch.object(stream, "read", side_effect=failure), patch.object(io, "open", return_value=stream):
        with pytest.raises(OSError) as caught:
            cache.build_cache_cleanup_plan(tmp_path, active_family="anima", categories=["schema_drifted"])
    assert caught.value is failure


def test_bad_archive_does_not_inherit_callers_io_error(tmp_path):
    (tmp_path / "a_512x512_anima.npz").write_bytes(b"bad archive")
    try:
        raise FileNotFoundError("unrelated file")
    except FileNotFoundError:
        (item,) = cache.audit_cache_directory(tmp_path, active_family="anima")["items"]
    assert item["reason"] == "corrupt_npz_header"


@pytest.mark.parametrize("family", ["", "  ", "unknown"])
def test_invalid_family_blocks_cache_audit_and_cleanup(tmp_path, family):
    with pytest.raises(ValueError, match="cache_governance model_family"):
        cache.audit_cache_directory(tmp_path, active_family=family)
    with pytest.raises(ValueError, match="cache_governance model_family"):
        cache.build_cache_cleanup_plan(tmp_path, active_family=family, categories=["foreign_family"])


def test_gpu_query_timeout_keeps_name_fallback(caplog):
    runner = Mock(side_effect=[subprocess.TimeoutExpired("unlogged-command", 5), "0, A100"])
    with caplog.at_level(logging.DEBUG, logger=gpu.__name__):
        assert gpu.query_gpu_compute_capabilities([0], runner=runner) == {0: (8, 0)}
    assert "fields=index,compute_cap error=TimeoutExpired" in caplog.text
    assert "unlogged-command" not in caplog.text


def test_gpu_query_missing_executable_logs_and_returns_unknown(caplog):
    with patch.object(gpu.subprocess, "run", side_effect=FileNotFoundError):
        with caplog.at_level(logging.DEBUG, logger=gpu.__name__):
            assert gpu._query_nvidia_smi("index,name") is None
    assert "fields=index,name error=FileNotFoundError" in caplog.text


def test_gpu_decode_failure_still_refuses_unresolved_device(caplog):
    error = UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid byte")
    with caplog.at_level(logging.DEBUG, logger=gpu.__name__):
        with pytest.raises(ValueError, match=gpu.GPU_WHITELIST_UNAUTHORIZED):
            gpu.ensure_gpu_whitelist_authorized([0], runner=Mock(side_effect=error))
    assert any(r.name == gpu.__name__ and "error=UnicodeDecodeError" in r.getMessage() for r in caplog.records)


def test_invalid_history_snapshot_keeps_variant_hint(caplog):
    with caplog.at_level(logging.DEBUG, logger=history_config_chips.__name__):
        chips = history_config_chips.history_config_chips_from_snapshot_text('x = "unfinished', variant="lokr")
    assert chips["training_variant"] == "lokr"
    assert chips["model_family"] == ""
    assert chips["base_compute"] == ""
    assert "fallback=defaults error=TOMLDecodeError" in caplog.text
    assert "unfinished" not in caplog.text


def test_unavailable_snapshot_logs_and_keeps_metadata(tmp_path, caplog):
    snapshot = tmp_path / "config.snapshot.toml"
    snapshot.write_text('model_family = "anima"', encoding="utf-8")
    with patch.object(Path, "read_text", side_effect=PermissionError(str(snapshot))):
        with caplog.at_level(logging.DEBUG, logger=history_config_chips.__name__):
            chips = history_config_chips.history_config_chips_for_task_dir(tmp_path, metadata_family="z_image")
    assert chips["model_family"] == "z_image"
    assert "fallback=metadata error=PermissionError" in caplog.text
    assert str(snapshot) not in caplog.text


@pytest.mark.parametrize("value", ['""', '"  "', '"unknown"', '{}', '"unfinished'])
def test_history_summary_does_not_replace_invalid_family_with_stale_metadata(tmp_path, value):
    meta = {"model_family": "anima"}
    assert history_store._history_summary(meta, tmp_path)["model_family"] == "anima"
    (tmp_path / "config.snapshot.toml").write_text(f"model_family = {value}", encoding="utf-8")
    for _ in range(2):
        assert history_store._history_summary(meta, tmp_path)["model_family"] == ""


@pytest.mark.parametrize("content,error", [(b'x = "unfinished', "TomlDecodeError"), (b"\xff", "UnicodeDecodeError")])
def test_invalid_runtime_config_is_never_rewritten(tmp_path, caplog, content, error):
    config = tmp_path / "config.runtime.toml"
    config.write_bytes(content)
    with caplog.at_level(logging.WARNING, logger=launch_support.__name__):
        assert launch_support._resolve_memory_probe_auto_config(str(config), tmp_path / "probe.jsonl") is False
    assert config.read_bytes() == content
    assert f"key=memory_probe_jsonl error={error}" in caplog.text
    assert "unfinished" not in caplog.text and str(tmp_path) not in caplog.text


def test_toml_serialization_logs_json_fallback_without_values(caplog):
    data = {"label": "unlogged-value"}
    with patch.object(runtime_common.toml, "dumps", side_effect=TypeError(data["label"])):
        with caplog.at_level(logging.WARNING, logger=runtime_common.__name__):
            assert json.loads(training_service.toml_dumps_sorted(data)) == data
    assert any(r.name == runtime_common.__name__ and r.levelno == logging.WARNING for r in caplog.records)
    assert "fallback=json error=TypeError" in caplog.text
    assert data["label"] not in caplog.text


def test_auto_path_rewrite_uses_facade_serializer(tmp_path, monkeypatch):
    config = tmp_path / "config.runtime.toml"
    config.write_text('memory_probe_jsonl = "auto"', encoding="utf-8")
    target = tmp_path / "probe.jsonl"
    serialize = Mock(wraps=training_service.toml_dumps_sorted)
    monkeypatch.setattr(training_service, "toml_dumps_sorted", serialize)
    assert training_service._resolve_memory_probe_auto_config(str(config), target)
    serialize.assert_called_once_with({"memory_probe_jsonl": str(target)})
    assert launch_support.toml.loads(config.read_text(encoding="utf-8"))["memory_probe_jsonl"] == str(target)


@pytest.mark.parametrize("error", [RuntimeError, MemoryError, KeyboardInterrupt, SystemExit])
def test_unexpected_training_helper_errors_propagate(tmp_path, error):
    config = tmp_path / "config.runtime.toml"
    config.write_text('memory_probe_jsonl = "auto"', encoding="utf-8")
    with pytest.raises(error, match="probe failed"):
        gpu.query_gpu_compute_capabilities(runner=Mock(side_effect=error("probe failed")))
    with patch.object(history_config_chips.tomllib, "loads", side_effect=error("snapshot failed")), pytest.raises(
        error, match="snapshot failed"
    ):
        history_config_chips.history_config_chips_from_snapshot_text("x = 1")
    with patch.object(launch_support.toml, "loads", side_effect=error("load failed")), pytest.raises(
        error, match="load failed"
    ):
        launch_support._resolve_memory_probe_auto_config(str(config), tmp_path / "probe.jsonl")
    with patch.object(runtime_common.toml, "dumps", side_effect=error("dump failed")), pytest.raises(
        error, match="dump failed"
    ):
        runtime_common.toml_dumps_sorted({"x": 1})
