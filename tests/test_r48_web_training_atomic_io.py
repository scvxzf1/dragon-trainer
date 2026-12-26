"""Regression tests for atomic training metadata, dataset and config writes."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import toml
from PIL import Image

from tests.training_resume_test_support import _patch_runtime_service_paths, _write_web_runtime_dir
from web.services.atomic_io import atomic_write_text
from web.services.training import launch_support, runtime_datasets, runtime_resume, runtime_state, storage


def _check_replace_failure(path, write, old_text, error_type=OSError):
    path.write_text(old_text, encoding="utf-8")
    old_bytes = path.read_bytes()
    replace = os.replace
    failure = error_type("replace failed")
    attempts = 0

    def fail_target(src, dst):
        nonlocal attempts
        if Path(dst) == path:
            attempts += 1
            # Fail only once so a fallback write cannot hide the original error.
            if attempts == 1:
                assert Path(src).parent == path.parent
                assert Path(src).suffix == ".tmp"
                assert Path(src).read_bytes() != old_bytes
                assert path.read_bytes() == old_bytes
                raise failure
        return replace(src, dst)

    with patch("os.replace", side_effect=fail_target), pytest.raises(error_type) as caught:
        write()
    assert caught.value is failure
    assert attempts == 1
    assert path.read_bytes() == old_bytes
    assert not list(path.parent.glob("*.tmp"))


@pytest.mark.parametrize("run_meta", [False, True], ids=["storage", "run-meta"])
def test_atomic_json(tmp_path, run_meta):
    path = tmp_path / "run.meta.json"
    payload = {"run_dir": "训练", "empty": ""}

    def write():
        if run_meta:
            runtime_state._write_runtime_run_meta(tmp_path, payload)
        else:
            storage._write_json(path, payload)

    with patch.object(Path, "unlink") as unlink:
        write()
        unlink.assert_not_called()
    expected = {"run_dir": "训练"} if run_meta else payload
    assert path.read_text(encoding="utf-8") == json.dumps(expected, ensure_ascii=False, indent=2)
    _check_replace_failure(path, write, '{"run_dir": "旧目录"}')


def test_json_does_not_take_over_another_writers_temp_file(tmp_path):
    path = tmp_path / "run.meta.json"
    path.write_bytes(b'{"old": true}')
    pending = tmp_path / f".{path.name}.{os.getpid()}.123.tmp"
    pending.write_bytes(b'{"pending": true}')

    with patch("time.time_ns", return_value=123), pytest.raises(FileExistsError) as caught:
        storage._write_json_atomic(path, {"new": True})
    assert Path(caught.value.filename) == pending
    assert path.read_bytes() == b'{"old": true}'
    assert pending.read_bytes() == b'{"pending": true}'


def test_json_interrupted_during_fsync_cleans_up_before_replace(tmp_path):
    path = tmp_path / "run.meta.json"
    path.write_bytes(b'{"old": true}')
    interrupt = KeyboardInterrupt()
    with patch("os.fsync", side_effect=interrupt), pytest.raises(KeyboardInterrupt) as caught:
        storage._write_json_atomic(path, {"new": True})
    assert caught.value is interrupt
    assert path.read_bytes() == b'{"old": true}'
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("error_type", [OSError, KeyboardInterrupt])
def test_failed_run_meta_write_keeps_delete_guard(tmp_path, monkeypatch, error_type):
    run_dir = _write_web_runtime_dir(tmp_path, "run")
    monkeypatch.setattr(runtime_state, "resolve_output_root", lambda: tmp_path)
    item = {"runtime_config_file": str(run_dir / "config.runtime.toml")}
    old = {"runtime_config_file": str(tmp_path / "other" / "config.runtime.toml")}

    def write():
        runtime_state._write_runtime_run_meta(run_dir, item)

    _check_replace_failure(run_dir / "run.meta.json", write, json.dumps(old), error_type)
    assert runtime_state._read_runtime_run_meta(run_dir) == old
    with pytest.raises(ValueError, match="runtime 元数据不匹配"):
        runtime_state._delete_queue_item_runtime_dir(item)
    assert (run_dir / "config.runtime.toml").is_file()


@pytest.mark.parametrize(
    "relative_path",
    [
        "source/captions.json",
        "source/results.json",
        "trigger-clone-source/captions.json",
        "trigger-clone-source/trigger-clone-results.json",
    ],
)
def test_atomic_dataset_json(tmp_path, monkeypatch, relative_path):
    _patch_runtime_service_paths(monkeypatch, tmp_path)
    source = tmp_path / "输入"
    source.mkdir()
    Image.new("RGB", (8, 8)).save(source / "sample.png")
    caption = "solo, forest, moonlight, blue sky"
    (source / "captions.json").write_text(json.dumps({"sample.png": [caption]}), encoding="utf-8")
    group = tmp_path / "group"
    target = group / relative_path
    clone = target.parent.name == "trigger-clone-source"

    def write():
        if clone:
            row = {"trigger_clone": {"enabled": True, "prompt": "触发词", "num_repeats": 2}}
            runtime_datasets._prepare_runtime_trigger_clone_source(row, group, str(source))
        else:
            row = {"nl_tag_mix": {"enabled": True, "tag_ratio": 1.0}}
            runtime_datasets._prepare_runtime_nl_tag_mix_source(row, group, str(source))

    with patch.object(runtime_datasets, "atomic_write_text", wraps=atomic_write_text) as writer:
        write()
    text = target.read_text(encoding="utf-8")
    writer.assert_any_call(target, text, encoding="utf-8")
    data = json.loads(text)
    assert text == json.dumps(data, ensure_ascii=False, indent=2)
    if target.name == "captions.json":
        assert data == {"sample.png": ["触发词" if clone else caption]}
    else:
        assert data["total"] == len(data["items"]) == 1
    _check_replace_failure(target, write, '{"old": true}')


@pytest.mark.parametrize("mode", ["merged", "continue", "missing"])
def test_atomic_config_snapshot(tmp_path, monkeypatch, mode):
    target = tmp_path / "snapshot.toml"
    source = tmp_path / "source.toml"
    monkeypatch.setattr(launch_support, "load_merged_config", lambda *args: {"name": "普通"})
    monkeypatch.setattr(launch_support, "apply_auto_data_dirs", lambda cfg: cfg)
    options = {}
    if mode != "merged":
        options["config_file"] = str(source)
    if mode == "continue":
        source.write_text('name = "续训"\n', encoding="utf-8")
        options["continue_info"] = {"continue_from_weight_abs_path": str(tmp_path / "start.safetensors")}

    def write():
        launch_support._write_config_snapshot(target, "demo", "default", "methods", **options)

    with patch.object(launch_support, "atomic_write_text", wraps=atomic_write_text) as writer:
        write()
    text = target.read_text(encoding="utf-8")
    writer.assert_called_once_with(target, text, encoding="utf-8")
    if mode == "missing":
        assert text == "# 无法生成配置快照: 续训配置快照不存在\n"
    elif mode == "continue":
        assert toml.loads(text) == {"name": "续训"}
        assert '# training_mode = "continue_lora"' in text
    else:
        assert toml.loads(text) == {"name": "普通"}
    _check_replace_failure(target, write, 'name = "旧快照"\n')


def test_atomic_runtime_auto_path(tmp_path):
    target = tmp_path / "config.runtime.toml"
    probe = tmp_path / "probe.jsonl"
    original = 'memory_probe_jsonl = "auto"\n'
    target.write_text(original, encoding="utf-8")

    def write():
        assert launch_support._resolve_memory_probe_auto_config(str(target), probe)

    with patch.object(launch_support, "atomic_write_text", wraps=atomic_write_text) as writer:
        write()
    text = target.read_text(encoding="utf-8")
    writer.assert_called_once_with(target, text, encoding="utf-8")
    assert toml.loads(text) == {"memory_probe_jsonl": str(probe)}
    _check_replace_failure(target, write, original)


@pytest.mark.parametrize("filename", ["dataset.runtime.toml", "config.runtime.toml"])
def test_atomic_resume_config(tmp_path, monkeypatch, filename):
    _patch_runtime_service_paths(monkeypatch, tmp_path)
    source = tmp_path / "config.runtime.toml"
    source.write_text(
        'source_image_dir = "images"\nresized_image_dir = "resized"\nlora_cache_dir = "cache"\n',
        encoding="utf-8",
    )
    run_dir = tmp_path / "retry"
    target = run_dir / filename
    monkeypatch.setattr(runtime_resume, "resolve_output_root", lambda: tmp_path)
    monkeypatch.setattr(runtime_resume, "_unique_runtime_dir", lambda root, stem: run_dir)

    def write():
        runtime_resume._clone_frozen_runtime_config(str(source), reset_data_dirs=True)

    with patch.object(runtime_resume, "atomic_write_text", wraps=atomic_write_text) as writer:
        write()
    text = target.read_text(encoding="utf-8")
    writer.assert_any_call(target, text, encoding="utf-8")
    cfg = toml.loads(text)
    if filename == "dataset.runtime.toml":
        assert cfg["datasets"][0]["subsets"][0]["custom_attributes"]["source_dir"] == "images"
    else:
        assert Path(cfg["dataset_config"]).name == "dataset.runtime.toml"
    _check_replace_failure(target, write, 'name = "旧配置"\n')
