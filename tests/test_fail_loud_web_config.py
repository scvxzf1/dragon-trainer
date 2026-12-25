from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from web.routes import training
from web.services.config import (
    dataset_editor,
    dataset_media,
    dataset_presets_api,
    dataset_rows,
    preflight_history,
    preflight_paths,
)
from web.services.config.preflight import _check_dataset_image_dirs
from web.services.config.preflight_history import _check_output_dir_history_reuse
from web.services.model_config_service import ModelConfigFileError
from web.services.training import runtime_prepare


def test_runtime_config_read_failure_precedes_fallback_and_directory_creation(tmp_path, monkeypatch):
    source = tmp_path / "broken.toml"
    source.write_text("[broken\n", encoding="utf-8")
    monkeypatch.setattr(runtime_prepare, "load_merged_config", lambda *_: pytest.fail("unexpected fallback"))
    args = ("lora", "default", "gui-methods")
    with pytest.raises(ValueError, match="broken.toml"):
        runtime_prepare._resolve_training_runtime_info(*args, ["--output_dir=other"], str(source))
    with pytest.raises(ValueError, match="broken.toml"):
        runtime_prepare._ensure_training_data_dirs(*args, config_file=str(source))
    with pytest.raises(ValueError, match="broken.toml"):
        runtime_prepare._prepare_web_runtime_config(*args, source_config_file=str(source))
    assert list(tmp_path.iterdir()) == [source]


def test_runtime_config_empty_toml_accepts_cli_output_dir(tmp_path):
    source = tmp_path / "empty.toml"
    source.touch()
    output, sample, _ = runtime_prepare._resolve_training_runtime_info(
        "lora", "default", "gui-methods", ["--output_dir=other"], str(source),
    )
    assert (output, sample) == ("other", "other/sample")


def test_global_settings_corruption_is_reported_with_path(tmp_path, monkeypatch):
    settings = tmp_path / "settings.toml"
    settings.write_text("[global\n", encoding="utf-8")
    monkeypatch.setattr(preflight_paths, "_webui_settings_file", lambda: settings)

    with pytest.raises(ModelConfigFileError, match=str(settings)):
        preflight_paths._global_model_path_defaults({})


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({}, "datasets 必须是非空列表"),
        ({"datasets": []}, "datasets 不能为空"),
        ({"datasets": [None]}, r"datasets\[0\] 必须是对象"),
        ({"datasets": [{"subsets": {}}]}, r"subsets 必须是列表"),
        ({"datasets": [{"subsets": []}]}, r"subsets 不能为空"),
        ({"datasets": [{"subsets": [None]}]}, r"subsets\[0\] 必须是对象"),
    ],
)
def test_external_dataset_config_rows_fail_on_invalid_schema(data, message):
    with pytest.raises(ValueError, match=message):
        dataset_rows._dataset_rows_from_config(data, {})


@pytest.mark.parametrize("row", [None, {}, {"source_dir": "", "image_dir": "", "cache_dir": ""}])
def test_dataset_row_normalization_never_drops_bad_rows(row):
    with pytest.raises(ValueError, match=r"数据集行\[0\]"):
        dataset_rows._normalize_dataset_rows([row])


def test_stage_schedule_overlay_reports_corrupt_file(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset.toml"
    dataset.write_text("x = ]\n", encoding="utf-8")
    monkeypatch.setattr(
        "web.services.config.dataset_editor._dataset_config_path_from_cfg",
        lambda _cfg: dataset,
    )

    with pytest.raises(ValueError, match=str(dataset)):
        dataset_rows.merge_stage_schedule_from_dataset_config({"dataset_config": str(dataset)})


def test_preflight_external_config_error_does_not_check_stale_inline_dirs(tmp_path):
    dataset = tmp_path / "dataset.toml"
    dataset.write_text("", encoding="utf-8")
    checks = []

    _check_dataset_image_dirs(
        {
            "dataset_config": str(dataset),
            "datasets": [{"subsets": [{"image_dir": str(tmp_path / "stale")}]}],
        },
        lambda level, key, message, path=None, **_flags: checks.append(
            {"level": level, "key": key, "message": message, "path": path}
        ),
    )

    assert len(checks) == 1
    assert checks[0]["key"] == "dataset_config"
    assert checks[0]["level"] == "error"


def test_editor_save_refuses_corrupt_existing_dataset_file(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset.toml"
    original = "x = ]\n"
    dataset.write_text(original, encoding="utf-8")
    monkeypatch.setattr(dataset_editor, "load_merged_config", lambda *_args: {})
    monkeypatch.setattr(dataset_editor, "apply_auto_data_dirs", lambda cfg: cfg)
    monkeypatch.setattr(dataset_editor, "_training_config_rel_path", lambda *_args: "")
    monkeypatch.setattr(dataset_editor, "_dataset_config_rel_path", lambda *_args, **_kw: "dataset.toml")
    monkeypatch.setattr(dataset_editor, "_safe_resolve", lambda _rel: dataset)
    monkeypatch.setattr(dataset_editor, "save_raw_file", lambda *_args, **_kw: pytest.fail("must not save"))

    with pytest.raises(ValueError, match=str(dataset)):
        dataset_editor.save_dataset_editor(
            "lora", "default", "gui-methods", [{"source_dir": "images/train"}]
        )
    assert dataset.read_text(encoding="utf-8") == original


def test_preset_save_refuses_corrupt_existing_file(tmp_path, monkeypatch):
    preset = tmp_path / "preset.toml"
    original = "x = ]\n"
    preset.write_text(original, encoding="utf-8")
    monkeypatch.setattr(dataset_presets_api, "_normalize_dataset_preset_path", lambda *_args, **_kw: "preset.toml")
    monkeypatch.setattr(dataset_presets_api, "_is_dataset_preset_readonly", lambda _path: False)
    monkeypatch.setattr(dataset_presets_api, "_safe_resolve", lambda _rel: preset)
    monkeypatch.setattr(dataset_presets_api, "save_raw_file", lambda *_args, **_kw: pytest.fail("must not save"))

    with pytest.raises(ValueError, match=str(preset)):
        dataset_presets_api.save_dataset_preset(
            "preset.toml", [{"source_dir": "images/train"}]
        )
    assert preset.read_text(encoding="utf-8") == original


def test_repeats_count_reports_corrupt_config(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset.toml"
    dataset.write_text("[broken\n", encoding="utf-8")
    monkeypatch.setattr(dataset_media, "_normalize_config_rel_path", lambda raw: raw)
    monkeypatch.setattr(dataset_media, "_safe_resolve", lambda _raw: dataset)

    with pytest.raises(ValueError, match=str(dataset)):
        dataset_media._dataset_num_repeats({"dataset_config": str(dataset)})


def test_corrupt_history_metadata_blocks_reuse_scan(tmp_path):
    metadata = tmp_path / "meta.json"
    metadata.write_text("{", encoding="utf-8")

    with pytest.raises(ValueError, match=str(metadata)):
        preflight_history._read_history_meta_for_output_reuse(metadata)


def test_corrupt_history_metadata_is_a_preflight_error(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.runtime.toml").write_text("", encoding="utf-8")
    history_meta = tmp_path / "configs" / "web-training-history" / "task-a" / "meta.json"
    history_meta.parent.mkdir(parents=True)
    history_meta.write_text("{", encoding="utf-8")
    monkeypatch.setattr(preflight_history, "CONFIGS_DIR", tmp_path / "configs")
    monkeypatch.setattr(preflight_history, "_resolve_project_path", lambda raw: Path(raw))

    errors = []
    _check_output_dir_history_reuse(
        {"output_dir": str(run_dir / "training_output")},
        lambda level, key, message, path=None, **_flags: errors.append(
            {"level": level, "key": key, "message": message, "path": path}
        ),
    )

    assert len(errors) == 1
    assert errors[0]["level"] == "error"
    assert errors[0]["key"] == "history"
    assert str(history_meta) in errors[0]["message"]


class _BodyRequest:
    def __init__(self, body: bytes):
        self.body = body

    async def read(self) -> bytes:
        return self.body


@pytest.mark.parametrize("body", [b"{", b"[]", b'"scalar"', b"null"])
def test_distributed_diagnosis_rejects_bad_json_without_calling_diagnosis(monkeypatch, body):
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("diagnosis must not run for invalid request JSON")

    monkeypatch.setattr(asyncio, "to_thread", fail_if_called)
    response = asyncio.run(training.handle_distributed_diagnosis(_BodyRequest(body)))

    assert response.status == 400
    payload = json.loads(response.text)
    assert payload["ok"] is False
    assert payload["error"]


def test_distributed_diagnosis_accepts_empty_body(monkeypatch):
    async def fake_to_thread(_fn, *args, **kwargs):
        assert args == ("lora", "default", "gui-methods")
        return {"ok": True}

    monkeypatch.setattr(asyncio, "to_thread", fake_to_thread)
    response = asyncio.run(training.handle_distributed_diagnosis(_BodyRequest(b"  ")))

    assert response.status == 200
    assert json.loads(response.text) == {"ok": True}
