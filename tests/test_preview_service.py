from __future__ import annotations

import asyncio
import json
from pathlib import Path
import os

from PIL import Image
import pytest
import toml

from web.routes import image_test as image_test_routes
from web.routes import preview as preview_routes
from web.services import preview_service, settings_service
from web.services.preview import images as preview_images


def test_global_settings_default_save_and_resolve(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    _write_base_model_defaults(settings_file.parent)
    monkeypatch.setattr(settings_service, "ROOT", tmp_path)
    monkeypatch.setattr(settings_service, "SETTINGS_FILE", settings_file)

    defaults = settings_service.get_global_settings()
    assert defaults["output_root"] == "output/runs"
    assert defaults["pretrained_model_name_or_path"] == "models/base.safetensors"
    assert defaults["qwen3"] == "models/qwen.safetensors"
    assert defaults["vae"] == "models/vae.safetensors"
    assert defaults["defaults"]["pretrained_model_name_or_path"] == "models/base.safetensors"

    saved = settings_service.save_global_settings({
        "output_root": "custom/runs",
        "pretrained_model_name_or_path": "${ANIMA_DIT_MODEL}",
        "qwen3": "/abs/qwen.safetensors",
        "vae": "models/custom_vae.safetensors",
    })
    assert saved["output_root"] == "custom/runs"
    assert saved["pretrained_model_name_or_path"] == "${ANIMA_DIT_MODEL}"
    assert saved["qwen3"] == "/abs/qwen.safetensors"
    assert saved["vae"] == "models/custom_vae.safetensors"
    assert settings_service.resolve_output_root() == (tmp_path / "custom/runs").resolve()

    blank_saved = settings_service.save_global_settings({
        "pretrained_model_name_or_path": "",
    })
    assert blank_saved["pretrained_model_name_or_path"] == "${ANIMA_DIT_MODEL}"

    absolute_root = tmp_path / "absolute-runs"
    saved_abs = settings_service.save_global_settings({"output_root": str(absolute_root)})
    assert saved_abs["output_root"] == absolute_root.resolve().as_posix()
    assert saved_abs["pretrained_model_name_or_path"] == "${ANIMA_DIT_MODEL}"
    assert settings_service.resolve_output_root() == absolute_root.resolve()

    data = toml.loads(settings_file.read_text(encoding="utf-8"))
    assert data["global"]["output_root"] == absolute_root.resolve().as_posix()
    assert data["global"]["pretrained_model_name_or_path"] == "${ANIMA_DIT_MODEL}"
    assert data["global"]["qwen3"] == "/abs/qwen.safetensors"
    assert data["global"]["vae"] == "models/custom_vae.safetensors"


def test_global_settings_reject_output_root_parent_traversal(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text('[global]\noutput_root = "safe/runs"\n', encoding="utf-8")
    monkeypatch.setattr(settings_service, "ROOT", tmp_path)
    monkeypatch.setattr(settings_service, "SETTINGS_FILE", settings_file)

    with pytest.raises(ValueError, match="输出文件夹不能包含"):
        settings_service.save_global_settings({"output_root": "../outside"})

    data = toml.loads(settings_file.read_text(encoding="utf-8"))
    assert data["global"]["output_root"] == "safe/runs"
    assert settings_service.resolve_output_root() == (tmp_path / "safe" / "runs").resolve()


def test_global_settings_reject_absolute_output_root_parent_traversal(
    tmp_path,
    monkeypatch,
):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text('[global]\noutput_root = "safe/runs"\n', encoding="utf-8")
    monkeypatch.setattr(settings_service, "ROOT", tmp_path)
    monkeypatch.setattr(settings_service, "SETTINGS_FILE", settings_file)

    with pytest.raises(ValueError, match="输出文件夹不能包含"):
        settings_service.save_global_settings(
            {"output_root": str(tmp_path / "safe" / ".." / "outside")}
        )

    data = toml.loads(settings_file.read_text(encoding="utf-8"))
    assert data["global"]["output_root"] == "safe/runs"


def _write_base_model_defaults(configs: Path) -> None:
    configs.mkdir(parents=True, exist_ok=True)
    (configs / "base.toml").write_text(
        "\n".join(
            [
                'pretrained_model_name_or_path = "models/base.safetensors"',
                'qwen3 = "models/qwen.safetensors"',
                'vae = "models/vae.safetensors"',
            ]
        ),
        encoding="utf-8",
    )


def _patch_preview_settings_file(monkeypatch, settings_file: Path, *, root: Path | None = None) -> None:
    monkeypatch.setattr(preview_service, "SETTINGS_FILE", settings_file)
    monkeypatch.setattr(settings_service, "SETTINGS_FILE", settings_file)
    if root is not None:
        monkeypatch.setattr(preview_service, "ROOT", root)
        monkeypatch.setattr(settings_service, "ROOT", root)


def test_preview_settings_preserve_global_section(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text('[global]\noutput_root = "custom/runs"\n', encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file)

    preview_service.save_preview_settings(
        {
            "training_dir": "output/ckpt/sample",
            "inference_dir": "output/tests",
            "custom_dir": "",
        }
    )

    data = toml.loads(settings_file.read_text(encoding="utf-8"))
    assert data["global"]["output_root"] == "custom/runs"


@pytest.mark.parametrize("original", [
    b'[global]\noutput_root = "keep"\n[preview\n',
    b'[preview]\ncustom_dir = "\xff"\n',
    b'preview = "keep"\n',
], ids=["broken-table", "invalid-utf8", "non-table-preview"])
def test_preview_settings_reject_corruption_without_overwriting(tmp_path, monkeypatch, original):
    settings_file = tmp_path / "web-ui-settings.toml"
    settings_file.write_bytes(original)
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    with pytest.raises(ValueError, match="TOML"):
        preview_service._load_raw_settings()
    with pytest.raises(ValueError, match="TOML"):
        preview_service.get_preview_settings()
    assert settings_file.read_bytes() == original

    with pytest.raises(ValueError, match="TOML"):
        preview_service.save_preview_settings({"custom_dir": "output/new"})
    assert settings_file.read_bytes() == original


def test_preview_settings_reject_training_dir_outside_project(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(
        '[preview]\ntraining_dir = "output/ckpt/sample"\n',
        encoding="utf-8",
    )
    outside_dir = tmp_path.parent / "outside-preview"
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    with pytest.raises(ValueError, match="项目目录内"):
        preview_service.save_preview_settings(
            {
                "training_dir": str(outside_dir),
                "inference_dir": "output/tests",
                "custom_dir": "",
            }
        )

    data = toml.loads(settings_file.read_text(encoding="utf-8"))
    assert data["preview"]["training_dir"] == "output/ckpt/sample"


def test_preview_settings_reject_absolute_preview_dir_parent_traversal(
    tmp_path,
    monkeypatch,
):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text(
        "\n".join(
            [
                "[preview]",
                'training_dir = "output/ckpt/sample"',
                'inference_dir = "output/tests"',
                'custom_dir = ""',
            ]
        ),
        encoding="utf-8",
    )
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    with pytest.raises(ValueError, match="路径不能包含"):
        preview_service.save_preview_settings(
            {
                "training_dir": "output/ckpt/sample",
                "inference_dir": str(tmp_path / "inference" / ".." / "outside"),
                "custom_dir": "",
            }
        )

    with pytest.raises(ValueError, match="路径不能包含"):
        preview_service.save_preview_settings(
            {
                "training_dir": "output/ckpt/sample",
                "inference_dir": "output/tests",
                "custom_dir": str(tmp_path / "custom" / ".." / "outside"),
            }
        )

    data = toml.loads(settings_file.read_text(encoding="utf-8"))
    assert data["preview"]["inference_dir"] == "output/tests"
    assert data["preview"]["custom_dir"] == ""


def test_preview_settings_allow_absolute_inference_and_custom_dirs(tmp_path, monkeypatch):
    settings_file = tmp_path / "web-ui-settings.toml"
    inference_dir = tmp_path / "inference"
    custom_dir = tmp_path / "custom"

    _patch_preview_settings_file(monkeypatch, settings_file)

    payload = preview_service.save_preview_settings(
        {
            "training_dir": "output/ckpt/sample",
            "inference_dir": str(inference_dir),
            "custom_dir": str(custom_dir),
        }
    )

    assert payload["inference_dir"] == inference_dir.resolve().as_posix()
    assert payload["custom_dir"] == custom_dir.resolve().as_posix()
    assert preview_service.get_preview_settings()["inference_dir"] == inference_dir.resolve().as_posix()
    assert preview_service.get_preview_settings()["custom_dir"] == custom_dir.resolve().as_posix()


def test_preview_settings_revision_rejects_stale_write_without_overwriting(tmp_path, monkeypatch):
    settings_file = tmp_path / "web-ui-settings.toml"
    _patch_preview_settings_file(monkeypatch, settings_file)
    baseline = preview_service.get_preview_settings()["revision"]

    saved = preview_service.save_preview_settings({
        "training_dir": "output/ckpt/new",
        "inference_dir": "output/tests",
        "custom_dir": "",
        "revision": baseline,
    })
    assert saved["training_dir"] == "output/ckpt/new"

    with pytest.raises(preview_service.PreviewSettingsConflictError) as exc_info:
        preview_service.save_preview_settings({
            "training_dir": "output/ckpt/stale",
            "revision": baseline,
        })

    assert exc_info.value.current_settings["training_dir"] == "output/ckpt/new"
    data = toml.loads(settings_file.read_text(encoding="utf-8"))
    assert data["preview"]["training_dir"] == "output/ckpt/new"


def test_preview_settings_save_returns_normalized_values_and_revision(tmp_path, monkeypatch):
    settings_file = tmp_path / "web-ui-settings.toml"
    inference_dir = tmp_path / "inference"
    _patch_preview_settings_file(monkeypatch, settings_file)

    saved = preview_service.save_preview_settings({
        "training_dir": "output/ckpt/sample",
        "inference_dir": str(inference_dir),
        "custom_dir": "",
    })

    current = preview_service.get_preview_settings()
    assert saved["inference_dir"] == inference_dir.resolve().as_posix()
    assert saved["revision"] == current["revision"]
    assert saved["training_dir"] == current["training_dir"]
    assert saved["custom_dir"] == current["custom_dir"]


def test_preview_settings_legacy_save_without_revision_remains_supported(tmp_path, monkeypatch):
    settings_file = tmp_path / "web-ui-settings.toml"
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    defaults = preview_service.get_preview_settings()
    assert defaults["training_dir"] == preview_service.DEFAULT_TRAINING_DIR
    assert defaults["inference_dir"] == preview_service.DEFAULT_INFERENCE_DIR
    assert not settings_file.exists()

    saved = preview_service.save_preview_settings({
        "training_dir": "output/ckpt/legacy",
        "inference_dir": "output/tests",
        "custom_dir": "",
    })

    assert saved["training_dir"] == "output/ckpt/legacy"
    assert saved["revision"] == preview_service.get_preview_settings()["revision"]


def test_training_preview_defaults_to_latest_runtime_run(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text('[global]\noutput_root = "output/runs"\n', encoding="utf-8")

    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    old_sample = tmp_path / "output" / "runs" / "522-20260523-114514" / "training_output" / "sample"
    new_sample = tmp_path / "output" / "runs" / "522-20260523-114515" / "training_output" / "sample"
    old_sample.mkdir(parents=True)
    new_sample.mkdir(parents=True)

    old_image = old_sample / "old_e000001_00_20260523114514_1.png"
    new_image = new_sample / "new_e000001_00_20260523114515_2.png"
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(old_image)
    Image.new("RGB", (8, 8), color=(56, 34, 12)).save(new_image)

    for ts, path in ((100.0, old_sample.parent.parent.parent), (100.0, old_sample.parent.parent), (100.0, old_sample), (100.0, old_image), (200.0, new_sample.parent.parent.parent), (200.0, new_sample.parent.parent), (200.0, new_sample), (200.0, new_image)):
        os.utime(path, (ts, ts))

    payload = preview_service.list_preview_images("training")

    assert payload["directory"] == "output/runs/522-20260523-114515/training_output/sample"
    assert payload["preview_settings"]["effective_training_source"] == "latest_run"
    assert payload["preview_settings"]["latest_run_dir"] == "output/runs/522-20260523-114515"
    assert payload["images"][0]["name"] == "new_e000001_00_20260523114515_2.png"


def test_preview_display_path_uses_posix_for_external_paths():
    class FakeExternalPath:
        def resolve(self):
            return self

        def relative_to(self, _root):
            raise ValueError

        def as_posix(self):
            return "E:/anima-cache/run/training_output/sample/demo.png"

        def __str__(self):
            return r"E:\anima-cache\run\training_output\sample\demo.png"

    assert preview_service._display_path(FakeExternalPath()) == "E:/anima-cache/run/training_output/sample/demo.png"


def test_training_weights_include_absolute_path(tmp_path, monkeypatch):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    weight = output_dir / "demo.safetensors"
    weight.write_bytes(b"\x00" * 16)
    monkeypatch.setattr(preview_service, "ROOT", tmp_path)

    payload = preview_service.list_training_weights(
        {"id": "task-demo", "job": "training", "output_dir": str(output_dir)}
    )

    assert payload["weights"][0]["name"] == "demo.safetensors"
    assert payload["weights"][0]["abs_path"] == str(weight.resolve())


def test_selected_history_task_without_sample_dir_does_not_fallback_to_latest_run(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text('[global]\noutput_root = "output/runs"\n', encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)
    latest_sample = tmp_path / "output" / "runs" / "522-20260523-114515" / "training_output" / "sample"
    latest_sample.mkdir(parents=True)
    Image.new("RGB", (8, 8), color=(56, 34, 12)).save(latest_sample / "latest_e000001_00_20260523114515_2.png")

    payload = preview_service.list_preview_images(
        "training",
        current_task_sample_dir="",
        task={"id": "task-old", "job": "training"},
        task_id="task-old",
        task_label="历史任务",
        allow_latest_fallback=False,
    )

    assert payload["count"] == 0
    assert payload["directory"] == ""
    assert payload["message"] == "这个历史训练任务没有记录样张目录"
    assert payload["preview_settings"]["effective_training_source"] == "selected_task_missing"


def test_inference_preview_images_support_days_filter(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text("", encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    preview_dir = tmp_path / "output" / "tests"
    preview_dir.mkdir(parents=True)
    recent_image = preview_dir / "recent.png"
    old_image = preview_dir / "old.png"
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(recent_image)
    Image.new("RGB", (8, 8), color=(56, 34, 12)).save(old_image)

    now = int(Path(recent_image).stat().st_mtime)
    os.utime(recent_image, (now, now))
    os.utime(old_image, (now - 10 * 24 * 60 * 60, now - 10 * 24 * 60 * 60))

    payload = preview_service.list_preview_images("inference", days=7)

    assert payload["total"] == 1
    assert payload["count"] == 1
    assert [item["name"] for item in payload["images"]] == ["recent.png"]


def test_preview_image_absolute_file_must_be_under_saved_preview_dir(tmp_path, monkeypatch):
    settings_file = tmp_path / "web-ui-settings.toml"
    custom_dir = tmp_path / "custom"
    other_dir = tmp_path / "other"
    custom_dir.mkdir()
    other_dir.mkdir()
    allowed_image = custom_dir / "allowed.png"
    blocked_image = other_dir / "blocked.png"
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(allowed_image)
    Image.new("RGB", (8, 8), color=(56, 34, 12)).save(blocked_image)

    _patch_preview_settings_file(monkeypatch, settings_file)
    preview_service.save_preview_settings(
        {
            "training_dir": "output/ckpt/sample",
            "inference_dir": "output/tests",
            "custom_dir": str(custom_dir),
        }
    )

    assert preview_service.resolve_preview_image(str(allowed_image)) == allowed_image.resolve()
    try:
        preview_service.resolve_preview_image(str(blocked_image))
    except ValueError as exc:
        assert "已保存的预览目录" in str(exc)
    else:
        raise AssertionError("项目外且不在已保存预览目录内的图片不应允许读取")


def test_preview_image_absolute_file_allowed_under_global_output_root(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    abs_root = tmp_path / "absolute-runs"
    sample_dir = abs_root / "522-20260523-114514" / "training_output" / "sample"
    sample_dir.mkdir(parents=True)
    image_path = sample_dir / "allowed.png"
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(image_path)
    settings_file.write_text(f'[global]\noutput_root = "{abs_root.as_posix()}"\n', encoding="utf-8")

    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    assert preview_service.resolve_preview_image(str(image_path)) == image_path.resolve()


def test_preview_image_rejects_symlink_inside_saved_preview_dir(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    image_path = custom_dir / "allowed.png"
    link_path = custom_dir / "link.png"
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(image_path)
    try:
        link_path.symlink_to(image_path.name)
    except (NotImplementedError, OSError):
        pytest.skip("platform does not support symlinks")

    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)
    preview_service.save_preview_settings(
        {
            "training_dir": "output/ckpt/sample",
            "inference_dir": "output/tests",
            "custom_dir": str(custom_dir),
        }
    )

    assert preview_service.resolve_preview_image(str(image_path)) == image_path.resolve()
    with pytest.raises(FileNotFoundError, match="图片不存在"):
        preview_service.resolve_preview_image(str(link_path))


@pytest.mark.parametrize("source", ["custom", "inference"])
def test_external_preview_is_read_only_until_under_output_root(tmp_path, monkeypatch, source):
    root = tmp_path / "project"
    root.mkdir()
    external = tmp_path / "gallery"
    external.mkdir()
    target = external / "preview.png"
    Image.new("RGB", (8, 8)).save(target)
    _patch_preview_settings_file(monkeypatch, root / "settings.toml", root=root)
    preview_service.save_preview_settings({f"{source}_dir": str(external)})

    assert preview_service.list_preview_images(source)["count"] == 1
    assert preview_service.resolve_preview_image(str(target)) == target
    with pytest.raises(ValueError, match="只读"):
        preview_service.delete_preview_images(source, [target.name], current_task_sample_dir=str(external))
    assert target.exists()

    settings_service.save_global_settings({"output_root": str(external)})
    assert preview_service.delete_preview_images(source, [str(target)])["deleted_count"] == 1
    assert not target.exists()


def test_image_test_route_rejects_external_inference_directory(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    external = tmp_path / "gallery"
    external.mkdir()
    target = external / "preview.png"
    Image.new("RGB", (8, 8)).save(target)
    _patch_preview_settings_file(monkeypatch, root / "settings.toml", root=root)
    preview_service.save_preview_settings({"inference_dir": str(external)})

    class Request:
        app = {"image_test_service": object()}

        async def json(self):
            return {"files": [str(target)], "source": "training", "output_root": str(external)}

    response = asyncio.run(image_test_routes.handle_image_test_images_delete(Request()))
    assert response.status == 400
    assert "只读" in json.loads(response.body)["error"]
    assert target.exists()


def test_preview_delete_rechecks_directory_after_authorization(tmp_path, monkeypatch):
    root = tmp_path / "project"
    directory = root / "output" / "tests"
    directory.mkdir(parents=True)
    external = tmp_path / "gallery"
    external.mkdir()
    target = external / "preview.png"
    Image.new("RGB", (8, 8)).save(target)
    _patch_preview_settings_file(monkeypatch, root / "settings.toml", root=root)
    normalize = preview_images._normalize_preview_delete_files

    def swap_directory(files):
        directory.rmdir()
        try:
            directory.symlink_to(external, target_is_directory=True)
        except OSError:
            pytest.skip("platform does not support symlinks")
        return normalize(files)

    monkeypatch.setattr(preview_images, "_normalize_preview_delete_files", swap_directory)
    result = preview_service.delete_preview_images("inference", [target.name])
    assert result["blocked_count"] == 1
    assert target.exists()


def test_delete_preview_images_removes_files_under_inference_dir(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text("", encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    preview_dir = tmp_path / "output" / "tests"
    preview_dir.mkdir(parents=True)
    image_path = preview_dir / "to-delete.png"
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(image_path)

    payload = preview_service.delete_preview_images("inference", ["output/tests/to-delete.png"])

    assert payload["ok"] is True
    assert payload["deleted_count"] == 1
    assert payload["remaining_total"] == 0
    assert not image_path.exists()


def test_delete_preview_images_rejects_files_outside_current_inference_dir(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text("", encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    allowed_dir = tmp_path / "output" / "tests"
    blocked_dir = tmp_path / "output" / "other"
    allowed_dir.mkdir(parents=True)
    blocked_dir.mkdir(parents=True)
    blocked_image = blocked_dir / "blocked.png"
    Image.new("RGB", (8, 8), color=(56, 34, 12)).save(blocked_image)

    payload = preview_service.delete_preview_images("inference", ["output/other/blocked.png"])

    assert payload["ok"] is False
    assert payload["deleted_count"] == 0
    assert payload["blocked_count"] == 1
    assert "当前生图测试目录" in payload["blocked"][0]["error"]
    assert blocked_image.exists()


def test_preview_listing_limits_metadata_work_to_recent_candidates(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text("", encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    preview_dir = tmp_path / "output" / "tests"
    preview_dir.mkdir(parents=True)
    for index in range(6):
        path = preview_dir / f"image-{index}.png"
        Image.new("RGB", (8, 8), color=(index, index, index)).save(path)
        os.utime(path, (100 + index, 100 + index))

    original_image_meta = preview_service._image_meta
    metadata_calls: list[str] = []

    def tracked_image_meta(path, **kwargs):
        metadata_calls.append(path.name)
        return original_image_meta(path, **kwargs)

    monkeypatch.setattr(preview_service, "_image_meta", tracked_image_meta)

    payload = preview_service.list_preview_images("inference", limit=2)

    assert payload["total"] == 6
    assert payload["count"] == 2
    assert [item["name"] for item in payload["images"]] == ["image-5.png", "image-4.png"]
    assert metadata_calls == ["image-5.png", "image-4.png"]


def test_preview_listing_skips_candidate_that_disappears_during_metadata(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text("", encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    preview_dir = tmp_path / "output" / "tests"
    preview_dir.mkdir(parents=True)
    stable = preview_dir / "stable.png"
    disappearing = preview_dir / "disappearing.png"
    Image.new("RGB", (8, 8)).save(stable)
    Image.new("RGB", (8, 8)).save(disappearing)
    os.utime(stable, (100, 100))
    os.utime(disappearing, (200, 200))

    original_image_meta = preview_service._image_meta

    def disappearing_image_meta(path, **kwargs):
        if path == disappearing:
            path.unlink()
            raise FileNotFoundError(path)
        return original_image_meta(path, **kwargs)

    monkeypatch.setattr(preview_service, "_image_meta", disappearing_image_meta)

    payload = preview_service.list_preview_images("inference", limit=2)

    assert payload["total"] == 2
    assert payload["count"] == 1
    assert [item["name"] for item in payload["images"]] == ["stable.png"]


def test_preview_listing_keeps_corrupt_image_with_unknown_dimensions(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text("", encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    preview_dir = tmp_path / "output" / "tests"
    preview_dir.mkdir(parents=True)
    (preview_dir / "broken.png").write_bytes(b"not an image")

    payload = preview_service.list_preview_images("inference")

    assert payload["count"] == 1
    assert payload["images"][0]["width"] is None
    assert payload["images"][0]["height"] is None


def test_delete_preview_images_handles_mixed_direct_child_request(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text("", encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    preview_dir = tmp_path / "output" / "tests"
    nested_dir = preview_dir / "nested"
    preview_dir.mkdir(parents=True)
    nested_dir.mkdir()
    good = preview_dir / "good.png"
    nested = nested_dir / "deep.png"
    folder = preview_dir / "folder.png"
    note = preview_dir / "note.txt"
    outside = tmp_path / "outside.png"
    Image.new("RGB", (8, 8)).save(good)
    Image.new("RGB", (8, 8)).save(nested)
    Image.new("RGB", (8, 8)).save(outside)
    folder.mkdir()
    note.write_text("keep", encoding="utf-8")
    link = preview_dir / "link.png"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("platform does not support symlinks")

    payload = preview_service.delete_preview_images(
        "inference",
        [
            "good.png",
            "missing.png",
            "output/tests/nested/deep.png",
            "output/tests/link.png",
            "output/tests/folder.png",
            "output/tests/note.txt",
        ],
    )

    assert payload["ok"] is False
    assert payload["deleted_count"] == 1
    assert payload["missing_count"] == 1
    assert payload["blocked_count"] == 4
    assert payload["remaining_total"] == 0
    assert not good.exists()
    assert nested.exists()
    assert outside.exists()
    assert link.is_symlink()
    assert folder.is_dir()
    assert note.exists()


def test_delete_preview_images_rejects_more_than_500_before_unlink(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text("", encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)
    (tmp_path / "output" / "tests").mkdir(parents=True)

    assert len(preview_service._normalize_preview_delete_files([f"{index}.png" for index in range(500)])) == 500
    unlink_called = False

    def unexpected_unlink(*args, **kwargs):
        nonlocal unlink_called
        unlink_called = True
        return True

    monkeypatch.setattr(preview_images, "_unlink_preview_target", unexpected_unlink)

    with pytest.raises(ValueError, match="一次最多删除 500 张图片"):
        preview_service.delete_preview_images(
            "inference",
            [f"{index}.png" for index in range(501)],
        )

    assert unlink_called is False


def test_selected_history_delete_does_not_fallback_to_latest_run(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text('[global]\noutput_root = "output/runs"\n', encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)
    latest_sample = tmp_path / "output" / "runs" / "522-20260523-114515" / "training_output" / "sample"
    latest_sample.mkdir(parents=True)
    latest_image = latest_sample / "latest.png"
    Image.new("RGB", (8, 8)).save(latest_image)

    with pytest.raises(ValueError, match="当前来源没有可删除的预览目录"):
        preview_service.delete_preview_images(
            "training",
            [str(latest_image)],
            current_task_sample_dir="",
            allow_latest_fallback=False,
        )

    assert latest_image.exists()


def test_training_preview_images_include_sample_details(tmp_path, monkeypatch):
    sample_dir = tmp_path / "sample"
    sample_dir.mkdir()
    image_path = sample_dir / "rokkotsu_goddess_5_14_e000004_01_20260516114757_1234.png"
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(image_path)

    prompt_file = tmp_path / "sample_prompts.txt"
    prompt_file.write_text(
        "\n".join(
            [
                "first prompt --w 512 --h 512 --s 16 --g 3.0 --d 42",
                "second prompt --w 1024 --h 1024 --s 28 --g 4.0 --d 1234",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(preview_service, "_resolve_display_path", lambda _value: prompt_file)
    monkeypatch.setattr(preview_service, "_training_step_index", lambda _task: {4: 1120})

    payload = preview_service.list_preview_images(
        "training",
        current_task_sample_dir=str(sample_dir),
        sample_config={
            "sample_prompts": "configs/sample_prompts.txt",
            "sample_sampler": "euler",
        },
        task={"output_dir": str(tmp_path), "variant": "rokkotsu_goddess_5_14"},
        task_id="task-1",
        task_label="imported / rokkotsu_goddess_5_14",
    )

    assert payload["label"] == "训练过程中采样结果 · imported / rokkotsu_goddess_5_14"
    assert payload["count"] == 1

    sample = payload["images"][0]["sample"]
    assert sample["epoch"] == 4
    assert sample["step"] == 1120
    assert sample["prompt_index"] == 1
    assert sample["seed"] == 1234
    assert sample["sampler"] == "euler"
    assert sample["prompt"] == "second prompt"
    assert sample["parameters"] == {
        "width": 1024,
        "height": 1024,
        "sample_steps": 28,
        "guidance_scale": 4.0,
        "seed": 1234,
        "sample_sampler": "euler",
    }


def test_training_weights_default_to_latest_runtime_run(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text('[global]\noutput_root = "output/runs"\n', encoding="utf-8")

    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    sample_dir = tmp_path / "output" / "runs" / "522-20260523-114515" / "training_output" / "sample"
    sample_dir.mkdir(parents=True)
    weight_dir = sample_dir.parent
    weight_path = weight_dir / "demo.safetensors"
    weight_path.write_bytes(b"stub")

    payload = preview_service.list_training_weights()

    assert payload["directory"] == "output/runs/522-20260523-114515/training_output"
    assert payload["count"] == 1
    assert payload["weights"][0]["name"] == "demo.safetensors"
    assert payload["weights"][0]["download_url"].startswith("/api/preview/weight?file=")


def test_training_weight_download_resolves_allowed_paths(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    abs_root = tmp_path / "absolute-runs"
    weight_dir = abs_root / "522-20260523-114514" / "training_output"
    weight_dir.mkdir(parents=True)
    weight = weight_dir / "demo.safetensors"
    weight.write_bytes(b"stub")
    settings_file.write_text(f'[global]\noutput_root = "{abs_root.as_posix()}"\n', encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    assert preview_service.resolve_training_weight(str(weight)) == weight.resolve()
    assert preview_service.resolve_training_weight(weight.relative_to(tmp_path).as_posix()) == weight.resolve()


def test_training_weight_download_resolves_selected_task_output(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    output_dir = tmp_path / "legacy-output"
    output_dir.mkdir()
    weight = output_dir / "demo.safetensors"
    weight.write_bytes(b"stub")
    settings_file.write_text('[global]\noutput_root = "output/runs"\n', encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    task = {"id": "task-a", "job": "training", "variant": "demo", "output_dir": str(output_dir)}
    listing = preview_service.list_training_weights(task, allow_latest_fallback=False)

    assert listing["weights"][0]["download_url"].endswith("&task_id=task-a")
    assert preview_service.resolve_training_weight(str(weight), task=task) == weight.resolve()


def test_training_weight_download_rejects_non_weight_and_outside_paths(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    output_root = tmp_path / "output" / "runs"
    allowed_dir = output_root / "522-20260523-114514" / "training_output"
    allowed_dir.mkdir(parents=True)
    bad_ext = allowed_dir / "demo.txt"
    bad_ext.write_text("not a weight", encoding="utf-8")
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"stub")
    settings_file.write_text('[global]\noutput_root = "output/runs"\n', encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    try:
        preview_service.resolve_training_weight(str(bad_ext))
    except ValueError as exc:
        assert "权重" in str(exc)
    else:
        raise AssertionError("非 safetensors 文件不应允许下载")

    try:
        preview_service.resolve_training_weight(str(outside))
    except ValueError as exc:
        assert "训练输出目录" in str(exc)
    else:
        raise AssertionError("全局输出目录外的权重不应允许下载")


def test_selected_history_task_without_output_dir_does_not_fallback_to_latest_run(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text('[global]\noutput_root = "output/runs"\n', encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)
    sample_dir = tmp_path / "output" / "runs" / "522-20260523-114515" / "training_output" / "sample"
    sample_dir.mkdir(parents=True)
    (sample_dir.parent / "demo.safetensors").write_bytes(b"stub")

    payload = preview_service.list_training_weights(
        {"id": "task-old", "job": "training"},
        allow_latest_fallback=False,
    )

    assert payload["count"] == 0
    assert payload["directory"] == ""
    assert payload["message"] == "这个历史训练任务没有记录输出目录"


def test_step_sample_filename_uses_step_not_epoch():
    path = preview_service.ROOT / "output/ckpt/sample/model_000120_00_20260516114757_7.png"

    parsed = preview_service._parse_sample_image_name(path)

    assert parsed is not None
    assert parsed["epoch"] is None
    assert parsed["step"] == 120
    assert parsed["prompt_index"] == 0
    assert parsed["seed"] == 7


def test_config_group_preview_images_merge_training_tasks(tmp_path, monkeypatch):
    sample_a = tmp_path / "task-a" / "sample"
    sample_b = tmp_path / "task-b" / "sample"
    sample_other = tmp_path / "task-other" / "sample"
    sample_a.mkdir(parents=True)
    sample_b.mkdir(parents=True)
    sample_other.mkdir(parents=True)
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(
        sample_a / "demo_e000001_00_20260517100000_1.png"
    )
    Image.new("RGB", (8, 8), color=(56, 34, 12)).save(
        sample_b / "demo_e000002_00_20260517110000_2.png"
    )
    Image.new("RGB", (8, 8), color=(1, 2, 3)).save(
        sample_other / "demo_e000003_00_20260517120000_3.png"
    )

    monkeypatch.setattr(preview_service, "_training_step_index", lambda _task: {})
    tasks = [
        {
            "id": "task-a",
            "job": "training",
            "methods_subdir": "imported",
            "variant": "demo",
            "preset": "default",
            "sample_dir": str(sample_a),
            "started_at_text": "2026-05-17 10:00:00",
        },
        {
            "id": "task-b",
            "job": "training",
            "methods_subdir": "imported",
            "variant": "demo",
            "preset": "default",
            "sample_dir": str(sample_b),
            "started_at_text": "2026-05-17 11:00:00",
        },
        {
            "id": "task-b-copy",
            "job": "training",
            "methods_subdir": "imported",
            "variant": "demo",
            "preset": "default",
            "sample_dir": str(sample_b),
            "started_at_text": "2026-05-17 11:30:00",
        },
    ]

    payload = preview_service.list_config_group_preview_images(
        tasks,
        methods_subdir="imported",
        variant="demo",
        preset="default",
    )

    assert payload["mode"] == "config_group"
    assert payload["count"] == 2
    assert payload["total"] == 2
    assert payload["task_count"] == 3
    assert {item["source_task"]["id"] for item in payload["images"]} == {"task-a", "task-b"}
    assert all("task_id=" in item["url"] for item in payload["images"])


def test_config_group_preview_limits_metadata_to_global_top_k(tmp_path, monkeypatch):
    sample_a = tmp_path / "task-a" / "sample"
    sample_b = tmp_path / "task-b" / "sample"
    sample_a.mkdir(parents=True)
    sample_b.mkdir(parents=True)
    for directory_index, directory in enumerate((sample_a, sample_b)):
        for image_index in range(5):
            path = directory / f"image-{directory_index}-{image_index}.png"
            Image.new("RGB", (8, 8)).save(path)
            mtime = 100 + directory_index * 10 + image_index
            os.utime(path, (mtime, mtime))

    monkeypatch.setattr(preview_service, "_training_step_index", lambda _task: {})
    original_image_meta = preview_service._image_meta
    metadata_calls: list[str] = []

    def tracked_image_meta(path, **kwargs):
        metadata_calls.append(path.name)
        return original_image_meta(path, **kwargs)

    monkeypatch.setattr(preview_service, "_image_meta", tracked_image_meta)
    tasks = [
        {"id": "task-a", "job": "training", "sample_dir": str(sample_a)},
        {"id": "task-b", "job": "training", "sample_dir": str(sample_b)},
    ]

    payload = preview_service.list_config_group_preview_images(
        tasks,
        methods_subdir="imported",
        variant="demo",
        preset="default",
        limit=3,
    )

    assert payload["total"] == 10
    assert payload["count"] == 3
    assert len(metadata_calls) == 3
    assert [item["name"] for item in payload["images"]] == [
        "image-1-4.png",
        "image-1-3.png",
        "image-1-2.png",
    ]


def test_config_group_preview_pages_across_directories_and_deduplicates_shared_directory(tmp_path, monkeypatch):
    sample_a = tmp_path / "task-a" / "sample"
    sample_b = tmp_path / "task-b" / "sample"
    sample_a.mkdir(parents=True)
    sample_b.mkdir(parents=True)
    for directory, prefix, base in ((sample_a, "a", 100), (sample_b, "b", 200)):
        for index in range(3):
            path = directory / f"{prefix}-{index}.png"
            Image.new("RGB", (8, 8)).save(path)
            os.utime(path, (base + index, base + index))
    monkeypatch.setattr(preview_service, "_training_step_index", lambda _task: {})
    tasks = [
        {"id": "task-a", "job": "training", "sample_dir": str(sample_a)},
        {"id": "task-b", "job": "training", "sample_dir": str(sample_b)},
        {"id": "task-b-copy", "job": "training", "sample_dir": str(sample_b)},
    ]

    first = preview_service.list_config_group_preview_images(
        tasks, methods_subdir="imported", variant="demo", preset="default", limit=2,
    )
    second = preview_service.list_config_group_preview_images(
        tasks, methods_subdir="imported", variant="demo", preset="default", limit=2, cursor=first["next_cursor"],
    )
    final = preview_service.list_config_group_preview_images(
        tasks, methods_subdir="imported", variant="demo", preset="default", limit=2, cursor=second["next_cursor"],
    )

    assert first["total"] == second["total"] == final["total"] == 6
    assert first["next_cursor"]
    assert second["next_cursor"]
    assert final["next_cursor"] is None
    assert [image["name"] for image in first["images"] + second["images"] + final["images"]] == [
        "b-2.png", "b-1.png", "b-0.png", "a-2.png", "a-1.png", "a-0.png",
    ]


def test_config_group_cursor_pages_are_stable_when_directory_changes(tmp_path, monkeypatch):
    sample = tmp_path / "task" / "sample"
    sample.mkdir(parents=True)
    for name, mtime in (("a.png", 30), ("b.png", 20), ("c.png", 10)):
        path = sample / name
        Image.new("RGB", (4, 4)).save(path)
        os.utime(path, (mtime, mtime))
    monkeypatch.setattr(preview_service, "_training_step_index", lambda _task: {})
    tasks = [{"id": "task", "job": "training", "sample_dir": str(sample)}]

    first = preview_service.list_config_group_preview_images(
        tasks, methods_subdir="m", variant="v", preset="default", limit=1, cursor="",
    )
    (sample / "a.png").unlink()
    new_image = sample / "new.png"
    Image.new("RGB", (4, 4)).save(new_image)
    os.utime(new_image, (40, 40))
    second = preview_service.list_config_group_preview_images(
        tasks, methods_subdir="m", variant="v", preset="default", limit=1, cursor=first["next_cursor"],
    )

    assert first["images"][0]["name"] == "a.png"
    assert second["images"][0]["name"] == "b.png"
    assert second["images"][0]["name"] != first["images"][0]["name"]


def test_config_group_preview_rejects_unbounded_legacy_offset(tmp_path, monkeypatch):
    sample = tmp_path / "task" / "sample"
    sample.mkdir(parents=True)
    monkeypatch.setattr(preview_images, "get", lambda name: 500 if name == "MAX_IMAGE_LIMIT" else {".png"})
    with pytest.raises(ValueError, match="使用 cursor"):
        preview_service.list_config_group_preview_images(
            [{"id": "task", "job": "training", "sample_dir": str(sample)}],
            methods_subdir="m", variant="v", preset="default", limit=500, offset=10**9,
        )


def test_config_group_preview_rejects_malformed_cursor(tmp_path):
    import base64

    with pytest.raises(ValueError, match="cursor 无效"):
        preview_service.list_config_group_preview_images(
            [], methods_subdir="m", variant="v", preset="default", cursor="%%%",
        )
    oversized_mtime = base64.urlsafe_b64encode(
        ("[" + "9" * 400 + ',"image.png","/tmp/image.png"]').encode("ascii")
    ).decode("ascii")
    with pytest.raises(ValueError, match="cursor 无效"):
        preview_service.list_config_group_preview_images(
            [], methods_subdir="m", variant="v", preset="default", cursor=oversized_mtime,
        )


def test_config_group_training_weights_merge_and_dedupe(tmp_path, monkeypatch):
    output_a = tmp_path / "task-a" / "output"
    output_b = tmp_path / "task-b" / "output"
    output_a.mkdir(parents=True)
    output_b.mkdir(parents=True)
    weight_a = output_a / "demo-000001.safetensors"
    weight_b = output_b / "demo-000002.safetensors"
    weight_a.write_bytes(b"stub")
    weight_b.write_bytes(b"stub")

    def fake_metadata(path):
        if path.name.endswith("000001.safetensors"):
            return {
                "ss_epoch": "1",
                "ss_steps": "100",
                "ss_num_epochs": "4",
                "ss_max_train_steps": "400",
                "ss_output_name": "demo",
                "ss_training_started_at": "100",
            }
        return {
            "ss_epoch": "2",
            "ss_steps": "200",
            "ss_num_epochs": "4",
            "ss_max_train_steps": "400",
            "ss_output_name": "demo",
            "ss_training_started_at": "300",
        }

    monkeypatch.setattr(preview_service, "_read_safetensors_metadata", fake_metadata)
    tasks = [
        {
            "id": "task-a",
            "job": "training",
            "methods_subdir": "imported",
            "variant": "demo",
            "preset": "default",
            "output_dir": str(output_a),
            "started_at": 100,
            "finished_at": 200,
            "started_at_text": "2026-05-17 10:00:00",
        },
        {
            "id": "task-b",
            "job": "training",
            "methods_subdir": "imported",
            "variant": "demo",
            "preset": "default",
            "output_dir": str(output_b),
            "started_at": 300,
            "finished_at": 400,
            "started_at_text": "2026-05-17 11:00:00",
        },
        {
            "id": "task-b-copy",
            "job": "training",
            "methods_subdir": "imported",
            "variant": "demo",
            "preset": "default",
            "output_dir": str(output_b),
            "started_at": 500,
            "finished_at": 600,
            "started_at_text": "2026-05-17 12:00:00",
        },
    ]

    payload = preview_service.list_config_group_training_weights(
        tasks,
        methods_subdir="imported",
        variant="demo",
        preset="default",
    )

    assert payload["mode"] == "config_group"
    assert payload["count"] == 2
    assert payload["group_task_count"] == 3
    assert payload["task_count"] == 2
    assert payload["truncated"] is False
    assert {item["source_task"]["id"] for item in payload["weights"]} == {"task-a", "task-b"}
    assert all("source_task" in item for item in payload["weights"])


def test_preview_route_config_group_prefers_history_group_key():
    tasks = [
        {
            "id": "task-a",
            "job": "training",
            "methods_subdir": "imported",
            "variant": "demo",
            "preset": "default",
            "history_group_key": "source:configs/imported/a.toml",
        },
        {
            "id": "task-b",
            "job": "training",
            "methods_subdir": "imported",
            "variant": "demo",
            "preset": "default",
            "history_group_key": "source:configs/imported/b.toml",
        },
    ]
    request = _PreviewRequest(
        {
            "mode": "config_group",
            "methods_subdir": "imported",
            "variant": "demo",
            "preset": "default",
            "group_key": "source:configs/imported/a.toml",
        },
        _PreviewHistoryService(tasks),
    )

    selected = preview_routes._selected_config_group_tasks(request)

    assert [task["id"] for task in selected] == ["task-a"]


def test_preview_route_uses_lightweight_history_summary_for_task_selection():
    tasks = [
        {
            "id": "task-a",
            "job": "training",
            "sample_dir": "output/runs/task-a/training_output/sample",
            "output_dir": "output/runs/task-a/training_output",
        }
    ]
    service = _PreviewHistoryService(tasks)
    request = _PreviewRequest({"task_id": "task-a"}, service)

    selected = preview_routes._selected_history_task(request)

    assert selected["id"] == "task-a"
    assert service.summary_calls == ["task-a"]
    assert service.detail_calls == []


def test_preview_route_days_filter_accepts_all_and_positive_ints():
    assert preview_routes._preview_days_filter(_PreviewRequest({"days": "14"}, object())) == 14
    assert preview_routes._preview_days_filter(_PreviewRequest({"days": "all"}, object())) is None
    assert preview_routes._preview_days_filter(_PreviewRequest({}, object())) is None
    with pytest.raises(ValueError):
        preview_routes._preview_days_filter(_PreviewRequest({"days": "0"}, object()))
    with pytest.raises(ValueError):
        preview_routes._preview_days_filter(_PreviewRequest({"days": "bad"}, object()))


def test_preview_route_config_group_uses_history_summaries_without_detail_expansion():
    tasks = [
        {
            "id": "task-a",
            "job": "training",
            "methods_subdir": "imported",
            "variant": "demo",
            "preset": "default",
            "history_group_key": "source:configs/imported/a.toml",
            "sample_dir": "output/runs/task-a/training_output/sample",
            "output_dir": "output/runs/task-a/training_output",
        }
    ]
    service = _PreviewHistoryService(tasks)
    request = _PreviewRequest(
        {
            "mode": "config_group",
            "methods_subdir": "imported",
            "variant": "demo",
            "preset": "default",
            "group_key": "source:configs/imported/a.toml",
        },
        service,
    )

    selected = preview_routes._selected_config_group_tasks(request)

    assert [task["id"] for task in selected] == ["task-a"]
    assert service.list_calls == [False]
    assert service.summary_calls == []
    assert service.detail_calls == []


class _PreviewRequest:
    def __init__(self, query: dict[str, str], service: object) -> None:
        self.query = query
        self.app = {"training_service": service}


class _PreviewHistoryService:
    def __init__(self, tasks: list[dict]) -> None:
        self._tasks = tasks
        self.list_calls: list[bool] = []
        self.summary_calls: list[str] = []
        self.detail_calls: list[str] = []

    def list_history_tasks(self, *, include_archived: bool = False) -> list[dict]:
        self.list_calls.append(include_archived)
        return list(self._tasks)

    def get_history_task_summary(self, task_id: str) -> dict:
        self.summary_calls.append(task_id)
        for task in self._tasks:
            if task.get("id") == task_id:
                return {"ok": True, "task": task}
        raise FileNotFoundError(task_id)

    def get_history_task(self, task_id: str) -> dict:
        self.detail_calls.append(task_id)
        for task in self._tasks:
            if task.get("id") == task_id:
                return {"ok": True, "task": task}
        raise FileNotFoundError(task_id)


def _write_inference_png(path: Path, *, info: dict[str, str]) -> None:
    from PIL.PngImagePlugin import PngInfo

    pnginfo = PngInfo()
    for key, value in info.items():
        pnginfo.add_text(key, str(value))
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(path, pnginfo=pnginfo)


def test_inference_preview_reads_png_metadata(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text("", encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    preview_dir = tmp_path / "output" / "tests"
    preview_dir.mkdir(parents=True)
    image_path = preview_dir / "20260809-024743-688_1062064380_.png"
    _write_inference_png(
        image_path,
        info={
            "seed": "1062064380",
            "sampler": "euler",
            "infer_steps": "28",
            "guidance_scale": "4.0",
            "flow_shift": "1.0",
            "prompt": "1girl, masterpiece",
            "negative_prompt": "low quality",
            "width": "1024",
            "height": "1024",
            "timestamp": "20260809-024743-688",
        },
    )

    payload = preview_service.list_preview_images("inference")

    assert payload["count"] == 1
    sample = payload["images"][0]["sample"]
    assert sample["seed"] == 1062064380
    assert sample["sampler"] == "euler"
    assert sample["parameters"]["sample_steps"] == 28
    assert sample["parameters"]["guidance_scale"] == 4.0
    assert sample["parameters"]["flow_shift"] == 1.0
    assert sample["parameters"]["width"] == 1024
    assert sample["parameters"]["height"] == 1024
    assert sample["prompt"] == "1girl, masterpiece"
    assert sample["negative_prompt"] == "low quality"
    assert sample["generated_at_text"].startswith("2026-08-09")
    assert sample["epoch"] is None
    assert sample["source"]["from_png"] is True


def test_inference_preview_without_png_metadata_returns_empty_sample(tmp_path, monkeypatch):
    settings_file = tmp_path / "configs" / "web-ui-settings.toml"
    settings_file.parent.mkdir(parents=True)
    settings_file.write_text("", encoding="utf-8")
    _patch_preview_settings_file(monkeypatch, settings_file, root=tmp_path)

    preview_dir = tmp_path / "output" / "tests"
    preview_dir.mkdir(parents=True)
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(preview_dir / "plain.png")

    payload = preview_service.list_preview_images("inference")

    assert payload["count"] == 1
    assert payload["images"][0]["sample"] == {}


def test_training_sample_still_prefers_filename_parsing(tmp_path, monkeypatch):
    sample_dir = tmp_path / "sample"
    sample_dir.mkdir()
    image_path = sample_dir / "rokkotsu_e000004_01_20260516114757_1234.png"
    _write_inference_png(
        image_path,
        info={"seed": "999", "sampler": "lcm", "infer_steps": "1"},
    )

    prompt_file = tmp_path / "sample_prompts.txt"
    prompt_file.write_text("second prompt --s 28 --g 4.0 --d 1234", encoding="utf-8")
    monkeypatch.setattr(preview_service, "_resolve_display_path", lambda _value: prompt_file)
    monkeypatch.setattr(preview_service, "_training_step_index", lambda _task: {})

    payload = preview_service.list_preview_images(
        "training",
        current_task_sample_dir=str(sample_dir),
        sample_config={
            "sample_prompts": "configs/sample_prompts.txt",
            "sample_sampler": "euler",
        },
        task={"output_dir": str(tmp_path), "variant": "rokkotsu"},
    )

    sample = payload["images"][0]["sample"]
    assert sample["source"]["from_filename"] is True
    assert sample["epoch"] == 4
    assert sample["seed"] == 1234
    assert sample["sampler"] == "euler"
