"""Regression tests for atomic cache-pool, preprocess, and precision-state IO."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import errno
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest
from PIL import Image

from library.cache_pool import refs as refs_module
from library.cache_pool import store
from library.preprocess import images
from library.training.adaptive_runtime import training_precision


def _make_staging(root: Path, name: str = "staging") -> Path:
    staging = root / name
    (staging / "payload").mkdir(parents=True)
    (staging / "payload" / "data.bin").write_bytes(b"payload")
    return staging


def _write_source_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=(20, 40, 60)).save(path)


def _image_bucket_args() -> tuple:
    return ((64, 64), 64, 64, 64, False, False, False)


def test_write_manifest_failure_preserves_old_file_and_cleans_temp(tmp_path, monkeypatch):
    entry = tmp_path / "entry"
    old = {"version": "old"}
    store.write_manifest(entry, old)

    def fail_fsync(_fd):
        raise OSError("fsync failed")

    monkeypatch.setattr(store.os, "fsync", fail_fsync)
    with pytest.raises(OSError, match="fsync failed"):
        store.write_manifest(entry, {"version": "new"})

    assert store.read_manifest(entry) == old
    assert list(entry.glob(".manifest.*.tmp")) == []


def test_write_manifest_concurrent_writes_use_unique_temp_files(tmp_path, monkeypatch):
    entry = tmp_path / "entry"
    entry.mkdir()
    replaced: list[str] = []
    lock = threading.Lock()
    original_replace = store.os.replace

    def track_replace(source, destination):
        with lock:
            replaced.append(Path(source).name)
        return original_replace(source, destination)

    monkeypatch.setattr(store.os, "replace", track_replace)
    barrier = threading.Barrier(8)

    def write(index: int) -> None:
        barrier.wait()
        store.write_manifest(entry, {"index": index})

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(write, range(8)))

    assert len(replaced) == 8
    assert len(set(replaced)) == 8
    assert isinstance(store.read_manifest(entry), dict)
    assert list(entry.glob(".manifest.*.tmp")) == []


@pytest.mark.parametrize(
    ("error_type", "error_number"),
    [(OSError, errno.ENOTEMPTY), (FileExistsError, errno.EEXIST)],
)
def test_publish_pool_entry_collision_is_idempotent_and_cleans_unique_temp(
    tmp_path, monkeypatch, error_type, error_number
):
    pool = tmp_path / "pool"
    staging = _make_staging(tmp_path)
    manifest = {"fingerprint": "collision"}
    temp_names: list[str] = []
    original_rename = Path.rename

    def collide(source, destination):
        if source.name.startswith(".tmp-"):
            temp_names.append(source.name)
            store.write_manifest(Path(destination), manifest)
            raise error_type(error_number, "destination exists")
        return original_rename(source, destination)

    monkeypatch.setattr(Path, "rename", collide)
    entry = store.publish_pool_entry(
        pool, "collision", staging_dir=staging, manifest=manifest
    )

    assert entry == pool / "collision"
    assert store.read_manifest(entry) == manifest
    assert len(temp_names) == 1
    assert temp_names[0].startswith(".tmp-collision-")
    assert len(temp_names[0].rsplit("-", 1)[-1]) == 32
    assert not (pool / temp_names[0]).exists()


@pytest.mark.parametrize(
    ("error_type", "error_number"),
    [(OSError, errno.ENOTEMPTY), (FileExistsError, errno.EEXIST)],
)
def test_publish_pool_entry_collision_without_manifest_reraises_and_cleans_temp(
    tmp_path, monkeypatch, error_type, error_number
):
    pool = tmp_path / "pool"
    staging = _make_staging(tmp_path)
    temp_names: list[str] = []
    original_rename = Path.rename

    def collide(source, destination):
        if source.name.startswith(".tmp-"):
            temp_names.append(source.name)
            destination = Path(destination)
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "partial").write_bytes(b"partial")
            raise error_type(error_number, "destination exists")
        return original_rename(source, destination)

    monkeypatch.setattr(Path, "rename", collide)
    with pytest.raises(error_type, match="destination exists"):
        store.publish_pool_entry(
            pool, "collision", staging_dir=staging, manifest={"fingerprint": "collision"}
        )

    assert len(temp_names) == 1
    assert not (pool / temp_names[0]).exists()


def test_publish_pool_entry_rejects_cross_device_move_without_copy(tmp_path, monkeypatch):
    pool = tmp_path / "pool"
    staging = _make_staging(tmp_path)
    original_rename = Path.rename

    def fail_cross_device(source, destination):
        if source == staging:
            raise OSError(errno.EXDEV, "cross-device link")
        return original_rename(source, destination)

    monkeypatch.setattr(Path, "rename", fail_cross_device)
    with pytest.raises(OSError, match="cross-device link"):
        store.publish_pool_entry(
            pool, "cross-device", staging_dir=staging, manifest={"fingerprint": "cross-device"}
        )

    assert staging.is_dir()
    assert list(pool.glob(".tmp-crossdevice-*")) == []


def test_publish_pool_entry_keeps_preexisting_temp_on_staging_rename_failure(
    tmp_path, monkeypatch
):
    pool = tmp_path / "pool"
    staging = _make_staging(tmp_path)
    original_rename = Path.rename
    occupied_temp: list[Path] = []

    def fail_with_occupied_temp(source, destination):
        if source == staging:
            destination.mkdir(parents=True)
            (destination / "sentinel").write_bytes(b"other writer")
            occupied_temp.append(Path(destination))
            raise FileExistsError(errno.EEXIST, "temporary entry exists")
        return original_rename(source, destination)

    monkeypatch.setattr(Path, "rename", fail_with_occupied_temp)
    with pytest.raises(FileExistsError, match="temporary entry exists"):
        store.publish_pool_entry(
            pool, "occupied", staging_dir=staging, manifest={"fingerprint": "occupied"}
        )

    assert len(occupied_temp) == 1
    assert (occupied_temp[0] / "sentinel").read_bytes() == b"other writer"


def test_publish_pool_entry_cleans_temp_on_non_collision_rename_error(tmp_path, monkeypatch):
    pool = tmp_path / "pool"
    staging = _make_staging(tmp_path)
    temp_names: list[str] = []
    original_rename = Path.rename

    def fail_final_rename(source, destination):
        if source == staging:
            return original_rename(source, destination)
        if source.name.startswith(".tmp-"):
            temp_names.append(source.name)
            raise OSError(errno.EACCES, "rename denied")
        return original_rename(source, destination)

    monkeypatch.setattr(Path, "rename", fail_final_rename)
    with pytest.raises(OSError, match="rename denied"):
        store.publish_pool_entry(
            pool, "rename-error", staging_dir=staging, manifest={"fingerprint": "rename-error"}
        )

    assert len(temp_names) == 1
    assert not (pool / temp_names[0]).exists()


def test_publish_pool_entry_corrupt_existing_manifest_reraises_collision(tmp_path, monkeypatch):
    pool = tmp_path / "pool"
    final = pool / "corrupt"
    final.mkdir(parents=True)
    (final / "manifest.json").write_text("{broken", encoding="utf-8")
    staging = _make_staging(tmp_path)
    temp_names: list[str] = []
    original_rename = Path.rename

    def collide(source, destination):
        if source.name.startswith(".tmp-"):
            temp_names.append(source.name)
            raise OSError(errno.ENOTEMPTY, "destination exists")
        return original_rename(source, destination)

    monkeypatch.setattr(Path, "rename", collide)
    with pytest.raises(json.JSONDecodeError, match="Expecting"):
        store.publish_pool_entry(
            pool, "corrupt", staging_dir=staging, manifest={"fingerprint": "corrupt"}
        )

    assert temp_names == []
    assert staging.is_dir()


def test_refs_write_failures_preserve_existing_file_and_clean_temp(tmp_path, monkeypatch):
    entry = tmp_path / "entry"
    refs_module._save(entry, ["old"])
    expected = {"run_ids": ["old"]}

    def fail_fsync(_fd):
        raise OSError("fsync failed")

    monkeypatch.setattr(refs_module.os, "fsync", fail_fsync)
    for operation in (
        lambda: refs_module._save(entry, ["new"]),
        lambda: refs_module.acquire_ref(entry, "new"),
        lambda: refs_module.release_ref(entry, "old"),
    ):
        with pytest.raises(OSError, match="fsync failed"):
            operation()
        assert json.loads((entry / "refs.json").read_text()) == expected
        assert list(entry.glob(".refs.*.tmp")) == []


def test_preprocess_atomic_outputs_match_original_success(tmp_path):
    source = tmp_path / "source.png"
    caption = tmp_path / "source.txt"
    output_dir = tmp_path / "output"
    _write_source_image(source)
    caption.write_text("new caption", encoding="utf-8")

    result = images.process_image(source, output_dir, _image_bucket_args())

    assert result == ("source.png", (64, 64))
    with Image.open(output_dir / "source.png") as output:
        assert output.size == (64, 64)
    assert (output_dir / "source.txt").read_text(encoding="utf-8") == "new caption"
    assert list(output_dir.glob(".*.tmp")) == []


def test_preprocess_image_save_failure_preserves_old_output_and_cleans_temp(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.png"
    output_dir = tmp_path / "output"
    _write_source_image(source)
    output_dir.mkdir()
    output = output_dir / "source.png"
    output.write_bytes(b"old image")
    seen_paths: list[Path] = []

    def fail_save(self, file_obj, *args, **kwargs):
        seen_paths.append(Path(file_obj.name))
        assert seen_paths[-1].parent == output_dir
        assert seen_paths[-1].name.endswith(".tmp")
        assert seen_paths[-1] != output
        raise OSError("PNG save failed")

    monkeypatch.setattr(images.Image.Image, "save", fail_save)
    with pytest.raises(OSError, match="PNG save failed"):
        images.process_image(source, output_dir, _image_bucket_args(), copy_captions=False)

    assert output.read_bytes() == b"old image"
    assert len(seen_paths) == 1
    assert list(output_dir.glob(".*.tmp")) == []


def test_preprocess_invalid_save_kwargs_preserve_old_output_and_clean_temp(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.png"
    output_dir = tmp_path / "output"
    _write_source_image(source)
    output_dir.mkdir()
    output = output_dir / "source.png"
    output.write_bytes(b"old image")
    monkeypatch.setattr(images, "_collect_metadata", lambda _src: {"pnginfo": object()})

    with pytest.raises(AttributeError, match="chunks"):
        images.process_image(source, output_dir, _image_bucket_args(), copy_captions=False)

    assert output.read_bytes() == b"old image"
    assert list(output_dir.glob(".*.tmp")) == []


def test_preprocess_caption_copy_failure_preserves_old_caption_and_cleans_temp(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.png"
    caption = tmp_path / "source.txt"
    output_dir = tmp_path / "output"
    _write_source_image(source)
    caption.write_text("new caption", encoding="utf-8")
    output_dir.mkdir()
    old_caption = output_dir / "source.txt"
    old_caption.write_text("old caption", encoding="utf-8")
    seen_destinations: list[Path] = []

    def fail_copy(_source, _destination):
        seen_destinations.append(Path(_destination))
        assert seen_destinations[-1].parent == output_dir
        assert seen_destinations[-1].name.endswith(".tmp")
        assert seen_destinations[-1] != old_caption
        raise OSError("caption copy failed")

    monkeypatch.setattr(images.shutil, "copy2", fail_copy)
    with pytest.raises(OSError, match="caption copy failed"):
        images.process_image(source, output_dir, _image_bucket_args())

    assert old_caption.read_text(encoding="utf-8") == "old caption"
    assert (output_dir / "source.png").is_file()
    assert len(seen_destinations) == 1
    assert list(output_dir.glob(".*.tmp")) == []


def test_preprocess_image_replace_failure_preserves_old_output_and_cleans_temp(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.png"
    output_dir = tmp_path / "output"
    _write_source_image(source)
    output_dir.mkdir()
    output = output_dir / "source.png"
    output.write_bytes(b"old image")
    original_replace = images.os.replace

    def fail_replace(source_path, destination):
        if Path(destination) == output:
            assert Path(source_path).name.endswith(".tmp")
            raise OSError("replace failed")
        return original_replace(source_path, destination)

    monkeypatch.setattr(images.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        images.process_image(source, output_dir, _image_bucket_args(), copy_captions=False)

    assert output.read_bytes() == b"old image"
    assert list(output_dir.glob(".*.tmp")) == []


def _precision_hooks():
    hooks = {}
    accelerator = SimpleNamespace(
        is_main_process=True,
        register_save_state_pre_hook=lambda fn: hooks.update(save=fn),
        register_load_state_pre_hook=lambda fn: hooks.update(load=fn),
    )
    training_precision.register_precision_checkpoint(accelerator, {"schema": "test"})
    return hooks


def test_precision_save_is_atomic_and_failure_preserves_old_file(tmp_path, monkeypatch):
    hooks = _precision_hooks()
    hooks["save"]([], [], tmp_path)
    path = tmp_path / training_precision.PRECISION_STATE
    old = path.read_text(encoding="utf-8")

    def fail_fsync(_fd):
        raise OSError("fsync failed")

    monkeypatch.setattr(training_precision.os, "fsync", fail_fsync)
    with pytest.raises(OSError, match="fsync failed"):
        hooks["save"]([], [], tmp_path)

    assert path.read_text(encoding="utf-8") == old
    assert list(tmp_path.glob(".*.tmp")) == []


def test_precision_save_creates_missing_output_dir_and_cleans_failed_temp(
    tmp_path, monkeypatch
):
    hooks = _precision_hooks()
    output_dir = tmp_path / "nested" / "state"
    hooks["save"]([], [], output_dir)
    assert (output_dir / training_precision.PRECISION_STATE).is_file()
    assert list(output_dir.glob(".*.tmp")) == []

    def fail_fsync(_fd):
        raise OSError("fsync failed")

    monkeypatch.setattr(training_precision.os, "fsync", fail_fsync)
    with pytest.raises(OSError, match="fsync failed"):
        hooks["save"]([], [], output_dir)

    assert list(output_dir.glob(".*.tmp")) == []


@pytest.mark.parametrize("payload", [b"", b"\xff", b"[]"])
def test_precision_load_rejects_corrupt_or_wrong_json_types(tmp_path, payload):
    hooks = _precision_hooks()
    path = tmp_path / training_precision.PRECISION_STATE
    path.write_bytes(payload)

    with pytest.raises(
        ValueError, match="Checkpoint FP16/FP32 precision contract is missing or changed"
    ):
        hooks["load"]([], tmp_path)
