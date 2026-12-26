from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file as real_save_file

from library import cache_identity as identity
from library.io import cache as cache_io
from library.models.qwen_image_2_1 import strategy as qwen_strategy
from library.strategies import latent_cache as latent_cache_module
from library.strategies.latent_cache import GenericLatentCacheStrategy


def _save_latent(path: Path, *, cache_identity=None) -> None:
    GenericLatentCacheStrategy().save_latents_to_disk(
        str(path),
        torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2),
        [16, 16],
        [0, 0, 16, 16],
        cache_identity=cache_identity,
    )


def _temporary_paths(path: Path) -> list[Path]:
    return list(path.parent.glob(f".{path.name}.*.tmp"))


def test_latent_cache_atomic_save_round_trip_creates_parent_and_supports_relative_path(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    relative_path = Path("nested") / "cache.npz"

    _save_latent(relative_path)

    with np.load(relative_path) as loaded:
        np.testing.assert_array_equal(
            loaded["latents"], np.arange(8, dtype=np.float32).reshape(1, 2, 2, 2)
        )
        np.testing.assert_array_equal(loaded["original_size"], [16, 16])
        np.testing.assert_array_equal(loaded["crop_ltrb"], [0, 0, 16, 16])
    assert relative_path.parent.is_dir()
    assert _temporary_paths(relative_path) == []


@pytest.mark.parametrize("failure", ["save", "replace"])
def test_latent_cache_atomic_failure_preserves_existing_bytes_and_cleans_temp(
    tmp_path: Path, monkeypatch, failure: str
) -> None:
    path = tmp_path / "cache.npz"
    np.savez(path, previous=np.array([11, 12, 13]))
    original_bytes = path.read_bytes()

    if failure == "save":
        def fail_save(*_args, **_kwargs):
            raise RuntimeError("injected np.savez failure")

        monkeypatch.setattr(latent_cache_module.np, "savez", fail_save)
    else:
        def fail_replace(*_args, **_kwargs):
            raise RuntimeError("injected os.replace failure")

        monkeypatch.setattr(latent_cache_module.os, "replace", fail_replace)

    with pytest.raises(RuntimeError, match="injected"):
        _save_latent(path)

    assert path.read_bytes() == original_bytes
    assert _temporary_paths(path) == []


def test_latent_cache_discards_corrupt_previous_npz_and_rebuilds(tmp_path: Path, caplog) -> None:
    path = tmp_path / "cache.npz"
    path.write_bytes(b"truncated npz cache")

    _save_latent(path)

    with np.load(path) as loaded:
        assert loaded["latents"].shape == (1, 2, 2, 2)
    assert "corrupt" in caplog.text
    assert _temporary_paths(path) == []


def test_latent_cache_relative_path_survives_cwd_change_during_previous_load(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    relative_path = Path("nested") / "cache.npz"
    relative_path.parent.mkdir()
    np.savez(relative_path, previous_resolution=np.array([7]))
    other_cwd = tmp_path / "other-cwd"
    other_cwd.mkdir()
    original_load = latent_cache_module.np.load

    def change_cwd_then_load(path, *args, **kwargs):
        monkeypatch.chdir(other_cwd)
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(latent_cache_module.np, "load", change_cwd_then_load)
    _save_latent(relative_path)

    with original_load(tmp_path / relative_path) as loaded:
        assert "previous_resolution" in loaded.files


@pytest.mark.parametrize(
    ("requested_identity", "preserves_old_key"),
    [
        ({"family": "anima", "vae": "vae-a"}, True),
        ({"family": "anima", "vae": "vae-b"}, False),
    ],
)
def test_latent_cache_identity_controls_other_resolution_keys(
    tmp_path: Path, requested_identity: dict, preserves_old_key: bool
) -> None:
    path = tmp_path / "cache.npz"
    old_identity = {"family": "anima", "vae": "vae-a"}
    np.savez(
        path,
        old_resolution=np.array([1]),
        **{identity.NPZ_KEY: identity.encode_npz(old_identity)},
    )

    _save_latent(path, cache_identity=requested_identity)

    with np.load(path) as loaded:
        assert ("old_resolution" in loaded.files) is preserves_old_key
        assert "latents" in loaded.files


@pytest.mark.parametrize("primary_failure", ["save", "flush"])
def test_latent_cache_close_failure_does_not_mask_primary_write_failure(
    tmp_path: Path, monkeypatch, primary_failure: str
) -> None:
    path = tmp_path / "cache.npz"
    np.savez(path, previous=np.array([3]))
    original_bytes = path.read_bytes()
    temporary_path = tmp_path / f".{path.name}.injected.tmp"

    class FailingHandle:
        name = str(temporary_path)

        def flush(self):
            if primary_failure == "flush":
                raise RuntimeError("injected flush failure")

        def close(self):
            raise OSError("injected close failure")

    monkeypatch.setattr(
        latent_cache_module.tempfile,
        "NamedTemporaryFile",
        lambda **_kwargs: FailingHandle(),
    )
    if primary_failure == "save":
        monkeypatch.setattr(
            latent_cache_module.np,
            "savez",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                RuntimeError("injected save failure")
            ),
        )
    else:
        monkeypatch.setattr(latent_cache_module.np, "savez", lambda *_args, **_kwargs: None)

    with pytest.raises(RuntimeError, match=f"injected {primary_failure} failure") as raised:
        _save_latent(path)

    assert path.read_bytes() == original_bytes
    assert any("injected close failure" in note for note in raised.value.__notes__)
    assert _temporary_paths(path) == []


def test_latent_cache_close_failure_preserves_existing_bytes(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "cache.npz"
    np.savez(path, previous=np.array([5]))
    original_bytes = path.read_bytes()
    temporary_path = tmp_path / f".{path.name}.close.tmp"

    class FailingHandle:
        name = str(temporary_path)

        def flush(self):
            pass

        def close(self):
            raise OSError("injected close-only failure")

    monkeypatch.setattr(
        latent_cache_module.tempfile,
        "NamedTemporaryFile",
        lambda **_kwargs: FailingHandle(),
    )
    monkeypatch.setattr(latent_cache_module.np, "savez", lambda *_args, **_kwargs: None)

    with pytest.raises(OSError, match="injected close-only failure"):
        _save_latent(path)

    assert path.read_bytes() == original_bytes
    assert _temporary_paths(path) == []


def test_latent_cache_cleanup_failure_is_added_to_original_exception(
    tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "cache.npz"
    np.savez(path, previous=np.array([4]))
    original_bytes = path.read_bytes()

    monkeypatch.setattr(
        latent_cache_module.np,
        "savez",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("injected save failure")
        ),
    )

    def fail_unlink(_self, *_args, **_kwargs):
        raise OSError("injected unlink failure")

    monkeypatch.setattr(latent_cache_module.Path, "unlink", fail_unlink)
    with pytest.raises(RuntimeError, match="injected save failure") as raised:
        _save_latent(path)

    assert any("injected unlink failure" in note for note in raised.value.__notes__)
    assert path.read_bytes() == original_bytes


def _qwen_edit_info(tmp_path: Path) -> SimpleNamespace:
    reference = tmp_path / "reference.png"
    Image.new("RGB", (64, 32), color=(20, 40, 60)).save(reference)
    return SimpleNamespace(
        absolute_path=str(tmp_path / "target.png"),
        reference_image_path=str(reference),
        caption="make the background blue",
        bucket_reso=(64, 32),
        text_encoder_outputs_npz=str(tmp_path / "nested" / "edit_te.safetensors"),
        edit_reference_latent_path=str(tmp_path / "nested" / "edit_ref.safetensors"),
    )


def _write_qwen_edit_text_cache(info: SimpleNamespace, monkeypatch) -> None:
    strategy = qwen_strategy.QwenImage21EditTextCache(True, 1, False)
    monkeypatch.setattr(
        qwen_strategy,
        "encode_edit_prompt",
        lambda *_args: (
            torch.zeros(2, 4096),
            torch.ones(2, dtype=torch.bool),
            torch.tensor([False, True]),
        ),
    )
    strategy.cache_batch_outputs(None, [object()], None, [info])


def _write_qwen_edit_reference_cache(info: SimpleNamespace, monkeypatch) -> None:
    from library.datasets import image_utils

    monkeypatch.setattr(image_utils, "IMAGE_TRANSFORMS", lambda _pixels: torch.zeros(3, 32, 64))
    monkeypatch.setattr(
        qwen_strategy,
        "prepare_reference_image",
        lambda *_args: (SimpleNamespace(size=(64, 32)), object()),
    )
    monkeypatch.setattr(
        qwen_strategy.QwenImage21LatentCache,
        "_default_cache_batch_latents",
        lambda *_args, **_kwargs: None,
    )
    strategy = qwen_strategy.QwenImage21LatentCache(
        True,
        1,
        False,
        encode_by_vae=lambda _vae, _tensor: torch.zeros(1, 64, 4, 4),
    )
    strategy.cache_batch_latents(torch.nn.Linear(1, 1), [info], False, False, False)


@pytest.mark.parametrize("kind", ["text", "reference"])
def test_qwen_edit_caches_use_atomic_save_and_honor_save_file_monkeypatch(
    tmp_path: Path, monkeypatch, kind: str
) -> None:
    info = _qwen_edit_info(tmp_path)
    calls = []

    def patched_save_file(tensors, path, metadata=None):
        calls.append((tensors, Path(path), metadata))
        return real_save_file(tensors, str(path), metadata=metadata)

    monkeypatch.setattr(qwen_strategy, "save_file", patched_save_file)
    if kind == "text":
        _write_qwen_edit_text_cache(info, monkeypatch)
        path = Path(info.text_encoder_outputs_npz)
    else:
        _write_qwen_edit_reference_cache(info, monkeypatch)
        path = Path(info.edit_reference_latent_path)

    assert path.exists()
    assert calls and calls[0][1].name.startswith(f".{path.name}.")
    assert calls[0][1].suffix == ".tmp"
    assert calls[0][2]["edit_condition_fingerprint"] == qwen_strategy.edit_condition_fingerprint(
        info.reference_image_path, info.caption, info.bucket_reso
    )
    if kind == "text":
        expected = qwen_strategy.QwenImage21EditTextCache(True, 1, False)._cache_metadata()
        expected.update(
            {
                "edit_cache_schema": qwen_strategy.QwenImage21EditTextCache.EDIT_CACHE_SCHEMA,
                "edit_condition_fingerprint": calls[0][2]["edit_condition_fingerprint"],
            }
        )
        assert calls[0][2] == expected
    else:
        assert calls[0][2] == {
            "model_family": "qwen_image_2_1",
            "edit_cache_schema": qwen_strategy.QwenImage21LatentCache.EDIT_LATENT_CACHE_SCHEMA,
            "edit_condition_fingerprint": calls[0][2]["edit_condition_fingerprint"],
        }
    with safe_open(path, framework="pt") as handle:
        assert handle.keys()
    assert _temporary_paths(path) == []


@pytest.mark.parametrize("kind", ["text", "reference"])
def test_qwen_edit_two_argument_save_file_hook_is_used(
    tmp_path: Path, monkeypatch, kind: str
) -> None:
    info = _qwen_edit_info(tmp_path)
    calls = []

    def patched_save_file(tensors, path):
        calls.append((tensors, Path(path)))
        Path(path).write_bytes(b"two-argument save hook")

    monkeypatch.setattr(qwen_strategy, "save_file", patched_save_file)
    if kind == "text":
        _write_qwen_edit_text_cache(info, monkeypatch)
        path = Path(info.text_encoder_outputs_npz)
    else:
        _write_qwen_edit_reference_cache(info, monkeypatch)
        path = Path(info.edit_reference_latent_path)

    assert path.read_bytes() == b"two-argument save hook"
    assert calls and calls[0][1].suffix == ".tmp"
    assert _temporary_paths(path) == []


@pytest.mark.parametrize("kind", ["text", "reference"])
@pytest.mark.parametrize("failure", ["save", "replace"])
def test_qwen_edit_atomic_failure_preserves_existing_bytes_and_cleans_temp(
    tmp_path: Path, monkeypatch, kind: str, failure: str
) -> None:
    info = _qwen_edit_info(tmp_path)
    path = Path(
        info.text_encoder_outputs_npz if kind == "text" else info.edit_reference_latent_path
    )
    path.parent.mkdir(parents=True)
    path.write_bytes(b"existing cache bytes")
    original_bytes = path.read_bytes()

    if failure == "save":
        def fail_save(*_args, **_kwargs):
            raise RuntimeError("injected save_file failure")

        monkeypatch.setattr(qwen_strategy, "save_file", fail_save)
    else:
        def fail_replace(*_args, **_kwargs):
            raise RuntimeError("injected os.replace failure")

        monkeypatch.setattr(cache_io.os, "replace", fail_replace)

    with pytest.raises(RuntimeError, match="injected"):
        if kind == "text":
            _write_qwen_edit_text_cache(info, monkeypatch)
        else:
            _write_qwen_edit_reference_cache(info, monkeypatch)

    assert path.read_bytes() == original_bytes
    assert _temporary_paths(path) == []
