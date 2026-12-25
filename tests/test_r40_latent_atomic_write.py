"""CPU-only R40 contracts for latent NPZ recovery and atomic writes."""

from io import BytesIO
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

from library import cache_identity
import library.preprocess.latents as latents_module
from library.preprocess.latents import (
    _decode_batch,
    _latent_cached,
    _save_batch,
    cache_latents,
    get_latents_npz_path,
)


def _latent() -> np.ndarray:
    return np.ones((16, 1, 1), dtype=np.float32)


def _payload(*, stamp=None, include_other=True) -> dict[str, np.ndarray]:
    payload = {
        "latents_1x1": _latent(),
        "original_size_1x1": np.array([8, 8]),
        "crop_ltrb_1x1": np.array([0, 0, 8, 8]),
    }
    if include_other:
        payload["latents_1x2"] = np.ones((16, 1, 2), dtype=np.float32)
    if stamp is not None:
        payload[cache_identity.NPZ_KEY] = cache_identity.encode_npz(stamp)
    return payload


def _npz_bytes(payload: dict[str, np.ndarray]) -> bytes:
    stream = BytesIO()
    np.savez(stream, **payload)
    return stream.getvalue()


def _corrupt_npz(kind: str) -> bytes:
    valid = _npz_bytes(_payload(include_other=False))
    if kind == "zero":
        return b""
    if kind == "truncated":
        return valid[: max(1, len(valid) // 2)]
    if kind == "invalid":
        return b"this is not an npz archive"
    if kind == "crc":
        corrupted = bytearray(valid)
        with zipfile.ZipFile(BytesIO(valid)) as archive:
            info = archive.getinfo("latents_1x1.npy")
            data_start = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
            corrupted[data_start + info.compress_size - 1] ^= 0xFF
        return bytes(corrupted)
    raise AssertionError(kind)


def _stamp(name: str) -> dict[str, str]:
    return {"schema": "1", "stage": "vae-latents", "family": "anima", "vae": name}


class _CPUVAE:
    device = torch.device("cpu")
    dtype = torch.float32


def _encode(_vae, images):
    return torch.ones((images.shape[0], 16, 1, 1), dtype=torch.float32)


@pytest.mark.parametrize("kind", ["zero", "truncated", "invalid", "crc"])
@pytest.mark.parametrize("overwrite", [False, True])
def test_corrupt_latent_rebuilds_for_both_overwrite_modes(tmp_path, capsys, kind, overwrite):
    image = tmp_path / "sample.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(image)
    npz_path = get_latents_npz_path(image, (8, 8))
    npz_path.write_bytes(_corrupt_npz(kind))

    stats = cache_latents(
        tmp_path,
        _CPUVAE(),
        batch_size=1,
        io_workers=1,
        overwrite=overwrite,
        encode_fn=_encode,
    )

    assert stats.written == 1
    with np.load(npz_path) as loaded:
        assert loaded["latents_1x1"].shape == (16, 1, 1)
        assert np.isfinite(loaded["latents_1x1"]).all()
    assert "rebuilding" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize(
    "key_payload",
    [
        {},
        {"latents_1x1": np.zeros((8, 1, 1), dtype=np.float32)},
        {"latents_1x1": np.zeros((16, 1, 1), dtype=np.int32)},
        {"latents_1x1": np.full((16, 1, 1), np.nan, dtype=np.float32)},
        {"latents_1x1": np.empty((16, 1, 1), dtype=object)},
    ],
    ids=["missing-key", "wrong-channels", "non-floating", "non-finite", "pickle-object"],
)
def test_latent_cached_rejects_invalid_target_key(tmp_path, key_payload):
    path = tmp_path / "latent.npz"
    np.savez(path, **key_payload)

    assert not _latent_cached(path, 8, 8, latent_channels=16)


def test_latent_cached_rejects_crc_corruption(tmp_path, capsys):
    path = tmp_path / "latent.npz"
    path.write_bytes(_corrupt_npz("crc"))

    assert not _latent_cached(path, 8, 8, latent_channels=16)
    assert "rebuilding" in capsys.readouterr().out


def test_latent_cached_normal_hit_validates_target_key(tmp_path):
    path = tmp_path / "latent.npz"
    np.savez(path, **_payload(include_other=True))

    assert _latent_cached(path, 8, 8, latent_channels=16)


def test_save_batch_preserves_other_resolution_for_matching_identity(tmp_path):
    path = tmp_path / "latent.npz"
    stamp = _stamp("vae-a")
    np.savez(path, **_payload(stamp=stamp))

    _save_batch([(path, np.full((16, 1, 1), 2, dtype=np.float32), (8, 8))], cache_identity=stamp)

    with np.load(path) as loaded:
        assert "latents_1x2" in loaded.files
        np.testing.assert_array_equal(loaded["latents_1x1"], 2)


def test_save_batch_preserves_other_resolution_without_identity(tmp_path):
    path = tmp_path / "latent.npz"
    np.savez(path, **_payload(include_other=True))

    _save_batch([(path, _latent(), (8, 8))])

    with np.load(path) as loaded:
        assert "latents_1x2" in loaded.files


def test_save_batch_handles_non_contiguous_latent_and_empty_batch(tmp_path):
    path = tmp_path / "latent.npz"
    source = np.arange(32, dtype=np.float32).reshape(16, 1, 2)
    latent = source[..., :1]
    assert not latent.flags.c_contiguous

    _save_batch([(path, latent, (8, 8))])
    _save_batch([])

    with np.load(path) as loaded:
        np.testing.assert_array_equal(loaded["latents_1x1"], latent)


def test_cache_probe_keeps_empty_batch_and_old_decode_position_arguments(tmp_path):
    assert _decode_batch([], 8, 8, None, tmp_path, False, None, 8, None, False, False) == (
        [],
        [],
        [],
        None,
    )


@pytest.mark.parametrize("old_stamp", [_stamp("vae-a"), None], ids=["mismatch", "legacy"])
def test_save_batch_drops_other_resolution_without_matching_identity(tmp_path, old_stamp, capsys):
    path = tmp_path / "latent.npz"
    np.savez(path, **_payload(stamp=old_stamp))
    new_stamp = _stamp("vae-b")

    _save_batch([(path, _latent(), (8, 8))], cache_identity=new_stamp)

    with np.load(path) as loaded:
        assert "latents_1x2" not in loaded.files
        assert cache_identity.read_npz_stamp(loaded) == new_stamp
    assert "dropping" in capsys.readouterr().out


def test_save_batch_write_failure_preserves_old_bytes_and_cleans_tmp(tmp_path, monkeypatch):
    path = tmp_path / "latent.npz"
    stamp = _stamp("vae-a")
    np.savez(path, **_payload(stamp=stamp))
    original = path.read_bytes()

    def fail_save(file_handle, **_kwargs):
        file_handle.write(b"partial archive")
        raise OSError("injected write failure")

    monkeypatch.setattr(np, "savez", fail_save)
    with pytest.raises(OSError, match="injected write failure"):
        _save_batch([(path, _latent(), (8, 8))], cache_identity=stamp)

    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))


def test_save_batch_replace_failure_preserves_old_bytes_and_cleans_tmp(tmp_path, monkeypatch):
    path = tmp_path / "latent.npz"
    np.savez(path, **_payload(include_other=False))
    original = path.read_bytes()

    def fail_replace(*_args):
        raise OSError("injected replace failure")

    monkeypatch.setattr(latents_module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected replace failure"):
        _save_batch([(path, _latent(), (8, 8))])

    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))


def test_save_batch_does_not_swallow_permission_error(tmp_path, monkeypatch):
    path = tmp_path / "latent.npz"
    np.savez(path, **_payload(include_other=False))

    def deny_load(*_args, **_kwargs):
        raise PermissionError("injected permission failure")

    monkeypatch.setattr(np, "load", deny_load)
    with pytest.raises(PermissionError, match="injected permission failure"):
        _latent_cached(path, 8, 8)
    with pytest.raises(PermissionError, match="injected permission failure"):
        _save_batch([(path, _latent(), (8, 8))])


def test_cache_path_permission_error_is_not_treated_as_missing(tmp_path, monkeypatch):
    path = tmp_path / "latent.npz"
    np.savez(path, **_payload(include_other=False))

    def deny_stat(_self):
        raise PermissionError("injected stat permission failure")

    monkeypatch.setattr(type(path), "stat", deny_stat)
    with pytest.raises(PermissionError, match="injected stat permission failure"):
        _latent_cached(path, 8, 8)
    with pytest.raises(PermissionError, match="injected stat permission failure"):
        _save_batch([(path, _latent(), (8, 8))])
