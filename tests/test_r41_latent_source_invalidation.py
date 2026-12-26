"""CPU regressions for source-aware latent reuse and atomic replacement."""

import hashlib
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from textwrap import dedent

import numpy as np
import pytest
import torch
from PIL import Image

from library import cache_identity as identity
from library.preprocess.latents import (
    _latent_cached,
    _save_batch,
    cache_latents,
    count_pending_latents,
    get_latents_npz_path,
)


class _PixelVAE:
    device = torch.device("cpu")

    def __init__(self, dtype):
        self.dtype = dtype

    def encode_pixels_to_latents(self, images):
        return images[:, :1, ::8, ::8].expand(-1, 16, -1, -1)


def _cache(root, *, dtype=torch.float32, **kwargs):
    return cache_latents(root, _PixelVAE(dtype), batch_size=1, io_workers=1, **kwargs)


@pytest.fixture
def sample(tmp_path):
    image = tmp_path / "sample.png"
    Image.new("RGB", (8, 8), "white").save(image)
    return image, get_latents_npz_path(image, (8, 8))


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("same_mtime", [False, True])
def test_same_path_replacement_rebuilds(tmp_path, sample, strict, same_mtime):
    image, path = sample
    options = dict(require_cache_identity=strict)
    assert _cache(tmp_path, **options).written == 1
    with np.load(path) as old:
        np.testing.assert_array_equal(old["latents_1x1"], 1.0)

    stat = image.stat()
    Image.new("RGB", (8, 8), "black").save(image)
    mtime = stat.st_mtime_ns + (0 if same_mtime else 2_000_000_000)
    os.utime(image, ns=(stat.st_atime_ns, mtime))
    assert (image.stat().st_mtime_ns == stat.st_mtime_ns) is same_mtime
    assert count_pending_latents(tmp_path, **options) == (1, 1)
    assert _latent_cached(path, 8, 8)  # Old callers cannot check the source.
    assert _cache(tmp_path, **options).written == 1
    with np.load(path) as new:
        np.testing.assert_array_equal(new["latents_1x1"], -1.0)
        assert new["source_sha256"].item() == hashlib.sha256(image.read_bytes()).hexdigest()
    assert count_pending_latents(tmp_path, **options) == (0, 1)
    assert _cache(tmp_path, **options).skipped == 1


def test_source_replaced_during_encode_keeps_decoded_digest(tmp_path, sample):
    image, path = sample
    original_sha = hashlib.sha256(image.read_bytes()).hexdigest()

    def replace_then_encode(vae, images):
        Image.new("RGB", (8, 8), "black").save(image)
        return vae.encode_pixels_to_latents(images)

    _cache(tmp_path, encode_fn=replace_then_encode)
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["latents_1x1"], 1.0)
        assert saved["source_sha256"].item() == original_sha
    assert count_pending_latents(tmp_path) == (1, 1)


@pytest.mark.parametrize("change", ["removed", "resized"])
def test_changed_after_grouping_is_isolated(tmp_path, sample, change):
    image, path = sample
    _cache(tmp_path)
    before = path.read_bytes()
    Image.new("RGB", (8, 8), "black").save(tmp_path / "other.png")

    def change_after_grouping(_step, *, total=None, **_kwargs):
        if total is not None:
            if change == "removed":
                image.unlink()
            else:
                Image.new("RGB", (16, 8), "black").save(image)

    stats = cache_latents(
        tmp_path,
        _PixelVAE(torch.float32),
        batch_size=2,
        io_workers=1,
        skip_corrupt=True,
        progress=change_after_grouping,
    )
    assert (stats.seen, stats.written, stats.skipped) == (2, 1, 1)
    assert path.read_bytes() == before


@pytest.mark.parametrize("kind", ["object", "multiple", "npy"])
def test_invalid_source_record_rebuilds_without_pickle(tmp_path, sample, kind):
    image, path = sample
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    latent = np.zeros((16, 1, 1), np.float32)
    if kind == "npy":
        with path.open("wb") as stream:
            np.save(stream, latent)
    else:
        value = np.array(digest, dtype=object) if kind == "object" else [digest, digest]
        np.savez(path, latents_1x1=latent, source_sha256=value)
    assert count_pending_latents(tmp_path) == (1, 1)
    assert _cache(tmp_path).written == 1
    with np.load(path, allow_pickle=False) as saved:
        assert saved["source_sha256"].item() == digest
        np.testing.assert_array_equal(saved["latents_1x1"], 1.0)


def test_legacy_source_policy_with_matching_vae(tmp_path, sample):
    image, path = sample
    stamp = identity.latent_cache_identity(family="anima")
    np.savez(
        path,
        latents_1x1=np.zeros((16, 1, 1), dtype=np.float32),
        latents_1x2=np.zeros((16, 1, 2), dtype=np.float32),
        **{identity.NPZ_KEY: identity.encode_npz(stamp)},
    )
    assert count_pending_latents(tmp_path, cache_identity=stamp) == (0, 1)
    assert _cache(tmp_path, cache_identity=stamp).skipped == 1
    strict = dict(cache_identity=stamp, require_cache_identity=True)
    assert _latent_cached(path, 8, 8, **strict)
    assert count_pending_latents(tmp_path, **strict) == (1, 1)
    assert _cache(tmp_path, **strict).written == 1
    with np.load(path) as new:
        assert new["source_sha256"].item() == hashlib.sha256(image.read_bytes()).hexdigest()
        assert "latents_1x2" not in new.files
        assert identity.read_npz_stamp(new) == stamp
    assert count_pending_latents(tmp_path, **strict) == (0, 1)


def test_preserve_other_resolutions_only_for_same_source(tmp_path, sample):
    image, path = sample
    stamp = identity.latent_cache_identity(family="anima")
    _cache(tmp_path, cache_identity=stamp)
    with np.load(path) as old:
        payload = dict(old)
    np.savez(path, **payload, latents_1x2=np.ones((16, 1, 2)), original_size_1x2=[16, 8])
    _cache(tmp_path, cache_identity=stamp, overwrite=True)
    with np.load(path) as same:
        assert "latents_1x2" in same.files

    Image.new("RGB", (8, 8), "black").save(image)
    assert _cache(tmp_path, cache_identity=stamp).written == 1
    with np.load(path) as new:
        assert "latents_1x2" not in new.files
        assert "original_size_1x2" not in new.files
        np.testing.assert_array_equal(new["latents_1x1"], -1.0)


def test_spawn_legacy_write_cannot_inherit_verified_digest(tmp_path, sample):
    image, path = sample
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    latent = np.ones((16, 1, 1), np.float32)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        pool.submit(_save_batch, [(path, latent, (8, 8), digest)]).result(timeout=30)
        assert count_pending_latents(tmp_path, require_cache_identity=True) == (0, 1)
        pool.submit(_save_batch, [(path, -latent, (8, 8))]).result(timeout=30)
    assert count_pending_latents(tmp_path, require_cache_identity=True) == (1, 1)
    assert count_pending_latents(tmp_path) == (0, 1)
    with np.load(path) as saved:
        assert "source_sha256" not in saved.files
        np.testing.assert_array_equal(saved["latents_1x1"], -1.0)


def test_worker_batches_keep_digest_and_latent_paired(tmp_path):
    images = [tmp_path / f"{i}.png" for i in range(6)]
    for i, image in enumerate(images):
        Image.new("RGB", (16, 8), (255, i, 0)).save(image)
    options = dict(batch_size=2, io_workers=2, require_cache_identity=True)
    vae = _PixelVAE(torch.float32)
    assert cache_latents(tmp_path, vae, **options).written == 6
    for i in range(0, len(images), 2):
        Image.new("RGB", (16, 8), (0, i, 0)).save(images[i])
    assert count_pending_latents(tmp_path, require_cache_identity=True) == (3, 6)
    stats = cache_latents(tmp_path, vae, **options)
    assert (stats.written, stats.skipped) == (3, 3)
    for i, image in enumerate(images):
        with np.load(get_latents_npz_path(image, (16, 8))) as saved:
            assert saved["source_sha256"].item() == hashlib.sha256(image.read_bytes()).hexdigest()
            assert saved["latents_1x2"].shape == (16, 1, 2)
            np.testing.assert_array_equal(saved["latents_1x2"], 1.0 if i % 2 else -1.0)
    assert not list(tmp_path.glob("*.tmp"))


def test_optional_vae_compute_dtype(tmp_path, sample):
    _, path = sample
    default = identity.latent_cache_identity(family="anima")
    assert "compute_dtype" not in default
    assert identity.latent_cache_identity(family="anima", compute_dtype=None) == default
    bf16 = identity.latent_cache_identity(family="anima", compute_dtype="bf16")
    fp16 = identity.latent_cache_identity(family="anima", compute_dtype="float16")
    assert bf16 == identity.latent_cache_identity(family="anima", compute_dtype=torch.bfloat16)
    assert bf16 == identity.latent_cache_identity(family="anima", compute_dtype="bfloat16")
    assert bf16 == dict(default, compute_dtype="bfloat16")
    assert bf16 != fp16
    _cache(tmp_path, cache_identity=default)
    with np.load(path) as saved:
        assert identity.read_npz_stamp(saved) == default
    assert count_pending_latents(tmp_path, cache_identity=bf16) == (1, 1)
    assert _cache(tmp_path, dtype=torch.bfloat16, cache_identity=bf16).written == 1
    assert count_pending_latents(tmp_path, cache_identity=default) == (0, 1)
    assert count_pending_latents(tmp_path, cache_identity=fp16) == (1, 1)
    assert _cache(tmp_path, dtype=torch.float16, cache_identity=fp16).written == 1
    assert count_pending_latents(tmp_path, cache_identity=fp16) == (0, 1)


def test_latent_identity_does_not_import_torch():
    child = dedent("""
        import sys
        from library.cache_identity import latent_cache_identity

        latent_cache_identity(family="anima", compute_dtype="bf16")
        assert "torch" not in sys.modules
    """)
    subprocess.run([sys.executable, "-c", child], check=True, timeout=15)


def test_save_batch_file_size_limit_preserves_npz(tmp_path, sample):
    resource = pytest.importorskip("resource")
    if not hasattr(resource, "RLIMIT_FSIZE"):
        pytest.skip("requires RLIMIT_FSIZE")
    _, path = sample
    _cache(tmp_path)
    before = path.read_bytes()
    child = dedent("""
        import errno
        import resource
        import signal
        import sys
        from pathlib import Path

        import numpy as np
        from library.preprocess.latents import _save_batch

        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (4096, hard))
        try:
            _save_batch([(Path(sys.argv[1]), np.ones((16, 64, 64), np.float32), (512, 512))])
        except OSError as exc:
            if exc.errno != errno.EFBIG:
                raise
        else:
            raise AssertionError("expected EFBIG from RLIMIT_FSIZE")
    """)
    result = subprocess.run(
        [sys.executable, "-c", child, str(path)], capture_output=True, text=True, timeout=45
    )
    assert result.returncode == 0, result.stderr
    assert path.read_bytes() == before
    assert _latent_cached(path, 8, 8)
    assert not list(tmp_path.glob("*.tmp"))
