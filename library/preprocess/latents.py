"""Cache VAE latents for a dataset directory.

Orchestration extracted from ``preprocess/cache_latents.py`` (see
``docs/proposal/tooling_architecture.md`` §A). The script keeps only argparse +
VAE load; the walk → group-by-resolution → batched-encode → idempotent-save
loop lives here.

Idempotence note: a single ``{stem}_{WxH}_anima.npz`` can hold *multiple*
resolutions (one ``latents_{H}x{W}`` key each), so the skip is per-resolution
*inside* the encode loop rather than a whole-file existence check.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import zipfile
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

logger = logging.getLogger(__name__)

import numpy as np
import torch
from PIL import Image

from library import cache_identity as _identity
from library.io.cache import resolve_cache_path
from library.io.cache_names import latent_cache_suffix
from library.models.latent_space import LatentSpaceSpec
from library.datasets.image_utils import IMAGE_TRANSFORMS
from library.preprocess._dataset import PreprocessStats, group_by_shape, walk_images
from library.preprocess._progress import ProgressFn
from library.preprocess.adaptive_batch import AutoBatcher, batch_size_arg, iter_batches
from library.strategies.latent_geometry import validate_latent_batch_geometry


_CORRUPT_NPZ_ERRORS = (EOFError, zipfile.BadZipFile, ValueError, zlib.error)


def _warn_corrupt_latent_cache(npz_path: Path, exc: BaseException) -> None:
    print(
        f"  ⚠ Corrupt latent cache {npz_path} "
        f"({type(exc).__name__}: {exc}); rebuilding."
    )


def _latent_cache_exists(npz_path: Path) -> bool:
    try:
        npz_path.stat()
    except FileNotFoundError:
        return False
    return True


def get_latents_npz_path(
    image_path: Path,
    image_size: tuple[int, int],
    cache_dir: Path | None = None,
    image_dir: Path | None = None,
    latent_space_name: str | None = None,
) -> Path:
    """Latent sidecar path: ``{stem}_{WxH}_anima.npz`` by default.

    ``latent_space_name`` selects the space suffix via
    :func:`library.io.cache_names.latent_cache_suffix` (e.g.
    ``"dcgen_f32c32"`` → ``_dcgen_f32c32.npz``). With ``cache_dir`` the cache
    is redirected there (nested under the source subpath when ``image_dir`` is
    given); otherwise it lives next to the image.
    """
    suffix = (
        f"_{image_size[0]:04d}x{image_size[1]:04d}"
        + latent_cache_suffix(latent_space_name)
    )
    if cache_dir is None:
        return image_path.with_name(image_path.stem + suffix)
    return Path(
        resolve_cache_path(
            str(image_path),
            suffix,
            cache_dir=str(cache_dir),
            image_dir=str(image_dir) if image_dir is not None else None,
        )
    )


def _open_latent_npz(npz_path: Path):
    archive = np.load(npz_path, allow_pickle=False)
    if isinstance(archive, np.ndarray):
        raise ValueError("Expected a latent NPZ archive, got an NPY array")
    return archive


def _read_source_sha256(npz) -> str | None:
    if "source_sha256" not in npz.files:
        return None
    return str(np.asarray(npz["source_sha256"]).item())


def _latent_cached(
    npz_path: Path,
    w: int,
    h: int,
    vae_spatial_compression: int = 8,
    *,
    cache_identity: dict | None = None,
    require_cache_identity: bool = False,
    latent_channels: int | None = None,
    image_path: Path | None = None,
) -> bool:
    """True iff ``npz_path`` already holds the ``(w, h)`` latent.

    A single NPZ can carry several resolutions (one ``latents_{H}x{W}`` key
    each), so the check is per-resolution, not whole-file existence. A
    truncated / unreadable NPZ counts as not-cached (it'll be re-encoded).
    ``vae_spatial_compression`` converts pixel ``(w,h)`` to latent ``(H,W)``."""
    if not _latent_cache_exists(npz_path):
        return False
    key = f"latents_{h // vae_spatial_compression}x{w // vae_spatial_compression}"
    try:
        with _open_latent_npz(npz_path) as npz:
            if cache_identity is not None:
                recorded = _identity.read_npz_stamp(npz)
                # A sidecar encoded by a different VAE must be rebuilt even
                # when the requested resolution key is present.
                if _identity.evaluate(
                    recorded, cache_identity, require_identity=require_cache_identity
                ) == "stale":
                    return False
                if _identity.compare(recorded, cache_identity) == "absent":
                    _identity.warn_legacy("VAE latent", npz_path)
            if key not in npz:
                return False
            if image_path is not None:
                recorded_sha = _read_source_sha256(npz)
                if recorded_sha is None and require_cache_identity:
                    return False
                if recorded_sha is not None:
                    with image_path.open("rb") as source:
                        current_sha = hashlib.file_digest(source, "sha256").hexdigest()
                    if current_sha != recorded_sha:
                        return False
            latent = npz[key]
            expected_hw = (h // vae_spatial_compression, w // vae_spatial_compression)
            if latent.dtype.kind != "f" or latent.ndim not in (3, 4):
                return False
            if tuple(latent.shape[-2:]) != expected_hw:
                return False
            if latent_channels is not None and latent.shape[0] != latent_channels:
                return False
            if latent.ndim == 4 and latent.shape[1] != 1:
                return False
            return bool(np.isfinite(latent).all())
    except FileNotFoundError:
        # A vanished source is reported per image by the decode stage.
        return False
    except _CORRUPT_NPZ_ERRORS as exc:
        _warn_corrupt_latent_cache(npz_path, exc)
        return False


def count_pending_latents(
    data_dir: Path,
    *,
    cache_dir: Path | None = None,
    recursive: bool = False,
    path_pattern: str | None = None,
    overwrite: bool = False,
    latent_space_name: str | None = None,
    vae_spatial_compression: int = 8,
    cache_identity: dict | None = None,
    require_cache_identity: bool = False,
    latent_channels: int | None = None,
) -> tuple[int, int]:
    """Return ``(pending, total)`` latent caches **without loading the VAE**.

    ``pending`` is the number of images whose ``(W, H)`` latent isn't already
    on disk; ``total`` is every enumerated image. Mirrors the per-resolution
    skip in :func:`cache_latents`, so the entry point can skip the (slow) VAE
    load entirely when ``pending == 0``. Checks the source digest when recorded
    and reads only the requested latent array.
    With ``overwrite`` every enumerated image counts as pending."""
    image_files = walk_images(data_dir, recursive=recursive, pattern=path_pattern)
    if overwrite:
        return len(image_files), len(image_files)
    pending = 0
    for (w, h), paths in group_by_shape(image_files).items():
        for p in paths:
            npz_path = get_latents_npz_path(
                p,
                (w, h),
                cache_dir=cache_dir,
                image_dir=data_dir,
                latent_space_name=latent_space_name,
            )
            if not _latent_cached(
                npz_path,
                w,
                h,
                vae_spatial_compression=vae_spatial_compression,
                cache_identity=cache_identity,
                require_cache_identity=require_cache_identity,
                latent_channels=latent_channels,
                image_path=p,
            ):
                pending += 1
    return pending, len(image_files)


def _decode_batch(
    batch_paths: list[Path],
    w: int,
    h: int,
    cache_dir: Path | None,
    data_dir: Path,
    overwrite: bool = False,
    latent_space_name: str | None = None,
    vae_spatial_compression: int = 8,
    cache_identity: dict | None = None,
    require_cache_identity: bool = False,
    skip_corrupt: bool = False,
    latent_channels: int | None = None,
) -> tuple[
    list[Path],
    list[tuple[Path, str]],
    list[tuple[Path, tuple[int, int], str]],
    "torch.Tensor | None",
]:
    """CPU stage: per-resolution skip-probe + decode + transform a batch.

    Returns ``(skipped, failed, kept, img_batch)`` — already-cached paths,
    ``(path, reason)`` for images that wouldn't decode (truncated / corrupt),
    the ``(path, (w, h), source_sha256)`` survivors, and their stacked CPU tensor (``None`` if
    nothing survived). A bad file is isolated to its own entry rather than
    raising, so one corrupt staged PNG can be reported without aborting the worker. Runs on a
    worker thread (pure PIL/numpy/torch-CPU), overlapping the previous GPU encode."""
    skipped: list[Path] = []
    failed: list[tuple[Path, str]] = []
    kept: list[tuple[Path, tuple[int, int], str]] = []
    tensors: list[torch.Tensor] = []
    for p in batch_paths:
        npz_path = get_latents_npz_path(
            p,
            (w, h),
            cache_dir=cache_dir,
            image_dir=data_dir,
            latent_space_name=latent_space_name,
        )
        if not overwrite and _latent_cached(
            npz_path,
            w,
            h,
            vae_spatial_compression=vae_spatial_compression,
            latent_channels=latent_channels,
            cache_identity=cache_identity,
            require_cache_identity=require_cache_identity,
            image_path=p,
        ):
            skipped.append(p)
            continue
        try:
            # Bind the digest to the bytes decoded here, even if the file is
            # replaced before the asynchronous save.
            source = p.read_bytes()
            with Image.open(BytesIO(source)) as image:
                if image.size != (w, h):
                    raise ValueError(f"Image size changed from {(w, h)} to {image.size}")
                img_np = np.array(image.convert("RGB"))
        except Exception as e:
            failed.append((p, f"{type(e).__name__}: {e}"))
            continue
        tensors.append(IMAGE_TRANSFORMS(img_np))
        kept.append((p, (w, h), hashlib.sha256(source).hexdigest()))
    img_batch = torch.stack(tensors, dim=0) if tensors else None
    return skipped, failed, kept, img_batch


def _load_previous_latents(
    npz_path: Path, cache_identity: dict | None, source_sha256: str | None = None
) -> dict:
    if not _latent_cache_exists(npz_path):
        return {}
    try:
        with _open_latent_npz(npz_path) as npz:
            # Never stamp unverified legacy resolutions as belonging to a new source.
            if source_sha256 is not None and _read_source_sha256(npz) != source_sha256:
                print(f"  No matching source digest for {npz_path.name}: rebuilding latent cache.")
                return {}
            previous = _identity.read_npz_stamp(npz)
            state = (
                None
                if cache_identity is None
                else _identity.compare(previous, cache_identity)
            )
            if state == "match" or cache_identity is None:
                return {key: npz[key] for key in npz.files}
            if state == "mismatch":
                print(
                    f"  VAE identity changed for {npz_path.name}: dropping "
                    "latents encoded by the previous VAE."
                )
            else:
                print(
                    f"  Latent cache {npz_path.name} has no matching VAE "
                    "identity; dropping legacy latent keys."
                )
    except _CORRUPT_NPZ_ERRORS as exc:
        _warn_corrupt_latent_cache(npz_path, exc)
    return {}


_SaveItem = tuple[Path, np.ndarray, tuple[int, int]] | tuple[Path, np.ndarray, tuple[int, int], str]


def _save_batch(
    items: list[_SaveItem],
    *,
    cache_identity: dict | None = None,
) -> None:
    """IO stage: write ``(npz_path, latent, size[, source_sha256])``. Preserves
    other resolutions for a matching source and VAE. Each npz_path
    is written exactly once per ``cache_latents`` call, so threaded saves of a
    batch don't race. Runs on a worker thread, overlapping the next GPU encode."""
    for item in items:
        if len(item) == 3:
            npz_path, lat_np, size = item
            source_sha256 = None
        else:
            npz_path, lat_np, size, source_sha256 = item
        key_reso_suffix = f"_{lat_np.shape[-2]}x{lat_np.shape[-1]}"
        kwargs = _load_previous_latents(npz_path, cache_identity, source_sha256)
        if source_sha256 is None:
            # A legacy write cannot vouch for the source of the new latent.
            kwargs.pop("source_sha256", None)
        else:
            kwargs["source_sha256"] = np.array(source_sha256)
        if cache_identity is not None:
            kwargs[_identity.NPZ_KEY] = _identity.encode_npz(cache_identity)
        kwargs[f"latents{key_reso_suffix}"] = lat_np
        kwargs[f"original_size{key_reso_suffix}"] = np.array(list(size))
        kwargs[f"crop_ltrb{key_reso_suffix}"] = np.array([0, 0, size[0], size[1]])
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=npz_path.parent,
                prefix=f".{npz_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                np.savez(fh, **kwargs)
                fh.flush()
            os.replace(tmp_path, npz_path)
        except BaseException:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise


def _encode_latent_batch(vae, images, encode_fn):
    images = images.to(device=vae.device, dtype=vae.dtype)
    with torch.no_grad():
        if encode_fn is not None:
            return encode_fn(vae, images).cpu()
        return vae.encode_pixels_to_latents(images).cpu()


def cache_latents(  # guard-ok: this focused fix preserves the existing cache orchestration; broad extraction is out of scope
    data_dir: Path,
    vae,
    *,
    cache_dir: Path | None = None,
    recursive: bool = False,
    path_pattern: str | None = None,
    batch_size: int | str = "auto",
    progress: ProgressFn | None = None,
    io_workers: int | None = None,
    overwrite: bool = False,
    latent_space_name: str | None = None,
    vae_spatial_compression: int = 8,
    encode_fn=None,
    cache_identity: dict | None = None,
    require_cache_identity: bool = False,
    latent_spec: LatentSpaceSpec | None = None,
    skip_corrupt: bool = False,
) -> PreprocessStats:  # guard-ok: owned fix adds fail-loud corruption policy to existing cache orchestration
    """Encode every image under ``data_dir`` through ``vae`` → latent NPZs.

    ``vae`` is supplied loaded + on-device (``device``/``dtype`` are read off
    it). Returns counts; pass ``progress`` for a per-image bar. With
    ``overwrite`` the per-resolution skip is bypassed and every (W,H) latent is
    re-encoded (the matching ``latents_{H}x{W}`` key is replaced in place,
    other-resolution keys preserved for the same source and VAE).

    The VAE forward stays serial on the calling thread (single GPU stream); the
    per-batch disk decode + image transform and the npz read-modify-write are
    CPU/IO, so they're farmed to thread pools that overlap the GPU — the GPU no
    longer idles between batches. ``io_workers`` sizes those pools (default
    ``min(8, cpu_count)``). Output is byte-identical to the serial path."""
    batch_size = batch_size_arg(batch_size)
    latent_channels = latent_spec.latent_channels if latent_spec is not None else None
    image_files = walk_images(data_dir, recursive=recursive, pattern=path_pattern)
    stats = PreprocessStats(seen=len(image_files))
    corrupt: list[tuple[Path, str]] = []
    valid_image_files: list[Path] = []
    for path in image_files:
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            corrupt.append((path, f"{type(exc).__name__}: {exc}"))
        else:
            valid_image_files.append(path)
    if corrupt and not skip_corrupt:
        details = "; ".join(f"{path}: {reason}" for path, reason in corrupt)
        raise RuntimeError(
            f"Failed to decode {len(corrupt)} image(s) while caching latents: {details}"
        )
    stats.skipped += len(corrupt)
    reso_groups = group_by_shape(valid_image_files)

    if progress is not None:
        progress(0, total=len(image_files))

    tuners = {
        (w, h): AutoBatcher(vae.device, label=f"vae/{w}x{h}",
                           cleanup=getattr(vae, "clear_cache", None))
        for w, h in reso_groups
    } if batch_size == "auto" else {}

    def batches():
        for (w, h), paths in reso_groups.items():
            tuner = tuners.get((w, h))
            for group in iter_batches(paths, lambda: tuner.batch_size if tuner else batch_size):
                yield w, h, group

    workers = io_workers or min(8, (os.cpu_count() or 4))
    depth = 1 if tuners else max(2, workers // 2)
    max_saves = max(2, workers)  # in-flight npz writes before backpressure
    it = iter(batches())
    decode_q: deque = deque()
    save_q: deque = deque()
    failed_all: list[tuple[Path, str]] = []

    def _submit_decode(decode_ex) -> bool:
        b = next(it, None)
        if b is None:
            return False
        w, h, bp = b
        decode_q.append(
            decode_ex.submit(
                _decode_batch,
                bp,
                w,
                h,
                cache_dir,
                data_dir,
                overwrite,
                latent_space_name,
                vae_spatial_compression,
                cache_identity,
                require_cache_identity,
                skip_corrupt,
                latent_channels,
            )
        )
        return True

    with (
        ThreadPoolExecutor(max_workers=workers) as decode_ex,
        ThreadPoolExecutor(max_workers=workers) as save_ex,
    ):
        for _ in range(depth):  # prime the decode window
            if not _submit_decode(decode_ex):
                break
        while decode_q:
            skipped, failed, kept, img_batch = decode_q.popleft().result()
            _submit_decode(decode_ex)  # keep a decode in flight

            for p in skipped:
                stats.skipped += 1
                if progress is not None:
                    progress(1, detail=f"skip {p.name}")
            for p, reason in failed:  # isolate corrupt files; don't abort the run
                failed_all.append((p, reason))
                if progress is not None:
                    progress(1, detail=f"FAILED {p.name}")
            if img_batch is None:
                continue

            tuner = tuners.get(kept[0][1])
            if tuner is not None:
                latents = tuner.encode_all(
                    img_batch, lambda images: _encode_latent_batch(vae, images, encode_fn)
                )
            else:
                latents = _encode_latent_batch(vae, img_batch, encode_fn)

            if latent_spec is not None:
                validate_latent_batch_geometry(
                    latents,
                    [size for _, size, _ in kept],
                    latent_spec,
                    label=f"{latent_spec.name} preprocess latent",
                )
            items: list[_SaveItem] = []
            for i, (p, size, source_sha256) in enumerate(kept):
                npz_path = get_latents_npz_path(
                    p,
                    size,
                    cache_dir=cache_dir,
                    image_dir=data_dir,
                    latent_space_name=latent_space_name,
                )
                items.append((npz_path, latents[i].float().numpy(), size, source_sha256))
                stats.written += 1
                if progress is not None:
                    progress(1, detail=f"{p.name} → {size[0]}x{size[1]}")
            save_q.append(
                save_ex.submit(_save_batch, items, cache_identity=cache_identity)
            )

            while len(save_q) >= max_saves:  # backpressure on the save side
                save_q.popleft().result()
        for f in save_q:  # surface any write error + drain remaining writes
            f.result()

    if failed_all and not skip_corrupt:
        details = "; ".join(f"{path}: {reason}" for path, reason in failed_all)
        raise RuntimeError(
            f"Failed to decode {len(failed_all)} image(s) while caching latents: {details}"
        )
    if failed_all:
        stats.skipped += len(failed_all)
        print(
            f"\n⚠ {len(failed_all)} image(s) could not be decoded and were skipped "
            f"(no latent cached — re-stage these, e.g. delete + re-run mangafy):"
        )
        for p, reason in failed_all:
            print(f"  {p}  ({reason})")

    return stats
