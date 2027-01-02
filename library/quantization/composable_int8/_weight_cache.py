"""Persistent safetensors cache (schema v2) for frozen pre-quantized INT8 base weights.

Layout under the user-supplied cache root::

    <cache_dir>/
      <model_id_32hex>/
        <scheme>-h<hadamard>-<dtype>-v2/
          weights_int8.safetensors
          scales_fp32.safetensors
          manifest.json

Key properties:
- Full-byte parallel BLAKE2b (256-bit) fingerprint over every target tensor
  (no sparse sampling).
- Automatic isolation by quantization scheme, Hadamard group, source dtype,
  and schema version so BF16 (SM80+) and FP16 (SM75) safely share one root.
- Atomic staging-directory publish via ``os.rename`` so interrupted or
  concurrent writers never expose mismatched weights/scales/manifest triples.
- Strict load-time verification of manifest fields, file sizes, exact key sets,
  scale shapes/dtypes/finiteness/positivity, and full-tensor payload digests.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import errno
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None
try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Iterator
import uuid

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

_LOG = logging.getLogger(__name__)
_SCHEMA_VERSION = 2
_PARALLEL_HASH_THRESHOLD_BYTES = 32 * 1024 * 1024
_DTYPE_TAGS = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
}


@dataclass(frozen=True)
class WeightCacheKey:
    model_id: str
    spec_slug: str
    full_digest: str


def _dtype_tag(dtype: torch.dtype) -> str:
    return _DTYPE_TAGS.get(dtype, str(dtype).removeprefix("torch."))


def build_cache_spec_slug(
    *,
    hadamard_group: int,
    group: int,
    square: bool,
    dtypes: set[torch.dtype],
) -> str:
    scheme = "k32" if square else (f"group{group}" if group else "rowwise")
    dtype_label = _dtype_tag(next(iter(dtypes))) if len(dtypes) == 1 else "mixed"
    return f"{scheme}-h{hadamard_group}-{dtype_label}-v{_SCHEMA_VERSION}"


def expected_scale_shape(
    weight_shape: tuple[int, ...],
    *,
    group: int,
    square: bool,
) -> tuple[int, ...]:
    n, k = int(weight_shape[0]), int(weight_shape[1])
    if square:
        return ((n + 31) // 32, k // 32)
    if group:
        return (n, k // group)
    return (n,)


def _hash_workers() -> int:
    return min(16, max(1, (os.cpu_count() or 4) // 2))


def _digest_tensor_bytes(tensor_cpu: Tensor) -> bytes:
    """BLAKE2b-256 over 100% of a contiguous CPU tensor's raw bytes."""
    arr = (tensor_cpu if tensor_cpu.is_contiguous() else tensor_cpu.contiguous()).view(torch.uint8).numpy()
    return hashlib.blake2b(memoryview(arr), digest_size=32).digest()


def _hash_tensors_parallel(tensors: list[Tensor], total_bytes: int) -> list[bytes]:
    if total_bytes >= _PARALLEL_HASH_THRESHOLD_BYTES and len(tensors) > 1:
        with ThreadPoolExecutor(max_workers=_hash_workers()) as ex:
            return list(ex.map(_digest_tensor_bytes, tensors))
    return [_digest_tensor_bytes(t) for t in tensors]


def _tensor_map_digest(tensors: dict[str, Tensor], ordered_keys: list[str]) -> str:
    prepared = [tensors[k].detach().to("cpu") for k in ordered_keys]
    prepared = [t if t.is_contiguous() else t.contiguous() for t in prepared]
    total_bytes = sum(t.nbytes for t in prepared)
    digests = _hash_tensors_parallel(prepared, total_bytes)
    h = hashlib.blake2b(digest_size=32)
    for key, t, d in zip(ordered_keys, prepared, digests, strict=True):
        h.update(f"{key}:{tuple(t.shape)}:{_dtype_tag(t.dtype)}:".encode())
        h.update(d)
    return h.hexdigest()


def _layer_records(targets: list[tuple[str, nn.Linear]]) -> list[list]:
    return [[p, list(layer.weight.shape), _dtype_tag(layer.weight.dtype)] for p, layer in targets]


def _fsync_file(path: Path) -> None:
    try:
        with path.open("rb") as fh:
            os.fsync(fh.fileno())
    except OSError:
        pass


_INPROC_GUARD = threading.Lock()
_INPROC_LOCKS: dict[str, threading.Lock] = {}


def _inproc_lock(lock_path: Path) -> threading.Lock:
    key = os.path.abspath(str(lock_path))
    with _INPROC_GUARD:
        lock = _INPROC_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _INPROC_LOCKS[key] = lock
        return lock


@contextmanager
def _repair_lock(slot_parent: Path, spec_slug: str) -> Iterator[None]:
    """Serialize corrupt-slot replacement across threads and processes (POSIX + Windows)."""
    lock_path = slot_parent / f".repair-{spec_slug}.lock"
    with _inproc_lock(lock_path), lock_path.open("a+b") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        elif msvcrt is not None:
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"\x00")
                fh.flush()
            deadline = time.monotonic() + 60.0
            while True:
                fh.seek(0)
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.01)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            yield


def compute_weight_fingerprint(
    targets: list[tuple[str, nn.Linear]],
    *,
    hadamard_group: int,
    group: int,
    square: bool,
) -> WeightCacheKey:
    """Compute full-byte parallel BLAKE2b identity and auto-isolated cache slot key."""
    items: list[tuple[str, tuple[int, ...], torch.dtype, Tensor]] = []
    tensors: list[Tensor] = []
    total_bytes = 0
    for path, layer in targets:
        w_cpu = layer.weight.detach().to("cpu")
        w_c = w_cpu if w_cpu.is_contiguous() else w_cpu.contiguous()
        items.append((path, tuple(w_c.shape), w_c.dtype, w_c))
        tensors.append(w_c)
        total_bytes += w_c.nbytes

    digests = _hash_tensors_parallel(tensors, total_bytes)
    mh = hashlib.blake2b(digest_size=32)
    for (path, shape, dtype, _), d in zip(items, digests, strict=True):
        mh.update(f"{path}:{shape}:{_dtype_tag(dtype)}:".encode())
        mh.update(d)
    model_hash = mh.hexdigest()
    model_id = model_hash[:32]
    spec_slug = build_cache_spec_slug(
        hadamard_group=hadamard_group,
        group=group,
        square=square,
        dtypes={dtype for _, _, dtype, _ in items},
    )
    full_digest = hashlib.blake2b(
        f"schema={_SCHEMA_VERSION}|spec={spec_slug}|model={model_hash}".encode(),
        digest_size=32,
    ).hexdigest()
    return WeightCacheKey(model_id=model_id, spec_slug=spec_slug, full_digest=full_digest)


def _slot_dir(cache_dir: str | Path, key: WeightCacheKey) -> Path:
    return Path(cache_dir) / key.model_id / key.spec_slug


def _parse_manifest_layers(raw_layers: object) -> list[tuple[str, tuple[int, ...], str]] | None:
    if not isinstance(raw_layers, list) or not raw_layers:
        return None
    parsed: list[tuple[str, tuple[int, ...], str]] = []
    seen: set[str] = set()
    for entry in raw_layers:
        if not isinstance(entry, list) or len(entry) != 3:
            return None
        path, shape, dtype_tag = entry
        if (
            not isinstance(path, str) or not path or path in seen
            or not isinstance(shape, list) or len(shape) != 2
            or not all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in shape)
            or not isinstance(dtype_tag, str) or not dtype_tag
        ):
            return None
        seen.add(path)
        parsed.append((path, (int(shape[0]), int(shape[1])), dtype_tag))
    return parsed


def load_cached_slot_verified(
    cache_dir: str | Path,
    key: WeightCacheKey,
    *,
    hadamard_group: int,
    group: int,
    square: bool,
    expected_layers: list[list] | None = None,
) -> tuple[list[tuple[str, tuple[int, ...], str]], dict[str, tuple[Tensor, Tensor]]] | None:
    """Strictly validate and load a v2 slot; returns ``(parsed_layers, weights_map)`` or ``None``."""
    slot = _slot_dir(cache_dir, key)
    manifest_p = slot / "manifest.json"
    weights_p = slot / "weights_int8.safetensors"
    scales_p = slot / "scales_fp32.safetensors"
    if not (manifest_p.is_file() and weights_p.is_file() and scales_p.is_file()):
        return None
    try:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _LOG.warning("Ignoring unreadable weight cache manifest at %s: %s", manifest_p, exc)
        return None
    if not isinstance(manifest, dict):
        _LOG.warning(
            "Ignoring non-object weight cache manifest at %s (got %s)",
            manifest_p,
            type(manifest).__name__,
        )
        return None
    parsed_layers = _parse_manifest_layers(manifest.get("layers"))
    if (
        parsed_layers is None
        or manifest.get("schema") != _SCHEMA_VERSION
        or manifest.get("model_id") != key.model_id
        or manifest.get("spec_slug") != key.spec_slug
        or manifest.get("fingerprint") != key.full_digest
        or manifest.get("hadamard_group") != hadamard_group
        or manifest.get("group") != group
        or manifest.get("square") != square
        or (expected_layers is not None and manifest.get("layers") != expected_layers)
    ):
        return None
    try:
        if (
            weights_p.stat().st_size != manifest.get("weights_bytes")
            or scales_p.stat().st_size != manifest.get("scales_bytes")
        ):
            _LOG.warning("Ignoring weight cache with mismatched file size at %s", slot)
            return None
        weights = load_file(str(weights_p), device="cpu")
        scales = load_file(str(scales_p), device="cpu")
    except Exception as exc:
        _LOG.warning("Ignoring corrupt weight cache safetensors at %s: %s", slot, exc)
        return None

    ordered_keys = [p for p, _, _ in parsed_layers]
    expected_keys = set(ordered_keys)
    if set(weights.keys()) != expected_keys or set(scales.keys()) != expected_keys:
        _LOG.warning("Ignoring weight cache with mismatched tensor keys at %s", slot)
        return None

    for path, w_shape, _dtype_label in parsed_layers:
        w = weights[path]
        s = scales[path]
        s_shape = expected_scale_shape(w_shape, group=group, square=square)
        if w.dtype != torch.int8 or tuple(w.shape) != w_shape:
            _LOG.warning("Ignoring weight cache with invalid weight tensor %s at %s", path, slot)
            return None
        if s.dtype != torch.float32 or tuple(s.shape) != s_shape:
            _LOG.warning("Ignoring weight cache with invalid scale tensor %s at %s", path, slot)
            return None
        if not bool(torch.isfinite(s).all()):
            _LOG.warning("Ignoring weight cache with non-finite scale %s at %s", path, slot)
            return None
        if square:
            if not bool((s >= 0).all()):
                _LOG.warning("Ignoring weight cache with negative scale %s at %s", path, slot)
                return None
        elif not bool((s > 0).all()):
            _LOG.warning("Ignoring weight cache with non-positive scale %s at %s", path, slot)
            return None

    if _tensor_map_digest(scales, ordered_keys) != manifest.get("scales_digest"):
        _LOG.warning("Ignoring weight cache with scale digest mismatch at %s", slot)
        return None
    if _tensor_map_digest(weights, ordered_keys) != manifest.get("weights_digest"):
        _LOG.warning("Ignoring weight cache with weight digest mismatch at %s", slot)
        return None

    return parsed_layers, {p: (weights[p].contiguous(), scales[p].contiguous()) for p in ordered_keys}


def load_cached_weights(
    cache_dir: str | Path,
    targets: list[tuple[str, nn.Linear]],
    key: WeightCacheKey,
    *,
    hadamard_group: int,
    group: int,
    square: bool,
) -> dict[str, tuple[Tensor, Tensor]] | None:
    """Return ``{path: (w_int8_cpu, scale_fp32_cpu)}`` on strict v2 match, else ``None``."""
    loaded = load_cached_slot_verified(
        cache_dir,
        key,
        hadamard_group=hadamard_group,
        group=group,
        square=square,
        expected_layers=_layer_records(targets),
    )
    return None if loaded is None else loaded[1]


def save_cached_weights(
    cache_dir: str | Path,
    targets: list[tuple[str, nn.Linear]],
    packed: dict[str, tuple[Tensor, Tensor]],
    key: WeightCacheKey,
    *,
    hadamard_group: int,
    group: int,
    square: bool,
) -> Path:
    """Atomically publish a complete v2 cache slot via staging directory rename."""
    slot = _slot_dir(cache_dir, key)
    slot_parent = slot.parent
    slot_parent.mkdir(parents=True, exist_ok=True)
    staging = slot_parent / f".staging-{key.spec_slug}-{os.getpid()}-{uuid.uuid4().hex[:12]}"
    ordered_keys = [p for p, _ in targets]
    layer_records = _layer_records(targets)

    try:
        staging.mkdir(parents=False, exist_ok=False)
        w_dict = {p: packed[p][0].detach().to("cpu").contiguous() for p in ordered_keys}
        s_dict = {p: packed[p][1].detach().to("cpu").contiguous() for p in ordered_keys}
        w_p = staging / "weights_int8.safetensors"
        s_p = staging / "scales_fp32.safetensors"
        save_file(w_dict, str(w_p))
        save_file(s_dict, str(s_p))
        _fsync_file(w_p)
        _fsync_file(s_p)
        weights_digest = _tensor_map_digest(w_dict, ordered_keys)
        scales_digest = _tensor_map_digest(s_dict, ordered_keys)
        manifest = {
            "schema": _SCHEMA_VERSION,
            "model_id": key.model_id,
            "spec_slug": key.spec_slug,
            "fingerprint": key.full_digest,
            "hadamard_group": hadamard_group,
            "group": group,
            "square": square,
            "weights_bytes": w_p.stat().st_size,
            "scales_bytes": s_p.stat().st_size,
            "weights_digest": weights_digest,
            "scales_digest": scales_digest,
            "layers": layer_records,
        }
        m_p = staging / "manifest.json"
        with m_p.open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())

        try:
            os.rename(staging, slot)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) and not slot.exists():
                raise
            existing = load_cached_weights(
                cache_dir,
                targets,
                key,
                hadamard_group=hadamard_group,
                group=group,
                square=square,
            )
            if existing is not None:
                return slot
            with _repair_lock(slot_parent, key.spec_slug):
                if slot.exists() and load_cached_weights(
                    cache_dir,
                    targets,
                    key,
                    hadamard_group=hadamard_group,
                    group=group,
                    square=square,
                ) is not None:
                    return slot
                corrupt = slot_parent / f".corrupt-{key.spec_slug}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
                try:
                    if slot.exists():
                        os.rename(slot, corrupt)
                except FileNotFoundError:
                    pass
                try:
                    os.rename(staging, slot)
                except OSError as exc2:
                    if exc2.errno in (errno.EEXIST, errno.ENOTEMPTY) and slot.exists():
                        return slot
                    raise
                finally:
                    if corrupt.exists():
                        shutil.rmtree(corrupt, ignore_errors=True)
        return slot
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
