"""Zero-full-float-load fast startup from verified Composable INT8 v2 weight caches.

On the first run (or whenever source files change), the normal full-float load
packs weights into ``<cache_dir>/<model_id>/<spec_slug>/`` and atomically
publishes a lightweight source-index pointer under::

    <cache_dir>/_source_index/<source_id>__<spec_slug>.json

On subsequent runs, ``prepare_fast_load_plan`` checks each source
``.safetensors`` shard's stat tuple ``(size, mtime_ns, ctime_ns, ino)`` plus
its JSON header BLAKE2b digest (< 2 ms, 0 weight bytes read), then strictly
validates and loads the v2 INT8 cache slot directly. Supported DiT loaders
instantiate the model skeleton on ``meta``, load only the ~5% non-cached
tensors (embeddings, norms, modulations, head, biases), mark skipped frozen
Linears meta-safe, and hand the verified INT8 cache straight to
``apply_composable_int8_to_model`` without ever materializing full BF16/FP16
frozen weights in CPU RAM. Any mismatch transparently falls back to full load.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import struct
import uuid

import torch
from safetensors import safe_open
from torch import Tensor, nn

from library.models.component_loader_utils import resolve_weight_files_in_dir
from library.runtime.convrot.free_base import free_linear_weight_storage
from ._weight_cache import (
    _SCHEMA_VERSION,
    WeightCacheKey,
    _dtype_tag,
    build_cache_spec_slug,
    load_cached_slot_verified,
)

_LOG = logging.getLogger(__name__)
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
_SOURCE_INDEX_DIR = "_source_index"


@dataclass(frozen=True)
class SourceFilesFingerprint:
    source_id: str
    records: list[list]
    shards: tuple[Path, ...]


@dataclass
class FastLoadPlan:
    key: WeightCacheKey
    hadamard_group: int
    group: int
    square: bool
    weight_dtype: torch.dtype
    layer_specs: dict[str, tuple[tuple[int, ...], str]]
    skip_weight_keys: frozenset[str]
    cached_weights: dict[str, tuple[Tensor, Tensor]]
    source_path: str
    shards: tuple[Path, ...]


def _resolve_safetensors_shards(source_path: str | Path, *, component: str = "transformer") -> list[Path] | None:
    target = Path(source_path).expanduser()
    if target.is_file():
        return [target.resolve()] if target.suffix.lower() == ".safetensors" else None
    if target.is_dir():
        try:
            files = resolve_weight_files_in_dir(target, component=component)
        except (OSError, ValueError, FileNotFoundError):
            return None
        if not files or any(f.suffix.lower() != ".safetensors" for f in files):
            return None
        return [f.resolve() for f in files]
    return None


def _safetensors_header_digest(path: Path) -> str | None:
    try:
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                return None
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                return None
            header_bytes = fh.read(header_len)
            if len(header_bytes) != header_len:
                return None
    except OSError:
        return None
    return hashlib.blake2b(header_bytes, digest_size=32).hexdigest()


def compute_source_files_fingerprint(
    source_path: str | Path,
    *,
    component: str = "transformer",
) -> SourceFilesFingerprint | None:
    """Compute a fast stat + safetensors-header fingerprint without reading weight payloads."""
    shards = _resolve_safetensors_shards(source_path, component=component)
    if not shards:
        return None
    root = Path(source_path).expanduser().resolve()
    base_dir = root if root.is_dir() else root.parent
    records: list[list] = []
    for shard in shards:
        try:
            st = shard.stat()
        except OSError:
            return None
        hdr = _safetensors_header_digest(shard)
        if hdr is None:
            return None
        try:
            rel = str(shard.relative_to(base_dir))
        except ValueError:
            rel = shard.name
        records.append([rel, int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_ino), hdr])

    if root.is_dir():
        for cfg_candidate in (root / component / "config.json", root / "config.json"):
            if cfg_candidate.is_file():
                try:
                    st = cfg_candidate.stat()
                    cfg_digest = hashlib.blake2b(cfg_candidate.read_bytes(), digest_size=32).hexdigest()
                    rel = str(cfg_candidate.relative_to(base_dir))
                except OSError:
                    return None
                records.append([rel, int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_ino), cfg_digest])
                break

    canonical = json.dumps(records, separators=(",", ":"), sort_keys=False).encode("utf-8")
    source_id = hashlib.blake2b(canonical, digest_size=32).hexdigest()[:32]
    return SourceFilesFingerprint(source_id=source_id, records=records, shards=tuple(shards))


def _index_path(cache_dir: str | Path, source_id: str, spec_slug: str) -> Path:
    return Path(cache_dir) / _SOURCE_INDEX_DIR / f"{source_id}__{spec_slug}.json"


def save_source_index(
    cache_dir: str | Path,
    source_path: str | Path,
    key: WeightCacheKey,
    *,
    hadamard_group: int,
    group: int,
    square: bool,
    component: str = "transformer",
) -> Path | None:
    """Atomically publish a source-index pointer from safetensors source files to a v2 cache slot."""
    fp = compute_source_files_fingerprint(source_path, component=component)
    if fp is None:
        return None
    target = _index_path(cache_dir, fp.source_id, key.spec_slug)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": _SCHEMA_VERSION,
        "source_id": fp.source_id,
        "spec_slug": key.spec_slug,
        "model_id": key.model_id,
        "full_digest": key.full_digest,
        "hadamard_group": hadamard_group,
        "group": group,
        "square": square,
        "source_records": fp.records,
    }
    tmp = target.parent / f".tmp-{fp.source_id}-{os.getpid()}-{uuid.uuid4().hex[:8]}.json"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        return target
    except OSError as exc:
        _LOG.warning("Failed to write composable_int8 source index at %s: %s", target, exc)
        return None
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def prepare_fast_load_plan(
    cache_dir: str | Path,
    source_path: str | Path,
    *,
    weight_dtype: torch.dtype,
    hadamard_group: int,
    group: int,
    square: bool,
    component: str = "transformer",
) -> FastLoadPlan | None:
    """Return a strictly verified ``FastLoadPlan`` on warm cache hit, else ``None``."""
    fp = compute_source_files_fingerprint(source_path, component=component)
    if fp is None:
        return None
    spec_slug = build_cache_spec_slug(
        hadamard_group=hadamard_group,
        group=group,
        square=square,
        dtypes={weight_dtype},
    )
    idx_p = _index_path(cache_dir, fp.source_id, spec_slug)
    if not idx_p.is_file():
        return None
    try:
        idx = json.loads(idx_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(idx, dict):
        return None
    model_id = idx.get("model_id")
    full_digest = idx.get("full_digest")
    if (
        idx.get("schema") != _SCHEMA_VERSION
        or idx.get("source_id") != fp.source_id
        or idx.get("spec_slug") != spec_slug
        or idx.get("hadamard_group") != hadamard_group
        or idx.get("group") != group
        or idx.get("square") != square
        or idx.get("source_records") != fp.records
        or not isinstance(model_id, str) or not model_id
        or not isinstance(full_digest, str) or not full_digest
    ):
        return None

    key = WeightCacheKey(model_id=model_id, spec_slug=spec_slug, full_digest=full_digest)
    verified = load_cached_slot_verified(
        cache_dir,
        key,
        hadamard_group=hadamard_group,
        group=group,
        square=square,
    )
    if verified is None:
        return None
    parsed_layers, cached_weights = verified
    expected_dtype_tag = _dtype_tag(weight_dtype)
    layer_specs: dict[str, tuple[tuple[int, ...], str]] = {}
    for path, shape, dtype_tag in parsed_layers:
        if dtype_tag != expected_dtype_tag:
            return None
        layer_specs[path] = (shape, dtype_tag)
    skip_weight_keys = frozenset(f"{p}.weight" for p in layer_specs)
    return FastLoadPlan(
        key=key,
        hadamard_group=hadamard_group,
        group=group,
        square=square,
        weight_dtype=weight_dtype,
        layer_specs=layer_specs,
        skip_weight_keys=skip_weight_keys,
        cached_weights=cached_weights,
        source_path=str(source_path),
        shards=fp.shards,
    )


def load_non_cached_state_dict(
    plan: FastLoadPlan,
    *,
    prefixes: tuple[str, ...] = ("model.diffusion_model.", "transformer.", "net."),
) -> dict[str, Tensor] | None:
    """Load only non-cached tensors from safetensors shards, verifying skipped shapes from headers."""
    state_dict: dict[str, Tensor] = {}
    seen_skipped: set[str] = set()
    for shard in plan.shards:
        try:
            with safe_open(str(shard), framework="pt", device="cpu") as fh:
                for raw_key in fh.keys():
                    clean_key = raw_key
                    for prefix in prefixes:
                        if clean_key.startswith(prefix):
                            clean_key = clean_key[len(prefix):]
                            break
                    if clean_key in plan.skip_weight_keys:
                        layer_path = clean_key.removesuffix(".weight")
                        expected_shape = plan.layer_specs[layer_path][0]
                        actual_shape = tuple(int(d) for d in fh.get_slice(raw_key).get_shape())
                        if actual_shape != expected_shape:
                            _LOG.warning(
                                "Fast-load shape mismatch for %s: expected %s, got %s; falling back",
                                clean_key, expected_shape, actual_shape,
                            )
                            return None
                        seen_skipped.add(clean_key)
                        continue
                    if clean_key in state_dict:
                        return None
                    state_dict[clean_key] = fh.get_tensor(raw_key)
        except Exception as exc:
            _LOG.warning("Fast-load shard read failed on %s: %s; falling back", shard, exc)
            return None

    if seen_skipped != plan.skip_weight_keys:
        _LOG.warning(
            "Fast-load skipped key count mismatch (%d/%d); falling back to full load",
            len(seen_skipped), len(plan.skip_weight_keys),
        )
        return None
    return state_dict


def mark_fast_loaded_linears(model: nn.Module, plan: FastLoadPlan) -> None:
    """Keep skipped frozen Linears on meta with meta-safe ``_apply`` and attach the plan."""
    for layer_path, (expected_shape, _dtype_tag_val) in plan.layer_specs.items():
        layer = model.get_submodule(layer_path)
        if not isinstance(layer, nn.Linear):
            raise ValueError(f"Fast-load expected nn.Linear at {layer_path}, got {type(layer).__name__}")
        if not layer.weight.is_meta or tuple(layer.weight.shape) != expected_shape:
            raise ValueError(
                f"Fast-load expected meta weight {expected_shape} at {layer_path}, "
                f"got device={layer.weight.device}, shape={tuple(layer.weight.shape)}"
            )
        layer.weight = nn.Parameter(
            torch.empty(expected_shape, dtype=plan.weight_dtype, device="meta"),
            requires_grad=False,
        )
        free_linear_weight_storage(layer)
    model._ci8_fast_load_plan = plan
