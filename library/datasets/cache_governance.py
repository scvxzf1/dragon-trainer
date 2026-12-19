"""Torch-free five-family cache sidecar governance: audit, drift detection, and safe cleanup."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
from typing import Any
import zipfile

from library.models.family_registry import normalize_registered_family
from library.models.moss_image.cache_policy import MOSS_CACHE_QUANTIZATIONS

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".avif"})
CLEANABLE_STATUSES = frozenset({"schema_drifted", "foreign_family", "orphan_no_image"})
ALL_STATUSES = ("valid_active", "schema_drifted", "foreign_family", "orphan_no_image")
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024

_LATENT_PATTERN = re.compile(
    r"^(?P<stem>.+?)_(?P<w>\d+)x(?P<h>\d+)_(?P<tag>anima|z_image|qwen_image_2_1|moss_image)\.npz$"
)
_TEXT_PATTERNS: tuple[tuple[re.Pattern[str], str, tuple[str, ...], str | None], ...] = (
    (re.compile(r"^(?P<stem>.+)_anima_te\.safetensors$"), "anima", ("anima",), None),
    (re.compile(r"^(?P<stem>.+)_krea2_te\.safetensors$"), "krea2_raw", ("krea2_raw",), None),
    (re.compile(r"^(?P<stem>.+)_z_image_te\.safetensors$"), "z_image", ("z_image",), None),
    (re.compile(r"^(?P<stem>.+)_qwen_image_2_1_te\.safetensors$"), "qwen_image_2_1", ("qwen_image_2_1",), None),
    (re.compile(r"^(?P<stem>.+)_moss_image_te_(?P<quant>nf4|bf16|auto|w4a8)\.safetensors$"), "moss_image", ("moss_image",), None),
)
_PE_PATTERN = re.compile(r"^(?P<stem>.+)_anima_pe(?:_[a-zA-Z0-9_-]+)?\.safetensors$")
_UNCOND_TE_FILENAME = "_anima_uncond_te.safetensors"


def classify_sidecar_filename(name: str) -> dict[str, Any] | None:
    """Classify a known preprocess cache sidecar filename; return None for non-cache files."""
    if name == _UNCOND_TE_FILENAME:
        return {
            "kind": "te",
            "primary_family": "anima",
            "owner_families": ("anima",),
            "stem": None,
            "is_global": True,
            "resolution": None,
            "moss_quant": None,
        }

    latent_match = _LATENT_PATTERN.match(name)
    if latent_match:
        tag = latent_match.group("tag")
        owners = ("anima", "krea2_raw") if tag == "anima" else (tag,)
        return {
            "kind": "latents",
            "primary_family": tag,
            "owner_families": owners,
            "stem": latent_match.group("stem"),
            "is_global": False,
            "resolution": (int(latent_match.group("w")), int(latent_match.group("h"))),
            "moss_quant": None,
        }

    for pattern, family, owners, _ in _TEXT_PATTERNS:
        match = pattern.match(name)
        if match:
            moss_quant = match.groupdict().get("quant")
            return {
                "kind": "te",
                "primary_family": family,
                "owner_families": owners,
                "stem": match.group("stem"),
                "is_global": False,
                "resolution": None,
                "moss_quant": moss_quant,
            }

    pe_match = _PE_PATTERN.match(name)
    if pe_match:
        return {
            "kind": "pe",
            "primary_family": "anima",
            "owner_families": ("anima",),
            "stem": pe_match.group("stem"),
            "is_global": False,
            "resolution": None,
            "moss_quant": None,
        }
    return None


def _read_safetensors_metadata(path: Path) -> tuple[dict[str, str] | None, str | None]:
    try:
        file_size = path.stat().st_size
        if file_size < 8:
            return None, "corrupt_safetensors_header"
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                return None, "corrupt_safetensors_header"
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
                return None, "corrupt_safetensors_header"
            raw_header = fh.read(header_len)
        parsed = json.loads(raw_header.decode("utf-8"))
        if not isinstance(parsed, dict):
            return None, "corrupt_safetensors_header"
        metadata = parsed.get("__metadata__") or {}
        if not isinstance(metadata, dict):
            return None, "corrupt_safetensors_header"
        return {str(k): str(v) for k, v in metadata.items()}, None
    except Exception:
        return None, "corrupt_safetensors_header"


def _check_npz_readable(path: Path) -> str | None:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            if not any(name.endswith(".npy") for name in names):
                return "corrupt_npz_header"
        return None
    except Exception:
        return "corrupt_npz_header"


def _collect_image_stems(image_dir: Path) -> tuple[set[str], set[str]]:
    rel_stems: set[str] = set()
    base_stems: set[str] = set()
    root_resolved = image_dir.resolve()
    for current_dir, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        cur_path = Path(current_dir)
        dirnames[:] = sorted(d for d in dirnames if not (cur_path / d).is_symlink())
        rel_parent = cur_path.relative_to(root_resolved)
        for fname in filenames:
            fpath = cur_path / fname
            if fpath.is_symlink():
                continue
            if fpath.suffix.lower() in IMAGE_EXTENSIONS:
                stem = fpath.stem
                base_stems.add(stem)
                rel = (rel_parent / stem).as_posix() if rel_parent != Path(".") else stem
                rel_stems.add(rel)
    return rel_stems, base_stems


def _evaluate_sidecar(
    *,
    path: Path,
    rel_posix: str,
    rel_parent: Path,
    info: dict[str, Any],
    active_family: str,
    image_stems: tuple[set[str], set[str]] | None,
    same_image_root: bool,
    moss_te_quantization: str,
    moss_max_token_length: int | None,
    expected_resolutions: set[tuple[int, int]] | None,
) -> tuple[str, str]:
    if active_family not in info["owner_families"]:
        return "foreign_family", f"belongs_to_{info['primary_family']}"

    if image_stems is not None and not info["is_global"] and info["stem"] is not None:
        rel_stems, base_stems = image_stems
        stem = info["stem"]
        rel_stem = (rel_parent / stem).as_posix() if rel_parent != Path(".") else stem
        matched = rel_stem in rel_stems or (
            not same_image_root and rel_parent == Path(".") and stem in base_stems
        )
        if not matched:
            return "orphan_no_image", "missing_source_image"

    if info["kind"] == "latents":
        npz_err = _check_npz_readable(path)
        if npz_err is not None:
            return "schema_drifted", npz_err
        if expected_resolutions is not None and info["resolution"] not in expected_resolutions:
            w, h = info["resolution"]
            return "schema_drifted", f"unexpected_resolution_{w}x{h}"
        return "valid_active", "ok"

    meta, meta_err = _read_safetensors_metadata(path)
    if meta_err is not None:
        return "schema_drifted", meta_err

    if active_family == "moss_image" and info["kind"] == "te":
        if info["moss_quant"] != moss_te_quantization:
            return "schema_drifted", f"moss_quant_mismatch_{info['moss_quant']}_expected_{moss_te_quantization}"
        meta_quant = (meta or {}).get("quantization")
        if meta_quant is not None and meta_quant != moss_te_quantization:
            return "schema_drifted", f"moss_metadata_quant_mismatch_{meta_quant}"
        if moss_max_token_length is not None:
            raw_cap = (meta or {}).get("max_text_tokens") or (meta or {}).get("max_token_length")
            if raw_cap != str(int(moss_max_token_length)):
                return "schema_drifted", f"moss_max_token_length_drift_{raw_cap or 'missing'}"
    return "valid_active", "ok"


def _scan_records(
    cache_root: Path,
    *,
    active_family: str,
    image_dir: str | Path | None,
    moss_te_quantization: str,
    moss_max_token_length: int | None,
    expected_resolutions: set[tuple[int, int]] | None,
) -> list[dict[str, Any]]:
    canonical_family = normalize_registered_family(
        active_family, source="cache_governance model_family", allow_aliases=True
    )
    if moss_te_quantization not in MOSS_CACHE_QUANTIZATIONS:
        raise ValueError(f"moss_te_quantization must be 'nf4', 'bf16', 'auto', or 'w4a8'; got {moss_te_quantization!r}")
    if moss_max_token_length is not None and (
        isinstance(moss_max_token_length, bool) or int(moss_max_token_length) <= 0
    ):
        raise ValueError(f"moss_max_token_length must be a positive integer; got {moss_max_token_length!r}")

    cache_resolved = cache_root.resolve()
    image_stems: tuple[set[str], set[str]] | None = None
    same_image_root = False
    if image_dir is not None:
        img_path = Path(image_dir)
        if not img_path.is_dir():
            raise ValueError(f"image_dir does not exist or is not a directory: {image_dir}")
        image_resolved = img_path.resolve()
        same_image_root = cache_resolved == image_resolved
        image_stems = _collect_image_stems(image_resolved)

    records: list[dict[str, Any]] = []
    for current_dir, dirnames, filenames in os.walk(cache_resolved, followlinks=False):
        cur_path = Path(current_dir)
        dirnames[:] = sorted(d for d in dirnames if not (cur_path / d).is_symlink())
        rel_parent = cur_path.relative_to(cache_resolved)
        for fname in sorted(filenames):
            fpath = cur_path / fname
            if fpath.is_symlink():
                continue
            info = classify_sidecar_filename(fname)
            if info is None:
                continue
            st = fpath.stat()
            rel_posix = fpath.relative_to(cache_resolved).as_posix()
            status, reason = _evaluate_sidecar(
                path=fpath,
                rel_posix=rel_posix,
                rel_parent=rel_parent,
                info=info,
                active_family=canonical_family,
                image_stems=image_stems,
                same_image_root=same_image_root,
                moss_te_quantization=moss_te_quantization,
                moss_max_token_length=moss_max_token_length,
                expected_resolutions=expected_resolutions,
            )
            records.append(
                {
                    "path": rel_posix,
                    "status": status,
                    "reason": reason,
                    "family": info["primary_family"],
                    "kind": info["kind"],
                    "size_bytes": int(st.st_size),
                    "mtime_ns": int(st.st_mtime_ns),
                }
            )
    records.sort(key=lambda item: item["path"])
    return records


def audit_cache_directory(
    cache_dir: str | Path,
    *,
    active_family: str,
    image_dir: str | Path | None = None,
    moss_te_quantization: str = "nf4",
    moss_max_token_length: int | None = None,
    expected_resolutions: set[tuple[int, int]] | None = None,
    max_items: int = 500,
) -> dict[str, Any]:
    """Audit all recognized five-family cache sidecars under ``cache_dir``."""
    root = Path(cache_dir)
    if not root.is_dir():
        raise ValueError(f"cache_dir does not exist or is not a directory: {cache_dir}")
    canonical_family = normalize_registered_family(
        active_family, source="cache_governance model_family", allow_aliases=True
    )
    records = _scan_records(
        root,
        active_family=canonical_family,
        image_dir=image_dir,
        moss_te_quantization=moss_te_quantization,
        moss_max_token_length=moss_max_token_length,
        expected_resolutions=expected_resolutions,
    )

    by_status = {status: {"count": 0, "bytes": 0} for status in ALL_STATUSES}
    by_family: dict[str, dict[str, int]] = {}
    reclaimable_count = 0
    reclaimable_bytes = 0
    total_bytes = 0

    for rec in records:
        size = rec["size_bytes"]
        total_bytes += size
        status_bucket = by_status[rec["status"]]
        status_bucket["count"] += 1
        status_bucket["bytes"] += size
        fam_bucket = by_family.setdefault(rec["family"], {"count": 0, "bytes": 0})
        fam_bucket["count"] += 1
        fam_bucket["bytes"] += size
        if rec["status"] in CLEANABLE_STATUSES:
            reclaimable_count += 1
            reclaimable_bytes += size

    truncated = len(records) > max_items
    public_items = [
        {k: v for k, v in rec.items() if k != "mtime_ns"}
        for rec in records[:max_items]
    ]
    return {
        "cache_dir": str(root.resolve()),
        "image_dir": str(Path(image_dir).resolve()) if image_dir is not None else None,
        "active_family": canonical_family,
        "total_cache_files": len(records),
        "total_cache_bytes": total_bytes,
        "reclaimable_count": reclaimable_count,
        "reclaimable_bytes": reclaimable_bytes,
        "by_status": by_status,
        "by_family": by_family,
        "items": public_items,
        "truncated": truncated,
    }


def _normalize_categories(categories: list[str] | tuple[str, ...] | set[str]) -> tuple[str, ...]:
    if not isinstance(categories, (list, tuple, set)) or not categories:
        raise ValueError("categories must be a non-empty collection")
    normalized: list[str] = []
    for raw in categories:
        cat = str(raw or "").strip()
        if cat not in CLEANABLE_STATUSES:
            raise ValueError(
                f"invalid cleanup category {cat!r}; allowed: {sorted(CLEANABLE_STATUSES)}"
            )
        if cat not in normalized:
            normalized.append(cat)
    return tuple(sorted(normalized))


def build_cache_cleanup_plan(
    cache_dir: str | Path,
    *,
    active_family: str,
    categories: list[str] | tuple[str, ...] | set[str],
    image_dir: str | Path | None = None,
    moss_te_quantization: str = "nf4",
    moss_max_token_length: int | None = None,
    expected_resolutions: set[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Build a deterministic dry-run cleanup plan for non-active cache sidecars only."""
    root = Path(cache_dir)
    if not root.is_dir():
        raise ValueError(f"cache_dir does not exist or is not a directory: {cache_dir}")
    canonical_family = normalize_registered_family(
        active_family, source="cache_governance model_family", allow_aliases=True
    )
    selected_categories = _normalize_categories(categories)
    records = _scan_records(
        root,
        active_family=canonical_family,
        image_dir=image_dir,
        moss_te_quantization=moss_te_quantization,
        moss_max_token_length=moss_max_token_length,
        expected_resolutions=expected_resolutions,
    )
    selected = [rec for rec in records if rec["status"] in selected_categories]

    digest = sha256()
    digest.update(f"{root.resolve()}|{canonical_family}|{','.join(selected_categories)}\n".encode("utf-8"))
    for rec in selected:
        digest.update(f"{rec['path']}|{rec['size_bytes']}|{rec['mtime_ns']}\n".encode("utf-8"))
    plan_revision = f"cache-v1:{digest.hexdigest()}"

    return {
        "cache_dir": str(root.resolve()),
        "active_family": canonical_family,
        "categories": list(selected_categories),
        "plan_revision": plan_revision,
        "delete_count": len(selected),
        "reclaimable_bytes": sum(rec["size_bytes"] for rec in selected),
        "expected_items": [rec["path"] for rec in selected],
        "items": [{k: v for k, v in rec.items() if k != "mtime_ns"} for rec in selected],
    }


def apply_cache_cleanup_plan(
    cache_dir: str | Path,
    *,
    active_family: str,
    categories: list[str] | tuple[str, ...] | set[str],
    plan_revision: str,
    expected_items: list[str] | tuple[str, ...],
    confirmed: bool,
    image_dir: str | Path | None = None,
    moss_te_quantization: str = "nf4",
    moss_max_token_length: int | None = None,
    expected_resolutions: set[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Execute a verified cache cleanup plan after strict revision and path checks."""
    if confirmed is not True:
        raise ValueError("cleanup requires confirmed=True")
    if not isinstance(plan_revision, str) or not plan_revision.startswith("cache-v1:"):
        raise ValueError("invalid or missing plan_revision")
    if not isinstance(expected_items, (list, tuple)):
        raise ValueError("expected_items must be a list of relative paths")

    fresh = build_cache_cleanup_plan(
        cache_dir,
        active_family=active_family,
        categories=categories,
        image_dir=image_dir,
        moss_te_quantization=moss_te_quantization,
        moss_max_token_length=moss_max_token_length,
        expected_resolutions=expected_resolutions,
    )
    if fresh["plan_revision"] != plan_revision or fresh["expected_items"] != sorted(expected_items):
        raise ValueError("plan_revision mismatch: directory contents changed since preview")

    root_resolved = Path(cache_dir).resolve()
    deleted_paths: list[str] = []
    freed_bytes = 0
    for item in fresh["items"]:
        target = root_resolved / item["path"]
        if target.is_symlink():
            raise ValueError(f"refusing symlink target: {item['path']}")
        resolved_target = target.resolve()
        if not resolved_target.is_relative_to(root_resolved):
            raise ValueError(f"path escapes cache root: {item['path']}")
        if classify_sidecar_filename(target.name) is None:
            raise ValueError(f"refusing non-cache file: {item['path']}")
        size_bytes = int(item["size_bytes"])
        resolved_target.unlink()
        deleted_paths.append(item["path"])
        freed_bytes += size_bytes

    return {
        "plan_revision": plan_revision,
        "deleted_count": len(deleted_paths),
        "freed_bytes": freed_bytes,
        "deleted_paths": deleted_paths,
    }
