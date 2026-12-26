"""Pool path layout, manifest IO, and atomic publish."""

from __future__ import annotations

import json
import errno
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any


def default_pool_root() -> Path:
    """Return shared pool root next to WebUI runs root.

    ``resolve_output_root()`` defaults to ``output/runs``; the pool lives at
    ``output/cache_pool`` (sibling of runs), matching the design spec.
    """
    try:
        from web.services.settings_service import resolve_output_root

        runs_root = Path(resolve_output_root())
        # output/runs -> output/cache_pool; absolute custom roots -> <parent>/cache_pool
        return runs_root.parent / "cache_pool"
    except Exception:
        from library.env import project_root

        return project_root() / "output" / "cache_pool"


def pool_entry_dir(pool_root: Path, fingerprint: str) -> Path:
    safe = "".join(c for c in str(fingerprint) if c.isalnum())[:64]
    if not safe:
        raise ValueError("fingerprint must contain alnum characters")
    return Path(pool_root) / safe


def write_manifest(entry_dir: Path, manifest: dict[str, Any]) -> None:
    entry_dir = Path(entry_dir)
    entry_dir.mkdir(parents=True, exist_ok=True)
    path = entry_dir / "manifest.json"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=entry_dir,
            prefix=".manifest.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(json.dumps(manifest, ensure_ascii=False, indent=2))
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
    except BaseException as error:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
            except BaseException as cleanup_error:
                error.add_note(f"Failed to clean temporary manifest {tmp_path}: {cleanup_error}")
        raise


def read_manifest(entry_dir: Path) -> dict[str, Any] | None:
    path = Path(entry_dir) / "manifest.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def publish_pool_entry(
    pool_root: Path,
    fingerprint: str,
    *,
    staging_dir: Path,
    manifest: dict[str, Any],
) -> Path:
    """Atomically publish ``staging_dir`` as ``pool_root/<fp>``.

    If the final entry already has a manifest, return it and leave staging alone
    (caller may clean staging).
    """
    pool_root = Path(pool_root)
    staging_dir = Path(staging_dir)
    pool_root.mkdir(parents=True, exist_ok=True)
    final = pool_entry_dir(pool_root, fingerprint)
    if final.exists() and read_manifest(final) is not None:
        return final

    write_manifest(staging_dir, manifest)
    parent = final.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp_name = parent / f".tmp-{final.name}-{os.getpid()}-{uuid.uuid4().hex}"
    moved_to_tmp = False
    try:
        # Path.rename deliberately refuses cross-device moves.  shutil.move
        # would copy the directory first, exposing a partially published entry.
        staging_dir.rename(tmp_name)
        moved_to_tmp = True
        tmp_name.rename(final)
    except BaseException as error:
        try:
            if moved_to_tmp and tmp_name.exists():
                shutil.rmtree(tmp_name)
        except BaseException as cleanup_error:
            error.add_note(f"Failed to clean temporary pool entry {tmp_name}: {cleanup_error}")
        if (
            isinstance(error, FileExistsError)
            or isinstance(error, OSError) and error.errno in (errno.EEXIST, errno.ENOTEMPTY)
        ):
            try:
                existing_manifest = read_manifest(final)
            except BaseException as manifest_error:
                error.add_note(f"Failed to validate existing pool entry {final}: {manifest_error}")
            else:
                if existing_manifest is not None:
                    return final
        raise
    return final
