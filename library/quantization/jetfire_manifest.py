"""Read v1 Jetfire launch data emitted by `jetfire-codegen --emit-manifest FILE.json`.

Each kernel carries its own architecture and SHA-256 because a build may mix
targets or separately generated wrappers. No CUDA, compiler or torch required.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

_REQUIRED = {
    "symbol",
    "arch",
    "source_hash",
    "smem_bytes",
    "threads",
    "regs",
    "cta_per_sm",
    "ptxas_opt",
}
# Dynamic staging sizes in KiB for the buildable Jetfire tiles, before driver reserve.
_SMEM_KIB = {"sm_75": (12, 16, 18, 24, 32), "sm_86": (24, 32, 36, 48)}
# These fixed JF_TAIL_ENTRY launch contracts must also hold on hosts without
# the CUDA headers. The integration test checks them against the compiled TU.
_TAIL_KIB = {
    "jf_sm86_s12_g8": 48,
    "jf_sm86_s12_g16": 48,
    "jf_sm86_s12_2stage": 32,
    "jf_sm86_bm64_n128": 36,
    "jf_sm86_bm64_n128_2stage": 24,
    "jf_sm86_lora_tail_bn64": 36,
    "jf_sm86_lora_2stage": 32,
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _check_launch(row: dict) -> None:
    symbol, arch = row["symbol"], row["arch"]
    sm86 = arch == "sm_86"
    for field in ("smem_bytes", "threads", "regs", "cta_per_sm", "ptxas_opt"):
        if type(row[field]) is not int:
            raise ValueError(f"{symbol}: {field} must be an integer")
    smem, threads, regs = row["smem_bytes"], row["threads"], row["regs"]
    if smem % 1024 or smem // 1024 not in _SMEM_KIB[arch]:
        raise ValueError(f"{symbol}: invalid {arch} smem_bytes={smem}")
    if symbol in _TAIL_KIB and smem != _TAIL_KIB[symbol] * 1024:
        raise ValueError(f"{symbol}: mismatched smem_bytes={smem}")
    if threads not in ((256,) if sm86 else (128, 256)):
        raise ValueError(f"{symbol}: invalid {arch} threads={threads}")
    if not 1 <= regs <= (128 if sm86 else 255):
        raise ValueError(f"{symbol}: invalid {arch} regs={regs}")
    if row["ptxas_opt"] not in (1, 3):
        raise ValueError(f"{symbol}: invalid ptxas_opt")

    # A warp allocates registers in units of 256. SM86 reserves 1 KiB per CTA.
    # Static SMEM is not part of the launch ABI and can only lower this bound.
    registers = threads * ((regs + 7) // 8 * 8)
    max_ctas = min(
        (1536 if sm86 else 1024) // threads,
        65536 // registers,
        102400 // (smem + 1024) if sm86 else 65536 // smem,
    )
    min_ctas = 2 if sm86 else 1
    if symbol == "jf_sm86_bm64_n128_2stage":
        min_ctas = 3
    if not min_ctas <= row["cta_per_sm"] <= max_ctas:
        raise ValueError(f"{symbol}: invalid {arch} cta_per_sm={row['cta_per_sm']}")


def _index(manifest, *, expected_source_hash=None, arch=None) -> dict[str, dict]:
    version = manifest.get("schema_version") if isinstance(manifest, dict) else None
    if type(version) is not int or version != 1:
        raise ValueError("expected Jetfire schema_version 1")
    if extra := manifest.keys() - {"schema_version", "kernels"}:
        raise ValueError(f"unexpected manifest fields: {sorted(extra)}")
    rows = manifest.get("kernels")
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty kernels array")
    index = {}
    tail_hash = None
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not row:
            raise ValueError(f"kernels[{i}]: expected a nonempty object")
        if missing := _REQUIRED - row.keys():
            raise ValueError(f"kernels[{i}]: missing {sorted(missing)}")
        symbol, target, digest = row["symbol"], row["arch"], row["source_hash"]
        if not isinstance(symbol, str) or not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9_]*", symbol
        ):
            raise ValueError(f"kernels[{i}]: invalid symbol")
        if symbol in index:
            raise ValueError(f"duplicate kernel symbol: {symbol}")
        if (
            not isinstance(target, str)
            or target not in _SMEM_KIB
            or (arch is not None and arch != target)
        ):
            raise ValueError(f"{symbol}: unsupported or mismatched arch={target!r}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{symbol}: invalid SHA-256 source_hash")
        if symbol in _TAIL_KIB:
            if target != "sm_86":
                raise ValueError(f"{symbol}: expected arch=sm_86")
            # All tail entries come from one shared translation unit.
            if tail_hash is not None and digest != tail_hash:
                raise ValueError(f"{symbol}: inconsistent tail source_hash")
            tail_hash = digest
        if expected_source_hash is not None:
            expected = expected_source_hash
            if isinstance(expected, Mapping):
                expected = expected.get(symbol)
            if digest != expected:
                raise ValueError(f"{symbol}: stale or unpinned source_hash")
        _check_launch(row)
        index[symbol] = row
    return index


def load_manifest(
    path: str | Path,
    *,
    expected_source_hash: str | Mapping[str, str] | None = None,
    arch: str | None = None,
) -> dict:
    """Validate every entry, optionally pinning one trusted hash or a hash per symbol.

    Pass a trusted reference to detect a uniformly stale manifest.
    """
    manifest = json.loads(
        Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object
    )
    _index(manifest, expected_source_hash=expected_source_hash, arch=arch)
    return manifest


def select_kernel(manifest: dict, name: str) -> dict:
    """Return an exact symbol match. Reject ambiguous inputs and raise KeyError on misses."""
    return _index(manifest)[name]
