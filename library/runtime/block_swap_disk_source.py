"""Zero-write read-only .safetensors offset index and pread/preadv source."""

from __future__ import annotations

import json
import os
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

_KNOWN_ROOT_PREFIXES: tuple[str, ...] = (
    "",
    "net.",
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
)
_DEFAULT_CHUNK_BYTES = 64 * 1024 * 1024
_VERIFY_CHUNK_BYTES = 4 * 1024 * 1024


def _build_dtype_map() -> dict[str, torch.dtype]:
    mapping: dict[str, torch.dtype] = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "I8": torch.int8,
        "U8": torch.uint8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
    }
    if hasattr(torch, "float8_e4m3fn"):
        mapping["F8_E4M3"] = torch.float8_e4m3fn
    return mapping


_SAFETENSORS_DTYPE_MAP = _build_dtype_map()


@dataclass(frozen=True)
class SafetensorsTensorLoc:
    file_path: Path
    abs_offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class SourceReadRun:
    file_path: Path
    src_offset: int
    dst_offset: int
    nbytes: int


def _discover_safetensors_files(source_path: str | Path) -> list[Path]:
    resolved = Path(os.path.expanduser(os.path.expandvars(str(source_path))))
    if resolved.is_file():
        if resolved.suffix.lower() != ".safetensors":
            raise ValueError(f"Expected a .safetensors file or directory, got {resolved}")
        return [resolved]
    if not resolved.is_dir():
        raise FileNotFoundError(f"Safetensors source path does not exist: {resolved}")

    search_dir = resolved / "transformer" if (resolved / "transformer").is_dir() else resolved
    index_file = search_dir / "model.safetensors.index.json"
    if index_file.is_file():
        data = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map = data.get("weight_map") or {}
        seen: dict[Path, None] = {}
        for shard_name in weight_map.values():
            relative = Path(shard_name)
            shard_path = (search_dir / relative).resolve()
            if (relative.is_absolute() or ".." in relative.parts
                    or relative.suffix.lower() != ".safetensors"
                    or not shard_path.is_relative_to(search_dir.resolve())):
                raise ValueError(f"Invalid safetensors shard path: {shard_name}")
            if not shard_path.is_file():
                raise FileNotFoundError(shard_path)
            seen.setdefault(shard_path, None)
        if seen:
            return list(seen.keys())

    files = sorted(p for p in search_dir.glob("*.safetensors") if p.is_file())
    if not files and search_dir != resolved:
        files = sorted(p for p in resolved.glob("*.safetensors") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .safetensors files found under {resolved}")
    return files


def _read_safetensors_header(file_path: Path) -> tuple[int, dict[str, Any]]:
    with open(file_path, "rb") as f:
        len_bytes = f.read(8)
        if len(len_bytes) != 8:
            raise EOFError(f"Corrupt safetensors header length in {file_path}")
        (header_len,) = struct.unpack("<Q", len_bytes)
        if header_len > 100_000_000:
            raise ValueError(f"Oversized safetensors header in {file_path}")
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise EOFError(f"Truncated safetensors JSON header in {file_path}")
    header = json.loads(header_bytes.decode("utf-8"))
    return 8 + int(header_len), header


class SafetensorsSlabSource:
    """Indexes tensor byte offsets inside one or more .safetensors files for direct pread."""

    def __init__(self, source_path: str | Path) -> None:
        if not hasattr(os, "pread"):
            raise ValueError("Direct safetensors reads require os.pread. Use a disk slab directory instead.")
        self.source_path = Path(os.path.expanduser(os.path.expandvars(str(source_path))))
        self.files = _discover_safetensors_files(self.source_path)
        self._tensors: dict[str, SafetensorsTensorLoc] = {}
        for fp in self.files:
            data_base, header = _read_safetensors_header(fp)
            payload_size = fp.stat().st_size - data_base
            for key, meta in header.items():
                if key == "__metadata__":
                    continue
                dtype = _SAFETENSORS_DTYPE_MAP.get(str(meta.get("dtype", "")))
                offsets = meta.get("data_offsets")
                if dtype is None or not offsets or len(offsets) != 2:
                    continue
                start, end = int(offsets[0]), int(offsets[1])
                if not 0 <= start <= end <= payload_size:
                    raise ValueError(f"Invalid safetensors offsets for {key}")
                shape = tuple(int(dim) for dim in meta.get("shape", ()))
                self._tensors[key] = SafetensorsTensorLoc(
                    file_path=fp,
                    abs_offset=data_base + start,
                    nbytes=max(0, end - start),
                    shape=shape,
                    dtype=dtype,
                )

        present = [""]
        for prefix in _KNOWN_ROOT_PREFIXES:
            if prefix and any(k.startswith(prefix) for k in self._tensors):
                present.append(prefix)
        self._prefixes = tuple(present)
        self._fds: dict[Path, int] = {}
        self._fd_lock = threading.Lock()
        self._closed = False

    def _get_fd(self, file_path: Path) -> int:
        with self._fd_lock:
            if self._closed:
                raise RuntimeError("SafetensorsSlabSource is closed")
            fd = self._fds.get(file_path)
            if fd is None:
                fd = os.open(str(file_path), os.O_RDONLY)
                self._fds[file_path] = fd
            return fd

    def _find_tensor_loc(
        self, block_index: int, name: str, container_attr: str
    ) -> Optional[SafetensorsTensorLoc]:
        suffixes = (f"{container_attr}.{block_index}.{name}",) if name.endswith(".weight") else (
            f"{container_attr}.{block_index}.{name}.weight",
            f"{container_attr}.{block_index}.{name}",
        )
        for prefix in self._prefixes:
            for suffix in suffixes:
                loc = self._tensors.get(f"{prefix}{suffix}")
                if loc is not None:
                    return loc
        return None

    def _matches_bytes(self, tensor: torch.Tensor, loc: SafetensorsTensorLoc) -> bool:
        nbytes = int(loc.nbytes)
        if nbytes == 0:
            return True
        fd = self._get_fd(loc.file_path)
        raw_mv = memoryview(tensor.contiguous().view(-1).view(torch.uint8).numpy())
        for rel in range(0, nbytes, _VERIFY_CHUNK_BYTES):
            length = min(_VERIFY_CHUNK_BYTES, nbytes - rel)
            disk_bytes = os.pread(fd, length, loc.abs_offset + rel)
            if disk_bytes != raw_mv[rel : rel + length].tobytes():
                return False
        return True

    def resolve_block_plan(
        self,
        block_index: int,
        block_masters: dict[str, torch.Tensor],
        *,
        container_attr: str = "blocks",
    ) -> Optional[
        tuple[
            dict[str, tuple[int, int, tuple[int, ...], torch.dtype]],
            tuple[SourceReadRun, ...],
            int,
            int,
            torch.dtype,
        ]
    ]:
        if not block_masters or self._closed:
            return None
        matched: list[tuple[SafetensorsTensorLoc, str, torch.Tensor]] = []
        dtypes: set[torch.dtype] = set()
        for name, tensor in block_masters.items():
            if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu" or not tensor.is_contiguous():
                return None
            loc = self._find_tensor_loc(block_index, name, container_attr)
            if loc is None:
                return None
            expected_bytes = int(tensor.numel()) * int(tensor.element_size())
            if loc.dtype != tensor.dtype or loc.shape != tuple(int(d) for d in tensor.shape) or loc.nbytes != expected_bytes:
                return None
            if not self._matches_bytes(tensor, loc):
                return None
            dtypes.add(tensor.dtype)
            matched.append((loc, name, tensor))

        if len(dtypes) != 1:
            return None
        slab_dtype = next(iter(dtypes))
        matched.sort(key=lambda item: (str(item[0].file_path), item[0].abs_offset))

        slab_plan: dict[str, tuple[int, int, tuple[int, ...], torch.dtype]] = {}
        runs: list[SourceReadRun] = []
        elem_offset = 0
        byte_offset = 0
        for loc, name, tensor in matched:
            flat_numel = int(tensor.numel())
            slab_plan[name] = (
                elem_offset,
                flat_numel,
                tuple(int(dim) for dim in tensor.shape),
                tensor.dtype,
            )
            if (
                runs
                and runs[-1].file_path == loc.file_path
                and runs[-1].src_offset + runs[-1].nbytes == loc.abs_offset
                and runs[-1].dst_offset + runs[-1].nbytes == byte_offset
            ):
                prev = runs[-1]
                runs[-1] = SourceReadRun(
                    file_path=prev.file_path,
                    src_offset=prev.src_offset,
                    dst_offset=prev.dst_offset,
                    nbytes=prev.nbytes + loc.nbytes,
                )
            else:
                runs.append(
                    SourceReadRun(
                        file_path=loc.file_path,
                        src_offset=loc.abs_offset,
                        dst_offset=byte_offset,
                        nbytes=loc.nbytes,
                    )
                )
            elem_offset += flat_numel
            byte_offset += loc.nbytes

        return slab_plan, tuple(runs), byte_offset, elem_offset, slab_dtype

    def read_runs_into(
        self,
        runs: tuple[SourceReadRun, ...],
        dst_mv: memoryview,
        *,
        evict_page_cache: bool = False,
        chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    ) -> int:
        total_read = 0
        has_preadv = hasattr(os, "preadv")
        fadvise_fn = getattr(os, "posix_fadvise", None)
        fadvise_flag = getattr(os, "POSIX_FADV_DONTNEED", None)

        for run in runs:
            fd = self._get_fd(run.file_path)
            pos = 0
            while pos < run.nbytes:
                span = min(run.nbytes - pos, chunk_bytes)
                src_pos = run.src_offset + pos
                dst_pos = run.dst_offset + pos
                if has_preadv:
                    nread = os.preadv(fd, [dst_mv[dst_pos : dst_pos + span]], src_pos)
                    if nread <= 0:
                        raise EOFError(f"Unexpected EOF reading {run.file_path} at offset {src_pos}")
                else:
                    chunk = os.pread(fd, span, src_pos)
                    nread = len(chunk)
                    if nread <= 0:
                        raise EOFError(f"Unexpected EOF reading {run.file_path} at offset {src_pos}")
                    dst_mv[dst_pos : dst_pos + nread] = chunk
                pos += nread
                total_read += nread
            if evict_page_cache and run.nbytes > 0 and fadvise_fn is not None and fadvise_flag is not None:
                try:
                    fadvise_fn(fd, run.src_offset, run.nbytes, fadvise_flag)
                except OSError:
                    pass
        return total_read

    def close(self) -> None:
        with self._fd_lock:
            if self._closed:
                return
            self._closed = True
            fds = list(self._fds.values())
            self._fds.clear()
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
