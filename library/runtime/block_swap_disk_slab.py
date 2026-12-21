"""Disk-backed CPU master slabs with a fixed pinned-RAM ring buffer."""

from __future__ import annotations

import atexit
import logging
import os
import tempfile
import threading
import time
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

from library.runtime.block_swap_config import (
    resolve_block_swap_disk_evict_page_cache,
    resolve_block_swap_disk_ring_size,
    resolve_block_swap_disk_slab_dir,
)
from library.runtime.block_swap_disk_source import SafetensorsSlabSource, SourceReadRun

logger = logging.getLogger(__name__)

_READ_CHUNK_BYTES = 64 * 1024 * 1024
_ZERO_SCALARS: dict[torch.dtype, torch.Tensor] = {}


def _shared_zero_scalar(dtype: torch.dtype) -> torch.Tensor:
    scalar = _ZERO_SCALARS.get(dtype)
    if scalar is None:
        scalar = torch.zeros(1, dtype=dtype, device="cpu")
        _ZERO_SCALARS[dtype] = scalar
    return scalar


def _fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    fn = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fn is None or flag is None or length <= 0:
        return
    try:
        fn(fd, offset, length, flag)
    except OSError:
        pass


@dataclass(frozen=True)
class DiskSlabMasterRef:
    """Lightweight CPU master descriptor backed by an immutable on-disk block slab."""

    block_idx: int
    offset: int
    numel_val: int
    shape: tuple[int, ...]
    dtype: torch.dtype

    def numel(self) -> int:
        return self.numel_val

    def stored_nbytes(self) -> int:
        return self.numel_val * int(torch.empty((), dtype=self.dtype).element_size())

    def parked_placeholder(self) -> torch.Tensor:
        return _shared_zero_scalar(self.dtype).expand(self.shape)


@dataclass(frozen=True)
class _DiskBlockEntry:
    offset: int
    nbytes: int
    numel: int
    dtype: torch.dtype
    source_runs: Optional[tuple[SourceReadRun, ...]] = None


class DiskSlabStore:
    """Zero-write direct source pread (and lazy temp slab fallback) + pinned ring."""

    def __init__(
        self,
        cache_dir: Optional[str | Path],
        *,
        ring_size: int = 2,
        evict_page_cache: bool = False,
        pin_memory: bool = True,
        source_path: Optional[str | Path] = None,
        container_attr: str = "blocks",
    ) -> None:
        if int(ring_size) < 2:
            raise ValueError(f"disk slab ring_size must be >= 2, got {ring_size}")
        dir_text = str(cache_dir).strip() if cache_dir is not None else ""
        self.source_only = not dir_text or dir_text.lower() == "source"
        self.cache_dir: Optional[Path] = None if self.source_only else Path(dir_text)
        self.container_attr = str(container_attr or "blocks")
        self.ring_size = int(ring_size)
        self.evict_page_cache = bool(evict_page_cache)
        self.pin_memory = bool(pin_memory)
        self._source: Optional[SafetensorsSlabSource] = None
        if self.source_only:
            if not source_path:
                raise ValueError(
                    "block_swap_disk_slab_dir='source' requires a readable .safetensors source_path"
                )
            self._source = SafetensorsSlabSource(source_path)
        elif source_path:
            try:
                self._source = SafetensorsSlabSource(source_path)
            except (FileNotFoundError, ValueError, EOFError) as exc:
                logger.debug("DiskSlabStore source indexing skipped for %s: %s", source_path, exc)
                self._source = None

        self.file_path: Optional[Path] = None
        self._file = None
        self._fd: Optional[int] = None
        self._write_cursor = 0
        self._max_bytes = 0
        self._entries: dict[int, _DiskBlockEntry] = {}
        self._ring_buffers: list[torch.Tensor] = []
        self._slot_for_block: dict[int, int] = {}
        self._block_in_slot: list[Optional[int]] = [None] * self.ring_size
        self._slot_events: list[Any] = [None] * self.ring_size
        self._inflight: dict[int, Future[float]] = {}
        self._leased: set[int] = set()
        self._next_slot = 0
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="disk-slab")
        self._closed = False
        store_ref = weakref.ref(self)

        def _cleanup_on_exit() -> None:
            store = store_ref()
            if store is not None:
                store.close()

        self._atexit_cb = _cleanup_on_exit
        atexit.register(_cleanup_on_exit)
        logger.info(
            "Block-swap DiskSlabStore opened (mode=%s, ring_size=%s, evict_page_cache=%s, source=%s)",
            "source" if self.source_only else f"dir:{self.cache_dir}",
            self.ring_size,
            self.evict_page_cache,
            self._source.source_path if self._source is not None else "none",
        )

        self.zero_write_blocks = 0
        self.temp_file_blocks = 0
        self.prefetch_hits = 0
        self.prefetch_inflight_hits = 0
        self.prefetch_misses = 0
        self.total_disk_read_bytes = 0
        self.total_disk_read_ms = 0.0

    def _ensure_temp_file_locked(self) -> None:
        if self._file is not None:
            return
        if self.cache_dir is None:
            raise RuntimeError("Temp slab file requested in source-only DiskSlabStore")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._file = tempfile.NamedTemporaryFile(
            dir=self.cache_dir, prefix="block_swap_slabs_", suffix=".bin", buffering=0
        )
        self.file_path = Path(self._file.name)
        self._fd = self._file.fileno()

    def has_block(self, block_idx: int) -> bool:
        return block_idx in self._entries

    def try_register_source_block(
        self,
        block_idx: int,
        block_masters: dict[str, Any],
    ) -> Optional[tuple[dict[str, DiskSlabMasterRef], dict[str, tuple[int, int, tuple[int, ...], torch.dtype]]]]:
        if self._closed:
            raise RuntimeError("DiskSlabStore is closed")
        if self._source is None:
            return None
        if block_idx in self._entries:
            raise ValueError(f"Block {block_idx} already registered in DiskSlabStore")
        if not all(isinstance(t, torch.Tensor) for t in block_masters.values()):
            return None
        resolved = self._source.resolve_block_plan(
            block_idx, block_masters, container_attr=self.container_attr
        )
        if resolved is None:
            return None
        slab_plan, runs, total_nbytes, total_numel, slab_dtype = resolved
        self._entries[block_idx] = _DiskBlockEntry(
            offset=0,
            nbytes=total_nbytes,
            numel=total_numel,
            dtype=slab_dtype,
            source_runs=runs,
        )
        self._max_bytes = max(self._max_bytes, total_nbytes)
        self.zero_write_blocks += 1
        refs = {
            name: DiskSlabMasterRef(block_idx, off, numel, shape, dt)
            for name, (off, numel, shape, dt) in slab_plan.items()
        }
        return refs, slab_plan

    def register_block(self, block_idx: int, slab: torch.Tensor) -> bool:
        if self._closed:
            raise RuntimeError("DiskSlabStore is closed")
        if self.source_only:
            return False
        if block_idx in self._entries:
            raise ValueError(f"Block {block_idx} already registered in DiskSlabStore")
        if slab.device.type != "cpu" or not slab.is_contiguous():
            raise ValueError("DiskSlabStore requires a contiguous CPU slab tensor")
        raw = slab.view(-1).view(torch.uint8)
        nbytes = int(raw.numel())
        with self._io_lock:
            self._ensure_temp_file_locked()
            assert self._file is not None and self._fd is not None
            offset = self._write_cursor
            if nbytes > 0:
                view = memoryview(raw.numpy())
                written = 0
                self._file.seek(offset)
                while written < nbytes:
                    end = min(nbytes, written + _READ_CHUNK_BYTES)
                    chunk_bytes = self._file.write(view[written:end])
                    if chunk_bytes is None or chunk_bytes <= 0:
                        raise OSError("Short write while writing block swap disk slab")
                    written += chunk_bytes
            if self.evict_page_cache and nbytes > 0:
                _fadvise_dontneed(self._fd, offset, nbytes)
            self._write_cursor += nbytes
        self._max_bytes = max(self._max_bytes, nbytes)
        self.temp_file_blocks += 1
        self._entries[block_idx] = _DiskBlockEntry(
            offset=offset,
            nbytes=nbytes,
            numel=int(slab.numel()),
            dtype=slab.dtype,
        )
        return True

    def _ensure_ring_buffers_locked(self) -> None:
        needed = max(1, self._max_bytes)
        if self._ring_buffers and int(self._ring_buffers[0].numel()) >= needed:
            return
        if self._ring_buffers:
            if self._leased:
                raise RuntimeError("Cannot resize disk slab ring during a transfer")
            for block_idx in list(self._inflight):
                self._finish_read_locked(block_idx)
            for idx, event in enumerate(self._slot_events):
                if event is not None:
                    event.synchronize()
                    self._slot_events[idx] = None
            self._slot_for_block.clear()
            self._block_in_slot = [None] * self.ring_size
        self._ring_buffers = [
            torch.empty(needed, dtype=torch.uint8, pin_memory=self.pin_memory)
            for _ in range(self.ring_size)
        ]

    def _finish_read_locked(self, block_idx: int) -> None:
        future = self._inflight.get(block_idx)
        if future is not None:
            self.total_disk_read_ms += future.result()
            self.total_disk_read_bytes += self._entries[block_idx].nbytes
            del self._inflight[block_idx]

    def _start_read_locked(self, block_idx: int) -> None:
        self._ensure_ring_buffers_locked()
        slot_id = self._next_slot
        while slot_id in self._leased:
            slot_id = (slot_id + 1) % self.ring_size
        self._next_slot = (slot_id + 1) % self.ring_size
        prev_block = self._block_in_slot[slot_id]
        if prev_block is not None:
            self._finish_read_locked(prev_block)
            del self._slot_for_block[prev_block]
        event = self._slot_events[slot_id]
        self._inflight[block_idx] = self._executor.submit(
            self._read_block_into_slot, block_idx, slot_id, event
        )
        self._slot_events[slot_id] = None
        self._block_in_slot[slot_id] = block_idx
        self._slot_for_block[block_idx] = slot_id

    def _read_block_into_slot(self, block_idx: int, slot_id: int, event: Any) -> float:
        entry = self._entries[block_idx]
        if event is not None:
            event.synchronize()
        mv = memoryview(self._ring_buffers[slot_id].numpy())[: entry.nbytes]
        t0 = time.perf_counter()
        if entry.source_runs is not None:
            assert self._source is not None
            self._source.read_runs_into(
                entry.source_runs,
                mv,
                evict_page_cache=self.evict_page_cache,
                chunk_bytes=_READ_CHUNK_BYTES,
            )
        else:
            with self._io_lock:
                assert self._file is not None and self._fd is not None
                self._file.seek(entry.offset)
                read_bytes = 0
                while read_bytes < entry.nbytes:
                    end = min(entry.nbytes, read_bytes + _READ_CHUNK_BYTES)
                    nread = self._file.readinto(mv[read_bytes:end])
                    if nread is None or nread <= 0:
                        raise EOFError(f"Unexpected EOF reading block {block_idx} from disk slab")
                    read_bytes += nread
            if self.evict_page_cache and entry.nbytes > 0:
                _fadvise_dontneed(self._fd, entry.offset, entry.nbytes)
        return (time.perf_counter() - t0) * 1000.0

    def prefetch(self, block_idx: int) -> None:
        with self._lock:
            if (
                self._closed
                or block_idx not in self._entries
                or block_idx in self._slot_for_block
                or len(self._leased) == self.ring_size
            ):
                return
            self._start_read_locked(block_idx)

    def acquire(self, block_idx: int) -> tuple[torch.Tensor, int]:
        entry = self._entries.get(block_idx)
        if entry is None:
            raise KeyError(f"Block {block_idx} is not registered in DiskSlabStore")
        with self._lock:
            if self._closed:
                raise RuntimeError("DiskSlabStore is closed")
            if len(self._leased) == self.ring_size or self._slot_for_block.get(block_idx) in self._leased:
                raise RuntimeError("Disk slab slot still in use")
            if block_idx not in self._slot_for_block:
                self._start_read_locked(block_idx)
                self.prefetch_misses += 1
            elif block_idx in self._inflight and not self._inflight[block_idx].done():
                self.prefetch_inflight_hits += 1
            else:
                self.prefetch_hits += 1
            self._finish_read_locked(block_idx)
            slot_id = self._slot_for_block[block_idx]
            if self._slot_events[slot_id] is not None:
                self._slot_events[slot_id].synchronize()
                self._slot_events[slot_id] = None
            raw = self._ring_buffers[slot_id][: entry.nbytes]
            tensor = raw.view(entry.dtype)[: entry.numel]
            self._leased.add(slot_id)
            return tensor, slot_id

    def read_block_copy(self, block_idx: int) -> torch.Tensor:
        tensor, slot_id = self.acquire(block_idx)
        try:
            return tensor.clone()
        finally:
            self.mark_h2d_done(slot_id, None)

    def mark_h2d_done(self, slot_id: int, event: Any) -> None:
        with self._lock:
            self._leased.remove(slot_id)
            self._slot_events[slot_id] = event

    def stats(self) -> dict[str, Any]:
        with self._lock:
            pinned_bytes = sum(int(b.numel()) * int(b.element_size()) for b in self._ring_buffers)
            avg_mb_s = (
                (self.total_disk_read_bytes / (1024.0 * 1024.0))
                / (self.total_disk_read_ms / 1000.0)
                if self.total_disk_read_ms > 0
                else 0.0
            )
            return {
                "source_only": self.source_only,
                "ring_size": self.ring_size,
                "evict_page_cache": self.evict_page_cache,
                "blocks_registered": len(self._entries),
                "zero_write_blocks": self.zero_write_blocks,
                "temp_file_blocks": self.temp_file_blocks,
                "disk_file_bytes": self._write_cursor,
                "pinned_pool_bytes": pinned_bytes,
                "prefetch_hits": self.prefetch_hits,
                "prefetch_inflight_hits": self.prefetch_inflight_hits,
                "prefetch_misses": self.prefetch_misses,
                "total_disk_read_bytes": self.total_disk_read_bytes,
                "total_disk_read_ms": round(self.total_disk_read_ms, 3),
                "avg_read_mb_s": round(avg_mb_s, 2),
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            cb = getattr(self, "_atexit_cb", None)
            self._atexit_cb = None
            futures = list(self._inflight.items())
            self._inflight.clear()
        if cb is not None:
            try:
                atexit.unregister(cb)
            except Exception:
                logger.warning("Failed to unregister disk slab cleanup", exc_info=True)
        for block_idx, fut in futures:
            try:
                fut.result()
            except Exception:
                logger.warning("Disk slab prefetch failed for block %d during shutdown", block_idx, exc_info=True)
        self._executor.shutdown(wait=False)
        for slot, event in enumerate(self._slot_events):
            if event is not None:
                try:
                    event.synchronize()
                except Exception:
                    logger.warning("Could not synchronize disk slab slot %d during shutdown", slot, exc_info=True)
        if self._source is not None:
            try:
                self._source.close()
            except Exception:
                logger.warning("Failed to close disk slab source %s", self._source.source_path, exc_info=True)
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                logger.warning("Failed to close temporary slab %s", self.file_path, exc_info=True)
        self._ring_buffers.clear()
        self._slot_for_block.clear()

    def __del__(self) -> None:
        if not hasattr(self, "_lock"):
            return
        try:
            self.close()
        except Exception:
            logger.warning("Failed to finalize disk slab store", exc_info=True)


def maybe_create_disk_slab_store(
    *,
    disk_slab_dir: Optional[str],
    disk_ring_size: Optional[int],
    disk_evict_page_cache: Optional[bool],
    restore_mode: str,
    transfer_dtype: str,
    pin_memory: bool,
    disk_source_path: Optional[str] = None,
    disk_container_attr: str = "blocks",
) -> Optional[DiskSlabStore]:
    """Create a DiskSlabStore when disk_slab_dir or env override is set."""
    resolved = resolve_block_swap_disk_slab_dir(disk_slab_dir)
    if not resolved:
        return None
    if restore_mode != "slab" or transfer_dtype != "bf16":
        raise ValueError("disk_slab_dir requires restore_mode=slab and transfer_dtype=bf16")
    ring_size = resolve_block_swap_disk_ring_size(disk_ring_size)
    evict = resolve_block_swap_disk_evict_page_cache(disk_evict_page_cache)
    return DiskSlabStore(
        resolved,
        ring_size=ring_size,
        evict_page_cache=evict,
        pin_memory=pin_memory,
        source_path=disk_source_path,
        container_attr=disk_container_attr,
    )


def prefetch_next_disk_block(
    store: DiskSlabStore,
    *,
    num_blocks: int,
    blocks_to_swap: int,
    block_idx_to_cpu: int,
    block_idx_to_cuda: int,
    forward_only: bool,
) -> None:
    """Schedule the next block disk read after starting the current H2D transfer."""
    if forward_only:
        next_idx: Optional[int] = (block_idx_to_cuda + 1) % num_blocks
    elif block_idx_to_cuda > block_idx_to_cpu:
        next_idx = block_idx_to_cuda + 1 if block_idx_to_cuda + 1 < num_blocks else blocks_to_swap - 1
    else:
        next_idx = block_idx_to_cuda - 1 if block_idx_to_cuda > 0 else None
    if next_idx is not None:
        store.prefetch(next_idx)
