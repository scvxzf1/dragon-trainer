"""Opt-in one-matrix lookahead for JetFire dX. No CUDA initialization on import.

Use a unique, tensor-free key per pending use. Keep the two source tensors alive
and frozen through take(), order writes on the compute stream and clear after
unversioned external writes. A new binding of a Python variable cannot invalidate
an old key. Pass a new key (or prefetch again) when replacing a weight.
"""

from __future__ import annotations

import logging
import os
import threading
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from typing import NamedTuple

_LOG = logging.getLogger(__name__)


def is_dx_prefetch_enabled() -> bool:
    return os.getenv("JETFIRE_DX_PREFETCH", "").strip().lower() in {"1", "true", "on"}


def _view(t):
    # _version raises on inference tensors. Never substitute a constant version.
    return (
        t.device, id(t), t.untyped_storage()._cdata, t.data_ptr(), t.storage_offset(),
        t._version, tuple(t.shape), t.stride(), t.dtype,
    )


class _Signature(NamedTuple):
    e8m0: bool
    device: object
    handle: int
    stream_id: int
    codes: tuple
    scales: tuple


def _signature(codes, scales, e8m0, stream):
    return _Signature(e8m0, stream.device, stream.cuda_stream, stream.stream_id, _view(codes), _view(scales))


def _stream_context(stream):
    if stream is None or stream.device.type != "cuda":
        return nullcontext()
    import torch

    return torch.cuda.stream(stream)


def _capturing():
    import torch

    return torch.cuda.is_current_stream_capturing()


@dataclass(slots=True)
class _Slot:
    sources: tuple
    signature: _Signature
    outputs: tuple
    done: object
    size: int

    def valid(self, stream):
        codes, scales = (ref() for ref in self.sources)
        if codes is None or scales is None:
            return False
        return self.signature == _signature(codes, scales, self.signature.e8m0, stream)


class DxPrefetchScheduler:
    """Per-device FIFO of single-use transposes. All CUDA waits are device-side.

    transpose_fn(codes, scales, *, e8m0) runs on the auxiliary stream and must
    allocate its pair there or supply safely ordered scratch of the same byte
    size. Enqueue callbacks must not re-enter the scheduler. The byte limit
    covers pending outputs, excluding tensors already handed off to the caller.
    For one layer, pass num_layers=1 or call take() without a prefetch.
    """

    def __init__(
        self, device_idx: int | None = None, *, max_bytes: int = 192 << 20,
        max_inflight: int = 2, num_layers: int | None = None,
        aux_stream=None, event_factory=None, stream_context=None, capture_probe=None,
    ):
        if not 0 <= max_inflight <= 2 or max_bytes < 0:
            raise ValueError("expected 0..2 pending slots and a nonnegative byte limit")
        self._device = device_idx
        self._limit = max_bytes
        self._capacity = max_inflight if num_layers is None or num_layers > 1 else 0
        self._aux = aux_stream
        self._event = event_factory
        self._on_stream = stream_context or _stream_context
        self._capturing = capture_probe or _capturing
        self._lock = threading.Lock()
        self._slots = {}
        self._stats = {
            "hits": 0, "misses": 0, "bypasses": 0, "evictions": 0,
            "prefetched": 0, "bytes_live": 0, "bytes_peak": 0,
        }

    def _pop(self, key, *, evict=False):
        slot = self._slots.pop(key, None)
        if slot is not None:
            self._stats["bytes_live"] -= slot.size
            if evict:
                self._stats["evictions"] += 1
        return slot

    def _prepare_aux(self, stream):
        if self._aux is None or self._event is None:
            import torch

            if self._aux is None:
                self._aux = torch.cuda.Stream(device=stream.device)
            if self._event is None:
                self._event = torch.cuda.Event
        if self._aux.device != stream.device or self._aux.cuda_stream == stream.cuda_stream:
            raise ValueError("expected a distinct auxiliary stream on the compute device")
        self._device = stream.device.index

    def _make_room(self, size):
        while len(self._slots) >= self._capacity or self._stats["bytes_live"] + size > self._limit:
            self._pop(next(iter(self._slots)), evict=True)

    def _enqueue(self, codes, scales, e8m0, transpose_fn, stream, size):
        with self._on_stream(stream):
            if self._capturing():
                return None
            self._prepare_aux(stream)
            signature = _signature(codes, scales, e8m0, stream)
            sources = (weakref.ref(codes), weakref.ref(scales))
            ready, done = self._event(), self._event()
            with self._on_stream(self._aux):
                if self._capturing():
                    return None
                self._make_room(size)
                ready.record(stream)
                self._aux.wait_event(ready)
                # Protect inputs even when the callback enqueues work then raises.
                codes.record_stream(self._aux)
                scales.record_stream(self._aux)
                ct, st = transpose_fn(codes, scales, e8m0=e8m0)
                ct.record_stream(self._aux)
                st.record_stream(self._aux)
                done.record(self._aux)
            for src, dst in ((codes, ct), (scales, st)):
                if dst.device != stream.device or dst.dtype != src.dtype or dst.nbytes != src.nbytes:
                    return None
                if dst.shape != src.shape[::-1]:
                    return None
            slot = _Slot(sources, signature, (ct, st), done, size)
            return slot if not self._capturing() and slot.valid(stream) else None

    def prefetch(
        self, key, codes, scales, *, e8m0, transpose_fn, compute_stream, is_capturing=False,
    ) -> bool:
        """Enqueue once. Even a bypass invalidates an older use of this key."""
        with self._lock:
            self._pop(key, evict=True)
            try:
                if (
                    not self._capacity or is_capturing or not is_dx_prefetch_enabled()
                    or not codes.is_cuda or not scales.is_cuda
                    or codes.device != scales.device or codes.device != compute_stream.device
                    or (self._device is not None and codes.device.index != self._device)
                ):
                    return self._bypass()
                size = codes.nbytes + scales.nbytes
                if not 0 < size <= self._limit:
                    return self._bypass()
                slot = self._enqueue(codes, scales, e8m0, transpose_fn, compute_stream, size)
                if slot is None:
                    return self._bypass()
            except Exception:  # noqa: BLE001 - any callback failure must leave this key empty
                _LOG.debug("JetFire dX prefetch failed", exc_info=True)
                return self._bypass()
            self._slots[key] = slot
            s = self._stats
            s["prefetched"] += 1
            s["bytes_live"] += size
            s["bytes_peak"] = max(s["bytes_peak"], s["bytes_live"])
            return True

    def _bypass(self):
        self._stats["bypasses"] += 1
        return False

    def _handoff(self, slot, stream):
        with self._on_stream(stream):
            if not is_dx_prefetch_enabled() or self._capturing() or not slot.valid(stream):
                return False
            stream.wait_event(slot.done)
            for tensor in slot.outputs:
                tensor.record_stream(stream)
        return True

    def take(self, key, compute_stream, *, fallback_fn) -> tuple:
        """Consume once. Run fallback_fn() outside the lock on the compute stream."""
        with self._lock:
            slot = self._pop(key)
            if slot is not None:
                try:
                    if self._handoff(slot, compute_stream):
                        self._stats["hits"] += 1
                        return *slot.outputs, True
                except Exception:  # noqa: BLE001 - never hand off a partly recorded pair
                    _LOG.debug("JetFire dX prefetch handoff failed", exc_info=True)
                self._bypass()
                del slot
            self._stats["misses"] += 1
        with self._on_stream(compute_stream):
            ct, st = fallback_fn()
        return ct, st, False

    def clear(self):
        """Release all pending references, preserving cumulative counters."""
        with self._lock:
            self._slots.clear()
            self._stats["bytes_live"] = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return self._stats.copy()


_registry_lock = threading.Lock()
_schedulers: dict[int, DxPrefetchScheduler] = {}


def resolve_device_scheduler(device_idx: int) -> DxPrefetchScheduler:
    with _registry_lock:
        if device_idx not in _schedulers:
            _schedulers[device_idx] = DxPrefetchScheduler(device_idx)
        return _schedulers[device_idx]


def reset_all_schedulers() -> None:
    with _registry_lock:
        previous = list(_schedulers.values())
        _schedulers.clear()
    for scheduler in previous:
        scheduler.clear()
