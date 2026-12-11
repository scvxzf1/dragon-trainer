"""Thread-local sidecar for reusing one Jetfire activation across eager projections."""
from __future__ import annotations

import os
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock, local
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .jetfire_triton import PackedBlockInt8Matrix


_STATE = local()


@dataclass(frozen=True, slots=True)
class _ActivationEntry:
    ref: weakref.ReferenceType[torch.Tensor]
    version: int
    scale_format: str
    meta: tuple[tuple[int, ...], tuple[int, ...], int, int, torch.dtype, torch.device]
    packed: PackedBlockInt8Matrix
    token: int
    stream: int | None


class _ThreadSlot:
    def __init__(self):
        self.entry: _ActivationEntry | None = None
        self.next_token = 0
        self.lock = RLock()

    def clear(self, token: int | None = None) -> None:
        with self.lock:
            if self.entry is not None and (token is None or self.entry.token == token):
                self.entry = None


def _metadata(x: torch.Tensor) -> tuple:
    return tuple(x.shape), tuple(x.stride()), int(x.storage_offset()), int(x.data_ptr()), x.dtype, x.device


def _stream(x: torch.Tensor) -> int | None:
    """Return the eager stream handle; capture must record every quantization."""
    if x.is_cuda:
        with torch.cuda.device(x.device):
            if not torch.cuda.is_current_stream_capturing():
                return torch.cuda.current_stream().cuda_stream
    return None


def is_prequantized_activation_cache_enabled() -> bool:
    return (not torch.compiler.is_compiling()
            and os.getenv("JETFIRE_DISABLE_ACT_CACHE", "").lower() not in {"1", "true", "yes", "on"}
            and getattr(_STATE, "enabled", True))


def lookup_prequantized_activation(x: torch.Tensor, *, scale_format: str) -> PackedBlockInt8Matrix | None:
    if not is_prequantized_activation_cache_enabled() or x.is_inference():
        return None
    slot = getattr(_STATE, "slot", None)
    entry = slot.entry if slot is not None else None
    if entry is None:
        return None
    cached_x = entry.ref()
    if cached_x is None or (cached_x is x and (entry.version != x._version or entry.meta != _metadata(x))):
        slot.clear(entry.token)
    elif cached_x is x and entry.scale_format == scale_format and entry.stream == _stream(x):
        return entry.packed
    return None


def register_prequantized_activation(x: torch.Tensor, packed: PackedBlockInt8Matrix) -> None:
    if not is_prequantized_activation_cache_enabled() or x.is_inference():
        return
    if packed.codes.is_inference() or packed.scales.is_inference():
        return
    stream = _stream(x)
    if x.is_cuda and stream is None:
        return
    slot = getattr(_STATE, "slot", None)
    if slot is None:
        slot = _STATE.slot = _ThreadSlot()
    slot.next_token += 1
    token = slot.next_token
    owner = weakref.ref(slot)

    def on_gc(_ref) -> None:
        if (owning_slot := owner()) is not None:
            owning_slot.clear(token)

    with slot.lock:
        slot.entry = _ActivationEntry(
            weakref.ref(x, on_gc), x._version, packed.scale_format, _metadata(x), packed, token, stream,
        )


def _activation_cache_owner() -> weakref.ReferenceType[_ThreadSlot] | None:
    """Let autograd clear the forward thread's slot without retaining its payload."""
    slot = getattr(_STATE, "slot", None) if not torch.compiler.is_compiling() else None
    return weakref.ref(slot) if slot is not None else None


def clear_prequantized_activation_cache() -> None:
    if not torch.compiler.is_compiling() and (slot := getattr(_STATE, "slot", None)) is not None:
        slot.clear()


@contextmanager
def jetfire_activation_cache(enabled: bool = True):
    """Temporarily toggle the eager cache on this thread; disabling drops its entry."""
    previous = getattr(_STATE, "enabled", True)
    _STATE.enabled = enabled
    if not enabled:
        clear_prequantized_activation_cache()
    try:
        yield
    finally:
        _STATE.enabled = previous
        if not previous:
            clear_prequantized_activation_cache()
