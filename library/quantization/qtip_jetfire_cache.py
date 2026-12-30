"""Opt-in per-step cache for QTIP to Jetfire Block INT8 unpacking.

The cache is deliberately independent from the QTIP linear implementations.  A
future integration can call :func:`cached_dequantize_qtip_to_block_int8` from
both forward and backward without changing the lifetime of the QTIP payload.

Cached :class:`PackedBlockInt8Matrix` instances are shared by all cache hits and
must be treated as read-only by callers.  In particular, callers must not write
to ``codes`` or ``scales`` in-place.  ``mark_backward_consumed`` and
``release`` are provided for integrations that know the final use of an entry
and want to release it before the enclosing cache context ends.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable
from contextlib import contextmanager
import contextvars
from dataclasses import dataclass, field
import threading
import weakref
from typing import Any, Iterator, TypeAlias

import torch

from library.runtime.block_swap_payload import BlockSwapManagedTensor

from .jetfire_triton import PackedBlockInt8Matrix
from .qtip_jetfire import dequantize_qtip_to_block_int8
from .qtip_trellis import QtipTrellisTensor


_BLOCK_SIZE = 32
_QTIP_HADAMARD = 64
_SCALE_FORMATS = ("e8m0", "fp32", "e8m0_k128")
_SCALE_BYTES = {"e8m0": 1, "fp32": 4, "e8m0_k128": 1}

QtipWeightSource: TypeAlias = QtipTrellisTensor | Callable[[], QtipTrellisTensor] | Any


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


def _tensor_version(tensor: torch.Tensor) -> int | None:
    version = getattr(tensor, "_version", None)
    return int(version) if version is not None else None


def _config_rotation_and_trellis_key(qweight: QtipTrellisTensor) -> tuple[object, ...]:
    """Return every QTIP config field that can affect the decoded stream."""
    config = qweight.config
    return (
        config.bits,
        config.L,
        config.V,
        config.decoder_mode,
        config.hadamard_block_size,
        config.seq_len,
        config.seed,
        config.two_sided,
    )


def _resolve_qweight(source: QtipWeightSource) -> tuple[Any, bool]:
    """Resolve common module/provider forms and report dynamic placement."""
    dynamic = callable(source) or bool(getattr(source, "is_block_swap_enabled", False))
    if isinstance(source, QtipTrellisTensor):
        return source, dynamic
    if isinstance(source, BlockSwapManagedTensor):
        return source, True

    nested = getattr(source, "qweight", None)
    if isinstance(nested, QtipTrellisTensor):
        return nested, True

    if callable(source):
        return source(), True
    return source, dynamic


@dataclass(frozen=True)
class _CacheKey:
    packed_codes_ptr: int
    scales_ptr: int
    shape: tuple[int, int]
    config_rotation_and_trellis_key: tuple[object, ...]
    scale_format: str
    device_str: str


@dataclass
class _CacheEntry:
    key: _CacheKey
    packed: PackedBlockInt8Matrix
    packed_codes_ref: weakref.ReferenceType[torch.Tensor]
    scales_ref: weakref.ReferenceType[torch.Tensor]
    packed_codes_version: int | None
    scales_version: int | None
    nbytes: int

    def is_current(self, qweight: QtipTrellisTensor) -> bool:
        packed_codes = self.packed_codes_ref()
        scales = self.scales_ref()
        return (
            packed_codes is qweight.packed_codes
            and scales is qweight.scales
            and _tensor_version(packed_codes) == self.packed_codes_version
            and _tensor_version(scales) == self.scales_version
        )


@dataclass
class _StepState:
    release_on_backward: bool
    seen: set[_CacheKey] = field(default_factory=set)
    consumed: set[_CacheKey] = field(default_factory=set)


_ACTIVE_CACHE: contextvars.ContextVar[QtipJetfireUnpackCache | None]


class QtipJetfireUnpackCache:
    """Thread-safe, bounded, process-local LRU for temporary INT8 weights.

    ``max_bytes`` counts only the physical ``PackedBlockInt8Matrix.codes`` and
    ``PackedBlockInt8Matrix.scales`` tensors.  A value of zero disables
    retention.  The cache holds weak references to the QTIP code and scale
    tensors, so an entry whose source tensors are collected cannot be reused
    after allocator pointer reuse.

    A cache context clears all entries on exit, including exceptional exits,
    and restores the previously active cache.  Nested contexts therefore do
    not leak entries across a training step.
    """

    def __init__(self, max_bytes: int) -> None:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative int")
        self.max_bytes = max_bytes
        self._entries: OrderedDict[_CacheKey, _CacheEntry] = OrderedDict()
        self._current_bytes = 0
        self._peak_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._skipped_oversize = 0
        self._skipped_unsafe = 0
        self._decode_invocations = 0
        self._lock = threading.RLock()
        self._step_states: list[_StepState] = []
        self._context_tokens: list[contextvars.Token[QtipJetfireUnpackCache | None]] = []

    def __enter__(self) -> QtipJetfireUnpackCache:
        token = _ACTIVE_CACHE.set(self)
        self._context_tokens.append(token)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.clear()
        token = self._context_tokens.pop()
        _ACTIVE_CACHE.reset(token)
        return False

    def stats(self) -> dict[str, int]:
        """Return counters and current memory state as a stable public mapping."""
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "skipped_oversize": self._skipped_oversize,
                "skipped_unsafe": self._skipped_unsafe,
                "current_bytes": self._current_bytes,
                "peak_bytes": self._peak_bytes,
                "entries": len(self._entries),
                "max_bytes": self.max_bytes,
            }

    def dequantize_counts(self) -> int:
        """Return the number of actual decodes performed through this cache."""
        with self._lock:
            return self._decode_invocations

    def reset_stats(self) -> None:
        """Reset counters while retaining current entries and their byte state."""
        with self._lock:
            self._hits = 0
            self._misses = 0
            self._evictions = 0
            self._skipped_oversize = 0
            self._skipped_unsafe = 0
            self._decode_invocations = 0
            self._peak_bytes = self._current_bytes

    def clear(self) -> None:
        """Drop all retained INT8 tensors and reset current retention to zero."""
        with self._lock:
            self._entries.clear()
            self._current_bytes = 0
            self._step_states.clear()

    @contextmanager
    def step_scope(self, *, release_on_backward: bool = True) -> Iterator[QtipJetfireUnpackCache]:
        """Track entries seen by one forward/backward step.

        ``mark_backward_consumed(qweight, scale_format)`` releases the matching
        entry when ``release_on_backward`` is true.  The scope itself does not
        discard unconsumed entries, which lets a caller place it around a
        forward and a delayed backward.  The enclosing cache context remains
        responsible for deterministic final cleanup.
        """
        if type(release_on_backward) is not bool:
            raise ValueError("release_on_backward must be a bool")
        state = _StepState(release_on_backward=release_on_backward)
        with self._lock:
            self._step_states.append(state)
        active_token = _ACTIVE_CACHE.set(self)
        try:
            yield self
        finally:
            _ACTIVE_CACHE.reset(active_token)
            with self._lock:
                if self._step_states and self._step_states[-1] is state:
                    self._step_states.pop()
                elif state in self._step_states:
                    self._step_states.remove(state)

    def _remember_step_key(self, key: _CacheKey) -> None:
        for state in self._step_states:
            state.seen.add(key)

    def _make_key(self, qweight: QtipTrellisTensor, scale_format: str) -> _CacheKey:
        return _CacheKey(
            packed_codes_ptr=int(qweight.packed_codes.data_ptr()),
            scales_ptr=int(qweight.scales.data_ptr()),
            shape=tuple(qweight.shape),
            config_rotation_and_trellis_key=_config_rotation_and_trellis_key(qweight),
            scale_format=scale_format,
            device_str=str(qweight.packed_codes.device),
        )

    def _remove_key(self, key: _CacheKey) -> _CacheEntry | None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._current_bytes -= entry.nbytes
        return entry

    def _decode(self, qweight: QtipTrellisTensor, scale_format: str, block_size: int) -> PackedBlockInt8Matrix:
        self._decode_invocations += 1
        return dequantize_qtip_to_block_int8(qweight, scale_format=scale_format, block_size=block_size)

    def _get_or_unpack_resolved(
        self,
        qweight: QtipTrellisTensor,
        *,
        scale_format: str,
        block_size: int,
    ) -> PackedBlockInt8Matrix:
        key = self._make_key(qweight, scale_format)
        self._remember_step_key(key)
        entry = self._entries.get(key)
        if entry is not None:
            if entry.is_current(qweight):
                self._hits += 1
                self._entries.move_to_end(key)
                return entry.packed
            self._remove_key(key)

        self._misses += 1
        packed_codes_version = _tensor_version(qweight.packed_codes)
        scales_version = _tensor_version(qweight.scales)
        packed = self._decode(qweight, scale_format, block_size)
        nbytes = _tensor_nbytes(packed.codes) + _tensor_nbytes(packed.scales)

        if (
            _tensor_version(qweight.packed_codes) != packed_codes_version
            or _tensor_version(qweight.scales) != scales_version
        ):
            self._skipped_unsafe += 1
            return packed
        if nbytes > self.max_bytes:
            self._skipped_oversize += 1
            return packed

        while self._entries and self._current_bytes + nbytes > self.max_bytes:
            _, evicted = self._entries.popitem(last=False)
            self._current_bytes -= evicted.nbytes
            self._evictions += 1
        entry = _CacheEntry(
            key=key,
            packed=packed,
            packed_codes_ref=weakref.ref(qweight.packed_codes),
            scales_ref=weakref.ref(qweight.scales),
            packed_codes_version=packed_codes_version,
            scales_version=scales_version,
            nbytes=nbytes,
        )
        self._entries[key] = entry
        self._current_bytes += nbytes
        self._peak_bytes = max(self._peak_bytes, self._current_bytes)
        return packed

    def get_or_unpack(
        self,
        qweight: QtipWeightSource,
        *,
        scale_format: str = "e8m0",
        block_size: int = _BLOCK_SIZE,
        allow_dynamic_provider: bool = False,
    ) -> PackedBlockInt8Matrix:
        """Resolve and unpack one source, retaining it when safe and bounded."""
        with self._lock:
            resolved, dynamic = _resolve_qweight(qweight)
            if dynamic and not allow_dynamic_provider:
                self._skipped_unsafe += 1
                return dequantize_qtip_to_block_int8(
                    resolved, scale_format=scale_format, block_size=block_size,
                )
            if not isinstance(resolved, QtipTrellisTensor):
                self._skipped_unsafe += 1
                return dequantize_qtip_to_block_int8(
                    resolved, scale_format=scale_format, block_size=block_size,
                )
            return self._get_or_unpack_resolved(
                resolved, scale_format=scale_format, block_size=block_size,
            )

    def _find_key_for_qweight(self, qweight: QtipTrellisTensor, scale_format: str) -> _CacheKey:
        return self._make_key(qweight, scale_format)

    def release(
        self,
        key_or_qweight: _CacheKey | QtipWeightSource,
        scale_format: str = "e8m0",
    ) -> bool:
        """Release one entry by its internal key or by its QTIP source."""
        with self._lock:
            if isinstance(key_or_qweight, _CacheKey):
                key = key_or_qweight
            else:
                resolved, _ = _resolve_qweight(key_or_qweight)
                if not isinstance(resolved, QtipTrellisTensor):
                    return False
                key = self._find_key_for_qweight(resolved, scale_format)
            return self._remove_key(key) is not None

    def mark_backward_consumed(
        self,
        qweight: QtipWeightSource,
        scale_format: str = "e8m0",
    ) -> bool:
        """Release an entry after its final backward GEMM use.

        Call this after the last consumer of the cached packed matrix.  Shared
        projections may use the same entry more than once, so the integration
        must call it only after the final use.
        """
        with self._lock:
            resolved, _ = _resolve_qweight(qweight)
            if not isinstance(resolved, QtipTrellisTensor):
                return False
            key = self._find_key_for_qweight(resolved, scale_format)
            states = [state for state in self._step_states if key in state.seen]
            for state in states:
                state.consumed.add(key)
            should_release = not states or any(state.release_on_backward for state in states)
            released = should_release and self._remove_key(key) is not None
            return released


_ACTIVE_CACHE = contextvars.ContextVar("qtip_jetfire_unpack_cache", default=None)


def get_active_unpack_cache() -> QtipJetfireUnpackCache | None:
    """Return the cache active in the current context, if any."""
    return _ACTIVE_CACHE.get()


def cached_dequantize_qtip_to_block_int8(
    qweight: QtipWeightSource,
    *,
    scale_format: str = "e8m0",
    cache: QtipJetfireUnpackCache | None = None,
    block_size: int = _BLOCK_SIZE,
    allow_cache: bool = True,
    allow_dynamic_provider: bool = False,
) -> PackedBlockInt8Matrix:
    """Dequantize with an optional active cache and a zero-retention fast path.

    ``cache=None`` selects :func:`get_active_unpack_cache`.  When no usable
    cache is selected, ``max_bytes`` is zero, or ``allow_cache`` is false, this
    calls the original decoder directly.  Dynamic providers and block-swap
    managed weights bypass retention by default.  Set ``allow_dynamic_provider``
    only when the caller controls their placement and lifetime.
    """
    selected = cache if cache is not None else get_active_unpack_cache()
    if selected is None or selected.max_bytes == 0 or not allow_cache:
        return dequantize_qtip_to_block_int8(
            qweight, scale_format=scale_format, block_size=block_size,
        )
    return selected.get_or_unpack(
        qweight,
        scale_format=scale_format,
        block_size=block_size,
        allow_dynamic_provider=allow_dynamic_provider,
    )


def estimate_layer_unpack_bytes(shape: tuple[int, int], scale_format: str = "e8m0") -> int:
    """Estimate physical bytes for one QTIP-to-Jetfire unpacked weight.

    QTIP Jetfire first pads columns to 64 for E8M0/FP32 and to 128 for K128,
    then stores an int8 code for every padded value and one scale per 32x32
    tile.  The estimate therefore matches ``codes.nbytes + scales.nbytes``.
    """
    if (
        not isinstance(shape, tuple)
        or len(shape) != 2
        or any(type(axis) is not int or axis <= 0 for axis in shape)
    ):
        raise ValueError("shape must be a tuple of two positive integers")
    if scale_format not in _SCALE_FORMATS:
        raise ValueError(f"scale_format must be one of {_SCALE_FORMATS}, got {scale_format!r}")
    rows, columns = shape
    column_alignment = 128 if scale_format == "e8m0_k128" else _QTIP_HADAMARD
    padded_rows = _ceil_div(rows, _BLOCK_SIZE) * _BLOCK_SIZE
    padded_columns = _ceil_div(columns, column_alignment) * column_alignment
    tiles = (padded_rows // _BLOCK_SIZE) * (padded_columns // _BLOCK_SIZE)
    return padded_rows * padded_columns + tiles * _SCALE_BYTES[scale_format]


def recommend_unpack_cache_bytes(
    layer_shapes: Iterable[tuple[int, int]],
    *,
    vram_budget_bytes: int,
    scale_format: str = "e8m0",
) -> dict[str, object]:
    """Report how many layer unpacks fit within a byte budget.

    ``layers_fit`` uses a smallest-first selection to report the maximum
    number of layers that can coexist.  ``layers_fit_in_order`` additionally
    reports the prefix that fits without reordering a model's layer list.
    """
    if type(vram_budget_bytes) is not int or vram_budget_bytes < 0:
        raise ValueError("vram_budget_bytes must be a nonnegative int")
    shapes = tuple(layer_shapes)
    layer_bytes = tuple(estimate_layer_unpack_bytes(shape, scale_format) for shape in shapes)
    total_bytes = sum(layer_bytes)

    selected: list[int] = []
    fit_bytes = 0
    for index, nbytes in sorted(enumerate(layer_bytes), key=lambda item: (item[1], item[0])):
        if fit_bytes + nbytes > vram_budget_bytes:
            continue
        selected.append(index)
        fit_bytes += nbytes

    prefix_count = 0
    prefix_bytes = 0
    for nbytes in layer_bytes:
        if prefix_bytes + nbytes > vram_budget_bytes:
            break
        prefix_count += 1
        prefix_bytes += nbytes

    return {
        "scale_format": scale_format,
        "vram_budget_bytes": vram_budget_bytes,
        "layer_count": len(layer_bytes),
        "layer_bytes": layer_bytes,
        "total_bytes": total_bytes,
        "fits_all": total_bytes <= vram_budget_bytes,
        "layers_fit": len(selected),
        "fit_bytes": fit_bytes,
        "fit_indices": tuple(sorted(selected)),
        "remaining_bytes": vram_budget_bytes - fit_bytes,
        "layers_fit_in_order": prefix_count,
        "prefix_fit_bytes": prefix_bytes,
        "recommended_cache_bytes": min(total_bytes, vram_budget_bytes),
    }


__all__ = [
    "QtipJetfireUnpackCache",
    "cached_dequantize_qtip_to_block_int8",
    "estimate_layer_unpack_bytes",
    "get_active_unpack_cache",
    "recommend_unpack_cache_bytes",
]
