from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from library.models.moss_image.activation_offload import ActivationOffloadManager


@dataclass(frozen=True)
class _Event:
    number: int


class _CpuMockBackend:
    def __init__(self) -> None:
        self.log: list[tuple] = []
        self.devices: dict[int, torch.device] = {}
        self.fail_operation: str | None = None
        self.events_complete = True
        self._event_number = 0

    def mark_device(self, tensor: torch.Tensor, device: str) -> None:
        self.devices[id(tensor)] = torch.device(device)

    def _fail_if_requested(self, operation: str) -> None:
        if self.fail_operation == operation:
            raise OSError(f"mock {operation} failure")

    def is_offload_candidate(self, tensor: torch.Tensor) -> bool:
        return not tensor.is_meta

    def device_of(self, tensor: torch.Tensor) -> torch.device:
        return self.devices.get(id(tensor), torch.device("cuda:0"))

    def current_stream(self, device: torch.device) -> str:
        return f"current:{device}"

    def create_stream(self, device: torch.device, kind: str) -> str:
        self._fail_if_requested("create_stream")
        stream = f"{kind}:{device}"
        self.log.append(("create_stream", stream))
        return stream

    def create_event(self, device: torch.device) -> _Event:
        self._event_number += 1
        event = _Event(self._event_number)
        self.log.append(("create_event", event, device))
        return event

    def record_event(self, event: _Event, stream: str) -> None:
        self._fail_if_requested("record_event")
        self.log.append(("record_event", event, stream))

    def wait_event(self, stream: str, event: _Event) -> None:
        self._fail_if_requested("wait_event")
        self.log.append(("wait_event", stream, event))

    def allocate_cpu(
        self, shape: tuple[int, ...], stride: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        self._fail_if_requested("allocate_cpu")
        return torch.empty_strided(shape, stride, dtype=dtype)

    def allocate_device(
        self,
        shape: tuple[int, ...],
        stride: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        stream: str,
    ) -> torch.Tensor:
        self._fail_if_requested("allocate_device")
        self.log.append(("allocate_device", shape, stride, dtype, device, stream))
        return torch.empty_strided(shape, stride, dtype=dtype)

    def async_d2h(self, destination: torch.Tensor, source: torch.Tensor, stream: str) -> None:
        self._fail_if_requested("async_d2h")
        self.log.append(("async_d2h", stream))
        destination.copy_(source)

    def async_h2d(self, destination: torch.Tensor, source: torch.Tensor, stream: str) -> None:
        self._fail_if_requested("async_h2d")
        self.log.append(("async_h2d", stream))
        destination.copy_(source)

    def record_stream(self, tensor: torch.Tensor, stream: str) -> None:
        self._fail_if_requested("record_stream")
        self.log.append(("record_stream", id(tensor), stream))

    def event_query(self, event: _Event) -> bool:
        del event
        return self.events_complete


def _large_tensor() -> torch.Tensor:
    return torch.arange(32, dtype=torch.float32).reshape(8, 4)


@pytest.mark.parametrize("threshold", [True, False, 1.0, 0, -1])
def test_threshold_requires_exact_positive_int(threshold: object) -> None:
    with pytest.raises(ValueError, match="threshold_bytes"):
        ActivationOffloadManager(threshold_bytes=threshold)  # type: ignore[arg-type]


def test_threshold_equal_to_tensor_bytes_is_eligible() -> None:
    backend = _CpuMockBackend()
    manager = ActivationOffloadManager(threshold_bytes=4, backend=backend)
    source = torch.ones(1, dtype=torch.float32)

    packed = manager.pack(source)

    assert manager.stats()["packed_large"] == 1
    assert torch.equal(manager.unpack(packed), source)
    manager.close()


def test_skipped_categories_are_counted_and_originals_are_returned() -> None:
    backend = _CpuMockBackend()
    manager = ActivationOffloadManager(threshold_bytes=8, backend=backend)
    zero = torch.empty(0, dtype=torch.float32)
    sparse = torch.sparse_coo_tensor(
        [[0], [0]], [1.0], size=(2, 2), check_invariants=True
    )
    meta = torch.empty((2, 2), device="meta")
    quantized = torch.quantize_per_tensor(torch.ones(2), 1.0, 0, torch.qint8)
    small = torch.ones(1, dtype=torch.float32)

    packed = [manager.pack(tensor) for tensor in (zero, sparse, meta, quantized, small)]

    restored = [manager.unpack(item) for item in packed]
    assert restored[0] is zero
    assert restored[1] is sparse
    assert restored[2] is meta
    assert restored[3] is quantized
    assert restored[4] is small
    stats = manager.stats()
    assert stats["skipped_zero_element"] == 1
    assert stats["skipped_sparse"] == 1
    assert stats["skipped_meta"] == 1
    assert stats["skipped_quantized"] == 1
    assert stats["skipped_below_threshold"] == 1
    assert stats["packed_large"] == 0
    manager.close()


def test_dense_noncontiguous_stride_dtype_and_event_order_are_preserved() -> None:
    backend = _CpuMockBackend()
    manager = ActivationOffloadManager(threshold_bytes=1, backend=backend)
    source = torch.arange(48, dtype=torch.float64).reshape(8, 6)[:, ::2]
    packed = manager.pack(source)

    restored = manager.unpack(packed)

    assert torch.equal(restored, source)
    assert restored.dtype is source.dtype
    assert tuple(restored.shape) == tuple(source.shape)
    assert tuple(restored.stride()) == tuple(source.stride())
    operations = [item[0] for item in backend.log]
    assert operations.index("record_event") < operations.index("wait_event")
    assert operations.index("wait_event") < operations.index("async_d2h")
    d2h_event = packed.d2h_done  # type: ignore[attr-defined]
    d2h_waits = [item for item in backend.log if item[0] == "wait_event" and item[2] is d2h_event]
    assert any(item[1] == "prefetch:cuda:0" for item in d2h_waits) is False
    assert any(item[1] == "current:cuda:0" for item in d2h_waits)
    assert any(item[0] == "record_stream" and item[2] == "current:cuda:0" for item in backend.log)
    manager.close()


def test_prefetch_waits_d2h_and_reuse_events_and_records_consumer_stream() -> None:
    backend = _CpuMockBackend()
    manager = ActivationOffloadManager(threshold_bytes=1, backend=backend)
    packed = [manager.pack(_large_tensor() + index) for index in range(3)]
    d2h_events = {item.d2h_done for item in packed}  # type: ignore[union-attr]

    restored = [manager.unpack(item).clone() for item in reversed(packed)]

    assert all(torch.equal(value, _large_tensor() + index) for index, value in enumerate(reversed(restored)))
    assert manager.stats()["sync_loads"] == 1
    assert manager.stats()["prefetch_hits"] == 2
    assert manager.stats()["prefetch_issued"] == 2
    prefetch_waits = [
        item[2]
        for item in backend.log
        if item[0] == "wait_event" and item[1] == "prefetch:cuda:0"
    ]
    assert (d2h_events - {packed[-1].d2h_done}).issubset(prefetch_waits)  # type: ignore[attr-defined]
    assert any(event not in d2h_events for event in prefetch_waits)
    consumer_records = [
        item for item in backend.log if item[0] == "record_stream" and item[2] == "current:cuda:0"
    ]
    assert len(consumer_records) == 3
    manager.close()


def test_out_of_order_unpack_uses_counted_sync_fallback() -> None:
    backend = _CpuMockBackend()
    manager = ActivationOffloadManager(threshold_bytes=1, backend=backend)
    packed = [manager.pack(_large_tensor() + index) for index in range(3)]

    for item in packed:
        manager.unpack(item)

    assert manager.stats()["sync_loads"] == 3
    assert manager.stats()["prefetch_hits"] == 0
    manager.close()


def test_different_device_index_is_rejected() -> None:
    backend = _CpuMockBackend()
    manager = ActivationOffloadManager(threshold_bytes=1, backend=backend)
    first = _large_tensor()
    second = _large_tensor()
    backend.mark_device(first, "cuda:0")
    backend.mark_device(second, "cuda:1")

    packed = manager.pack(first)
    with pytest.raises(RuntimeError, match="device index"):
        manager.pack(second)
    manager.unpack(packed)
    manager.close()


@pytest.mark.parametrize("operation", ["async_d2h", "async_h2d"])
def test_async_copy_failure_is_sticky_and_close_repeats_entry_context(operation: str) -> None:
    backend = _CpuMockBackend()
    manager = ActivationOffloadManager(threshold_bytes=1, backend=backend)
    backend.fail_operation = operation
    packed = manager.pack(_large_tensor()) if operation == "async_h2d" else None

    if operation == "async_d2h":
        with pytest.raises(RuntimeError, match=r"entry/index=0/device=cuda:0"):
            manager.pack(_large_tensor())
    else:
        assert packed is not None
        with pytest.raises(RuntimeError, match=r"entry/index=0/device=cuda:0"):
            manager.unpack(packed)

    assert manager.failed
    with pytest.raises(RuntimeError, match=r"entry/index=0/device=cuda:0"):
        manager.unpack(object())
    with pytest.raises(RuntimeError, match=r"entry/index=0/device=cuda:0"):
        manager.close()


def test_close_rejects_pending_entries_then_cleans_slots() -> None:
    backend = _CpuMockBackend()
    manager = ActivationOffloadManager(threshold_bytes=1, backend=backend)
    packed = manager.pack(_large_tensor())

    with pytest.raises(RuntimeError, match=r"pending entries.*index=0/device=cuda:0"):
        manager.close()
    manager.unpack(packed)
    assert any(slot.tensor is not None for slot in manager.slots)
    manager.close()
    assert all(slot.tensor is None for slot in manager.slots)


def test_close_rejects_inflight_sync_h2d_until_event_completes() -> None:
    backend = _CpuMockBackend()
    backend.events_complete = False
    manager = ActivationOffloadManager(threshold_bytes=1, backend=backend)
    packed = manager.pack(_large_tensor())
    manager.unpack(packed)

    with pytest.raises(RuntimeError, match=r"in-flight copies.*index=0/device=cuda:0"):
        manager.close()
    backend.events_complete = True
    manager.close()


def test_stream_creation_failure_is_sticky_with_entry_context() -> None:
    backend = _CpuMockBackend()
    backend.fail_operation = "create_stream"
    manager = ActivationOffloadManager(threshold_bytes=1, backend=backend)

    with pytest.raises(RuntimeError, match=r"entry/index=0/device=cuda:0"):
        manager.pack(_large_tensor())
    with pytest.raises(RuntimeError, match=r"entry/index=0/device=cuda:0"):
        manager.close()
