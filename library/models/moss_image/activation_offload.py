"""MOSS 激活卸载队列，支持 CUDA/HIP 后端和纯 CPU mock 后端。"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, ContextManager, Optional, Protocol

import torch

from library.runtime import device_backend


DEFAULT_OFFLOAD_THRESHOLD_BYTES = 4 * 1024 * 1024


def _check_hip_offload_support(device, *, pin_memory: bool = True) -> None:
    """Check the PyTorch HIP transfer primitives before allocating large host buffers."""
    if not device_backend.is_rocm_backend() or torch.device(device).type != "cuda":
        return
    if not torch.cuda.is_available():
        raise RuntimeError(f"MOSS HIP offload requested on {device}, but no HIP device is available")
    try:
        with torch.cuda.device(device):
            stream = torch.cuda.Stream(device=device)
            event = torch.cuda.Event()
            event.record(stream)
            torch.cuda.current_stream(device).wait_event(event)
            if pin_memory and not torch.empty(1, device="cpu", pin_memory=True).is_pinned():
                raise RuntimeError("pin_memory=True returned pageable memory")
    except (AttributeError, RuntimeError, TypeError) as exc:
        raise RuntimeError(
            f"MOSS HIP offload on {device} failed the Stream/Event check (pin_memory={pin_memory}): {exc}"
        ) from exc


class OffloadBackend(Protocol):
    """激活卸载所需的最小设备抽象。"""

    def is_offload_candidate(self, tensor: torch.Tensor) -> bool: ...

    def device_of(self, tensor: torch.Tensor) -> torch.device: ...

    def current_stream(self, device: torch.device) -> Any: ...

    def create_stream(self, device: torch.device, kind: str) -> Any: ...

    def create_event(self, device: torch.device) -> Any: ...

    def record_event(self, event: Any, stream: Any) -> None: ...

    def wait_event(self, stream: Any, event: Any) -> None: ...

    def allocate_cpu(
        self, shape: tuple[int, ...], stride: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor: ...

    def allocate_device(
        self,
        shape: tuple[int, ...],
        stride: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        stream: Any,
    ) -> torch.Tensor: ...

    def async_d2h(self, destination: torch.Tensor, source: torch.Tensor, stream: Any) -> None: ...

    def async_h2d(self, destination: torch.Tensor, source: torch.Tensor, stream: Any) -> None: ...

    def record_stream(self, tensor: torch.Tensor, stream: Any) -> None: ...

    def event_query(self, event: Any) -> bool: ...


class CudaOffloadBackend:
    """CUDA 和 HIP 均使用 PyTorch 的 torch.cuda 流与事件接口。"""

    def __init__(self, pin_memory: bool = True) -> None:
        self.pin_memory = pin_memory

    def is_offload_candidate(self, tensor: torch.Tensor) -> bool:
        return tensor.is_cuda

    def device_of(self, tensor: torch.Tensor) -> torch.device:
        return tensor.device

    def current_stream(self, device: torch.device) -> torch.cuda.Stream:
        return torch.cuda.current_stream(device)

    def create_stream(self, device: torch.device, kind: str) -> torch.cuda.Stream:
        if kind == "d2h":
            _check_hip_offload_support(device, pin_memory=self.pin_memory)
        return torch.cuda.Stream(device=device)

    def create_event(self, device: torch.device) -> torch.cuda.Event:
        del device
        return torch.cuda.Event()

    def record_event(self, event: torch.cuda.Event, stream: torch.cuda.Stream) -> None:
        event.record(stream)

    def wait_event(self, stream: torch.cuda.Stream, event: torch.cuda.Event) -> None:
        stream.wait_event(event)

    def allocate_cpu(
        self, shape: tuple[int, ...], stride: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        return torch.empty_strided(shape, stride, dtype=dtype, device="cpu", pin_memory=self.pin_memory)

    def allocate_device(
        self,
        shape: tuple[int, ...],
        stride: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        stream: torch.cuda.Stream,
    ) -> torch.Tensor:
        with torch.cuda.stream(stream):
            return torch.empty_strided(shape, stride, dtype=dtype, device=device)

    def async_d2h(self, destination: torch.Tensor, source: torch.Tensor, stream: Any) -> None:
        with torch.cuda.stream(stream):
            destination.copy_(source, non_blocking=self.pin_memory)

    def async_h2d(self, destination: torch.Tensor, source: torch.Tensor, stream: Any) -> None:
        with torch.cuda.stream(stream):
            destination.copy_(source, non_blocking=self.pin_memory)

    def record_stream(self, tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
        tensor.record_stream(stream)

    def event_query(self, event: torch.cuda.Event) -> bool:
        return event.query()


@dataclass
class _KeptTensor:
    tensor: torch.Tensor


@dataclass
class _Slot:
    tensor: Optional[torch.Tensor] = None
    signature: Optional[tuple[tuple[int, ...], tuple[int, ...], torch.dtype, torch.device]] = None
    reuse_event: Any = None
    consumer_stream: Any = None


@dataclass
class _Entry:
    index: int
    group_id: int
    cpu: torch.Tensor
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    d2h_done: Any
    prefetched_slot: Optional[_Slot] = None
    prefetched_tensor: Optional[torch.Tensor] = None
    prefetch_event: Any = None


@dataclass
class _Inflight:
    cpu: torch.Tensor
    event: Any
    index: int
    device: torch.device


class ActivationOffloadManager:
    """管理 D2H、逆序 lookahead H2D 和最多两个可复用槽位。"""

    def __init__(
        self,
        threshold_bytes: int = DEFAULT_OFFLOAD_THRESHOLD_BYTES,
        backend: Optional[OffloadBackend] = None,
    ) -> None:
        if type(threshold_bytes) is not int or threshold_bytes <= 0:
            raise ValueError(f"threshold_bytes 必须是正整数，收到 {threshold_bytes!r}")
        self.threshold_bytes = threshold_bytes
        self.backend: OffloadBackend = backend or CudaOffloadBackend()
        self.device: Optional[torch.device] = None
        self.copy_stream: Any = None
        self.prefetch_stream: Any = None
        self.slots = (_Slot(), _Slot())
        self.pending: dict[int, _Entry] = {}
        self._next_index = 0
        self._returned_slot: Optional[_Slot] = None
        self._active_prefetch_slot: Optional[_Slot] = None
        self._active_prefetch_entry: Optional[_Entry] = None
        self._group_stack: list[int] = []
        self._next_group_id = 0
        self._pool_eligible = True
        self._eligibility_checked = False
        self._failure: Optional[RuntimeError] = None
        self._closed = False
        self._inflight: list[_Inflight] = []
        self._stats: dict[str, int] = {
            "packed_large": 0,
            "bytes_large": 0,
            "skipped_below_threshold": 0,
            "skipped_zero_element": 0,
            "skipped_sparse": 0,
            "skipped_non_strided": 0,
            "skipped_meta": 0,
            "skipped_quantized": 0,
            "skipped_non_source": 0,
            "prefetch_issued": 0,
            "prefetch_hits": 0,
            "sync_loads": 0,
            "slot_allocations": 0,
        }

    @property
    def failed(self) -> bool:
        return self._failure is not None

    def stats(self) -> dict[str, int]:
        return dict(self._stats)

    def _raise_if_unusable(self) -> None:
        if self._failure is not None:
            raise RuntimeError(str(self._failure)) from self._failure
        if self._closed:
            raise RuntimeError("activation offload manager is closed")

    @staticmethod
    def _device_key(device: torch.device) -> tuple[str, Optional[int]]:
        return device.type, device.index

    def _bind_device(self, device: torch.device) -> None:
        if self.device is None:
            self.device = device
            return
        if self._device_key(self.device) != self._device_key(device):
            raise RuntimeError(
                f"activation offload requires one device index, bound={self.device}, received={device}"
            )

    def _ensure_streams(self, device: torch.device) -> None:
        if self.copy_stream is not None:
            return
        self.copy_stream = self.backend.create_stream(device, "d2h")
        self.prefetch_stream = self.backend.create_stream(device, "prefetch")

    def _fail(self, index: int, device: torch.device, error: Exception) -> None:
        if self._failure is None:
            self._failure = RuntimeError(
                f"activation offload failed for entry/index={index}/device={device}: {error}"
            )
        raise RuntimeError(str(self._failure)) from error

    def _begin_group(self) -> None:
        self._raise_if_unusable()
        self._next_group_id += 1
        self._group_stack.append(self._next_group_id)

    def _end_group(self) -> None:
        if self._group_stack:
            self._group_stack.pop()

    def _reset_generation(self) -> None:
        # 保留上一代的 _returned_slot，由下一次 unpack 记录复用事件。
        self._next_index = 0
        self._active_prefetch_slot = None
        self._active_prefetch_entry = None
        self._pool_eligible = True
        self._eligibility_checked = False

    def _collect_inflight(self) -> None:
        if not self._inflight:
            return
        retained: list[_Inflight] = []
        for item in self._inflight:
            try:
                complete = bool(self.backend.event_query(item.event))
            except Exception as error:
                self._fail(item.index, item.device, error)
            if not complete:
                retained.append(item)
        self._inflight = retained

    def pack(self, tensor: torch.Tensor) -> object:
        """保存激活，保留所有跳过项的原始引用和原始 stride。"""
        self._raise_if_unusable()
        self._collect_inflight()
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"activation offload expects torch.Tensor, got {type(tensor).__name__}")
        source_device: Optional[torch.device] = None
        source_candidate = self.backend.is_offload_candidate(tensor)
        if source_candidate:
            source_device = self.backend.device_of(tensor)
            self._bind_device(source_device)
        if tensor.is_meta:
            self._stats["skipped_meta"] += 1
            return _KeptTensor(tensor)
        if tensor.is_quantized:
            self._stats["skipped_quantized"] += 1
            return _KeptTensor(tensor)
        if tensor.layout != torch.strided:
            sparse_layouts = {
                torch.sparse_coo,
                torch.sparse_csr,
                torch.sparse_csc,
                torch.sparse_bsr,
                torch.sparse_bsc,
            }
            category = "skipped_sparse" if tensor.layout in sparse_layouts else "skipped_non_strided"
            self._stats[category] += 1
            return _KeptTensor(tensor)
        if tensor.numel() == 0:
            self._stats["skipped_zero_element"] += 1
            return _KeptTensor(tensor)
        numel_bytes = tensor.numel() * tensor.element_size()
        if numel_bytes < self.threshold_bytes:
            self._stats["skipped_below_threshold"] += 1
            return _KeptTensor(tensor)
        if not source_candidate:
            self._stats["skipped_non_source"] += 1
            return _KeptTensor(tensor)

        assert source_device is not None
        device = source_device
        if not self.pending:
            self._reset_generation()
        index = self._next_index
        self._next_index += 1
        group_id = self._group_stack[-1] if self._group_stack else self._next_group_id + 1
        if not self._group_stack:
            self._next_group_id = group_id
        shape = tuple(tensor.shape)
        stride = tuple(tensor.stride())
        try:
            self._ensure_streams(device)
            cpu = self.backend.allocate_cpu(shape, stride, tensor.dtype)
            current = self.backend.current_stream(device)
            ready = self.backend.create_event(device)
            self.backend.record_event(ready, current)
            self.backend.wait_event(self.copy_stream, ready)
            self.backend.async_d2h(cpu, tensor, self.copy_stream)
            d2h_done = self.backend.create_event(device)
            self.backend.record_event(d2h_done, self.copy_stream)
            self.backend.record_stream(tensor, self.copy_stream)
        except Exception as error:
            self._fail(index, device, error)
        entry = _Entry(index, group_id, cpu, shape, stride, tensor.dtype, device, d2h_done)
        self.pending[index] = entry
        self._stats["packed_large"] += 1
        self._stats["bytes_large"] += numel_bytes
        return entry

    def _slot_view(self, slot: _Slot, entry: _Entry, stream: Any) -> torch.Tensor:
        signature = (entry.shape, entry.stride, entry.dtype, entry.device)
        if slot.tensor is None or slot.signature != signature:
            slot.tensor = self.backend.allocate_device(
                entry.shape,
                entry.stride,
                entry.dtype,
                entry.device,
                stream,
            )
            slot.signature = signature
            slot.reuse_event = None
            self._stats["slot_allocations"] += 1
        return slot.tensor

    def _pick_free_slot(self) -> Optional[_Slot]:
        for slot in self.slots:
            if slot is not self._returned_slot and slot is not self._active_prefetch_slot:
                return slot
        return None

    def _issue_prefetch(self, entry: _Entry, current: Any) -> None:
        del current
        if self.prefetch_stream is None:
            raise RuntimeError("prefetch stream is not initialized")
        stream = self.prefetch_stream
        try:
            if not self._pool_eligible:
                if self._active_prefetch_entry is not None:
                    return
                self.backend.wait_event(stream, entry.d2h_done)
                gpu = self.backend.allocate_device(
                    entry.shape, entry.stride, entry.dtype, entry.device, stream
                )
                self.backend.async_h2d(gpu, entry.cpu, stream)
                done = self.backend.create_event(entry.device)
                self.backend.record_event(done, stream)
                entry.prefetched_tensor = gpu
                entry.prefetch_event = done
                self._active_prefetch_entry = entry
                self._stats["prefetch_issued"] += 1
                return
            slot = self._pick_free_slot()
            if slot is None:
                return
            if slot.reuse_event is not None:
                self.backend.wait_event(stream, slot.reuse_event)
                slot.reuse_event = None
            self.backend.wait_event(stream, entry.d2h_done)
            gpu = self._slot_view(slot, entry, stream)
            self.backend.async_h2d(gpu, entry.cpu, stream)
            done = self.backend.create_event(entry.device)
            self.backend.record_event(done, stream)
            entry.prefetched_slot = slot
            entry.prefetch_event = done
            self._active_prefetch_slot = slot
            self._stats["prefetch_issued"] += 1
        except Exception as error:
            self._fail(entry.index, entry.device, error)

    def _check_pool_eligibility(self) -> None:
        if self._eligibility_checked:
            return
        group_counts: dict[int, int] = {}
        for entry in self.pending.values():
            group_counts[entry.group_id] = group_counts.get(entry.group_id, 0) + 1
        self._pool_eligible = max(group_counts.values(), default=0) <= 1
        self._eligibility_checked = True

    def _issue_previous_prefetch(self, entry: _Entry) -> None:
        previous = self.pending.get(entry.index - 1)
        if previous is None:
            return
        if self._pool_eligible:
            if self._active_prefetch_slot is None and previous.prefetched_slot is None:
                self._issue_prefetch(previous, None)
        elif self._active_prefetch_entry is None and previous.prefetched_tensor is None:
            self._issue_prefetch(previous, None)

    def unpack(self, packed: object) -> torch.Tensor:
        """按逆序命中预取，乱序或未命中时在当前流同步加载。"""
        self._raise_if_unusable()
        self._collect_inflight()
        if isinstance(packed, _KeptTensor):
            return packed.tensor
        if not isinstance(packed, _Entry):
            raise TypeError(f"unknown activation offload packed type: {type(packed).__name__}")
        entry = packed
        if self.pending.get(entry.index) is not entry:
            raise RuntimeError(f"activation entry/index={entry.index} is not pending")
        self._check_pool_eligibility()
        try:
            current = self.backend.current_stream(entry.device)
            if self._returned_slot is not None:
                reuse = self.backend.create_event(entry.device)
                # 相邻 unpack 可能切换流，复用必须等上一次消费者读完。
                self.backend.record_event(reuse, self._returned_slot.consumer_stream)
                self._returned_slot.reuse_event = reuse
                self._returned_slot.consumer_stream = None
                self._returned_slot = None

            slot = entry.prefetched_slot
            done = entry.prefetch_event
            if slot is not None:
                gpu = slot.tensor
                if gpu is None or done is None:
                    raise RuntimeError("prefetched slot is incomplete")
                self.backend.wait_event(current, done)
                self.backend.record_stream(gpu, current)
                if slot is self._active_prefetch_slot:
                    self._active_prefetch_slot = None
                entry.prefetched_slot = None
                self._stats["prefetch_hits"] += 1
            elif entry.prefetched_tensor is not None:
                gpu = entry.prefetched_tensor
                if done is None:
                    raise RuntimeError("prefetched tensor is incomplete")
                self.backend.wait_event(current, done)
                self.backend.record_stream(gpu, current)
                if self._active_prefetch_entry is entry:
                    self._active_prefetch_entry = None
                entry.prefetched_tensor = None
                self._stats["prefetch_hits"] += 1
            else:
                self.backend.wait_event(current, entry.d2h_done)
                slot = self._pick_free_slot() if self._pool_eligible else None
                if slot is None:
                    gpu = self.backend.allocate_device(
                        entry.shape, entry.stride, entry.dtype, entry.device, current
                    )
                else:
                    if slot.reuse_event is not None:
                        self.backend.wait_event(current, slot.reuse_event)
                        slot.reuse_event = None
                    gpu = self._slot_view(slot, entry, current)
                self.backend.async_h2d(gpu, entry.cpu, current)
                done = self.backend.create_event(entry.device)
                self.backend.record_event(done, current)
                self.backend.record_stream(gpu, current)
                self._stats["sync_loads"] += 1

            self._returned_slot = slot
            if slot is not None:
                slot.consumer_stream = current
            # wait_event 只约束流顺序，移出 pending 后仍须持有 H2D 源直到拷贝完成。
            self._inflight.append(_Inflight(entry.cpu, done, entry.index, entry.device))
            entry.prefetch_event = None
        except Exception as error:
            self._fail(entry.index, entry.device, error)

        self.pending.pop(entry.index)
        self._issue_previous_prefetch(entry)
        return gpu

    def close(self) -> None:
        """无 pending 时释放队列引用，有 pending 或 sticky failure 时明确报错。"""
        self._raise_if_unusable()
        self._collect_inflight()
        if self.pending:
            details = ", ".join(
                f"index={entry.index}/device={entry.device}" for entry in self.pending.values()
            )
            raise RuntimeError(f"cannot close activation offload with pending entries: {details}")
        if self._inflight:
            details = ", ".join(
                f"index={item.index}/device={item.device}" for item in self._inflight
            )
            raise RuntimeError(f"cannot close activation offload with in-flight copies: {details}")
        for slot in self.slots:
            slot.tensor = None
            slot.signature = None
            slot.reuse_event = None
            slot.consumer_stream = None
        self._returned_slot = None
        self._active_prefetch_slot = None
        self._active_prefetch_entry = None
        self.copy_stream = None
        self.prefetch_stream = None
        self._closed = True


class _ActivationOffloadContext(AbstractContextManager[None]):
    def __init__(self, manager: ActivationOffloadManager) -> None:
        self.manager = manager
        self.hooks: Optional[torch.autograd.graph.saved_tensors_hooks] = None

    def __enter__(self) -> None:
        self.manager._begin_group()
        self.hooks = torch.autograd.graph.saved_tensors_hooks(self.manager.pack, self.manager.unpack)
        self.hooks.__enter__()
        return None

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> Optional[bool]:
        try:
            if self.hooks is not None:
                return self.hooks.__exit__(exc_type, exc_value, traceback)
            return None
        finally:
            self.manager._end_group()


def activation_offload_context(
    manager: Optional[ActivationOffloadManager], pin_memory: bool = True
) -> ContextManager[None]:
    """返回 manager hooks，禁用时沿用 PyTorch 的 save_on_cpu。"""
    if manager is None or not pin_memory:
        return torch.autograd.graph.save_on_cpu(pin_memory=pin_memory)
    return _ActivationOffloadContext(manager)
