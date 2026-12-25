"""Stateless block-swap and activation offloading helpers.

Resolve patchable dependencies through offloading at call time. This keeps
the original patch points and profiling state without an import-time cycle.
Use import_module for module references because the memory probe can replace
sys.modules without updating the parent package's offloading attribute.
"""

from importlib import import_module
from typing import Any, Callable, Optional, Tuple  # noqa: UP035 - preserve runtime annotations

import torch
from torch import nn

from library.runtime.block_swap_masters import Int8BlockSwapCpuSlab

_SwapSlabView = Tuple[int, int, Tuple[int, ...], torch.dtype]


def _try_foreach_h2d_copy(
    dst_tensors: list[torch.Tensor], src_tensors: list[torch.Tensor]
) -> bool:
    """Issue one foreach copy when the swap job list is dtype/device compatible."""

    from .offloading import torch as offloading_torch

    foreach_copy = getattr(offloading_torch, "_foreach_copy_", None)
    if foreach_copy is None or len(dst_tensors) < 2 or len(dst_tensors) != len(src_tensors):
        return False
    for dst, src in zip(dst_tensors, src_tensors):
        if dst.device.type != "cuda" or src.device.type != "cpu":
            return False
        if dst.dtype != src.dtype or dst.numel() != src.numel():
            return False
    try:
        foreach_copy(dst_tensors, src_tensors, non_blocking=True)
        return True
    except (MemoryError, torch.cuda.OutOfMemoryError):
        raise
    except RuntimeError:
        # The foreach operation is an optional backend fast path.
        return False


def _wait_for_async_cuda_copy_on_current_stream(
    device: torch.device,
    timings: dict[str, Any],
    *,
    wait_start_event: Optional[Any] = None,
    wait_end_event: Optional[Any] = None,
) -> None:
    """Order current-stream work after an async block-swap H2D copy.

    The offloader enqueues H2D copies on a side stream. The training block that
    consumes the restored weights runs on the current stream, so it only needs a
    CUDA stream dependency. Host-side ``Event.synchronize()`` is required for
    profiling timings but is pure overhead in production.
    """

    from .offloading import torch

    end_event = timings.get("_h2d_end_event")
    if end_event is None:
        return
    current_stream = torch.cuda.current_stream(device)
    if wait_start_event is not None:
        wait_start_event.record(current_stream)
        timings["_wait_start_event"] = wait_start_event
    current_stream.wait_event(end_event)
    if wait_end_event is not None:
        wait_end_event.record(current_stream)
        timings["_wait_end_event"] = wait_end_event


def _finalize_async_cuda_timings(
    timings: dict[str, Any], *, synchronize: bool, events_ready: bool = False
) -> tuple[Optional[Any], Optional[Any], Optional[Any], Optional[Any], Optional[Any], bool]:
    from .offloading import _log_profile_failure, logging, torch

    end_event = timings.pop("_h2d_end_event", None)
    start_event = timings.pop("_h2d_start_event", None)
    ready_event = timings.pop("_ready_event", None)
    wait_start_event = timings.pop("_wait_start_event", None)
    wait_end_event = timings.pop("_wait_end_event", None)
    event_timing = bool(timings.pop("_event_timing", False))
    if end_event is not None and (synchronize or events_ready):
        if synchronize:
            end_event.synchronize()
        if start_event is not None:
            try:
                timings["h2d_ms"] = float(start_event.elapsed_time(end_event))
            except (MemoryError, torch.cuda.OutOfMemoryError):
                raise
            except (RuntimeError, ValueError, TypeError) as exc:
                _log_profile_failure("CUDA elapsed_time failed for h2d_ms", exc, level=logging.DEBUG)
        if ready_event is not None and start_event is not None:
            try:
                timings["event_wait_ms"] = max(
                    0.0, float(ready_event.elapsed_time(start_event))
                )
            except (MemoryError, torch.cuda.OutOfMemoryError):
                raise
            except (RuntimeError, ValueError, TypeError) as exc:
                _log_profile_failure(
                    "CUDA elapsed_time failed for event_wait_ms", exc, level=logging.DEBUG
                )
    if wait_start_event is not None and wait_end_event is not None and (synchronize or events_ready):
        if synchronize:
            wait_end_event.synchronize()
        try:
            timings["gpu_wait_ms"] = max(
                0.0, float(wait_start_event.elapsed_time(wait_end_event))
            )
        except (MemoryError, torch.cuda.OutOfMemoryError):
            raise
        except (RuntimeError, ValueError, TypeError) as exc:
            _log_profile_failure("CUDA elapsed_time failed for gpu_wait_ms", exc, level=logging.DEBUG)
    return ready_event, start_event, end_event, wait_start_event, wait_end_event, event_timing


def swap_weight_devices_no_cuda(
    device: torch.device, layer_to_cpu: nn.Module, layer_to_cuda: nn.Module
) -> dict[str, float]:
    """
    not tested
    """
    from .offloading import (
        _can_swap_frozen_weight_to_cpu,
        _ensure_weight_on_device,
        synchronize_device,
        time,
    )

    assert layer_to_cpu.__class__ == layer_to_cuda.__class__

    weight_swap_jobs: list[Tuple[nn.Module, nn.Module, torch.Tensor, torch.Tensor]] = []
    for module_to_cpu, module_to_cuda in zip(
        layer_to_cpu.modules(), layer_to_cuda.modules()
    ):
        if hasattr(module_to_cpu, "weight") and module_to_cpu.weight is not None:
            if not (
                _can_swap_frozen_weight_to_cpu(module_to_cpu)
                and _can_swap_frozen_weight_to_cpu(module_to_cuda)
            ):
                _ensure_weight_on_device(module_to_cpu, device)
                _ensure_weight_on_device(module_to_cuda, device)
                continue
            weight_swap_jobs.append(
                (
                    module_to_cpu,
                    module_to_cuda,
                    module_to_cpu.weight.data,
                    module_to_cuda.weight.data,
                )
            )

    # device to cpu
    d2h_t0 = time.perf_counter()
    for (
        module_to_cpu,
        module_to_cuda,
        cuda_data_view,
        cpu_data_view,
    ) in weight_swap_jobs:
        module_to_cpu.weight.data = cuda_data_view.data.to("cpu", non_blocking=True)

    synchronize_device(device)
    d2h_ms = (time.perf_counter() - d2h_t0) * 1000.0

    # cpu to device
    h2d_t0 = time.perf_counter()
    for (
        module_to_cpu,
        module_to_cuda,
        cuda_data_view,
        cpu_data_view,
    ) in weight_swap_jobs:
        cuda_data_view.copy_(module_to_cuda.weight.data, non_blocking=True)
        module_to_cuda.weight.data = cuda_data_view

    synchronize_device(device)
    h2d_ms = (time.perf_counter() - h2d_t0) * 1000.0
    return {"d2h_ms": d2h_ms, "h2d_ms": h2d_ms}


def _restore_packed_int8_slab(
    cpu_slab: Int8BlockSwapCpuSlab,
    gpu_slab: torch.Tensor,
    gpu_scale_slab: torch.Tensor,
    gpu_views: dict[str, torch.Tensor],
    output_plan: tuple[tuple[str, _SwapSlabView], ...],
    *,
    chunk_rows: int,
) -> None:
    """Restore packed weights in place, reusing the BF16 slot as INT8 staging."""
    from .offloading import torch

    byte_slab = gpu_slab.view(torch.uint8)
    byte_slab[: cpu_slab.quantized.numel()].copy_(
        cpu_slab.quantized.view(torch.uint8), non_blocking=True
    )
    gpu_scale_slab.copy_(cpu_slab.scale, non_blocking=True)

    offsets = {name: entry[0] for name, entry in output_plan}
    ordered_names = sorted(cpu_slab.plan, key=lambda name: offsets[name], reverse=True)
    for name in ordered_names:
        q_offset, numel, shape, scale_offset, rows = cpu_slab.plan[name]
        q_view = byte_slab.narrow(0, q_offset, numel).view(torch.int8).view(shape)
        destination = gpu_views[name].view(rows, -1)
        scales = gpu_scale_slab.narrow(0, scale_offset, rows)
        for row_end in range(rows, 0, -chunk_rows):
            row_start = max(0, row_end - chunk_rows)
            q_rows = q_view[row_start:row_end].to(torch.float32)
            restored = q_rows * scales[row_start:row_end, None]
            destination[row_start:row_end].copy_(restored)


def _master_stored_nbytes(master: Any) -> int:
    """Bytes a CPU master occupies on the wire (int8 packs, NF4 copies, tensors)."""
    stored = getattr(master, "stored_nbytes", None)
    if callable(stored):
        try:
            return int(stored())
        except (MemoryError, torch.cuda.OutOfMemoryError):
            raise
        except (AttributeError, OverflowError, RuntimeError, ValueError):
            return 0
    try:
        return int(getattr(master, "nbytes", 0) or 0)
    except (MemoryError, torch.cuda.OutOfMemoryError):
        raise
    except (AttributeError, OverflowError, RuntimeError, ValueError):
        return 0


def to_device(x: Any, device: torch.device) -> Any:
    offloading = import_module(".offloading", __package__)

    if isinstance(x, offloading.torch.Tensor):
        return x.to(device)
    elif isinstance(x, list):
        return [offloading.to_device(elem, device) for elem in x]
    elif isinstance(x, tuple):
        return tuple(offloading.to_device(elem, device) for elem in x)
    elif isinstance(x, dict):
        return {k: offloading.to_device(v, device) for k, v in x.items()}
    else:
        return x


def to_cpu(x: Any) -> Any:
    """
    Recursively moves torch.Tensor objects (and containers thereof) to CPU.

    Args:
        x: A torch.Tensor, or a (possibly nested) list, tuple, or dict containing tensors.

    Returns:
        The same structure as x, with all torch.Tensor objects moved to CPU.
        Non-tensor objects are returned unchanged.
    """
    offloading = import_module(".offloading", __package__)

    if isinstance(x, offloading.torch.Tensor):
        return x.cpu()
    elif isinstance(x, list):
        return [offloading.to_cpu(elem) for elem in x]
    elif isinstance(x, tuple):
        return tuple(offloading.to_cpu(elem) for elem in x)
    elif isinstance(x, dict):
        return {k: offloading.to_cpu(v) for k, v in x.items()}
    else:
        return x


def create_cpu_offloading_wrapper(func: Callable, device: torch.device) -> Callable:
    """
    Create a wrapper function that offloads inputs to CPU before calling the original function
    and moves outputs back to the specified device.

    Args:
        func: The original function to wrap.
        device: The device to move outputs back to.

    Returns:
        A wrapped function that offloads inputs to CPU and moves outputs back to the specified device.
    """

    offloading = import_module(".offloading", __package__)

    def wrapper(orig_func: Callable) -> Callable:
        def custom_forward(*inputs):
            nonlocal device, orig_func
            cuda_inputs = offloading.to_device(inputs, device)
            outputs = orig_func(*cuda_inputs)
            return offloading.to_cpu(outputs)

        return custom_forward

    return wrapper(func)
