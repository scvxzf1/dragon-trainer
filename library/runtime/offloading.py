from concurrent.futures import ThreadPoolExecutor
import logging
import os
import sys
import threading
import time
from typing import Any, Optional, Union, Callable, Tuple
import torch
import torch.nn as nn

from library.runtime.device import (
    clean_memory_on_device,
    synchronize_device,
    weighs_to_device,
)
from library.runtime.block_swap_config import (
    _BLOCK_SWAP_INT8_RESTORE_MODES,
    _BLOCK_SWAP_INT8_SCOPES,
    _BLOCK_SWAP_RESTORE_MODES,
    _DEFAULT_BLOCK_SWAP_INT8_STAGING_RING,
    _BLOCK_SWAP_TRANSFER_DTYPES,
    _DEFAULT_BLOCK_SWAP_PROFILE_POLL_INTERVAL_S,
    _block_swap_prefetch_depth,
    _block_swap_profile_poll_interval_s,
    _env_flag,
    _env_int,
    resolve_block_swap_int8_dual_stream,
    resolve_block_swap_int8_restore_chunk_rows,
    resolve_block_swap_int8_staging_ring,
    normalize_block_swap_int8_restore_mode,
    normalize_block_swap_int8_scope,
    normalize_block_swap_restore_mode,
    normalize_block_swap_transfer_dtype,
)
from library.runtime.block_swap_masters import (
    _bind_captured_cpu_weights,
    Int8BlockSwapCpuMaster,
    Int8BlockSwapCpuSlab,
    Params4bitBlockSwapCpuMaster,
    _bind_params4bit_master,
    _can_swap_frozen_weight_to_cpu,
    _capture_cpu_master,
    _CpuMaster,
    _ensure_weight_on_device,
    _parked_cpu_master_tensor,
    _restore_cpu_master_tensor,
    _restore_int8_cpu_master_into_tensor,
    _restore_int8_cpu_master_fused,
    _tensor_nbytes,
    _weight_device_type,
    is_params4bit_weight,
)
from library.runtime.block_swap_representations import (
    MixedRepresentationSlots, compatible_swap_shapes, swap_representation_jobs,
)
from library.runtime.block_swap_profiler import BlockSwapProfiler, _resolve_profiler
from library.runtime.block_swap_payload import set_block_swap_payload_placement

logger = logging.getLogger(__name__)
_profile_log_after: dict[str, float] = {}
_profile_log_lock = threading.Lock()


def _log_profile_failure(message: str, exc: Exception, *, level: int = logging.WARNING) -> None:
    """Limit each profiling diagnostic across the poller and training threads."""
    if not logger.isEnabledFor(level):
        return
    with _profile_log_lock:
        now = time.monotonic()
        deadline = _profile_log_after.get(message)
        if deadline is not None and now < deadline:
            return
        _profile_log_after[message] = now + 60.0
    logger.log(level, "%s (%s: %s)", message, type(exc).__name__, exc)


def _try_foreach_h2d_copy(
    dst_tensors: list[torch.Tensor], src_tensors: list[torch.Tensor]
) -> bool:
    """Issue one foreach copy when the swap job list is dtype/device compatible."""

    foreach_copy = getattr(torch, "_foreach_copy_", None)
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
    except Exception:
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


def swap_weight_devices_cuda(
    device: torch.device, layer_to_cpu: nn.Module, layer_to_cuda: nn.Module
) -> dict[str, float]:
    assert layer_to_cpu.__class__ == layer_to_cuda.__class__

    weight_swap_jobs: list[Tuple[nn.Module, nn.Module, torch.Tensor, torch.Tensor]] = []

    modules_to_cpu = {k: v for k, v in layer_to_cpu.named_modules()}
    for module_to_cuda_name, module_to_cuda in layer_to_cuda.named_modules():
        if hasattr(module_to_cuda, "weight") and module_to_cuda.weight is not None:
            module_to_cpu = modules_to_cpu.get(module_to_cuda_name, None)
            if (
                module_to_cpu is not None
                and module_to_cpu.weight.shape == module_to_cuda.weight.shape
            ):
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
            else:
                _ensure_weight_on_device(module_to_cuda, device)

    torch.cuda.current_stream().synchronize()  # this prevents the illegal loss value

    timings = {"d2h_ms": 0.0, "h2d_ms": 0.0}
    stream = torch.Stream(device="cuda")
    with torch.cuda.stream(stream):
        # cuda to cpu
        d2h_t0 = time.perf_counter()
        for (
            module_to_cpu,
            module_to_cuda,
            cuda_data_view,
            cpu_data_view,
        ) in weight_swap_jobs:
            cuda_data_view.record_stream(stream)
            module_to_cpu.weight.data = cuda_data_view.data.to("cpu", non_blocking=True)

        stream.synchronize()
        timings["d2h_ms"] = (time.perf_counter() - d2h_t0) * 1000.0

        # cpu to cuda
        h2d_t0 = time.perf_counter()
        for (
            module_to_cpu,
            module_to_cuda,
            cuda_data_view,
            cpu_data_view,
        ) in weight_swap_jobs:
            cuda_data_view.copy_(module_to_cuda.weight.data, non_blocking=True)
            module_to_cuda.weight.data = cuda_data_view

    stream.synchronize()
    timings["h2d_ms"] = (time.perf_counter() - h2d_t0) * 1000.0
    torch.cuda.current_stream().synchronize()  # this prevents the illegal loss value
    return timings


def swap_weight_devices_no_cuda(
    device: torch.device, layer_to_cpu: nn.Module, layer_to_cuda: nn.Module
) -> dict[str, float]:
    """
    not tested
    """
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


_SwapPlanEntry = Tuple[str, _CpuMaster, _CpuMaster, torch.dtype, torch.dtype]
# 第三元组 nf4_jobs: Params4bit master (NF4 量化权重), 不能进 slab/foreach 路径
# (.data 赋值会丢 quant_state), 走独立整体搬运循环. 见 docs/proposal/krea2_nf4_blockswap.md.
_SwapPlan = tuple[tuple[_SwapPlanEntry, ...], tuple[str, ...], tuple[_SwapPlanEntry, ...], tuple[tuple[str, _CpuMaster, torch.dtype], ...], tuple[tuple[str, _CpuMaster], ...]]
_SwapSlabView = Tuple[int, int, Tuple[int, ...], torch.dtype]
_SwapSlabPlan = tuple[tuple[tuple[str, _SwapSlabView], ...], int]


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
        except Exception:
            return 0
    try:
        return int(getattr(master, "nbytes", 0) or 0)
    except Exception:
        return 0


class Offloader:
    """
    common offloading class
    """

    def __init__(
        self,
        num_blocks: int,
        blocks_to_swap: int,
        device: torch.device,
        debug: bool = False,
        profile_jsonl: Optional[Union[str, BlockSwapProfiler]] = None,
        transfer_dtype: Optional[str] = None,
        restore_mode: Optional[str] = None,
        int8_restore_mode: Optional[str] = None,
        int8_restore_chunk_rows: Optional[int] = None,
        int8_scope: Optional[str] = None,
        int8_staging_ring: Optional[int] = None,
        int8_dual_stream: Optional[bool] = None,
        disk_slab_dir: Optional[str] = None,
        disk_ring_size: Optional[int] = None,
        disk_evict_page_cache: Optional[bool] = None,
        disk_source_path: Optional[str] = None,
        disk_container_attr: str = "blocks",
    ):
        self.num_blocks = num_blocks
        self.blocks_to_swap = blocks_to_swap
        self.device = device
        self.debug = debug
        self.transfer_dtype = normalize_block_swap_transfer_dtype(transfer_dtype)
        restore_mode = restore_mode or os.getenv("ANIMA_BLOCK_SWAP_RESTORE_MODE", "slab")
        self.restore_mode = normalize_block_swap_restore_mode(restore_mode)
        int8_restore_mode = int8_restore_mode or os.getenv(
            "ANIMA_BLOCK_SWAP_INT8_RESTORE_MODE",
            "fused",
        )
        self.int8_restore_mode = normalize_block_swap_int8_restore_mode(
            int8_restore_mode
        )
        int8_scope = int8_scope or os.getenv("ANIMA_BLOCK_SWAP_INT8_SCOPE", "all")
        self.int8_scope = normalize_block_swap_int8_scope(int8_scope)
        # Effective block-swap int8 combination, logged once below and recorded in
        # profile events so a user can paste one line and reproduce the run.
        self.int8_staging_ring = (
            resolve_block_swap_int8_staging_ring(int8_staging_ring)
            if self.transfer_dtype == "int8"
            else None
        )
        self.int8_dual_stream = (
            resolve_block_swap_int8_dual_stream(int8_dual_stream)
            if self.transfer_dtype == "int8"
            else None
        )
        self.int8_restore_chunk_rows = resolve_block_swap_int8_restore_chunk_rows(
            int8_restore_chunk_rows
        )
        if self.int8_dual_stream and self.int8_restore_mode != "fused":
            raise ValueError("block_swap_int8_dual_stream requires block_swap_int8_restore_mode=fused")

        self.thread_pool = ThreadPoolExecutor(max_workers=1)
        self.futures = {}
        self.cuda_available = device.type == "cuda"
        self.profiler = _resolve_profiler(profile_jsonl)
        self.profile_step = 0
        self._cpu_weight_masters: Optional[list[dict[str, _CpuMaster]]] = None
        self._cpu_weight_master_dtypes: Optional[list[dict[str, torch.dtype]]] = None
        self._cpu_weight_master_slabs: Optional[
            list[Optional[Union[torch.Tensor, Int8BlockSwapCpuSlab]]]
        ] = None
        self._cpu_weight_master_slab_plans: Optional[
            list[Optional[dict[str, _SwapSlabView]]]
        ] = None
        self._block_module_maps: list[Optional[dict[str, nn.Module]]] = [
            None for _ in range(num_blocks)
        ]
        self._mixed_representation_slots = MixedRepresentationSlots()
        self._swap_plan_cache: dict[tuple[int, int], _SwapPlan] = {}
        self._swap_slab_plan_cache: dict[tuple[int, int], _SwapSlabPlan] = {}
        self._swap_gpu_slab_cache: dict[
            int, tuple[torch.Tensor, tuple[tuple[str, torch.Tensor], ...]]
        ] = {}
        self._swap_gpu_slab_plan_cache: dict[int, tuple[tuple[str, _SwapSlabView], ...]] = {}
        self._swap_gpu_scale_slab_cache: dict[int, torch.Tensor] = {}
        self._int8_resident_materialized: set[int] = set()
        # A slab slot follows its physical GPU storage as blocks rotate through
        # it. Logical block indices stop matching ``idx % slot_count`` after a
        # forward-only wrap when num_blocks is not divisible by slot_count.
        self._slab_slot_by_block: dict[int, int] = {}
        self._copy_stream: Optional[Any] = None
        # Per-slot copy streams let multiple in-flight H2D restores run on
        # independent streams instead of queueing on one. Keyed by slot id.
        self._copy_streams: dict[int, Any] = {}
        # int8_restore_mode=fused: per-slot static staging (payload, scale).
        self._int8_fused_staging: dict[Any, tuple[Any, Any, Any]] = {}
        self._int8_fused_staging_event: Optional[Any] = None
        # 0 = one staging buffer per slot; N >= 1 = N buffers shared by all slots.
        self._int8_staging_ring_size = (
            self.int8_staging_ring
            if self.int8_staging_ring is not None
            else _DEFAULT_BLOCK_SWAP_INT8_STAGING_RING
        )
        # Experimental: split the H2D (pure DMA) and the fused dequant (SM kernel)
        # onto two streams so the next tensor's H2D never waits behind the
        # previous tensor's SM work (head-of-line blocking, see
        # docs/findings/moss_image_int8_blockswap_diagnosis_20261018.md 3.1/3.5).
        self._int8_dual_stream_enabled = bool(self.int8_dual_stream)
        self._int8_dma_stream: Optional[Any] = None
        self._int8_dequant_stream: Optional[Any] = None
        self._int8_dual_buffers: Optional[list[Any]] = None
        self._int8_dual_payload = 0
        self._int8_dual_rows = 0
        self._int8_dequant_done_event: Optional[Any] = None
        # Forward prefetch lead (blocks ahead to begin H2D restore). See
        # docs/findings/blockswap_baseline_20260806.md — bf16 transfer slightly
        # exceeds single-block compute on RTX 3080, so depth 2 hides it.
        self._prefetch_depth = _block_swap_prefetch_depth()
        self._timing_event_pool: list[Any] = []
        self._marker_event_pool: list[Any] = []
        self._event_pool_lock = threading.Lock()
        self._pending_profile_events: list[dict[str, Any]] = []
        self._pending_profile_lock = threading.Lock()
        self._profile_poller_stop = threading.Event()
        self._profile_poller: Optional[threading.Thread] = None
        self._profile_poll_interval_s = _block_swap_profile_poll_interval_s()
        self._profile_gpu_wait_timing = _env_flag(
            "ANIMA_BLOCK_SWAP_PROFILE_GPU_WAIT", default=False
        )
        self._slot_assignments: dict[int, dict[str, Any]] = {}
        self._frozen_weight_bytes_by_block: list[int] = [0 for _ in range(num_blocks)]
        self._bf16_weight_bytes_by_block: list[int] = [0 for _ in range(num_blocks)]
        self._fp8_weight_bytes_by_block: list[int] = [0 for _ in range(num_blocks)]
        self._fp8_max_abs_by_block: list[float] = [0.0 for _ in range(num_blocks)]
        self._fp8_max_abs_error_by_block: list[float] = [0.0 for _ in range(num_blocks)]
        self._fp8_mean_abs_error_by_block: list[float] = [0.0 for _ in range(num_blocks)]
        self._fp8_relative_l2_by_block: list[float] = [0.0 for _ in range(num_blocks)]
        self._fp8_saturated_tensors = 0
        self._int8_weight_bytes_by_block: list[int] = [0 for _ in range(num_blocks)]
        self._int8_max_abs_by_block: list[float] = [0.0 for _ in range(num_blocks)]
        self._int8_max_abs_error_by_block: list[float] = [0.0 for _ in range(num_blocks)]
        self._int8_mean_abs_error_by_block: list[float] = [0.0 for _ in range(num_blocks)]
        self._int8_relative_l2_by_block: list[float] = [0.0 for _ in range(num_blocks)]
        self._int8_saturated_tensors = 0
        self._int8_quantized_tensors = 0
        self._frozen_weight_master_bytes = 0
        self._bf16_master_bytes = 0
        self._fp8_master_bytes = 0
        self._int8_master_bytes = 0
        self._reported_weight_masters = False
        from library.runtime.block_swap_disk_slab import maybe_create_disk_slab_store
        self._disk_slab_store = maybe_create_disk_slab_store(
            disk_slab_dir=disk_slab_dir,
            disk_ring_size=disk_ring_size,
            disk_evict_page_cache=disk_evict_page_cache,
            restore_mode=self.restore_mode,
            transfer_dtype=self.transfer_dtype,
            pin_memory=self.cuda_available,
            disk_source_path=disk_source_path,
            disk_container_attr=disk_container_attr,
        )

    def _ensure_cpu_weight_masters(
        self, blocks: Union[list[nn.Module], nn.ModuleList]
    ) -> None:
        if self._cpu_weight_masters is not None:
            return

        pin_memory = self.cuda_available
        master_pin = pin_memory and self._disk_slab_store is None
        masters: list[dict[str, _CpuMaster]] = []
        master_dtypes: list[dict[str, torch.dtype]] = []
        master_slabs: list[Optional[torch.Tensor]] = []
        master_slab_plans: list[Optional[dict[str, _SwapSlabView]]] = []
        bytes_by_block: list[int] = []
        bf16_bytes_by_block: list[int] = []
        fp8_bytes_by_block: list[int] = []
        int8_bytes_by_block: list[int] = []
        fp8_max_abs_by_block: list[float] = []
        fp8_max_abs_error_by_block: list[float] = []
        fp8_mean_abs_error_by_block: list[float] = []
        fp8_relative_l2_by_block: list[float] = []
        int8_max_abs_by_block: list[float] = []
        int8_max_abs_error_by_block: list[float] = []
        int8_mean_abs_error_by_block: list[float] = []
        int8_relative_l2_by_block: list[float] = []
        total_bytes = 0
        total_bf16_bytes = 0
        total_fp8_bytes = 0
        total_int8_bytes = 0
        fp8_saturated_tensors = 0
        int8_saturated_tensors = 0
        int8_quantized_tensors = 0
        from .block_swap_sparse_masters import participating_blocks, uses_sparse_masters

        active = participating_blocks(len(blocks), self.blocks_to_swap)
        sparse = uses_sparse_masters(self)
        for block_index, block in enumerate(blocks):
            block_masters: dict[str, _CpuMaster] = {}
            block_dtypes: dict[str, torch.dtype] = {}
            block_bytes = 0
            block_bf16_bytes = 0
            block_fp8_bytes = 0
            block_int8_bytes = 0
            block_max_abs = 0.0
            block_max_abs_error = 0.0
            block_mean_abs_errors: list[float] = []
            block_relative_l2s: list[float] = []
            block_int8_max_abs = 0.0
            block_int8_max_abs_error = 0.0
            block_int8_mean_abs_errors: list[float] = []
            block_int8_relative_l2s: list[float] = []
            modules = block.named_modules() if not sparse or block_index in active else ()
            for name, module in modules:
                weight = getattr(module, "weight", None)
                if weight is None or not _can_swap_frozen_weight_to_cpu(module):
                    continue
                master, stats = _capture_cpu_master(
                    weight if is_params4bit_weight(weight) else weight.data,
                    module_name=name,
                    pin_memory=master_pin,
                    transfer_dtype=self.transfer_dtype,
                    int8_scope=self.int8_scope,
                )
                block_masters[name] = master
                block_dtypes[name] = weight.data.dtype
                stored_bytes = int(stats["stored_bytes"])
                source_bytes = int(stats["source_bytes"])
                fp8_bytes = stored_bytes if self.transfer_dtype == "fp8_e4m3" else 0
                is_int8_quantized = bool(stats["int8_quantized"])
                int8_bytes = stored_bytes if is_int8_quantized else 0
                block_bytes += stored_bytes
                block_bf16_bytes += source_bytes
                block_fp8_bytes += fp8_bytes
                block_int8_bytes += int8_bytes
                if self.transfer_dtype == "fp8_e4m3":
                    block_max_abs = max(block_max_abs, float(stats["max_abs"]))
                    block_max_abs_error = max(
                        block_max_abs_error, float(stats["max_abs_error"])
                    )
                    block_mean_abs_errors.append(float(stats["mean_abs_error"]))
                    block_relative_l2s.append(float(stats["relative_l2"]))
                    fp8_saturated_tensors += int(stats["saturated"])
                if is_int8_quantized:
                    block_int8_max_abs = max(block_int8_max_abs, float(stats["max_abs"]))
                    block_int8_max_abs_error = max(
                        block_int8_max_abs_error, float(stats["max_abs_error"])
                    )
                    block_int8_mean_abs_errors.append(float(stats["mean_abs_error"]))
                    block_int8_relative_l2s.append(float(stats["relative_l2"]))
                    int8_saturated_tensors += int(stats["saturated"])
                    int8_quantized_tensors += 1
            block_masters, block_master_slab, block_master_slab_plan = self._pack_cpu_master_block(
                block_masters,
                pin_memory=master_pin,
                block_index=block_index,
            )
            _bind_captured_cpu_weights(
                block,
                block_masters,
                use_int8_master=self.device.type == "cuda",
                park_disk_refs=block_index >= max(0, self.num_blocks - self.blocks_to_swap),
            )
            masters.append(block_masters)
            master_dtypes.append(block_dtypes)
            master_slabs.append(block_master_slab)
            master_slab_plans.append(block_master_slab_plan)
            bytes_by_block.append(block_bytes)
            bf16_bytes_by_block.append(block_bf16_bytes)
            fp8_bytes_by_block.append(block_fp8_bytes)
            int8_bytes_by_block.append(block_int8_bytes)
            fp8_max_abs_by_block.append(block_max_abs)
            fp8_max_abs_error_by_block.append(block_max_abs_error)
            fp8_mean_abs_error_by_block.append(
                sum(block_mean_abs_errors) / len(block_mean_abs_errors)
                if block_mean_abs_errors
                else 0.0
            )
            fp8_relative_l2_by_block.append(
                sum(block_relative_l2s) / len(block_relative_l2s)
                if block_relative_l2s
                else 0.0
            )
            int8_max_abs_by_block.append(block_int8_max_abs)
            int8_max_abs_error_by_block.append(block_int8_max_abs_error)
            int8_mean_abs_error_by_block.append(
                sum(block_int8_mean_abs_errors) / len(block_int8_mean_abs_errors)
                if block_int8_mean_abs_errors
                else 0.0
            )
            int8_relative_l2_by_block.append(
                sum(block_int8_relative_l2s) / len(block_int8_relative_l2s)
                if block_int8_relative_l2s
                else 0.0
            )
            total_bytes += block_bytes
            total_bf16_bytes += block_bf16_bytes
            total_fp8_bytes += block_fp8_bytes
            total_int8_bytes += block_int8_bytes

        self._cpu_weight_masters = masters
        self._cpu_weight_master_dtypes = master_dtypes
        self._cpu_weight_master_slabs = master_slabs
        self._cpu_weight_master_slab_plans = master_slab_plans
        self._ensure_block_module_maps(blocks)
        self._frozen_weight_bytes_by_block = bytes_by_block
        self._bf16_weight_bytes_by_block = bf16_bytes_by_block
        self._fp8_weight_bytes_by_block = fp8_bytes_by_block
        self._fp8_max_abs_by_block = fp8_max_abs_by_block
        self._fp8_max_abs_error_by_block = fp8_max_abs_error_by_block
        self._fp8_mean_abs_error_by_block = fp8_mean_abs_error_by_block
        self._fp8_relative_l2_by_block = fp8_relative_l2_by_block
        self._fp8_saturated_tensors = fp8_saturated_tensors
        self._int8_weight_bytes_by_block = int8_bytes_by_block
        self._int8_max_abs_by_block = int8_max_abs_by_block
        self._int8_max_abs_error_by_block = int8_max_abs_error_by_block
        self._int8_mean_abs_error_by_block = int8_mean_abs_error_by_block
        self._int8_relative_l2_by_block = int8_relative_l2_by_block
        self._int8_saturated_tensors = int8_saturated_tensors
        self._int8_quantized_tensors = int8_quantized_tensors
        self._frozen_weight_master_bytes = total_bytes
        self._bf16_master_bytes = total_bf16_bytes
        self._fp8_master_bytes = total_fp8_bytes
        self._int8_master_bytes = total_int8_bytes
        if not self._reported_weight_masters:
            logger.info(
                "Block swap frozen CPU masters prepared: "
                f"{total_bytes / (1024 ** 3):.2f} GiB across {len(blocks)} blocks "
                f"(transfer_dtype={self.transfer_dtype})"
            )
            logger.info(self.describe_block_swap_config())
            if self._disk_slab_store is not None:
                ds = self._disk_slab_store.stats()
                logger.info(
                    "Block-swap DiskSlabStore ready: blocks=%s (zero_write=%s, temp_file=%s, temp_bytes=%.2f GiB)",
                    ds["blocks_registered"],
                    ds["zero_write_blocks"],
                    ds["temp_file_blocks"],
                    ds["disk_file_bytes"] / (1024 ** 3),
                )
            self._reported_weight_masters = True
        if self.profiler is not None:
            self.profiler.write(
                {
                    "ev": "block_swap_config",
                    "step": self.profile_step,
                    "num_blocks": self.num_blocks,
                    "blocks_to_swap": self.blocks_to_swap,
                    "transfer_dtype": self.transfer_dtype,
                    "restore_mode": self.restore_mode,
                    "int8_restore_mode": self.int8_restore_mode,
                    "int8_restore_chunk_rows": self.int8_restore_chunk_rows,
                    "int8_scope": self.int8_scope,
                    "int8_staging_ring": self.int8_staging_ring,
                    "int8_dual_stream": self.int8_dual_stream,
                    "frozen_weight_master_bytes": total_bytes,
                    "frozen_weight_bytes_by_block": bytes_by_block,
                    "bf16_master_bytes": total_bf16_bytes,
                    "bf16_weight_bytes_by_block": bf16_bytes_by_block,
                    "fp8_master_bytes": total_fp8_bytes,
                    "fp8_weight_bytes_by_block": fp8_bytes_by_block,
                    "fp8_saturated_tensors": fp8_saturated_tensors,
                    "fp8_max_abs_by_block": fp8_max_abs_by_block,
                    "fp8_max_abs_error_by_block": fp8_max_abs_error_by_block,
                    "fp8_mean_abs_error_by_block": fp8_mean_abs_error_by_block,
                    "fp8_relative_l2_by_block": fp8_relative_l2_by_block,
                    "int8_master_bytes": total_int8_bytes,
                    "int8_weight_bytes_by_block": int8_bytes_by_block,
                    "int8_quantized_tensors": int8_quantized_tensors,
                    "int8_saturated_tensors": int8_saturated_tensors,
                    "int8_max_abs_by_block": int8_max_abs_by_block,
                    "int8_max_abs_error_by_block": int8_max_abs_error_by_block,
                    "int8_mean_abs_error_by_block": int8_mean_abs_error_by_block,
                    "int8_relative_l2_by_block": int8_relative_l2_by_block,
                    "h2d_only": True,
                }
            )

    def _get_block_module_map(
        self, block_idx: int, block: nn.Module
    ) -> dict[str, nn.Module]:
        modules = self._block_module_maps[block_idx]
        if modules is None:
            modules = {name: module for name, module in block.named_modules()}
            self._block_module_maps[block_idx] = modules
        return modules

    def _ensure_block_module_maps(
        self, blocks: Union[list[nn.Module], nn.ModuleList]
    ) -> None:
        for block_idx, block in enumerate(blocks):
            self._get_block_module_map(block_idx, block)

    def _pack_cpu_master_block(
        self,
        block_masters: dict[str, _CpuMaster],
        *,
        pin_memory: bool,
        block_index: Optional[int] = None,
    ) -> tuple[
        dict[str, _CpuMaster],
        Optional[torch.Tensor],
        Optional[dict[str, _SwapSlabView]],
    ]:
        if not block_masters:
            return block_masters, None, None
        if any(isinstance(master, Params4bitBlockSwapCpuMaster) for master in block_masters.values()):
            return block_masters, None, None
        int8_masters = {
            name: master
            for name, master in block_masters.items()
            if isinstance(master, Int8BlockSwapCpuMaster)
        }
        if int8_masters:
            q_numel = sum(master.numel for master in int8_masters.values())
            scale_numel = sum(int(master.scale.numel()) for master in int8_masters.values())
            try:
                quantized_slab = torch.empty(
                    q_numel, dtype=torch.int8, pin_memory=pin_memory
                )
                scale_slab = torch.empty(
                    scale_numel, dtype=torch.float32, pin_memory=pin_memory
                )
            except RuntimeError:
                quantized_slab = torch.empty(q_numel, dtype=torch.int8)
                scale_slab = torch.empty(scale_numel, dtype=torch.float32)
            plan: dict[str, tuple[int, int, tuple[int, ...], int, int]] = {}
            q_offset = 0
            scale_offset = 0
            for name, master in int8_masters.items():
                numel = master.numel
                rows = int(master.shape[0])
                quantized_view = quantized_slab.narrow(0, q_offset, numel).view(master.shape)
                scale_view = scale_slab.narrow(0, scale_offset, rows)
                quantized_view.copy_(master.quantized, non_blocking=False)
                scale_view.copy_(master.scale.view(-1), non_blocking=False)
                block_masters[name] = Int8BlockSwapCpuMaster(
                    quantized=quantized_view,
                    scale=scale_view,
                    shape=master.shape,
                )
                plan[name] = (q_offset, numel, master.shape, scale_offset, rows)
                q_offset += numel
                scale_offset += rows
            return block_masters, Int8BlockSwapCpuSlab(quantized_slab, scale_slab, plan), None
        dtypes = {tensor.dtype for tensor in block_masters.values()}
        if len(dtypes) != 1:
            return block_masters, None, None
        if self._disk_slab_store is not None and block_index is not None:
            source_res = self._disk_slab_store.try_register_source_block(
                block_index, block_masters
            )
            if source_res is not None:
                return source_res[0], None, source_res[1]
        slab_dtype = next(iter(dtypes))
        ordered = tuple(block_masters.items())
        slab_numel = sum(int(tensor.numel()) for _, tensor in ordered)
        slab = torch.empty(slab_numel, dtype=slab_dtype, pin_memory=pin_memory)
        slab_plan: dict[str, _SwapSlabView] = {}
        slab_views: dict[str, torch.Tensor] = {}
        offset = 0
        for name, tensor in ordered:
            flat_numel = int(tensor.numel())
            slab[offset : offset + flat_numel].copy_(tensor.view(-1), non_blocking=False)
            slab_plan[name] = (
                offset,
                flat_numel,
                tuple(int(dim) for dim in tensor.shape),
                tensor.dtype,
            )
            slab_views[name] = slab.narrow(0, offset, flat_numel).view(tensor.shape)
            offset += flat_numel
        if (
            self._disk_slab_store is not None
            and block_index is not None
            and self._disk_slab_store.register_block(block_index, slab)
        ):
            from library.runtime.block_swap_disk_slab import DiskSlabMasterRef
            refs = {
                name: DiskSlabMasterRef(block_index, off, numel, shape, dt)
                for name, (off, numel, shape, dt) in slab_plan.items()
            }
            return refs, None, slab_plan
        return slab_views, slab, slab_plan

    def _warm_swap_plan_cache(
        self, blocks: Union[list[nn.Module], nn.ModuleList]
    ) -> None:
        if self._cpu_weight_masters is None or self._cpu_weight_master_dtypes is None:
            return
        first_swapped_block = self.num_blocks - self.blocks_to_swap
        if first_swapped_block <= 0:
            return
        for block_idx_to_cpu in range(first_swapped_block):
            block_idx_to_cuda = first_swapped_block + block_idx_to_cpu
            if block_idx_to_cuda >= self.num_blocks:
                break
            self._get_swap_plan(
                block_idx_to_cpu,
                blocks[block_idx_to_cpu],
                block_idx_to_cuda,
                blocks[block_idx_to_cuda],
                self._cpu_weight_masters[block_idx_to_cpu],
                self._cpu_weight_masters[block_idx_to_cuda],
                self._cpu_weight_master_dtypes[block_idx_to_cpu],
                self._cpu_weight_master_dtypes[block_idx_to_cuda],
            )

    def _build_swap_plan(
        self,
        block_idx_to_cpu: int,
        block_to_cpu: nn.Module,
        block_idx_to_cuda: int,
        block_to_cuda: nn.Module,
        source_masters: dict[str, _CpuMaster],
        target_masters: dict[str, _CpuMaster],
        source_dtypes: dict[str, torch.dtype],
        target_dtypes: dict[str, torch.dtype],
    ) -> _SwapPlan:
        modules_to_cpu = self._get_block_module_map(block_idx_to_cpu, block_to_cpu)
        modules_to_cuda = self._get_block_module_map(block_idx_to_cuda, block_to_cuda)
        swap_jobs: list[_SwapPlanEntry] = []
        fallback_names: list[str] = []
        nf4_jobs: list[_SwapPlanEntry] = []
        restore_only_jobs: list[tuple[str, _CpuMaster, torch.dtype]] = []
        for module_name, module_to_cuda in modules_to_cuda.items():
            weight = getattr(module_to_cuda, "weight", None)
            if weight is None:
                continue
            module_to_cpu = modules_to_cpu.get(module_name)
            source_master = source_masters.get(module_name)
            target_master = target_masters.get(module_name)
            source_dtype = source_dtypes.get(module_name)
            target_dtype = target_dtypes.get(module_name)
            if (
                module_to_cpu is not None
                and source_master is not None
                and target_master is not None
                and source_dtype is not None
                and target_dtype is not None
                and compatible_swap_shapes(
                    source_master, target_master, module_to_cpu, module_to_cuda
                )
            ):
                entry = (
                    module_name,
                    source_master,
                    target_master,
                    source_dtype,
                    target_dtype,
                )
                # NF4 (Params4bit) master 走独立搬运: Params4bit 是复合容器
                # (4-bit 码 + quant_state), 不能进 slab/foreach 的 .data 赋值
                # 路径 (会丢 quant_state, forward 崩). 见 docs/proposal/krea2_nf4_blockswap.md.
                if ((block_idx_to_cpu, module_name) in self._mixed_representation_slots.members
                    or isinstance(source_master, Params4bitBlockSwapCpuMaster) or isinstance(
                        target_master, Params4bitBlockSwapCpuMaster
                    )):
                    nf4_jobs.append(entry)
                else:
                    swap_jobs.append(entry)
            elif target_master is not None and target_dtype is not None:
                restore_only_jobs.append((module_name, target_master, target_dtype))
            elif weight is not None:
                fallback_names.append(module_name)
        matched = {entry[0] for entry in (*swap_jobs, *nf4_jobs)}
        retire_only_jobs = tuple((n, m) for n, m in source_masters.items() if n not in matched)
        return tuple(swap_jobs), tuple(fallback_names), tuple(nf4_jobs), tuple(restore_only_jobs), retire_only_jobs

    def _get_swap_plan(
        self,
        block_idx_to_cpu: int,
        block_to_cpu: nn.Module,
        block_idx_to_cuda: int,
        block_to_cuda: nn.Module,
        source_masters: dict[str, _CpuMaster],
        target_masters: dict[str, _CpuMaster],
        source_dtypes: dict[str, torch.dtype],
        target_dtypes: dict[str, torch.dtype],
    ) -> _SwapPlan:
        key = (block_idx_to_cpu, block_idx_to_cuda)
        plan = self._swap_plan_cache.get(key)
        if plan is None:
            plan = self._build_swap_plan(
                block_idx_to_cpu,
                block_to_cpu,
                block_idx_to_cuda,
                block_to_cuda,
                source_masters,
                target_masters,
                source_dtypes,
                target_dtypes,
            )
            self._swap_plan_cache[key] = plan
        return plan

    def _build_swap_slab_plan(self, swap_plan: _SwapPlan) -> _SwapSlabPlan:
        swap_plan = (*swap_plan, (), ()) if len(swap_plan) == 3 else swap_plan
        weight_swap_jobs, _, _nf4_jobs, _restore, _retire = swap_plan
        slab_entries: list[tuple[str, _SwapSlabView]] = []
        slab_numel = 0
        for module_name, _, target_master, _, target_dtype in weight_swap_jobs:
            if isinstance(target_master, Params4bitBlockSwapCpuMaster):
                # NF4 master 不进 slab (复合容器, 体积/shape 不匹配 bf16 slab).
                return (), 0
            flat_numel = (
                target_master.numel
                if isinstance(target_master, Int8BlockSwapCpuMaster)
                else int(target_master.numel())
            )
            slab_entries.append(
                (
                    module_name,
                    (
                        slab_numel,
                        flat_numel,
                        tuple(int(dim) for dim in target_master.shape),
                        target_dtype,
                    ),
                )
            )
            slab_numel += flat_numel
        return tuple(slab_entries), slab_numel

    def _get_swap_slab_plan(
        self,
        block_idx_to_cpu: int,
        block_idx_to_cuda: int,
        swap_plan: _SwapPlan,
    ) -> _SwapSlabPlan:
        key = (block_idx_to_cpu, block_idx_to_cuda)
        plan = self._swap_slab_plan_cache.get(key)
        if plan is None:
            plan = self._build_swap_slab_plan(swap_plan)
            self._swap_slab_plan_cache[key] = plan
        return plan

    def _get_cached_restore_slab(
        self,
        block_idx_to_cpu: int,
        block_idx_to_cuda: int,
        swap_plan: _SwapPlan,
        *,
        slot_id: Optional[int] = None,
    ) -> Optional[
        tuple[
            Union[torch.Tensor, Int8BlockSwapCpuSlab],
            torch.Tensor,
            tuple[tuple[str, torch.Tensor], ...],
        ]
    ]:
        if self.restore_mode != "slab":
            return None
        swap_plan = (*swap_plan, (), ()) if len(swap_plan) == 3 else swap_plan
        weight_swap_jobs, _fallback, _nf4_jobs, _restore, _retire = swap_plan
        if any(
            isinstance(source_master, Params4bitBlockSwapCpuMaster)
            or isinstance(target_master, Params4bitBlockSwapCpuMaster)
            for _, source_master, target_master, _, _ in weight_swap_jobs
        ):
            return None
        if self._cpu_weight_master_slabs is None or self._cpu_weight_master_slab_plans is None:
            return None
        cpu_slab = self._cpu_weight_master_slabs[block_idx_to_cuda]
        cpu_slab_plan = self._cpu_weight_master_slab_plans[block_idx_to_cuda]
        disk_backed = cpu_slab is None and self._disk_slab_store is not None and self._disk_slab_store.has_block(block_idx_to_cuda)
        if cpu_slab is None and not disk_backed:
            return None
        packed_int8 = isinstance(cpu_slab, Int8BlockSwapCpuSlab)
        if not packed_int8 and cpu_slab_plan is None:
            return None
        slot_count = self.num_blocks - self.blocks_to_swap
        if slot_count <= 0:
            return None
        if slot_id is None:
            slot_id = self._slab_slot_by_block.get(
                block_idx_to_cpu, block_idx_to_cpu % slot_count
            )
        slab_entries, slab_numel = self._get_swap_slab_plan(
            block_idx_to_cpu,
            block_idx_to_cuda,
            swap_plan,
        )
        if slab_numel <= 0:
            return None
        target_dtypes = {dtype for _, (_, _, _, dtype) in slab_entries}
        if len(target_dtypes) != 1:
            return None
        if not self._restore_slab_matches_jobs(cpu_slab, cpu_slab_plan, weight_swap_jobs):
            return None
        return self._cache_restore_views(
            slot_id, cpu_slab, cpu_slab_plan, slab_entries, slab_numel, next(iter(target_dtypes))
        )

    @staticmethod
    def _restore_slab_matches_jobs(cpu_slab, cpu_slab_plan, weight_swap_jobs) -> bool:
        packed_int8 = isinstance(cpu_slab, Int8BlockSwapCpuSlab)
        if packed_int8:
            target_names = {
                name
                for name, source_master, target_master, _, _ in weight_swap_jobs
                if isinstance(source_master, Int8BlockSwapCpuMaster)
                and isinstance(target_master, Int8BlockSwapCpuMaster)
            }
            if target_names != set(cpu_slab.plan):
                return False
            for module_name, (_q_offset, numel, shape, _scale_offset, _rows) in cpu_slab.plan.items():
                target_master = next(
                    (entry[2] for entry in weight_swap_jobs if entry[0] == module_name),
                    None,
                )
                if (
                    not isinstance(target_master, Int8BlockSwapCpuMaster)
                    or target_master.numel != numel
                    or target_master.shape != shape
                ):
                    return False
        else:
            job_names = {entry[0] for entry in weight_swap_jobs}
            if job_names != set(cpu_slab_plan):
                return False
            for module_name, _source_master, target_master, _source_dtype, target_dtype in weight_swap_jobs:
                cpu_view = cpu_slab_plan.get(module_name)
                if cpu_view is None:
                    return False
                _cpu_offset, cpu_numel, cpu_shape, cpu_dtype = cpu_view
                expected_numel = (
                    target_master.numel
                    if isinstance(target_master, Int8BlockSwapCpuMaster)
                    else int(target_master.numel())
                )
                if (
                    cpu_numel != expected_numel
                    or cpu_shape != tuple(int(dim) for dim in target_master.shape)
                    or cpu_dtype != target_dtype
                ):
                    return False
        return True

    def _cache_restore_views(self, slot_id, cpu_slab, cpu_slab_plan, slab_entries, slab_numel, slab_dtype):
        packed_int8 = isinstance(cpu_slab, Int8BlockSwapCpuSlab)
        cached = self._swap_gpu_slab_cache.get(slot_id)
        plan_items = (
            tuple((name, (off, n, sh, dt)) for name, (off, n, sh, dt) in cpu_slab_plan.items())
            if not packed_int8
            else slab_entries
        )
        total_numel = (
            sum(entry[1][1] for entry in plan_items)
            if not packed_int8
            else slab_numel
        )
        if cached is not None:
            gpu_slab, gpu_views = cached
            if gpu_slab.dtype == slab_dtype and int(gpu_slab.numel()) == total_numel:
                if packed_int8:
                    return cpu_slab, gpu_slab, gpu_views
                cached_plan = self._swap_gpu_slab_plan_cache.get(slot_id)
                if cached_plan == plan_items:
                    return cpu_slab, gpu_slab, gpu_views
                gpu_views = tuple(
                    (
                        module_name,
                        gpu_slab.narrow(0, offset, numel).view(shape),
                    )
                    for module_name, (offset, numel, shape, _dtype) in plan_items
                )
                self._swap_gpu_slab_cache[slot_id] = (gpu_slab, gpu_views)
                self._swap_gpu_slab_plan_cache[slot_id] = plan_items
                return cpu_slab, gpu_slab, gpu_views
        gpu_slab = torch.empty(total_numel, dtype=slab_dtype, device=self.device)
        gpu_views = tuple(
            (
                module_name,
                gpu_slab.narrow(0, offset, numel).view(shape),
            )
            for module_name, (offset, numel, shape, _dtype) in plan_items
        )
        self._swap_gpu_slab_cache[slot_id] = (gpu_slab, gpu_views)
        if not packed_int8:
            self._swap_gpu_slab_plan_cache[slot_id] = plan_items
        return cpu_slab, gpu_slab, gpu_views

    def _get_copy_stream(self) -> Any:
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(device=self.device)
        return self._copy_stream

    def _get_copy_stream_for_slot(self, slot_id: Optional[int]) -> Any:
        """Per-slot copy stream so parallel prefetches don't share one stream."""
        if slot_id is None:
            return self._get_copy_stream()
        stream = self._copy_streams.get(slot_id)
        if stream is None:
            stream = torch.cuda.Stream(device=self.device)
            self._copy_streams[slot_id] = stream
        return stream

    def _get_int8_fused_staging(self, slot_id, weight_swap_jobs):
        """Small ring of int8/scale staging buffers shared across swap slots.

        Per-slot buffers waste resident VRAM: 20 slots x 48 MiB measured
        +0.94 GiB allocated on CMP 50HX. A single buffer minimises VRAM but
        serialises restores through one event (+3.8% step time). The ring size
        (default 2, ANIMA_BLOCK_SWAP_INT8_STAGING_RING) keeps prefetch overlap
        while capping resident staging at ring x largest tensor.
        """
        max_payload = 0
        max_rows = 0
        for _name, _src, target_master, _sd, _td in weight_swap_jobs:
            if isinstance(target_master, Int8BlockSwapCpuMaster):
                max_payload = max(max_payload, int(target_master.quantized.numel()))
                max_rows = max(max_rows, int(target_master.scale.numel()))
        ring = self._int8_staging_ring_size
        # ring <= 0 keeps one buffer per swap slot (fastest, largest footprint);
        # ring >= 1 shares that many buffers across slots (event-gated).
        key = int(slot_id or 0) if ring <= 0 else int(slot_id or 0) % ring
        cached = self._int8_fused_staging.get(key)
        if cached is not None and cached[0].numel() >= max_payload and cached[1].numel() >= max_rows:
            return cached
        if max_payload == 0:
            return None, None, None
        if cached is None:
            staging = torch.empty(max_payload, dtype=torch.int8, device=self.device)
            scale_staging = torch.empty(max_rows, dtype=torch.float32, device=self.device)
        else:
            # Grow once to the largest observed payload; never shrink, so no
            # repeated free/allocate churn across slots.
            staging = torch.empty(max(max_payload, cached[0].numel()),
                                  dtype=torch.int8, device=self.device)
            scale_staging = torch.empty(max(max_rows, cached[1].numel()),
                                        dtype=torch.float32, device=self.device)
        event = torch.cuda.Event() if torch.cuda.is_available() else None
        self._int8_fused_staging[key] = (staging, scale_staging, event)
        return staging, scale_staging, event

    def _int8_dual_stream_buffers(self, weight_swap_jobs):
        """Two staging buffer pairs plus per-buffer DMA/dequant events."""
        if self._int8_dma_stream is None:
            self._int8_dma_stream = torch.cuda.Stream(device=self.device)
            self._int8_dequant_stream = torch.cuda.Stream(
                device=self.device, priority=-1
            )
        max_payload = 0
        max_rows = 0
        for _name, _src, target_master, _sd, _td in weight_swap_jobs:
            if isinstance(target_master, Int8BlockSwapCpuMaster):
                max_payload = max(max_payload, int(target_master.quantized.numel()))
                max_rows = max(max_rows, int(target_master.scale.numel()))
        if (
            self._int8_dual_buffers is None
            or self._int8_dual_payload < max_payload
            or self._int8_dual_rows < max_rows
        ):
            buffers = []
            for _ in range(2):
                quantized = torch.empty(max_payload, dtype=torch.int8, device=self.device)
                scale = torch.empty(max_rows, dtype=torch.float32, device=self.device)
                buffers.append(
                    (quantized, scale, torch.cuda.Event(), torch.cuda.Event())
                )
            self._int8_dual_buffers = buffers
            self._int8_dual_payload = max_payload
            self._int8_dual_rows = max_rows
        return self._int8_dual_buffers

    def _restore_int8_fused_dual_stream(
        self, cuda_dsts, weight_swap_jobs, stream, ready_event
    ) -> None:
        """Issue every H2D on a pure DMA stream and every dequant on a high-priority stream."""
        buffers = self._int8_dual_stream_buffers(weight_swap_jobs)
        dma_stream = self._int8_dma_stream
        dequant_stream = self._int8_dequant_stream
        if ready_event is not None:
            dequant_stream.wait_event(ready_event)
        for index, (dst, job) in enumerate(zip(cuda_dsts, weight_swap_jobs)):
            target_master = job[2]
            if not isinstance(target_master, Int8BlockSwapCpuMaster):
                continue
            quantized, scale, dma_ready, buffer_free = buffers[index % 2]
            rows = target_master.shape[0]
            cols = target_master.quantized.numel() // rows
            payload = target_master.quantized.numel()
            dma_stream.wait_event(buffer_free)
            with torch.cuda.stream(dma_stream):
                quantized_view = quantized[:payload]
                scale_view = scale[:rows]
                quantized_view.copy_(
                    target_master.quantized.reshape(-1), non_blocking=True
                )
                scale_view.copy_(target_master.scale, non_blocking=True)
                dma_ready.record(dma_stream)
            dequant_stream.wait_event(dma_ready)
            if not dst.is_contiguous():
                raise ValueError("int8 dual-stream restore target must be contiguous")
            with torch.cuda.stream(dequant_stream):
                torch.mul(
                    quantized_view.view(rows, cols),
                    scale_view.to(torch.float32)[:, None],
                    out=dst.view(rows, cols),
                )
                buffer_free.record(dequant_stream)
                dst.record_stream(dequant_stream)
        if self._int8_dequant_done_event is None:
            self._int8_dequant_done_event = torch.cuda.Event()
        self._int8_dequant_done_event.record(dequant_stream)
        # The caller records its own completion event on `stream`; ordering it
        # after the dequant stream keeps the compute stream waiting correctly.
        stream.wait_event(self._int8_dequant_done_event)

    def describe_block_swap_config(self) -> str:
        """One-line effective block-swap configuration for logs and bug reports."""
        parts = [
            f"swap={self.blocks_to_swap}",
            f"transfer_dtype={self.transfer_dtype}",
            f"restore_mode={self.restore_mode}",
        ]
        if self.transfer_dtype == "int8":
            ring = self.int8_staging_ring
            if ring is None:
                ring_desc = "n/a"
            elif ring <= 0:
                ring_desc = f"{self.blocks_to_swap} x 48 MiB (per slot)"
            else:
                ring_desc = f"{ring} x 48 MiB"
            parts.append(f"int8_restore_mode={self.int8_restore_mode}")
            parts.append(f"int8_scope={self.int8_scope}")
            parts.append(f"staging_ring={ring} ({ring_desc})")
            parts.append(f"dual_stream={bool(self.int8_dual_stream)}")
            if self.int8_restore_mode == "reuse_storage":
                parts.append(f"chunk_rows={self.int8_restore_chunk_rows}")
        return "[BlockSwap] " + ", ".join(parts)

    def _acquire_cuda_event(self, *, enable_timing: bool) -> Any:
        with self._event_pool_lock:
            pool = self._timing_event_pool if enable_timing else self._marker_event_pool
            if pool:
                return pool.pop()
        return torch.cuda.Event(enable_timing=enable_timing)

    def _release_cuda_event(self, event: Optional[Any], *, enable_timing: bool) -> None:
        if event is None:
            return
        with self._event_pool_lock:
            pool = self._timing_event_pool if enable_timing else self._marker_event_pool
            pool.append(event)

    def _event_is_ready(self, event: Optional[Any]) -> bool:
        if event is None:
            return True
        query = getattr(event, "query", None)
        if callable(query):
            try:
                return bool(query())
            except (MemoryError, torch.cuda.OutOfMemoryError):
                raise
            except Exception:
                return False
        return False

    def _swap_slot_count(self) -> int:
        if self.blocks_to_swap is None:
            return 0
        return max(0, int(self.num_blocks) - int(self.blocks_to_swap))

    def _swap_slot_id(self, block_idx_to_cpu: int) -> Optional[int]:
        slot_count = self._swap_slot_count()
        if slot_count <= 0:
            return None
        if self.restore_mode == "slab":
            owned_slot = self._slab_slot_by_block.get(int(block_idx_to_cpu))
            if owned_slot is not None:
                return owned_slot
        return int(block_idx_to_cpu) % slot_count

    def _reset_slab_slot_ownership(self) -> None:
        self._slab_slot_by_block = {}
        if self.restore_mode != "slab":
            return
        self._slab_slot_by_block = {
            block_idx: block_idx for block_idx in range(self._swap_slot_count())
        }

    def _transfer_slab_slot_ownership(
        self,
        block_idx_to_cpu: int,
        block_idx_to_cuda: int,
        slot_id: Optional[int],
    ) -> None:
        if self.restore_mode != "slab" or slot_id is None:
            return
        self._slab_slot_by_block.pop(int(block_idx_to_cpu), None)
        self._slab_slot_by_block.pop(int(block_idx_to_cuda), None)
        self._slab_slot_by_block[int(block_idx_to_cuda)] = slot_id

    def _estimate_swap_bytes(self, block_idx_to_cpu: int, block_idx_to_cuda: int) -> int:
        """H2D payload of a retire+restore job, from the cached swap plan.

        The retire itself copies nothing back when the CPU master already holds
        the frozen weights, so this is the bytes that actually cross PCIe.
        """
        plan = self._swap_plan_cache.get((block_idx_to_cpu, block_idx_to_cuda))
        if plan is None:
            return 0
        weight_jobs, _fallback, nf4_jobs, restore_only_jobs, _retire = plan
        total = 0
        for _name, _source, target, _source_dtype, _target_dtype in weight_jobs:
            total += _master_stored_nbytes(target)
        for _name, _source, target, _source_dtype, _target_dtype in nf4_jobs:
            total += _master_stored_nbytes(target)
        total += sum(_master_stored_nbytes(target) for _, target, _dtype in restore_only_jobs)
        return int(total)

    def _prefetch_lead_blocks(
        self,
        *,
        phase: str,
        block_idx_to_cpu: int,
        block_idx_to_cuda: int,
    ) -> Optional[int]:
        if self.num_blocks <= 0:
            return None
        if str(phase or "").startswith("backward"):
            return max(0, int(block_idx_to_cpu) - int(block_idx_to_cuda))
        return (int(block_idx_to_cuda) - int(block_idx_to_cpu)) % int(self.num_blocks)

    def _ensure_profile_poller(self) -> None:
        if self.profiler is None or not self.cuda_available:
            return
        if self._profile_poller is not None and self._profile_poller.is_alive():
            return
        self._profile_poller_stop.clear()

        def _poll() -> None:
            while not self._profile_poller_stop.is_set():
                try:
                    self.flush_profile_events(blocking=False)
                except (MemoryError, torch.cuda.OutOfMemoryError):
                    raise
                except Exception as exc:
                    _log_profile_failure("Block swap profile poller failed, retrying", exc)
                self._profile_poller_stop.wait(self._profile_poll_interval_s)

        self._profile_poller = threading.Thread(
            target=_poll,
            name="anima-block-swap-profile",
            daemon=True,
        )
        self._profile_poller.start()

    def _stop_profile_poller(self) -> None:
        thread = self._profile_poller
        if thread is None:
            return
        self._profile_poller_stop.set()
        thread.join(timeout=0.2)
        self._profile_poller = None

    def _build_profile_wait_event(
        self,
        *,
        phase: str,
        meta: dict[str, Any],
        timings: dict[str, Any],
        enqueued_at: Optional[float],
        wait_requested_at: float,
        wait_returned_at: float,
    ) -> dict[str, Any]:
        host_wait_ms = max(0.0, (wait_returned_at - wait_requested_at) * 1000.0)
        gpu_wait_ms = float(timings.get("gpu_wait_ms", 0.0))
        wait_ms = host_wait_ms + gpu_wait_ms
        ready_at = wait_requested_at + (wait_ms / 1000.0)
        timings["transfer_ms"] = float(timings.get("event_wait_ms", 0.0)) + float(
            timings.get("h2d_ms", 0.0)
        )
        queued_at = meta.get("queued_at")
        submit_lag_ms = (
            max(0.0, (ready_at - queued_at) * 1000.0) if queued_at is not None else 0.0
        )
        host_queue_ms = 0.0
        enqueue_to_ready_ms = 0.0
        submit_to_enqueue_ms = 0.0
        prefetch_runway_ms = 0.0
        enqueue_to_wait_ms = 0.0
        estimated_ready_slack_ms = 0.0
        if queued_at is not None and enqueued_at is not None:
            submit_to_enqueue_ms = max(0.0, (enqueued_at - queued_at) * 1000.0)
            host_queue_ms = max(
                0.0,
                submit_to_enqueue_ms - float(timings.get("enqueue_ms", 0.0)),
            )
            enqueue_to_ready_ms = max(0.0, (ready_at - enqueued_at) * 1000.0)
            enqueue_to_wait_ms = max(0.0, (wait_requested_at - enqueued_at) * 1000.0)
            estimated_ready_slack_ms = max(
                0.0,
                enqueue_to_wait_ms - float(timings.get("transfer_ms", 0.0)),
            )
        if queued_at is not None:
            prefetch_runway_ms = max(0.0, (wait_requested_at - queued_at) * 1000.0)
        return {
            "ev": "block_swap",
            "phase": phase or meta.get("phase") or "",
            "submit_phase": meta.get("phase") or "",
            "step": meta.get("step"),
            "block_idx": meta.get("block_idx"),
            "block_idx_to_cpu": meta.get("block_idx_to_cpu"),
            "slot_id": meta.get("slot_id"),
            "slot_count": meta.get("slot_count"),
            "submit_trigger_block_idx": meta.get("submit_trigger_block_idx"),
            "wait_trigger_block_idx": meta.get("wait_trigger_block_idx"),
            "prefetch_lead_blocks": meta.get("prefetch_lead_blocks"),
            "slot_previous_block_idx": meta.get("slot_previous_block_idx"),
            "slot_previous_step": meta.get("slot_previous_step"),
            "slot_previous_phase": meta.get("slot_previous_phase"),
            "slot_reuse_age_ms": float(meta.get("slot_reuse_age_ms") or 0.0),
            "slot_current_age_ms": prefetch_runway_ms,
            "transfer_dtype": self.transfer_dtype,
            "int8_scope": self.int8_scope,
            "wait_ms": wait_ms,
            "host_wait_ms": host_wait_ms,
            "gpu_wait_ms": gpu_wait_ms,
            "h2d_ms": float(timings.get("h2d_ms", 0.0)),
            "d2h_ms": float(timings.get("d2h_ms", 0.0)),
            "h2d_bytes": int(timings.get("h2d_bytes", 0) or 0),
            "d2h_bytes": int(timings.get("d2h_bytes", 0) or 0),
            "event_wait_ms": float(timings.get("event_wait_ms", 0.0)),
            "transfer_ms": float(timings.get("transfer_ms", 0.0)),
            "enqueue_ms": float(timings.get("enqueue_ms", 0.0)),
            "host_queue_ms": host_queue_ms,
            "submit_to_enqueue_ms": submit_to_enqueue_ms,
            "prefetch_runway_ms": prefetch_runway_ms,
            "enqueue_to_wait_ms": enqueue_to_wait_ms,
            "estimated_ready_slack_ms": estimated_ready_slack_ms,
            "enqueue_to_ready_ms": enqueue_to_ready_ms,
            "submit_lag_ms": submit_lag_ms,
            "queued_at": queued_at,
            "enqueued_at": enqueued_at,
            "wait_requested_at": wait_requested_at,
            "wait_returned_at": wait_returned_at,
            "ready_at": ready_at,
            "waited_at": time.time(),
        }

    def _queue_profile_wait_event(
        self,
        *,
        phase: str,
        meta: dict[str, Any],
        timings: dict[str, Any],
        enqueued_at: Optional[float],
        wait_requested_at: float,
        wait_returned_at: float,
    ) -> None:
        ready_event = timings.get("_ready_event")
        start_event = timings.get("_h2d_start_event")
        end_event = timings.get("_h2d_end_event")
        wait_start_event = timings.get("_wait_start_event")
        wait_end_event = timings.get("_wait_end_event")
        if end_event is None:
            self.profiler.write(
                self._build_profile_wait_event(
                    phase=phase,
                    meta=meta,
                    timings=timings,
                    enqueued_at=enqueued_at,
                    wait_requested_at=wait_requested_at,
                    wait_returned_at=wait_returned_at,
                )
            )
            return
        self._ensure_profile_poller()
        with self._pending_profile_lock:
            self._pending_profile_events.append(
                {
                    "phase": phase,
                    "meta": dict(meta),
                    "timings": timings,
                    "enqueued_at": enqueued_at,
                    "wait_requested_at": wait_requested_at,
                    "wait_returned_at": wait_returned_at,
                    "ready_event": ready_event,
                    "start_event": start_event,
                    "end_event": end_event,
                    "wait_start_event": wait_start_event,
                    "wait_end_event": wait_end_event,
                }
            )

    def flush_profile_events(self, *, blocking: bool = False) -> None:
        if self.profiler is None:
            return
        sleep_s = 0.001
        while True:
            with self._pending_profile_lock:
                pending = self._pending_profile_events
                self._pending_profile_events = []
            if not pending:
                return

            still_pending: list[dict[str, Any]] = []
            ready_samples: list[dict[str, Any]] = []
            for sample in pending:
                end_event = sample.get("end_event")
                completion_event = sample.get("wait_end_event") or end_event
                if self._event_is_ready(completion_event):
                    ready_samples.append(sample)
                    continue
                if blocking:
                    synchronize = getattr(completion_event, "synchronize", None)
                    if callable(synchronize):
                        try:
                            synchronize()
                        except (MemoryError, torch.cuda.OutOfMemoryError):
                            raise
                        except (RuntimeError, ValueError, TypeError) as exc:
                            _log_profile_failure(
                                "Block swap profile event synchronize() failed, keeping sample pending",
                                exc,
                            )
                        else:
                            ready_samples.append(sample)
                            continue
                still_pending.append(sample)

            events_to_write: list[dict[str, Any]] = []
            for sample in ready_samples:
                timings = sample["timings"]
                (
                    ready_event,
                    start_event,
                    end_event,
                    wait_start_event,
                    wait_end_event,
                    event_timing,
                ) = _finalize_async_cuda_timings(
                    timings,
                    synchronize=False,
                    events_ready=True,
                )
                events_to_write.append(
                    self._build_profile_wait_event(
                        phase=sample["phase"],
                        meta=sample["meta"],
                        timings=timings,
                        enqueued_at=sample["enqueued_at"],
                        wait_requested_at=float(sample["wait_requested_at"]),
                        wait_returned_at=float(sample["wait_returned_at"]),
                    )
                )
                self._release_cuda_event(ready_event, enable_timing=event_timing)
                self._release_cuda_event(start_event, enable_timing=event_timing)
                self._release_cuda_event(end_event, enable_timing=event_timing)
                self._release_cuda_event(wait_start_event, enable_timing=event_timing)
                self._release_cuda_event(wait_end_event, enable_timing=event_timing)
            self.profiler.write_many(events_to_write)

            if not still_pending:
                if not blocking:
                    return
                continue

            with self._pending_profile_lock:
                self._pending_profile_events = still_pending + self._pending_profile_events
            if not blocking:
                return
            time.sleep(sleep_s)

    def swap_weight_devices(
        self,
        block_idx_to_cpu: int,
        block_to_cpu: nn.Module,
        block_idx_to_cuda: int,
        block_to_cuda: nn.Module,
        *,
        ready_event: Optional[Any] = None,
        slot_id: Optional[int] = None,
    ):
        if self._cpu_weight_masters is None:
            if self.cuda_available:
                return swap_weight_devices_cuda(
                    self.device, block_to_cpu, block_to_cuda
                )
            else:
                return swap_weight_devices_no_cuda(
                    self.device, block_to_cpu, block_to_cuda
                )

        source_masters = self._cpu_weight_masters[block_idx_to_cpu]
        target_masters = self._cpu_weight_masters[block_idx_to_cuda]
        source_dtypes = (self._cpu_weight_master_dtypes or [])[block_idx_to_cpu]
        target_dtypes = (self._cpu_weight_master_dtypes or [])[block_idx_to_cuda]
        swap_plan = self._get_swap_plan(
            block_idx_to_cpu,
            block_to_cpu,
            block_idx_to_cuda,
            block_to_cuda,
            source_masters,
            target_masters,
            source_dtypes,
            target_dtypes,
        )
        if self.cuda_available:
            return self._swap_weight_devices_cached_cuda(
                block_idx_to_cpu,
                block_to_cpu,
                block_idx_to_cuda,
                block_to_cuda,
                swap_plan,
                ready_event=ready_event,
                slot_id=slot_id,
            )
        return self._swap_weight_devices_cached_no_cuda(
            block_idx_to_cpu,
            block_to_cpu,
            block_idx_to_cuda,
            block_to_cuda,
            swap_plan,
        )

    def _swap_weight_devices_cached_cuda(
        self,
        block_idx_to_cpu: int,
        layer_to_cpu: nn.Module,
        block_idx_to_cuda: int,
        layer_to_cuda: nn.Module,
        swap_plan: _SwapPlan,
        *,
        ready_event: Optional[Any] = None,
        slot_id: Optional[int] = None,
    ) -> dict[str, float]:
        assert layer_to_cpu.__class__ == layer_to_cuda.__class__
        modules_to_cpu = self._get_block_module_map(block_idx_to_cpu, layer_to_cpu)
        modules_to_cuda = self._get_block_module_map(block_idx_to_cuda, layer_to_cuda)
        weight_swap_jobs, fallback_names, nf4_jobs, restore_only_jobs, retire_only_jobs = swap_plan
        for module_name in fallback_names:
            module_to_cuda = modules_to_cuda.get(module_name)
            module_to_cpu = modules_to_cpu.get(module_name)
            if module_to_cuda is not None:
                _ensure_weight_on_device(module_to_cuda, self.device)
            if module_to_cpu is not None:
                _ensure_weight_on_device(module_to_cpu, self.device)

        # NF4 keeps Parameter identity and immutable execution quantization state.
        # Only packed storage moves; CPU master state must remain independent.
        nf4_ms = 0.0
        if nf4_jobs:
            nf4_t0 = time.perf_counter()
            stream = self._get_copy_stream_for_slot(slot_id)
            with torch.cuda.stream(stream):
                if ready_event is not None:
                    stream.wait_event(ready_event)
                nf4_jobs = swap_representation_jobs(
                    self, block_idx_to_cpu, block_idx_to_cuda,
                    modules_to_cpu, modules_to_cuda, nf4_jobs, stream,
                )
                for (
                    module_name,
                    source_master,
                    target_master,
                    _source_dtype,
                    _target_dtype,
                ) in nf4_jobs:
                    module_to_cpu = modules_to_cpu[module_name]
                    module_to_cuda = modules_to_cuda[module_name]
                    storage = module_to_cpu.weight.data
                    # inactive 块停放: 用 master 的 4-bit 码占位回 inactive.weight.data,
                    # 释放其原 GPU Params4bit 占的显存 (Params4bit.data 本就是 uint8 码).
                    module_to_cpu.weight.data = _parked_cpu_master_tensor(source_master)
                    _bind_params4bit_master(
                        module_to_cuda, target_master, self.device, storage=storage
                    )
            synchronize_device(self.device)
            nf4_ms = (time.perf_counter() - nf4_t0) * 1000.0

        profile_timings = self.profiler is not None
        timings: dict[str, Any] = {
            "d2h_ms": 0.0,
            "h2d_ms": 0.0,
            "event_wait_ms": 0.0,
            "nf4_ms": nf4_ms,
            "_event_timing": profile_timings,
            "_slab_slot_id": None,
        }
        if ready_event is not None:
            timings["_ready_event"] = ready_event
        if not weight_swap_jobs and not restore_only_jobs and not retire_only_jobs:
            return timings

        stream = self._get_copy_stream_for_slot(slot_id)
        with torch.cuda.stream(stream):
            if ready_event is not None:
                stream.wait_event(ready_event)
            self._apply_unmatched_swaps(modules_to_cpu, modules_to_cuda, retire_only_jobs, (), stream=stream)
            # Allocate on the first-use stream: the caching allocator may reuse
            # storage whose default-stream work postdates the ready event.
            slab_bundle = self._get_cached_restore_slab(
                block_idx_to_cpu,
                block_idx_to_cuda,
                swap_plan,
                slot_id=slot_id,
            )
            if slab_bundle is not None:
                timings["_slab_slot_id"] = slot_id

            # Frozen base weights never change during LoRA training. We keep a
            # CPU master for every swappable weight and only restore the next
            # block into the retired block's GPU storage. This removes the
            # per-swap D2H copy that made next-use prefetch miss its window.
            h2d_start = self._acquire_cuda_event(enable_timing=profile_timings)
            h2d_end = self._acquire_cuda_event(enable_timing=profile_timings)
            h2d_start.record(stream)
            self._apply_unmatched_swaps(modules_to_cpu, modules_to_cuda, (), restore_only_jobs)
            cuda_bindings: list[tuple[nn.Module, torch.Tensor]] = []
            disk_ring_slot: Optional[int] = None
            if slab_bundle is not None:
                cpu_slab, gpu_slab, gpu_view_items = slab_bundle
                gpu_views = dict(gpu_view_items)
                for (
                    module_name,
                    source_master,
                    target_master,
                    source_dtype,
                    target_dtype,
                ) in weight_swap_jobs:
                    module_to_cpu = modules_to_cpu[module_name]
                    module_to_cuda = modules_to_cuda[module_name]
                    module_to_cpu.weight.data = _parked_cpu_master_tensor(source_master)
                    cuda_bindings.append((module_to_cuda, gpu_views[module_name]))
                gpu_slab.record_stream(stream)
                if isinstance(cpu_slab, Int8BlockSwapCpuSlab):
                    gpu_scale_slab = self._swap_gpu_scale_slab_cache.get(slot_id)
                    if gpu_scale_slab is None or gpu_scale_slab.numel() != cpu_slab.scale.numel():
                        gpu_scale_slab = torch.empty(
                            cpu_slab.scale.numel(),
                            dtype=torch.float32,
                            device=self.device,
                        )
                        self._swap_gpu_scale_slab_cache[slot_id] = gpu_scale_slab
                    gpu_scale_slab.record_stream(stream)
                    _restore_packed_int8_slab(
                        cpu_slab,
                        gpu_slab,
                        gpu_scale_slab,
                        gpu_views,
                        self._get_swap_slab_plan(
                            block_idx_to_cpu,
                            block_idx_to_cuda,
                            swap_plan,
                        )[0],
                        chunk_rows=max(1, self.int8_restore_chunk_rows or 64),
                    )
                    for (
                        module_name,
                        _source_master,
                        target_master,
                        _source_dtype,
                        _target_dtype,
                    ) in weight_swap_jobs:
                        if isinstance(target_master, Int8BlockSwapCpuMaster):
                            continue
                        gpu_views[module_name].copy_(target_master, non_blocking=True)
                else:
                    if cpu_slab is None and self._disk_slab_store is not None:
                        cpu_slab, disk_ring_slot = self._disk_slab_store.acquire(block_idx_to_cuda)
                    gpu_slab.copy_(cpu_slab, non_blocking=True)
            else:
                cuda_dsts: list[torch.Tensor] = []
                cpu_srcs: list[torch.Tensor] = []
                has_int8_master = any(
                    isinstance(source_master, Int8BlockSwapCpuMaster)
                    or isinstance(target_master, Int8BlockSwapCpuMaster)
                    for _, source_master, target_master, _, _ in weight_swap_jobs
                )
                for (
                    module_name,
                    source_master,
                    target_master,
                    source_dtype,
                    target_dtype,
                ) in weight_swap_jobs:
                    module_to_cpu = modules_to_cpu[module_name]
                    module_to_cuda = modules_to_cuda[module_name]
                    cuda_data_view = module_to_cpu.weight.data
                    module_to_cpu.weight.data = _parked_cpu_master_tensor(source_master)
                    cuda_data_view.record_stream(stream)
                    # Precision islands can differ between otherwise identical
                    # blocks. copy_ casts values but cannot change storage dtype.
                    if source_dtype != target_dtype:
                        cuda_data_view = torch.empty_like(
                            cuda_data_view, dtype=target_dtype, device=self.device
                        )
                    cuda_dsts.append(cuda_data_view)
                    if (
                        has_int8_master
                        and self.int8_restore_mode == "direct_bind"
                        and isinstance(target_master, Int8BlockSwapCpuMaster)
                    ):
                        restored = _restore_cpu_master_tensor(
                            target_master,
                            device=self.device,
                            dtype=target_dtype,
                            non_blocking=True,
                        )
                        cuda_bindings.append((module_to_cuda, restored))
                    else:
                        cuda_bindings.append((module_to_cuda, cuda_data_view))
                    if not has_int8_master and not isinstance(target_master, torch.Tensor):
                        raise RuntimeError(
                            f"Non-slab fallback reached for non-tensor master {module_name} "
                            f"({type(target_master).__name__}) on block {block_idx_to_cuda}"
                        )
                    if not has_int8_master and isinstance(target_master, torch.Tensor):
                        cpu_srcs.append(target_master)
                if has_int8_master and self.int8_restore_mode == "direct_bind":
                    for cuda_data_view, (
                        _module_name,
                        _source_master,
                        target_master,
                        _source_dtype,
                        target_dtype,
                    ) in zip(cuda_dsts, weight_swap_jobs):
                        if isinstance(target_master, Int8BlockSwapCpuMaster):
                            continue
                        restored = _restore_cpu_master_tensor(
                            target_master,
                            device=self.device,
                            dtype=target_dtype,
                            non_blocking=True,
                        )
                        cuda_data_view.copy_(restored, non_blocking=True)
                elif has_int8_master and self.int8_restore_mode == "fused":
                    # All-int8 blocks can split H2D and dequant onto two streams;
                    # mixed blocks keep the single-stream fused path.
                    dual_stream = self._int8_dual_stream_enabled and all(
                        isinstance(job[2], Int8BlockSwapCpuMaster)
                        for job in weight_swap_jobs
                    )
                    if dual_stream:
                        self._restore_int8_fused_dual_stream(
                            cuda_dsts, weight_swap_jobs, stream, ready_event
                        )
                    staging, scale_staging, staging_event = (
                        (None, None, None) if dual_stream
                        else self._get_int8_fused_staging(slot_id, weight_swap_jobs)
                    )
                    if staging_event is not None:
                        # Ring buffer: wait until this buffer's previous consumer
                        # finished before overwriting it.
                        stream.wait_event(staging_event)
                    for cuda_data_view, (
                        _module_name,
                        _source_master,
                        target_master,
                        _source_dtype,
                        target_dtype,
                    ) in (() if dual_stream else zip(cuda_dsts, weight_swap_jobs)):
                        if isinstance(target_master, Int8BlockSwapCpuMaster):
                            _restore_int8_cpu_master_fused(
                                target_master,
                                cuda_data_view,
                                device=self.device,
                                dtype=target_dtype,
                                staging=staging,
                                scale_staging=scale_staging,
                                non_blocking=True,
                            )
                            continue
                        restored = _restore_cpu_master_tensor(
                            target_master,
                            device=self.device,
                            dtype=target_dtype,
                            non_blocking=True,
                        )
                        cuda_data_view.copy_(restored, non_blocking=True)
                    if staging_event is not None:
                        staging_event.record(stream)
                elif has_int8_master and self.int8_restore_mode == "reuse_storage":
                    for cuda_data_view, (
                        _module_name,
                        _source_master,
                        target_master,
                        _source_dtype,
                        target_dtype,
                    ) in zip(cuda_dsts, weight_swap_jobs):
                        if isinstance(target_master, Int8BlockSwapCpuMaster):
                            _restore_int8_cpu_master_into_tensor(
                                target_master,
                                cuda_data_view,
                                device=self.device,
                                dtype=target_dtype,
                                non_blocking=True,
                                chunk_rows=self.int8_restore_chunk_rows,
                            )
                            continue
                        restored = _restore_cpu_master_tensor(
                            target_master,
                            device=self.device,
                            dtype=target_dtype,
                            non_blocking=True,
                        )
                        cuda_data_view.copy_(restored, non_blocking=True)
                elif has_int8_master:
                    for cuda_data_view, (
                        _module_name,
                        _source_master,
                        target_master,
                        _source_dtype,
                        target_dtype,
                    ) in zip(cuda_dsts, weight_swap_jobs):
                        restored = _restore_cpu_master_tensor(
                            target_master,
                            device=self.device,
                            dtype=target_dtype,
                            non_blocking=True,
                        )
                        cuda_data_view.copy_(restored, non_blocking=True)
                elif not _try_foreach_h2d_copy(cuda_dsts, cpu_srcs):
                    for cuda_data_view, target_master in zip(cuda_dsts, cpu_srcs):
                        cuda_data_view.copy_(target_master, non_blocking=True)
            for module_to_cuda, cuda_data_view in cuda_bindings:
                module_to_cuda.weight.data = cuda_data_view
            h2d_end.record(stream)
            if disk_ring_slot is not None and self._disk_slab_store is not None:
                from library.runtime.block_swap_disk_slab import prefetch_next_disk_block
                self._disk_slab_store.mark_h2d_done(disk_ring_slot, h2d_end)
                prefetch_next_disk_block(
                    self._disk_slab_store, num_blocks=self.num_blocks, blocks_to_swap=self.blocks_to_swap,
                    block_idx_to_cpu=block_idx_to_cpu, block_idx_to_cuda=block_idx_to_cuda,
                    forward_only=getattr(self, "forward_only", False),
                )

        timings["_h2d_start_event"] = h2d_start
        timings["_h2d_end_event"] = h2d_end
        return timings

    def _apply_unmatched_swaps(self, modules_to_cpu, modules_to_cuda, retire_jobs, restore_jobs, *, stream=None):
        for name, master in retire_jobs:
            mod = modules_to_cpu.get(name)
            if mod is None or not hasattr(mod, "weight"):
                continue
            if stream is not None and mod.weight.data.device.type == "cuda":
                mod.weight.data.record_stream(stream)
            if isinstance(master, Params4bitBlockSwapCpuMaster):
                _bind_params4bit_master(mod, master, torch.device("cpu"), parked=True)
            else:
                mod.weight.data = _parked_cpu_master_tensor(master)
        for name, master, dtype in restore_jobs:
            mod = modules_to_cuda.get(name)
            if mod is None:
                continue
            if isinstance(master, Params4bitBlockSwapCpuMaster):
                _bind_params4bit_master(mod, master, self.device)
            else:
                mod.weight.data = _restore_cpu_master_tensor(master, device=self.device, dtype=dtype, non_blocking=True)

    def _swap_weight_devices_cached_no_cuda(
        self,
        block_idx_to_cpu: int,
        layer_to_cpu: nn.Module,
        block_idx_to_cuda: int,
        layer_to_cuda: nn.Module,
        swap_plan: _SwapPlan,
    ) -> dict[str, float]:
        assert layer_to_cpu.__class__ == layer_to_cuda.__class__

        t0 = time.perf_counter()
        modules_to_cpu = self._get_block_module_map(block_idx_to_cpu, layer_to_cpu)
        modules_to_cuda = self._get_block_module_map(block_idx_to_cuda, layer_to_cuda)
        weight_swap_jobs, fallback_names, nf4_jobs, restore_only_jobs, retire_only_jobs = swap_plan
        for module_name in fallback_names:
            module_to_cuda = modules_to_cuda.get(module_name)
            module_to_cpu = modules_to_cpu.get(module_name)
            if module_to_cuda is not None:
                _ensure_weight_on_device(module_to_cuda, self.device)
            if module_to_cpu is not None:
                _ensure_weight_on_device(module_to_cpu, self.device)
        nf4_jobs = swap_representation_jobs(
            self, block_idx_to_cpu, block_idx_to_cuda,
            modules_to_cpu, modules_to_cuda, nf4_jobs,
        )
        self._apply_unmatched_swaps(modules_to_cpu, modules_to_cuda, retire_only_jobs, restore_only_jobs)
        for (
            module_name,
            source_master,
            target_master,
            _source_dtype,
            _target_dtype,
        ) in nf4_jobs:
            module_to_cpu = modules_to_cpu[module_name]
            module_to_cuda = modules_to_cuda[module_name]
            module_to_cpu.weight.data = _parked_cpu_master_tensor(source_master)
            _bind_params4bit_master(module_to_cuda, target_master, self.device)
        for (
            module_name,
            source_master,
            target_master,
            source_dtype,
            target_dtype,
        ) in weight_swap_jobs:
            module_to_cpu = modules_to_cpu[module_name]
            module_to_cuda = modules_to_cuda[module_name]
            module_to_cpu.weight.data = _parked_cpu_master_tensor(source_master)
            module_to_cuda.weight.data = _restore_cpu_master_tensor(
                target_master,
                device=self.device,
                dtype=target_dtype,
                non_blocking=True,
            )
        synchronize_device(self.device)
        return {"d2h_ms": 0.0, "h2d_ms": (time.perf_counter() - t0) * 1000.0}

    def restore_blocks_to_device(
        self, blocks: Union[list[nn.Module], nn.ModuleList], device: torch.device
    ) -> None:
        """Restore all cached frozen masters to their execution dtype on device."""
        if self._cpu_weight_masters is None or self._cpu_weight_master_dtypes is None:
            for b in blocks:
                weighs_to_device(b, device)
            return

        self._ensure_block_module_maps(blocks)
        for block_idx, (block, masters, dtypes) in enumerate(
            zip(blocks, self._cpu_weight_masters, self._cpu_weight_master_dtypes)
        ):
            modules = self._get_block_module_map(block_idx, block)
            disk_slab = self._disk_slab_store.read_block_copy(block_idx) if (self._disk_slab_store is not None and self._disk_slab_store.has_block(block_idx)) else None
            for name, master in masters.items():
                module = modules.get(name)
                weight = getattr(module, "weight", None) if module is not None else None
                if weight is None:
                    continue
                dtype = dtypes.get(name, weight.data.dtype)
                if isinstance(master, Params4bitBlockSwapCpuMaster):
                    _bind_params4bit_master(module, master, device)
                elif disk_slab is not None and hasattr(master, "parked_placeholder"):
                    weight.data = disk_slab.narrow(0, master.offset, master.numel_val).view(master.shape).to(device=device, dtype=dtype, non_blocking=True)
                else:
                    weight.data = _restore_cpu_master_tensor(
                        master,
                        device=device,
                        dtype=dtype,
                        non_blocking=True,
                    )
            weighs_to_device(block, device, include_trainable=True)
            set_block_swap_payload_placement(block, active=False)
        synchronize_device(device)
        self._slab_slot_by_block = {}
        self._mixed_representation_slots.clear()

    def _submit_move_blocks(
        self,
        blocks,
        block_idx_to_cpu,
        block_idx_to_cuda,
        *,
        phase: str,
    ):
        if block_idx_to_cuda in self.futures:
            return

        ready_event = None
        profile_timings = self.profiler is not None
        if self.cuda_available and self._cpu_weight_masters is not None:
            ready_event = self._acquire_cuda_event(enable_timing=profile_timings)
            ready_event.record(torch.cuda.current_stream(self.device))

        def move_blocks(
            bidx_to_cpu,
            block_to_cpu,
            bidx_to_cuda,
            block_to_cuda,
            event,
            submitted_at,
            slot_id,
        ):
            if self.debug:
                start_time = time.perf_counter()
                print(
                    f"Move block {bidx_to_cpu} to CPU and block {bidx_to_cuda} to {'CUDA' if self.cuda_available else 'device'}"
                )

            transfer_t0 = time.perf_counter()
            timings = self.swap_weight_devices(
                bidx_to_cpu,
                block_to_cpu,
                bidx_to_cuda,
                block_to_cuda,
                ready_event=event,
                slot_id=slot_id,
            )
            enqueued_at = time.time()
            timings["enqueue_ms"] = (time.perf_counter() - transfer_t0) * 1000.0
            timings["h2d_bytes"] = self._estimate_swap_bytes(bidx_to_cpu, bidx_to_cuda)
            timings["d2h_bytes"] = 0

            if self.debug:
                print(
                    f"Moved blocks {bidx_to_cpu} and {bidx_to_cuda} in {time.perf_counter() - start_time:.2f}s"
                )
            return bidx_to_cpu, bidx_to_cuda, timings, enqueued_at

        block_to_cpu = blocks[block_idx_to_cpu]
        block_to_cuda = blocks[block_idx_to_cuda]
        queued_at = time.time()
        slot_count = self._swap_slot_count()
        slot_id = self._swap_slot_id(block_idx_to_cpu)
        previous_slot = (
            self._slot_assignments.get(slot_id) if slot_id is not None else None
        )
        slot_reuse_age_ms = 0.0
        if previous_slot is not None and previous_slot.get("queued_at") is not None:
            slot_reuse_age_ms = max(
                0.0,
                (queued_at - float(previous_slot["queued_at"])) * 1000.0,
            )
        if slot_id is not None:
            self._slot_assignments[slot_id] = {
                "block_idx": block_idx_to_cuda,
                "queued_at": queued_at,
                "step": self.profile_step,
                "phase": phase,
            }

        self.futures[block_idx_to_cuda] = (
            self.thread_pool.submit(
                move_blocks,
                block_idx_to_cpu,
                block_to_cpu,
                block_idx_to_cuda,
                block_to_cuda,
                ready_event,
                queued_at,
                slot_id,
            ),
            {
                "phase": phase,
                "block_idx": block_idx_to_cuda,
                "block_idx_to_cpu": block_idx_to_cpu,
                "queued_at": queued_at,
                "step": self.profile_step,
                "slot_id": slot_id,
                "slot_count": slot_count,
                "submit_trigger_block_idx": block_idx_to_cpu,
                "prefetch_lead_blocks": self._prefetch_lead_blocks(
                    phase=phase,
                    block_idx_to_cpu=block_idx_to_cpu,
                    block_idx_to_cuda=block_idx_to_cuda,
                ),
                "slot_previous_block_idx": (
                    previous_slot.get("block_idx")
                    if previous_slot is not None
                    else None
                ),
                "slot_previous_step": (
                    previous_slot.get("step") if previous_slot is not None else None
                ),
                "slot_previous_phase": (
                    previous_slot.get("phase") if previous_slot is not None else None
                ),
                "slot_reuse_age_ms": slot_reuse_age_ms,
            },
        )

    def _wait_blocks_move(self, block_idx, *, phase: str = ""):
        if block_idx not in self.futures:
            return

        if self.debug:
            print(f"Wait for block {block_idx}")
            start_time = time.perf_counter()

        future, meta = self.futures.pop(block_idx)
        wait_t0 = time.perf_counter()
        wait_requested_at = time.time()
        if "wait_trigger_block_idx" not in meta:
            meta["wait_trigger_block_idx"] = (
                int(block_idx) + 1 if str(phase or "").startswith("backward") else block_idx
            )
        bidx_to_cpu, bidx_to_cuda, timings, enqueued_at = future.result()
        if self.cuda_available:
            wait_start_event = None
            wait_end_event = None
            if (
                self.profiler is not None
                and self._profile_gpu_wait_timing
                and timings.get("_h2d_end_event") is not None
            ):
                wait_start_event = self._acquire_cuda_event(enable_timing=True)
                wait_end_event = self._acquire_cuda_event(enable_timing=True)
            _wait_for_async_cuda_copy_on_current_stream(
                self.device,
                timings,
                wait_start_event=wait_start_event,
                wait_end_event=wait_end_event,
            )
        wait_returned_at = time.time()

        assert block_idx == bidx_to_cuda, (
            f"Block index mismatch: {block_idx} != {bidx_to_cuda}"
        )
        self._transfer_slab_slot_ownership(
            bidx_to_cpu,
            bidx_to_cuda,
            timings.get("_slab_slot_id"),
        )
        if self.profiler is not None:
            self._queue_profile_wait_event(
                phase=phase,
                meta=meta,
                timings=timings,
                enqueued_at=enqueued_at,
                wait_requested_at=wait_requested_at,
                wait_returned_at=wait_returned_at,
            )
        else:
            (
                ready_event,
                start_event,
                end_event,
                wait_start_event,
                wait_end_event,
                event_timing,
            ) = _finalize_async_cuda_timings(
                timings,
                synchronize=False,
                events_ready=self._event_is_ready(timings.get("_h2d_end_event")),
            )
            self._release_cuda_event(ready_event, enable_timing=event_timing)
            self._release_cuda_event(start_event, enable_timing=event_timing)
            self._release_cuda_event(end_event, enable_timing=event_timing)
            self._release_cuda_event(wait_start_event, enable_timing=event_timing)
            self._release_cuda_event(wait_end_event, enable_timing=event_timing)

        if self.debug:
            print(
                f"Waited for block {block_idx}: {time.perf_counter() - start_time:.2f}s"
            )


# Gradient tensors
_grad_t = Union[tuple[torch.Tensor, ...], torch.Tensor]


class ModelOffloader(Offloader):
    """
    supports forward offloading
    """

    def __init__(
        self,
        blocks: Union[list[nn.Module], nn.ModuleList],
        blocks_to_swap: int,
        device: torch.device,
        supports_backward: bool = True,
        debug: bool = False,
        profile_jsonl: Optional[Union[str, BlockSwapProfiler]] = None,
        transfer_dtype: Optional[str] = None,
        restore_mode: Optional[str] = None,
        int8_restore_mode: Optional[str] = None,
        int8_restore_chunk_rows: Optional[int] = None,
        int8_scope: Optional[str] = None,
        int8_staging_ring: Optional[int] = None,
        int8_dual_stream: Optional[bool] = None,
        **disk_slab_kwargs,
    ):
        super().__init__(
            len(blocks), blocks_to_swap, device, debug, profile_jsonl,
            transfer_dtype=transfer_dtype, restore_mode=restore_mode,
            int8_restore_mode=int8_restore_mode, int8_restore_chunk_rows=int8_restore_chunk_rows,
            int8_scope=int8_scope, int8_staging_ring=int8_staging_ring,
            int8_dual_stream=int8_dual_stream, **disk_slab_kwargs,
        )

        self.supports_backward = supports_backward
        self.forward_only = (
            not supports_backward
        )  # forward only offloading: can be changed to True for inference

        if self.supports_backward:
            # register backward hooks
            self.remove_handles = []
            for i, block in enumerate(blocks):
                hook = self.create_backward_hook(blocks, i)
                if hook is not None:
                    handle = block.register_full_backward_hook(hook)
                    self.remove_handles.append(handle)

    def set_forward_only(self, forward_only: bool):
        if getattr(self, "_cpu_park_state", None) is not None:
            raise RuntimeError("Restore CPU-parked blocks before switching swap mode")
        if forward_only and getattr(self, "master_scope", "all") == "participating":
            raise ValueError("Sparse CPU masters support training only")
        # switching must wait for all pending transfers
        for block_idx in list(self.futures.keys()):
            self._wait_blocks_move(block_idx, phase="mode_switch")
        self.flush_profile_events(blocking=True)
        self.forward_only = forward_only

    def reconfigure(self, blocks, blocks_to_swap: int) -> bool:
        if getattr(self, "_cpu_park_state", None) is not None:
            raise RuntimeError("Restore CPU-parked blocks before reconfiguring swap")
        from library.runtime.block_swap_reconfigure import reconfigure_block_swap

        return reconfigure_block_swap(self, blocks, blocks_to_swap)

    def park_blocks_on_cpu(self, blocks) -> bool:
        """Release execution storage at a completed-step preview boundary."""
        from library.runtime.block_swap_lifecycle import park_blocks_on_cpu

        return park_blocks_on_cpu(self, blocks)

    def restore_parked_blocks(self, blocks) -> bool:
        """Restore the canonical entry layout; failures stop the caller."""
        from library.runtime.block_swap_lifecycle import restore_parked_blocks

        return restore_parked_blocks(self, blocks)

    def __del__(self):
        # Run remaining cleanup even if an earlier step failed or init was partial.
        def cleanup(target, method, **kwargs):
            try:
                getattr(target, method)(**kwargs)
            except BaseException:  # guard-ok: CUDA and logging may be gone at interpreter shutdown.
                return

        # A blocking flush can retry forever once CUDA has shut down.
        is_finalizing = getattr(sys, "is_finalizing", None)
        if is_finalizing is not None and not is_finalizing():
            cleanup(self, "flush_profile_events", blocking=True)
        cleanup(self, "_stop_profile_poller")
        store = getattr(self, "_disk_slab_store", None)
        if store is not None:
            cleanup(store, "close")
        if getattr(self, "supports_backward", False):
            for handle in getattr(self, "remove_handles", ()):
                cleanup(handle, "remove")

    def create_backward_hook(
        self, blocks: Union[list[nn.Module], nn.ModuleList], block_index: int
    ) -> Optional[Callable[[nn.Module, _grad_t, _grad_t], Union[None, _grad_t]]]:
        first_swapped_block = self.num_blocks - self.blocks_to_swap
        # Once backward for a tail block has completed, its GPU storage is no
        # longer needed by autograd and can immediately restore the matching
        # early block. For Anima's fixed 0 -> 27 order this is exact next-use:
        # 27 -> 11, 26 -> 10, ..., 16 -> 0 when blocks_to_swap=12.
        swapping = block_index >= first_swapped_block
        waiting = block_index > 0 and block_index <= self.blocks_to_swap

        if not swapping and not waiting:
            return None

        # create  hook
        block_idx_to_cpu = block_index
        block_idx_to_cuda = block_index - first_swapped_block
        block_idx_to_wait = block_index - 1

        def backward_hook(module: nn.Module, grad_input: _grad_t, grad_output: _grad_t):
            if self.debug:
                print(f"Backward hook for block {block_index}")

            if swapping:
                self._submit_move_blocks(
                    blocks,
                    block_idx_to_cpu,
                    block_idx_to_cuda,
                    phase="backward_prefetch",
                )
            if waiting:
                self._wait_blocks_move(block_idx_to_wait, phase="backward_wait")
            return None

        return backward_hook

    def prepare_block_devices_before_forward(
        self,
        blocks: Union[list[nn.Module], nn.ModuleList],
        free_cache: bool = True,
    ):
        park_state = getattr(self, "_cpu_park_state", None)
        if park_state is not None and not park_state.get("restoring", False):
            raise RuntimeError("Restore CPU-parked blocks before preparing a forward")
        # ``free_cache=False`` skips the trailing ``empty_cache`` so callers
        # that re-enter another forward in the same step (e.g. the FECL
        # no-grad base pass for the FeRA stacked-experts path) don't release
        # the caching allocator's blocks just to have the next forward
        # re-grow them — the visible nvidia-smi swing was ~1 GB per step on
        # a 5060 Ti without changing peak allocated.
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return

        if self.debug:
            print("Prepare block devices before forward")

        # wait for all pending transfers
        for block_idx in list(self.futures.keys()):
            self._wait_blocks_move(block_idx, phase="prepare")
        self._slot_assignments = {}
        self.profile_step += 1
        self._ensure_cpu_weight_masters(blocks)
        self._mixed_representation_slots.release_bindings(self, blocks)
        self._reset_slab_slot_ownership()

        for block in blocks:
            set_block_swap_payload_placement(block, active=True)

        for b in blocks[0 : self.num_blocks - self.blocks_to_swap]:
            b.to(self.device)
            weighs_to_device(b, self.device)  # make sure weights are on device

        if self.device.type == "cuda" and self._cpu_weight_masters is not None:
            for block_idx, block in enumerate(blocks[: self.num_blocks - self.blocks_to_swap]):
                if block_idx in self._int8_resident_materialized:
                    continue
                for name, master in self._cpu_weight_masters[block_idx].items():
                    if not isinstance(master, Int8BlockSwapCpuMaster):
                        continue
                    module = block.get_submodule(name)
                    weight = getattr(module, "weight", None)
                    if weight is None:
                        continue
                    weight.data = master.to_tensor(
                        device=self.device,
                        dtype=self._cpu_weight_master_dtypes[block_idx][name],
                        non_blocking=True,
                    )
                self._int8_resident_materialized.add(block_idx)

        for block_index in range(self.num_blocks - self.blocks_to_swap, self.num_blocks):
            b = blocks[block_index]
            b.to(
                self.device
            )  # move block to device first. this makes sure that buffers (non weights) are on the device
            _bind_captured_cpu_weights(
                b, self._cpu_weight_masters[block_index], allow_cuda=True
            )
            weighs_to_device(
                b, torch.device("cpu"), include_trainable=False
            )  # keep adapter/trainable weights on the training device

        if self._mixed_representation_slots.prepare(self, blocks):
            self._swap_plan_cache.clear()
            self._swap_slab_plan_cache.clear()
        self._warm_swap_plan_cache(blocks)
        synchronize_device(self.device)
        if self._disk_slab_store is not None:
            self._disk_slab_store.prefetch(self.num_blocks - self.blocks_to_swap)
        if free_cache:
            clean_memory_on_device(self.device)

    def wait_for_block(self, block_idx: int):
        if getattr(self, "_cpu_park_state", None) is not None:
            raise RuntimeError("Restore CPU-parked blocks before running a forward")
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return
        self._wait_blocks_move(block_idx, phase="forward_wait")

    def submit_move_blocks(
        self, blocks: Union[list[nn.Module], nn.ModuleList], block_idx: int
    ):
        if getattr(self, "_cpu_park_state", None) is not None:
            raise RuntimeError("Restore CPU-parked blocks before submitting transfers")
        # check if blocks_to_swap is enabled
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return

        # Training and forward-only both use an exact prefetch lead of 1: the H2D
        # restore retires the block that just finished (block_idx) and loads the
        # block ``blocks_to_swap`` ahead into its freed GPU storage. A deeper lead
        # is fundamentally incompatible with this design — the number of resident
        # GPU slots is fixed at ``num_blocks - blocks_to_swap`` and each retired
        # block's storage is the H2D target for exactly one incoming block
        # (``to_cuda = num_blocks - blocks_to_swap + to_cpu``). To prefetch deeper
        # the lead job would have to retire a block that has NOT run yet
        # (``block_idx + step >= block_idx + 1``), parking its live weights to CPU
        # right before the main thread runs its forward -> ``mat2 is on cpu``
        # (or, worse, silently overwriting its storage with another block's
        # weights). A correct deep prefetch requires a separate GPU staging
        # buffer per in-flight lead job, which costs +1 resident block and so
        # defeats the memory saving that block swap exists for. We therefore pin
        # the lead to 1 on every path. ``ANIMA_BLOCK_SWAP_PREFETCH_DEPTH`` is
        # retained only as a no-op compatibility knob (values >1 are ignored).
        depth = 1
        for step in range(depth):
            # if backward is enabled, we do not swap blocks in forward pass more
            # than blocks_to_swap, because it should be on GPU
            if not self.forward_only and (block_idx + step) >= self.blocks_to_swap:
                break

            block_idx_to_cpu = block_idx + step
            block_idx_to_cuda = self.num_blocks - self.blocks_to_swap + block_idx_to_cpu
            # this works for forward-only offloading. move upstream blocks to cuda
            block_idx_to_cuda = block_idx_to_cuda % self.num_blocks
            self._submit_move_blocks(
                blocks,
                block_idx_to_cpu,
                block_idx_to_cuda,
                phase="forward_prefetch",
            )


def to_device(x: Any, device: torch.device) -> Any:
    if isinstance(x, torch.Tensor):
        return x.to(device)
    elif isinstance(x, list):
        return [to_device(elem, device) for elem in x]
    elif isinstance(x, tuple):
        return tuple(to_device(elem, device) for elem in x)
    elif isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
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
    if isinstance(x, torch.Tensor):
        return x.cpu()
    elif isinstance(x, list):
        return [to_cpu(elem) for elem in x]
    elif isinstance(x, tuple):
        return tuple(to_cpu(elem) for elem in x)
    elif isinstance(x, dict):
        return {k: to_cpu(v) for k, v in x.items()}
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

    def wrapper(orig_func: Callable) -> Callable:
        def custom_forward(*inputs):
            nonlocal device, orig_func
            cuda_inputs = to_device(inputs, device)
            outputs = orig_func(*cuda_inputs)
            return to_cpu(outputs)

        return custom_forward

    return wrapper(func)
