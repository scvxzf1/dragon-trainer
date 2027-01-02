"""Three-layer Triton warmup and async background precompilation during model loading."""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

import torch
import triton
from triton.runtime.driver import driver

from ._transpose import _transpose_kernel
from ._tuning import sm86_rowwise_prior
from .quant import _rows
from .triton_gemm import _row_kernel

_LOG = logging.getLogger(__name__)


class _DummyPtr:
    """Minimal aligned tensor stub for Triton kernel.warmup without allocating GPU memory."""

    def __init__(self, dtype: torch.dtype):
        self.dtype = dtype

    def data_ptr(self) -> int:
        return 0  # PyTorch CUDA allocations are 256/512B-aligned; 0 matches 16B divisibility.


@dataclass(frozen=True)
class PrecompileHandle:
    executor: ThreadPoolExecutor
    futures: tuple[Future, ...]
    started: float

    def wait(self, *, ignore_errors: bool = True) -> float:
        wait_started = perf_counter()
        failed = 0
        for fut in self.futures:
            try:
                fut.result()
            except Exception as exc:
                failed += 1
                if not ignore_errors:
                    self.executor.shutdown(wait=False)
                    raise
                _LOG.warning("Composable INT8 async precompile task failed: %s", exc)
        self.executor.shutdown(wait=True)
        elapsed_ms = (perf_counter() - wait_started) * 1000.0
        if failed:
            _LOG.warning("Composable INT8 async precompile finished with %d/%d failures in %.1f ms",
                         failed, len(self.futures), elapsed_ms)
        return elapsed_ms


def _make_gemm_task(
    direction: str, n: int, k: int, *, wt_mode: str, h: int, lora_r: int, scale_is_one: bool,
    out_dtype: torch.dtype, has_bias: bool, device_idx: int,
) -> Callable[[], None]:
    dx = direction == "dx"
    eff_mode = "prepacked" if dx and wt_mode == "scratch" else ("none" if not dx else wt_mode)
    cfg = sm86_rowwise_prior(direction, 4608, n, k, eff_mode)
    bm, bn, bk, warps, stages, gm, persistent = cfg
    block_r = max(16, triton.next_power_of_2(lora_r)) if lora_r else 0
    strided = dx and eff_mode == "none"

    def run() -> None:
        torch.cuda.set_device(device_idx)
        _ = driver.active.get_current_device()
        a = _DummyPtr(torch.int8)
        w = _DummyPtr(torch.int8)
        sx = _DummyPtr(torch.float32)
        sw = None if dx else _DummyPtr(torch.float32)
        b = _DummyPtr(out_dtype) if has_bias else None
        y = _DummyPtr(out_dtype)
        lh = _DummyPtr(out_dtype) if lora_r else None
        lu = _DummyPtr(out_dtype) if lora_r else None
        sc = None if scale_is_one else 0.5
        _row_kernel.warmup(
            a, w, sx, sw, b, y, 4539, n, k, strided, h if dx else 0,
            bm, bn, bk, gm, persistent, lh, lu, sc, lora_r > 0, lora_r, block_r,
            num_warps=warps, num_stages=stages, grid=(1,),
        )

    return run


def _make_transpose_task(n: int, k: int, device_idx: int) -> Callable[[], None]:
    bn, bk = (32, 256) if k >= 256 else (64, 64)

    def run() -> None:
        torch.cuda.set_device(device_idx)
        _transpose_kernel.warmup(
            _DummyPtr(torch.int8), _DummyPtr(torch.int8), n, k, bn, bk,
            num_warps=4, grid=(1, 1),
        )

    return run


def _make_rows_task(
    k: int, *, dtype: torch.dtype, has_up: bool, has_weight: bool, has_col_scale: bool,
    has_mod: bool, has_stats: bool, has_carrier: bool, h: int, sr: int, device_idx: int,
    tokens: int = 1, mod_stride: int = 0,
) -> Callable[[], None]:
    block = triton.next_power_of_2(k)
    warps = min(16, max(4, block // 1024))

    def run() -> None:
        torch.cuda.set_device(device_idx)
        _rows.warmup(
            _DummyPtr(dtype),
            _DummyPtr(dtype) if has_up else None,
            _DummyPtr(dtype) if has_weight else None,
            _DummyPtr(torch.float32) if has_col_scale else None,
            _DummyPtr(dtype) if has_mod else None,
            _DummyPtr(dtype) if has_mod else None,
            None,
            _DummyPtr(torch.float32) if has_stats else None,
            _DummyPtr(dtype) if has_carrier else None,
            _DummyPtr(torch.int8),
            _DummyPtr(torch.float32),
            12345,
            1e-6,
            k, block, k * (2 if has_up else 1), k * 2 if has_up else 0, tokens,
            h, 0, sr, False, mod_stride, mod_stride,
            num_warps=warps, grid=(1,),
        )

    return run


def moss_sm86_precompile_tasks(
    *, lora_rank: int = 16, hadamard_group: int = 32, wt_mode: str = "scratch",
    stochastic_dy: bool = True, sr_mode: str = "fast_hash", dtype: torch.dtype = torch.bfloat16,
    scale_is_one: bool = True, has_bias: bool = False, device_idx: int = 0,
) -> list[Callable[[], None]]:
    """Build MOSS-Image 42L core Triton warmup tasks (transpose + _rows + 6 GEMMs)."""
    sr = (2 if sr_mode == "philox" else 1) if stochastic_dy else 0
    tasks: list[Callable[[], None]] = [
        # Layer 1: generic transpose & _rows producers / quantizers (incl. weight pack K=3072/8192).
        _make_transpose_task(3072, 3072, device_idx),
        _make_transpose_task(16384, 3072, device_idx),
        _make_transpose_task(3072, 8192, device_idx),
        _make_rows_task(3072, dtype=dtype, has_up=False, has_weight=False, has_col_scale=False,
                        has_mod=False, has_stats=False, has_carrier=False, h=hadamard_group, sr=0,
                        device_idx=device_idx, tokens=1),
        _make_rows_task(8192, dtype=dtype, has_up=False, has_weight=False, has_col_scale=False,
                        has_mod=False, has_stats=False, has_carrier=False, h=hadamard_group, sr=0,
                        device_idx=device_idx, tokens=1),
        # RMSNorm+Mod+Q (MOSS norm1/norm2, K=3072; modulation.unbind(1) has stride 6*3072=18432)
        _make_rows_task(3072, dtype=dtype, has_up=False, has_weight=True, has_col_scale=False,
                        has_mod=True, has_stats=True, has_carrier=True, h=hadamard_group, sr=0,
                        device_idx=device_idx, tokens=4539, mod_stride=6 * 3072),
        # SiTU+Q (MOSS FFN, K=8192; combined.chunk(2, -1) has tokens=1, stride=16384)
        _make_rows_task(8192, dtype=dtype, has_up=True, has_weight=False, has_col_scale=False,
                        has_mod=False, has_stats=False, has_carrier=True, h=hadamard_group, sr=0,
                        device_idx=device_idx, tokens=1),
        # dY quant_rows with col_scale + SR (MOSS output widths are K=3072 and 16384; default tokens=1)
        _make_rows_task(3072, dtype=dtype, has_up=False, has_weight=False, has_col_scale=True,
                        has_mod=False, has_stats=False, has_carrier=False, h=0, sr=sr,
                        device_idx=device_idx, tokens=1),
        _make_rows_task(16384, dtype=dtype, has_up=False, has_weight=False, has_col_scale=True,
                        has_mod=False, has_stats=False, has_carrier=False, h=0, sr=sr,
                        device_idx=device_idx, tokens=1),
        # Layer 2: MOSS family core GEMMs (3 projections x fwd/dx).
        _make_gemm_task("fwd", 3072, 3072, wt_mode=wt_mode, h=hadamard_group, lora_r=lora_rank,
                        scale_is_one=scale_is_one, out_dtype=dtype, has_bias=has_bias, device_idx=device_idx),
        _make_gemm_task("fwd", 16384, 3072, wt_mode=wt_mode, h=hadamard_group, lora_r=lora_rank,
                        scale_is_one=scale_is_one, out_dtype=dtype, has_bias=has_bias, device_idx=device_idx),
        _make_gemm_task("fwd", 3072, 8192, wt_mode=wt_mode, h=hadamard_group, lora_r=lora_rank,
                        scale_is_one=scale_is_one, out_dtype=dtype, has_bias=has_bias, device_idx=device_idx),
        _make_gemm_task("dx", 3072, 3072, wt_mode=wt_mode, h=hadamard_group, lora_r=lora_rank,
                        scale_is_one=scale_is_one, out_dtype=dtype, has_bias=False, device_idx=device_idx),
        _make_gemm_task("dx", 8192, 3072, wt_mode=wt_mode, h=hadamard_group, lora_r=lora_rank,
                        scale_is_one=scale_is_one, out_dtype=dtype, has_bias=False, device_idx=device_idx),
        _make_gemm_task("dx", 3072, 16384, wt_mode=wt_mode, h=hadamard_group, lora_r=lora_rank,
                        scale_is_one=scale_is_one, out_dtype=dtype, has_bias=False, device_idx=device_idx),
    ]
    return tasks


def start_precompile_async(tasks: list[Callable[[], None]], *, max_workers: int = 3) -> PrecompileHandle:
    """Kick off background Triton warmup compilation during model load / weight packing."""
    workers = max(1, min(max_workers, len(tasks)))
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ci8-precompile")
    started = perf_counter()
    futures = tuple(executor.submit(fn) for fn in tasks)
    return PrecompileHandle(executor=executor, futures=futures, started=started)
