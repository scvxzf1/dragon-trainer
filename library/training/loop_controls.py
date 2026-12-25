"""Training-loop control helpers extracted from :mod:`library.training.loop`.

The helpers in this module are deliberately small, state-oriented operations.
Dependencies that historically lived in ``loop.py`` are resolved through the
loop module at call time.  This keeps existing module-level monkeypatch seams
working while allowing this module to be imported without importing the loop.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from collections import deque
from typing import TYPE_CHECKING, Any, Optional

import torch

from library.training.adaptive_runtime.training_runtime import notify as adaptive_notify
from library.training.finite_checks import debug_finite_enabled
from library.training.method_adapter import MethodAdapter
from library.training.precision_report import observe as precision_observe
from library.training.sample_preview_common import should_sample
from library.training.scaler_ownership import (
    GradFiniteness,
    inspect_grad_ownership,
    log_scaler_owned_overflow,
    log_skipped_step,
    scaler_present,
)

if TYPE_CHECKING:
    from library.training.loop import LoopState

_LOOP_MODULE_NAME = "library.training.loop"
logger = logging.getLogger(_LOOP_MODULE_NAME)


def _loop_dependency(name: str, fallback):
    loop_module = sys.modules.get(_LOOP_MODULE_NAME)
    if loop_module is None:
        return fallback
    return getattr(loop_module, name, fallback)


def _loop_logger() -> logging.Logger:
    return _loop_dependency("logger", logger)


def _memory_probe_for_step(trainer, state) -> Any | None:
    probe = getattr(trainer, "memory_probe", None)
    if probe is None:
        return None
    if not probe.should_record_step(state.global_step):
        return None
    return probe


def _async_gradient_sync_for_step(trainer, state):
    """Return the hook-based synchronizer when no adapter adds post-backward grads."""
    synchronizer = getattr(
        state.accelerator.unwrap_model(state.network),
        "_anima_async_gradient_sync",
        None,
    )
    if synchronizer is None or not state.accelerator.sync_gradients:
        return None
    method_adapter = _loop_dependency("MethodAdapter", MethodAdapter)
    if any(
        type(adapter).after_backward is not method_adapter.after_backward
        for adapter in getattr(trainer, "_adapters", ())
    ):
        return None
    return synchronizer


def _peak_probe_for_step(trainer, state) -> Any | None:
    probe = getattr(trainer, "peak_probe", None)
    if probe is None:
        return None
    if not probe.should_record_step(state.global_step):
        return None
    return probe


def _gradient_flow_probe_for_step(trainer, state) -> Any | None:
    probe = getattr(trainer, "gradient_flow_probe", None)
    if probe is None or not state.accelerator.sync_gradients:
        return None
    next_step = state.global_step + 1
    if not probe.should_record_step(
        next_step, max_train_steps=state.args.max_train_steps
    ):
        return None
    return probe


def _probe_exception_fields(exc: BaseException) -> dict[str, Any]:
    message = str(exc)
    return {
        "exception_type": type(exc).__name__,
        "exception_message": message[:1000],
        "is_cuda_oom": "out of memory" in message.lower(),
    }


def _probe_step(probe, state, label: str, **fields: Any) -> None:
    if probe is None:
        return
    probe.snapshot(
        label,
        device=state.accelerator.device,
        step=state.global_step,
        phase="train",
        sync_gradients=state.accelerator.sync_gradients,
        **fields,
    )


def _sample_probe_snapshot(
    trainer,
    accelerator,
    args,
    epoch,
    steps: int,
    label: str,
    **fields: Any,
) -> bool:
    """Record a sampling boundary without changing the sampling path."""
    probe = getattr(trainer, "memory_probe", None)
    if probe is None:
        return False
    sample_policy = _loop_dependency("should_sample", should_sample)
    try:
        scheduled = sample_policy(args, epoch, steps)
    except AttributeError as exc:
        _loop_logger().debug("sampling probe skipped: %s", exc)
        return False
    if not scheduled:
        return False
    if not probe.should_record_step(steps):
        return False
    probe.snapshot(
        label,
        device=accelerator.device,
        step=steps,
        phase="sample",
        sample_epoch=epoch,
        **fields,
    )
    return True


def _run_sample_with_probe(trainer, accelerator, args, epoch, steps: int, callback) -> None:
    sample_probe_snapshot = _loop_dependency(
        "_sample_probe_snapshot", _sample_probe_snapshot
    )
    probed = sample_probe_snapshot(
        trainer, accelerator, args, epoch, steps, "sample_before"
    )
    try:
        callback()
    except Exception as exc:
        if probed:
            sample_probe_snapshot(
                trainer,
                accelerator,
                args,
                epoch,
                steps,
                "sample_exception",
                exception_type=type(exc).__name__,
                exception_message=str(exc)[:1000],
                is_cuda_oom="out of memory" in str(exc).lower(),
            )
        raise
    else:
        if probed:
            sample_probe_snapshot(
                trainer, accelerator, args, epoch, steps, "sample_after"
            )


def _median_positive_finite(values: deque[float]) -> float | None:
    isfinite = _loop_dependency("math", math).isfinite
    finite = sorted(value for value in values if isfinite(value) and value > 0)
    if not finite:
        return None
    mid = len(finite) // 2
    if len(finite) % 2:
        return finite[mid]
    return (finite[mid - 1] + finite[mid]) / 2


def _record_recent_step_seconds(
    state: LoopState, step: int, now: float | None = None, *, record: bool = True
) -> None:
    """Track seconds-per-step over the last few boundaries.

    ``record=False`` advances the timestamp baseline without appending a sample.
    A skipped update moves no weights, so its wall time is not a sample of the
    workload the block-swap policy is trying to measure. Skipping the sample
    keeps ``_recent_step_seconds`` free of overflow-driven spikes.
    """
    current_step = int(step)
    current_ts = _loop_dependency("time", time).monotonic() if now is None else float(now)
    isfinite = _loop_dependency("math", math).isfinite
    if current_step <= 0 or not isfinite(current_ts):
        return

    if not record:
        state.recent_step_rate_last = (current_ts, current_step)
        return

    last = state.recent_step_rate_last
    if last is None:
        state.recent_step_rate_last = (current_ts, current_step)
        return

    last_ts, last_step = last
    if current_step == last_step:
        return
    if current_step < last_step or current_ts <= last_ts:
        state.recent_step_seconds.clear()
        state.recent_step_rate_last = (current_ts, current_step)
        return

    step_delta = current_step - last_step
    seconds_per_step = (current_ts - last_ts) / step_delta
    if isfinite(seconds_per_step) and seconds_per_step > 0:
        state.recent_step_seconds.append(seconds_per_step)
    state.recent_step_rate_last = (current_ts, current_step)


def _recent_step_seconds(state: LoopState) -> float | None:
    median = _loop_dependency("_median_positive_finite", _median_positive_finite)
    return median(state.recent_step_seconds)


def _guard_nonfinite_grads(
    accelerator, state: LoopState, network, args
) -> Optional[GradFiniteness]:
    """Decide what a non-finite gradient means for this step (findings D1/D2)."""
    debug = _loop_dependency("debug_finite_enabled", debug_finite_enabled)(args)
    if not accelerator.sync_gradients and not debug:
        return None
    if not debug and _loop_dependency("scaler_present", scaler_present)(accelerator):
        return None
    finiteness = _loop_dependency(
        "inspect_grad_ownership", inspect_grad_ownership
    )(accelerator, accelerator.unwrap_model(network))
    if not finiteness.bad:
        return finiteness
    if finiteness.scaler_owned:
        if debug:
            _loop_dependency(
                "log_scaler_owned_overflow", log_scaler_owned_overflow
            )(finiteness)
        return finiteness
    if not accelerator.sync_gradients:
        return None
    _loop_dependency("log_skipped_step", log_skipped_step)(finiteness)
    state.nonfinite_grad_skips += 1
    return finiteness


def _maybe_auto_block_swap(state: LoopState) -> None:
    """Promote swapped blocks to resident once, at an optimizer boundary."""
    if not getattr(state.args, "block_swap_auto", False):
        return
    if getattr(state, "_block_swap_auto_done", False):
        return
    now = _loop_dependency("time", time).perf_counter()
    previous = getattr(state, "_block_swap_auto_boundary_at", None)
    state._block_swap_auto_boundary_at = now
    step_ms = None
    recent = _loop_dependency("_recent_step_seconds", _recent_step_seconds)(state)
    if recent:
        step_ms = float(recent) * 1000.0
    elif previous is not None:
        step_ms = (now - previous) * 1000.0
    if step_ms is None or step_ms <= 0:
        _loop_logger().info(
            "block_swap_auto: waiting one optimizer boundary for a measured step time"
        )
        return
    state._block_swap_auto_done = True
    try:
        from library.runtime.block_swap_auto import maybe_promote

        state._block_swap_auto_plan = maybe_promote(
            getattr(state, "unet", None),
            margin_mib=getattr(state.args, "block_swap_vram_margin_mib", None),
            step_ms=step_ms,
            dma_ratio_floor=getattr(state.args, "block_swap_auto_stop_ratio", 0.0) or None,
        )
    except Exception as exc:  # noqa: BLE001 - a perf feature must not fail a run
        _loop_logger().warning("block_swap_auto promotion failed: %s", exc)


def _step_lr_scheduler(state: LoopState, loss: torch.Tensor) -> None:
    scheduler = state.lr_scheduler
    inner_scheduler = getattr(scheduler, "scheduler", scheduler)
    if (
        getattr(inner_scheduler, "is_loss_aware_lr_scheduler", False)
        and state.accelerator.sync_gradients
    ):
        reduced_loss = state.accelerator.reduce(loss.detach(), reduction="mean")
        step_loss = float(reduced_loss.float().item())
        if hasattr(inner_scheduler, "set_step_loss"):
            inner_scheduler.set_step_loss(step_loss)
            try:
                scheduler.step()
            finally:
                if hasattr(inner_scheduler, "clear_step_loss"):
                    inner_scheduler.clear_step_loss()
            return
        scheduler.step(loss=step_loss)
        return
    scheduler.step()


def _profiler_step_begin(state: LoopState) -> None:
    runtime_torch = _loop_dependency("torch", torch)
    if (
        state.profile_range
        and state.global_step == state.profile_range[0]
        and not state.profile_started
    ):
        state.accelerator.print(f"\n[profiler] starting at step {state.global_step}")
        runtime_torch.cuda.synchronize()
        runtime_torch.cuda.profiler.start()
        state.profile_started = True

    if state.profile_started:
        runtime_torch.cuda.nvtx.range_push(f"step={state.global_step}")


def _profiler_step_end(state: LoopState) -> None:
    runtime_torch = _loop_dependency("torch", torch)
    if state.profile_started:
        runtime_torch.cuda.nvtx.range_pop()  # close per-step NVTX range
    if state.profile_started and state.global_step >= state.profile_range[1]:
        runtime_torch.cuda.synchronize()
        runtime_torch.cuda.profiler.stop()
        flush_block_swap_profile = getattr(state.unet, "flush_block_swap_profile", None)
        if callable(flush_block_swap_profile):
            try:
                flush_block_swap_profile(blocking=True)
            except Exception as exc:
                _loop_logger().warning(
                    "block swap profiler flush failed (%s: %s)",
                    type(exc).__name__,
                    exc,
                )
        state.accelerator.print(f"\n[profiler] stopped at step {state.global_step}")
        state.accelerator.print(
            "[profiler] open the .nsys-rep with the Nsight Systems GUI\n"
        )
        state.profile_started = False
        state.profile_range = None  # don't re-trigger
        # Hard-exit so the accelerate launcher exits and nsys finalizes the
        # report. sys.exit(0) hangs in interpreter shutdown here (DataLoader
        # workers + NCCL/CUDA atexit handlers all wait on futexes). os._exit
        # skips that cleanup; the profile buffer is already flushed by the
        # preceding cuda.synchronize() + cuProfilerStop, and the .nsys-rep is
        # owned by nsys, not this process, so the hard exit is safe.
        streams = _loop_dependency("sys", sys)
        streams.stdout.flush()
        streams.stderr.flush()
        _loop_dependency("os", os)._exit(0)


def _commit_step_boundary(trainer, state: LoopState, loss: torch.Tensor) -> None:
    """Apply side effects that are valid only for a committed window."""
    _loop_dependency("_step_lr_scheduler", _step_lr_scheduler)(state, loss)
    _loop_dependency("adaptive_notify", adaptive_notify)(trainer, "after_optimizer", state)
    skipped = bool(getattr(state, "update_skipped", False))
    precision = _loop_dependency("precision_observe", precision_observe)
    precision("optimizer", state)
    precision("optimizer", state, after=True, skipped=skipped)
    state.optimizer.zero_grad(set_to_none=True)
    _loop_dependency("_maybe_auto_block_swap", _maybe_auto_block_swap)(state)


def _maybe_scale_norm(state: LoopState):
    args = state.args
    if args.scale_weight_norms:
        keys_scaled, mean_norm, maximum_norm = state.accelerator.unwrap_model(
            state.network
        ).apply_max_norm_regularization(
            args.scale_weight_norms, state.accelerator.device
        )
        max_mean_logs = {
            "Keys Scaled": keys_scaled,
            "Average key norm": mean_norm,
        }
        return keys_scaled, mean_norm, maximum_norm, max_mean_logs
    return None, None, None, {}


def _sample_at_step(trainer, state: LoopState) -> None:
    state.optimizer_eval_fn()
    _loop_dependency("_run_sample_with_probe", _run_sample_with_probe)(
        trainer,
        state.accelerator,
        state.args,
        None,
        state.global_step,
        lambda: trainer.sample_images(
            state.accelerator,
            state.args,
            None,
            state.global_step,
            state.accelerator.device,
            state.vae,
            state.tokenizers,
            state.text_encoder,
            state.unet,
            network=state.network,
        ),
    )
