"""Training-loop reporting helpers extracted from ``loop.py``.

The six public compatibility symbols retain their original signatures.
Module-level proxies resolve loop-owned dependencies at call time so
existing ``monkeypatch.setattr(loop, ...)`` seams remain effective without
creating an import cycle during independent module import.
"""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from library.training.loop import LoopState


_LOOP_MODULE_NAME = "library.training.loop"
logger = logging.getLogger(__name__)


class _OneArgDependency:
    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __call__(self, value):
        return getattr(sys.modules[_LOOP_MODULE_NAME], self.name)(value)


class _TwoArgDependency:
    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __call__(self, first, second):
        return getattr(sys.modules[_LOOP_MODULE_NAME], self.name)(first, second)


class _MetricContextDependency:
    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __call__(self, *, args, network):
        return getattr(sys.modules[_LOOP_MODULE_NAME], self.name)(
            args=args, network=network
        )


class _RunValidationDependency:
    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __call__(
        self,
        trainer,
        ctx,
        val,
        *,
        val_loss_recorder,
        epoch,
        global_step,
        progress_bar,
        progress_desc,
        postfix_label,
        log_avg_key,
        log_div_key,
        logging_fn,
    ):
        return getattr(sys.modules[_LOOP_MODULE_NAME], self.name)(
            trainer,
            ctx,
            val,
            val_loss_recorder=val_loss_recorder,
            epoch=epoch,
            global_step=global_step,
            progress_bar=progress_bar,
            progress_desc=progress_desc,
            postfix_label=postfix_label,
            log_avg_key=log_avg_key,
            log_div_key=log_div_key,
            logging_fn=logging_fn,
        )


class _StepContextDependency:
    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __call__(self, *, args, accelerator, network, weight_dtype):
        return getattr(sys.modules[_LOOP_MODULE_NAME], self.name)(
            args=args,
            accelerator=accelerator,
            network=network,
            weight_dtype=weight_dtype,
        )


_recent_step_seconds = _OneArgDependency("_recent_step_seconds")
_current_stage_fields = _OneArgDependency("_current_stage_fields")
personalization_metrics = _OneArgDependency("personalization_metrics")
collect_metrics = _TwoArgDependency("collect_metrics")
MetricContext = _MetricContextDependency("MetricContext")
step_validation_due = _TwoArgDependency("step_validation_due")
run_validation = _RunValidationDependency("run_validation")
epoch_validation_due = _TwoArgDependency("epoch_validation_due")
StepCtx = _StepContextDependency("StepCtx")

def _cuda_memory_logs(device) -> dict[str, float]:
    try:
        torch_device = torch.device(device)
        if torch_device.type != "cuda" or not torch.cuda.is_available():
            return {}
        idx = torch_device.index
        if idx is None:
            idx = torch.cuda.current_device()
        allocated = torch.cuda.memory_allocated(idx)
        reserved = torch.cuda.memory_reserved(idx)
        max_allocated = torch.cuda.max_memory_allocated(idx)
        max_reserved = torch.cuda.max_memory_reserved(idx)
    except torch.cuda.OutOfMemoryError:
        raise
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("CUDA memory statistics probe failed (%s)", type(exc).__name__)
        return {}
    gib = float(1024**3)
    return {
        "cuda/memory_allocated_gb": allocated / gib,
        "cuda/memory_reserved_gb": reserved / gib,
        "cuda/max_memory_allocated_gb": max_allocated / gib,
        "cuda/max_memory_reserved_gb": max_reserved / gib,
    }

def _log_step(  # guard-ok: 纯搬家保持基线函数体与日志顺序完全一致
    trainer,
    state: LoopState,
    *,
    loss,
    step: int,
    epoch: int,
    keys_scaled,
    mean_norm,
    maximum_norm,
    max_mean_logs,
) -> None:
    args = state.args
    log_every = max(1, int(getattr(args, "log_every_n_steps", 1) or 1))
    # Gate on sync_gradients: with gradient_accumulation_steps > 1 the
    # dataloader fires this hook once per micro-batch but global_step only
    # advances on sync. Without the gate, log_every_n_steps decides the same
    # answer for every micro-batch in an accumulation cycle, producing bursts
    # of N back-to-back tracker writes followed by N silent ones (exactly the
    # "sometimes honored, sometimes ignored" pattern).
    should_log_step = (
        state.accelerator.sync_gradients
        # E3: a discarded window produces no new step, so step-level progress and
        # validation ticks must not fire a second time for the previous step index.
        and bool(getattr(state, "window_boundary_committed", True))
        and (
            (state.global_step % log_every == 0)
            or (state.global_step >= args.max_train_steps)
        )
    )

    # E3: the training ``LossRecorder`` is written by
    # ``window_accounting.commit_window()`` once the whole window is known to be
    # committed — the committed window publishes all of its micro-batch losses, a
    # replayed one publishes the replay's values, and a discarded window publishes
    # nothing. Nothing is recorded per micro-batch here, so the finite prefix of a
    # failed attempt can no longer leak into the epoch average.
    if should_log_step:
        from library.training.auto_block_swap.monitor import observe_training

        observe_training(args, state.accelerator.device, state.global_step)
    avr_loss: float = state.loss_recorder.moving_average
    memory_logs = _cuda_memory_logs(state.accelerator.device) if should_log_step else {}
    recent_step_seconds = _recent_step_seconds(state)
    logs = {}
    if recent_step_seconds is not None:
        logs["recent_s_per_step"] = f"{recent_step_seconds:.2f}"
    logs["avr_loss"] = avr_loss
    logs.update(memory_logs)
    from library.training.auto_block_swap.online import metrics as dynamic_swap_metrics

    logs.update(dynamic_swap_metrics(state))
    logs.update(_current_stage_fields(state))
    logs.update(
        personalization_metrics(
            getattr(getattr(trainer, "_state", None), "personalization_observer", {})
        )
    )
    _unwrapped_net = state.accelerator.unwrap_model(state.network)
    # Refresh router_H only on log cadence — get_router_entropy → full
    # get_router_stats compute (with D2H syncs) is wasted if the only
    # consumer is the progress-bar postfix. Cache last value on trainer
    # so tqdm shows a stale value harmlessly between log steps.
    if getattr(_unwrapped_net, "_use_hydra", False) and should_log_step:
        _router_H = _unwrapped_net.get_router_entropy()
        if _router_H is not None:
            trainer._last_router_H_postfix = _router_H
    _router_H_cached = getattr(trainer, "_last_router_H_postfix", None)
    if _router_H_cached is not None:
        logs["router_H"] = f"{_router_H_cached:.3f}"
    state.progress_bar.set_postfix(refresh=False, **{**max_mean_logs, **logs})

    # The Phase-0 progress sink (GUI / daemon progress bar tails progress.jsonl)
    # needs `step` events even with no tracker configured. When tracking, the
    # step_logging call below already feeds the sink via dispatch_logs; emit a
    # lightweight event directly only when untracked, so the bar advances
    # without paying for the full generate_step_logs + collect_metrics path.
    progress_sink = getattr(trainer, "progress_sink", None)
    if should_log_step and not state.is_tracking and progress_sink is not None:
        progress_sink.log(logs, global_step=state.global_step, epoch=epoch + 1)

    if state.is_tracking and should_log_step:
        cached_scalar = getattr(state, "_last_microbatch_loss_scalar", None)
        current_loss = (
            float(cached_scalar)
            if cached_scalar is not None
            else float(loss.detach().item())
        )
        logs = trainer.generate_step_logs(
            args,
            current_loss,
            avr_loss,
            state.lr_scheduler,
            state.lr_descriptions,
            state.optimizer,
            keys_scaled,
            mean_norm,
            maximum_norm,
            None,  # mean_grad_norm — not tracked here
            None,  # mean_combined_norm — not tracked here
        )
        if recent_step_seconds is not None:
            logs["recent_s_per_step"] = recent_step_seconds
        logs.update(memory_logs)
        producers = [_unwrapped_net, *trainer._adapters]
        logs.update(
            collect_metrics(
                producers,
                MetricContext(args=args, network=_unwrapped_net),
            )
        )
        trainer.step_logging(state.accelerator, logs, state.global_step, epoch + 1)

def _maybe_run_step_validation(trainer, state: LoopState, epoch: int) -> None:
    args = state.args
    should_validate_step = step_validation_due(args, state.global_step)
    if (
        state.accelerator.sync_gradients
        # E3: a discarded window yields no new step, so re-dispatching step
        # validation for the same ``global_step`` is pure duplicate work.
        and bool(getattr(state, "window_boundary_committed", True))
        and state.validation_steps > 0
        and should_validate_step
    ):
        run_validation(
            trainer,
            state.train_ctx,
            state.val_ctx,
            val_loss_recorder=state.val_step_loss_recorder,
            epoch=epoch,
            global_step=state.global_step,
            progress_bar=state.progress_bar,
            progress_desc="validation steps",
            postfix_label="val_avg_loss",
            log_avg_key="loss/validation/step_average",
            log_div_key="loss/validation/step_divergence",
            logging_fn=trainer.step_logging,
        )

def _run_epoch_validation(trainer, state: LoopState, epoch: int) -> None:
    args = state.args
    should_validate_epoch = epoch_validation_due(args, epoch)
    if should_validate_epoch and len(state.val_ctx.dataloader) > 0:
        run_validation(
            trainer,
            state.train_ctx,
            state.val_ctx,
            val_loss_recorder=state.val_epoch_loss_recorder,
            epoch=epoch,
            global_step=state.global_step,
            progress_bar=state.progress_bar,
            progress_desc="epoch validation steps",
            postfix_label="val_epoch_avg_loss",
            log_avg_key="loss/validation/epoch_average",
            log_div_key="loss/validation/epoch_divergence",
            logging_fn=trainer.epoch_logging,
        )

def _log_epoch_average(trainer, state: LoopState, epoch: int) -> None:
    if not state.is_tracking:
        return
    logs = {"loss/epoch_average": state.loss_recorder.moving_average}
    trainer.epoch_logging(state.accelerator, logs, state.global_step, epoch + 1)

def _run_adapter_epoch_hooks(trainer, state: LoopState) -> None:
    """Per-method end-of-epoch hooks (IP-Adapter diagnostic dump, …).
    Main process only — adapters that need cross-rank reduction should do
    that internally."""
    if not (trainer._adapters and state.accelerator.is_main_process):
        return
    epoch_end_ctx = StepCtx(
        args=state.args,
        accelerator=state.accelerator,
        network=state.network,
        weight_dtype=state.weight_dtype,
    )
    for adapter in trainer._adapters:
        adapter.on_epoch_end(epoch_end_ctx)
