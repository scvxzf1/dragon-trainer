"""The wired MOSS PP trainer session (train_session dispatch target).

This module is the *only* execution entry for a pipeline-parallel training run
in the production trainer path.  ``train_session._run_training_session`` forks
here after the shared cache / model / network setup and before
``setup_optimizer_and_dataloader``; everything below reuses the shared
skeleton's helpers (dataset strategies, optimizer factory, scheduler builder,
metadata builder, LoRA saver) instead of copying the 840-line session or the
1853-line loop.

Step semantics (frozen contract §4):

* ``global_step`` counts **consumed pipeline steps** (skips included);
* ``effective_step`` advances only on a successful optimizer step;
* the LR scheduler advances only on a successful step -- never together with
  ``global_step``;
* the fp16 skip decision is the PP transaction's unanimous verdict.

Checkpoint semantics:

* per-rank stage weights / optimizer / fp16 state come from
  :mod:`library.training.pp.checkpoint` (new run root per save, negotiated,
  never overwriting user artifacts);
* scheduler / per-rank RNG / data cursor / run identity come from
  :mod:`library.training.pp.trainer_resume`, validated before apply;
* ``accelerator.save_state`` / ``load_state`` are never called (the
  ``pp_accelerate_checkpoint_unsupported`` guard stays armed);
* the final LoRA is written in the ordinary output format by rank 0 after
  gathering every stage's adapter state into its own network.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import time
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from library.training.pp.errors import (
    CODE_BACKEND_MULTIBACKEND_REQUIRED,
    CODE_CHECKPOINT_INCOMPLETE,
    CODE_CONFIG_INVALID,
    CODE_GRAD_SCALER_MISSING,
    CODE_RESUME_NO_WORK,
    CODE_STAGE_CONTRACT,
    CODE_WORLD_SIZE_MISMATCH,
    PipelineParallelError,
)
from library.training.precision_report import notify as precision_notify, observe as precision_observe

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PpSessionHandoff:
    """Everything the shared session setup already prepared for this run."""

    args: Any
    accelerator: Any
    network: Any
    unet: Any
    vae: Any
    vae_dtype: Any
    text_encoders: Any
    train_dataset_group: Any
    val_dataset_group: Any
    collator: Any
    weight_dtype: torch.dtype
    save_dtype: Any
    tokenizers: Any
    training_started_at: float
    session_id: int
    model_version: Any
    use_user_config: bool
    use_dreambooth_method: bool
    text_encoding_strategy: Any
    tokenize_strategy: Any
    train_unet: bool
    train_text_encoder: bool
    net_kwargs: dict | None = None


@dataclass
class PpLoopCounters:
    global_step: int = 0
    effective_step: int = 0
    skipped: int = 0
    epoch: int = 0
    batch_index: int = 0
    last_loss: float | None = None


def _distributed(group=None) -> bool:
    import torch.distributed as dist

    return bool(dist.is_available() and dist.is_initialized())


def validate_pp_process_group(accelerator) -> None:
    """The shared validator: first init must be the multi-backend PP group."""

    from library.runtime.accelerator import validate_pp_process_group_backend

    validate_pp_process_group_backend(accelerator)


def require_shared_pp_seed(seed, *, group=None) -> int:
    """Reject a per-rank seed disagreement before any loader or RNG is built."""

    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise PipelineParallelError(
            CODE_CONFIG_INVALID,
            f"PP requires an explicit integer seed in 0..2**32-1; got {seed!r}",
        )
    if dist.is_available() and dist.is_initialized():
        gathered = [None] * dist.get_world_size(group)
        dist.all_gather_object(gathered, seed, group=group)
        if any(item != seed for item in gathered):
            raise PipelineParallelError(
                CODE_CONFIG_INVALID,
                f"PP ranks disagree on seed: {gathered}; launch every rank with "
                "the same explicit integer seed",
            )
    return seed


def build_pp_train_dataloader(args, dataset_group, collator):
    """The unsharded, per-epoch-deterministic loader both stages iterate.

    Same dataset, same collator and the same resolve_loader_batch contract as
    the ordinary path; no ``accelerator.prepare`` (that would install a
    DistributedSampler and shard the batch between the stages).  The shuffle
    order is pinned to ``(seed, epoch)`` through a dedicated generator, so the
    batch identity survives a resume without depending on mid-epoch RNG state.
    """

    from library.training.dataloader_batch import resolve_loader_batch

    dataset_group.set_current_strategies()
    batch_plan = resolve_loader_batch(args, dataset_group)
    args._dataloader_batch_plan = batch_plan.as_dict()
    n_workers = min(getattr(args, "max_data_loader_n_workers", 0) or 0, os.cpu_count() or 1)
    kwargs = {
        "batch_size": batch_plan.loader_batch_size,
        "collate_fn": collator,
        "num_workers": n_workers,
        "pin_memory": getattr(args, "dataloader_pin_memory", False),
    }
    if n_workers > 0:
        kwargs["prefetch_factor"] = getattr(args, "dataloader_prefetch_factor", 2)
    generator = torch.Generator()
    generator.manual_seed(int(getattr(args, "seed", 0) or 0))
    return torch.utils.data.DataLoader(dataset_group, shuffle=True, generator=generator, **kwargs)


def derive_run_id(args, family: str = "moss_image") -> str:
    """A deterministic, identical-on-every-rank run identity."""

    import hashlib

    # Run material only: the identity must survive a resume into a different
    # output directory while still binding seed / run name / step budget.
    material = "|".join(
        str(part)
        for part in (
            family,
            getattr(args, "seed", None),
            getattr(args, "output_name", None),
        )
    )
    # Full 64-hex digest: the PP checkpoint identity validator accepts
    # sha256 content digests only.
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def run_identity(run_id: str, args) -> dict[str, str]:
    """The run identity is one pipeline-wide fact: no rank component."""

    # Identity values must be sha256 content digests (validate_identity);
    # ``run_id`` already is the full sha256 of the run material.
    return {"run": run_id}


def _build_family_trainer_runtime(
    args,
    accelerator,
    network,
    unet,
    *,
    latent_shape,
    dtype,
    runtime_builder,
    stage_adapters_fn,
    release_submodules_fn=None,
    move_surviving_to_device: bool = True,
    freeze_non_adapter_base: bool = False,
    log_moved: bool = False,
    **builder_extra,
):
    """Shared trainer-side PP runtime assembly across all wired model families."""

    import torch.distributed as dist

    from library.training.pp.contract import PipelineRuntimeConfig

    config = PipelineRuntimeConfig.from_config(args)
    world_size = int(accelerator.num_processes)
    rank = dist.get_rank() if _distributed() else 0
    is_last = rank == int(config.stages) - 1
    device = accelerator.device
    scaler = _last_stage_scaler(device, is_last)
    network.to(device=device)
    if freeze_non_adapter_base:
        adapter_ids = {id(p) for p in network.parameters()}
        for parameter in unet.parameters():
            parameter.requires_grad_(id(parameter) in adapter_ids)
    runtime = runtime_builder(
        unet,
        config=config,
        rank=rank,
        world_size=world_size,
        device=device,
        latent_shape=latent_shape,
        dtype=dtype,
        network=network,
        scaler=scaler,
        optimizer_factory=_stage_optimizer_factory(args),
        max_grad_norm=getattr(args, "max_grad_norm", None),
        **builder_extra,
    )
    # Use the same ownership as the optimizer and checkpoint writer, including
    # adapters outside the main block list (e.g. Krea-2 text fusion).
    stage_module = getattr(runtime, "stage_module", None)
    owned_modules = getattr(stage_module, "adapter_modules", None)
    if owned_modules is None:
        owned_modules = stage_adapters_fn(network, runtime.layout)
    owned_ids = {id(module) for module in owned_modules}
    for module in getattr(network, "unet_loras", []) or []:
        if id(module) not in owned_ids:
            module.to("cpu")
    if release_submodules_fn is not None:
        release_submodules_fn(unet, is_first=runtime.layout.is_first)
    _release_foreign_stage_weights(
        unet, runtime.layout, network=network, device=device, owned_ids=owned_ids
    )
    if move_surviving_to_device:
        moved = _move_surviving_stage_tensors_to_device(
            unet, runtime, network, rank=rank, device=device
        )
        if log_moved:
            print(f"[pp] rank={rank} stage ready, moved {moved} tensors", flush=True)
    return runtime


def build_moss_trainer_runtime(args, accelerator, network, unet, *, latent_shape, max_text_tokens, dtype=None):
    """Build this rank's stage-local runtime (real MOSS PP runtime only)."""

    from library.models.moss_image.pipeline_parallel import (
        moss_stage_adapter_modules,
        release_moss_foreign_submodules,
    )
    from library.training.pp.moss_runtime import build_moss_pipeline_runtime

    return _build_family_trainer_runtime(
        args,
        accelerator,
        network,
        unet,
        latent_shape=latent_shape,
        dtype=dtype,
        runtime_builder=build_moss_pipeline_runtime,
        stage_adapters_fn=moss_stage_adapter_modules,
        release_submodules_fn=release_moss_foreign_submodules,
        move_surviving_to_device=True,
        freeze_non_adapter_base=True,
        max_text_tokens=max_text_tokens,
    )


def _last_stage_scaler(device, is_last: bool):
    if not is_last:
        return None
    try:
        scaler = torch.amp.GradScaler(device.type)
    except (TypeError, AttributeError):  # pragma: no cover - older torch
        scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None
    if scaler is None:
        raise PipelineParallelError(
            "pp_grad_scaler_missing",
            "the last PP stage needs a GradScaler for plain fp16 training",
        )
    return scaler


def _stage_optimizer_factory(args):
    """Per-stage ``get_optimizer`` over that stage's trainable parameters."""

    from library.training.optimizers import get_optimizer

    return lambda stage_module: get_optimizer(
        args, list(stage_module.trainable_parameters())
    )[2]  # get_optimizer returns the (name, args, optimizer) triple


def _layout_adapter_ids(network, layout) -> set[int] | None:
    """Best-effort ownership for release callers without a built stage's table."""

    if getattr(layout, "block_indices", None) is not None:
        from library.training.pp.krea2_runtime import Krea2StageLayout, adapter_modules_for_stage
        from library.training.pp.placement import stage_adapter_modules

        resolve = (
            adapter_modules_for_stage if isinstance(layout, Krea2StageLayout) else stage_adapter_modules
        )
    elif getattr(layout, "layer_indices", None) is not None:
        from library.models.moss_image.pipeline_parallel import moss_stage_adapter_modules

        resolve = moss_stage_adapter_modules
    else:
        logger.warning(
            "PP adapter ownership unknown: no block_indices or layer_indices, keeping references"
        )
        return None

    try:
        owned = {id(module) for module in resolve(network, layout)}
    except (PipelineParallelError, AttributeError) as exc:
        logger.warning("PP adapter ownership unknown, keeping references: %s", exc)
        return None
    # An empty inferred match cannot establish that every adapter is foreign.
    if not owned:
        logger.warning("PP adapter ownership unknown: no layout matches, keeping references")
        return None
    return owned


def _release_foreign_stage_weights(
    model, layout, *, network, device, owned_ids: set[int] | None = None
) -> None:
    """Drop the blocks this stage does not own so PP actually saves weights.

    Stage modules *borrow* their slice from the full model, so ``model.blocks``
    still holds every layer and each rank would carry the whole DiT.  The
    release is opt-in by design (it is the only destructive placement op), so
    the trainer has to ask for it explicitly.

    An attached adapter keeps an ``org_module_ref`` back-pointer to the layer it
    wraps; a foreign adapter's pointer would keep a dropped layer alive.  Those
    back-pointers are cleared for foreign adapters only -- their LoRA tensors
    stay untouched, so checkpoint saving and stage gathering are unaffected.
    """

    from library.training.pp.placement import release_foreign_blocks

    blocks = getattr(model, "blocks", None)
    container = "blocks"
    if blocks is None:
        blocks = getattr(model, "layers", None)
        container = "layers"
    if blocks is None:
        logger.warning("PP skipping foreign weight release: model has neither blocks nor layers")
        return
    block_range = getattr(layout, "block_range", None) or getattr(layout, "layer_range", None)
    if block_range is None:
        logger.warning("PP skipping foreign weight release: layout has no block_range or layer_range")
        return
    start, end = block_range
    if (start, end) == (0, len(blocks)):
        return
    adapters = getattr(network, "unet_loras", ()) or ()
    if adapters and owned_ids is None:
        owned_ids = _layout_adapter_ids(network, layout)
    if owned_ids is not None:
        for adapter in adapters:
            if id(adapter) in owned_ids:
                continue
            ref = getattr(adapter, "org_module_ref", None)
            if isinstance(ref, list) and ref:
                ref[0] = None
            if hasattr(adapter, "org_forward"):
                adapter.org_forward = None
    release_foreign_blocks(model, layout, container=container, block_range=(start, end))
    gc.collect()
    if getattr(device, "type", "") == "cuda":
        torch.cuda.empty_cache()


def _move_surviving_stage_tensors_to_device(
    unet, runtime, network, *, rank: int, device: torch.device
) -> int:
    """Move only surviving stage-owned base tensors to ``device`` and verify zero CPU leftovers."""

    moved = 0
    if device.type != "cpu":
        for tensor in list(unet.parameters()) + list(unet.buffers()):
            if tensor.device.type == "cpu":
                tensor.data = tensor.data.to(device)
                moved += 1
        for tensor in list(runtime.stage_module.parameters()) + list(
            runtime.stage_module.buffers()
        ):
            if tensor.device.type == "cpu":
                tensor.data = tensor.data.to(device)
                moved += 1
        owned_param_ids = {id(t) for t in runtime.stage_module.trainable_parameters()}
        leftovers = [
            f"base:{n}" for n, t in unet.named_parameters() if t.device.type == "cpu"
        ] + [
            f"adapter:{n}"
            for n, t in network.named_parameters()
            if id(t) in owned_param_ids and t.requires_grad and t.device.type == "cpu"
        ]
        if leftovers:
            raise PipelineParallelError(
                CODE_STAGE_CONTRACT,
                f"rank {rank} still holds CPU tensors after the stage move "
                f"({len(leftovers)} found, first few: {leftovers[:8]}); a cpu weight "
                "here surfaces as an ATen device mismatch inside forward",
            )
    return moved


def build_anima_trainer_runtime(args, accelerator, network, unet, *, latent_shape, max_text_tokens=None, dtype=None):
    """Build this rank's Anima stage-local runtime (library-level, wired)."""

    del max_text_tokens
    from library.training.pp.placement import (
        release_anima_foreign_submodules,
        stage_adapter_modules,
    )
    from library.training.pp.runtime import build_anima_pipeline_runtime

    return _build_family_trainer_runtime(
        args,
        accelerator,
        network,
        unet,
        latent_shape=latent_shape,
        dtype=dtype,
        runtime_builder=build_anima_pipeline_runtime,
        stage_adapters_fn=stage_adapter_modules,
        release_submodules_fn=release_anima_foreign_submodules,
        move_surviving_to_device=True,
        freeze_non_adapter_base=True,
        log_moved=True,
    )


def build_krea2_trainer_runtime(
    args, accelerator, network, unet, *, latent_shape, max_text_tokens=None, dtype=None
):
    """Build this rank's Krea-2 stage-local runtime (library-level, wired)."""

    from library.training.pp.krea2_runtime import (
        adapter_modules_for_stage,
        build_krea2_pipeline_runtime,
    )

    if max_text_tokens is None:
        raise PipelineParallelError(
            CODE_CONFIG_INVALID,
            "the Krea-2 PP runtime needs max_text_tokens from the first batch's "
            "cached text encoder output",
        )
    return _build_family_trainer_runtime(
        args,
        accelerator,
        network,
        unet,
        latent_shape=latent_shape,
        dtype=dtype,
        runtime_builder=build_krea2_pipeline_runtime,
        stage_adapters_fn=adapter_modules_for_stage,
        move_surviving_to_device=False,
        freeze_non_adapter_base=True,
        max_text_tokens=int(max_text_tokens),
        release_foreign=True,
    )


def _loss_collective_device(runtime):
    """Device for the loss all-reduce: resolve this rank's actual stage device."""

    for name in ("device", "_device"):
        candidate = getattr(runtime, name, None)
        if isinstance(candidate, torch.device):
            return candidate
    stage = getattr(runtime, "_stage", None) or getattr(runtime, "stage", None)
    stage_dev = getattr(stage, "device", None)
    if isinstance(stage_dev, torch.device):
        return stage_dev
    stage_mod = getattr(runtime, "stage_module", None)
    if stage_mod is not None:
        for param in stage_mod.trainable_parameters():
            return param.device
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


_loss_warning_times: dict[str, float] = {}


def _warn_loss_collective(message: str, exc: Exception) -> None:
    """Report each loss fallback at most once a minute per rank."""

    now = time.monotonic()
    last = _loss_warning_times.get(message)
    if last is None or now - last >= 60:
        _loss_warning_times[message] = now
        logger.warning("PP %s (%s: %s)", message, type(exc).__name__, exc)


def _broadcast_step_loss(local, runtime):
    """Sum the per-rank step loss so the progress line is meaningful on every rank.

    Only the trailing stage evaluates the loss, so every other rank would log
    ``loss=None`` and the pipeline's loss curve would be invisible.  All ranks
    run ``pp_train_step``, so this collective is safe.  The (loss, has_loss)
    pair keeps "no rank produced a loss" distinguishable from a real zero.
    """

    if not dist.is_available() or not dist.is_initialized():
        return local
    group = getattr(runtime, "process_group", None) or getattr(runtime, "_group", None)
    # Use a CPU float64 pair whenever Gloo is available on the group (compatible
    # with both pure-Gloo and 2D cpu:gloo,cuda:nccl groups without risking NCCL
    # device misbinding); fall back to this rank's stage device for pure-NCCL.
    try:
        backend = str(dist.get_backend(group) if group is not None else dist.get_backend()).lower()
    except Exception as exc:
        _warn_loss_collective("loss backend detection failed, trying all-reduce on CPU", exc)
        backend = ""
    coll_dev = (
        _loss_collective_device(runtime)
        if backend == "nccl"
        else torch.device("cpu")
    )
    payload = torch.zeros(2, dtype=torch.float64, device=coll_dev)
    if local is not None:
        payload[0] = float(local)
        payload[1] = 1.0
    try:
        dist.all_reduce(payload, op=dist.ReduceOp.SUM, group=group)
    except Exception as exc:
        _warn_loss_collective("loss all-reduce failed, keeping the local value", exc)
        return local
    return float(payload[0].item()) if float(payload[1].item()) > 0 else None


def pp_train_step(runtime, inputs, counters: PpLoopCounters, *, scheduler=None) -> None:
    """One whole pipeline step with the frozen §4 semantics (family-blind)."""

    stage_dev = _loss_collective_device(runtime)
    on_cuda = stage_dev.type == "cuda" and torch.cuda.is_available()
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(stage_dev)
    started = time.perf_counter()
    runtime.zero_grad()
    result = runtime.step(
        inputs.wire_for(runtime),
        target=inputs.target if runtime.is_last else None,
        losses=[],
        **inputs.step_kwargs(runtime),
    )
    # MOSS runtime.step returns (prediction, losses); the Anima library runtime
    # returns a PpStepResult. Normalize without changing either contract.
    if hasattr(result, "losses") and hasattr(result, "topology"):
        prediction, losses = result.prediction, list(result.losses)
    else:
        prediction, losses = result
    if int(os.environ.get("KREA2_PP_LOSS_PROBE", "0") or 0):
        print(
            f"[lossprobe] step={counters.global_step} n_losses={len(losses)} "
            f"vals={[round(float(v), 6) for v in losses]} is_last={runtime.is_last}",
            flush=True,
        )
    precision_observe("pp_optimizer", counters)
    outcome = runtime.optimizer_step()
    # Check the shared scale on every stage, including ranks without losses.
    # GradScaler backoff can legitimately take this step's scale below one.
    scale = outcome.scale
    if not math.isfinite(scale) or scale <= 0:
        raise PipelineParallelError(
            CODE_GRAD_SCALER_MISSING,
            f"fp16 scale must be finite and positive, got {scale!r}",
        )
    counters.global_step += 1
    counters.skipped += 1 if outcome.skipped else 0
    precision_observe("pp_optimizer", counters, outcome)
    # Reset before the per-rank loss is computed.  Only the trailing stage fills
    # it in, and the cross-rank SUM at the end of this function must see *only*
    # this step's contribution -- without the reset a non-trailing rank carried
    # the previous step's aggregated value into the next sum, so the progress
    # line read 0.18, 0.36, 0.54, ... (n x the real per-step loss) and looked
    # like an inexorable divergence.
    counters.last_loss = None
    if outcome.skipped:
        counters.last_loss = None
    else:
        counters.effective_step += 1
        if scheduler is not None:
            scheduler.step()
        if losses:
            # Display口径 = the whole-batch mean, not the last microbatch: each
            # logged loss already carries the schedule's 1/n_microbatches
            # factor, so summing the (scale-restored) values reproduces the
            # single-device whole-batch MSE exactly (equal-size microbatches).
            # Verified on the equivalence fixture: sum(scaled) == full-batch
            # MSE bit-equal, while losses[-1] alone reads ~0.5x low at m=2.
            values = [
                float(value if not torch.is_tensor(value)
                      else value.detach().float()) / scale
                for value in losses
            ]
            counters.last_loss = float(sum(values))
    # Every rank must reach this collective, so it sits outside the branches.
    # Without it the trailing stage's loss never appears in the progress line.
    counters.last_loss = _broadcast_step_loss(counters.last_loss, runtime)
    # Per-step wall time: the only number that says whether 1F1B + block swap is
    # worth its PCIe traffic.  Runs after every collective so it measures the
    # whole step, and is printed every step (a mean hides the first-step cost).
    # Gate explicit stream synchronization behind step 1 or opt-in wall-clock
    # profiling so steady-state PP steps overlap tail optimizer kernels with
    # next-step H2D prep without emitting per-step cudaStreamSynchronize stalls.
    if on_cuda and (
        counters.global_step == 1
        or bool(int(os.environ.get("ANIMA_PP_SYNC_WALL", "0") or 0))
    ):
        torch.cuda.synchronize(stage_dev)
    elapsed = time.perf_counter() - started
    print(
        f"[pp] step {counters.global_step} wall={elapsed:.2f}s "
        f"peak={torch.cuda.max_memory_allocated(stage_dev) / 2**30:.2f}GiB"
        if on_cuda
        else f"[pp] step {counters.global_step} wall={elapsed:.2f}s",
        flush=True,
    )
    del prediction


def _bundle_root(args, run_id: str, step: int):
    return os.path.join(str(args.output_dir), "pp_runs", f"{run_id}-step{int(step)}")


def _should_skip_pp_bundle(root: str, *, allow_existing: bool, group) -> bool:
    """Agree before any rank returns or enters the checkpoint save protocol."""

    from library.training.pp.checkpoint_artifacts import manifest_path, stage_path
    from library.training.pp.trainer_resume import trainer_state_path

    distributed = dist.is_available() and dist.is_initialized()
    world_size = dist.get_world_size(group) if distributed else 2
    decision = "save"
    try:
        if allow_existing and Path(root).exists():
            # The manifest is published before the per-rank trainer payloads.
            required = [manifest_path(root)]
            for rank in range(world_size):
                required.extend((stage_path(root, rank), trainer_state_path(root, rank)))
            missing = [path.name for path in required if not path.is_file()]
            decision = f"missing {', '.join(missing)}" if missing else "skip"
    except OSError as exc:
        decision = f"cannot inspect bundle: {exc}"

    decisions = [decision]
    if distributed:
        decisions = [None] * world_size
        dist.all_gather_object(decisions, decision, group=group)
    if all(item == "skip" for item in decisions):
        return True
    if all(item == "save" for item in decisions):
        return False
    raise PipelineParallelError(
        CODE_CHECKPOINT_INCOMPLETE,
        f"incomplete PP bundle or inconsistent rank views at {root}: {decisions}",
    )


def save_pp_bundle(args, runtime, *, counters: PpLoopCounters, scheduler, run_id: str, accelerator, family: str = "moss_image", allow_existing: bool = True) -> str:
    """Save the negotiated PP bundle + trainer-level state; never overwrite."""

    from library.training.pp.checkpoint import save_distributed_checkpoint
    from library.training.pp.trainer_resume import (
        capture_trainer_payload,
        save_trainer_resume,
    )

    root = _bundle_root(args, run_id, counters.global_step)
    group = getattr(runtime, "process_group", None) or getattr(runtime, "_group", None)
    # The decision gather synchronizes both stages before rank 0 creates
    # the new run root (including its parents) in save_distributed_checkpoint.
    if _should_skip_pp_bundle(root, allow_existing=allow_existing, group=group):
        logger.info("PP bundle for step %s already exists at %s; skipping", counters.global_step, root)
        return str(root)
    result = save_distributed_checkpoint(
        root, runtime,
        step=int(counters.global_step),
        identity=run_identity(run_id, args),
        group=group,
    )
    payload = capture_trainer_payload(
        rank=runtime.layout.stage_index,
        run_id=run_id,
        family=family,
        global_step=counters.global_step,
        effective_step=counters.effective_step,
        epoch=counters.epoch,
        batch_index=counters.batch_index,
        lr_scheduler=scheduler,
        seed=getattr(args, "seed", None),
    )
    save_trainer_resume(root, rank=runtime.layout.stage_index, payload=payload, group=group)
    # Every rank must have its stage file and trainer payload on disk before the
    # completeness check / LATEST.json pointer makes the bundle look finished.
    if dist.is_available() and dist.is_initialized():
        dist.barrier(group=group)
    if accelerator.is_main_process:
        pointer = os.path.join(str(args.output_dir), "pp_runs", "LATEST.json")
        with open(pointer, "w", encoding="utf-8") as handle:
            json.dump({"run_id": run_id, "root": str(result.root), "step": int(result.step)}, handle)
        logger.info("PP bundle saved: %s (step %s)", result.root, result.step)
    return str(result.root)


def resume_pp_bundle(args, runtime, *, scheduler, run_id: str, group=None, family: str = "moss_image"):
    """Restore the full PP bundle or warm-start from its adapter weights."""

    from library.training.pp.checkpoint import (
        apply_distributed_checkpoint,
        load_distributed_checkpoint,
        prepare_distributed_checkpoint,
    )
    from library.training.pp.trainer_resume import (
        apply_trainer_resume,
        read_trainer_resume,
        require_exact_resume_or_opt_in,
        require_new_warm_start_outputs,
    )

    root = str(args.resume)
    mode = require_exact_resume_or_opt_in(root, args, family=family, group=group)
    if mode == "weights_only":
        require_new_warm_start_outputs(args, run_id, group=group)
        state = load_distributed_checkpoint(root, runtime, group=group, weights_only=True)
        return mode, state, None

    identity = run_identity(run_id, args)
    state = prepare_distributed_checkpoint(root, runtime, identity=identity, group=group)
    payload = read_trainer_resume(
        root,
        rank=runtime.layout.stage_index,
        run_id=run_id,
        family=family,
        expected_step=int(state.step),
        expected_seed=args.seed,
        group=group,
    )
    apply_distributed_checkpoint(state, runtime, group=group)
    apply_trainer_resume(payload, lr_scheduler=scheduler, group=group)
    return mode, state, payload


def _gather_final_adapter_state(runtime) -> dict[str, dict]:
    """Gather every stage's adapter state onto this rank (CPU tensors)."""

    import torch.distributed as dist

    from library.training.pp.checkpoint_state import stage_adapter_state

    local = stage_adapter_state(runtime.stage_module)
    if not _distributed():
        return local
    gathered: list = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    merged: dict[str, dict] = {}
    for entry in gathered:
        for name, state in (entry or {}).items():
            if name in merged:
                raise PipelineParallelError(
                    "pp_checkpoint_state_mismatch",
                    f"adapter {name!r} is claimed by two stages; the full LoRA "
                    "output cannot be assembled unambiguously",
                )
            merged[name] = state
    return merged


def save_final_lora(trainer, args, runtime, handoff, counters, metadata, minimum_metadata, *, warm_start: bool = False) -> str:
    """Write the ordinary-format LoRA output (rank 0) from gathered states."""

    from library.training.checkpoints import CheckpointSaver, get_last_ckpt_name

    saver = CheckpointSaver(
        args=args,
        accelerator=handoff.accelerator,
        save_dtype=handoff.save_dtype,
        metadata=metadata,
        minimum_metadata=minimum_metadata,
        get_sai_model_spec_fn=trainer.get_sai_model_spec,
        current_epoch=counters.epoch,
        current_step=counters.effective_step,
        progress_sink=None,
    )
    network = handoff.network
    unwrapped = handoff.accelerator.unwrap_model(network)
    module_by_name = {lora.lora_name: lora for lora in unwrapped.unet_loras}
    for name, state in _gather_final_adapter_state(runtime).items():
        module = module_by_name.get(name)
        if module is None:
            raise PipelineParallelError(
                "pp_checkpoint_state_mismatch",
                f"gathered adapter {name!r} has no module on rank 0's network",
            )
        module.load_state_dict(
            {key: value.float() for key, value in state.items()}, strict=True
        )
    output = os.path.join(args.output_dir, get_last_ckpt_name(args, "." + args.save_model_as))
    if warm_start:
        from library.training.pp.trainer_resume import save_warm_start_lora

        save_warm_start_lora(
            saver, Path(output), network, steps=counters.effective_step, epoch=counters.epoch + 1
        )
    else:
        saver.save_final(network, counters.effective_step, counters.epoch + 1)
    return output


__all__ = [
    "PpLoopCounters",
    "PpSessionHandoff",
    "build_anima_trainer_runtime",
    "build_moss_trainer_runtime",
    "build_pp_train_dataloader",
    "derive_run_id",
    "pp_train_step",
    "require_shared_pp_seed",
    "resume_pp_bundle",
    "run_identity",
    "run_pp_trainer_session",
    "save_final_lora",
    "save_pp_bundle",
    "validate_pp_process_group",
]


def _resolve_max_steps(args, updates_per_epoch: int) -> int:
    if getattr(args, "max_train_steps", None):
        return int(args.max_train_steps)
    epochs = int(getattr(args, "max_train_epochs", None) or 1)
    args.max_train_steps = epochs * updates_per_epoch
    return int(args.max_train_steps)


def _build_metadata(trainer, args, handoff, counters, loader):
    from library.training.metadata import (
        add_dataset_metadata,
        add_model_hash_metadata,
        build_training_metadata,
        finalize_metadata,
    )

    metadata = build_training_metadata(
        args,
        session_id=handoff.session_id,
        training_started_at=handoff.training_started_at,
        text_encoder_lr=getattr(args, "text_encoder_lr", None),
        optimizer_name=str(getattr(args, "optimizer_type", "AdamW8bit")),
        optimizer_args={},
        model_version=handoff.model_version,
        num_train_images=handoff.train_dataset_group.num_train_images,
        num_val_images=(
            handoff.val_dataset_group.num_train_images
            if handoff.val_dataset_group is not None
            else 0
        ),
        num_reg_images=handoff.train_dataset_group.num_reg_images,
        num_batches_per_epoch=len(loader),
        num_train_epochs=math.ceil(
            int(args.max_train_steps) / max(len(loader), 1)
        ),
    )
    trainer.update_metadata(metadata, args)
    add_dataset_metadata(
        metadata,
        handoff.train_dataset_group,
        args,
        use_user_config=handoff.use_user_config,
        use_dreambooth_method=handoff.use_dreambooth_method,
        # PP: one pipeline step consumes one whole batch; the world is the
        # stage count, not a data-parallel replication factor.
        total_batch_size=int(getattr(args, "train_batch_size", 1)),
    )
    add_model_hash_metadata(metadata, args)
    return finalize_metadata(metadata, net_kwargs=handoff.net_kwargs or None)


def _report_progress(accelerator, runtime, counters, scheduler, total_steps, *, log_every=1):
    if counters.global_step % log_every:
        return
    loss = counters.last_loss
    accelerator.print(
        f"pp step {counters.global_step}/{total_steps} "
        f"(effective {counters.effective_step}, skipped {counters.skipped}) "
        f"loss={loss if loss is None else f'{loss:.6f}'} "
        f"lr={scheduler.get_last_lr()[0] if scheduler is not None else 'n/a'} "
        f"scale={runtime.scale}"
    )


def run_pp_trainer_session(trainer, args, handoff: PpSessionHandoff) -> None:
    """The dedicated PP training session (dispatched from train_session)."""

    from library.training.optimizers import get_optimizer_train_eval_fn
    from library.training.pp.trainer_adapters import resolve_trainer_adapter
    from library.training.pp.trainer_inputs import build_family_step_inputs
    from library.training.pp.trainer_resume import resolve_resume_position
    from library.training.schedulers import get_scheduler_fix

    accelerator = handoff.accelerator
    resuming = bool(getattr(args, "resume", None))
    adapter = resolve_trainer_adapter(args)
    adapter.admission(
        args, world_size=int(accelerator.num_processes),
        where="train_session.pp_dispatch",
    )
    validate_pp_process_group(accelerator)
    require_shared_pp_seed(getattr(args, "seed", None))
    if getattr(args, "gradient_checkpointing", False) and hasattr(handoff.unet, "enable_gradient_checkpointing"):
        # Real per-block activation checkpointing on the family DiT (the MOSS
        # contract requires it; Anima opts in the same way).
        handoff.unet.enable_gradient_checkpointing()

    loader = build_pp_train_dataloader(args, handoff.train_dataset_group, handoff.collator)
    batches_per_epoch = len(loader)
    # The LR plan is built from max_train_steps, so the steps budget is
    # resolved (epochs -> steps when needed) *before* the scheduler exists.
    total_steps = _resolve_max_steps(args, batches_per_epoch)
    if total_steps <= 0 or not batches_per_epoch:
        raise PipelineParallelError(
            CODE_RESUME_NO_WORK if resuming else CODE_CONFIG_INVALID,
            f"PP training requires a positive step budget and a non-empty loader; "
            f"got max_train_steps={total_steps}, batches_per_epoch={batches_per_epoch}",
        )
    first_batch = next(iter(loader))
    latent_shape, _raw_text_tokens = adapter.wire_shape_from_batch(first_batch)
    # The cached text-encoder outputs on disk carry the *real* token length (12
    # for a short caption); the padding to the bucket length happens in
    # prepare_cached_conditions.  Declaring the unpadded length made the wire
    # expect token_cap = 12 + 4200 -> 4352 while the forward actually ran on
    # 512 + 4200 = 4864, which pipelining rejected as a shape mismatch.
    _prepared = adapter.prepare_conditions(
        trainer,
        args,
        first_batch,
        accelerator=accelerator,
        weight_dtype=handoff.weight_dtype,
    )
    # Krea-2 names the bundle {"context", "mask"}, MOSS uses "text_hiddens",
    # and Anima uses {"crossattn_emb"}.
    _hiddens = (
        _prepared.get("context")
        if _prepared.get("context") is not None
        else _prepared.get("text_hiddens")
    )
    if _hiddens is None:
        _hiddens = _prepared.get("crossattn_emb")
    max_text_tokens = (
        int(_hiddens.shape[1]) if _hiddens is not None else int(_raw_text_tokens)
    )
    run_id = derive_run_id(args, family=adapter.name)
    # The run id names the checkpoint directory, so it must be one pipeline-wide
    # fact.  derive_run_id() reads only run material and is deterministic, but a
    # per-rank difference in any of its inputs silently splits the two ranks onto
    # different directories -- rank 0 then creates ``<a>-stepN`` while rank 1
    # looks for ``<b>-stepN`` and the save dies with run root does not exist.
    # Broadcasting from rank 0 makes agreement structural instead of accidental.
    if dist.is_available() and dist.is_initialized():
        shared = [run_id]
        dist.broadcast_object_list(shared, src=0)
        run_id = shared[0]
    runtime = adapter.build_runtime(
        args, accelerator, handoff.network, handoff.unet,
        latent_shape=latent_shape, max_text_tokens=max_text_tokens,
        dtype=handoff.weight_dtype,
    )
    precision_observe("pp_runtime_ready", runtime.scale)
    scheduler = get_scheduler_fix(args, runtime.optimizer, 1)
    optimizer_train_fn, optimizer_eval_fn = get_optimizer_train_eval_fn(
        runtime.optimizer, args
    )

    counters = PpLoopCounters()
    warm_start = False
    if resuming:
        mode, state, payload = resume_pp_bundle(
            args, runtime, scheduler=scheduler, run_id=run_id, family=adapter.name
        )
        warm_start = mode == "weights_only"
        if warm_start:
            logger.info(
                "PP weights-only warm start from %s (source step=%s); starting at global_step=0",
                args.resume, state.step,
            )
        else:
            counters.global_step = int(state.step)
            precision_observe("resumed", counters.global_step, pp_scale=runtime.scale)
            counters.epoch, counters.batch_index, counters.effective_step = resolve_resume_position(
                payload, step=counters.global_step, batches_per_epoch=batches_per_epoch,
                total_steps=total_steps,
            )
            counters.skipped = counters.global_step - counters.effective_step
            logger.info(
                "PP exact resume from %s at global_step=%s, next epoch=%s batch_index=%s",
                args.resume, counters.global_step, counters.epoch, counters.batch_index,
            )
    precision_notify("loop_ready", counters)
    metadata, minimum_metadata = _build_metadata(trainer, args, handoff, counters, loader)

    save_every = int(getattr(args, "save_every_n_steps", 0) or 0)
    save_at_end = bool(getattr(args, "save_state", False) or getattr(args, "save_state_on_train_end", False))
    last_saved_step = None
    optimizer_train_fn()
    inherited_step = counters.global_step
    start_epoch = counters.epoch
    first_batch_index = counters.batch_index
    for epoch in range(start_epoch, math.ceil(total_steps / batches_per_epoch)):
        loader.generator.manual_seed(int(getattr(args, "seed", 0) or 0) + epoch)
        counters.epoch = epoch
        counters.batch_index = 0
        skip_batches = first_batch_index if epoch == start_epoch else 0
        for batch in iter(loader):
            if counters.batch_index < skip_batches:
                counters.batch_index += 1
                continue
            # Numerical soundness probe: re-seeding at the top of every step
            # makes each step draw the SAME (timestep, noise) pair, turning the
            # run into a fixed-target overfit test.  Without it the loss moves
            # with the sampled timestep and "did the update help?" is
            # unanswerable.  Off by default.
            _fixed_seed = int(os.environ.get("KREA2_PP_FIXED_STEP_SEED", "0") or 0)
            if _fixed_seed:
                torch.manual_seed(_fixed_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(_fixed_seed)
            inputs = build_family_step_inputs(
                adapter,
                trainer, args, batch,
                accelerator=accelerator,
                vae=handoff.vae,
                vae_dtype=handoff.vae_dtype,
                weight_dtype=handoff.weight_dtype,
                text_encoding_strategy=handoff.text_encoding_strategy,
                is_first=runtime.is_first,
            )
            pp_train_step(runtime, inputs, counters, scheduler=scheduler)
            counters.batch_index += 1
            _report_progress(accelerator, runtime, counters, scheduler, total_steps)
            if save_every and counters.global_step % save_every == 0:
                save_pp_bundle(args, runtime, counters=counters, scheduler=scheduler, run_id=run_id, accelerator=accelerator, family=adapter.name, allow_existing=not warm_start)
                last_saved_step = counters.global_step
            if counters.global_step >= total_steps:
                break
        if counters.global_step >= total_steps:
            break
    if counters.global_step < total_steps:
        no_resume_work = resuming and counters.global_step == inherited_step
        raise PipelineParallelError(
            CODE_RESUME_NO_WORK if no_resume_work else CODE_CONFIG_INVALID,
            f"PP loader ended at step {counters.global_step} of {total_steps}",
        )
    precision_notify("final_save", counters)
    if (save_at_end or save_every == 0) and last_saved_step != counters.global_step:
        save_pp_bundle(args, runtime, counters=counters, scheduler=scheduler, run_id=run_id, accelerator=accelerator, family=adapter.name, allow_existing=not warm_start)
    save_final_lora(trainer, args, runtime, handoff, counters, metadata, minimum_metadata, warm_start=warm_start)
    optimizer_eval_fn()
    accelerator.end_training()
    precision_notify("finish", counters)
