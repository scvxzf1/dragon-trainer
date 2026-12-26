"""PP checkpoint bundle and final adapter IO.

The public functions in this module are re-exported by ``trainer_session``.
The small compatibility resolver keeps the historical ``trainer_session``
monkeypatch surface working after the implementation moved here.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import sys

import torch.distributed as dist

from library.training.pp.errors import (
    CODE_CHECKPOINT_INCOMPLETE,
    PipelineParallelError,
)


# Keep the historical logger name so existing PP diagnostics and caplog filters
# continue to observe the same records after the split.
logger = logging.getLogger("library.training.pp.trainer_session")
_DEFAULT_DIST = dist
_DEFAULT_JSON = json
_DEFAULT_LOGGER = logger
_DEFAULT_OS = os
_DEFAULT_PATH = Path


def _compat(name: str, local, default):
    """Resolve an optional old-facade override without creating a cycle."""

    if local is not default:
        return local
    session = sys.modules.get("library.training.pp.trainer_session")
    return getattr(session, name, local) if session is not None else local


def _distributed(group=None) -> bool:
    dist_module = _compat("dist", dist, _DEFAULT_DIST)
    return bool(dist_module.is_available() and dist_module.is_initialized())


def _bundle_root(args, run_id: str, step: int):
    os_module = _compat("os", os, _DEFAULT_OS)
    return os_module.path.join(str(args.output_dir), "pp_runs", f"{run_id}-step{int(step)}")


def _should_skip_pp_bundle(root: str, *, allow_existing: bool, group) -> bool:
    """Agree before any rank returns or enters the checkpoint save protocol."""

    from library.training.pp.checkpoint_artifacts import manifest_path, stage_path
    from library.training.pp.trainer_resume import trainer_state_path

    dist_module = _compat("dist", dist, _DEFAULT_DIST)
    path_type = _compat("Path", Path, _DEFAULT_PATH)
    distributed = dist_module.is_available() and dist_module.is_initialized()
    world_size = dist_module.get_world_size(group) if distributed else 2
    decision = "save"
    try:
        if allow_existing and path_type(root).exists():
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
        dist_module.all_gather_object(decisions, decision, group=group)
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
    from library.training.pp.checkpoint_artifacts import _atomic_checkpoint_file
    from library.training.pp.trainer_resume import (
        capture_trainer_payload,
        save_trainer_resume,
        trainer_resume_format,
    )

    # Validate before the existing-bundle skip so an explicit blank or unknown
    # family cannot silently reuse an artifact under a different schema.
    trainer_resume_format(family)
    root_fn = _compat("_bundle_root", _bundle_root, _DEFAULT_BUNDLE_ROOT)
    skip_fn = _compat("_should_skip_pp_bundle", _should_skip_pp_bundle, _DEFAULT_SKIP)
    identity_fn = _compat("run_identity", run_identity, _DEFAULT_RUN_IDENTITY)
    dist_module = _compat("dist", dist, _DEFAULT_DIST)
    logger_obj = _compat("logger", logger, _DEFAULT_LOGGER)
    os_module = _compat("os", os, _DEFAULT_OS)
    json_module = _compat("json", json, _DEFAULT_JSON)

    root = root_fn(args, run_id, counters.global_step)
    group = getattr(runtime, "process_group", None) or getattr(runtime, "_group", None)
    # The decision gather synchronizes both stages before rank 0 creates
    # the new run root (including its parents) in save_distributed_checkpoint.
    if skip_fn(root, allow_existing=allow_existing, group=group):
        logger_obj.info("PP bundle for step %s already exists at %s; skipping", counters.global_step, root)
        return str(root)
    result = save_distributed_checkpoint(
        root, runtime,
        step=int(counters.global_step),
        identity=identity_fn(run_id, args),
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
    if dist_module.is_available() and dist_module.is_initialized():
        dist_module.barrier(group=group)
    if accelerator.is_main_process:
        pointer = os_module.path.join(str(args.output_dir), "pp_runs", "LATEST.json")
        # Older facade overrides only needed path.join to publish the pointer.
        dirname = getattr(os_module.path, "dirname", _DEFAULT_OS.path.dirname)
        makedirs = getattr(os_module, "makedirs", _DEFAULT_OS.makedirs)
        makedirs(dirname(pointer), exist_ok=True)
        with _atomic_checkpoint_file(pointer, os_module=os_module) as handle:
            json_module.dump({"run_id": run_id, "root": str(result.root), "step": int(result.step)}, handle)
        logger_obj.info("PP bundle saved: %s (step %s)", result.root, result.step)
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
        trainer_resume_format,
    )

    # The weights-only path does not read trainer payloads, so validate the
    # requested family before it can accept that path.
    trainer_resume_format(family)
    identity_fn = _compat("run_identity", run_identity, _DEFAULT_RUN_IDENTITY)
    root = str(args.resume)
    mode = require_exact_resume_or_opt_in(root, args, family=family, group=group)
    if mode == "weights_only":
        require_new_warm_start_outputs(args, run_id, group=group)
        state = load_distributed_checkpoint(root, runtime, group=group, weights_only=True)
        return mode, state, None

    identity = identity_fn(run_id, args)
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

    from library.training.pp.checkpoint_state import stage_adapter_state

    dist_module = _compat("dist", dist, _DEFAULT_DIST)
    distributed_fn = _compat("_distributed", _distributed, _DEFAULT_DISTRIBUTED)
    local = stage_adapter_state(runtime.stage_module)
    if not distributed_fn():
        return local
    gathered: list = [None] * dist_module.get_world_size()
    dist_module.all_gather_object(gathered, local)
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

    path_type = _compat("Path", Path, _DEFAULT_PATH)
    os_module = _compat("os", os, _DEFAULT_OS)
    gather_fn = _compat("_gather_final_adapter_state", _gather_final_adapter_state, _DEFAULT_GATHER)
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
    for name, state in gather_fn(runtime).items():
        module = module_by_name.get(name)
        if module is None:
            raise PipelineParallelError(
                "pp_checkpoint_state_mismatch",
                f"gathered adapter {name!r} has no module on rank 0's network",
            )
        module.load_state_dict(
            {key: value.float() for key, value in state.items()}, strict=True
        )
    output = os_module.path.join(args.output_dir, get_last_ckpt_name(args, "." + args.save_model_as))
    if warm_start:
        from library.training.pp.trainer_resume import save_warm_start_lora

        save_warm_start_lora(
            saver, path_type(output), network, steps=counters.effective_step, epoch=counters.epoch + 1
        )
    else:
        saver.save_final(network, counters.effective_step, counters.epoch + 1)
    return output


def _default_run_identity(run_id: str, args) -> dict[str, str]:
    return {"run": run_id}


run_identity = _default_run_identity
_DEFAULT_BUNDLE_ROOT = _bundle_root
_DEFAULT_SKIP = _should_skip_pp_bundle
_DEFAULT_RUN_IDENTITY = run_identity
_DEFAULT_DISTRIBUTED = _distributed
_DEFAULT_GATHER = _gather_final_adapter_state


__all__ = [
    "resume_pp_bundle",
    "save_final_lora",
    "save_pp_bundle",
]
