"""Resume planning and publication of resumable training state."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Optional

# Keep the original logging category for checkpoint messages.
logger = logging.getLogger("library.training.checkpoints")

EPOCH_STATE_NAME = "{}-{:06d}-state"
LAST_STATE_NAME = "{}-state"
DEFAULT_EPOCH_NAME = "epoch"
DEFAULT_LAST_OUTPUT_NAME = "last"
DEFAULT_STEP_NAME = "at"
STEP_STATE_NAME = "{}-step{:08d}-state"
CHECKPOINT_STATE_NAME = "{}-checkpoint-state"
CHECKPOINT_EPOCH_STATE_NAME = "{}-checkpoint-{:06d}-state"
CHECKPOINT_LATEST_STATE_FILE_NAME = "{}-checkpoint-latest.json"


@dataclass(frozen=True)
class ResumeStartPlan:
    initial_step: int
    epoch_to_start: int
    steps_from_state: Optional[int] = None
    global_step: int = 0


def resume_skip_plan(
    resume_step: int, num_batches: int, gradient_accumulation_steps: int
) -> tuple[int, int]:
    """Split completed optimizer steps into whole epochs and residual batches."""
    steps_per_epoch = max(1, math.ceil(num_batches / gradient_accumulation_steps))
    epoch_to_start, residual_steps = divmod(resume_step, steps_per_epoch)
    return epoch_to_start, residual_steps * gradient_accumulation_steps


def plan_resume_start(
    args: argparse.Namespace,
    *,
    steps_from_state: Optional[int],
    batches_per_epoch: int,
    num_processes: int,
    updates_per_epoch: Optional[int] = None,
) -> ResumeStartPlan:
    """Resolve resume/initial-step counters without mutating checkpoint state."""
    steps_from_state_out = steps_from_state
    staged_updates_per_epoch = max(0, int(updates_per_epoch or 0))
    # The caller passes the accelerator-prepared dataloader length, already
    # sharded per process. Keep num_processes for existing callers.
    initial_steps_per_epoch = staged_updates_per_epoch or max(
        1, math.ceil(batches_per_epoch / args.gradient_accumulation_steps)
    )

    initial_step = 0
    if args.initial_epoch is not None or args.initial_step is not None:
        if steps_from_state is not None:
            logger.warning(
                "steps from the state is ignored because initial_step is specified"
            )
        if args.initial_step is not None:
            initial_step = args.initial_step
        else:
            initial_step = (args.initial_epoch - 1) * initial_steps_per_epoch
    else:
        if steps_from_state is not None:
            initial_step = steps_from_state
            steps_from_state_out = None

    if (
        args.resume
        and steps_from_state is not None
        and args.initial_epoch is None
        and args.initial_step is None
        and not args.skip_until_initial_step
    ):
        logger.warning(
            "--resume loaded train_state.json but --skip_until_initial_step was not set; "
            "enabling it so global_step, dataloader skip, and scheduler progress stay aligned"
        )
        args.skip_until_initial_step = True

    if initial_step > 0 and args.max_train_steps <= initial_step:
        raise ValueError(
            f"恢复点已训练到 step {initial_step}，当前配置目标是 {args.max_train_steps}，"
            "继续训练不会产生新步数。请增加 max_train_steps / max_train_epochs 后再续训。"
        )

    epoch_to_start = 0
    resume_global_step = 0
    if initial_step > 0:
        resume_global_step = initial_step
        if staged_updates_per_epoch:
            epoch_to_start = initial_step // staged_updates_per_epoch
            # Stage loaders are rebuilt from current global progress. Replaying
            # a stage0-sized batch skip here can exhaust the loader forever.
            initial_step = 0
        else:
            epoch_to_start, skip_batches = resume_skip_plan(
                initial_step, batches_per_epoch, args.gradient_accumulation_steps
            )
            if args.skip_until_initial_step and not args.resume:
                logger.info(
                    "initial_step is specified but not resuming. lr scheduler will be started from the beginning"
                )
            if args.skip_until_initial_step:
                logger.info(
                    f"skipping {initial_step} steps: {epoch_to_start} full epochs"
                    f" + {skip_batches} batches of epoch {epoch_to_start + 1}"
                )
            initial_step = skip_batches if args.skip_until_initial_step else 0

    return ResumeStartPlan(
        initial_step=initial_step,
        epoch_to_start=epoch_to_start,
        steps_from_state=steps_from_state_out,
        global_step=resume_global_step,
    )


def default_if_none(value, default):
    return default if value is None else value


def _save_last_keep_count(value) -> Optional[int]:
    if value is None:
        return None
    try:
        keep_count = int(value)
    except (TypeError, ValueError):
        return None
    if keep_count < 0:
        return None
    if keep_count == 0:
        return 1
    return keep_count


def get_checkpoint_state_dir(args: argparse.Namespace, epoch_no: Optional[int] = None):
    model_name = default_if_none(args.output_name, DEFAULT_LAST_OUTPUT_NAME)
    if epoch_no is not None:
        return os.path.join(
            args.output_dir, CHECKPOINT_EPOCH_STATE_NAME.format(model_name, epoch_no)
        )
    return os.path.join(args.output_dir, CHECKPOINT_STATE_NAME.format(model_name))


def get_checkpoint_latest_state_file(args: argparse.Namespace):
    model_name = default_if_none(args.output_name, DEFAULT_LAST_OUTPUT_NAME)
    return os.path.join(
        args.output_dir, CHECKPOINT_LATEST_STATE_FILE_NAME.format(model_name)
    )


def _remove_path(path: str) -> None:
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    elif os.path.exists(path):
        os.remove(path)


def _abs_path_key(path: str) -> str:
    return os.path.abspath(str(path))


def _record_created_path(paths: set[str] | None, path: str) -> None:
    if paths is not None:
        paths.add(_abs_path_key(path))


def _path_created_in_current_run(paths: set[str] | None, path: str) -> bool:
    # None preserves the legacy behavior for old helper callers.  CheckpointSaver
    # passes a set so cleanup only touches files/directories written by this run.
    return paths is None or _abs_path_key(path) in paths


def _recover_checkpoint_state_dirs(state_dir: str, tmp_dir: str, backup_dir: str) -> None:
    """Compat shim: the recovery logic now lives in the publish protocol.

    Kept as a thin delegate (not a second implementation) so old callers keep
    working while there is exactly one definition of "clear stale dirs"
    (``checkpoint_protocol.recover_state_dirs``).
    """
    from library.training.multigpu import checkpoint_protocol as ckpt_proto

    ckpt_proto.recover_state_dirs(state_dir, tmp_dir, backup_dir)


def _replace_latest_marker(marker: Path, contents: bytes | None) -> None:
    if contents is None:
        marker.unlink(missing_ok=True)
        return
    tmp = marker.with_suffix(marker.suffix + ".tmp")
    try:
        tmp.write_bytes(contents)
        os.replace(tmp, marker)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def _write_checkpoint_latest_state_marker(
    args: argparse.Namespace, state_dir: str, epoch_no: int, *, rollback: ExitStack
) -> None:
    # The marker lives outside the state directory, so restoring the directory
    # after a failed publish agreement cannot restore the previous marker.
    marker = Path(get_checkpoint_latest_state_file(args))
    try:
        previous = marker.read_bytes()
    except FileNotFoundError:
        previous = None
    payload = {"state_dir": os.path.abspath(state_dir), "epoch": epoch_no}
    _replace_latest_marker(marker, json.dumps(payload).encode("utf-8"))
    rollback.callback(_replace_latest_marker, marker, previous)


#: Per-rank loader-cursor artifact written inside the state directory. A per-rank
#: file name makes it a ``rank_local`` key: exactly one worker owns each name.
RANK_CURSOR_FILE = "multigpu_cursor_rank{rank}.json"


def _write_rank_cursor(state_dir: str, payload: dict) -> str:
    name = RANK_CURSOR_FILE.format(rank=int(payload["rank"]))
    path = Path(state_dir, name).absolute()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(dict(payload), handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
        os.replace(tmp_path, path)
    except BaseException as error:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                error.add_note(f"Failed to remove temporary rank cursor {tmp_path}: {cleanup_error}")
        raise
    return name


def _read_rank_cursors(state_dir: str, world_size: int) -> dict:
    out = {}
    for rank in range(max(1, int(world_size))):
        path = os.path.join(state_dir, RANK_CURSOR_FILE.format(rank=rank))
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: cursor payload is not an object")
        out[str(rank)] = data
    return out


def publish_state_with_bundle(  # guard-ok: keep the all-rank callbacks in one publish transaction
    args: argparse.Namespace,
    accelerator,
    state_dir: str,
    *,
    epoch_no: Optional[int],
    global_step: Optional[int],
    loader_cursor: Optional[dict],
    created_state_dirs: set[str] | None = None,
    rank_digest: Optional[dict] = None,
):
    """All-rank save + rank-0 atomic publish + versioned resume bundle.

    ``accelerator.save_state`` is what makes the save all-rank; the publish itself
    is rank-0 only, and the outcome is agreed before any rank continues (contract
    §8 P1-1). Every rank writes **its own** cursor artifact into the state
    directory before rank 0 renames it, so the published directory describes every
    worker's real position and the bundle's RNG flags come from the files that
    actually landed on disk.
    """
    from library.training.multigpu import checkpoint_protocol as ckpt_proto
    from library.training.multigpu import cursor as cursor_mod
    from library.training.multigpu import rank_digest as rank_digest_mod
    from library.training.multigpu import resume_protocol

    # Choke point for ``accelerator.save_state``: it runs on every rank and the
    # publish renames the result into one directory. Under pipeline_parallel each
    # rank owns a different stage, so that directory is not resumable -- fail
    # closed before any rank writes a shard.
    from library.training.pp.gate import require_accelerate_checkpoint

    require_accelerate_checkpoint(args, where="checkpoints.publish_state_with_bundle")

    tmp_dir = state_dir + ".tmp"
    backup_dir = state_dir + ".backup"

    # Every rank records the checkpoint position **before** any publish, in the
    # same order, and the agreed value is written into the resume bundle. A rank
    # that disagrees about step/epoch cannot produce a resumable state, so this
    # aborts on all ranks instead of publishing (contract §8 P1-1).
    # A step-cadence state has no epoch in its directory name, but the position it
    # records is (step, epoch, cursor): defaulting that epoch to 0 made every step
    # save refuse its own cursor ("per-rank cursors disagree about the epoch
    # (agreed 0, got {'0': 1, ...})"), which is the RUN-C save path.
    cursor_epoch = loader_cursor.get("epoch") if loader_cursor else None
    if epoch_no is not None:
        agreed_epoch_hint = int(epoch_no)
    elif isinstance(cursor_epoch, int) and not isinstance(cursor_epoch, bool):
        agreed_epoch_hint = int(cursor_epoch)
    else:
        agreed_epoch_hint = 0
    records = ckpt_proto.checkpoint_records(
        accelerator,
        global_step=-1 if global_step is None else int(global_step),
        epoch=agreed_epoch_hint,
    )
    recorded_step = int(records["global_step"])
    agreed_epoch = int(records["epoch"])
    world_size = int(getattr(accelerator, "num_processes", 1) or 1)
    rank = int(getattr(accelerator, "process_index", 0) or 0)

    local_cursor = None
    if loader_cursor:
        local_cursor = cursor_mod.make_cursor(
            position=int(loader_cursor["sampler_position"]),
            epoch=int(loader_cursor.get("epoch", agreed_epoch)),
            rank=rank,
            batches_per_epoch=loader_cursor.get("batches_per_epoch"),
        )

    def _before_publish(target_dir: str) -> None:
        device = getattr(accelerator, "device", None)
        payload = dict(local_cursor) if local_cursor else {
            "schema": cursor_mod.CURSOR_SCHEMA,
            "sampler_position": "not_reported",
            "epoch": agreed_epoch,
            "rank": rank,
        }
        # The device mapping is recorded per rank for the same reason the cursor
        # is: only that worker knows which device it really ran on, and a bundle
        # must be able to place every rank before a resume is called exact.
        payload["device_type"] = str(getattr(device, "type", "unknown"))
        payload["device_index"] = getattr(device, "index", None)
        _write_rank_cursor(target_dir, payload)
        if rank_digest is not None:
            # Same mechanism, same moment, one file per rank: a per-rank digest of
            # what this worker really holds at the commit boundary (group R).
            digest_payload = dict(rank_digest)
            digest_payload["rank"] = rank
            rank_digest_mod.write(digest_payload, target_dir)

    def _after_publish(published_dir: str) -> None:
        dist_type = str(
            getattr(getattr(accelerator, "state", None), "distributed_type", "")
        ).lower()
        backend = "nccl" if "cuda" in dist_type or "gpu" in dist_type else ("gloo" if dist_type else "none")
        rank_cursors = _read_rank_cursors(published_dir, world_size)
        mismatched = {
            key: value.get("epoch")
            for key, value in rank_cursors.items()
            if value.get("epoch") != agreed_epoch
        }
        if mismatched:
            # Rollback runs inside publish_state_dir; this refuses on every rank.
            raise ckpt_proto.CheckpointPublishError(
                f"{ckpt_proto.CODE_RECORD_FAILED}: per-rank cursors disagree about the "
                f"epoch (agreed {agreed_epoch}, got {mismatched})"
            )
        bundle = resume_protocol.build_bundle(
            accelerator,
            backend=backend,
            # Rank 0's cursor keeps the bundle's top-level field meaningful; the
            # per-rank truth is ``extra.rank_cursors``.
            loader_cursor=rank_cursors.get("0") or rank_cursors.get(str(rank)) or {},
            # RNG flags are derived by *loading* the per-rank random_states_*.pkl
            # that accelerate just wrote - never asserted (contract §8 P1-2).
            evidence_dir=published_dir,
            rank_local={key: [RANK_CURSOR_FILE.format(rank=int(key))] for key in rank_cursors},
            global_step=recorded_step if recorded_step >= 0 else None,
            extra={
                "rank_identity": {
                    "local_rank": rank,
                    "world_size": world_size,
                    "device": str(getattr(getattr(accelerator, "device", None), "type", "unknown")),
                },
                "rank_cursors": rank_cursors,
                "epoch": agreed_epoch,
            },
        )
        # ``build_bundle`` only knows this rank's device; the published state must
        # describe every worker, and each rank just reported its own in its cursor
        # artifact, so the mapping is taken from those files.
        bundle["rank_devices"] = {
            key: {
                "type": str(value.get("device_type", "unknown")),
                "index": value.get("device_index"),
            }
            for key, value in rank_cursors.items()
        }
        if rank_digest is not None:
            # Every rank just wrote its own digest into the published directory, so
            # the comparison is a local read of files that already landed - no
            # collective, no extra IO on the data path. A disagreement is reported
            # as a named WARNING: an existing run keeps its verdict, and the
            # verifier decides what a rank difference means (R-a/R-b/R-c).
            digest_summary = rank_digest_mod.summarize_state_dir(
                published_dir, world_size
            )
            rank_digest_mod.log_outcome(digest_summary, published_dir)
            bundle.setdefault("extra", {})["rank_digests"] = digest_summary
            bundle.setdefault("rank_local_keys", {})
            for key in digest_summary["files"]:
                bundle["rank_local_keys"].setdefault(str(key), []).append(
                    rank_digest_mod.FILE.format(rank=int(key))
                )
        resume_protocol.write_bundle(bundle, published_dir, is_main=True)
        # Publish last, while a marker failure can still roll back the state.
        if epoch_no is not None and getattr(accelerator, "is_main_process", True):
            _write_checkpoint_latest_state_marker(args, published_dir, epoch_no, rollback=rollback)

    with ExitStack() as rollback:
        ckpt_proto.save_state_published(
            accelerator,
            tmp_dir,
            state_dir,
            backup_dir,
            before_publish=_before_publish,
            after_publish=_after_publish,
        )
        rollback.pop_all()
    if created_state_dirs is not None:
        _record_created_path(created_state_dirs, state_dir)
    return state_dir


def _rank_digest_payload(
    digest_context, network: Any, global_step: Optional[int], epoch: Optional[int]
) -> Optional[dict]:
    """This rank's commit-boundary digest, or ``None`` when it is switched off.

    Built **after** the cadence gate in every ``maybe_save_*``: hashing the adapter
    tensors is commit-boundary work, never per-step work.
    """
    if digest_context is None:
        return None
    from library.training.multigpu import rank_digest as rank_digest_mod

    return rank_digest_mod.build_from_loop_state(
        digest_context,
        global_step=global_step,
        epoch=epoch,
        network=network,
    )


def save_and_remove_state_on_epoch_end(
    args: argparse.Namespace,
    accelerator,
    epoch_no,
    created_state_dirs: set[str] | None = None,
    global_step: Optional[int] = None,
    loader_cursor: Optional[dict] = None,
    rank_digest: Optional[dict] = None,
):
    model_name = default_if_none(args.output_name, DEFAULT_EPOCH_NAME)

    logger.info("")
    logger.info(f"saving state at epoch {epoch_no}")
    os.makedirs(args.output_dir, exist_ok=True)

    state_dir = os.path.join(
        args.output_dir, EPOCH_STATE_NAME.format(model_name, epoch_no)
    )
    # This path used to call ``accelerator.save_state`` directly, bypassing the
    # rank-0 publish agreement and the versioned bundle. It is a resumable state,
    # so it goes through the same protocol as every other state save.
    publish_state_with_bundle(
        args,
        accelerator,
        state_dir,
        epoch_no=epoch_no,
        global_step=global_step,
        loader_cursor=loader_cursor,
        created_state_dirs=created_state_dirs,
        rank_digest=rank_digest,
    )

    last_n_epochs = (
        args.save_last_n_epochs_state
        if args.save_last_n_epochs_state is not None
        else args.save_last_n_epochs
    )
    keep_count = _save_last_keep_count(last_n_epochs)
    # Every rank calls this helper now, but only rank 0 may remove the shared
    # directory (a peer deleting it mid-save is the race this protocol removes).
    if keep_count is not None and accelerator.is_main_process:
        remove_epoch_no = epoch_no - args.save_every_n_epochs * keep_count
        if remove_epoch_no <= 0:
            return
        state_dir_old = os.path.join(
            args.output_dir, EPOCH_STATE_NAME.format(model_name, remove_epoch_no)
        )
        if os.path.exists(state_dir_old):
            if not _path_created_in_current_run(created_state_dirs, state_dir_old):
                logger.info(
                    f"skip removing pre-existing state not created by this run: {state_dir_old}"
                )
                return
            logger.info(f"removing old state: {state_dir_old}")
            shutil.rmtree(state_dir_old)


def save_and_remove_state_stepwise(
    args: argparse.Namespace,
    accelerator,
    step_no,
    created_state_dirs: set[str] | None = None,
    loader_cursor: Optional[dict] = None,
    rank_digest: Optional[dict] = None,
):
    model_name = default_if_none(args.output_name, DEFAULT_STEP_NAME)

    logger.info("")
    logger.info(f"saving state at step {step_no}")
    os.makedirs(args.output_dir, exist_ok=True)

    state_dir = os.path.join(
        args.output_dir, STEP_STATE_NAME.format(model_name, step_no)
    )
    # A step-cadence state is a resume point too: same all-rank publish protocol,
    # same versioned bundle and same per-rank cursor artifacts.
    publish_state_with_bundle(
        args,
        accelerator,
        state_dir,
        epoch_no=None,
        global_step=step_no,
        loader_cursor=loader_cursor,
        created_state_dirs=created_state_dirs,
        rank_digest=rank_digest,
    )

    last_n_steps = (
        args.save_last_n_steps_state
        if args.save_last_n_steps_state
        else args.save_last_n_steps
    )
    if last_n_steps is not None and accelerator.is_main_process:
        # Rank 0 only: peers are in this call too, and a shared directory must
        # have a single owner.
        remove_step_no = step_no - last_n_steps - 1
        remove_step_no = remove_step_no - (remove_step_no % args.save_every_n_steps)

        if remove_step_no > 0:
            state_dir_old = os.path.join(
                args.output_dir, STEP_STATE_NAME.format(model_name, remove_step_no)
            )
            if os.path.exists(state_dir_old):
                if not _path_created_in_current_run(created_state_dirs, state_dir_old):
                    logger.info(
                        f"skip removing pre-existing state not created by this run: {state_dir_old}"
                    )
                    return
                logger.info(f"removing old state: {state_dir_old}")
                shutil.rmtree(state_dir_old)


def save_checkpoint_state(
    args: argparse.Namespace,
    accelerator,
    epoch_no: Optional[int] = None,
    global_step: Optional[int] = None,
    loader_cursor: Optional[dict] = None,
    rank_digest: Optional[dict] = None,
):
    """Save one state directory through the all-rank bundle protocol.

    The ``pipeline_parallel`` refusal for this path lives **only** in
    :func:`publish_state_with_bundle` (the choke point in front of
    ``accelerator.save_state``), which this function calls unconditionally. A
    second guard here used to duplicate it; it could never fire first in a way
    that mattered, and a mutation test showed the suite stays green without it.
    Do not add the check back here -- extend the one in
    ``publish_state_with_bundle`` instead, so there is a single refusal point.

    Consequence of delegating: for a refused run this function has already
    logged and run ``os.makedirs(args.output_dir, exist_ok=True)`` (the run root,
    which the run owns anyway). The state directory itself is only created after
    the delegated guard, so a refused save still leaves no resumable artifact.
    """
    state_dir = get_checkpoint_state_dir(args, epoch_no)

    logger.info("")
    logger.info(f"saving checkpoint state to {state_dir}")
    os.makedirs(args.output_dir, exist_ok=True)
    return publish_state_with_bundle(
        args,
        accelerator,
        state_dir,
        epoch_no=epoch_no,
        global_step=global_step,
        loader_cursor=loader_cursor,
        rank_digest=rank_digest,
    )


def save_state_on_train_end(
    args: argparse.Namespace,
    accelerator,
    global_step: Optional[int] = None,
    loader_cursor: Optional[dict] = None,
):
    model_name = default_if_none(args.output_name, DEFAULT_LAST_OUTPUT_NAME)

    logger.info("")
    logger.info("saving last state.")
    os.makedirs(args.output_dir, exist_ok=True)

    state_dir = os.path.join(args.output_dir, LAST_STATE_NAME.format(model_name))
    # Every rank must take part: a rank-0-only dump leaves a state directory that
    # no worker can resume, and its bundle would describe only one process.
    publish_state_with_bundle(
        args,
        accelerator,
        state_dir,
        epoch_no=None,
        global_step=global_step,
        loader_cursor=loader_cursor,
    )
