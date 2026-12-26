import argparse
from contextlib import ExitStack as ExitStack
from dataclasses import dataclass as dataclass
import json
import logging
import math as math
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

if __package__:
    from library.training import checkpoint_resume as _resume
else:
    # Standalone checkpoint inspection must not import the torch-dependent package.
    import importlib.util as _util

    _spec = _util.spec_from_file_location(
        "checkpoint_resume", Path(__file__).with_name("checkpoint_resume.py")
    )
    _resume = _util.module_from_spec(_spec)
    _spec.loader.exec_module(_resume)
    _resume.logger = logger


def _open_checkpoint_file(*args, **kwargs):
    # Resolve open here at call time so patches on checkpoints.open also reach cursor I/O.
    return open(*args, **kwargs)


_resume.open = _open_checkpoint_file


def _write_train_state_atomic(
    target: str | Path, *, current_epoch: int, current_step: int
) -> None:
    target = Path(target).absolute()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(
                {"current_epoch": current_epoch, "current_step": current_step}, handle
            )
            handle.flush()
        os.replace(tmp_path, target)
    except BaseException as error:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                error.add_note(f"Failed to remove temporary train state {tmp_path}: {cleanup_error}")
        raise

# Re-export the original objects, including private helpers used by the save protocol.
EPOCH_STATE_NAME = _resume.EPOCH_STATE_NAME
LAST_STATE_NAME = _resume.LAST_STATE_NAME
DEFAULT_EPOCH_NAME = _resume.DEFAULT_EPOCH_NAME
DEFAULT_LAST_OUTPUT_NAME = _resume.DEFAULT_LAST_OUTPUT_NAME
DEFAULT_STEP_NAME = _resume.DEFAULT_STEP_NAME
STEP_STATE_NAME = _resume.STEP_STATE_NAME
CHECKPOINT_STATE_NAME = _resume.CHECKPOINT_STATE_NAME
CHECKPOINT_EPOCH_STATE_NAME = _resume.CHECKPOINT_EPOCH_STATE_NAME
CHECKPOINT_LATEST_STATE_FILE_NAME = _resume.CHECKPOINT_LATEST_STATE_FILE_NAME

ResumeStartPlan = _resume.ResumeStartPlan
resume_skip_plan = _resume.resume_skip_plan
plan_resume_start = _resume.plan_resume_start

default_if_none = _resume.default_if_none
_save_last_keep_count = _resume._save_last_keep_count
get_checkpoint_state_dir = _resume.get_checkpoint_state_dir
get_checkpoint_latest_state_file = _resume.get_checkpoint_latest_state_file

_remove_path = _resume._remove_path
_abs_path_key = _resume._abs_path_key
_record_created_path = _resume._record_created_path
_path_created_in_current_run = _resume._path_created_in_current_run
_recover_checkpoint_state_dirs = _resume._recover_checkpoint_state_dirs

_replace_latest_marker = _resume._replace_latest_marker
_write_checkpoint_latest_state_marker = _resume._write_checkpoint_latest_state_marker
RANK_CURSOR_FILE = _resume.RANK_CURSOR_FILE
_write_rank_cursor = _resume._write_rank_cursor
_read_rank_cursors = _resume._read_rank_cursors
publish_state_with_bundle = _resume.publish_state_with_bundle
_rank_digest_payload = _resume._rank_digest_payload

save_and_remove_state_on_epoch_end = _resume.save_and_remove_state_on_epoch_end
save_and_remove_state_stepwise = _resume.save_and_remove_state_stepwise
save_checkpoint_state = _resume.save_checkpoint_state
save_state_on_train_end = _resume.save_state_on_train_end

# Weight checkpoint filename templates
EPOCH_FILE_NAME = "{}-{:06d}"
EPOCH_DIFFUSERS_DIR_NAME = "{}-{:06d}"
STEP_FILE_NAME = "{}-step{:08d}"
STEP_DIFFUSERS_DIR_NAME = "{}-step{:08d}"
CHECKPOINT_FILE_NAME = "{}-checkpoint"
CHECKPOINT_EPOCH_FILE_NAME = "{}-checkpoint-{:06d}"


def get_epoch_ckpt_name(args: argparse.Namespace, ext: str, epoch_no: int):
    model_name = default_if_none(args.output_name, DEFAULT_EPOCH_NAME)
    return EPOCH_FILE_NAME.format(model_name, epoch_no) + ext


def get_step_ckpt_name(args: argparse.Namespace, ext: str, step_no: int):
    model_name = default_if_none(args.output_name, DEFAULT_STEP_NAME)
    return STEP_FILE_NAME.format(model_name, step_no) + ext


def get_last_ckpt_name(args: argparse.Namespace, ext: str):
    model_name = default_if_none(args.output_name, DEFAULT_LAST_OUTPUT_NAME)
    return model_name + ext


def get_remove_epoch_no(args: argparse.Namespace, epoch_no: int):
    keep_count = _save_last_keep_count(getattr(args, "save_last_n_epochs", None))
    if keep_count is None:
        return None

    save_every_n_epochs = getattr(args, "save_every_n_epochs", None)
    if not save_every_n_epochs:
        return None
    remove_epoch_no = epoch_no - save_every_n_epochs * keep_count
    if remove_epoch_no <= 0:
        return None
    return remove_epoch_no


def get_remove_step_no(args: argparse.Namespace, step_no: int):
    last_n_steps = getattr(args, "save_last_n_steps", None)
    if last_n_steps is None:
        return None
    try:
        last_n_steps = int(last_n_steps)
    except (TypeError, ValueError):
        return None
    if last_n_steps < 0:
        return None

    remove_step_no = step_no - last_n_steps - 1
    remove_step_no = remove_step_no - (remove_step_no % args.save_every_n_steps)
    if remove_step_no < 0:
        return None
    return remove_step_no


def save_sd_model_on_epoch_end_or_stepwise_common(
    args: argparse.Namespace,
    on_epoch_end: bool,
    accelerator,
    save_stable_diffusion_format: bool,
    use_safetensors: bool,
    epoch: int,
    num_train_epochs: int,
    global_step: int,
    sd_saver,
    diffusers_saver,
):
    if on_epoch_end:
        epoch_no = epoch + 1
        saving = epoch_no % args.save_every_n_epochs == 0
        if not saving:
            return

        model_name = default_if_none(args.output_name, DEFAULT_EPOCH_NAME)
        remove_no = get_remove_epoch_no(args, epoch_no)
    else:
        model_name = default_if_none(args.output_name, DEFAULT_STEP_NAME)
        epoch_no = epoch
        remove_no = get_remove_step_no(args, global_step)

    os.makedirs(args.output_dir, exist_ok=True)
    if save_stable_diffusion_format:
        ext = ".safetensors" if use_safetensors else ".ckpt"

        if on_epoch_end:
            ckpt_name = get_epoch_ckpt_name(args, ext, epoch_no)
        else:
            ckpt_name = get_step_ckpt_name(args, ext, global_step)

        ckpt_file = os.path.join(args.output_dir, ckpt_name)
        logger.info("")
        logger.info(f"saving checkpoint: {ckpt_file}")
        sd_saver(ckpt_file, epoch_no, global_step)

        # remove older checkpoints
        if remove_no is not None:
            if on_epoch_end:
                remove_ckpt_name = get_epoch_ckpt_name(args, ext, remove_no)
            else:
                remove_ckpt_name = get_step_ckpt_name(args, ext, remove_no)

            remove_ckpt_file = os.path.join(args.output_dir, remove_ckpt_name)
            if os.path.exists(remove_ckpt_file):
                logger.info(f"removing old checkpoint: {remove_ckpt_file}")
                os.remove(remove_ckpt_file)

    else:
        if on_epoch_end:
            out_dir = os.path.join(
                args.output_dir, EPOCH_DIFFUSERS_DIR_NAME.format(model_name, epoch_no)
            )
        else:
            out_dir = os.path.join(
                args.output_dir, STEP_DIFFUSERS_DIR_NAME.format(model_name, global_step)
            )

        logger.info("")
        logger.info(f"saving model: {out_dir}")
        diffusers_saver(out_dir)

        # remove older checkpoints
        if remove_no is not None:
            if on_epoch_end:
                remove_out_dir = os.path.join(
                    args.output_dir,
                    EPOCH_DIFFUSERS_DIR_NAME.format(model_name, remove_no),
                )
            else:
                remove_out_dir = os.path.join(
                    args.output_dir,
                    STEP_DIFFUSERS_DIR_NAME.format(model_name, remove_no),
                )

            if os.path.exists(remove_out_dir):
                logger.info(f"removing old model: {remove_out_dir}")
                shutil.rmtree(remove_out_dir)

    if args.save_state:
        if on_epoch_end:
            save_and_remove_state_on_epoch_end(args, accelerator, epoch_no)
        else:
            save_and_remove_state_stepwise(args, accelerator, global_step)


def get_checkpoint_ckpt_name(
    args: argparse.Namespace, ext: str, epoch_no: Optional[int] = None
):
    model_name = default_if_none(args.output_name, DEFAULT_LAST_OUTPUT_NAME)
    if epoch_no is not None:
        return CHECKPOINT_EPOCH_FILE_NAME.format(model_name, epoch_no) + ext
    return CHECKPOINT_FILE_NAME.format(model_name) + ext


def _checkpoint_epoch_no_from_state_name(
    args: argparse.Namespace, name: str
) -> Optional[int]:
    model_name = default_if_none(args.output_name, DEFAULT_LAST_OUTPUT_NAME)
    prefix = f"{model_name}-checkpoint-"
    suffix = "-state"
    if not (name.startswith(prefix) and name.endswith(suffix)):
        return None
    raw = name[len(prefix) : -len(suffix)]
    if len(raw) != 6 or not raw.isdigit():
        return None
    return int(raw)


def _checkpointing_last_n_epochs(args: argparse.Namespace) -> int:
    value = getattr(args, "checkpointing_last_n_epochs", 1)
    try:
        keep_last = int(value)
    except (TypeError, ValueError):
        return 1
    if keep_last == -1:
        return -1
    return keep_last if keep_last > 0 else 1


def _checkpoint_epoch_state_entries(args: argparse.Namespace) -> list[tuple[int, str]]:
    output_dir = getattr(args, "output_dir", "")
    if not output_dir or not os.path.isdir(output_dir):
        return []
    entries: list[tuple[int, str]] = []
    for name in os.listdir(output_dir):
        epoch_no = _checkpoint_epoch_no_from_state_name(args, name)
        if epoch_no is None:
            continue
        path = os.path.join(output_dir, name)
        if os.path.isdir(path):
            entries.append((epoch_no, path))
    entries.sort(key=lambda item: (item[0], item[1]))
    return entries


def _checkpoint_read_failure(path: str, exc: Exception, errors: list[str] | None) -> None:
    reason = f"{path} ({type(exc).__name__}: {exc})"
    logger.warning("auto-resume: skipping unreadable checkpoint candidate %s", reason)
    if errors is not None:
        errors.append(reason)


def _read_checkpoint_train_state(
    state_dir: str, *, errors: list[str] | None = None
) -> dict[str, Any]:
    train_state_file = os.path.join(state_dir, "train_state.json")
    try:
        with open(train_state_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        step = data.get("current_step") if isinstance(data, dict) else None
        if isinstance(step, bool) or not isinstance(step, (int, str)) or int(step) < 0:
            raise ValueError("expected a non-negative current_step")
        return data
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        _checkpoint_read_failure(train_state_file, exc, errors)
        return {}


def _checkpoint_latest_marker_state_dir(
    args: argparse.Namespace, *, errors: list[str] | None = None
) -> str | None:
    marker_file = get_checkpoint_latest_state_file(args)
    try:
        with open(marker_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        state_dir = data.get("state_dir") if isinstance(data, dict) else None
        if not isinstance(state_dir, str) or not state_dir.strip():
            raise ValueError("expected a non-empty state_dir in latest marker")
        state_dir = os.path.abspath(state_dir.strip())
        output_dir = os.path.abspath(args.output_dir)
        if os.path.commonpath([output_dir, state_dir]) != output_dir:
            raise ValueError("latest marker points outside output_dir")
        os.stat(state_dir)
        return state_dir
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        _checkpoint_read_failure(marker_file, exc, errors)
        return None


def _checkpoint_state_candidates(
    args: argparse.Namespace, *, errors: list[str] | None = None
) -> list[tuple[int, float, str]]:
    candidates: list[tuple[int, float, str]] = []
    marker_state_dir = _checkpoint_latest_marker_state_dir(args, errors=errors)
    state_dirs = [marker_state_dir] if marker_state_dir else []
    # Probe the sidecar directly: isdir/exists can hide permission errors.
    state_dirs.append(get_checkpoint_state_dir(args))

    seen: set[str] = set()
    for state_dir in state_dirs:
        state_dir = os.path.abspath(state_dir)
        if state_dir in seen:
            continue
        seen.add(state_dir)
        data = _read_checkpoint_train_state(state_dir, errors=errors)
        if not data:
            continue
        step = int(data["current_step"])
        try:
            mtime = os.path.getmtime(os.path.join(state_dir, "train_state.json"))
        except FileNotFoundError:
            continue
        except OSError as exc:
            logger.warning(
                "auto-resume: cannot read train_state.json mtime in %s, using 0: %s",
                state_dir, exc,
            )
            mtime = 0.0
        candidates.append((step, mtime, state_dir))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return candidates


def _checkpoint_network_state_compatible(
    state_dir: str, network: Any, *, errors: list[str] | None = None
) -> bool:
    model_state_file = os.path.join(state_dir, "model.safetensors")
    try:
        os.stat(model_state_file)
    except FileNotFoundError:
        return False
    except OSError as exc:
        _checkpoint_read_failure(model_state_file, exc, errors)
        return False

    # A broken loader installation is not a bad checkpoint.
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    try:
        checkpoint_keys = set(load_file(model_state_file, device="cpu").keys())
        if not checkpoint_keys:
            raise ValueError("empty checkpoint model state")
    except FileNotFoundError:
        return False
    except (OSError, ValueError, EOFError, SafetensorError) as exc:
        _checkpoint_read_failure(model_state_file, exc, errors)
        return False
    except RuntimeError as exc:
        logger.warning("auto-resume: model loader failed for %s: %s", model_state_file, exc)
        raise

    network_keys = set(network.state_dict().keys())
    normalized_network_keys = {
        key.removeprefix("module.") for key in network_keys
    } | network_keys
    normalized_checkpoint_keys = {
        key.removeprefix("module.") for key in checkpoint_keys
    } | checkpoint_keys
    if normalized_checkpoint_keys.issubset(normalized_network_keys):
        return True

    missing = sorted(normalized_checkpoint_keys - normalized_network_keys)[:5]
    logger.info(
        "skip auto-resume because checkpoint model state is incompatible; "
        f"unexpected keys: {missing}"
    )
    return False


def save_sd_model_on_train_end_common(
    args: argparse.Namespace,
    save_stable_diffusion_format: bool,
    use_safetensors: bool,
    epoch: int,
    global_step: int,
    sd_saver,
    diffusers_saver,
):
    model_name = default_if_none(args.output_name, DEFAULT_LAST_OUTPUT_NAME)

    if save_stable_diffusion_format:
        os.makedirs(args.output_dir, exist_ok=True)

        ckpt_name = model_name + (".safetensors" if use_safetensors else ".ckpt")
        ckpt_file = os.path.join(args.output_dir, ckpt_name)

        logger.info(f"save trained model as StableDiffusion checkpoint to {ckpt_file}")
        sd_saver(ckpt_file, epoch, global_step)
    else:
        out_dir = os.path.join(args.output_dir, model_name)
        os.makedirs(out_dir, exist_ok=True)

        logger.info(f"save trained model as Diffusers to {out_dir}")
        diffusers_saver(out_dir)


class CheckpointSaver:
    """Owns every save / remove operation across a training run.

    Replaces the cluster of save_model / remove_model / save_model_hook /
    load_model_hook closures and the inline save-tick blocks scattered through
    train(). State that used to live in closures (metadata refs, save_dtype,
    sai-spec callable, mp.Value handles, ``steps_from_state``) becomes
    instance attributes.

    ``metadata`` is a shared mutable dict — the trainer also writes
    ``ss_epoch`` between saves; the saver only writes during a save.
    """

    def __init__(
        self,
        *,
        args: argparse.Namespace,
        accelerator,
        save_dtype,
        metadata: dict,
        minimum_metadata: dict,
        get_sai_model_spec_fn: Callable[[argparse.Namespace], dict],
        current_epoch,
        current_step,
        progress_sink=None,
    ):
        self.args = args
        self.accelerator = accelerator
        self.save_dtype = save_dtype
        self.metadata = metadata
        self.minimum_metadata = minimum_metadata
        self.get_sai_model_spec_fn = get_sai_model_spec_fn
        self.current_epoch = current_epoch
        self.current_step = current_step
        # Optional structured-progress sink (Phase 0). When set, every
        # checkpoint write emits a ``ckpt`` event.
        self.progress_sink = progress_sink
        self._created_checkpoint_paths: set[str] = set()
        self._created_state_dirs: set[str] = set()
        self._created_marker_paths: set[str] = set()
        # Set by the load_state pre-hook when resuming. Read by train() to
        # decide initial_step.
        self.steps_from_state: Optional[int] = None

    def register_hooks(self, network: Any) -> None:
        """Install accelerator save/load pre-hooks that persist epoch/step
        state to ``train_state.json`` and strip non-network models from the
        save list (we only want the adapter weights, not the frozen DiT)."""
        accelerator = self.accelerator
        unwrap_type = type(accelerator.unwrap_model(network))

        def save_model_hook(models, weights, output_dir):
            if accelerator.is_main_process:
                remove_indices = []
                for i, model in enumerate(models):
                    if not isinstance(model, unwrap_type):
                        remove_indices.append(i)
                for i in reversed(remove_indices):
                    if len(weights) > i:
                        weights.pop(i)

            train_state_file = Path(output_dir, "train_state.json").absolute()
            if not accelerator.is_main_process:
                # One writer per state dir: every rank used to truncate-and-write
                # the same sidecar, so a peer could read a half-written file (N-2).
                return
            logger.info(
                f"save train state to {train_state_file} at epoch "
                f"{self.current_epoch.value} step {self.current_step.value + 1}"
            )
            _write_train_state_atomic(
                train_state_file,
                current_epoch=self.current_epoch.value,
                current_step=self.current_step.value + 1,
            )

        def load_model_hook(models, input_dir):
            remove_indices = []
            for i, model in enumerate(models):
                if not isinstance(model, unwrap_type):
                    remove_indices.append(i)
            for i in reversed(remove_indices):
                models.pop(i)

            # Versioned resume validation (contract §8 P1-2): decide *before*
            # accepting the state whether this is an exact resume, a named
            # degraded one, legacy (not exact) or a hard rejection.
            from library.training.multigpu import resume_protocol

            try:
                decision = resume_protocol.guard_resume(
                    input_dir,
                    world_size=int(getattr(accelerator, "num_processes", 1) or 1),
                )
            except resume_protocol.ResumeBundleError:
                raise
            self.resume_decision = decision
            decision.raise_if_rejected()
            # Machine-checkable resume evidence next to the run identity
            # (``resume_exact`` / ``resume_codes`` / ``resume_bundle_version``), so a
            # verification ledger can read the verdict without replaying the run.
            # Best-effort: a manifest that cannot be updated must not abort a resume
            # that the protocol just accepted.
            try:
                from library.training.multigpu import identity as identity_mod

                identity_mod.record_resume_outcome(
                    self.args.output_dir,
                    decision=decision,
                    accelerator=accelerator,
                    bundle_version=(decision.bundle or {}).get("version"),
                )
            except Exception as exc:  # pragma: no cover - best-effort by design
                logger.warning(
                    "could not record the resume outcome in the identity manifest: %s",
                    exc,
                )

            train_state_file = os.path.join(input_dir, "train_state.json")
            if os.path.exists(train_state_file):
                with open(train_state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.steps_from_state = data["current_step"]
                logger.info(f"load train state from {train_state_file}: {data}")

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    def auto_resume(self, network: Any | None = None) -> None:
        """If ``checkpointing_epochs`` is enabled and a resumable checkpoint
        exists below ``max_train_steps``, point ``args.resume`` at it and
        force ``skip_until_initial_step``. No-op when ``args.resume`` is
        already set or no checkpoint exists.

        When ``network`` is provided, require the resumable checkpoint's
        ``model.safetensors`` keys to be compatible before resuming. Try the
        other candidate on read failure, but never silently restart after one.
        """
        args = self.args
        if not getattr(args, "checkpointing_epochs", None) or args.resume:
            return
        errors: list[str] = []
        candidates = _checkpoint_state_candidates(args, errors=errors)
        for ckpt_step, _, checkpoint_state_dir in candidates:
            model_errors: list[str] = []
            if network is not None and not _checkpoint_network_state_compatible(
                checkpoint_state_dir, network, errors=model_errors
            ):
                if model_errors:
                    errors.extend(model_errors)
                    continue
                # Preserve the existing stop on missing or incompatible weights.
                break
            if ckpt_step >= args.max_train_steps:
                if not errors:
                    logger.info(
                        f"checkpoint already reached max_train_steps "
                        f"({ckpt_step} >= {args.max_train_steps}), starting fresh"
                    )
                break
            args.resume = checkpoint_state_dir
            args.skip_until_initial_step = True
            if errors:
                logger.warning(
                    "auto-resume: using checkpoint at step %s after read failure: %s",
                    ckpt_step, checkpoint_state_dir,
                )
            else:
                logger.info(
                    f"auto-resuming from checkpoint at step {ckpt_step}: {checkpoint_state_dir}"
                )
            return
        if errors:
            raise RuntimeError(
                "auto-resume: no usable checkpoint, refusing to start fresh after "
                "read failure: " + "; ".join(errors)
            )

    def save(self, ckpt_name: str, network: Any, steps: int, epoch_no: int) -> None:
        """Write a network checkpoint with up-to-date training metadata."""
        args = self.args
        accelerator = self.accelerator
        unwrapped_nw = accelerator.unwrap_model(network)

        os.makedirs(args.output_dir, exist_ok=True)
        ckpt_file = os.path.join(args.output_dir, ckpt_name)
        ckpt_preexisting = (
            os.path.exists(ckpt_file)
            and not _path_created_in_current_run(
                self._created_checkpoint_paths, ckpt_file
            )
        )
        moe_file = os.path.splitext(ckpt_file)[0] + "_moe.safetensors"
        moe_preexisting = (
            os.path.exists(moe_file)
            and not _path_created_in_current_run(self._created_checkpoint_paths, moe_file)
        )

        accelerator.print(f"\nsaving checkpoint: {ckpt_file}")
        self.metadata["ss_training_finished_at"] = str(time.time())
        self.metadata["ss_steps"] = str(steps)
        self.metadata["ss_epoch"] = str(epoch_no)

        metadata_to_save = self.minimum_metadata if args.no_metadata else self.metadata
        sai_metadata = self.get_sai_model_spec_fn(args)
        metadata_to_save.update(sai_metadata)

        unwrapped_nw.save_weights(ckpt_file, self.save_dtype, metadata_to_save)
        if not ckpt_preexisting:
            _record_created_path(self._created_checkpoint_paths, ckpt_file)
        if os.path.exists(moe_file):
            if not moe_preexisting:
                _record_created_path(self._created_checkpoint_paths, moe_file)

        if self.progress_sink is not None:
            self.progress_sink.ckpt(global_step=steps, path=ckpt_file)

    def remove(self, old_ckpt_name: str) -> None:
        """Delete an old checkpoint plus its HydraLoRA ``_moe`` sibling if present."""
        args = self.args
        accelerator = self.accelerator
        old_ckpt_file = os.path.join(args.output_dir, old_ckpt_name)
        if os.path.exists(old_ckpt_file):
            if not _path_created_in_current_run(
                self._created_checkpoint_paths, old_ckpt_file
            ):
                accelerator.print(
                    f"skip removing pre-existing checkpoint not created by this run: {old_ckpt_file}"
                )
            else:
                accelerator.print(f"removing old checkpoint: {old_ckpt_file}")
                os.remove(old_ckpt_file)
        moe_file = os.path.splitext(old_ckpt_file)[0] + "_moe.safetensors"
        if os.path.exists(moe_file):
            if not _path_created_in_current_run(self._created_checkpoint_paths, moe_file):
                accelerator.print(
                    f"skip removing pre-existing checkpoint not created by this run: {moe_file}"
                )
                return
            accelerator.print(f"removing old checkpoint: {moe_file}")
            os.remove(moe_file)

    def maybe_save_step(
        self,
        network: Any,
        global_step: int,
        epoch: int,
        loader_cursor: Optional[dict] = None,
        digest_context: Any = None,
    ) -> None:
        """Step-cadence save. ``global_step`` must already be incremented."""
        args = self.args
        accelerator = self.accelerator
        if (
            args.save_every_n_steps is None
            or args.save_every_n_steps <= 0
            or global_step % args.save_every_n_steps != 0
        ):
            return
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            ckpt_name = get_step_ckpt_name(args, "." + args.save_model_as, global_step)
            self.save(ckpt_name, network, global_step, epoch)
        if args.save_state:
            # Every rank takes part: accelerate writes one shard per rank, so a
            # rank-0-only call produces a state directory nobody can resume from
            # — and its first collective (the publish protocol's recovery barrier)
            # would wait forever for peers that already returned (contract §8
            # P1-1; review t25).
            save_and_remove_state_stepwise(
                args,
                accelerator,
                global_step,
                self._created_state_dirs,
                loader_cursor=loader_cursor,
                rank_digest=_rank_digest_payload(
                    digest_context, network, global_step, epoch
                ),
            )
        if accelerator.is_main_process:
            remove_step_no = get_remove_step_no(args, global_step)
            if remove_step_no is not None:
                remove_ckpt_name = get_step_ckpt_name(
                    args, "." + args.save_model_as, remove_step_no
                )
                self.remove(remove_ckpt_name)

    def maybe_save_epoch(
        self,
        network: Any,
        global_step: int,
        epoch: int,
        num_train_epochs: int,
        loader_cursor: Optional[dict] = None,
        digest_context: Any = None,
    ) -> None:
        """Epoch-cadence save. ``epoch`` is 0-indexed; saver writes ``epoch+1``."""
        args = self.args
        accelerator = self.accelerator
        if args.save_every_n_epochs is None or args.save_every_n_epochs <= 0:
            return
        epoch_no = epoch + 1
        if epoch_no % args.save_every_n_epochs != 0:
            return
        if accelerator.is_main_process:
            ckpt_name = get_epoch_ckpt_name(args, "." + args.save_model_as, epoch_no)
            self.save(ckpt_name, network, global_step, epoch_no)
            remove_epoch_no = get_remove_epoch_no(args, epoch_no)
            if remove_epoch_no is not None:
                remove_ckpt_name = get_epoch_ckpt_name(
                    args, "." + args.save_model_as, remove_epoch_no
                )
                self.remove(remove_ckpt_name)
        if args.save_state:
            # Same reason as ``maybe_save_step``: the epoch state directory is
            # written by every rank (contract §8 P1-1).
            save_and_remove_state_on_epoch_end(
                args,
                accelerator,
                epoch_no,
                self._created_state_dirs,
                global_step,
                loader_cursor=loader_cursor,
                rank_digest=_rank_digest_payload(
                    digest_context, network, global_step, epoch_no
                ),
            )

    def maybe_save_resumable(
        self,
        network: Any,
        global_step: int,
        epoch: int,
        num_train_epochs: int,
        loader_cursor: Optional[dict] = None,
        digest_context: Any = None,
    ) -> None:
        """``checkpointing_epochs``-cadence resumable save. ``epoch`` is 0-indexed."""
        args = self.args
        accelerator = self.accelerator
        if not (
            args.checkpointing_epochs is not None and args.checkpointing_epochs > 0
        ):
            return
        epoch_no = epoch + 1
        if epoch_no % args.checkpointing_epochs != 0:
            return
        if accelerator.is_main_process:
            ckpt_name = get_checkpoint_ckpt_name(
                args, "." + args.save_model_as, epoch_no
            )
            self.save(ckpt_name, network, global_step, epoch_no)
        expected_state_dir = get_checkpoint_state_dir(args, epoch_no)
        state_preexisting = (
            os.path.exists(expected_state_dir)
            and not _path_created_in_current_run(
                self._created_state_dirs, expected_state_dir
            )
        )
        latest_marker = get_checkpoint_latest_state_file(args)
        marker_preexisting = (
            accelerator.is_main_process
            and os.path.exists(latest_marker)
            and not _path_created_in_current_run(
                self._created_marker_paths, latest_marker
            )
        )
        state_dir = save_checkpoint_state(
            args,
            accelerator,
            epoch_no,
            global_step=global_step,
            loader_cursor=loader_cursor,
            rank_digest=_rank_digest_payload(
                digest_context, network, global_step, epoch_no
            ),
        )
        if state_dir and not state_preexisting:
            _record_created_path(self._created_state_dirs, state_dir)
        if accelerator.is_main_process:
            if os.path.exists(latest_marker) and not marker_preexisting:
                _record_created_path(self._created_marker_paths, latest_marker)
        if accelerator.is_main_process:
            self._cleanup_old_resumable_checkpoints()

    def _cleanup_old_resumable_checkpoints(self) -> None:
        """Keep only the configured number of numbered resumable checkpoints."""
        args = self.args
        keep_last = _checkpointing_last_n_epochs(args)
        if keep_last == -1:
            return
        entries = _checkpoint_epoch_state_entries(args)
        if len(entries) <= keep_last:
            return
        for epoch_no, state_dir in entries[: len(entries) - keep_last]:
            if os.path.exists(state_dir):
                if not _path_created_in_current_run(self._created_state_dirs, state_dir):
                    logger.info(
                        f"skip removing pre-existing checkpoint state not created by this run: {state_dir}"
                    )
                else:
                    logger.info(f"removing old checkpoint state: {state_dir}")
                    shutil.rmtree(state_dir)
            ckpt_name = get_checkpoint_ckpt_name(
                args, "." + args.save_model_as, epoch_no
            )
            self.remove(ckpt_name)

    def cleanup_resumable(self) -> None:
        """At training end, remove the legacy single resumable checkpoint.

        Numbered checkpoint states are intentionally kept according to
        ``checkpointing_last_n_epochs`` so history can resume any retained point.
        """
        args = self.args
        if not getattr(args, "checkpointing_epochs", None):
            return
        if not self.accelerator.is_main_process:
            return
        checkpoint_state_dir = get_checkpoint_state_dir(args)
        explicit_resume = os.path.abspath(str(getattr(args, "resume", "") or ""))
        keep_explicit_resume_state = (
            explicit_resume
            and explicit_resume == os.path.abspath(checkpoint_state_dir)
        )
        if keep_explicit_resume_state:
            logger.info(
                f"training complete, keeping explicit resume checkpoint state: {checkpoint_state_dir}"
            )
        elif os.path.exists(checkpoint_state_dir):
            if _path_created_in_current_run(
                self._created_state_dirs, checkpoint_state_dir
            ):
                logger.info(
                    f"training complete, removing checkpoint state: {checkpoint_state_dir}"
                )
                shutil.rmtree(checkpoint_state_dir)
            else:
                logger.info(
                    f"training complete, keeping pre-existing checkpoint state: {checkpoint_state_dir}"
                )
        latest_marker = get_checkpoint_latest_state_file(args)
        if os.path.exists(latest_marker) and not keep_explicit_resume_state:
            if _path_created_in_current_run(self._created_marker_paths, latest_marker):
                logger.info(f"training complete, removing checkpoint marker: {latest_marker}")
                os.remove(latest_marker)
            else:
                logger.info(
                    f"training complete, keeping pre-existing checkpoint marker: {latest_marker}"
                )
        checkpoint_ckpt = os.path.join(
            args.output_dir,
            get_checkpoint_ckpt_name(args, "." + args.save_model_as),
        )
        if os.path.exists(checkpoint_ckpt) and not keep_explicit_resume_state:
            if _path_created_in_current_run(
                self._created_checkpoint_paths, checkpoint_ckpt
            ):
                logger.info(f"removing checkpoint weights: {checkpoint_ckpt}")
                os.remove(checkpoint_ckpt)
            else:
                logger.info(
                    f"training complete, keeping pre-existing checkpoint weights: {checkpoint_ckpt}"
                )

    def save_final(self, network: Any, global_step: int, num_train_epochs: int) -> None:
        """Write the final ``<output_name>.<ext>`` checkpoint. Main-process only."""
        if not self.accelerator.is_main_process:
            return
        args = self.args
        ckpt_name = get_last_ckpt_name(args, "." + args.save_model_as)
        self.save(ckpt_name, network, global_step, num_train_epochs)
        logger.info("model saved.")
