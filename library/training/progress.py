"""Structured training-progress sink (Phase 0 of the daemon plan).

Writes a JSONL event stream next to the checkpoint so any consumer (the GUI
progress bar, the future training daemon, an MCP client) can follow a run by
tailing one file instead of regex-parsing tqdm stdout. Append-only,
line-buffered, main-process only. One event per line:

    {"ev": "run_start", "ts": 0.0, "run": ..., "method": ..., "preset": ...,
     "total_steps": ..., "total_epochs": ..., "pid": ...}
    {"ev": "step", "ts": ..., "global_step": ..., "epoch": ..., "loss": ..., ...}
    {"ev": "val",  "ts": ..., "global_step": ..., "epoch": ..., "cmmd": ...}
    {"ev": "jetfire_telemetry", "ts": ..., "global_step": ..., "epoch": ..., "snapshot": {...}}
    {"ev": "ckpt", "ts": ..., "global_step": ..., "path": ...}
    {"ev": "run_end", "ts": ..., "status": "ok|error|stopped", "final_step": ...,
     "error": ...}

A reader tails the file: missing file = not started; last line ``run_end`` =
done. Writes tolerate I/O failures but propagate memory and device errors.
:func:`read_status` is the read side — it digests a whole stream into one
status dict (step / rate / ETA / last ckpt / terminal status); ``make
run-status`` (``scripts/run_status.py``) is its CLI.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_SKIP = object()
_last_scalar_warning = -math.inf
_FATAL_DEVICE_ERROR = re.compile(
    r"out of memory|\bOOM\b|CUDA|device-side assert|illegal memory access|CUBLAS_STATUS|CUDNN_STATUS",
    re.IGNORECASE,
)


def _is_fatal_scalar_error(exc: Exception) -> bool:
    if not isinstance(exc, RuntimeError):
        return False
    # Recognize typed PyTorch failures even without a message or a torch import.
    if type(exc).__name__ in ("OutOfMemoryError", "AcceleratorError"):
        return True
    return _FATAL_DEVICE_ERROR.search(str(exc)) is not None


def _convert_scalar(convert: Callable[..., Any], *args: Any) -> Any:
    global _last_scalar_warning
    try:
        return convert(*args)
    except (TypeError, ValueError, RuntimeError) as exc:
        if _is_fatal_scalar_error(exc):
            raise
        now = time.monotonic()
        if now - _last_scalar_warning >= 60:
            _last_scalar_warning = now
            logger.warning("Progress scalar conversion failed (%s): %s", type(exc).__name__, exc)
        return _SKIP


def _scalar_item(value: Any, *, require_item: bool = False) -> Any:
    item = getattr(value, "item", None)
    if callable(item):
        return _convert_scalar(item)
    return _SKIP if require_item else value


def _jsonable(value: Any) -> Any:
    """``json.dumps`` ``default`` hook: coerce tensors / numpy scalars to
    plain Python numbers, falling back to ``str`` for anything exotic."""
    scalar = _scalar_item(value, require_item=True)
    return str(value) if scalar is _SKIP else scalar


def _flatten_logs(logs: dict) -> dict:
    """Keep only JSON-friendly scalar entries from a ``logs`` dict.

    The training ``logs`` dict carries floats, ints, bools and (occasionally)
    0-dim tensors. Drop anything that isn't scalar-shaped so the event line
    stays small and parseable.
    """
    out: dict[str, Any] = {}
    for key, val in logs.items():
        if isinstance(val, (int, float, bool, str)):
            out[key] = val
        else:
            scalar = _scalar_item(val, require_item=True)
            if scalar is not _SKIP:
                out[key] = scalar
    _add_progress_aliases(out)
    return out


def _number_or_none(value: Any) -> float | None:
    if value is None or value is _SKIP:
        return None
    number = _convert_scalar(float, value)
    return number if number is not _SKIP and math.isfinite(number) else None


def _first_number(logs: dict, keys: tuple[str, ...]) -> float | None:
    for key in keys:
        number = _number_or_none(logs.get(key))
        if number is not None:
            return number
    return None


def _primary_lr(logs: dict) -> float | None:
    direct = _first_number(
        logs,
        ("lr", "learning_rate", "lr/unet", "lr/group0", "lr/textencoder"),
    )
    if direct is not None:
        return direct
    for key, value in logs.items():
        if key.startswith("lr/") and not key.startswith("lr/d*lr/"):
            number = _number_or_none(value)
            if number is not None:
                return number
    for key, value in logs.items():
        if key.startswith("lr/d*lr"):
            number = _number_or_none(value)
            if number is not None:
                return number
    return None


def _add_progress_aliases(logs: dict) -> None:
    if _number_or_none(logs.get("loss")) is None:
        loss = _first_number(logs, ("loss/average", "loss/current"))
        if loss is not None:
            logs["loss"] = loss
    if _number_or_none(logs.get("lr")) is None:
        lr = _primary_lr(logs)
        if lr is not None:
            logs["lr"] = lr


def _find_cmmd(logs: dict) -> Optional[float]:
    """Pull the CMMD value out of a validation ``logs`` dict.

    CMMD validation logs a ``..._cmmd`` key (see
    ``library/training/validation.py``); return its scalar value if present.
    """
    for key, val in logs.items():
        if key.endswith("_cmmd"):
            return _number_or_none(_scalar_item(val))
    return None


def _scalar_number(val: Any) -> Optional[float]:
    val = _scalar_item(val)
    if isinstance(val, bool):
        return None
    return _number_or_none(val)


def _find_val_loss(logs: dict) -> Optional[float]:
    for key in (
        "loss/validation/unbiased_fm_mse",
        "val_loss",
        "loss/validation/step_average",
        "loss/validation/epoch_average",
        "loss/val_average",
    ):
        if key in logs:
            num = _scalar_number(logs.get(key))
            if num is not None:
                return num
    return None


def _find_val_divergence(logs: dict) -> Optional[float]:
    for key in (
        "loss/validation/unbiased_fm_gap",
        "val_divergence",
        "loss/validation/step_divergence",
        "loss/validation/epoch_divergence",
    ):
        if key in logs:
            num = _scalar_number(logs.get(key))
            if num is not None:
                return num
    return None


def _find_sigma_losses(logs: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    prefix = "loss/validation/sigma_"
    for key, val in logs.items():
        if isinstance(key, str) and key.startswith(prefix):
            num = _scalar_number(val)
            if num is not None:
                out[key.removeprefix(prefix)] = num
    return out


class ProgressSink:
    """Append-only JSONL progress writer. Construct on the main process only."""

    def __init__(
        self,
        path: str,
        *,
        run: str,
        method: Optional[str],
        preset: Optional[str],
        t0: Optional[float] = None,
    ) -> None:
        self._path = path
        self._run = run
        self._method = method
        self._preset = preset
        self._t0 = t0 if t0 is not None else time.time()
        self._fh = None
        self._closed = False

    @staticmethod
    def resolve_path(args) -> Optional[str]:
        """Resolve the JSONL path from args, or ``None`` to disable.

        ``--progress_jsonl`` unset → derive
        ``<output_dir>/../logs/<output_name>.progress.jsonl`` (default on) — a
        sibling ``logs/`` dir so the checkpoint dir holds only model artifacts.
        Explicit empty / ``none`` / ``off`` → disabled. Any other value → that
        literal path. (The daemon always passes an explicit per-job path, so this
        derived default only governs inline CLI runs.)
        """
        explicit = getattr(args, "progress_jsonl", None)
        if explicit is not None:
            explicit = explicit.strip()
            if explicit.lower() in ("", "none", "off"):
                return None
            return explicit
        output_dir = getattr(args, "output_dir", None)
        if not output_dir:
            return None
        output_name = getattr(args, "output_name", None) or "run"
        # Sibling logs/ dir next to the checkpoint dir (parent of output_dir);
        # fall back to a logs/ subdir if output_dir has no parent component.
        parent = os.path.dirname(os.path.normpath(output_dir))
        logs_dir = os.path.join(parent or output_dir, "logs")
        return os.path.join(logs_dir, f"{output_name}.progress.jsonl")

    def _emit(self, ev: str, **fields: Any) -> None:
        if self._closed or self._fh is None:
            return
        try:
            rec = {"ev": ev, "ts": round(time.time() - self._t0, 3)}
            rec.update(fields)
            self._fh.write(json.dumps(rec, default=_jsonable) + "\n")
        except (OSError, TypeError, ValueError, OverflowError, RecursionError) as exc:
            logger.debug("progress sink write failed (%s): %s", ev, exc)

    # region lifecycle events

    def run_start(self, *, total_steps: int, total_epochs: int, pid: int) -> None:
        """Open the file fresh (truncating any stale stream) and write the
        opening event."""
        if self._closed:
            return
        try:
            parent = os.path.dirname(self._path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            # line-buffered so tailing readers see each event immediately
            self._fh = open(self._path, "w", buffering=1, encoding="utf-8")
        except Exception as exc:
            logger.debug("progress sink open failed: %s", exc)
            self._fh = None
            return
        self._emit(
            "run_start",
            run=self._run,
            method=self._method,
            preset=self._preset,
            total_steps=total_steps,
            total_epochs=total_epochs,
            pid=pid,
        )

    def run_end(
        self, *, status: str, final_step: int, error: Optional[str] = None
    ) -> None:
        self._emit("run_end", status=status, final_step=final_step, error=error)
        self.close()

    # endregion

    def log(
        self,
        logs: dict,
        *,
        global_step: int,
        epoch: int,
        val_step: Optional[int] = None,
    ) -> None:
        """Emit a ``step`` or ``val`` event from a training ``logs`` dict.

        A dict carrying a ``..._cmmd`` key, a validation loss key, or an
        explicit ``val_step`` is a validation pass → ``val``; everything
        else → ``step``.
        """
        if self._fh is None:
            return
        cmmd = _find_cmmd(logs)
        val_loss = _find_val_loss(logs)
        if val_step is not None or cmmd is not None or val_loss is not None:
            fields: dict[str, Any] = {
                "global_step": global_step,
                "epoch": epoch,
                "val_mode": "cmmd" if cmmd is not None else "fm_mse",
            }
            if cmmd is not None:
                fields["cmmd"] = cmmd
            if val_loss is not None and cmmd is None:
                fields["val_loss"] = val_loss
            val_div = _find_val_divergence(logs)
            if val_div is not None:
                fields["val_divergence"] = val_div
            sigma_losses = _find_sigma_losses(logs)
            if sigma_losses:
                fields["sigma_losses"] = sigma_losses
            if val_step is not None:
                fields["val_step"] = val_step
            self._emit("val", **fields)
        else:
            fields = _flatten_logs(logs)
            fields["global_step"] = global_step
            fields["epoch"] = epoch
            self._emit("step", **fields)

    def ckpt(self, *, global_step: int, path: str) -> None:
        self._emit("ckpt", global_step=global_step, path=path)

    def jetfire_telemetry(self, *, step: int, epoch: int, snapshot: dict[str, Any]) -> None:
        """Write host counters only, without the step logger's scalar conversions."""
        if self._fh is None or type(step) is not int or type(epoch) is not int:
            return
        from library.quantization.jetfire_telemetry import sanitize_telemetry_for_json

        self._emit("jetfire_telemetry", global_step=step, epoch=epoch, snapshot=sanitize_telemetry_for_json(snapshot))

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except (OSError, ValueError) as exc:
                logger.debug("progress writer close failed (%s)", type(exc).__name__)
        self._fh = None
        self._closed = True


def jetfire_epoch_sink(trainer, epoch: int):
    """Bind the epoch to the reporter's public emit hook, preserving legacy sinks."""
    progress = getattr(trainer, "progress_sink", None)
    if not callable(getattr(progress, "jetfire_telemetry", None)):
        return progress

    def emit(ev: str, *, global_step: int, **snapshot: Any) -> None:
        if ev == "jetfire_telemetry":
            progress.jetfire_telemetry(step=global_step, epoch=epoch, snapshot=snapshot)

    return SimpleNamespace(emit=emit)


def _pid_alive(pid: Optional[int]) -> Optional[bool]:
    """``True``/``False`` if the pid is/isn't running, ``None`` if unknowable."""
    # JSON booleans alias integers, and negative PIDs address process groups.
    if type(pid) is not int or pid <= 0:
        return None
    if os.name == "nt":
        # Windows defines CTRL_C_EVENT as 0, so os.kill(pid, 0) goes through
        # GenerateConsoleCtrlEvent and sends Ctrl+C to console processes
        # instead of probing liveness. Probe via psutil on Windows.
        try:
            import psutil
        except ImportError:
            return None
        try:
            return bool(psutil.pid_exists(pid))
        except (OSError, OverflowError, ValueError) as exc:
            logger.debug("progress PID probe failed (%s)", type(exc).__name__)
            return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists, owned by someone else
        return True
    except (OSError, OverflowError, ValueError) as exc:
        logger.debug("progress PID probe failed (%s)", type(exc).__name__)
        return None
    return True


def read_status(path: str, *, rate_window: int = 20) -> dict:
    """Digest a ``progress.jsonl`` stream into one run-status dict.

    The cheap answer to "what step is this run at, and is it still alive?" —
    a whole-file read of an append-only stream (a few thousand short lines even
    for a long run), so callers don't export TensorBoard events and reimplement
    the parse. Truncated / partially-written lines are skipped, so it is safe to
    call against a live run mid-write.

    Keys: ``run``/``method``/``preset``/``pid``/``log_dir`` (from ``run_start``),
    ``global_step``/``total_steps``/``pct``, ``elapsed``/``rate``/``eta``
    (seconds; ``rate`` is steps/sec over the last ``rate_window`` step events,
    ``None`` before two land), ``metrics`` (last ``step`` event's scalars),
    ``val`` (last ``val`` event), ``ckpt`` (last ``ckpt`` event), ``warnings``
    (``log`` event count) and ``status``:

    ``running`` · ``ok`` · ``error`` · ``stopped`` (the ``run_end`` statuses) ·
    ``dead`` (no ``run_end`` and the pid is gone — it was killed / OOMed) ·
    ``unknown`` (no ``run_end``, liveness unknowable).
    """
    events: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                # An unterminated last line may still be in flight.
                if raw_line.endswith("\n"):
                    logger.warning("Skipping malformed progress JSONL at line %d: %s", line_no, exc.msg)
                continue
            events.append(event)
    if not events:
        raise ValueError(f"no progress events in {path}")

    def _last(ev: str) -> Optional[dict]:
        for rec in reversed(events):
            if rec.get("ev") == ev:
                return rec
        return None

    start = _last("run_start") or {}
    end = _last("run_end")
    steps = [r for r in events if r.get("ev") == "step"]
    last_step = steps[-1] if steps else None
    last_val = _last("val")
    last_ckpt = _last("ckpt")

    global_step = None
    if end is not None:
        global_step = end.get("final_step")
    if global_step is None and last_step is not None:
        global_step = last_step.get("global_step")
    total_steps = start.get("total_steps")
    elapsed = events[-1].get("ts")

    # Rate over a trailing window of step events — the run-average would be
    # skewed by startup (model load, compile) on an otherwise steady run.
    rate = None
    window = steps[-rate_window:]
    if len(window) >= 2:
        d_step = window[-1].get("global_step", 0) - window[0].get("global_step", 0)
        d_ts = window[-1].get("ts", 0) - window[0].get("ts", 0)
        if d_step > 0 and d_ts > 0:
            rate = d_step / d_ts

    if end is not None:
        status = end.get("status") or "unknown"
    else:
        alive = _pid_alive(start.get("pid"))
        status = "running" if alive else ("dead" if alive is False else "unknown")

    remaining = (
        total_steps - global_step
        if (total_steps and global_step is not None and status == "running")
        else None
    )
    metrics = {
        k: v
        for k, v in (last_step or {}).items()
        if k not in ("ev", "ts", "global_step", "epoch")
    }
    return {
        "path": path,
        "run": start.get("run"),
        "method": start.get("method"),
        "preset": start.get("preset"),
        "pid": start.get("pid"),
        "log_dir": start.get("log_dir"),
        "status": status,
        "error": (end or {}).get("error"),
        "global_step": global_step,
        "epoch": (last_step or {}).get("epoch"),
        "total_steps": total_steps,
        "pct": (
            100.0 * global_step / total_steps
            if (total_steps and global_step is not None)
            else None
        ),
        "elapsed": elapsed,
        "rate": rate,
        "eta": (remaining / rate) if (rate and remaining and remaining > 0) else None,
        "metrics": metrics,
        "val": last_val,
        "ckpt": last_ckpt,
        "warnings": sum(1 for r in events if r.get("ev") == "log"),
    }


@contextmanager
def run_scope(sink: Optional[ProgressSink], *, final_step: Callable[[], int]):
    """Emit the matching ``run_end`` when the wrapped training block exits.

    ``run_start`` must already have fired (the sink is constructed earlier so it
    can be handed to the checkpoint saver). On block exit this maps the outcome
    to a status: normal return → ``ok``; ``KeyboardInterrupt`` → ``stopped``;
    any other exception → ``error`` (re-raised either way). ``final_step`` is
    read lazily at exit so the event records where training actually stopped.
    A ``None`` sink makes this a transparent pass-through.
    """
    if sink is None:
        yield
        return
    try:
        yield
    except KeyboardInterrupt:
        sink.run_end(status="stopped", final_step=final_step())
        raise
    except BaseException as exc:
        sink.run_end(
            status="error",
            final_step=final_step(),
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    else:
        sink.run_end(status="ok", final_step=final_step())
