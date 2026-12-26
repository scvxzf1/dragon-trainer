"""Process control for the daemon — spawn detached, kill trees, prove liveness.

Every rule here exists because a training job is a **process tree**
(``accelerate launch → train.py → dataloader workers``), not one PID, and
because PIDs get reused. Route every spawn / kill / liveness check through
psutil so the same code works on Linux and Windows (the daemon must run on
both — ``python tasks.py daemon`` is the Windows alias for ``make daemon``).

The implementation uses a snapshot-then-terminate-then-kill tree walk so
parent and worker processes are handled consistently.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import psutil


# --------------------------------------------------------------------------
# liveness — identify a process by (pid, create_time), never PID alone
# --------------------------------------------------------------------------


def create_time(pid: int) -> Optional[float]:
    """``psutil.Process(pid).create_time()`` or ``None`` if the PID is gone."""
    try:
        return psutil.Process(pid).create_time()
    except (psutil.NoSuchProcess, psutil.AccessDenied, OverflowError):
        return None


def is_alive(pid: Optional[int], ct: Optional[float], *, tol: float = 1.0) -> bool:
    """True iff ``pid`` exists *and* its create_time matches ``ct``.

    The create_time check is the sole defense against PID reuse — without it a
    recycled PID looks like our still-running job. ``tol`` absorbs the
    sub-second rounding difference between platforms' create_time clocks.
    """
    if pid is None or ct is None:
        return False
    actual = create_time(pid)
    if actual is None:
        return False
    return abs(actual - ct) <= tol


# --------------------------------------------------------------------------
# detached spawn
# --------------------------------------------------------------------------


def spawn_detached(
    cmd: list[str],
    *,
    cwd: Path,
    stdout_path: Path,
    env: Optional[dict] = None,
) -> subprocess.Popen:
    """Spawn ``cmd`` detached from this process's console, stdout→file.

    Detaching is what lets a console ctrl-C miss the child:
    ``start_new_session=True`` on POSIX (new session/process group, terminal
    SIGINT only reaches the foreground group), ``CREATE_NO_WINDOW |
    DETACHED_PROCESS`` on Windows (a console CTRL_C_EVENT can't reach a
    detached process). A detached Windows process also has no inherited stdio,
    so redirecting to a file is mandatory there — we do it on both platforms
    for uniformity.

    Window suppression on Windows is the *interpreter's* job, not a creation
    flag's: the uv venv ``python.exe`` is a trampoline that re-launches the real
    interpreter, so ``CREATE_NO_WINDOW`` set here doesn't reliably reach the
    child's console. Callers that must stay windowless (the long-lived daemon)
    launch under ``pythonw.exe`` instead (see ``client.venv_python``).
    """
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(stdout_path, "ab", buffering=0)
    kwargs: dict = {
        "cwd": str(cwd),
        "stdout": log,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
        "env": env,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS
        )
    else:
        kwargs["start_new_session"] = True
    try:
        return subprocess.Popen(cmd, **kwargs)
    finally:
        # The child has dup'd the fd; our handle is no longer needed.
        log.close()


# --------------------------------------------------------------------------
# tree teardown
# --------------------------------------------------------------------------


def kill_tree(pid: int, *, grace_seconds: float = 5.0) -> None:
    """Terminate ``pid`` and every descendant; SIGKILL survivors after grace.

    Snapshots descendants up-front — children of a dying process get reparented
    and would slip past a re-walk. Safe to call on an already-dead PID.
    """
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return

    family = [parent]
    try:
        family.extend(parent.children(recursive=True))
    except psutil.NoSuchProcess:
        pass

    for p in family:
        try:
            p.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    _, alive = psutil.wait_procs(family, timeout=grace_seconds)
    for p in alive:
        try:
            p.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


# --------------------------------------------------------------------------
# atomic state writes and pidfile ownership keyed on (pid, create_time)
# --------------------------------------------------------------------------


def write_json_atomic(path: Path, data: dict, *, indent: Optional[int] = None) -> None:
    """Publish a complete daemon state file, with a private temp file per writer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(data, tmp, indent=indent)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
    except BaseException as error:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                error.add_note(f"Could not remove {tmp_path}: {cleanup_error}")
        raise


def write_pidfile(path: Path, *, pid: int, port: int) -> None:
    write_json_atomic(
        path, {"pid": pid, "create_time": create_time(pid), "port": port}
    )


def read_pidfile(path: Path) -> Optional[dict]:
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(info, dict):
            return None
        pid, ct, port = info.get("pid"), info.get("create_time"), info.get("port")
        if type(pid) is not int or pid <= 0:
            return None
        if type(ct) not in (int, float) or not math.isfinite(ct) or ct <= 0:
            return None
        if type(port) is not int or not 1 <= port <= 65535:
            return None
        return info
    except (OSError, ValueError, OverflowError, RecursionError):
        return None


def daemon_alive(path: Path) -> Optional[dict]:
    """Return the pidfile dict iff it points at a live daemon, else ``None``.

    A stale pidfile (process gone, or PID reused by a stranger) reads as not
    alive — the caller is then free to take over the port.
    """
    info = read_pidfile(path)
    if not info:
        return None
    if is_alive(info.get("pid"), info.get("create_time")):
        return info
    return None
