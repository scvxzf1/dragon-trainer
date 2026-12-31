"""Process-local GPU lease arbitration for WebUI jobs."""
from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
import logging
import os
from pathlib import Path
import time
from types import BuiltinFunctionType, FunctionType, MethodType
import uuid
from typing import Any

logger = logging.getLogger(__name__)


class GpuBusyError(RuntimeError):
    """Raised when a requested GPU lease overlaps an active lease."""

    def __init__(
        self,
        requested_job_type: str,
        requested_job_id: str,
        requested_gpus: frozenset[int] | None,
        conflict: "GpuLease",
    ) -> None:
        requested = "全部 GPU/未知范围" if requested_gpus is None else ",".join(map(str, sorted(requested_gpus)))
        occupied = "全部 GPU/未知范围" if conflict.gpu_indices is None else ",".join(map(str, sorted(conflict.gpu_indices)))
        super().__init__(
            f"GPU 资源冲突：请求作业 {requested_job_type} ({requested_job_id}) 申请 GPU [{requested}]，"
            f"已被 {conflict.job_type} ({conflict.job_id}) 占用 GPU [{occupied}]"
        )
        self.requested_job_type = requested_job_type
        self.requested_job_id = requested_job_id
        self.requested_gpus = requested_gpus
        self.conflict = conflict


@dataclass(frozen=True)
class GpuLease:
    lease_id: str
    gpu_indices: frozenset[int] | None
    job_type: str
    job_id: str
    pid: int | None = None
    started_at: float = 0.0
    pid_started_at: int | None = None
    phase: str = "reserved"


def _normalize_gpu_indices(gpu_indices: Iterable[int] | None) -> frozenset[int] | None:
    if gpu_indices is None:
        return None
    indices = frozenset(int(index) for index in gpu_indices)
    if not indices:
        raise ValueError("gpu_indices 不能为空集；未知全卡范围请传 None")
    if any(index < 0 for index in indices):
        raise ValueError("gpu_indices 必须为非负整数")
    return indices


def _leases_conflict(a: frozenset[int] | None, b: frozenset[int] | None) -> bool:
    return a is None or b is None or bool(a & b)


class GpuArbiter:
    """In-memory per-physical-GPU lease arbiter across WebUI job services."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._leases: dict[str, GpuLease] = {}
        self._release_listeners: list[Callable[[], None]] = []

    def add_release_listener(self, callback: Callable[[], None]) -> None:
        if callback not in self._release_listeners:
            self._release_listeners.append(callback)

    def _notify_release_listeners(self) -> None:
        for callback in list(self._release_listeners):
            try:
                callback()
            except Exception as exc:
                # Never format arbitrary callable instances or exception payloads.
                if type(callback) in (FunctionType, MethodType, BuiltinFunctionType):
                    name = callback.__qualname__
                else:
                    name = type(callback).__qualname__
                logger.warning("GPU release listener %.160s failed (%s)", name, type(exc).__name__)

    def _reap_dead_unlocked(self, *, exclude_lease_id: str | None = None) -> list[str]:
        dead: list[str] = []
        for lease_id, lease in list(self._leases.items()):
            if lease_id == exclude_lease_id or lease.phase != "running" or lease.pid is None:
                continue
            if _pid_alive(lease.pid, lease.pid_started_at) is False:
                dead.append(lease_id)
                self._leases.pop(lease_id, None)
        return dead

    async def acquire(
        self,
        job_type: str,
        job_id: str,
        gpu_indices: Iterable[int] | None,
    ) -> GpuLease:
        indices = _normalize_gpu_indices(gpu_indices)
        reaped: list[str] = []
        try:
            async with self._lock:
                reaped = self._reap_dead_unlocked()
                for lease in self._leases.values():
                    if _leases_conflict(indices, lease.gpu_indices):
                        raise GpuBusyError(str(job_type), str(job_id), indices, lease)
                lease = GpuLease(
                    lease_id=uuid.uuid4().hex,
                    gpu_indices=indices,
                    job_type=str(job_type),
                    job_id=str(job_id),
                    started_at=time.time(),
                )
                self._leases[lease.lease_id] = lease
                return lease
        finally:
            if reaped:
                self._notify_release_listeners()

    async def bind_pid(self, lease_id: str, pid: int | None) -> GpuLease:
        async with self._lock:
            lease = self._leases[lease_id]
            bound_pid = None if pid is None else int(pid)
            bound = replace(
                lease,
                pid=bound_pid,
                pid_started_at=None if bound_pid is None else _proc_starttime(bound_pid),
                phase="running",
            )
            self._leases[lease_id] = bound
            return bound

    async def handoff(
        self,
        lease_id: str,
        *,
        job_type: str | None = None,
        job_id: str | None = None,
        gpu_indices: Iterable[int] | None = None,
    ) -> GpuLease:
        explicit_indices = _normalize_gpu_indices(gpu_indices)
        reaped: list[str] = []
        try:
            async with self._lock:
                reaped = self._reap_dead_unlocked(exclude_lease_id=lease_id)
                old = self._leases[lease_id]
                indices = old.gpu_indices if explicit_indices is None else explicit_indices
                for other_id, lease in self._leases.items():
                    if other_id == lease_id:
                        continue
                    if _leases_conflict(indices, lease.gpu_indices):
                        raise GpuBusyError(job_type or old.job_type, job_id or old.job_id, indices, lease)
                updated = replace(
                    old,
                    job_type=str(job_type or old.job_type),
                    job_id=str(job_id or old.job_id),
                    gpu_indices=indices,
                    phase="handoff",
                    pid=None,
                    pid_started_at=None,
                )
                self._leases[lease_id] = updated
                return updated
        finally:
            if reaped:
                self._notify_release_listeners()

    async def release(self, lease_id: str | None) -> bool:
        if not lease_id:
            return False
        async with self._lock:
            removed = self._leases.pop(lease_id, None) is not None
        if removed:
            self._notify_release_listeners()
        return removed

    async def reap_dead(self) -> list[str]:
        async with self._lock:
            dead = self._reap_dead_unlocked()
        if dead:
            self._notify_release_listeners()
        return dead

    async def snapshot(self) -> list[GpuLease]:
        async with self._lock:
            dead = self._reap_dead_unlocked()
            leases = list(self._leases.values())
        if dead:
            self._notify_release_listeners()
        return leases

    def snapshot_sync(self) -> list[GpuLease]:
        dead = self._reap_dead_unlocked()
        leases = list(self._leases.values())
        if dead:
            self._notify_release_listeners()
        return leases


def get_gpu_arbiter(app: Any) -> GpuArbiter:
    if app is None:
        return GpuArbiter()
    arbiter = app.get("gpu_arbiter")
    if arbiter is None:
        arbiter = GpuArbiter()
        app["gpu_arbiter"] = arbiter
    return arbiter


def resolve_env_gpu_indices(
    env: Mapping[str, str] | None = None,
    explicit_indices: Iterable[int] | None = None,
) -> frozenset[int] | None:
    if explicit_indices is not None:
        parsed = [int(index) for index in explicit_indices]
        if parsed:
            return frozenset(parsed)
    source_env = os.environ if env is None else env
    raw = str(source_env.get("CUDA_VISIBLE_DEVICES") or "").strip()
    if not raw:
        return None
    tokens = [token.strip() for token in raw.split(",")]
    if tokens and all(token.isascii() and token.isdecimal() for token in tokens):
        return frozenset(int(token) for token in tokens)
    return None


def resolve_cuda_device_indices(
    params: Mapping[str, Any],
    keys: Iterable[str],
    *,
    gpu_index: int | None,
    env: Mapping[str, str] | None = None,
) -> tuple[bool, frozenset[int] | None]:
    cuda_values: list[str] = []
    for key in keys:
        value = str(params.get(key) or "").strip().lower()
        if value.startswith("cuda"):
            cuda_values.append(value)
    if not cuda_values:
        return False, None
    if gpu_index is not None:
        return True, frozenset({int(gpu_index)})
    source_env = os.environ if env is None else env
    if not str(source_env.get("CUDA_VISIBLE_DEVICES") or "").strip():
        parsed: set[int] = set()
        all_explicit = True
        for value in cuda_values:
            if value.startswith("cuda:") and value[5:].isascii() and value[5:].isdecimal():
                parsed.add(int(value[5:]))
            else:
                all_explicit = False
                break
        if all_explicit and parsed:
            return True, frozenset(parsed)
    return True, resolve_env_gpu_indices(env)


def _proc_starttime(pid: int) -> int | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        rparen = raw.rfind(")")
        if rparen < 0:
            return None
        fields = raw[rparen + 2:].split()
        return int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _pid_alive(pid: int, expected_starttime: int | None) -> bool | None:
    if os.name == "nt":
        # Windows defines CTRL_C_EVENT as 0, so os.kill(pid, 0) goes through
        # GenerateConsoleCtrlEvent and sends Ctrl+C to console processes
        # instead of probing liveness. Probe via psutil on Windows.
        try:
            import psutil
        except ImportError:
            return None
        try:
            if not psutil.pid_exists(pid):
                return False
        except (OSError, OverflowError, ValueError):
            return None
    else:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return None
        except OSError:
            return False
    if expected_starttime is None:
        return True
    actual = _proc_starttime(pid)
    if actual is None:
        return None
    return actual == expected_starttime
