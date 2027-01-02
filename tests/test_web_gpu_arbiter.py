from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web
import pytest

from web.services import base_quantize_service as bq_module
from web.services import image_test_service as it_module
from web.services import training_service as ts_module
from web.services.base_quantize_service import BaseQuantizeService
from web.services.gpu_arbiter import (
    GpuArbiter,
    GpuBusyError,
    _pid_alive,
    _proc_starttime,
    get_gpu_arbiter,
    resolve_cuda_device_indices,
    resolve_env_gpu_indices,
)
from web.services.image_test_service import ImageTestService
from web.services.tagging import TaggingService
from web.services.tagging.jobs import TaggingJobManager
from web.services.training import launcher_job, launcher_start, queue_dispatch
from web.services.training_service import TrainingService


class _FakeStdout:
    def __init__(self, lines: list[bytes] | None = None):
        self._lines = list(lines or [])

    async def readline(self) -> bytes:
        await asyncio.sleep(0)
        return self._lines.pop(0) if self._lines else b""

    async def read(self, _n: int = 4096) -> bytes:
        await asyncio.sleep(0)
        return self._lines.pop(0) if self._lines else b""


class _ControlledProcess:
    _next_pid = 91000

    def __init__(self, gate: asyncio.Event | None = None, code: int = 0, lines: list[bytes] | None = None):
        type(self)._next_pid += 1
        self.pid = type(self)._next_pid
        self.returncode: int | None = None
        self._gate = gate
        self._code = code
        self.stdout = _FakeStdout(lines)

    async def wait(self) -> int:
        if self._gate is not None:
            await self._gate.wait()
        self.returncode = self._code
        return self._code

    def terminate(self) -> None:
        self._code = -15
        if self._gate is not None:
            self._gate.set()

    def kill(self) -> None:
        self._code = -9
        if self._gate is not None:
            self._gate.set()


def _make_bare_training_service(app: web.Application, tmp_path: Path) -> TrainingService:
    svc = TrainingService.__new__(TrainingService)
    svc.app = app
    svc.process = None
    svc.status = "idle"
    svc.current_variant = ""
    svc.current_preset = ""
    svc.current_methods_subdir = "gui-methods"
    svc.current_output_dir = ""
    svc.current_sample_dir = ""
    svc.current_sample_config = {}
    svc.current_runtime_info = {}
    svc.current_job = ""
    svc.current_gpu_whitelist = []
    svc.current_task_id = ""
    svc.current_task_dir = None
    svc.current_command = []
    svc._stop_requested = False
    svc._stopping = False
    svc._shutting_down = False
    svc._pending_train_after_preprocess = None
    svc._ws_clients = set()
    svc._anchor = None
    svc._stdout_rate_last = None
    svc._stdout_rate_samples = []
    svc._structured_rate_last = None
    svc._structured_rate_samples = []
    svc._metrics_history = []
    svc._latest_progress = None
    svc._latest_system_stats = None
    svc._last_output_at = None
    svc._last_log_line = ""
    svc._last_lr_log_text = ""
    svc._log_records = []
    svc._next_log_id = 1
    svc._current_history_log_count = 0
    svc._metric_seen_keys = set()
    svc._progress_jsonl_path = None
    svc._progress_jsonl_offset = 0
    svc._progress_jsonl_seen = set()
    svc._progress_jsonl_lock = None
    svc._progress_total_steps = None
    svc._detected_error_hint = ""
    svc._queue = {"paused": False, "auto_retry": False, "max_attempts": 1, "retry_backoff_sec": 0.0, "failure_policy": "pause", "items": []}
    svc._queue_paused = False
    svc._queue_auto_retry = False
    svc._queue_max_attempts = 1
    svc._queue_retry_backoff_sec = 0.0
    svc._queue_failure_policy = "pause"
    svc._current_queue_item_id = ""
    svc._queue_launching_item_id = ""
    svc._queue_dispatch_task = None
    svc._queue_dispatch_wake_handle = None
    svc._run_generation = 0
    svc._job_tasks = {}
    svc._output_task = None
    svc._output_task_generation = 0
    svc._launch_lock = asyncio.Lock()
    svc._gpu_lease_id = None

    async def _noop_async(*_args, **_kwargs):
        return None

    svc._broadcast = _noop_async
    svc._broadcast_queue = _noop_async
    svc._save_queue = lambda: None
    svc._remember_log = lambda *_a, **_kw: {}
    svc._reset_progress_rate_state = lambda: None
    svc._reset_metric_runtime_state = lambda: None
    svc._reserve_history_task_dir = lambda *_a, **_kw: tmp_path / "hist_task"
    svc._start_history_task = lambda **_kw: (tmp_path / "hist_task").mkdir(parents=True, exist_ok=True)
    svc._finish_history_task = lambda **_kw: None
    svc._queue_history_meta = lambda *_a, **_kw: {}
    svc._ingest_progress_jsonl = _noop_async
    svc._monitor_system = _noop_async
    svc._tail_progress_jsonl = _noop_async
    svc._update_queue_item = lambda qid, patch: next((it.update(patch) for it in svc._queue["items"] if it.get("id") == qid), None)
    svc._find_queue_item = lambda qid: next((it for it in svc._queue["items"] if it.get("id") == qid), None)
    svc._attach_history_task_to_queue_item = lambda *_a, **_kw: None
    svc._maybe_auto_retry = lambda *_a, **_kw: None
    get_gpu_arbiter(app).add_release_listener(svc._schedule_queue_dispatch)
    return svc


def test_training_policy_failure_keeps_queue_and_reports_warning(monkeypatch, caplog):
    from web.services.training import constants

    def fail():
        raise ValueError("private configuration")

    monkeypatch.setattr(ts_module, "_load_training_queue_state", lambda: {"items": [], "max_attempts": 4})
    monkeypatch.setattr(ts_module, "_mark_orphaned_running_history_tasks", lambda: 0)
    monkeypatch.setattr(constants, "apply_training_policy_to_facade", fail)
    service = TrainingService(web.Application())
    snapshot = service.get_status_snapshot()
    assert snapshot["status"] == "idle"
    assert service._queue_max_attempts == 4
    assert "训练策略初始化失败" in snapshot["training_policy_error"]
    assert "training_policy" in caplog.text and "ValueError" in caplog.text
    assert "private configuration" not in caplog.text + str(snapshot)


def test_release_listener_failure_is_identified_and_isolated(caplog):
    calls = []

    def broken_listener():
        raise RuntimeError("private payload")

    async def run():
        arbiter = GpuArbiter()
        arbiter.add_release_listener(broken_listener)
        arbiter.add_release_listener(lambda: calls.append("released"))
        lease = await arbiter.acquire("training", "example", [0])
        assert await arbiter.release(lease.lease_id)
        assert await arbiter.snapshot() == []

    asyncio.run(run())
    assert calls == ["released"]
    assert "broken_listener" in caplog.text and "RuntimeError" in caplog.text
    assert "private payload" not in caplog.text


def test_arbiter_validation_all_gpu_and_multigpu_conflicts():
    async def run():
        arbiter = GpuArbiter()
        with pytest.raises(ValueError, match="空集"):
            await arbiter.acquire("training", "t1", set())
        with pytest.raises(ValueError, match="非负整数"):
            await arbiter.acquire("training", "t1", {-1})

        l01 = await arbiter.acquire("training", "train-01", {0, 1})
        with pytest.raises(GpuBusyError):
            await arbiter.acquire("base_quantize", "q-12", {1, 2})
        # Conflict must not partially reserve GPU 2.
        l2 = await arbiter.acquire("image_test", "img-2", {2})
        assert len(await arbiter.snapshot()) == 2
        with pytest.raises(GpuBusyError):
            await arbiter.acquire("tagging", "tag-all", None)
        await arbiter.release(l01.lease_id)
        await arbiter.release(l2.lease_id)

        lall = await arbiter.acquire("image_test", "img-all", None)
        with pytest.raises(GpuBusyError):
            await arbiter.acquire("training", "train-0", {0})
        with pytest.raises(ValueError, match="空集"):
            await arbiter.handoff(lall.lease_id, gpu_indices=set())
        await arbiter.release(lall.lease_id)

    asyncio.run(run())
    assert resolve_env_gpu_indices({"CUDA_VISIBLE_DEVICES": "1, 3"}) == frozenset({1, 3})
    assert resolve_env_gpu_indices({}) is None
    assert resolve_env_gpu_indices({"CUDA_VISIBLE_DEVICES": ""}, [0, 2]) == frozenset({0, 2})
    assert resolve_cuda_device_indices({"device": "cuda:1", "acc_device": "cpu"}, ("device", "acc_device"), gpu_index=None, env={}) == (True, frozenset({1}))
    assert resolve_cuda_device_indices({"device": "cuda", "acc_device": "cpu"}, ("device", "acc_device"), gpu_index=None, env={}) == (True, None)
    assert resolve_cuda_device_indices({"device": "cpu", "acc_device": "cpu"}, ("device", "acc_device"), gpu_index=0, env={}) == (False, None)


def test_arbiter_proc_starttime_comm_spaces_and_dead_pid_reap(tmp_path, monkeypatch):
    stat_file = tmp_path / "stat"
    # comm contains spaces and closing parens; starttime (field 22) is 987654.
    rest = ["S"] + [str(i) for i in range(4, 22)] + ["987654", "0"]
    stat_file.write_text(f"4242 (my (weird) proc )) {' '.join(rest)}\n", encoding="ascii")

    orig_read_text = Path.read_text

    def _patched_read_text(self: Path, *args, **kwargs):
        if str(self) == "/proc/4242/stat":
            return orig_read_text(stat_file, *args, **kwargs)
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _patched_read_text)
    assert _proc_starttime(4242) == 987654

    async def run():
        arbiter = GpuArbiter()
        released = []
        arbiter.add_release_listener(lambda: released.append("released"))
        monkeypatch.setattr("web.services.gpu_arbiter.os.kill", lambda _pid, _sig: None)

        lease = await arbiter.acquire("training", "t-stale", {0})
        await arbiter.bind_pid(lease.lease_id, 4242)
        assert lease.lease_id in {l.lease_id for l in arbiter.snapshot_sync()}

        # PID reused (starttime changed) -> reaped automatically on acquire + listener fires.
        stat_file.write_text(f"4242 (reused proc) S {' '.join([str(i) for i in range(4, 22)] + ['111222', '0'])}\n", encoding="ascii")
        new_lease = await arbiter.acquire("image_test", "img-new", {0})
        assert released == ["released"]

        # PermissionError keeps the lease conservatively.
        def _perm_err(_pid, _sig):
            raise PermissionError("owned elsewhere")

        await arbiter.bind_pid(new_lease.lease_id, 4242)
        monkeypatch.setattr("web.services.gpu_arbiter.os.kill", _perm_err)
        assert await arbiter.reap_dead() == []
        assert len(await arbiter.snapshot()) == 1

    asyncio.run(run())


def test_arbiter_pid_alive_windows_probes_psutil_not_os_kill(monkeypatch):
    # On Windows os.kill(pid, 0) is CTRL_C_EVENT (GenerateConsoleCtrlEvent),
    # so the liveness probe must never reach os.kill there.
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr("web.services.gpu_arbiter.os.name", "nt")

    def _forbidden_kill(_pid, _sig):
        raise AssertionError("os.kill(pid, 0) must not be used on Windows")

    monkeypatch.setattr("web.services.gpu_arbiter.os.kill", _forbidden_kill)
    monkeypatch.setattr(psutil, "pid_exists", lambda _pid: True)
    assert _pid_alive(4242, None) is True

    monkeypatch.setattr(psutil, "pid_exists", lambda _pid: False)
    assert _pid_alive(4242, None) is False


def test_four_services_pairwise_conflict_cross_gpu_parallel_and_cpu_bypass(tmp_path, monkeypatch):
    app = web.Application()
    app["root"] = tmp_path
    arbiter = get_gpu_arbiter(app)
    bq = BaseQuantizeService(app)
    it = ImageTestService(app)
    ts = _make_bare_training_service(app, tmp_path)
    monkeypatch.setattr(bq_module.settings_service, "resolve_output_root", lambda: tmp_path / "out")
    (tmp_path / "out").mkdir(exist_ok=True)
    model_path = tmp_path / "model.safetensors"
    model_path.write_bytes(b"weights")
    monkeypatch.setattr("web.services.gpu_arbiter._pid_alive", lambda _pid, _st: True)

    # Stub ImageTestService helpers to avoid touching disk configs.
    monkeypatch.setattr(it_module, "_normalize_image_test_request", lambda p, **_kw: {
        "gpu_index": p.get("gpu_index"), "save_path": str(tmp_path / "img"),
        "config": "", "model_family": "anima", "runtime_dtype": "bf16", "text_encoder_dtype": "bf16",
    })
    monkeypatch.setattr(it_module, "_build_generation_command", lambda _req: ["python", "inference.py"])
    monkeypatch.setattr(it_module, "_request_summary", lambda req: dict(req))
    monkeypatch.setattr("web.services.gpu_arbiter._pid_alive", lambda _pid, _st: True)

    gates: list[asyncio.Event] = []

    async def _fake_exec(*_args, **_kwargs):
        gate = asyncio.Event()
        gates.append(gate)
        return _ControlledProcess(gate=gate, code=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    monkeypatch.setattr(launcher_job, "create_subprocess_exec", _fake_exec, raising=False)

    async def run():
        # 1. Start training on GPU 0.
        await ts._launch_job(["python", "train.py"], {}, variant="lora", preset="default", methods_subdir="gui-methods",
                             output_dir=str(tmp_path), sample_dir=str(tmp_path), data_dirs={}, sample_config={},
                             job="training", start_message="go", command_label="cmd", gpu_whitelist=[0])
        assert ts.status == "running"

        # Same GPU 0 must conflict with image_test and base_quantize.
        with pytest.raises(GpuBusyError):
            await it.start({"gpu_index": 0})
        with pytest.raises(GpuBusyError):
            await bq.start({"format": "mixed_nf4", "family": "krea2_raw", "source": str(model_path), "output": str(tmp_path / "out" / "q0.safetensors"), "gpu_index": 0,
                            "params": {"policy": "main-mlp", "score_device": "cuda", "quantize_device": "cpu"}})

        # Tagging on GPU 0 conflicts too via TaggingJobManager.
        class _FakeWorker:
            def __init__(self, **_kw):
                pass
            async def run(self, _paths):
                return []
        mgr = TaggingJobManager(local_worker_factory=_FakeWorker, gpu_arbiter=arbiter)
        img_file = tmp_path / "sample.png"
        img_file.write_bytes(b"png")
        tag_job = {"id": "tag-0", "state": "running", "items": [{"id": "i1", "name": "sample.png", "_path": str(img_file), "state": "queued"}],
                   "logs": [], "settings": {"provider": "wd14", "device": "cuda", "gpu_index": 0}, "stats": {}}
        mgr._log = lambda *_a, **_kw: None
        await mgr._run_local_job(tag_job, {"provider": "wd14", "device": "cuda", "gpu_index": 0}, asyncio.Event())
        assert tag_job["state"] == "failed" and "GPU 资源冲突" in tag_job["error"]

        # CPU-only tagging and CPU-only base_quantize bypass GPU 0 lock cleanly!
        await mgr._run_local_job(tag_job, {"provider": "wd14", "device": "cpu", "gpu_index": 0}, asyncio.Event())
        await bq.start({"format": "mixed_nf4", "family": "krea2_raw", "source": str(model_path), "output": str(tmp_path / "out" / "qcpu.safetensors"),
                        "params": {"policy": "main-mlp", "score_device": "cpu", "quantize_device": "cpu"}})
        await bq.stop()

        # Cross-GPU parallel: image_test on GPU 1 + base_quantize on GPU 2 succeed while GPU 0 runs!
        await it.start({"gpu_index": 1})
        await bq.start({"format": "mixed_nf4", "family": "krea2_raw", "source": str(model_path), "output": str(tmp_path / "out" / "q2.safetensors"), "gpu_index": 2,
                        "params": {"policy": "main-mlp", "score_device": "cuda", "quantize_device": "cuda"}})
        leases = {l.job_type: l.gpu_indices for l in await arbiter.snapshot()}
        assert leases == {"training": frozenset({0}), "image_test": frozenset({1}), "base_quantize": frozenset({2})}

        # Release all and verify reverse conflict order: base_quantize -> training, tagging -> image_test, image_test -> base_quantize.
        await ts.stop()
        await it.stop()
        if it._monitor_task:
            await it._monitor_task
        await bq.stop()
        assert await arbiter.snapshot() == []

        # Reverse order: tagging holding GPU 1 blocks image_test on GPU 1.
        tag_started = asyncio.Event()
        tag_release = asyncio.Event()

        class _BlockingTagWorker:
            def __init__(self, *, on_spawn=None, **_kw):
                self._on_spawn = on_spawn

            async def run(self, _paths):
                if self._on_spawn is not None:
                    res = self._on_spawn(92001)
                    if asyncio.iscoroutine(res):
                        await res
                tag_started.set()
                await tag_release.wait()
                return []

        blocking_mgr = TaggingJobManager(local_worker_factory=_BlockingTagWorker, gpu_arbiter=arbiter)
        blocking_mgr._log = lambda *_a, **_kw: None
        tag_task = asyncio.create_task(blocking_mgr._run_local_job(
            {"id": "tag-hold", "state": "running", "items": [{"id": "i1", "name": "sample.png", "_path": str(img_file), "state": "queued"}],
             "logs": [], "settings": {"provider": "wd14", "device": "cuda", "gpu_index": 1}, "stats": {}},
            {"provider": "wd14", "device": "cuda", "gpu_index": 1},
            asyncio.Event(),
        ))
        await tag_started.wait()
        with pytest.raises(GpuBusyError):
            await it.start({"gpu_index": 1})
        tag_release.set()
        await tag_task
        assert await arbiter.snapshot() == []

        await it.start({"gpu_index": 1})
        with pytest.raises(GpuBusyError):
            await bq.start({"format": "mixed_nf4", "family": "krea2_raw", "source": str(model_path), "output": str(tmp_path / "out" / "q1.safetensors"), "gpu_index": 1,
                            "params": {"policy": "main-mlp", "score_device": "cuda", "quantize_device": "cpu"}})
        await it.stop()
        if it._monitor_task:
            await it._monitor_task

        await bq.start({"format": "mixed_nf4", "family": "krea2_raw", "source": str(model_path), "output": str(tmp_path / "out" / "qrev.safetensors"), "gpu_index": 0,
                        "params": {"policy": "main-mlp", "score_device": "cuda", "quantize_device": "cpu"}})
        with pytest.raises(GpuBusyError):
            await ts._launch_job(["python", "train.py"], {}, variant="lora", preset="default", methods_subdir="gui-methods",
                                 output_dir=str(tmp_path), sample_dir=str(tmp_path), data_dirs={}, sample_config={},
                                 job="training", start_message="go", command_label="cmd", gpu_whitelist=[0])
        assert ts.status == "idle"
        await bq.stop()
        assert await arbiter.snapshot() == []

        # Reverse order: tagging holding GPU 1 blocks image_test on GPU 1.
        tag_started = asyncio.Event()
        tag_release = asyncio.Event()

        class _BlockingTagWorker:
            def __init__(self, *, on_spawn=None, **_kw):
                self._on_spawn = on_spawn

            async def run(self, _paths):
                if self._on_spawn is not None:
                    res = self._on_spawn(92001)
                    if asyncio.iscoroutine(res):
                        await res
                tag_started.set()
                await tag_release.wait()
                return []

        blocking_mgr = TaggingJobManager(local_worker_factory=_BlockingTagWorker, gpu_arbiter=arbiter)
        blocking_mgr._log = lambda *_a, **_kw: None
        tag_task = asyncio.create_task(blocking_mgr._run_local_job(
            {"id": "tag-hold", "state": "running", "items": [{"id": "i1", "name": "sample.png", "_path": str(img_file), "state": "queued"}],
             "logs": [], "settings": {"provider": "wd14", "device": "cuda", "gpu_index": 1}, "stats": {}},
            {"provider": "wd14", "device": "cuda", "gpu_index": 1},
            asyncio.Event(),
        ))
        await tag_started.wait()
        with pytest.raises(GpuBusyError):
            await it.start({"gpu_index": 1})
        tag_release.set()
        await tag_task
        assert await arbiter.snapshot() == []

    asyncio.run(run())


def test_toctou_race_spawn_rollback_and_auto_verify_release(tmp_path, monkeypatch):
    app = web.Application()
    app["root"] = tmp_path
    arbiter = get_gpu_arbiter(app)
    bq = BaseQuantizeService(app)
    monkeypatch.setattr(bq_module.settings_service, "resolve_output_root", lambda: tmp_path / "out")
    (tmp_path / "out").mkdir(exist_ok=True)
    model_path = tmp_path / "model.safetensors"
    model_path.write_bytes(b"weights")
    monkeypatch.setattr("web.services.gpu_arbiter._pid_alive", lambda _pid, _st: True)

    async def run():
        spawn_entered = asyncio.Event()
        release_spawn = asyncio.Event()
        gate = asyncio.Event()

        async def _slow_exec(*_args, **_kwargs):
            spawn_entered.set()
            await release_spawn.wait()
            return _ControlledProcess(gate=gate, code=0)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _slow_exec)
        req1 = asyncio.create_task(bq.start({
            "format": "mixed_nf4", "family": "krea2_raw", "source": str(model_path), "output": str(tmp_path / "out" / "r1.safetensors"), "gpu_index": 0,
            "params": {"policy": "main-mlp", "score_device": "cuda", "quantize_device": "cpu"},
        }))
        await spawn_entered.wait()
        # Second concurrent call hits _launch_lock -> fails after first completes without overwriting process.
        req2 = asyncio.create_task(bq.start({
            "format": "mixed_nf4", "family": "krea2_raw", "source": str(model_path), "output": str(tmp_path / "out" / "r2.safetensors"), "gpu_index": 0,
            "params": {"policy": "main-mlp", "score_device": "cuda", "quantize_device": "cpu"},
        }))
        await asyncio.sleep(0)
        release_spawn.set()
        res1, res2 = await asyncio.gather(req1, req2, return_exceptions=True)
        assert isinstance(res1, dict) and res1["running"] is True
        assert isinstance(res2, RuntimeError) and "已有基座量化任务正在运行" in str(res2)
        proc_before = bq.process
        await bq.stop()
        assert proc_before is not None
        assert await arbiter.snapshot() == []

        # Verify convert + auto_verify releases GPU lease BEFORE verify runs.
        verify_gate = asyncio.Event()
        observed_verify_leases = []
        call_num = {"n": 0}

        async def _verify_exec(*_args, **_kwargs):
            call_num["n"] += 1
            if call_num["n"] == 1:
                return _ControlledProcess(code=0, lines=[b'{"ok": true}\n'])
            observed_verify_leases.append(list(arbiter.snapshot_sync()))
            return _ControlledProcess(gate=verify_gate, code=0, lines=[b'{"verified": true}\n'])

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _verify_exec)
        await bq.start({
            "format": "mixed_nf4", "family": "krea2_raw", "source": str(model_path), "output": str(tmp_path / "out" / "av.safetensors"), "gpu_index": 0,
            "auto_verify": True,
            "params": {"policy": "main-mlp", "score_device": "cuda", "quantize_device": "cpu"},
        })
        await asyncio.sleep(0.05)
        verify_gate.set()
        if bq._monitor_task:
            await bq._monitor_task
        assert observed_verify_leases == [[]]

        # Spawn failure must release reserved lease immediately.
        async def _failing_exec(*_args, **_kwargs):
            raise OSError("boom spawn")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _failing_exec)
        with pytest.raises(OSError, match="boom spawn"):
            await bq.start({
                "format": "mixed_nf4", "family": "krea2_raw", "source": str(model_path), "output": str(tmp_path / "out" / "fail.safetensors"), "gpu_index": 0,
                "params": {"policy": "main-mlp", "score_device": "cuda", "quantize_device": "cpu"},
            })
        assert await arbiter.snapshot() == []

    asyncio.run(run())


def test_training_preprocess_handoff_and_preflight_failure_release(tmp_path, monkeypatch):
    app = web.Application()
    app["root"] = tmp_path
    arbiter = get_gpu_arbiter(app)
    ts = _make_bare_training_service(app, tmp_path)
    it = ImageTestService(app)
    monkeypatch.setattr(it_module, "_normalize_image_test_request", lambda p, **_kw: {
        "gpu_index": p.get("gpu_index"), "save_path": str(tmp_path / "img"),
        "config": "", "model_family": "anima", "runtime_dtype": "bf16", "text_encoder_dtype": "bf16",
    })
    monkeypatch.setattr(it_module, "_build_generation_command", lambda _req: ["python", "inference.py"])
    monkeypatch.setattr(it_module, "_request_summary", lambda req: dict(req))
    monkeypatch.setattr("web.services.gpu_arbiter._pid_alive", lambda _pid, _st: True)

    async def run():
        # Mock preflight error during _start_pending_training -> handoff happens, external acquire blocked, then released!
        monkeypatch.setattr(launcher_start, "preflight_training_config", lambda *_a, **_kw: {"ok": False, "summary": {"errors": 1}, "errors": [{"message": "bad cfg"}]})
        proc = _ControlledProcess(code=0)

        async def _exec(*_a, **_kw):
            return proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _exec)
        await ts._launch_job(["python", "tasks.py", "preprocess"], {}, variant="lora", preset="default", methods_subdir="gui-methods",
                             output_dir=str(tmp_path), sample_dir=str(tmp_path), data_dirs={}, sample_config={},
                             job="preprocess", start_message="prep", command_label="cmd", gpu_whitelist=[0])
        ts._pending_train_after_preprocess = {"variant": "lora", "preset": "default", "methods_subdir": "gui-methods", "gpu_whitelist": [0], "queue_item_id": ""}
        # While _start_pending_training runs and fails preflight, handoff happens cleanly.
        orig_preflight = launcher_start.preflight_training_config
        handoff_leases = []

        def _inspect_preflight(*args, **kwargs):
            handoff_leases.append(list(arbiter.snapshot_sync()))
            return orig_preflight(*args, **kwargs)

        monkeypatch.setattr(launcher_start, "preflight_training_config", _inspect_preflight)
        await ts._output_task
        if ts._job_tasks.get(ts._run_generation):
            await asyncio.gather(*ts._job_tasks[ts._run_generation], return_exceptions=True)

        assert len(handoff_leases) == 1 and len(handoff_leases[0]) == 1
        assert handoff_leases[0][0].phase == "handoff" and handoff_leases[0][0].job_type == "training"
        # After preflight failure, lease is cleanly released!
        assert await arbiter.snapshot() == []
        assert ts._gpu_lease_id is None

    asyncio.run(run())


def test_training_queue_gpu_busy_keeps_queued_and_resumes_on_release(tmp_path, monkeypatch):
    app = web.Application()
    app["root"] = tmp_path
    arbiter = get_gpu_arbiter(app)
    ts = _make_bare_training_service(app, tmp_path)

    ts._queue["items"] = [{
        "id": "q1", "kind": "train", "variant": "lora", "preset": "default", "methods_subdir": "gui-methods",
        "state": "queued", "gpu_whitelist": [0], "source_config_file": "", "runtime_config_file": "run.toml",
        "extra_args": [],
    }]
    monkeypatch.setattr(queue_dispatch, "_queue_item_runtime", lambda _self, _it: {
        "runtime_config_file": "run.toml", "output_dir": str(tmp_path), "sample_dir": str(tmp_path),
        "data_dirs": {}, "sample_config": {},
    })
    monkeypatch.setattr(launcher_start, "preflight_training_config", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(launcher_start, "load_training_launch_config", lambda *_a, **_kw: {})
    monkeypatch.setattr(launcher_start, "_resolve_training_runtime_info", lambda *_a, **_kw: (str(tmp_path), str(tmp_path), {}))
    monkeypatch.setattr(launcher_start, "_ensure_training_data_dirs", lambda *_a, **_kw: {})
    monkeypatch.setattr(launcher_start, "_runtime_from_config_file", lambda *_a, **_kw: None)
    monkeypatch.setattr(launcher_start, "_apply_runtime_env", lambda *_a, **_kw: None)
    monkeypatch.setattr(launcher_start, "_runtime_meta", lambda *_a, **_kw: {})
    monkeypatch.setattr(launcher_start, "ensure_gpu_whitelist_authorized", lambda *_a, **_kw: None)
    monkeypatch.setattr(launcher_start, "configure_accelerate_for_gpu_selection", lambda *_a, **_kw: None)
    monkeypatch.setattr(launcher_start, "_accelerate_mixed_precision_for_training", lambda *_a, **_kw: None)
    monkeypatch.setattr(launcher_start, "_training_config_argument", lambda p: str(p))
    monkeypatch.setattr("web.services.gpu_arbiter._pid_alive", lambda _pid, _st: True)

    launched = asyncio.Event()
    gate = asyncio.Event()

    async def _fake_exec(*_a, **_kw):
        launched.set()
        return _ControlledProcess(gate=gate, code=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    async def run():
        blocker = await arbiter.acquire("image_test", "img-hold", {0})
        await ts._dispatch_queue()
        item = ts._queue["items"][0]
        assert item["state"] == "queued"
        assert "等待 GPU 空闲" in item["message"]
        assert ts._queue_paused is False

        # Releasing the blocker must wake _dispatch_queue via release listener and launch immediately.
        await arbiter.release(blocker.lease_id)
        await asyncio.wait_for(launched.wait(), timeout=2.0)
        assert ts._queue["items"][0]["state"] == "running"
        await ts.stop()
        assert await arbiter.snapshot() == []

    asyncio.run(run())


def test_training_queue_start_failure_marks_error_and_pauses(tmp_path, monkeypatch):
    app = web.Application()
    app["root"] = tmp_path
    ts = _make_bare_training_service(app, tmp_path)
    ts._queue["items"] = [{
        "id": "q-fail", "kind": "train", "variant": "lora", "preset": "default", "methods_subdir": "gui-methods",
        "state": "queued", "gpu_whitelist": [0], "source_config_file": "", "runtime_config_file": "",
        "extra_args": [],
    }]

    async def _fail_start(_item):
        raise OSError("spawn failed")

    monkeypatch.setattr(ts, "_start_queue_item", _fail_start)

    async def run():
        await ts._dispatch_queue()
        item = ts._queue["items"][0]
        assert item["state"] == "error"
        assert "spawn failed" in item["message"]
        assert ts._queue_paused is True
        assert ts.status == "idle"

    asyncio.run(run())
