from __future__ import annotations

import asyncio
from functools import wraps
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from web.routes import setup_routes
from web.services import base_quantize_service as service_module
from web.services.base_quantize_service import BaseQuantizeService


def _async_test(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        return asyncio.run(function(*args, **kwargs))
    return wrapped


def _app(root: Path) -> web.Application:
    app = web.Application()
    app["root"] = root
    app["training_service"] = None
    app["image_test_service"] = None
    app["base_quantize_service"] = BaseQuantizeService(app)
    setup_routes(app)
    return app


def _source(root: Path) -> Path:
    path = root / "model.safetensors"
    path.write_bytes(b"weights")
    return path


def _payload(source: Path, **extra) -> dict:
    return {
        "format": "mixed_nf4",
        "family": "krea2_raw",
        "source": str(source),
        "params": {"policy": "main-mlp", "score_device": "cpu", "quantize_device": "cpu"},
        **extra,
    }


async def _wait_idle(app: web.Application) -> None:
    svc = app["base_quantize_service"]
    task = svc._monitor_task
    if task is not None:
        await asyncio.wait_for(task, timeout=2.0)


class _Stream:
    def __init__(self, lines: list[str]):
        self.lines = [line.encode() + b"\n" for line in lines]

    async def readline(self):
        await asyncio.sleep(0)
        return self.lines.pop(0) if self.lines else b""


class _Process:
    def __init__(self, lines: list[str], code: int = 0):
        self.stdout = _Stream(lines)
        self.returncode = None
        self.code = code

    async def wait(self):
        await asyncio.sleep(0)
        self.returncode = self.code
        return self.code

    def terminate(self):
        self.code = -15

    def kill(self):
        self.code = -9


@_async_test
async def test_catalog_status_and_suggest_output(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module.settings_service, "resolve_output_root", lambda: tmp_path)
    async with TestClient(TestServer(_app(tmp_path))) as client:
        catalog = await (await client.get("/api/base-quantize/catalog")).json()
        assert catalog["formats"] and catalog["families"] and catalog["gpu_busy"] is False
        status = await (await client.get("/api/base-quantize/status")).json()
        assert status["status"] == "idle" and status["running"] is False

        source = _source(tmp_path)
        suggest = await client.post("/api/base-quantize/suggest-output", json=_payload(source))
        body = await suggest.json()
        assert suggest.status == 200
        assert body["filename"] == "model_nf4_main_mlp.safetensors"
        assert {"estimated_bytes", "free_bytes", "enough_space", "exists", "source_bytes"} <= body.keys()

        qtip_suggest = await client.post(
            "/api/base-quantize/suggest-output",
            json={
                "format": "qtip_1mad",
                "family": "krea2_raw",
                "source": str(source),
                "params": {"bits": 4, "L": None, "encoder_mode": "base"},
            },
        )
        assert qtip_suggest.status == 200
        assert (await qtip_suggest.json())["filename"] == "model_qtip_4b_l10.safetensors"

        bad = await client.post("/api/base-quantize/suggest-output", json=_payload("../model.safetensors"))
        assert bad.status == 400


@_async_test
async def test_safety_validation_and_gpu_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module.settings_service, "resolve_output_root", lambda: tmp_path)
    app = _app(tmp_path)
    source = _source(tmp_path)
    empty_dir = tmp_path / "empty_diffusers"
    empty_dir.mkdir()
    async with TestClient(TestServer(app)) as client:
        base = _payload(source, output=str(tmp_path / "out.safetensors"), auto_verify=False)
        assert (await client.post("/api/base-quantize/start", json={**base, "source": "../model.safetensors"})).status == 400
        assert (await client.post("/api/base-quantize/start", json={**base, "output": str(source)})).status == 400
        assert (await client.post("/api/base-quantize/start", json={**base, "output": str(tmp_path / "missing_dir" / "out.safetensors")})).status == 400
        assert (await client.post("/api/base-quantize/plan", json={"format": "qtip_1mad", "family": "moss_image", "source": str(empty_dir), "params": {"bits": 4}})).status == 400

        exists_path = tmp_path / "exists.safetensors"
        exists_path.touch()
        assert (await client.post("/api/base-quantize/start", json={**base, "output": str(exists_path)})).status == 400
        assert (await client.post("/api/base-quantize/start", json={**base, "family": "moss_image"})).status == 400

        monkeypatch.setattr(service_module.shutil, "disk_usage", lambda _p: SimpleNamespace(free=1))
        assert (await client.post("/api/base-quantize/start", json=base)).status == 400

        monkeypatch.setattr(service_module.shutil, "disk_usage", lambda _p: SimpleNamespace(free=10**12))
        app["training_service"] = SimpleNamespace(status="running", current_task_id="train-1")
        cuda = {**base, "params": {**base["params"], "quantize_device": "cuda"}}
        assert (await client.post("/api/base-quantize/start", json=cuda)).status == 409

        monkeypatch.setattr(service_module, "resolve_web_python_executable", lambda root=None: "python")
        monkeypatch.setattr(service_module.asyncio, "create_subprocess_exec", lambda *args, **kwargs: asyncio.sleep(0, result=_Process([])))
        assert (await client.post("/api/base-quantize/start", json=base)).status == 200
        await _wait_idle(app)


@_async_test
async def test_plan_convert_auto_verify_verify_and_history(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module.settings_service, "resolve_output_root", lambda: tmp_path)
    monkeypatch.setattr(service_module, "resolve_web_python_executable", lambda root=None: "python")
    calls = []

    async def fake_exec(*args, **kwargs):
        calls.append(args)
        if "--plan-only" in args:
            report_arg = args[args.index("--report-json") + 1]
            Path(report_arg).write_text('{"planned":true}')
            return _Process(["working"])
        if "--verify-only" in args:
            return _Process(['noise', '{"ok":true}'])
        return _Process(['{"quantized_weights":3}'])

    monkeypatch.setattr(service_module.asyncio, "create_subprocess_exec", fake_exec)
    app = _app(tmp_path)
    async with TestClient(TestServer(app)) as client:
        source = _source(tmp_path)
        plan = await client.post("/api/base-quantize/plan", json=_payload(source))
        assert plan.status == 200
        await _wait_idle(app)
        status = await (await client.get("/api/base-quantize/status")).json()
        assert status["plan_report"] == {"planned": True}

        output = tmp_path / "converted.safetensors"
        start = await client.post("/api/base-quantize/start", json=_payload(source, output=str(output), auto_verify=True))
        assert start.status == 200
        await _wait_idle(app)
        status = await (await client.get("/api/base-quantize/status")).json()
        assert status["status"] == "completed" and status["verify_result"] == {"ok": True}
        assert status["result"] == {"quantized_weights": 3}
        assert status["logs"] == ['{"quantized_weights":3}', "noise", '{"ok":true}']
        assert len(calls) == 3
        history = json.loads((tmp_path / ".base-quantize/history.json").read_text())
        assert history[0]["verified"] is True

        verification = await client.post(
            "/api/base-quantize/verify",
            json={"format": "mixed_nf4", "family": "krea2_raw", "source": None, "output": str(source)},
        )
        assert verification.status == 200
        await _wait_idle(app)
        status = await (await client.get("/api/base-quantize/status")).json()
        assert status["result"] == status["verify_result"] == {"ok": True}
        assert status["history"][0]["verified"] is True


@pytest.mark.parametrize("lines", [[], ["noise", "{bad json", "[]"], ["{}"], ['{"progress":1}'], ['{"verified":false}']])
@_async_test
async def test_auto_verify_requires_own_result(tmp_path, monkeypatch, lines):
    monkeypatch.setattr(service_module.settings_service, "resolve_output_root", lambda: tmp_path)
    monkeypatch.setattr(service_module, "resolve_web_python_executable", lambda root=None: "python")
    conversion = '{"quantized_weights":3}'

    async def fake_exec(*args, **kwargs):
        return _Process(lines if "--verify-only" in args else [conversion])

    monkeypatch.setattr(service_module.asyncio, "create_subprocess_exec", fake_exec)
    app = _app(tmp_path)
    svc = app["base_quantize_service"]
    await svc.start(_payload(_source(tmp_path), output="out.safetensors", auto_verify=True))
    await _wait_idle(app)
    assert svc.status == "failed" and "校验" in svc.error
    assert svc.result == {"quantized_weights": 3} and svc.verify_result is None
    assert list(svc.logs) == [conversion, *lines]
    history = json.loads((tmp_path / ".base-quantize/history.json").read_text())
    assert history[0]["action"] == "convert" and history[0]["verified"] is False


@_async_test
async def test_verify_ignores_missing_hessian_dir_but_convert_checks_it(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module.settings_service, "resolve_output_root", lambda: tmp_path)
    monkeypatch.setattr(service_module, "resolve_web_python_executable", lambda root=None: "python")

    async def fake_exec(*args, **kwargs):
        assert "--verify-only" in args and "--hessian-dir" not in args
        return _Process(['{"quantized_weights":4,"policy":"qtip"}'])

    monkeypatch.setattr(service_module.asyncio, "create_subprocess_exec", fake_exec)
    app = _app(tmp_path)
    svc = app["base_quantize_service"]
    payload = _payload(_source(tmp_path), format="qtip_1mad", output="out.safetensors",
                       params={"encoder_mode": "diag_h", "hessian_dir": "missing"})
    with pytest.raises(FileNotFoundError, match="hessian_dir"):
        await svc.start(payload)
    (tmp_path / "out.safetensors").touch()
    await svc.verify(payload)
    await _wait_idle(app)
    assert svc.status == "completed" and svc.history[0]["verified"] is True
    assert svc.verify_result["quantized_weights"] == 4


@_async_test
async def test_monitor_exception_recovery_and_verify_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module.settings_service, "resolve_output_root", lambda: tmp_path)
    monkeypatch.setattr(service_module, "resolve_web_python_executable", lambda root=None: "python")
    mode = {"step": 0}

    async def fake_exec(*args, **kwargs):
        mode["step"] += 1
        if "--verify-only" in args:
            if mode["step"] == 2:
                raise OSError("spawn verify failed")
            return _Process(['{"verified":false}'], code=1)
        if "--plan-only" in args:
            report_arg = args[args.index("--report-json") + 1]
            Path(report_arg).write_text('{"planned":true}')
            return _Process([])
        return _Process(['{"quantized_weights":3}'])

    monkeypatch.setattr(service_module.asyncio, "create_subprocess_exec", fake_exec)
    app = _app(tmp_path)
    async with TestClient(TestServer(app)) as client:
        source = _source(tmp_path)
        res = await client.post(
            "/api/base-quantize/start",
            json=_payload(source, output=str(tmp_path / "out1.safetensors"), auto_verify=True),
        )
        assert res.status == 200
        await _wait_idle(app)
        status = await (await client.get("/api/base-quantize/status")).json()
        assert status["running"] is False
        assert status["status"] == "failed"
        assert "spawn verify failed" in (status["error"] or "")

        follow_up = await client.post("/api/base-quantize/plan", json=_payload(source))
        assert follow_up.status == 200
        await _wait_idle(app)
        assert (await (await client.get("/api/base-quantize/status")).json())["status"] == "completed"

        res2 = await client.post(
            "/api/base-quantize/start",
            json=_payload(source, output=str(tmp_path / "out2.safetensors"), auto_verify=True),
        )
        assert res2.status == 200
        await _wait_idle(app)
        status2 = await (await client.get("/api/base-quantize/status")).json()
        assert status2["status"] == "failed"
        assert status2["history"][0]["verified"] is False


@pytest.mark.parametrize("cancel", [False, True])
@_async_test
async def test_monitor_reaps_before_releasing_lease(tmp_path, monkeypatch, cancel):
    monkeypatch.setattr(service_module.settings_service, "resolve_output_root", lambda: tmp_path)
    monkeypatch.setattr(service_module, "resolve_web_python_executable", lambda root=None: "python")
    app = _app(tmp_path)
    svc = app["base_quantize_service"]
    arbiter = service_module.get_gpu_arbiter(app)
    proc = _Process([])
    released = []
    release = arbiter.release

    async def broken_read():
        raise OSError("read failed")

    async def record_release(lease_id):
        released.append((svc.process is proc, proc.returncode))
        return await release(lease_id)

    monkeypatch.setattr(proc.stdout, "readline", broken_read)
    monkeypatch.setattr(arbiter, "release", record_release)
    monkeypatch.setattr(service_module.asyncio, "create_subprocess_exec", lambda *a, **kw: asyncio.sleep(0, result=proc))
    payload = _payload(_source(tmp_path))
    payload["params"]["score_device"] = "cuda"
    await svc.plan(payload)
    if cancel:
        svc._monitor_task.cancel("monitor interrupted")
        with pytest.raises(asyncio.CancelledError, match="monitor interrupted"):
            await _wait_idle(app)
    else:
        await _wait_idle(app)
        assert "read failed" in svc.error
    assert released == [(True, -15)] and await arbiter.snapshot() == []
    assert svc.status == "failed" and not svc.running
    assert svc.process is svc._monitor_task is svc._gpu_lease_id is None


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX signal handling")
@_async_test
async def test_monitor_drains_overlong_output_and_kills_unresponsive_child(tmp_path, monkeypatch):
    script = """
import signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
sys.stdout.write("x" * 300000)
sys.stdout.flush()
time.sleep(5)
"""
    monkeypatch.setattr(service_module.settings_service, "resolve_output_root", lambda: tmp_path)
    monkeypatch.setattr(service_module, "resolve_web_python_executable", lambda root=None: sys.executable)
    monkeypatch.setattr(service_module, "build_converter_argv", lambda **kw: ["-B", "-c", script])
    monkeypatch.setattr(service_module, "STOP_TIMEOUT_SECONDS", 0.2)
    app = _app(tmp_path)
    svc = app["base_quantize_service"]
    await svc.plan(_payload(_source(tmp_path)))
    child = svc.process
    try:
        await _wait_idle(app)
        assert child.returncode == -signal.SIGKILL
        assert svc.status == "failed" and "监控" in svc.error
        assert svc.process is None and not svc.running
    finally:
        if child.returncode is None:
            child.kill()
            await child.communicate()


@_async_test
async def test_stop_active_and_auto_verify_process(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module.settings_service, "resolve_output_root", lambda: tmp_path)
    monkeypatch.setattr(service_module, "resolve_web_python_executable", lambda root=None: "python")

    class WaitingProcess(_Process):
        def __init__(self, gate: asyncio.Event):
            super().__init__([])
            self.gate = gate

        async def wait(self):
            await self.gate.wait()
            return await super().wait()

        def terminate(self):
            self.gate.set()
            super().terminate()

    verify_started = asyncio.Event()
    verify_gate = asyncio.Event()

    async def fake_exec(*args, **_kwargs):
        if "--plan-only" in args:
            return WaitingProcess(asyncio.Event())
        if "--verify-only" in args:
            verify_started.set()
            return WaitingProcess(verify_gate)
        return _Process(['{"quantized_weights":3}'])

    monkeypatch.setattr(service_module.asyncio, "create_subprocess_exec", fake_exec)
    app = _app(tmp_path)
    async with TestClient(TestServer(app)) as client:
        source = _source(tmp_path)
        assert (await client.post("/api/base-quantize/plan", json=_payload(source))).status == 200
        stopped = await client.post("/api/base-quantize/stop")
        assert stopped.status == 200
        assert (await stopped.json())["status"] == "stopped"

        assert (
            await client.post(
                "/api/base-quantize/start",
                json=_payload(source, output=str(tmp_path / "out.safetensors"), auto_verify=True),
            )
        ).status == 200
        await asyncio.wait_for(verify_started.wait(), timeout=2.0)
        stopped_verify = await client.post("/api/base-quantize/stop")
        assert stopped_verify.status == 200
        assert (await stopped_verify.json())["status"] == "stopped"


@_async_test
async def test_gpu_isolation_and_cpu_resource_controls(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module.settings_service, "resolve_output_root", lambda: tmp_path)
    monkeypatch.setattr(service_module, "resolve_web_python_executable", lambda root=None: "python")
    captured = []

    async def fake_exec(*args, **kwargs):
        captured.append({"args": args, "env": kwargs.get("env", {}), "preexec_fn": kwargs.get("preexec_fn")})
        return _Process(['{"quantized_weights":2}'])

    monkeypatch.setattr(service_module.asyncio, "create_subprocess_exec", fake_exec)
    app = _app(tmp_path)
    async with TestClient(TestServer(app)) as client:
        catalog = await (await client.get("/api/base-quantize/catalog")).json()
        assert catalog["cpu_info"]["logical_cores"] >= 1

        source = _source(tmp_path)
        bad_gpu = await client.post("/api/base-quantize/plan", json=_payload(source, gpu_index=-1))
        assert bad_gpu.status == 400
        bad_prio = await client.post("/api/base-quantize/plan", json=_payload(source, cpu_priority="urgent"))
        assert bad_prio.status == 400

        cuda_req = {
            "format": "qtip_1mad",
            "family": "krea2_raw",
            "source": str(source),
            "gpu_index": 1,
            "cpu_priority": "low",
            "params": {
                "bits": 4,
                "score_device": "cpu",
                "quantize_device": "cuda",
                "threads": 6,
                "interop_threads": 2,
            },
        }
        res = await client.post("/api/base-quantize/plan", json=cuda_req)
        assert res.status == 200
        await _wait_idle(app)
        assert len(captured) == 1
        call = captured[0]
        assert call["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        assert call["env"]["CUDA_VISIBLE_DEVICES"] == "1"
        assert call["env"]["OMP_NUM_THREADS"] == "6"
        assert call["env"]["MKL_NUM_THREADS"] == "6"
        assert "--threads" in call["args"] and "--interop-threads" in call["args"]
        assert callable(call["preexec_fn"])

        cpu_req = _payload(source, gpu_index=1, cpu_priority="normal")
        res_cpu = await client.post("/api/base-quantize/plan", json=cpu_req)
        assert res_cpu.status == 200
        await _wait_idle(app)
        assert "CUDA_VISIBLE_DEVICES" not in captured[1]["env"] or captured[1]["env"]["CUDA_VISIBLE_DEVICES"] == service_module.os.environ.get("CUDA_VISIBLE_DEVICES")
        assert captured[1]["preexec_fn"] is None


@_async_test
async def test_suggest_and_collect_hessian_routes(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module.settings_service, "resolve_output_root", lambda: tmp_path)
    monkeypatch.setattr(service_module, "resolve_web_python_executable", lambda root=None: "python")
    captured = []

    async def fake_exec(*args, **kwargs):
        captured.append({"args": args, "env": kwargs.get("env", {}), "preexec_fn": kwargs.get("preexec_fn")})
        return _Process(["[qtip-hessian] pass 1/1 sample 1/2 done", '{"collected":4,"skipped":0,"total_modules":4,"num_samples":2,"mode":"diag_h","stream_blocks":true}'])

    monkeypatch.setattr(service_module.asyncio, "create_subprocess_exec", fake_exec)
    app = _app(tmp_path)
    async with TestClient(TestServer(app)) as client:
        source = _source(tmp_path)
        suggest = await client.post(
            "/api/base-quantize/suggest-hessian",
            json={"family": "krea2_raw", "source": str(source), "mode": "diag_h"},
        )
        assert suggest.status == 200
        suggest_body = await suggest.json()
        assert suggest_body["dirname"] == "model_krea2_raw_hessian_diag_h"
        assert suggest_body["enough_space"] is True

        app["training_service"] = SimpleNamespace(status="running")
        busy = await client.post(
            "/api/base-quantize/collect-hessian",
            json={
                "family": "krea2_raw",
                "source": str(source),
                "output_dir": suggest_body["output_dir"],
                "params": {"mode": "diag_h", "synthetic": True, "device": "cuda", "acc_device": "cuda"},
            },
        )
        assert busy.status == 409
        app["training_service"] = None

        monkeypatch.setattr(service_module.shutil, "disk_usage", lambda _p: SimpleNamespace(free=1))
        low_disk = await client.post(
            "/api/base-quantize/collect-hessian",
            json={
                "family": "krea2_raw",
                "source": str(source),
                "output_dir": suggest_body["output_dir"],
                "params": {"mode": "diag_h", "synthetic": True, "device": "cpu", "acc_device": "cpu"},
            },
        )
        assert low_disk.status == 400
        monkeypatch.setattr(service_module.shutil, "disk_usage", lambda _p: SimpleNamespace(free=10**12))

        started = await client.post(
            "/api/base-quantize/collect-hessian",
            json={
                "family": "krea2_raw",
                "source": str(source),
                "output_dir": suggest_body["output_dir"],
                "gpu_index": 1,
                "cpu_priority": "low",
                "params": {
                    "mode": "diag_h",
                    "synthetic": True,
                    "num_samples": 2,
                    "timesteps": "0.5",
                    "device": "cuda",
                    "acc_device": "cuda",
                    "stream_blocks": True,
                    "resume": True,
                    "threads": 4,
                    "interop_threads": 1,
                },
            },
        )
        assert started.status == 200
        await _wait_idle(app)
        status = await (await client.get("/api/base-quantize/status")).json()
        assert status["status"] == "completed"
        assert status["action"] == "collect_hessian"
        assert status["result"]["collected"] == 4
        assert status["history"][0]["action"] == "collect_hessian"
        assert captured[0]["env"]["CUDA_VISIBLE_DEVICES"] == "1"
        assert captured[0]["env"]["OMP_NUM_THREADS"] == "4"
        assert callable(captured[0]["preexec_fn"])
        assert "--stream-blocks" in captured[0]["args"] and "--synthetic" in captured[0]["args"]
