from __future__ import annotations

import asyncio
from functools import wraps
import json
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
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
    return {"format": "mixed_nf4", "family": "krea2_raw", "source": str(source),
            "params": {"policy": "main-mlp", "score_device": "cpu", "quantize_device": "cpu"}, **extra}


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
        suggest = await client.post("/api/base-quantize/suggest-output", json=_payload(_source(tmp_path)))
        body = await suggest.json()
        assert suggest.status == 200
        assert body["filename"] == "model_nf4_main_mlp.safetensors"
        assert {"estimated_bytes", "free_bytes", "enough_space", "exists", "source_bytes"} <= body.keys()
        bad = await client.post("/api/base-quantize/suggest-output", json=_payload("../model.safetensors"))
        assert bad.status == 400


@_async_test
async def test_safety_validation_and_gpu_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module.settings_service, "resolve_output_root", lambda: tmp_path)
    app = _app(tmp_path)
    source = _source(tmp_path)
    async with TestClient(TestServer(app)) as client:
        base = _payload(source, output=str(tmp_path / "out.safetensors"), auto_verify=False)
        parent = await client.post("/api/base-quantize/start", json={**base, "source": "../model.safetensors"})
        assert parent.status == 400
        same = await client.post("/api/base-quantize/start", json={**base, "output": str(source)})
        assert same.status == 400
        exists_path = tmp_path / "exists.safetensors"
        exists_path.touch()
        exists = await client.post("/api/base-quantize/start", json={**base, "output": str(exists_path)})
        assert exists.status == 400
        unsupported = await client.post("/api/base-quantize/start", json={**base, "family": "moss_image"})
        assert unsupported.status == 400
        monkeypatch.setattr(service_module.shutil, "disk_usage", lambda _p: SimpleNamespace(free=1))
        space = await client.post("/api/base-quantize/start", json=base)
        assert space.status == 400
        monkeypatch.setattr(service_module.shutil, "disk_usage", lambda _p: SimpleNamespace(free=10**12))
        app["training_service"] = SimpleNamespace(status="running", current_task_id="train-1")
        cuda = {**base, "params": {**base["params"], "quantize_device": "cuda"}}
        conflict = await client.post("/api/base-quantize/start", json=cuda)
        assert conflict.status == 409
        monkeypatch.setattr(service_module, "resolve_web_python_executable", lambda root=None: "python")
        monkeypatch.setattr(service_module.asyncio, "create_subprocess_exec", lambda *args, **kwargs: asyncio.sleep(0, result=_Process([])))
        cpu = await client.post("/api/base-quantize/start", json=base)
        assert cpu.status == 200
        await asyncio.sleep(0.02)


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
        return _Process(['noise', '{"ok":true}'])

    monkeypatch.setattr(service_module.asyncio, "create_subprocess_exec", fake_exec)
    async with TestClient(TestServer(_app(tmp_path))) as client:
        source = _source(tmp_path)
        plan = await client.post("/api/base-quantize/plan", json=_payload(source))
        assert plan.status == 200
        await asyncio.sleep(0.02)
        status = await (await client.get("/api/base-quantize/status")).json()
        assert status["plan_report"] == {"planned": True}
        output = tmp_path / "converted.safetensors"
        start = await client.post("/api/base-quantize/start", json=_payload(source, output=str(output), auto_verify=True))
        assert start.status == 200
        await asyncio.sleep(0.02)
        status = await (await client.get("/api/base-quantize/status")).json()
        assert status["status"] == "completed" and status["verify_result"] == {"ok": True}
        assert len(calls) == 3
        history = json.loads((tmp_path / ".base-quantize/history.json").read_text())
        assert history[0]["verified"] is True
        verification = await client.post("/api/base-quantize/verify", json={"format": "mixed_nf4", "family": "krea2_raw", "source": None, "output": str(source)})
        assert verification.status == 200
        await asyncio.sleep(0.02)


@_async_test
async def test_stop_active_process(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module.settings_service, "resolve_output_root", lambda: tmp_path)
    monkeypatch.setattr(service_module, "resolve_web_python_executable", lambda root=None: "python")
    gate = asyncio.Event()

    class WaitingProcess(_Process):
        async def wait(self):
            await gate.wait()
            return await super().wait()

        def terminate(self):
            gate.set()
            super().terminate()

    async def fake_exec(*_args, **_kwargs):
        return WaitingProcess([])

    monkeypatch.setattr(service_module.asyncio, "create_subprocess_exec", fake_exec)
    async with TestClient(TestServer(_app(tmp_path))) as client:
        response = await client.post("/api/base-quantize/plan", json=_payload(_source(tmp_path)))
        assert response.status == 200
        stopped = await client.post("/api/base-quantize/stop")
        assert stopped.status == 200
        assert (await stopped.json())["status"] == "stopped"
