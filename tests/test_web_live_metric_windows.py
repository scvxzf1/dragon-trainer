"""Compatibility and task safety for all-recorded live metric reads."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from aiohttp import web

from web.routes.training import handle_metrics
from web.services.training_service import TrainingService


def test_live_metrics_default_tail_and_explicit_all():
    service = TrainingService.__new__(TrainingService)
    service._metrics_history = [{"step": step, "loss": step} for step in range(7889)]
    assert len(service.get_metrics_history()) == 500
    assert service.get_metrics_history()[0]["step"] == 7389
    assert len(service.get_metrics_history(include_all=True)) == 7889
    assert service.get_metrics_history(include_all=True)[0]["step"] == 0


def test_live_metrics_route_preserves_default_and_task_guard():
    calls = []
    service = SimpleNamespace(
        get_status_snapshot=lambda: {"task_id": "current"},
        get_metrics_history=lambda **kwargs: calls.append(kwargs) or [{"step": 1}],
    )

    def request(query):
        return SimpleNamespace(app={"training_service": service}, query=query)

    response = asyncio.run(handle_metrics(request({"task_id": "current", "all": "1"})))
    assert json.loads(response.text) == [{"step": 1}]
    assert calls == [{"include_all": True}]
    asyncio.run(handle_metrics(request({})))
    assert calls[-1] == {}
    with pytest.raises(web.HTTPConflict):
        asyncio.run(handle_metrics(request({"task_id": "previous", "all": "1"})))
    assert len(calls) == 2


def _progress_reader(path, events):
    service = TrainingService.__new__(TrainingService)
    service._progress_jsonl_path = path
    service._progress_jsonl_offset = 0
    service._progress_jsonl_seen = set()
    service._progress_jsonl_lock = None

    async def consume(event):
        events.append(event)

    service._handle_progress_jsonl_event = consume
    return service


def test_progress_reader_retains_split_utf8_and_flushes_unterminated_final_record(tmp_path):
    async def run():
        path = tmp_path / "progress.jsonl"
        events = []
        service = _progress_reader(path, events)
        start = b'{"ev":"run_start"}\r\n'
        checkpoint = '{"ev":"ckpt","path":"模型"}'.encode()
        split = checkpoint.index("模".encode()) + 1
        path.write_bytes(start + checkpoint[:split])
        await service._ingest_progress_jsonl()
        assert service._progress_jsonl_offset == len(start)
        with path.open("ab") as stream:
            stream.write(checkpoint[split:])
        await service._ingest_progress_jsonl()
        assert events == [{"ev": "run_start"}]
        with path.open("ab") as stream:
            stream.write(b'\n{"ev":"step","global_step":')
        await service._ingest_progress_jsonl()
        assert service._progress_jsonl_offset == len(start + checkpoint) + 1
        assert events[-1] == {"ev": "ckpt", "path": "模型"}
        with path.open("ab") as stream:
            stream.write(b'1}\n{"ev":"run_end"}')
        await service._ingest_progress_jsonl()
        assert events[-1] == {"ev": "step", "global_step": 1}
        await service._ingest_progress_jsonl(final=True)
        await service._ingest_progress_jsonl(final=True)
        assert [event["ev"] for event in events] == ["run_start", "ckpt", "step", "run_end"]
        assert service._progress_jsonl_offset == path.stat().st_size

    asyncio.run(run())


def test_progress_reader_restarts_on_truncate_and_logs_bad_final_tail_once(tmp_path):
    async def run():
        path = tmp_path / "progress.jsonl"
        events, logs = [], []
        service = _progress_reader(path, events)
        service._remember_log = lambda kind, line: logs.append(line)
        path.write_bytes(b'{"ev":"run_start"}\n{"ev":"unfinished')
        await service._ingest_progress_jsonl()
        path.write_bytes(b'{"ev":"val"}\n')
        await service._ingest_progress_jsonl()
        path.write_bytes(b'{"ev":"step","global_step":2}\n{"ev":"\xe6')
        await service._ingest_progress_jsonl()
        assert not logs
        await service._ingest_progress_jsonl(final=True)
        await service._ingest_progress_jsonl(final=True)
        assert [event["ev"] for event in events] == ["run_start", "val", "step"]
        assert len(logs) == 1 and "无法解析" in logs[0]

    asyncio.run(run())


def test_progress_final_drain_waits_for_inflight_events(tmp_path):
    async def run():
        path = tmp_path / "progress.jsonl"
        events = []
        service = _progress_reader(path, events)
        started = asyncio.Event()
        release = asyncio.Event()

        async def consume(event):
            if event["ev"] == "run_start":
                started.set()
                await release.wait()
            events.append(event["ev"])

        service._handle_progress_jsonl_event = consume
        path.write_bytes(b'{"ev":"run_start"}\n{"ev":"step"}\n')
        poll = asyncio.create_task(service._ingest_progress_jsonl())
        await asyncio.wait_for(started.wait(), timeout=1)
        with path.open("ab") as stream:
            stream.write(b'{"ev":"run_end"}')
        final = asyncio.create_task(service._ingest_progress_jsonl(final=True))
        await asyncio.sleep(0)
        release.set()
        await asyncio.wait_for(asyncio.gather(poll, final), timeout=1)
        assert events == ["run_start", "step", "run_end"]

    asyncio.run(run())
