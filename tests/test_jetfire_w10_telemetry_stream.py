"""CPU-only Jetfire epoch reporting, progress JSONL and live status contract."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from library.quantization import jetfire_telemetry as telemetry
from library.training import loop
from library.training.progress import ProgressSink, jetfire_epoch_sink, read_status, run_scope
from web.routes.training import handle_status
from web.services.training_service import TrainingService


@pytest.fixture
def sink(tmp_path):
    writer = ProgressSink(str(tmp_path / "progress.jsonl"), run="test", method="lora", preset=None)
    writer.run_start(total_steps=5, total_epochs=3, pid=1)
    yield writer
    writer.close()


@pytest.fixture
def monitor(tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMA_TRAINING_HISTORY_ROOT", str(tmp_path / "history"))
    monkeypatch.setenv("ANIMA_TRAINING_QUEUE_ROOT", str(tmp_path / "queue"))
    service = TrainingService(None)
    service.current_task_id = "test"
    service.current_task_dir = tmp_path
    service._progress_jsonl_path = tmp_path / "progress.jsonl"
    return service


def test_live_status_keeps_only_latest_epoch_separate_from_steps(sink, monitor):
    request = SimpleNamespace(app={"training_service": monitor})
    socket = Mock(send_str=AsyncMock())
    monitor.subscribe(socket)

    async def poll(*, final=False):
        await monitor._ingest_progress_jsonl(final=final)
        return json.loads((await handle_status(request)).text)

    async def run():
        sink.log({"loss": 0.25}, global_step=3, epoch=1)
        old = await poll()
        assert "jetfire_telemetry" not in old
        sink.jetfire_telemetry(step=3, epoch=1, snapshot={
            "dispatch": {"tier_hits": {"native_sm75_champion": 7, "triton_int8": 2}},
            "breaker_open": True,
            "dx_cache": {"hits": 3, "misses": 1, "bytes_saved_est": 1572864},
        })
        current = await poll()
        data = current["jetfire_telemetry"]
        assert (data["global_step"], data["epoch"], data["breaker_open"]) == (3, 1, True)
        assert data["dispatch"]["fallback_count"] == 2
        assert data["dx_cache"]["hit_rate"] == 0.75
        assert data["dx_cache"]["bytes_saved_mib"] == 1.5
        assert json.loads(socket.send_str.await_args.args[0]) == {"type": "jetfire_telemetry", "task_id": "test"}
        for key in ("latest_progress", "latest_metric", "metric_count"):
            assert current[key] == old[key]
        sink.log({"loss": 0.1}, global_step=5, epoch=2)
        assert (await poll())["jetfire_telemetry"] == data
        sink.jetfire_telemetry(step=5, epoch=2, snapshot={"breaker_open": False})
        sink.run_end(status="ok", final_step=5)
        final = await poll(final=True)
        assert final["metric_count"] == 2 and final["latest_metric"]["step"] == 5
        assert final["jetfire_telemetry"]["breaker_open"] is False
        assert final["jetfire_telemetry"]["epoch"] == 2
        assert final["jetfire_telemetry"]["dx_cache"] == {"available": False}
        monitor._reset_metric_runtime_state()
        assert "jetfire_telemetry" not in monitor.get_status_snapshot()

    asyncio.run(run())


@pytest.mark.parametrize("reset", [{"ev": "run_start"}, {"ev": "jetfire_telemetry", "snapshot": {}}])
def test_new_run_or_unavailable_sources_clear_stale_data(monitor, reset):
    asyncio.run(monitor._handle_progress_jsonl_event({"ev": "jetfire_telemetry", "breaker_open": True}))
    assert monitor.get_status_snapshot()["jetfire_telemetry"]["breaker_open"] is True
    asyncio.run(monitor._handle_progress_jsonl_event(reset))
    assert "jetfire_telemetry" not in monitor.get_status_snapshot()


def test_bounded_finite_host_counters_on_write_and_read(sink, monitor, tmp_path):
    class DeviceScalar:
        def fail(self):
            pytest.fail("must not convert a device scalar")

        item = __int__ = __float__ = __bool__ = __str__ = fail

    counts = {f"key{i}": i for i in range(1000)}
    raw = {
        "dispatch": {"tier_hits": counts, "fallback_reasons": counts, "max_pad_waste_ratio": float("inf")},
        "breaker_open": DeviceScalar(),
        "dx_cache": {"hits": 1, "misses": 0, "bytes_saved_est": float("nan"), "bytes_live": DeviceScalar()},
        "extra": counts,
    }
    sink.jetfire_telemetry(step=3, epoch=1, snapshot=raw)
    line = (tmp_path / "progress.jsonl").read_text(encoding="utf-8").splitlines()[-1]
    event = json.loads(line)
    json.dumps(event, allow_nan=False)
    clean = event["snapshot"]
    assert len(line) < 2048 and "extra" not in clean and clean["breaker_open"] is None
    assert len(clean["dispatch"]["tier_hits"]) == len(clean["dispatch"]["fallback_reasons"]) == 16
    assert clean["dx_cache"]["bytes_saved_mib"] == 0
    asyncio.run(monitor._handle_progress_jsonl_event({"ev": "jetfire_telemetry", **raw}))
    assert monitor.get_status_snapshot()["jetfire_telemetry"] == clean


def test_loop_shares_one_snapshot_per_epoch_including_truncated_final(sink, tmp_path, monkeypatch):
    collect = Mock(return_value=telemetry.sanitize_telemetry_for_json({"breaker_open": False}))
    monkeypatch.setattr(telemetry, "collect_jetfire_runtime_telemetry", collect)
    trainer = SimpleNamespace(progress_sink=sink)
    state = SimpleNamespace(
        args=SimpleNamespace(base_compute="w8a8_jetfire", max_train_steps=5),
        accelerator=Mock(is_main_process=True), network=Mock(), text_encoder=None, unet=None,
        current_epoch=SimpleNamespace(value=0), epoch_to_start=0, num_train_epochs=3,
        global_step=0, metadata={}, saver=Mock(), optimizer_eval_fn=Mock(), optimizer_train_fn=Mock(),
    )

    def steps(trainer, state, epoch):
        for _ in range(min(3, state.args.max_train_steps - state.global_step)):
            state.global_step += 1
            sink.log({"loss": 0.25}, global_step=state.global_step, epoch=epoch + 1)
            assert collect.call_count == epoch

    monkeypatch.setattr(loop, "_run_epoch_steps", steps)
    for name in ("_run_epoch_validation", "_log_epoch_average", "_run_adapter_epoch_hooks", "_run_sample_with_probe"):
        monkeypatch.setattr(loop, name, Mock())
    with run_scope(sink, final_step=lambda: state.global_step):
        loop.run_training_loop(trainer, state)
    path = tmp_path / "progress.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    reports = [e for e in events if e["ev"] == "jetfire_telemetry"]
    assert collect.call_count == 2
    assert [(e["epoch"], e["global_step"]) for e in reports] == [(1, 3), (2, 5)]
    assert json.loads(state.metadata["ss_jetfire_telemetry"]) == {"global_step": 5, **reports[-1]["snapshot"]}
    assert read_status(str(path))["metrics"] == {"loss": 0.25}


def test_disabled_and_legacy_sinks_pass_through():
    assert jetfire_epoch_sink(SimpleNamespace(), 1) is None
    assert jetfire_epoch_sink(SimpleNamespace(progress_sink=None), 1) is None
    legacy = SimpleNamespace(emit=Mock())
    assert jetfire_epoch_sink(SimpleNamespace(progress_sink=legacy), 1) is legacy
