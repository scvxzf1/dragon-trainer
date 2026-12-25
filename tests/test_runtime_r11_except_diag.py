"""CPU-only failure paths for block swapping, ConvRot and peak diagnostics."""

import logging
import threading
from types import SimpleNamespace
from unittest.mock import Mock, mock_open

import pytest
import torch

from library.runtime import block_swap_auto, block_swap_masters, offloading, peak_probe
from library.runtime.convrot import fused


@pytest.fixture(autouse=True)
def isolated_diagnostics(monkeypatch):
    monkeypatch.setattr(fused, "_capability_warned", False)
    monkeypatch.setattr(block_swap_masters, "_pin_memory_warned", False)
    monkeypatch.setattr(block_swap_masters, "_PARAMS4BIT_CLS", False)
    monkeypatch.setattr(block_swap_auto, "_logged_size_failures", set())
    monkeypatch.setattr(peak_probe, "_item_failure_logged", False)
    monkeypatch.setattr(offloading, "_profile_log_after", {})


def test_capability_fallback_warns_once_and_reprobes(monkeypatch, caplog):
    probe = Mock(side_effect=[AssertionError("no device"), RuntimeError("offline"), (7, 5), (8, 0)])
    monkeypatch.setattr(torch.cuda, "get_device_capability", probe)
    device = torch.device("cuda")
    with caplog.at_level(logging.WARNING, logger=fused.__name__):
        assert fused._cuda_default_tc_dtype(device) == torch.bfloat16
        assert fused._cuda_default_tc_dtype(device) == torch.bfloat16
        assert fused._cuda_default_tc_dtype(device) == torch.float16
        assert fused._cuda_default_tc_dtype(device) == torch.bfloat16
    assert len(caplog.records) == 1
    assert "bfloat16" in caplog.text and "AssertionError: no device" in caplog.text


@pytest.mark.parametrize("error", [RuntimeError, OSError])
def test_pin_fallback_retains_unpinned_master_and_warns_once(monkeypatch, caplog, error):
    weight = torch.arange(4, device="cpu")
    pin = Mock(side_effect=error("pin failed"))
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    with caplog.at_level(logging.WARNING, logger=block_swap_masters.__name__):
        for _ in range(2):
            master, stats = block_swap_masters._capture_cpu_master(
                weight, pin_memory=True, transfer_dtype="native"
            )
            assert torch.equal(master, weight) and not master.is_pinned()
            assert stats["stored_bytes"] == weight.nbytes
    assert pin.call_count == 2
    assert len(caplog.records) == 1
    assert "unpinned" in caplog.text and f"{error.__name__}: pin failed" in caplog.text


def _block(*masters):
    return SimpleNamespace(_cpu_weight_masters=[dict(enumerate(masters))])


def test_block_size_falls_back_then_skips_invalid_nbytes(caplog):
    block = _block(
        SimpleNamespace(stored_nbytes=Mock(side_effect=RuntimeError("unavailable")), nbytes=7),
        SimpleNamespace(nbytes="invalid"),
        SimpleNamespace(stored_nbytes=lambda: 5, nbytes=100),
    )
    with caplog.at_level(logging.DEBUG, logger=block_swap_auto.__name__):
        for _ in range(2):
            assert block_swap_auto.per_block_bytes(block, 0) == 12
    assert len(caplog.records) == 2
    assert "stored_nbytes" in caplog.text and "ValueError" in caplog.text


def test_peak_probe_falls_back_to_string_once(caplog):
    tensor = torch.tensor([1, 2], device="cpu")
    with caplog.at_level(logging.DEBUG, logger=peak_probe.__name__):
        for _ in range(2):
            assert peak_probe._jsonable(tensor) == str(tensor)
        assert peak_probe._jsonable(tensor[0]) == 1
    assert len(caplog.records) == 1 and "item()" in caplog.text


@pytest.mark.parametrize("error", [MemoryError, torch.cuda.OutOfMemoryError, KeyError])
def test_unexpected_probe_and_pin_errors_propagate(monkeypatch, error):
    fail = Mock(side_effect=error("unexpected"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", fail)
    monkeypatch.setattr(torch.Tensor, "pin_memory", fail)
    with pytest.raises(error, match="unexpected"):
        fused._cuda_default_tc_dtype(torch.device("cuda"))
    with pytest.raises(error, match="unexpected"):
        block_swap_masters._capture_cpu_master(
            torch.ones(1, device="cpu"), pin_memory=True, transfer_dtype="native"
        )
    with pytest.raises(error, match="unexpected"):
        block_swap_auto.per_block_bytes(_block(SimpleNamespace(stored_nbytes=fail)), 0)
    with pytest.raises(error, match="unexpected"):
        block_swap_auto.per_block_bytes(_block(SimpleNamespace(nbytes=Mock(__int__=fail))), 0)
    with pytest.raises(error, match="unexpected"):
        peak_probe._jsonable(SimpleNamespace(item=fail))


@pytest.mark.parametrize("error", [MemoryError, torch.cuda.OutOfMemoryError])
def test_peak_write_does_not_recapture_item_oom(monkeypatch, error):
    monkeypatch.setattr(peak_probe, "open", mock_open(), raising=False)
    probe = peak_probe.PeakProbe("unused.jsonl")
    with pytest.raises(error, match="item OOM"):
        probe.write({"value": SimpleNamespace(item=Mock(side_effect=error("item OOM")))})


@pytest.mark.parametrize(
    "event, metric, error",
    [
        ("_h2d_start_event", "h2d_ms", RuntimeError),
        ("_ready_event", "event_wait_ms", ValueError),
        ("_wait_start_event", "gpu_wait_ms", TypeError),
    ],
)
def test_elapsed_time_isolated_and_rate_limited(event, metric, error, caplog):
    timings = {
        "_h2d_start_event": Mock(),
        "_h2d_end_event": Mock(),
        "_ready_event": Mock(),
        "_wait_start_event": Mock(),
        "_wait_end_event": Mock(),
        "_event_timing": True,
    }
    expected = {"h2d_ms": 2.0, "event_wait_ms": 2.0, "gpu_wait_ms": 2.0}
    expected[metric] = 1.0
    for key in ("_h2d_start_event", "_ready_event", "_wait_start_event"):
        timings[key].elapsed_time.return_value = 2.0
    timings[event].elapsed_time.side_effect = error("bad event")
    with caplog.at_level(logging.DEBUG, logger=offloading.__name__):
        for _ in range(2):
            sample = {**timings, metric: 1.0}
            offloading._finalize_async_cuda_timings(sample, synchronize=False, events_ready=True)
            assert sample == expected
    assert len(caplog.records) == 1 and metric in caplog.text
    for fatal in (MemoryError, torch.cuda.OutOfMemoryError, KeyError):
        timings[event].elapsed_time.side_effect = fatal("timing failed")
        with pytest.raises(fatal, match="timing failed"):
            offloading._finalize_async_cuda_timings(timings.copy(), synchronize=True)


def _pending_profile(event):
    offloader = offloading.Offloader.__new__(offloading.Offloader)
    offloader.cuda_available = False
    offloader.profiler = Mock()
    offloader._pending_profile_events = []
    offloader._pending_profile_lock = threading.Lock()
    offloader._release_cuda_event = Mock()
    offloader._build_profile_wait_event = Mock(return_value={"sample": 1})
    offloader._queue_profile_wait_event(
        phase="forward",
        meta={},
        timings={"_h2d_end_event": event},
        enqueued_at=None,
        wait_requested_at=1.0,
        wait_returned_at=2.0,
    )
    return offloader


def test_blocking_sync_retries_same_sample_and_warns_once(caplog):
    event = Mock()
    event.query.return_value = False
    event.synchronize.side_effect = [RuntimeError("pending"), RuntimeError("pending"), None]
    offloader = _pending_profile(event)
    with caplog.at_level(logging.WARNING, logger=offloading.__name__):
        offloader.flush_profile_events(blocking=True)
    assert event.synchronize.call_count == 3
    assert not offloader._pending_profile_events
    assert len(caplog.records) == 1 and "synchronize()" in caplog.text
    writes = offloader.profiler.write_many.call_args_list
    assert [item for call in writes for item in call.args[0]] == [{"sample": 1}]


@pytest.mark.parametrize("operation", ["query", "synchronize"])
@pytest.mark.parametrize("error", [MemoryError, torch.cuda.OutOfMemoryError])
def test_pending_event_oom_propagates(operation, error):
    event = Mock()
    event.query.return_value = False
    getattr(event, operation).side_effect = error(operation)
    with pytest.raises(error, match=operation):
        _pending_profile(event).flush_profile_events(blocking=True)


def _run_poller(monkeypatch, flush):
    # Run the daemon target synchronously so fatal exceptions reach pytest.
    stop = Mock()
    stop.is_set.side_effect = [False, False, False, False, True]
    offloader = SimpleNamespace(
        profiler=Mock(),
        cuda_available=True,
        _profile_poller=None,
        _profile_poller_stop=stop,
        _profile_poll_interval_s=0.01,
        flush_profile_events=flush,
    )
    monkeypatch.setattr(threading.Thread, "start", threading.Thread.run)
    offloading.Offloader._ensure_profile_poller(offloader)


def test_poller_continues_and_throttles_warnings_for_60s(monkeypatch, caplog):
    clock = Mock(side_effect=[0.0, 59.9, 60.0])
    monkeypatch.setattr(offloading, "time", SimpleNamespace(monotonic=clock))
    flush = Mock(side_effect=[OSError("busy"), OSError("busy"), OSError("busy"), None])
    with caplog.at_level(logging.WARNING, logger=offloading.__name__):
        _run_poller(monkeypatch, flush)
    assert flush.call_count == 4
    assert len(caplog.records) == 2 and "OSError: busy" in caplog.text


@pytest.mark.parametrize(
    "error", [MemoryError, torch.cuda.OutOfMemoryError, KeyboardInterrupt, SystemExit]
)
def test_poller_propagates_fatal_errors(monkeypatch, error):
    with pytest.raises(error, match="poll failed"):
        _run_poller(monkeypatch, Mock(side_effect=error("poll failed")))


@pytest.mark.parametrize("finalizing", [False, True])
def test_shutdown_cleanup_is_independent_and_silent(monkeypatch, capsys, finalizing):
    monkeypatch.setattr(offloading, "sys", SimpleNamespace(is_finalizing=lambda: finalizing))
    monkeypatch.setattr(offloading, "logger", None)
    obj = SimpleNamespace(
        flush_profile_events=Mock(side_effect=MemoryError),
        _stop_profile_poller=Mock(side_effect=RuntimeError),
        _disk_slab_store=Mock(),
        supports_backward=True,
        remove_handles=[Mock(), Mock()],
    )
    obj._disk_slab_store.close.side_effect = OSError
    obj.remove_handles[0].remove.side_effect = RuntimeError
    offloading.ModelOffloader.__del__(obj)
    offloading.ModelOffloader.__del__(SimpleNamespace(supports_backward=True))
    if finalizing:
        obj.flush_profile_events.assert_not_called()
    else:
        obj.flush_profile_events.assert_called_once_with(blocking=True)
    obj._stop_profile_poller.assert_called_once()
    obj._disk_slab_store.close.assert_called_once()
    obj.remove_handles[1].remove.assert_called_once()
    assert capsys.readouterr().err == ""
