"""CPU contracts for the helpers exported through library.runtime.offloading."""

import importlib.util
import logging
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from torch import nn

from library.runtime import offloading, offloading_helpers


def test_offloading_reexports_helpers():
    assert offloading._SwapSlabView is offloading_helpers._SwapSlabView
    for name in (
        "_try_foreach_h2d_copy",
        "_wait_for_async_cuda_copy_on_current_stream",
        "_finalize_async_cuda_timings",
        "swap_weight_devices_no_cuda",
        "_restore_packed_int8_slab",
        "_master_stored_nbytes",
        "to_device",
        "to_cpu",
        "create_cpu_offloading_wrapper",
    ):
        assert getattr(offloading, name) is getattr(offloading_helpers, name)


def test_wrapper_honors_dynamically_loaded_offloading_module(monkeypatch):
    # The isolated memory probe installs its offloader in sys.modules directly.
    spec = importlib.util.spec_from_file_location(offloading.__name__, offloading.__file__)
    active = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, active)
    spec.loader.exec_module(active)
    device = torch.device("cpu")
    factory = importlib.import_module(spec.name).create_cpu_offloading_wrapper
    wrapped = factory(lambda value: value, device)
    active.to_device = Mock(wraps=active.to_device)
    active.to_cpu = Mock(wraps=active.to_cpu)

    tensor = torch.ones(2)
    assert wrapped([tensor])[0] is tensor
    active.to_device.assert_any_call(tensor, device)
    active.to_cpu.assert_any_call(tensor)


def test_wrapper_uses_live_transfer_hooks_including_recursive_calls(monkeypatch):
    device = torch.device("cpu")
    wrapped = offloading.create_cpu_offloading_wrapper(lambda data: data, device)
    to_device = Mock(wraps=offloading.to_device)
    to_cpu = Mock(wraps=offloading.to_cpu)
    monkeypatch.setattr(offloading, "to_device", to_device)
    monkeypatch.setattr(offloading, "to_cpu", to_cpu)

    tensor = torch.tensor([1.0], requires_grad=True)
    marker = object()
    result = wrapped({"nested": [(tensor, marker)]})
    assert result == {"nested": [(tensor, marker)]}
    assert result["nested"][0][1] is marker
    to_device.assert_any_call(tensor, device)
    to_cpu.assert_any_call(tensor)


def test_cpu_swap_uses_original_policy_clock_and_sync_hooks(monkeypatch):
    device = torch.device("cpu")
    source = nn.Linear(2, 2).requires_grad_(False)
    target = nn.Linear(2, 2).requires_grad_(False)
    ensure = Mock()
    sync = Mock()
    monkeypatch.setattr(offloading, "_can_swap_frozen_weight_to_cpu", lambda module: False)
    monkeypatch.setattr(offloading, "_ensure_weight_on_device", ensure)
    monkeypatch.setattr(offloading, "synchronize_device", sync)
    clock = SimpleNamespace(perf_counter=Mock(side_effect=[1, 2, 3, 5]))
    monkeypatch.setattr(offloading, "time", clock)

    timings = offloading.swap_weight_devices_no_cuda(device, source, target)
    assert ensure.call_args_list == [call(source, device), call(target, device)]
    assert sync.call_args_list == [call(device), call(device)]
    assert timings == {"d2h_ms": 1000.0, "h2d_ms": 2000.0}


def test_foreach_copy_failure_falls_back_through_original_torch(monkeypatch):
    copy = Mock(side_effect=RuntimeError("unsupported"))
    monkeypatch.setattr(offloading, "torch", SimpleNamespace(_foreach_copy_=copy))
    dst = [SimpleNamespace(device=torch.device("cuda"), dtype=torch.float32, numel=lambda: 2)] * 2
    src = [torch.zeros(2), torch.ones(2)]
    assert offloading._try_foreach_h2d_copy(dst, src) is False
    copy.assert_called_once_with(dst, src, non_blocking=True)


def test_timing_diagnostics_use_original_hook(monkeypatch):
    report = Mock()
    monkeypatch.setattr(offloading, "_log_profile_failure", report)
    error = ValueError("bad event")
    start = Mock(elapsed_time=Mock(side_effect=error))
    end = Mock()
    timings = {"_h2d_start_event": start, "_h2d_end_event": end, "h2d_ms": 7.0}
    events = offloading._finalize_async_cuda_timings(timings, synchronize=False, events_ready=True)
    assert events == (None, start, end, None, None, False)
    assert timings == {"h2d_ms": 7.0}
    end.synchronize.assert_not_called()
    report.assert_called_once_with("CUDA elapsed_time failed for h2d_ms", error, level=logging.DEBUG)


def test_helper_and_offloader_share_logger_and_throttle(monkeypatch, caplog):
    monkeypatch.setattr(offloading, "_profile_log_after", {})
    monkeypatch.setattr(offloading, "time", SimpleNamespace(monotonic=lambda: 10.0))
    error = ValueError("bad event")
    start = Mock(elapsed_time=Mock(side_effect=error))
    timings = {"_h2d_start_event": start, "_h2d_end_event": Mock()}
    message = "CUDA elapsed_time failed for h2d_ms"
    with caplog.at_level(logging.DEBUG, logger=offloading.__name__):
        offloading_helpers._finalize_async_cuda_timings(timings, synchronize=False, events_ready=True)
        records = [r for r in caplog.records if message in r.getMessage()]
        assert [(r.name, r.levelno) for r in records] == [("library.runtime.offloading", logging.DEBUG)]
        assert offloading._profile_log_after == {message: 70.0}
        caplog.clear()
        offloading._log_profile_failure(message, error, level=logging.DEBUG)
        assert not any(message in r.getMessage() for r in caplog.records)


def test_stream_wait_records_only_around_dependency(monkeypatch):
    events = Mock()
    device = torch.device("cuda")
    monkeypatch.setattr(offloading, "torch", SimpleNamespace(cuda=events.cuda))
    events.cuda.current_stream.return_value = events.stream
    wait = offloading._wait_for_async_cuda_copy_on_current_stream
    wait(device, {})
    assert not events.mock_calls

    timings = {"_h2d_end_event": events.copy_end}
    wait(device, timings, wait_start_event=events.start, wait_end_event=events.end)
    assert events.mock_calls == [
        call.cuda.current_stream(device),
        call.start.record(events.stream),
        call.stream.wait_event(events.copy_end),
        call.end.record(events.stream),
    ]
    assert timings["_wait_start_event"] is events.start
    assert timings["_wait_end_event"] is events.end


def test_sync_failure_propagates_before_elapsed_time():
    error = RuntimeError("copy failed")
    end = Mock(synchronize=Mock(side_effect=error))
    start = Mock()
    timings = {"_h2d_start_event": start, "_h2d_end_event": end}
    with pytest.raises(RuntimeError) as caught:
        offloading._finalize_async_cuda_timings(timings, synchronize=True)
    assert caught.value is error
    start.elapsed_time.assert_not_called()


def test_packed_int8_restore_preserves_overlapping_staging_bytes():
    quantized = torch.arange(-5, 5, dtype=torch.int8)
    scales = torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0])
    plan = {"first": (0, 6, (3, 2), 0, 3), "last": (6, 4, (2, 2), 3, 2)}
    master = offloading.Int8BlockSwapCpuSlab(quantized, scales, plan)
    slab = torch.empty(10, dtype=torch.bfloat16)
    views = {"first": slab[:6].view(3, 2), "last": slab[6:].view(2, 2)}
    output_plan = (("first", (0, 6, (3, 2), slab.dtype)), ("last", (6, 4, (2, 2), slab.dtype)))

    offloading._restore_packed_int8_slab(
        master, slab, torch.empty_like(scales), views, output_plan, chunk_rows=2
    )
    expected = quantized.view(5, 2).float() * scales[:, None]
    assert torch.equal(slab.view(5, 2), expected.bfloat16())


def test_master_size_prefers_stored_bytes_and_preserves_failure_fallback():
    size = offloading._master_stored_nbytes
    assert size(torch.zeros(3, dtype=torch.float32)) == 12
    assert size(SimpleNamespace(stored_nbytes=lambda: 3, nbytes=9)) == 3
    assert size(SimpleNamespace(stored_nbytes=Mock(side_effect=ValueError), nbytes=9)) == 0
    assert size(SimpleNamespace(nbytes="invalid")) == 0
