"""CPU-only profile injection and optional Jetfire host counter contracts."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from library.quantization import _jetfire_cuda_ops as ops
from library.quantization import jetfire_telemetry as telemetry
from library.quantization.jetfire_adaptive_policy import (
    AdaptiveCircuitBreaker,
    GemmRequest,
    decide_dispatch,
)


@pytest.fixture
def properties(monkeypatch):
    probe = Mock()
    monkeypatch.setattr(torch.cuda, "get_device_properties", probe)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx: [(7, 5), (8, 6)][idx])
    monkeypatch.setattr(ops, "_LOADED_PROFILES", {})
    monkeypatch.setattr(ops, "_LOADED_CAPS", set())
    monkeypatch.setattr(ops, "_FAILED_DEVICES", {})
    monkeypatch.setattr(ops, "_BREAKER", AdaptiveCircuitBreaker())
    return probe


@pytest.mark.parametrize("idx,cap,sms,shape,dtype,hint", [
    (0, (7, 5), 56, (512, 1024, 4096), "fp16", "sm75_bm64_n128"),
    (1, (8, 6), 82, (1152, 1536, 6144), "bf16", "sm86_bm64_n128_2stage"),
])
def test_native_profiles_drive_tail_hints(properties, monkeypatch, idx, cap, sms, shape, dtype, hint):
    device = torch.device("cuda", idx)
    req = GemmRequest(*shape, out_dtype=dtype, ptr_aligned16=True)
    properties.return_value = SimpleNamespace(multiProcessorCount=str(sms))
    assert ops._dispatch_profile(device, native_loaded=False)[0].sm_count == 0
    properties.assert_not_called()

    uncached, cooldown = ops._dispatch_profile(device, native_loaded=True)
    assert not cooldown and uncached.sm_count == sms
    assert decide_dispatch(uncached, req).tail_hint == hint

    # PyTorch exposes the same device property in snake_case.
    properties.return_value = SimpleNamespace(multi_processor_count=sms)
    monkeypatch.setattr(ops, "_LOADING", True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    ops._mark_device_loaded(idx, cap)
    cached, cooldown = ops._dispatch_profile(device, native_loaded=True)
    assert cached is ops._LOADED_PROFILES[idx] and cached == uncached and not cooldown
    assert decide_dispatch(cached, req).tail_hint == hint
    assert properties.call_args_list == [call(idx), call(idx)]


@pytest.mark.parametrize("error", [RuntimeError, AttributeError, AssertionError, TypeError, ValueError])
def test_probe_failure_never_marks_native_failed(properties, error):
    properties.side_effect = error("SM count unavailable")
    device = torch.device("cuda:0")
    assert ops._dispatch_profile(device, native_loaded=True)[0].sm_count == 0
    ops._mark_device_loaded(0, (7, 5))
    profile, cooldown = ops._dispatch_profile(device, native_loaded=True)
    assert profile.sm_count == 0 and profile.native_loaded and not cooldown
    assert not ops._FAILED_DEVICES and ops._BREAKER.failure_count(0, profile.cap) == 0


def test_negative_sm_count_and_uninitialized_loader(properties, monkeypatch):
    properties.return_value = SimpleNamespace(multiProcessorCount=-1)
    assert ops._probe_sm_count(0) == 0
    monkeypatch.setattr(ops, "_LOADING", True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    ops._mark_device_loaded(0, (7, 5))
    assert ops._LOADED_PROFILES[0].sm_count == 0
    properties.assert_called_once_with(0)


def test_optional_extension_stats(monkeypatch):
    for ext in (None, SimpleNamespace()):
        monkeypatch.setattr(ops, "_EXT_MODULE", ext)
        assert ops.get_native_dispatch_stats() is None

    class DeviceScalar:
        def __int__(self):
            pytest.fail("a counter read must never synchronize a device")

    stats = Mock(return_value={
        "sm75_t": "7", "sm75_u3": -1, "sm86_s12": 5, "bad": float("nan"), "tensor": DeviceScalar(), 1: 10,
    })
    monkeypatch.setattr(ops, "_EXT_MODULE", SimpleNamespace(jf_dispatch_stats=stats))
    assert ops.get_native_dispatch_stats(1) == {"sm75_t": 7, "sm75_u3": 0, "sm86_s12": 5}
    stats.assert_called_once_with(1)
    stats.return_value = None
    assert ops.get_native_dispatch_stats() is None
    stats.side_effect = RuntimeError("counter read failed")
    assert ops.get_native_dispatch_stats() is None


def test_native_collection_is_optional_and_independent(monkeypatch):
    tiers = {"native_sm86_aligned": 7}
    triton = SimpleNamespace(get_jetfire_dispatch_telemetry=lambda: {"tier_hits": tiers})
    ext = SimpleNamespace(jf_dx_transpose_cache_stats=lambda: {"hits": 105, "misses": 7})
    monkeypatch.setitem(sys.modules, "library.quantization.jetfire_triton", triton)
    monkeypatch.setattr(ops, "_FAILED_DEVICES", {})
    monkeypatch.setattr(ops, "_EXT_MODULE", ext)
    legacy = telemetry.collect_jetfire_runtime_telemetry()
    assert legacy.keys() == {"dispatch", "breaker_open", "dx_cache"}
    assert legacy["dx_cache"]["hits"] == 105 and legacy["breaker_open"] is False
    assert "native=" not in telemetry.format_jetfire_telemetry_line(legacy)

    counts = {"sm86_s12": 5, "sm86_lora": 2, "sm75_t": 0, "total": 7}
    ext.jf_dispatch_stats = Mock(return_value=counts)
    assert telemetry.collect_jetfire_runtime_telemetry(include_native_dispatch=False) == legacy
    ext.jf_dispatch_stats.assert_not_called()
    current = telemetry.collect_jetfire_runtime_telemetry()
    ext.jf_dispatch_stats.assert_called_once_with(-1)
    assert current == {**legacy, "native_dispatch": counts, "native_hits": 7}
    assert current["dispatch"]["tier_hits"] == {"native_sm86_aligned": 7}
    assert telemetry.sanitize_telemetry_for_json(json.loads(json.dumps(current))) == current
    assert telemetry.format_jetfire_telemetry_line(current).endswith(" native=7(sm86_s12=5,sm86_lora=2)")
    assert telemetry.collect_jetfire_runtime_telemetry(include_dx_cache=False)["native_hits"] == 7
    ext.jf_dispatch_stats.side_effect = RuntimeError("unavailable")
    assert telemetry.collect_jetfire_runtime_telemetry() == legacy


def test_native_fast_path_reaches_epoch_metadata_without_python_hits(monkeypatch):
    triton = SimpleNamespace(get_jetfire_dispatch_telemetry=lambda: {"tier_hits": {}})
    monkeypatch.setitem(sys.modules, "library.quantization.jetfire_triton", triton)
    counts = dict.fromkeys(telemetry.NATIVE_DISPATCH_KEYS, 1)
    monkeypatch.setattr(ops, "_EXT_MODULE", SimpleNamespace(jf_dispatch_stats=lambda device: counts))
    metadata, sink = {}, SimpleNamespace(emit=Mock())
    telemetry.report_jetfire_telemetry(metadata, 4, sink)
    payload = json.loads(metadata["ss_jetfire_telemetry"])
    assert payload["dispatch"]["tier_hits"] == {}
    assert payload["native_dispatch"] == counts and payload["native_hits"] == 12
    sink.emit.assert_called_once_with("jetfire_telemetry", **payload)


def test_native_delta_clamps_each_key_and_recomputes_hits():
    prev = {"native_dispatch": {"sm75_bm64": 9, "sm86_tail_split": 4}}
    curr = {"native_dispatch": {"sm75_bm64": 2, "sm86_tail_split": 7, "sm80_general": 1}, "native_hits": 999}
    delta = telemetry.compute_telemetry_delta(prev, curr)
    assert delta["native_dispatch"] == {"sm75_bm64": 0, "sm86_tail_split": 3, "sm80_general": 1}
    assert delta["native_hits"] == 4
    assert "dX=n/a native=4(sm86_tail_split=3,sm80_general=1)" in telemetry.format_jetfire_telemetry_line(delta)
    assert telemetry.compute_telemetry_delta({}, curr)["native_hits"] == 10
    assert telemetry.compute_telemetry_delta(curr, {}) == telemetry.sanitize_telemetry_for_json({})
    assert "native=" not in telemetry.format_jetfire_telemetry_line(telemetry.compute_telemetry_delta(curr, curr))


@pytest.mark.parametrize("counts", [
    {}, {"total": 100}, {"sm75_u3": -1, "sm86_k128": True, "sm86_lora": float("inf"), "bad\nkey": 5},
])
def test_native_json_drops_unsafe_counts_and_ignores_untrusted_totals(counts):
    clean = telemetry.sanitize_telemetry_for_json({"native_dispatch": counts, "native_hits": 999})
    assert clean["native_hits"] == 0
    assert "bad\nkey" not in clean["native_dispatch"]
    assert all(type(n) is int and n >= 0 for n in clean["native_dispatch"].values())
    assert "native=" not in telemetry.format_jetfire_telemetry_line(clean)
    assert json.loads(json.dumps(clean, allow_nan=False)) == clean
