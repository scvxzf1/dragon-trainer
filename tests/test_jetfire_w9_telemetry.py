"""CPU-only checks for the Jetfire epoch summary and checkpoint metadata."""

import ast
import json
import logging
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from library.quantization import jetfire_telemetry as telemetry
from library.quantization.jetfire_adaptive_policy import (
    AdaptiveCircuitBreaker,
    DispatchDecision,
    DispatchTelemetry,
)

_TRITON = "library.quantization.jetfire_triton"
_OPS = "library.quantization._jetfire_cuda_ops"
_MIB = 1024 * 1024


@pytest.fixture
def runtime(monkeypatch):
    counters = DispatchTelemetry()
    for tier, reason in (
        ("native_sm75_champion", "aligned"),
        ("triton_int8", "native_cooldown"),
        ("aten_fallback", "check_finite"),
        ("reject", "invalid"),
    ):
        counters.record(DispatchDecision(tier, reason))
    dispatch = Mock(return_value=counters.summary())
    stats = Mock(return_value={
        "hits": 3, "misses": 1, "bypasses": 2, "evictions": 1,
        "bytes_saved_est": 3 * _MIB // 2, "bytes_live": _MIB,
    })
    ops = SimpleNamespace(
        _EXT_MODULE=SimpleNamespace(jf_dx_transpose_cache_stats=stats),
        _FAILED_DEVICES={},
        _BREAKER=AdaptiveCircuitBreaker(clock=lambda: ops.now),
        now=0.0,
        ensure_jetfire_cuda_loaded=lambda: pytest.fail("must not load an extension"),
    )
    monkeypatch.setitem(sys.modules, _TRITON, SimpleNamespace(get_jetfire_dispatch_telemetry=dispatch))
    monkeypatch.setitem(sys.modules, _OPS, ops)
    return SimpleNamespace(ops=ops, stats=stats, dispatch=dispatch)


def test_unloaded_backends_stay_unloaded(monkeypatch):
    for name in (_TRITON, _OPS):
        monkeypatch.delitem(sys.modules, name, raising=False)
    snapshot = telemetry.collect_jetfire_runtime_telemetry()
    assert snapshot["dispatch"] == snapshot["dx_cache"] == {"available": False}
    assert snapshot["breaker_open"] is None
    assert "dX=n/a" in telemetry.format_jetfire_telemetry_line(snapshot)
    assert _TRITON not in sys.modules and _OPS not in sys.modules


def test_skip_or_missing_extension_does_not_query_cache(runtime):
    assert telemetry.collect_jetfire_runtime_telemetry(include_dx_cache=False)["dx_cache"] == {"available": False}
    runtime.ops._EXT_MODULE = None
    snapshot = telemetry.collect_jetfire_runtime_telemetry()
    assert snapshot["dx_cache"] == {"available": False}
    assert snapshot["dispatch"]["available"]
    runtime.stats.assert_not_called()


def test_sources_fail_independently(runtime):
    runtime.stats.side_effect = RuntimeError("native diagnostic")
    snapshot = telemetry.collect_jetfire_runtime_telemetry()
    assert snapshot["dx_cache"] == {"available": False}
    assert snapshot["dispatch"]["fallback_count"] == 2
    runtime.stats.side_effect = None
    runtime.dispatch.side_effect = RuntimeError("counter diagnostic")
    snapshot = telemetry.collect_jetfire_runtime_telemetry()
    assert snapshot["dispatch"] == {"available": False}
    assert snapshot["dx_cache"]["hits"] == 3
    assert "diagnostic" not in json.dumps(snapshot)


def test_line_uses_current_breaker_and_counts_only_fallbacks(runtime):
    key = (1, (7, 5))
    runtime.ops._FAILED_DEVICES[key] = ("do not serialize", 0.0)
    for _ in range(3):
        runtime.ops._BREAKER.record_failure(*key)
    snapshot = telemetry.collect_jetfire_runtime_telemetry()
    runtime.stats.assert_called_once_with()
    line = telemetry.format_jetfire_telemetry_line(snapshot)
    assert len(line.splitlines()) == 1
    for field in (
        "native_sm75_champion=1", "triton_int8=1", "aten_fallback=1", "reject=1",
        "fallback_count=2", "breaker=open", "dX", "hits=3", "misses=1", "bypasses=2",
        "evictions=1", "bytes_saved_mib=1.50", "hit_rate=75.0%",
    ):
        assert field in line
    runtime.ops.now = 31.0
    recovered = telemetry.collect_jetfire_runtime_telemetry()
    assert recovered["breaker_open"] is False
    assert recovered["dispatch"]["fallback_reasons"]["native_cooldown"] == 1


def test_delta_recomputes_rates_preserves_gauges_and_handles_resets(runtime):
    prev = telemetry.collect_jetfire_runtime_telemetry()
    raw = runtime.dispatch.return_value
    raw["tier_hits"]["triton_int8"] += 2
    raw["fallback_reasons"]["native_cooldown"] += 2
    raw["max_pad_waste_ratio"] = 7.5
    runtime.stats.return_value.update(hits=4, misses=4, bytes_saved_est=2 * _MIB, bytes_live=12)
    curr = telemetry.collect_jetfire_runtime_telemetry()
    delta = telemetry.compute_telemetry_delta(prev, curr)
    assert delta["dispatch"]["tier_hits"]["triton_int8"] == 2
    assert delta["dispatch"]["fallback_count"] == 2
    assert delta["dispatch"]["rejects"] == 0
    assert delta["dispatch"]["max_pad_waste_ratio"] == 7.5
    assert delta["dx_cache"]["hit_rate"] == 0.25
    assert delta["dx_cache"]["bytes_saved_mib"] == 0.5
    assert delta["dx_cache"]["bytes_live"] == 12
    assert curr["dx_cache"]["hits"] == 4 and prev["dx_cache"]["hits"] == 3
    assert telemetry.compute_telemetry_delta(None, curr) == curr
    assert telemetry.compute_telemetry_delta(curr, curr)["dx_cache"]["hit_rate"] == 0
    assert telemetry.compute_telemetry_delta(curr, prev) == prev
    runtime.stats.return_value.update(hits=2, misses=4, bytes_saved_est=_MIB)
    reset = telemetry.compute_telemetry_delta(prev, telemetry.collect_jetfire_runtime_telemetry())
    assert reset["dispatch"] == delta["dispatch"]
    assert reset["dx_cache"]["hit_rate"] == pytest.approx(2 / 6)
    assert reset["dx_cache"]["bytes_saved_mib"] == 1
    assert telemetry.compute_telemetry_delta(curr, {})["dx_cache"] == {"available": False}


def test_json_is_bounded_finite_and_does_not_coerce_objects():
    class TensorLike:
        def fail(self):
            pytest.fail("telemetry must not read a device scalar")

        __int__ = __float__ = __bool__ = __str__ = item = fail

    value = TensorLike()
    counts = {"bad\nkey": 1, "x" * 10000: 1, "tensor": value, "nan": float("nan")}
    counts.update({f"k{i}": i for i in range(10000)})
    clean = telemetry.sanitize_telemetry_for_json({
        "dispatch": {
            "tier_hits": counts, "fallback_reasons": counts, "max_pad_waste_ratio": float("inf"),
            "rejects": 10**10000,
        },
        "dx_cache": {"hits": 0, "misses": 0, "bytes_live": float("-inf"), "evictions": value},
        "breaker_open": value, "other": counts,
    })
    encoded = json.dumps(clean, allow_nan=False)
    assert json.loads(encoded) == clean
    assert len(encoded) < 2048 and "other" not in clean
    assert len(clean["dispatch"]["tier_hits"]) <= 16
    assert len(clean["dispatch"]["fallback_reasons"]) <= 16
    assert len(telemetry.format_jetfire_telemetry_line(clean).splitlines()) == 1


def test_report_shares_one_snapshot_and_ignores_private_emitters(runtime, caplog):
    metadata = {"ss_epoch": "1"}
    sink = SimpleNamespace(log=Mock(), _emit=Mock())
    with caplog.at_level(logging.INFO, logger=telemetry.__name__):
        telemetry.report_jetfire_telemetry(metadata, 42, sink)
    runtime.dispatch.assert_called_once_with()
    runtime.stats.assert_called_once_with()
    sink.log.assert_not_called()
    sink._emit.assert_not_called()
    assert metadata["ss_epoch"] == "1"
    snapshot = json.loads(metadata["ss_jetfire_telemetry"])
    assert snapshot["global_step"] == 42 and snapshot["dx_cache"]["hit_rate"] == 0.75
    assert caplog.messages == [telemetry.format_jetfire_telemetry_line(snapshot) + " step=42"]


def test_optional_emitter_failure_cannot_block_metadata_or_training(runtime, monkeypatch):
    metadata = {}
    sink = SimpleNamespace(emit=Mock(side_effect=RuntimeError("offline")))
    telemetry.report_jetfire_telemetry(metadata, 8, sink)
    payload = json.loads(metadata["ss_jetfire_telemetry"])
    sink.emit.assert_called_once_with("jetfire_telemetry", **payload)
    monkeypatch.setattr(telemetry, "collect_jetfire_runtime_telemetry", Mock(side_effect=RuntimeError))
    telemetry.report_jetfire_telemetry(metadata, 9, sink)
    assert json.loads(metadata["ss_jetfire_telemetry"]) == payload


def test_epoch_and_final_saver_use_shared_metadata_and_respect_opt_out(runtime, tmp_path):
    # Use the saver's standalone entry point so this test needs no training stack.
    saver_cls = runpy.run_path("library/training/checkpoints.py")["CheckpointSaver"]
    args = SimpleNamespace(
        output_dir=str(tmp_path), output_name="test", save_model_as="safetensors",
        save_every_n_epochs=1, save_state=False, no_metadata=False,
    )
    metadata, saved = {}, []
    saver = saver_cls(
        args=args, accelerator=SimpleNamespace(is_main_process=True, unwrap_model=lambda n: n, print=Mock()),
        metadata=metadata, minimum_metadata={}, save_dtype=None, get_sai_model_spec_fn=lambda _: {},
        current_epoch=None, current_step=None,
    )
    network = SimpleNamespace(save_weights=lambda path, dtype, fields: saved.append(fields.copy()))
    telemetry.report_jetfire_telemetry(metadata, 10)
    saver.maybe_save_epoch(network, 10, 0, 2)
    telemetry.report_jetfire_telemetry(metadata, 17)
    saver.save_final(network, 17, 2)
    assert [json.loads(fields["ss_jetfire_telemetry"])["global_step"] for fields in saved] == [10, 17]
    args.no_metadata = True
    saver.save_final(network, 17, 2)
    assert "ss_jetfire_telemetry" not in saved[-1]


def test_loop_hook_only_in_main_process_epoch_summary_before_save():
    path = Path(__file__).resolve().parents[1] / "library/training/loop.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    loop = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_training_loop")
    epoch = next(n for n in loop.body if isinstance(n, ast.For) and ast.unparse(n.target) == "epoch")
    calls = [
        n for n in ast.walk(tree) if isinstance(n, ast.Call)
        and ast.unparse(n.func).split(".")[-1] in {
            "report_jetfire_telemetry", "collect_jetfire_runtime_telemetry", "format_jetfire_telemetry_line",
        }
    ]
    (hook,) = calls
    assert ast.unparse(hook.func) == "report_jetfire_telemetry"
    guard = next(n for n in epoch.body if isinstance(n, ast.If) and hook in ast.walk(n))
    assert any(isinstance(n, ast.Expr) and n.value is hook for n in guard.body)
    condition = ast.unparse(guard.test)
    assert "accelerator.is_main_process and" in condition
    assert "w8a8_jetfire" in condition and "or qtip_jetfire_enabled(args)" in condition
    calls = {ast.unparse(n.func): n.lineno for n in ast.walk(epoch) if isinstance(n, ast.Call)}
    assert calls["_log_epoch_average"] < hook.lineno < calls["state.saver.maybe_save_epoch"]
