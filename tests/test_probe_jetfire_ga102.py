from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "scripts/quantization/probe_jetfire_ga102.py"
MODES = {"forward_int8_backward_bf16", "bidirectional_int8"}
SCALES = {"fp16", "e8m0", "fp32"}
CASES = {"normal", "dy_1e-09", "dy_1e-08", "dy_1e-07", "outlier_100x", "dy_outlier_100x"}
ARMS = {"bf16_linear", "jetfire_fwd_int8_bwd_bf16", "jetfire_bidirectional_int8"}


def test_probe_runs_all_experiments_on_cpu(tmp_path):
    result = subprocess.run(
        [
            sys.executable, str(PROBE), "--device", "cpu", "--synthetic", "--run-dir", str(tmp_path),
            "--numeric-tokens", "48", "--numeric-dim", "64",
            "--mem-layers", "3", "--mem-tokens", "48", "--mem-dim", "40",
            "--mm-shape", "40", "48", "64", "--mm-shape", "64", "64", "128", "--ref-max-dim", "64",
            "--warmup", "1", "--iters", "2",
        ],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / "jetfire_ga102_probe.json").read_text(encoding="utf-8"))
    markdown = (tmp_path / "jetfire_ga102_probe.md").read_text(encoding="utf-8")
    assert "Linear accuracy and LoRA" in markdown
    assert "Forward residency and full-step peak" in markdown
    assert "GEMM latency" in markdown
    assert report["device"] == "cpu"
    assert report["seed"] == 20261210

    _assert_numeric(report["experiment_a"])
    _assert_memory(report["experiment_b"])
    _assert_timings(report["experiment_c"])


def _assert_numeric(numeric):
    assert numeric["source"]["kind"] == "synthetic"
    assert numeric["activation_dtype"] == numeric["dy_dtype"] == "bfloat16"
    assert set(numeric["layers"]) == {"blocks.0.attn.wq.weight", "blocks.0.mlp.gate.weight"}
    for layer in numeric["layers"].values():
        assert layer["weight_shape"] == [64, 64]
        rows = layer["rows"]
        assert len(rows) == len(CASES) * len(MODES) * len(SCALES)
        assert {(row["case"], row["mode"], row["scale_format"]) for row in rows} == {
            (case, mode, scale) for case in CASES for mode in MODES for scale in SCALES
        }
        for row in rows:
            _assert_linear_row(row)
    lora = numeric["lora"]
    assert (lora["rank"], lora["steps"]) == (16, 5)
    assert set(lora["arms"]) == ARMS
    for row in lora["arms"].values():
        assert row["base_unchanged"] and row["lora_updated"] and row["all_finite"]
        assert row["monotonic_loss"] and row["loss_decreased"]
        assert all(row[key] > 0 for key in ("down_delta_l2", "up_delta_l2", "effective_update_l2"))
        losses = row["losses"]
        assert len(losses) == 6 and all(map(math.isfinite, losses))
        assert all(after < before for before, after in zip(losses[:-1], losses[1:], strict=True))


def _assert_linear_row(row):
    assert row["all_finite"]
    tiny = row["case"].startswith("dy_1e-")
    if tiny:
        assert row["dy_absmax"] == pytest.approx(float(row["case"][3:]), rel=0.01, abs=0)
    fp16_underflow = tiny and row["mode"] == "bidirectional_int8" and row["scale_format"] == "fp16"
    for name in ("y", "dx", "dw"):
        metric = row[name]
        assert metric["all_finite"] and math.isfinite(metric["rel_l2"])
        if fp16_underflow and name in ("dx", "dw"):
            assert metric["cos"] is None
            assert metric["rel_l2"] == pytest.approx(1.0)
            continue
        assert math.isfinite(metric["cos"])
        assert -1 <= metric["cos"] <= 1
        if tiny:
            assert metric["rel_l2"] < 0.05


def _assert_memory(memory):
    assert memory["layers"] == 3
    assert memory["activation_shape"] == [48, 40]
    assert memory["weight_shape"] == [40, 40]
    assert memory["warmup_steps_per_arm"] == 0
    assert memory["gradient_checkpointing"] is False and memory["weight_gradients"] is True
    assert set(memory["arms"]) == ARMS
    for name, row in memory["arms"].items():
        assert row["status"] == "skipped_not_cuda"
        assert row["all_finite"]
        assert all(row[key] is None for key in (
            "baseline_allocated_mib", "forward_allocated_mib", "saved_delta_mib", "peak_allocated_mib",
            "peak_delta_mib", "saved_delta_minus_theory_mib",
        ))
        dense_bytes = 48 * 40 * 2
        packed_bytes = 4 * (32 * 32 + 1)
        saved_bytes = 3 * dense_bytes if name == "bf16_linear" else 3 * packed_bytes
        extra_weight_bytes = 0 if name == "bf16_linear" else 3 * packed_bytes
        output_bytes = 0 if name == "bf16_linear" else dense_bytes
        assert row["theory_saved_activation_bytes"] == saved_bytes
        assert row["theory_extra_saved_weight_bytes"] == extra_weight_bytes
        assert row["theory_saved_delta_mib"] == (saved_bytes + extra_weight_bytes + output_bytes) / 1024**2


def _assert_timings(timing):
    assert timing["timer"] == "perf_counter"
    assert timing["includes_quantization"] is False
    assert (timing["warmup"], timing["iters"]) == (1, 2)
    full, scaled = timing["shapes"]
    assert full["shape_mkn"] == full["reference_shape_mkn"] == [40, 48, 64]
    assert scaled["shape_mkn"] == [64, 64, 128]
    assert scaled["reference_shape_mkn"] == [32, 32, 64]
    for row in (full, scaled):
        assert row["native_int8_mm"]["status"] == "skipped_not_cuda"
        for key in ("bf16_mm", "reference_bf16_mm", "jetfire_block_int8_ref_mm"):
            measurements = row[key]
            assert measurements["status"] == "measured"
            assert len(measurements["samples_ms"]) == 2
            assert all(math.isfinite(value) and value > 0 for value in measurements["samples_ms"])
            assert all(math.isfinite(measurements[key]) and measurements[key] > 0 for key in ("mean_ms", "median_ms"))
        reference = row["jetfire_block_int8_ref_mm"]
        assert reference["ratio_vs_bf16"] == pytest.approx(reference["median_ms"] / row["reference_bf16_mm"]["median_ms"])
