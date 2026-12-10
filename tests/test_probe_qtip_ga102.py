from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from library.quantization import QtipConfig
from scripts.quantization import probe_qtip_ga102 as probe
from scripts.quantization.compare_qtip_rd import codec_arms

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "quantization"
CODECS = {f"qtip_{bits}b_{mode}" for bits in (2, 3, 4) for mode in ("1mad", "3inst")} | {"higgs_2d4b", "nf4"}


def _run(script: str, *options) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPTS / script), "--device", "cpu", *map(str, options)],
                          cwd=ROOT, capture_output=True, text=True, timeout=25)


def _check_rd(results: list[dict]) -> None:
    assert {result["codec"] for result in results} == CODECS
    for result in results:
        for metric in ("mse", "rel_l2", "sqnr_db", "effective_bpw", "encode_ms", "decode_ms"):
            assert math.isfinite(result[metric])
        assert result["effective_bpw"] > 0 and result["total_bytes"] > 0


def test_cpu_probe_writes_all_three_experiments(tmp_path):
    completed = _run("probe_qtip_ga102.py", "--synthetic", "--rows", "12", "--cols", "64",
                     "--bench-dim", "24", "--warmup", "1", "--iters", "2", "--output-dir", tmp_path)
    assert completed.returncode == 0, completed.stderr
    report = json.loads((tmp_path / "results.json").read_text())
    assert report["schema_version"] == 1
    assert report["source"] == "synthetic"
    assert report["environment"]["device"] == "cpu" and report["environment"]["gpu"] is None
    assert len(report["exp_a"]) == 4 and len(report["exp_b"]) == 2
    for layer in report["exp_a"]:
        assert layer["shape"] == [12, 64]
        _check_rd(layer["results"])
    for layer in report["exp_b"]:
        assert {result["codec"] for result in layer["results"]} == CODECS | {"bf16"}
        assert math.isclose(layer["results"][0]["grad_cos"], 1, abs_tol=1e-6)
        for result in layer["results"]:
            assert len(result["loss"]) == 5 and all(math.isfinite(loss) for loss in result["loss"])
            assert abs(result["grad_cos"]) <= 1.000001 and result["grad_norm_step0"] > 0
            assert result["gradient_finite"] and result["base_bitwise_unchanged"]
            assert result["base_bytes_before"] == result["base_bytes_after"]
    case, = report["exp_c"]["cases"]
    assert case["shape"] == [24, 24]
    assert case["bf16"]["peak_allocated_bytes"] is None
    assert len(case["results"]) == 6
    for result in case["results"]:
        for metric in ("dequantize", "forward"):
            assert result[metric]["latency_ms"] > 0 and len(result[metric]["samples_ms"]) == 2
            assert result[metric]["peak_allocated_bytes"] is None
    summary = (tmp_path / "summary.md").read_text()
    assert all(f"## Exp {letter}" in summary for letter in "ABC")
    assert "Step 0 grad cosine" in summary and "Forward / BF16" in summary


def test_cpu_compare_gaussian_writes_rd_json(tmp_path):
    output = tmp_path / "rd.json"
    completed = _run("compare_qtip_rd.py", "--rows", "12", "--cols", "64", "--output-json", output)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text())
    assert report["schema_version"] == 1 and report["source"] == "synthetic"
    assert report["shape"] == [12, 64] and report["device"] == "cpu"
    _check_rd(report["results"])
    assert "SQNR (dB)" in completed.stdout


def test_cpu_compare_reads_checkpoint_slice_through_projection_alias(tmp_path):
    checkpoint = tmp_path / "weights.safetensors"
    key = "model.diffusion_model.blocks.0.attn.wq.weight"
    weight = torch.linspace(-0.2, 0.3, 20 * 80).reshape(20, 80).bfloat16()
    save_file({key: weight}, checkpoint)
    output = tmp_path / "rd.json"
    completed = _run("compare_qtip_rd.py", "--checkpoint", checkpoint, "--layer", "blocks.0.attn.q_proj",
                     "--rows", "12", "--cols", "64", "--output-json", output)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text())
    assert report["layer"] == key
    assert report["shape"] == [12, 64] and report["source_shape"] == [20, 80] and report["source_dtype"] == "BF16"
    _check_rd(report["results"])


def test_cpu_probe_reports_missing_requested_checkpoint_layer(tmp_path):
    checkpoint = tmp_path / "weights.safetensors"
    save_file({"blocks.0.attn.wq.weight": torch.zeros(16, 16)}, checkpoint)
    output = tmp_path / "probe"
    completed = _run("probe_qtip_ga102.py", "--checkpoint", checkpoint, "--output-dir", output)
    assert completed.returncode == 2
    assert "blocks.0.attn.wo" in completed.stderr and "missing from checkpoint" in completed.stderr
    assert not output.exists()


def test_lora_probe_detects_replaced_base_buffer(monkeypatch):
    def replace_buffer(base, *_):
        base.scales = torch.zeros_like(base.scales)
        return {}, torch.ones(2)

    monkeypatch.setattr(probe, "_train_lora", replace_buffer)
    arms = codec_arms(QtipConfig(hadamard_block_size=8, seq_len=4), 8)
    with pytest.raises(ValueError, match="changed its frozen payload"):
        probe._lora_arm(arms[0], torch.ones(2, 8), (), torch.ones(2))
