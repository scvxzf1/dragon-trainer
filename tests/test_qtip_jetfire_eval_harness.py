"""CPU-only CLI and numerical contracts for the QTIP/Jetfire decision tables."""

from __future__ import annotations

import itertools
import json
import math
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest
import torch

from library.quantization.jetfire_block_int8 import (
    block_int8_matmul,
    quantize_block_int8_2d,
)
from library.quantization.qtip_trellis import (
    QtipConfig,
    dequantize_qtip_trellis,
    estimate_qtip_bytes,
    quantize_qtip_trellis,
)
from scripts.quantization import bench_qtip_jetfire_static as bench

FORMATS = ("e8m0", "fp32", "e8m0_k128")
DISTRIBUTIONS = ("normal", "student_t4", "outlier")


@pytest.fixture(autouse=True)
def _hide_devices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


def _json(capsys, *args):
    assert bench.main([*args, "--json-out", "-"]) == 0
    report = json.loads(capsys.readouterr().out)
    json.dumps(report, allow_nan=False)
    assert report["device"] == "cpu"
    return report


def _check_metrics(metrics):
    assert set(metrics) == {"rel_l2", "cos", "max_abs"}
    assert 0 <= metrics["rel_l2"] < 1
    assert 0 < metrics["cos"] <= 1
    assert metrics["max_abs"] >= 0


def test_error_grid(capsys):
    report = _json(capsys, "--mode", "error", "--rows", "256", "--cols", "512", "--batch", "64")
    assert report["shape"] == [64, 256, 512]
    assert report["outlier_channels"] == 3
    grid = {(r["distribution"], r["bits"], r["scale_format"]): r for r in report["rows"]}
    assert len(report["rows"]) == len(grid) == 27
    assert set(grid) == set(itertools.product(DISTRIBUTIONS, (2, 3, 4), FORMATS))
    for (dist, bits, fmt), r in grid.items():
        for name in (
            "bf16_ref",
            "bf16_to_int8",
            "qtip_to_bf16",
            "qtip_to_int8",
            "rotated_bf16_to_int8",
            "unrotated_qtip_to_int8",
        ):
            arm = r[name]
            assert 0 <= arm["weight_rel_l2"] < 1
            assert 0 <= arm["weight_only_rel_l2"] < 1
            _check_metrics(arm["forward"])
            assert set(arm["dx"]) == {"fp32", "int8_fp32", "int8_e8m0"}
            for dx in arm["dx"].values():
                _check_metrics(dx)
        ref = r["bf16_ref"]
        assert ref["weight_rel_l2"] == ref["forward"]["rel_l2"] == ref["dx"]["fp32"]["rel_l2"] == 0
        assert 0 < ref["dx"]["int8_fp32"]["rel_l2"] < ref["dx"]["int8_e8m0"]["rel_l2"]
        base, double = r["qtip_to_bf16"], r["qtip_to_int8"]
        assert r["delta_rel_l2"] == double["forward"]["rel_l2"] - base["forward"]["rel_l2"]
        assert r["delta_weight_only_rel_l2"] == double["weight_only_rel_l2"] - base["weight_only_rel_l2"]
        if bits > 2:
            prev = grid[dist, bits - 1, fmt]
            for arm in ("qtip_to_bf16", "qtip_to_int8"):
                assert r[arm]["weight_rel_l2"] < prev[arm]["weight_rel_l2"]
                assert r[arm]["forward"]["rel_l2"] < prev[arm]["forward"]["rel_l2"]
                for dy, dx in r[arm]["dx"].items():
                    assert dx["rel_l2"] < prev[arm]["dx"][dy]["rel_l2"]
        if fmt == "fp32":
            e8 = grid[dist, bits, "e8m0"]
            assert r["requant_rel_l2"] < e8["requant_rel_l2"]
            assert r["bf16_to_int8"]["forward"]["rel_l2"] < e8["bf16_to_int8"]["forward"]["rel_l2"]
            # Finite-sample cross terms with the trellis residual can reverse close Y errors.
            assert double["forward"]["rel_l2"] <= e8["qtip_to_int8"]["forward"]["rel_l2"] + 0.0003
        if dist == "outlier":
            assert r["requant_rel_l2"] < 0.6 * r["unrotated_requant_rel_l2"]
            assert double["forward"]["rel_l2"] < r["unrotated_qtip_to_int8"]["forward"]["rel_l2"]


@pytest.fixture
def small_cpu_pool():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        yield
    finally:
        torch.set_num_threads(threads)


def test_packed_rotation_and_int8_dx_match_independent_references(small_cpu_pool):
    generator = torch.Generator(device="cpu").manual_seed(7)
    w = torch.randn(32, 128, generator=generator).bfloat16().float()
    x = torch.randn(17, 128, generator=generator).bfloat16().float()
    dy = torch.randn(17, 32, generator=generator)
    cfg = bench._config(3)
    packed = quantize_qtip_trellis(w, cfg)
    decoded = bench._rotated_weight(packed)
    restored = bench._rotate(decoded, cfg, inverse=True)
    torch.testing.assert_close(restored, dequantize_qtip_trellis(packed), atol=2e-6, rtol=1e-5)
    x_rot = bench._rotate(x, cfg).bfloat16()
    w8 = quantize_block_int8_2d(decoded, scale_format="e8m0_k128")
    x8 = quantize_block_int8_2d(x_rot, scale_format="e8m0_k128")
    dy8 = quantize_block_int8_2d(dy, scale_format="fp32")
    y = block_int8_matmul(x8, w8, transpose_right=True)
    dx = bench._rotate(block_int8_matmul(dy8, w8), cfg, inverse=True)
    dys = {"fp32": dy, "int8_fp32": bench._int8(dy, "fp32")}
    result = next(
        r for r in bench._error_rows("normal", w, x, dys) if r["bits"] == 3 and r["scale_format"] == "e8m0_k128"
    )["qtip_to_int8"]
    assert result["forward"]["rel_l2"] == pytest.approx(bench._rel(y, x @ w.T), abs=2e-6)
    assert result["dx"]["int8_fp32"]["rel_l2"] == pytest.approx(bench._rel(dx, dy @ w), abs=2e-6)


# Published 4b payloads in qtip_1mad_multi_family_ga102_20261213.md. Krea-2
# uses the 3b/4b file size difference in qtip_1mad_triton_m22_ga102_20261212.md.
FAMILIES = {
    # layers, projection count, kept count, original quantized BF16 bytes, 4b file bytes
    "moss_image": (42, 252, 51, 8_550_088_704, 4_019_352_096),
    "z_image": (30, 240, 40, 9_737_994_240, 5_310_765_488),
    "krea2_raw": (28, 224, 69, 16 * (9_958_006_704 - 8_594_333_616), 9_958_006_704),
    "qwen_image_2_1": (32, 224, 42, 12_549_357_568, 5_210_492_768),
}

# Exact packed segments from the multi-family report, excluding retained BF16 and file headers.
PACKED_4B = {
    "moss_image": 2_404_712_448,
    "z_image": 2_738_810_880,
    "qwen_image_2_1": 3_529_506_816,
}


def test_memory_whole_dit_and_single_linear(capsys):
    report = _json(capsys, "--mode", "memory")
    assert report["mode"] == "memory"
    assert report["M"] == 4096 and report["keep_bf16_ratio"] == 0.103
    assert {f["name"] for f in report["families"]} == set(FAMILIES)
    assert len(report["rows"]) == 24
    for family in report["families"]:
        name = family["name"]
        depth, count, kept, quantized, file_bytes = FAMILIES[name]
        assert family["layers"] == depth
        groups = family["projections"]
        assert sum(p["per_block"] for p in groups) * depth == count
        assert sum(p["kept"] for p in groups) == kept
        assert (
            sum(math.prod(p["shape"]) * (p["per_block"] * depth - p["kept"]) * 2 for p in groups) == quantized
        )
        rows = {(r["scheme"], r["bits"]): r for r in report["rows"] if r["family"] == name}
        bf = rows["bf16", None]
        jet = rows["jetfire_w8a8", None]
        q3, q4 = (rows["qtip_to_bf16", b]["static_bytes"] for b in (3, 4))
        assert q3 < q4 < jet["static_bytes"] < bf["static_bytes"]
        assert 0 < file_bytes - q4 < 150_000  # safetensors header and manifest excluded
        assert q4 - q3 == quantized // 16
        assert q4 == bf["static_bytes"] - quantized + quantized * 9 // 32
        for bits, total in ((3, q3), (4, q4)):
            config = QtipConfig(bits=bits, L=8 if bits == 3 else 10)
            packed = sum(
                estimate_qtip_bytes(tuple(p["shape"]), config)["total_bytes"]
                * (depth * p["per_block"] - p["kept"])
                for p in groups
            )
            assert total == bf["static_bytes"] - quantized + packed
            if bits == 4 and name in PACKED_4B:
                assert packed == PACKED_4B[name]
        for (scheme, bits), row in rows.items():
            for key in (
                "static_bytes",
                "transient_weight_bytes",
                "transient_activation_bytes",
                "static_plus_buffers_bytes",
            ):
                assert type(row[key]) is int and row[key] > 0
            assert row["saved_bytes"] == bf["static_bytes"] - row["static_bytes"]
            assert row["static_plus_buffers_bytes"] == row["static_bytes"] + max(
                b["extra_bytes"] for b in row["buffers"]
            )
            if bits:
                assert 0.10 < row["aqlora_kept_bytes"] / row["candidate_bf16_bytes"] <= 0.103
                assert row["static_bytes"] == rows["qtip_to_bf16", bits]["static_bytes"]
            if scheme in ("jetfire_w8a8", "qtip_to_int8"):
                for key in ("transient_weight_bytes", "transient_activation_bytes"):
                    assert row[key] / bf[key] == pytest.approx(1025 / 2048)
        if name == "moss_image":
            # Fused up_gate has the largest W. The largest input X belongs to down.
            q = rows["qtip_to_bf16", 4]
            assert q["static_plus_buffers_bytes"] - q4 == (16384 + 4096) * 3072 * 2


@pytest.mark.parametrize("flag", ["--rows", "--cols", "--batch"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_nonpositive_dimensions(capsys, flag, value):
    with pytest.raises(SystemExit) as exc:
        bench.main(["--mode", "error", flag, value])
    assert exc.value.code == 2
    assert f"{flag}: expected a positive integer" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("mode", "flag", "value", "multiple"),
    [
        ("error", "--rows", "63", 32),
        ("error", "--cols", "64", 128),
        ("error", "--batch", "17", 32),
        ("memory", "--batch", "4095", 32),
        ("cuda-roofline", "--cols", "96", 64),
    ],
)
def test_partial_tiles_rejected_before_device_probe(capsys, mode, flag, value, multiple):
    device = ["--device", "cuda"] if mode == "cuda-roofline" else []
    with pytest.raises(SystemExit) as exc:
        bench.main(["--mode", mode, flag, value, *device])
    assert exc.value.code == 2
    assert f"{flag} must be divisible by {multiple}" in capsys.readouterr().err


@pytest.mark.skipif(
    find_spec("library.quantization.qtip_jetfire") is not None, reason="optional hook installed"
)
def test_missing_hybrid_hook_is_explicit(capsys):
    # Resolve the real fallback without launching it or importing CUDA kernels.
    op, backend = bench._hybrid_op(None, None, "e8m0", None)
    assert callable(op)
    assert backend == "fallback_staged_fp32"
    assert f"backend={backend}" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        ([], "requires explicit --device cuda"),
        (["--device", "cuda"], "CUDA unavailable"),
    ],
)
def test_cuda_roofline_fail_closed(flags, message):
    script = Path(bench.__file__)
    result = subprocess.run(
        [sys.executable, "-B", str(script), "--mode", "cuda-roofline", *flags],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert result.returncode == 2
    assert message in result.stderr
    assert not result.stdout
