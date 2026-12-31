"""Driver-free checks of the GA102 LoRA launch lists and promotion evidence."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from bench import jetfire_sm86_tail_bench as bench
from scripts.quantization import audit_sm86_tail as audit

CASES = (
    ((4712, 4096, 12288), 1148, 36, 72),
    ((4544, 4096, 12288), 1148, 4, 8),
    ((1152, 1536, 6144), 108, 0, 0),
    ((1216, 1536, 6144), 120, 0, 0),
    ((576, 6144, 16384), 240, 0, 0),
    ((608, 6144, 16384), 240, 0, 0),
    ((512, 1024, 4096), 32, 0, 0),
    ((4032, 8192, 2048), 2048, 0, 0),
)


def assert_coverage(shape, launches):
    """Count writes to every logical row x 64 columns, including clipped warps."""
    m, n, _ = shape
    mp = (m + 31) // 32 * 32
    gm, gn = (mp + 127) // 128, n // 128
    hits = bytearray(m * (n // 64))
    for symbol, count in launches:
        assert symbol in (audit.LIVE_LORA, audit.LIVE_BIAS, audit.TAIL)
        half = symbol == audit.TAIL
        assert count > 0 and (not half or count % 2 == 0)
        for bid in range(count):
            # Each BN64 CTA reconstructs its parent from its own gridDim.x.
            pid = gm * gn - count // 2 + bid // 2 if half else bid
            assert 0 <= pid < gm * gn
            group, inner = divmod(pid, 12 * gn)
            column, row = divmod(inner, min(12, gm - 12 * group))
            if group % 2:
                column = gn - 1 - column
            stripe = 2 * column + (bid % 2 if half else 0)
            start = min((12 * group + row) * 128, mp - 128)
            skip = (-start) & 127
            assert skip % 32 == 0
            for r in range(start + skip, min(start + 128, m)):
                index = r * (n // 64) + stripe
                hits[index] += 1
                if not half:
                    hits[index + 1] += 1
    assert 100.0 * (len(hits) - hits.count(0)) / len(hits) == 100.0
    assert len(hits) - hits.count(0) - hits.count(1) == 0


@pytest.mark.parametrize("shape,full,tail,bn64", CASES)
@pytest.mark.parametrize(
    "control,suffix", [(audit.LIVE_LORA, ""), (audit.LIVE_BIAS, "+bias")]
)
def test_launch_coverage(shape, full, tail, bn64, control, suffix):
    entry = bench.plan(shape)
    total = full + tail
    assert entry["tail_split"] == {
        "total_ctas": total,
        "full_ctas": full,
        "tail_ctas": tail,
        "bn64_ctas": bn64,
    }
    arms = entry["launches"]
    split, grid = bench.SPLIT + suffix, bench.FULL_GRID + suffix
    assert arms[control] == ((control, total),)
    assert arms[grid] == ((audit.TAIL, 2 * total),)
    assert (control, grid) in entry["pairs"]
    assert_coverage(shape, arms[grid])
    if tail:
        assert (control, split) in entry["pairs"]
        assert arms[split] == ((control, full), (audit.TAIL, bn64))
        assert_coverage(shape, arms[split])
    else:
        assert split not in arms
        assert_coverage(shape, arms[control])
    if shape in bench.KREA_GQA:
        forced = bench.FORCED + suffix
        assert (control, forced) in entry["validation_only"]
        assert (control, forced) not in entry["pairs"]
        assert arms[forced] == ((control, total - 3), (audit.TAIL, 6))
        assert_coverage(shape, arms[forced])


@pytest.mark.parametrize(
    "total,k,expected",
    [
        (41, 4096, 0),
        (164, 4096, 0),
        (165, 4096, 1),
        (205, 4096, 41),
        (206, 4096, 0),
        (205, 4032, 0),
    ],
)
def test_quarter_wave_boundaries(total, k, expected):
    assert bench.split_plan((128, total * 128, k))["tail_ctas"] == expected


def test_dry_run_report(capsys):
    assert bench.main(["--dry-run", "--promotion-report"]) == 0
    output = capsys.readouterr()
    assert "full_ctas tail_ctas bn64_ctas" in " ".join(output.err.split())
    assert "4712x4096x12288 1148 36 72 2368" in " ".join(output.err.split())
    report = json.loads(output.out)
    assert report["status"] == "plan_only"
    assert report["preflight"]["require_idle"] is True
    assert not report["timings"]
    planned = {tuple(p["shape"]): p for p in report["plan"]}
    assert all(shape in planned for shape, *_ in CASES)
    assert planned[audit.QWEN[0]]["launches"][bench.SPLIT] == [
        [audit.LIVE_LORA, 1148],
        [audit.TAIL, 72],
    ]
    decisions = report["promotion_report"]["shapes"]
    assert len(decisions) == len(planned)
    assert all(d["promote"] is False for d in decisions)


def test_bound_split_submits_both_grids_per_invocation():
    """Record the driver arguments on CPU, without loading a driver or executing kernels."""
    shape = audit.QWEN[0]
    launches = bench.plan(shape)["launches"][bench.SPLIT]
    calls = []

    def record(symbol, grid, y, z, threads, by, bz, smem, stream, argv, extra):
        calls.append((symbol, grid, threads, smem, stream.value, argv))
        return 0

    operand = SimpleNamespace(size=lambda dim: (4736, 32)[dim], data_ptr=lambda: 16)
    invoke = bench.bind(
        SimpleNamespace(cuLaunchKernel=record),
        {name: name for name, _ in launches},
        shape,
        launches,
        [operand] * 6,
        None,
        operand,
        123,
    )
    for _ in range(2):
        assert invoke() is operand
    assert [c[:-1] for c in calls] == [
        (audit.LIVE_LORA, 1148, 256, 49152, 123),
        (audit.TAIL, 72, 256, 36864, 123),
    ] * 2
    assert all(c[-1] is calls[0][-1] for c in calls)


def test_explicit_modes_and_idle_cli():
    qwen = audit.QWEN[0]
    split = bench.plan(qwen, "split")["launches"]
    grid = bench.plan(qwen, "full-grid")["launches"]
    assert bench.SPLIT in split and bench.FULL_GRID not in split
    assert bench.FULL_GRID in grid and bench.SPLIT not in grid
    shared = ["--dry-run", "--allow-process-pid", str(os.getpid() + 1)]
    with pytest.raises(SystemExit) as exc:
        bench.arguments(shared + ["--require-idle"])
    assert exc.value.code == 2
    assert bench.arguments(shared + ["--no-require-idle"]).require_idle is False


@pytest.fixture
def measured():
    """Two synthetic Qwen pairs exactly at the inclusive decision thresholds."""
    control, test = audit.LIVE_LORA, bench.SPLIT
    report = {
        "dry_run": False,
        "status": "ok",
        "preflight": {
            "require_idle": True,
            "requested_pids": [],
            "allowed_processes": [],
            "samples": [{"util_pct": 0}, {"util_pct": 5}],
        },
        "process_checks": [{"processes": []}, {"processes": []}],
        "plan": [],
        "timings": [],
    }
    for shape, speedup in zip(audit.QWEN, (1.03, 0.98), strict=True):
        report["plan"].append({"shape": shape, "pairs": [(control, test)]})
        item = {
            "control": control,
            "exact": True,
            "paired_speedup": speedup,
            control: {"iqr_over_median": 0.05},
            test: {"iqr_over_median": 0.05},
        }
        report["timings"].append({"shape": shape, "pairs": {test: item}})
    return report


def test_promotion_at_boundaries_and_other_shape_regression(measured):
    first, other = bench.promotion_report(measured)["shapes"]
    assert first["promote"] is True and first["promoted_arms"] == [bench.SPLIT]
    assert other["promote"] is False
    measured["timings"][1]["pairs"][bench.SPLIT]["paired_speedup"] = 0.9799
    first, other = bench.promotion_report(measured)["shapes"]
    assert first["promote"] is False and other["promote"] is False
    decision = first["pairs"][bench.SPLIT]
    assert "other_shape_regression" in decision["reasons"]
    assert decision["regressed_shapes"] == [audit.QWEN[1]]


def test_full_grid_does_not_qualify_or_veto_split(measured):
    for entry, timing in zip(measured["plan"], measured["timings"], strict=True):
        entry["pairs"].append((audit.LIVE_LORA, bench.FULL_GRID))
        timing["pairs"][bench.FULL_GRID] = {
            **timing["pairs"][bench.SPLIT],
            bench.FULL_GRID: {"iqr_over_median": 0.01},
            "paired_speedup": 0.90,
        }
    first, _ = bench.promotion_report(measured)["shapes"]
    assert first["promoted_arms"] == [bench.SPLIT]
    measured["timings"][0]["pairs"][bench.SPLIT]["paired_speedup"] = 1.0299
    assert not bench.promotion_report(measured)["shapes"][0]["promote"]


@pytest.mark.parametrize("arm", [audit.LIVE_LORA, bench.SPLIT])
def test_high_iqr_blocks_promotion_on_either_arm(measured, arm):
    measured["timings"][0]["pairs"][bench.SPLIT][arm]["iqr_over_median"] = 0.0501
    decision = bench.promotion_report(measured)["shapes"][0]["pairs"][bench.SPLIT]
    assert decision["promote"] is False
    assert "iqr_unverified_or_high" in decision["reasons"]


@pytest.mark.parametrize("issue", ["inexact", "missing_peer", "failed", "missing_iqr"])
def test_incomplete_evidence_never_promotes(measured, issue):
    pair = measured["timings"][0]["pairs"][bench.SPLIT]
    if issue == "inexact":
        pair["exact"] = False
    elif issue == "missing_peer":
        measured["timings"].pop()
    elif issue == "failed":
        measured["status"] = "failed"
    else:
        del pair[bench.SPLIT]["iqr_over_median"]
    assert not any(row["promote"] for row in bench.promotion_report(measured)["shapes"])


@pytest.mark.parametrize(
    "issue", ["allowed", "unexpected", "busy", "no_samples", "no_checks", "opt_out"]
)
def test_shared_or_unverified_gpu_never_promotes(measured, issue):
    pre = measured["preflight"]
    client = {"pid": 123, "process_name": "blender"}
    if issue == "allowed":
        pre.update(requested_pids=[123], allowed_processes=[client])
    elif issue == "unexpected":
        measured["process_checks"][-1]["processes"].append(client)
    elif issue == "busy":
        pre["samples"][0]["util_pct"] = 6
    elif issue == "no_samples":
        pre["samples"].clear()
    elif issue == "no_checks":
        measured["process_checks"].clear()
    else:
        pre["require_idle"] = False
    report = bench.promotion_report(measured)
    assert report["exclusive_idle"] is False
    assert all(row["promote"] is False for row in report["shapes"])
