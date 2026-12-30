"""CPU-only T10 burst plans, thermal boundaries and crash-safe output."""

import ctypes as ct
import io
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench import jetfire_sm75_t10_accept as bench


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected hardware preflight or external command")

    monkeypatch.setattr(bench, "preflight", forbidden)
    monkeypatch.setattr(bench, "run_tool", forbidden)


def test_default_dry_run(capsys, tmp_path):
    out = tmp_path / "no-output"
    assert bench.main(["--dry-run", "--output-dir", str(out)]) == 0
    plan = capsys.readouterr().out
    assert not out.exists()
    assert "candidate-set=w3" in plan and "K32=-96 single-K=0" in plan
    assert "30 warmups | 20 windows >= 500 ms/arm" in plan
    assert "7 shapes x 9 arms x 20 windows = 1260 samples" in plan
    assert plan.count("arms=P,L,U,F,B0,A,B,C,D") == 7
    assert "jf_sm75_candidate_e" not in plan


def test_wave4_plan_with_optional_kernels(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(bench, "CSRC", tmp_path)
    monkeypatch.delitem(bench.LAUNCHES, "jf_sm75_candidate_f", raising=False)
    assert bench.main(["--dry-run", "--candidate-set", "w4"]) == 0
    plan = capsys.readouterr().out
    assert "candidate-set=w4" in plan and "arms=F,P,P_nobias,C,E,F_s3,G,H,I,J,K,M,N,O" in plan
    assert "7 shapes x 14 arms x 20 windows = 1960 samples" in plan
    assert "F=native cuBLAS FP16" in plan
    assert "P=jf_sm75_e8_e8_fp16 BN=128 BK=64 threads=256 smem=32768 FP16 BIAS=true" in plan
    assert "P_nobias=jf_sm75_e8_fp16 BN=128 BK=64 threads=256 smem=32768 FP16 BIAS=false" in plan
    assert "F_s3=jf_sm75_candidate_f (pending" in plan
    for arm in "EGHIJKMNO":
        row = next(line for line in plan.splitlines() if line.startswith(f"{arm}="))
        assert row.startswith(f"{arm}=jf_sm75_candidate_{arm.lower()} ")
        assert " FP16 BIAS=false" in row
        assert (" LoRA" in row) == (arm in ("I", "N"))
        if arm in "JKMNO":
            assert f"magic-bias={50 if arm in 'JM' else 100}%" in row
    assert set(bench.LORA) == {"L", "U", "I", "N"}
    assert not set(bench.W4_KERNELS).intersection(bench.BF16)
    with pytest.raises(SystemExit) as exc:
        bench.parse_args(["--candidate-set", "w4", "--arms", "F_s3,N"])
    assert exc.value.code == 2
    assert "missing Wave 4 kernels: jf_sm75_candidate_f, jf_sm75_candidate_n" in capsys.readouterr().err
    # Existing baselines still work without the optional champion header entries.
    args = bench.parse_args(["--candidate-set", "w4", "--arms", "F,P,P_nobias,C,B0"])
    assert args.kernels == {
        "P": "jf_sm75_e8_e8_fp16",
        "P_nobias": "jf_sm75_e8_fp16",
        "C": "jf_sm75_candidate_c",
        "B0": "jf_sm75_e8_bf16",
    }


def test_champion_header_before_audit_update(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "CSRC", tmp_path)
    header = tmp_path / "jetfire_sm75_gemm.cuh"
    header.write_text("\n".join(f"JF_SM75_WAVE4(jf_sm75_candidate_{letter}, ...)" for letter in "efghijkmno"))
    for name in bench.W4_KERNELS.values():
        monkeypatch.delitem(bench.LAUNCHES, name, raising=False)
    args = bench.parse_args(["--candidate-set", "w4"])
    assert "F" not in args.kernels and args.kernels["F_s3"] == "jf_sm75_candidate_f"
    expected_smem = {"P_nobias": 32768, "F_s3": 24576, "O": 24576}
    for arm, name in bench.W4_KERNELS.items():
        spec = bench.launch_spec(name)
        assert (spec.bn, spec.bk, spec.threads) == (128, 64 if arm == "P_nobias" else 32, 256)
        assert spec.dynamic_smem == expected_smem.get(arm, 16384)


@pytest.mark.parametrize("arms", ["F,P,P_nobias,C,E,J,K,M,O", "B0,L,I,N"])
def test_wave4_filtered_dry_run(arms, capsys):
    assert bench.main(["--candidate-set", "w4", "--arms", arms, "--dry-run"]) == 0
    plan = capsys.readouterr().out
    assert plan.count(f"arms={arms}\n") == 7
    lines = [line for line in plan.splitlines() if "=jf_sm75_" in line]
    assert [line.split("=")[0] for line in lines] == [arm for arm in arms.split(",") if arm != "F"]
    for line in lines:
        arm = line.split("=")[0]
        smem = {"P": 32768, "P_nobias": 32768, "B0": 32768, "L": 32768, "O": 24576}.get(arm, 16384)
        assert f"smem={smem} " in line
        assert (" LoRA" in line) == (arm in ("I", "N", "L"))
        assert (" BF16" in line) == (arm in ("B0", "C"))


def test_wave4_fused_lora_arguments():
    """Inspect host-side argument slots using a Python callback and no CUDA driver."""
    bindings = {}

    def capture(arm, *launch):
        params = launch[-2]
        bindings[arm] = (
            ct.c_void_p.from_address(params[-3]).value,
            ct.c_void_p.from_address(params[-2]).value,
            ct.c_int.from_address(params[-1]).value,
        )
        return 0

    driver = SimpleNamespace(cuLaunchKernel=capture)
    operand = SimpleNamespace(data_ptr=lambda: 1, size=lambda dim: 128)
    hidden = SimpleNamespace(data_ptr=lambda: 2, size=lambda dim: 32)
    up = SimpleNamespace(data_ptr=lambda: 3)
    kernels = {"L": bench.KERNELS["L"], **bench.W4_KERNELS}
    for arm, name in kernels.items():
        invoke = bench.bind_kernel(
            driver, arm, bench.launch_spec(name), arm, (128, 128, 64), (operand,) * 4, operand, hidden, up, 0
        )
        invoke()
        assert bindings[arm] == ((2, 3, 32) if arm in ("L", "I", "N") else (None, None, 0))


def test_wave4_speedups_compare_like_outputs(monkeypatch):
    durations = {"P": 10, "P_nobias": 8, "K": 4, "L": 12, "I": 9, "N": 6}
    args = bench.parse_args(["--dry-run", "--candidate-set", "w4", "--arms", ",".join(durations)])
    gate = bench.ThermalGate(args, lambda: pytest.fail("unexpected temperature query"))
    monkeypatch.setattr(bench, "event_batch", lambda ms, count, gate: ms * count)
    result = bench.measure_shape(bench.SHAPES[0], durations, io.StringIO(), gate, args)
    assert result["speedup"] == {
        "P/P_nobias": 1.25,
        "P/K": 2.5,
        "P_nobias/K": 2.0,
        "L/I": 12 / 9,
        "L/N": 2.0,
        "I/N": 1.5,
    }


def test_short_filtered_plan_and_odd_schedule(capsys):
    argv = [
        "--plan-only",
        "--candidate-set",
        "w4",
        "--shapes",
        "4608x16384x3072,4608x3072x3072,4573x16384x3072",
        "--arms",
        "F,P,C,E,F_s3,G,H,I",
        "--warmups",
        "10",
        "--windows",
        "8",
        "--min-ms",
        "150",
        "--max-temp-c",
        "72",
        "--cooldown-target-c",
        "48",
    ]
    assert bench.main(argv) == 0
    plan = capsys.readouterr().out
    assert "10 warmups | 8 windows >= 150 ms/arm" in plan
    assert "3 shapes x 8 arms x 8 windows = 192 samples" in plan
    assert "max_temp_c=72 hard_abort_temp_c=78 cooldown_target_c=48 cooldown_timeout_s=180" in plan
    assert "M=4573" in plan and "M=4589" not in plan and "U=K32" not in plan
    for arms in (("F",), ("C", "I", "F_s3"), ("L", "U", "P")):
        order = list(bench.schedule(arms, windows=3))
        assert len(order) == 3 * len(arms)
        for arm in arms:
            assert [window for window, name in order if name == arm] == [0, 1, 2]


@pytest.mark.parametrize(
    "flags",
    [
        "--shapes 1x2x3",
        "--arms F,F",
        "--arms I",
        "--arms P_nobias",
        "--arms N",
        "--warmups -1",
        "--windows 0",
        "--min-ms 0",
        "--cooldown-target-c 48",
        "--max-temp-c 72 --cooldown-target-c 72",
        "--max-temp-c 72 --hard-abort-temp-c 71",
        "--cooldown-timeout-s 0",
        "--allow-compositor-pid -1",
    ],
)
def test_invalid_options_fail_before_hardware(flags):
    with pytest.raises(SystemExit) as exc:
        bench.main(["--dry-run", *flags.split()])
    assert exc.value.code == 2


def virtual_clock(monkeypatch, gate):
    waits = []
    monkeypatch.setattr(bench, "time", SimpleNamespace(monotonic=lambda: sum(waits), time_ns=time.time_ns))
    monkeypatch.setattr(gate._failed, "wait", waits.append)
    return waits


def test_cooldown_hysteresis(monkeypatch):
    args = bench.parse_args(["--max-temp-c", "72", "--cooldown-target-c", "48"])
    temperatures = iter([71, 72, 71, 49, 48, 69])
    gate = bench.ThermalGate(args, temperatures.__next__)
    waits = virtual_clock(monkeypatch, gate)
    gate.before_burst()
    assert not waits
    gate.before_burst()
    assert waits == [2, 2, 2] and not gate.cooling
    gate.before_burst()
    assert next(temperatures, None) is None


def test_background_trip_is_latched_without_retry(monkeypatch, tmp_path):
    args = bench.parse_args(["--hard-abort-temp-c", "76", "--out-dir", str(tmp_path)])
    temperatures = iter(["75", "76", "50"])

    def sample(gpu, fields):
        return {"power.draw": "145", "temperature.gpu": next(temperatures)}

    monkeypatch.setattr(bench, "smi", sample)
    report = {}
    with pytest.raises(RuntimeError, match="hard abort"), bench.telemetry(args, "offline", report) as gate:
        assert gate._failed.wait(3), "telemetry worker did not detect the hard limit"
        gate.before_burst()
    assert report["telemetry"]["samples"] == 2
    assert next(temperatures) == "50"


def test_disabled_gate_does_not_add_device_queries():
    gate = bench.ThermalGate(bench.parse_args([]), lambda: pytest.fail("unexpected temperature query"))
    gate.before_burst()


def test_slow_cool_reading_after_deadline_cannot_restart_work(monkeypatch):
    args = bench.parse_args(["--max-temp-c", "72", "--cooldown-timeout-s", "3"])
    temperatures = iter([72, 48, 40])

    def sample():
        temp = next(temperatures)
        if temp == 48:
            waits.append(2)  # slow telemetry makes a cool reading arrive after the deadline
        return temp

    gate = bench.ThermalGate(args, sample)
    waits = virtual_clock(monkeypatch, gate)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="cooldown timeout"):
            gate.before_burst()
    assert waits == [2, 2] and next(temperatures) == 40


@pytest.mark.parametrize(
    ("temps", "error", "expected_waits"),
    [
        ([78], "thermal hard abort", []),
        ([72, 78], "thermal hard abort", [2]),
        ([72, 63, 49], "cooldown timeout", [2, 1]),
        (["N/A"], "invalid temperature.gpu", []),
    ],
)
def test_abort_keeps_first_shape_and_returns_six(monkeypatch, tmp_path, capsys, temps, error, expected_waits):
    """Exercise main, scheduling, timing and both summary writes with no CUDA runtime."""
    out = tmp_path / "burst"
    path = out / "summary.json"
    argv = [
        "--shapes",
        "4608x16384x3072,4573x16384x3072",
        "--arms",
        "F",
        "--warmups",
        "10",
        "--windows",
        "2",
        "--min-ms",
        "150",
        "--max-temp-c",
        "72",
        "--cooldown-target-c",
        "48",
        "--cooldown-timeout-s",
        "3",
    ]
    calls, snapshots, batches = [], [], []
    readings = iter([50] * 4 + temps)  # first shape, warmup, two windows, then the next shape

    def sample():
        if len(calls) == 4:
            snapshots.append(json.loads(path.read_text()))
        calls.append(next(readings))
        return calls[-1]

    gate = bench.ThermalGate(bench.parse_args(argv), sample)
    waits = virtual_clock(monkeypatch, gate)
    cuda = SimpleNamespace(matmul=SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(backends=SimpleNamespace(cuda=cuda)))
    monkeypatch.setattr(bench, "preflight", lambda args: (None, {"uuid": "offline", "sm_count": 56}))
    monkeypatch.setattr(bench, "smi", lambda *_: {"temperature.gpu": "42"})
    monkeypatch.setattr(bench, "check_idle", lambda *_: {})
    monkeypatch.setattr(bench, "telemetry", lambda *_: nullcontext(gate))
    monkeypatch.setattr(bench, "make_arms", lambda *_: {"F": None})

    def batch(invoke, iterations, gate):
        batches.append(iterations)
        return 7.559 * iterations

    monkeypatch.setattr(bench, "event_batch", batch)
    assert bench.main([*argv, "--out-dir", str(out)]) == 6
    final = json.loads(path.read_text())
    assert final["exit_code"] == 6 and error in final["error"]
    assert waits == expected_waits and calls == [50] * 4 + temps
    assert batches == [10, 20, 20]
    assert "exit_code" not in snapshots[0] and snapshots[0]["results"] == final["results"]
    (first,) = final["results"]
    assert first["numerics"] == "exact" and first["speedup"] == {}
    assert round(first["arms"]["F"]["effective_tops"], 1) == 61.4
    output = capsys.readouterr()
    assert "F median_ms=7.559 effective=61.4 TOPS/TFLOPS" in output.out
    assert "Traceback" not in output.err


def test_compositor_exception_is_narrow(monkeypatch):
    monkeypatch.setattr(bench.os, "getpid", lambda: 777)
    args = bench.parse_args(["--allow-compositor-pid", "4537", "--allow-compositor-pid", "99"])
    info = {"utilization.gpu": "0", "memory.used": "8", "memory.free": "15000"}
    monkeypatch.setattr(bench, "smi", lambda *_: info)
    monkeypatch.setattr(bench, "run_tool", lambda *_: procs)
    procs = "4537, /usr/bin/kwin_wayland, 8\n99, Xorg, 64"
    assert bench.check_idle("offline", args.allow_compositor_pid) == info
    with pytest.raises(RuntimeError, match="not idle"):
        bench.check_idle("offline")
    for procs in (
        "4537, /usr/bin/python, 8",
        "4537, /usr/bin/kwin_wayland, 65",
        "4537, Xorg, N/A",
        "4537, kwin_wayland-compute, 1",
        "4538, kwin_wayland, 8",
        "4537, Xorg, 8\n99, python, 1",
    ):
        with pytest.raises(RuntimeError, match="not idle"):
            bench.check_idle("offline", args.allow_compositor_pid)
    procs = "4537, kwin_wayland, 8"
    info["utilization.gpu"] = "1"
    with pytest.raises(RuntimeError, match="not idle"):
        bench.check_idle("offline", args.allow_compositor_pid)


@pytest.mark.parametrize(
    ("ms", "expected"), [(7.559, 61.4), (8.817, 52.6), (9.549, 48.6)], ids=["F", "C", "P"]
)
def test_run1_effective_tops(ms, expected):
    assert round(bench.effective_tops((4608, 16384, 3072), ms), 1) == expected


def test_atomic_summary_failure_preserves_previous_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "summary.json"
    previous = {"results": [{"M": 4608}]}
    latest = {"results": [{"M": 4608}, {"M": 4573}]}
    bench.flush_summary(tmp_path, previous)

    def fail_replace(temp, dest):
        assert Path(temp).parent == tmp_path and dest == path
        assert json.loads(Path(temp).read_text()) == latest
        assert json.loads(path.read_text()) == previous
        raise OSError("interrupted replacement")

    with monkeypatch.context() as patch:
        patch.setattr(bench.os, "replace", fail_replace)
        with pytest.raises(OSError, match="interrupted replacement"):
            bench.flush_summary(tmp_path, latest)
    with pytest.raises(ValueError, match="Out of range float"):
        bench.flush_summary(tmp_path, {"median_ms": float("nan")})
    assert list(tmp_path.iterdir()) == [path] and json.loads(path.read_text()) == previous
    bench.flush_summary(tmp_path, latest)
    assert json.loads(path.read_text()) == latest
