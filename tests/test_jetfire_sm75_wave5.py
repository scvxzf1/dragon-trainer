"""Offline Wave 5 showdown plans, host bindings and timing ratios."""

import ctypes as ct
import io
from types import SimpleNamespace

import pytest

from bench import jetfire_sm75_t10_accept as bench

W5 = ("--candidate-set", "w5")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected hardware preflight or external command")

    monkeypatch.setattr(bench, "preflight", forbidden)
    monkeypatch.setattr(bench, "run_tool", forbidden)


def test_wave5_default_plan(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(bench, "CSRC", tmp_path)
    out = tmp_path / "unused"
    assert bench.main([*W5, "--dry-run", "--out-dir", str(out)]) == 0
    plan = capsys.readouterr().out
    assert not out.exists()
    assert "candidate-set=w5" in plan and "7 shapes x 9 arms x 20 windows = 1260 samples" in plan
    assert plan.count("arms=F,M,N,P375,P625,P750,Q,R,S\n") == 7
    assert "F=native cuBLAS FP16" in plan and "Q includes fused LoRA r=32" in plan
    assert "Planned speedups: F/M, M/P375, M/P625, M/P750, M/R, M/S, N/Q\n" in plan
    notes = {
        "M": "magic-bias=50%", "N": "magic-bias=100%", "P375": "magic-bias=37.5%",
        "P625": "magic-bias=62.5%", "P750": "magic-bias=75%", "Q": "magic-bias=50%",
        "R": "G12", "S": "G16",
    }
    rows = [line for line in plan.splitlines() if "=jf_sm75_" in line]
    assert len(rows) == len(notes)
    for (arm, note), row in zip(notes.items(), rows, strict=True):
        assert row.startswith(f"{arm}=jf_sm75_candidate_{arm.lower()} ")
        assert "BN=128 BK=32 threads=256 smem=16384 FP16 BIAS=false" in row
        assert "STAGES=2 coalesced STG.E.128" in row and note in row
        if arm in ("R", "S"):
            assert "magic-bias=50%" in row
        assert (" LoRA" in row) == (arm in ("N", "Q"))


def test_wave5_custom_plan_and_lora_tags(capsys):
    arms = "T,Q,F_lora,N,I,L,M"
    assert bench.main([*W5, "--arms", arms, "--windows", "3", "--rank", "16", "--dry-run"]) == 0
    plan = capsys.readouterr().out
    assert plan.count(f"arms={arms}\n") == 7
    assert "7 shapes x 7 arms x 3 windows = 147 samples" in plan
    assert "F_lora=native cuBLAS FP16 + LoRA r=16" in plan and "Q includes fused LoRA r=16" in plan
    assert "F_lora/Q" in plan and "F/M" not in plan
    rows = {line.split("=")[0]: line for line in plan.splitlines() if "=jf_sm75_" in line}
    assert list(rows) == ["T", "Q", "N", "I", "L", "M"]
    assert rows["T"].startswith("T=jf_sm75_candidate_t ") and "hoisted LDG" in rows["T"]
    assert "magic-bias=50%" in rows["T"]
    for arm, row in rows.items():
        assert (" LoRA" in row) == (arm in ("Q", "N", "I", "L"))
        assert f"smem={32768 if arm == 'L' else 16384} " in row


def test_wave5_header_and_launch_fallback(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(bench, "CSRC", tmp_path)
    header = tmp_path / "jetfire_sm75_gemm.cuh"
    symbols = ("m", "n", "p375", "p625", "p750", "q", "r", "s")
    entries = "\n".join(f"jf_sm75_candidate_{arm}" for arm in symbols)
    t_entry = "JF_SM75_WAVE5(jf_sm75_candidate_t, 1, 8, false, true)"
    header.write_text(f"{entries}\n// {t_entry}\n")
    args = bench.parse_args(W5)
    assert "F" not in args.kernels and "T" not in args.kernels
    source = bench.audit_source(args.kernels)
    assert "jf_sm75_candidate_t" not in source
    assert source.count("static_assert(") == 2 * len(symbols)
    for arm, name in bench.W5_KERNELS.items():
        monkeypatch.delitem(bench.LAUNCHES, name, raising=False)
        spec = bench.launch_spec(name)
        assert (spec.bn, spec.bk, spec.stages, spec.threads, spec.dynamic_smem) == (128, 32, 2, 256, 16384)
        assert spec.coalesced and spec.lora == (arm in ("N", "Q"))
    with pytest.raises(SystemExit) as exc:
        bench.parse_args([*W5, "--arms", "F,T"])
    assert exc.value.code == 2
    assert "missing Wave 5 kernels: jf_sm75_candidate_t (omit T from --arms" in capsys.readouterr().err
    header.write_text(f"{entries}\n{t_entry}\n")
    assert bench.audit_source(bench.parse_args(W5).kernels) == source
    selected = bench.parse_args([*W5, "--arms", "F,F_lora,T"])
    assert bench.audit_source(selected.kernels).splitlines() == [
        '#include "jetfire_sm75_gemm.cuh"',
        "static_assert(jf_sm75_candidate_t_smem_bytes == 16384);",
        "static_assert(jf_sm75_candidate_t_threads == 256);",
    ]


def test_optional_t_missing_from_cubin():
    def missing(func, module, symbol):
        assert symbol == b"jf_sm75_candidate_t"
        return 500  # CUDA_ERROR_NOT_FOUND

    driver = SimpleNamespace(cuModuleGetFunction=missing)
    with pytest.raises(RuntimeError, match=r"optional T .*jf_sm75_candidate_t.*cubin.*Omit T.*CUresult=500"):
        bench.lookup_kernel(driver, None, "T", bench.W5_KERNELS["T"])


def test_wave5_host_launch_abi():
    def capture(arm, *launch):
        assert launch[:7] == (4608, 1, 1, 256, 1, 1, 16384)
        params = launch[-2]
        assert len(params) == 18
        assert [ct.c_void_p.from_address(p).value for p in params[:6]] == [1, 2, 3, 4, None, 5]
        assert [ct.c_int.from_address(p).value for p in params[6:15]] == [
            4573, 16384, 3072, 4576, 16384, 3072, 143, 512, 96,
        ]
        hidden = ct.c_void_p.from_address(params[-3]).value
        up = ct.c_void_p.from_address(params[-2]).value
        rank = ct.c_int.from_address(params[-1]).value
        assert (hidden, up, rank) == ((6, 7, 32) if arm in ("Q", "N") else (None, None, 0))
        return 0

    driver = SimpleNamespace(cuLaunchKernel=capture)
    operands = tuple(SimpleNamespace(data_ptr=lambda i=i: i, size=lambda dim: 4576) for i in range(1, 5))
    output = SimpleNamespace(data_ptr=lambda: 5)
    hidden = SimpleNamespace(data_ptr=lambda: 6, size=lambda dim: 32)
    up = SimpleNamespace(data_ptr=lambda: 7)
    for arm, name in bench.W5_KERNELS.items():
        invoke = bench.bind_kernel(
            driver, arm, bench.launch_spec(name), arm, (4573, 16384, 3072), operands, output, hidden, up, 0
        )
        assert invoke() is output


@pytest.mark.parametrize("rank", [32, 17])
def test_fp16_lora_matches_k32_with_one_final_rounding(rank):
    import torch

    # Logical M < Mp. Base = 32 + 2/256 and the last rank column adds 4/256.
    # Narrowing the base early would round the final result down to 32.
    a = torch.zeros((32, 64), dtype=torch.int8, device="cpu")
    b = torch.zeros((64, 64), dtype=torch.int8, device="cpu")
    a[:29, :32] = b[:, :32] = 4
    a[:29, 32], b[:, 32] = 1, 2
    sa = torch.tensor([[125, 123]], dtype=torch.uint8, device="cpu")
    sb = sa.repeat(2, 1)
    x, w = bench.dense(a, sa)[:29].half(), bench.dense(b, sb).half()
    hidden = torch.zeros((29, rank), dtype=torch.float16, device="cpu")
    up = torch.zeros((64, rank), dtype=torch.float16, device="cpu")
    hidden[:, -1] = up[:, -1] = 0.125
    expected = bench.k32_reference(a, b, sa, sb, hidden=hidden, up=up).half()
    output = torch.empty((29, 64), dtype=torch.float16, device="cpu")
    invoke = bench.bind_fp16_lora(x, w, hidden, up, output)
    assert invoke() is output
    assert torch.equal(output, expected) and output[0, 0].item() == 32.03125
    assert not torch.equal(output, (x.float() @ w.float().T).half() + (hidden.float() @ up.float().T).half())


def test_wave5_speedups(monkeypatch):
    durations = {"F": 24, "M": 12, "N": 8, "P375": 6, "P625": 4, "P750": 3, "Q": 4, "R": 8, "S": 16, "F_lora": 28}
    args = bench.parse_args([*W5, "--arms", ",".join(durations), "--dry-run", "--windows", "3"])
    gate = bench.ThermalGate(args, lambda: pytest.fail("unexpected temperature query"))
    monkeypatch.setattr(bench, "event_batch", lambda ms, count, gate: ms * count)
    result = bench.measure_shape(bench.SHAPES[0], durations, io.StringIO(), gate, args)
    assert result["speedup"] == {
        "F/M": 2, "M/P375": 2, "M/P625": 3, "M/P750": 4, "M/R": 1.5, "M/S": 0.75,
        "N/Q": 2, "F_lora/Q": 7,
    }


def test_showdown_pairs_require_both_arms_and_wave5():
    assert bench.speedup_pairs(bench.parse_args([*W5, "--arms", "F,Q", "--dry-run"])) == []
    args = bench.parse_args(["--candidate-set", "w4", "--arms", "F,M", "--dry-run"])
    assert bench.speedup_pairs(args) == []


@pytest.mark.parametrize(
    ("options", "wave", "arms", "samples"),
    [
        ([], "w3", "P,L,U,F,B0,A,B,C,D", 1260),
        (["--candidate-set", "w4"], "w4", "F,P,P_nobias,C,E,F_s3,G,H,I,J,K,M,N,O", 1960),
    ],
)
def test_legacy_dry_run(options, wave, arms, samples, capsys):
    assert bench.main([*options, "--dry-run"]) == 0
    plan = capsys.readouterr().out
    assert f"candidate-set={wave}" in plan and f"= {samples} samples" in plan
    assert plan.count(f"arms={arms}\n") == 7
    assert "jf_sm75_candidate_q" not in plan and "Planned speedups" not in plan
    for arm in ("P375", "Q", "T", "F_lora"):
        with pytest.raises(SystemExit) as exc:
            bench.parse_args([*options, "--arms", arm, "--dry-run"])
        assert exc.value.code == 2
