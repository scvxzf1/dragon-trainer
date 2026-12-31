"""Offline evidence and plan contracts for the Jetfire acceptance runner."""

import json
import shlex
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from scripts.quantization import run_jetfire_accept as runner


def test_offline_plan(tmp_path):
    assert runner.main(["--dry-run", "--out-dir", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    stage = next(row for row in report["stages"] if row["name"] == "cpu_tests")
    assert stage["status"] == "planned"
    argv = shlex.split(stage["commands"][0]["command"])
    files = {arg.partition("::")[0] for arg in argv if arg.startswith("tests/")}
    assert len(files) == len(runner.CPU) and files == set(runner.CPU)
    assert all((runner.ROOT / file).is_file() for file in files)
    assert {
        "test_jetfire_sm75_offline.py", "test_jetfire_sm75.py", "test_jetfire_sm75_wave3.py",
        "test_jetfire_sm75_wave4.py", "test_jetfire_sm75_wave5.py",
        "test_jetfire_fp16_lora_add_static.py", "test_jetfire_sm75_lora_offline.py",
        "test_jetfire_w8_cuda_wire.py", "test_jetfire_w11_arch_hints.py",
        "test_jetfire_w11_dx_prefetch.py", "test_jetfire_w11_sm86_tail_wire.py",
        "test_jetfire_w11_telemetry_smcount.py", "test_jetfire_w12_sm75_attn.py",
        "test_jetfire_w12_sm75_fused_guard.py", "test_sm75_fa2_bwd_static.py",
        "test_moss_retain_attention.py", "test_moss_qknorm_fp16_static.py",
        "test_moss_qtip_retain_attention_static.py", "test_dit_triton_fusion_wiring.py",
        "test_run_jetfire_accept_offline.py",
    } <= {Path(file).name for file in files}
    assert "CUDA_VISIBLE_DEVICES=" in argv and "not hardware" in argv
    assert runner.SM86_SUITE not in files
    assert {arg for arg in argv if arg.startswith("--deselect=")} == {
        "--deselect=tests/test_moss_retain_attention.py::test_cuda_retain_attention_matches_full_checkpoint",
        "--deselect=tests/test_moss_qtip_retain_attention_static.py::test_cuda_qtip_lora_parity",
    }


def test_sm75_bench_scope(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    argv = [
        "--dry-run", "--stage", "hardware", "--arch", "sm75", "--with-bench",
        "--gpu-uuid", "GPU-12345678-1234-1234-1234-123456789abc", "--out-dir", str(tmp_path),
    ]
    assert runner.main(argv) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    bench = report["stages"][-1]
    assert bench["name"] == "hw_bench" and bench["status"] == "planned"
    assert runner.BENCH_SCRIPT in bench["commands"][0]["command"]
    scope = report["bench_scope"]
    for token in ("Legacy W3", "jf_sm75_e8_fp16_lora", "U3 32 KiB", "FA2 bwd", "not integrated"):
        assert token in scope
    assert scope in capsys.readouterr().out
    assert scope in (tmp_path / "report.md").read_text()


def _xml(tmp_path, identities, *, outcome=None, totals=None):
    root = ET.Element("testsuites", name="pytest tests")
    attrs = {"tests": str(len(identities)), "errors": "0", "failures": "0", "skipped": "0"}
    suite = ET.SubElement(root, "testsuite", name="pytest", **(attrs | (totals or {})))
    for classname, name in sorted(identities):
        ET.SubElement(suite, "testcase", classname=classname, name=name)
    if outcome:
        ET.SubElement(suite[0], outcome, message="bad result")
    path = tmp_path / "results.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


@pytest.fixture(scope="module")
def cpu():
    cases = runner.cpu_cases()
    assert ("tests.test_jetfire_sm75", "test_sm75_nonfinite_reference_oracle[nan127-rn-fp32]") in cases
    assert ("tests.test_jetfire_fp16_lora_add_static", "test_adapter_dtype_gate[dtype0-None-True]") in cases
    assert (
        "tests.test_moss_retain_attention", "test_moss_selective_checkpoint_accepts_retain_attention_and_clears",
    ) in cases
    assert ("tests.test_moss_qtip_retain_attention_static", "test_jetfire_fused_producers") in cases
    assert ("tests.test_jetfire_w8_cuda_wire", "test_cuda_toolkit_precedence") in cases
    assert not any(name.partition("[")[0] in {
        "test_cuda_retain_attention_matches_full_checkpoint",
        "test_cuda_qtip_lora_parity",
        "test_sm75_hardware_gradscaler_overflow",
    } for _, name in cases)
    return sorted(cases)


def test_complete_cpu_xml(tmp_path, cpu):
    assert runner.read_counts(_xml(tmp_path, cpu), False) == (
        {"passed": len(cpu), "failed": 0, "skipped": 0}, True, [],
    )


@pytest.mark.parametrize("data", [b"", b"<testsuite><testcase"])
def test_empty_or_truncated_xml(tmp_path, data):
    path = tmp_path / "results.xml"
    path.write_bytes(data)
    with pytest.raises(ET.ParseError, match="no element found|unclosed token"):
        runner.read_counts(path, False)


@pytest.mark.parametrize("fault", [
    "empty", "missing", "one_per_file", "replaced", "parameter", "classname", "prefix",
    "duplicate", "duplicate_in_place", "extra",
])
def test_reject_bad_cpu_identities(tmp_path, cpu, fault):
    cases = cpu.copy()
    i = next(i for i, (_, name) in enumerate(cases) if name.startswith("test_sm75_nonfinite_reference_oracle["))
    cls, name = cases[i]
    if fault == "empty":
        cases.clear()
    elif fault == "missing":
        cases.pop(i)
    elif fault == "one_per_file":
        cases = [(f"tests.{Path(file).stem}", f"test_unrelated_{j}") for j, file in enumerate(runner.CPU)]
    elif fault == "replaced":
        cases[i] = (cls, "test_unrelated")
    elif fault == "parameter":
        cases[i] = (cls, name.split("[")[0] + "[invented]")
    elif fault == "classname":
        cases[i] = ("tests.test_jetfire_sm75_offline", name)
    elif fault == "prefix":
        cases[i] = ("other." + cls, name)
    elif fault == "duplicate":
        cases.append(cases[i])
    elif fault == "duplicate_in_place":
        cases[i] = cases[i + 1]
    elif fault == "extra":
        cases.append((cls, "test_extra"))
    assert not runner.read_counts(_xml(tmp_path, cases), False)[1]


@pytest.mark.parametrize("outcome", ["skipped", "failure", "error"])
def test_reject_bad_results_even_when_totals_claim_success(tmp_path, cpu, outcome):
    counts, complete, reasons = runner.read_counts(_xml(tmp_path, cpu, outcome=outcome), False)
    assert not complete and counts["passed"] == len(cpu) - 1
    assert counts["skipped" if outcome == "skipped" else "failed"] == 1
    if outcome == "skipped":
        assert reasons == ["bad result"]


@pytest.mark.parametrize("attribute", ["tests", "skipped", "failures", "errors"])
def test_reject_inconsistent_totals(tmp_path, cpu, attribute):
    assert not runner.read_counts(_xml(tmp_path, cpu, totals={attribute: "1"}), False)[1]


@pytest.mark.parametrize("arch", ["sm75", "sm86"])
def test_hardware_matrix_requires_real_class_and_every_name(tmp_path, arch):
    tiles = runner.sm86_cases() if arch == "sm86" else None
    names = tiles | runner.sm86_regressions() if tiles else runner.p0_cases()
    cls = "tests.test_jetfire_cuda_ext" if tiles else "tests.test_jetfire_sm75"
    cases = [(cls, name) for name in sorted(names)]
    assert len(cases) == (39 if tiles else 24)
    assert runner.read_counts(_xml(tmp_path, cases), True, tiles)[1]
    assert not runner.read_counts(_xml(tmp_path, cases[:-1]), True, tiles)[1]
    assert not runner.read_counts(_xml(tmp_path, cases + cases[:1]), True, tiles)[1]
    assert not runner.read_counts(_xml(tmp_path, [("wrong." + c, n) for c, n in cases]), True, tiles)[1]
    cases[0] = (cls, "test_unrelated")
    assert not runner.read_counts(_xml(tmp_path, cases), True, tiles)[1]
