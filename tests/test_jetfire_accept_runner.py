"""Offline contracts for the multi-architecture Jetfire runner."""

import itertools
import json
import os
import shlex
import shutil
import subprocess
import xml.etree.ElementTree as ET

import pytest

from scripts.quantization import run_jetfire_accept as runner


class TestHarness:
    uuid = "GPU-12345678-1234-1234-1234-123456789abc"

    def test_dry_run(self, tmp_path, monkeypatch):
        def forbidden(*args, **kwargs):
            pytest.fail("dry-run attempted a tool or device query")

        monkeypatch.setattr(subprocess, "run", forbidden)
        monkeypatch.setattr(runner.bench, "smi", forbidden)
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        for mode, arch, expected in (
            ("offline", "sm75", ["static_compile", "cpu_tests"]),
            ("offline", "sm86", ["static_compile", "cpu_tests"]),
            ("hardware", "sm75", ["hw_p0"]),
            ("all", "both", ["static_compile", "cpu_tests", "hw_p0", "hw_bench"]),
        ):
            argv = ["--stage", mode, "--arch", arch, "--out-dir", str(tmp_path), "--dry-run"]
            if mode != "offline":
                argv += ["--gpu-uuid", self.uuid]
            if mode == "all":
                argv += ["--with-bench", "--max-temp-c", "68", "--cooldown-target-c", "48"]
            assert runner.main(argv) == 0
            report = json.loads((tmp_path / "report.json").read_text())
            assert report["status"] == "planned"
            assert [row["name"] for row in report["stages"]] == expected
            plan = (tmp_path / "report.md").read_text()
            if mode != "hardware":
                assert ("-arch=compute_75" in plan) == (arch != "sm86")
                assert ("-arch=compute_80" in plan) == (arch != "sm75")
                assert "pytest.main" in plan and all(test in plan for test in runner.CPU)
            if mode == "all":
                assert "--hard-abort-temp-c 74 --cooldown-target-c 48" in plan
        assert sorted(p.name for p in tmp_path.iterdir()) == ["report.json", "report.md"]

    def test_preflight(self, monkeypatch):
        monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected subprocess"))
        for argv in (
            ["--stage", "hardware"],
            ["--stage", "all"],
            ["--gpu-uuid", "0"],
            ["--gpu-uuid", f"{self.uuid},{self.uuid}"],
            ["--with-bench"],
            ["--hard-abort-temp-c", "72"],
            ["--cooldown-target-c", "73"],
            ["--stage", "hw"],
            ["--allow-process-pid", "0"],
            ["--allow-compositor-pid", "-1"],
            ["--allow-compositor-pid", "7", "--allow-process-pid", "7"],
        ):
            with pytest.raises(SystemExit) as error:
                runner.main(argv)
            assert error.value.code == 2

    def test_compositor(self, monkeypatch):
        monkeypatch.setattr(os, "getpid", lambda: 99)
        desktop = "7, /usr/bin/kwin_wayland, 64"
        assert runner.process_snapshot(desktop, [], [], discover=True) == ([7], 0, True)
        assert runner.process_snapshot(desktop, [7], []) == ([7], 0, True)
        for row in (
            "7, kwin_wayland, 65",
            "7, Xorg, 2",
            "7, kwin_wayland, N/A",
            "8, kwin_wayland, 1",
            "9, python, 1",
            "11, python, N/A",
            "11, kwin_wayland, 65",
        ):
            with pytest.raises(ValueError, match="unapproved GPU process|invalid GPU process record"):
                runner.process_snapshot(row, [7], [11])

    def test_atomic_reports(self, tmp_path, monkeypatch):
        replace = os.replace
        seen = []

        def check(src, dst):
            assert src.parent == dst.parent == tmp_path
            assert src.read_text() and dst.read_text() == "original"
            seen.append(dst.name)
            replace(src, dst)

        for name in ("report.json", "report.md"):
            (tmp_path / name).write_text("original")
        monkeypatch.setattr(os, "replace", check)
        assert runner.main(["--dry-run", "--out-dir", str(tmp_path)]) == 0
        assert seen == ["report.md", "report.json"]
        path = tmp_path / "report.json"
        before = path.read_bytes()

        def interrupt(*args):
            raise OSError("interrupted")

        monkeypatch.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            runner.atomic_write(path, "truncated")
        assert path.read_bytes() == before
        assert len(list(tmp_path.iterdir())) == 2

    def test_fail_closed(self, tmp_path, monkeypatch):
        """Substitute only external operations. Exercise real reporting and stage transitions."""
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        monkeypatch.setattr(runner.bench, "smi", lambda *a: {"uuid": self.uuid, "compute_cap": "7.5"})
        monkeypatch.setattr(runner.bench, "check_idle", lambda *a: {})
        monkeypatch.setattr(shutil, "which", lambda name: name)

        def fake(cmd, **kwargs):
            mask = kwargs["env"]["CUDA_VISIBLE_DEVICES"]
            if cmd[0] == "git" or cmd[-1] == "--version":
                assert mask == ""
                return subprocess.CompletedProcess(cmd, 0, "a" * 40, "")
            if "-ptx" in cmd:
                assert mask == ""
                if outcome == "timeout":
                    raise subprocess.TimeoutExpired(cmd, 1)
                return subprocess.CompletedProcess(cmd, 1, "", "compile failure")
            assert mask == self.uuid and kwargs["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
            if "--junitxml" in cmd:
                if outcome == "pytest":
                    return subprocess.CompletedProcess(cmd, 1, "", "pytest failed")
                cases = ET.Element("testsuite")
                for index, name in enumerate(sorted(runner.p0_cases())[:count]):
                    if outcome == "duplicate":
                        name = "test_sm75_hardware_gradscaler_overflow[clipped-nan-rn-fp32]"
                    case = ET.SubElement(cases, "testcase", classname="test_jetfire_sm75", name=name)
                    if outcome == "skip" and index == 0:
                        ET.SubElement(case, "skipped")
                ET.ElementTree(cases).write(cmd[cmd.index("--junitxml") + 1])
                return subprocess.CompletedProcess(cmd, 0, "", "")
            assert cmd[1] == "bench/jetfire_sm75_t10_accept.py" and outcome in ("unstable", "thermal")
            return subprocess.CompletedProcess(cmd, 6 if outcome == "thermal" else 5, "", outcome)

        monkeypatch.setattr(subprocess, "run", fake)
        for outcome, count, code in (
            ("compile", 0, 3),
            ("timeout", 0, 6),
            ("pytest", 0, 4),
            ("empty", 0, 4),
            ("partial", 23, 4),
            ("skip", 24, 4),
            ("duplicate", 24, 4),
            ("ok", 24, 0),
            ("unstable", 24, 5),
            ("thermal", 24, 6),
        ):
            argv = ["--out-dir", str(tmp_path)]
            if outcome not in ("compile", "timeout"):
                argv += ["--stage", "hardware", "--gpu-uuid", self.uuid]
                if outcome != "ok":
                    argv.append("--with-bench")
            assert runner.main(argv) == code
            report = json.loads((tmp_path / "report.json").read_text())
            assert report["exit_code"] == code
            if code in (3, 4) or outcome == "timeout":
                assert report["stages"][1]["status"] == "not_run"
            if outcome == "skip":
                assert report["stages"][0]["counts"]["skipped"] == 1

    def test_static_evidence(self):
        for arch, (compute, sm, expected) in runner.TARGETS.items():
            names = runner.host_manifest(arch)
            ptx = f".target sm_{compute}\nmma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32\n"
            ptx += "".join(f".entry {name}()\n" for name in names)
            log = "".join(
                f"Compiling entry function '{name}' for 'sm_{sm}'\n0 bytes spill stores, 0 bytes spill loads\n"
                for name in names
            )
            assert runner.audit_ptx(arch, ptx, log)["symbols"] == expected
            bad = [(ptx, ""), (ptx.replace(names[0], "jf_unexpected"), log), (ptx + ".entry extra()", log)]
            if arch == "sm75":
                bad.extend(
                    [(ptx + "cp.async", log), (ptx, log.replace("0 bytes spill loads", "4 bytes spill loads"))]
                )
            for source, stats in bad:
                with pytest.raises(runner.Failure) as error:
                    runner.audit_ptx(arch, source, stats)
                assert error.value.code == 3

    def test_paired_windows(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runner.bench, "SHAPES", ((128, 128, 32),))
        monkeypatch.setattr(runner.bench, "WINDOWS", 3)
        row = {"M": 128, "N": 128, "K": 32, "stable": True, "numerics": "exact"}
        report = {
            "results": [row],
            "arms": list(runner.ARMS),
            "device": {"uuid": self.uuid},
            "windows": 3,
            "exit_code": 0,
            "stage": "complete",
        }
        (tmp_path / "summary.json").write_text(json.dumps(report))
        samples = []
        for i, values in enumerate(((1, 4, 1, 3), (10, 20, 1, 3), (2, 2, 1, 3))):
            for arm, ms in zip(runner.ARMS, values, strict=True):
                samples.append(json.dumps({"shape": [128, 128, 32], "window": i, "arm": arm, "mean_ms": ms}))
        log = tmp_path / "windows.jsonl"
        log.write_text("\n".join(samples))
        assert runner.paired_speedups(tmp_path, self.uuid) == ({"128x128x32": {"F/P": 2, "U/L": 3}}, True)
        log.write_text("\n".join(samples[:-1]))
        with pytest.raises(runner.Failure, match="sample count"):
            runner.paired_speedups(tmp_path, self.uuid)


def test_offline_failure_replaces_both_reports(tmp_path, monkeypatch):
    """A failed compilation must not leave the preceding plan looking successful."""
    argv = ["--out-dir", str(tmp_path), "--stage", "offline", "--arch", "both"]
    assert runner.main([*argv, "--plan"]) == 0
    original_replace = os.replace
    publications = []

    def publish(src, dst):
        assert src.parent == dst.parent == tmp_path
        if dst.suffix == ".json":
            assert json.loads(src.read_text())["exit_code"] == 3
        else:
            assert "failed · exit 3" in src.read_text()
        publications.append(dst.name)
        original_replace(src, dst)

    def fail_compile(cmd, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        if cmd[0] == "git" or cmd[-1] == "--version":
            return subprocess.CompletedProcess(cmd, 0, "f" * 40, "")
        assert "-arch=compute_75" in cmd
        return subprocess.CompletedProcess(cmd, 1, "", "nvcc failed")

    monkeypatch.setattr(os, "replace", publish)
    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.setattr(subprocess, "run", fail_compile)
    assert runner.main(argv) == 3
    assert publications == ["report.md", "report.json"]
    report = json.loads((tmp_path / "report.json").read_text())
    assert [row["status"] for row in report["stages"]] == ["failed", "not_run"]
    assert "nvcc" in report["stages"][0]["reason"]


@pytest.mark.parametrize("stage,arch", [("hw", "sm86"), ("all", "sm86"), ("hardware", "sm75")])
def test_repeatable_hardware_plan(tmp_path, monkeypatch, stage, arch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected subprocess"))
    flags = [
        "--allow-compositor-pid",
        "301",
        "--allow-process-pid",
        "405",
        "--allow-process-pid",
        "408",
        "--max-temp-c",
        "68",
        "--hard-abort-temp-c",
        "75",
        "--cooldown-target-c",
        "45",
    ]
    argv = [
        "--out-dir",
        str(tmp_path),
        "--stage",
        stage,
        "--arch",
        arch,
        "--gpu-uuid",
        TestHarness.uuid,
        "--plan",
        "--with-bench",
        *flags,
    ]
    assert runner.main(argv) == 0
    before = {f: f.read_bytes() for f in tmp_path.iterdir()}
    assert runner.main(argv) == 0
    assert {f: f.read_bytes() for f in tmp_path.iterdir()} == before
    report = json.loads((tmp_path / "report.json").read_text())
    p0, bench = report["stages"][-2:]
    for row in (p0, bench):
        command = shlex.split(row["commands"][0]["command"])
        for flag, value in zip(flags[::2], flags[1::2], strict=True):
            assert (flag, value) in itertools.pairwise(command)
        assert ("--allow-sm86" in command) == (arch == "sm86")
        assert f"CUDA_VISIBLE_DEVICES={TestHarness.uuid}" in command
    plan = p0["commands"][0]["command"]
    if arch == "sm86":
        assert runner.SM86_SUITE in plan and "-m hardware" not in plan
    else:
        assert runner.P0 in plan and "-m hardware" in plan


@pytest.mark.parametrize("source,reason", [(None, "missing"), ("def test_other(): pass", "not applicable")])
def test_sm86_missing_or_inapplicable_fails_before_gpu(tmp_path, monkeypatch, source, reason):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    suite = tmp_path / "test_missing.py"
    if source:
        suite.write_text(source)
    monkeypatch.setattr(runner, "SM86_SUITE", str(suite))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected subprocess"))
    monkeypatch.setattr(runner.bench, "smi", lambda *a: pytest.fail("unexpected device query"))
    argv = [
        "--stage",
        "hw",
        "--arch",
        "sm86",
        "--with-bench",
        "--gpu-uuid",
        TestHarness.uuid,
        "--dry-run",
        "--out-dir",
        str(tmp_path),
    ]
    assert runner.main(argv) == 2
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["exit_code"] == 2 and report["status"] == "failed"
    p0, bench = report["stages"]
    assert p0["status"] == "failed" and reason in p0["reason"] and "SM86" in p0["reason"]
    assert p0["reason"] in (tmp_path / "report.md").read_text()
    assert not p0["commands"] and bench["status"] == "not_run"


@pytest.mark.parametrize("fault,code", [("wrong_cap", 2), ("skip", 4), ("missing", 4), ("partial", 4), ("ok", 0)])
def test_sm86_evidence(tmp_path, monkeypatch, fault, code):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: name)
    cap = "7.5" if fault == "wrong_cap" else "8.6"
    monkeypatch.setattr(runner.bench, "smi", lambda *a: {"uuid": TestHarness.uuid, "compute_cap": cap})
    monkeypatch.setattr(runner.bench, "check_idle", lambda *a: {})

    def fake(cmd, **kwargs):
        if cmd[0] == "git" or cmd[-1] == "--version":
            return subprocess.CompletedProcess(cmd, 0, "a" * 40, "")
        assert fault != "wrong_cap" and kwargs["env"]["CUDA_VISIBLE_DEVICES"] == TestHarness.uuid
        assert cmd[-1] == runner.SM86_SUITE and "--allow-sm86" in cmd
        cases = ET.Element("testsuite")
        ids = sorted(runner.sm86_cases())
        assert len(ids) == 13
        if fault != "partial":
            ids.extend(f"test_generic_cuda[{i}]" for i in range(26))
        for idx, name in enumerate(ids):
            if fault == "missing" and not idx:
                continue
            case = ET.SubElement(cases, "testcase", classname="tests.test_jetfire_cuda_ext", name=name)
            if fault == "skip" and not idx:
                ET.SubElement(case, "skipped", message="SM86 tile dispatch")
        ET.ElementTree(cases).write(cmd[cmd.index("--junitxml") + 1])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake)
    argv = ["--stage", "hw", "--arch", "sm86", "--gpu-uuid", TestHarness.uuid, "--out-dir", str(tmp_path)]
    assert runner.main(argv) == code
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["exit_code"] == code
    if code:
        assert report["stages"][0]["reason"]
    if fault == "skip":
        assert "SM86 tile dispatch" in report["stages"][0]["reason"]


def test_shared_idle_limits(monkeypatch):
    monkeypatch.setattr(os, "getpid", lambda: 99)
    snapshot = {"utilization.gpu": "0", "memory.used": "4100", "memory.free": "9000"}
    monkeypatch.setattr(runner.bench, "smi", lambda *args: snapshot)
    monkeypatch.setattr(runner.bench, "run_tool", lambda *args: "7, kwin_wayland, 42\n11, python, 3900")
    assert runner.shared_idle(TestHarness.uuid, [7], processes=[11])["shared_mib"] == 3900
    with pytest.raises(ValueError, match="unapproved"):
        runner.shared_idle(TestHarness.uuid, [7])
    for field, value in (("utilization.gpu", "1"), ("memory.free", "8191"), ("memory.used", "5000")):
        with monkeypatch.context() as patch:
            patch.setitem(snapshot, field, value)
            with pytest.raises(ValueError, match="not idle"):
                runner.shared_idle(TestHarness.uuid, [7], processes=[11])


def test_child_process_allowlist_rechecked_and_restored(monkeypatch):
    """Drive both adapters without opening a CUDA driver or launching pytest recursively."""
    monkeypatch.setattr(os, "getpid", lambda: 99)
    original_idle = runner.bench.check_idle
    queries = []

    def processes(*cmd):
        assert cmd[2] == TestHarness.uuid
        queries.append(cmd)
        return "7, kwin_wayland, 40\n11, python, 3500"

    def sample(uuid, fields):
        assert uuid == TestHarness.uuid
        values = {"temperature.gpu": "40", "utilization.gpu": "0", "memory.used": "3900", "memory.free": "10000"}
        return {key: values[key] for key in fields}

    def preflight(args):
        assert args.allow_sm86
        assert (args.max_temp_c, args.hard_abort_temp_c, args.cooldown_target_c) == (69, 75, 44)
        info = runner.bench.check_idle(args.expected_uuid, args.allow_compositor_pid)
        assert info["shared_mib"] == 3500 and info["allow_compositor_pid"] == [7]
        return None, {"uuid": args.expected_uuid, "compute_cap": "8.6"}

    def bench_main(argv):
        args = runner.bench.parse_args(argv)
        preflight(args)
        preflight(args)
        return 0

    def pytest_main(argv, plugins):
        assert argv == [runner.SM86_SUITE]
        plugins[0].pytest_runtest_setup(None)
        return 0

    monkeypatch.setattr(runner.bench, "smi", sample)
    monkeypatch.setattr(runner.bench, "run_tool", processes)
    monkeypatch.setattr(runner.bench, "main", bench_main)
    monkeypatch.setattr(runner.bench, "preflight", preflight)
    monkeypatch.setattr(pytest, "main", pytest_main)
    flags = [
        "--expected-uuid",
        TestHarness.uuid,
        "--allow-sm86",
        "--allow-process-pid",
        "11",
        "--allow-compositor-pid",
        "7",
        "--max-temp-c",
        "69",
        "--cooldown-target-c",
        "44",
    ]
    assert runner.hardware_main(["pytest", *flags, "--", runner.SM86_SUITE]) == 0
    assert runner.bench.check_idle is original_idle
    assert runner.hardware_main([runner.BENCH_SCRIPT, *flags]) == 0
    assert runner.bench.check_idle is original_idle
    assert len(queries) == 3
