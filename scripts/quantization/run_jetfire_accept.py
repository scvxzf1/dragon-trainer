"""Jetfire acceptance from the repository root, offline by default.

--arch selects the production PTX builds. The CPU suites always run together.
Hardware uses one full UUID per invocation. Select sm86 for the GA102 extension
suite. The sm75 and both plans retain the SM75 GradScaler hardware matrix.
The optional legacy W3 benchmark excludes production U3 32 KiB and FA2 bwd.
GA102 benchmark results measure compute_75 PTX reassembled for SM86.

Exit codes: 0 success/plan, 2 CLI/preflight, 3 compile/audit, 4 tests/numerics,
5 benchmark/regression, 6 runtime/thermal abort. Reports retain per-run artifacts.
"""

from __future__ import annotations

import argparse
import ast
import csv
import importlib.metadata
import itertools
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
import xml.etree.ElementTree as ET
from functools import cache, partial
from pathlib import Path

if str(ROOT := Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import jetfire_sm75_t10_accept as bench
from scripts.quantization import audit_sm75_cubin as audit

SCRIPT = "scripts/quantization/run_jetfire_accept.py"
CSRC = Path("library/quantization/csrc")
P0 = "tests/test_jetfire_sm75.py"
SM86_SUITE = "tests/test_jetfire_cuda_ext.py"
SM86_TEST = "test_sm86_partial_m_matches_full_tiles"
# 49ba5230 collects 13 partial-tile cases and 26 other CUDA extension regressions.
SM86_MIN_CASES = 39
BENCH_SCRIPT = "bench/jetfire_sm75_t10_accept.py"
BENCH_SCOPE = (
    f"Legacy W3 bench ({BENCH_SCRIPT}), arm L = {bench.KERNELS['L']}. "
    "Production SM75 U3 32 KiB LoRA and FA2 bwd benchmarks are not integrated."
)
DIT_FUSION = "tests/test_dit_triton_fusion_wiring.py"
CPU = [
    "tests/test_jetfire_sm75_offline.py",
    P0,
    *(f"tests/test_jetfire_sm75_wave{i}.py" for i in (3, 4, 5)),
    "tests/test_jetfire_fp16_lora_add_static.py",
    "tests/test_jetfire_sm75_lora_offline.py",
    "tests/test_jetfire_w8_cuda_wire.py",
    "tests/test_jetfire_w11_arch_hints.py",
    "tests/test_jetfire_w11_dx_prefetch.py",
    "tests/test_jetfire_w11_sm86_tail_wire.py",
    "tests/test_jetfire_w11_telemetry_smcount.py",
    "tests/test_jetfire_w12_sm75_attn.py",
    "tests/test_jetfire_w12_sm75_fused_guard.py",
    "tests/test_sm75_fa2_bwd_static.py",
    "tests/test_moss_retain_attention.py",
    "tests/test_moss_qknorm_fp16_static.py",
    "tests/test_moss_qtip_retain_attention_static.py",
    DIT_FUSION,
    "tests/test_run_jetfire_accept_offline.py",
]
# Only the Jetfire overlap, block-swap and MOSS fusion precedence contracts apply.
DIT_CASES = (
    "test_jetfire_overlap_tracks_only_competing_eager_producers",
    "test_compat_qwen_pack_block_swap_exemption",
    "test_moss_resolved_fusion_args_reach_qtip_before_swap",
    "test_moss_loader_priority",
)
# These CUDA parity matrices use skipif rather than the hardware marker.
CUDA_PARITY = (
    "tests/test_moss_retain_attention.py::test_cuda_retain_attention_matches_full_checkpoint",
    "tests/test_moss_qtip_retain_attention_static.py::test_cuda_qtip_lora_parity",
)
TARGETS = {"sm75": ("75", "75", 40), "sm86": ("80", "86", 75)}
FORBIDDEN = ("cp.async", "L2::256B", "m16n8k32", "cvt.rn.bf16", "m16n8k16")
OFFLINE = {"CUDA_VISIBLE_DEVICES": "", "PYTORCH_NVML_BASED_CUDA_CHECK": "1"}
PYTEST_ENV = {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": "", "PYTEST_PLUGINS": ""}
PYTEST_MAIN = (
    "import os,sys,pytest; rc=pytest.main(sys.argv[1:]); sys.stdout.flush(); sys.stderr.flush(); os._exit(int(rc))"
)
HARDWARE_MAIN = (
    "import sys,os; from scripts.quantization.run_jetfire_accept import hardware_main; "
    "rc=hardware_main(sys.argv[1:]); sys.stdout.flush(); sys.stderr.flush(); os._exit(int(rc))"
)


class Failure(Exception):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("offline", "hardware", "hw", "all"), default="offline")
    parser.add_argument("--arch", choices=(*TARGETS, "both"), default="both")
    parser.add_argument(
        "--dry-run", "--plan", action="store_true", help="plan commands without executing tools or probing GPUs"
    )
    parser.add_argument("--out-dir", type=Path, help="report directory (default: fresh temporary directory)")
    parser.add_argument("--gpu-uuid", help="single full GPU-... UUID, required for hardware")
    parser.add_argument("--with-bench", action="store_true", help=f"run F/P and U/L pairs after P0. {BENCH_SCOPE}")
    parser.add_argument("--allow-compositor", action="store_true", help="allow idle kwin_wayland up to 64 MiB")
    parser.add_argument(
        "--allow-compositor-pid",
        type=int,
        action="append",
        default=[],
        help="allow this idle kwin_wayland PID up to 64 MiB (repeatable)",
    )
    parser.add_argument(
        "--allow-process-pid",
        type=int,
        action="append",
        default=[],
        help="allow this co-resident compute PID on the selected UUID (repeatable)",
    )
    parser.add_argument("--max-temp-c", type=int, default=72)
    parser.add_argument("--hard-abort-temp-c", type=int)
    parser.add_argument("--cooldown-target-c", type=int)
    args = parser.parse_args(argv)
    if args.stage == "hw":
        args.stage = "hardware"
    if any(pid <= 0 for pid in args.allow_compositor_pid + args.allow_process_pid):
        parser.error("allowed PIDs must be positive")
    if set(args.allow_compositor_pid).intersection(args.allow_process_pid):
        parser.error("a PID cannot be both a compositor and a compute process")
    if args.hard_abort_temp_c is None:
        args.hard_abort_temp_c = args.max_temp_c + 6
    if args.cooldown_target_c is None:
        args.cooldown_target_c = args.max_temp_c - 1
    if not 0 <= args.cooldown_target_c < args.max_temp_c < args.hard_abort_temp_c:
        parser.error("require 0 <= cooldown-target-c < max-temp-c < hard-abort-temp-c")
    if args.gpu_uuid is not None and not bench.valid_uuid(args.gpu_uuid):
        parser.error("--gpu-uuid must be a single full GPU UUID")
    if args.stage != "offline":
        if not args.gpu_uuid:
            parser.error("--gpu-uuid is required for hardware")
        if os.environ.get("WORLD_SIZE", "1") != "1":
            parser.error("hardware acceptance requires a single process")
    elif args.with_bench:
        parser.error("--with-bench requires --stage hardware or all")
    return args


def stage_names(args):
    names = []
    if args.stage != "hardware":
        names.extend(("static_compile", "cpu_tests"))
    if args.stage != "offline":
        names.append("hw_p0")
        if args.with_bench:
            names.append("hw_bench")
    return names


def toolchain(args):
    tools = {"python": {"path": sys.executable, "version": sys.version.split()[0]}}
    for package in ("torch", "pytest"):
        try:
            dist = importlib.metadata.distribution(package)
            tools[package] = {"path": str(dist.locate_file(package)), "version": dist.version}
        except importlib.metadata.PackageNotFoundError:
            if not args.dry_run:
                raise Failure(2, f"missing Python package {package}") from None
    paths = {"nvcc": audit.BIN / "nvcc", "ptxas": audit.BIN / "ptxas", "g++": shutil.which("g++") or "g++"}
    if audit.HOST.is_file():
        paths["ccbin"] = audit.HOST
    if args.arch != "sm86" and args.stage != "hardware":
        paths["nvdisasm"] = audit.BIN / "nvdisasm"
    for name, path in paths.items():
        version = "not probed"
        if not args.dry_run:
            if not shutil.which(str(path)):
                raise Failure(2, f"missing tool: {path}")
            info = subprocess.run(
                [path, "--version"],
                check=False,
                cwd=ROOT,
                env=os.environ | OFFLINE,
                text=True,
                capture_output=True,
                timeout=15,
            )
            version = (info.stdout or info.stderr).strip()
            if info.returncode or not version:
                raise Failure(2, f"cannot identify {path}: {version}")
        tools[name] = {"path": str(path), "version": version}
    return tools


def host_command(compiler):
    site = Path(sysconfig.get_path("platlib"))
    torch = site / "torch/include"
    includes = [
        sysconfig.get_path("include"),
        torch,
        torch / "torch/csrc/api/include",
        audit.CUDA_INCLUDE,
        *sorted(site.glob("nvidia/*/include")),
    ]
    return [
        compiler,
        "-fsyntax-only",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        *(f"-isystem{path}" for path in includes),
        CSRC / "jetfire_cuda_host.cpp",
    ]


def host_manifest(arch):
    """Derive the ABI from the host loader's dispatch tables."""
    source = (ROOT / CSRC / "jetfire_cuda_host.cpp").read_text()

    def names(table):
        match = re.search(rf"\b{table}\[\w*\]\s*=\s*\{{([^}}]+)\}};", source)
        if not match:
            raise Failure(3, f"missing host table {table}")
        return re.findall(r'"(jf_\w+)"', match[1])

    entries = names("kFnNames")
    if arch == "sm75":
        entries = names("kSm75GemmNames") + [
            name for name in entries if name.startswith(("jf_q_", "jf_tr_64x64_")) or name == "jf_lora_up_add_fp16"
        ]
        entries.extend(names("kSm75Bm64Names"))
        if "jf_sm75_lora::names" not in source:
            raise Failure(3, "missing host table jf_sm75_lora::names")
        entries.extend(audit.LORA_U3)
    return sorted(entries)


def audit_ptx(arch, ptx, log):
    compute, sm, expected = TARGETS[arch]
    entries = re.findall(r"\.entry\s+([\w.$]+)\s*\(", ptx)
    if len(entries) != expected or len(set(entries)) != expected or f".target sm_{compute}\n" not in ptx:
        raise Failure(3, f"compute_{compute} expected {expected} unique symbols, got {len(set(entries))}")
    manifest = host_manifest(arch)
    if sorted(entries) != manifest:
        raise Failure(3, f"{arch} host/PTX symbol mismatch: {sorted(set(entries) ^ set(manifest))}")
    if arch == "sm75":
        forbidden = [op for op in FORBIDDEN if op in ptx]
        if forbidden or "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32" not in ptx:
            raise Failure(3, f"SM75 instruction audit failed, forbidden={forbidden}")
    blocks = re.split(r"Compiling entry function '([^']+)' for 'sm_" + sm + "'", log)
    if sorted(blocks[1::2]) != sorted(entries):
        raise Failure(3, f"incomplete or mismatched sm_{sm} ptxas statistics")
    spills = 0
    for name, block in zip(blocks[1::2], blocks[2::2], strict=True):
        stats = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", block)
        if len(stats) != 1:
            raise Failure(3, f"missing or duplicate spill record for {name}")
        spills += sum(map(int, stats[0]))
    if arch == "sm75" and spills:
        raise Failure(3, f"SM75 register spills: {spills} bytes")
    return {
        "target": f"compute_{compute}",
        "symbols": expected,
        "spill_bytes": spills,
        "forbidden_ops": 0 if arch == "sm75" else None,
    }


def static_compile(run):
    tools = run.tools
    ccbin = ["-ccbin", tools["ccbin"]["path"]] if "ccbin" in tools else []
    for arch in TARGETS if run.args.arch == "both" else (run.args.arch,):
        compute, sm, _ = TARGETS[arch]
        ptx = run.directory / f"compute_{compute}.ptx"
        run.command(
            [
                tools["nvcc"]["path"],
                *ccbin,
                "-std=c++17",
                "-O3",
                f"-arch=compute_{compute}",
                f"-code=compute_{compute}",
                "-ptx",
                "-I",
                CSRC,
                CSRC / "jetfire_cuda_kernels.cu",
                "-o",
                ptx,
            ],
            3,
        )
        result = run.command(
            [tools["ptxas"]["path"], f"-arch=sm_{sm}", "-O3", "-v", ptx, "-o", run.directory / f"sm_{sm}.cubin"], 3
        )
        if not run.args.dry_run:
            run.row[arch] = audit_ptx(arch, ptx.read_text(), result.stdout + result.stderr)
    if run.args.arch != "sm86":
        output = run.directory / "audit.json"
        run.command(
            [sys.executable, "scripts/quantization/audit_sm75_cubin.py", "--sm-count", "56", "--out-json", output],
            3,
        )
        if not run.args.dry_run:
            report = json.loads(output.read_text())
            if (
                report["sm_count"] != 56
                or report["failures"] != []
                or report["kernels"].keys() != audit.LAUNCHES.keys()
            ):
                raise Failure(3, "incomplete or failed SM75 cubin audit")
            run.row["audited_kernels"] = len(report["kernels"])
    run.command(host_command(tools["g++"]["path"]), 3)


def process_snapshot(raw, compositors, processes, *, discover=False):
    """Only deduct memory attributed to named compute PIDs. Never exempt GPU utilization."""
    allowed = set(compositors)
    shared_mib = 0
    seen = set()
    for raw_pid, name, memory in csv.reader(raw.splitlines(), skipinitialspace=True):
        if not raw_pid.isdecimal() or not memory.isdecimal() or not name or name in ("N/A", "[Not Found]"):
            raise ValueError(f"invalid GPU process record: {raw_pid} {name} {memory}")
        pid, mib = int(raw_pid), int(memory)
        if pid <= 0 or pid in seen:
            raise ValueError(f"invalid or duplicate GPU process PID {pid}")
        seen.add(pid)
        if pid == os.getpid():
            continue
        if Path(name).name == "kwin_wayland":
            if (discover or pid in allowed) and mib <= 64:
                allowed.add(pid)
                continue
        elif pid in processes:
            shared_mib += mib
            continue
        raise ValueError(f"unapproved GPU process {pid} {name} ({mib} MiB)")
    return sorted(allowed), shared_mib, bool(allowed & seen)


def shared_idle(device, allow_compositor_pid=(), *, processes=(), discover=False):
    """Enforce the benchmark idle limits with explicit co-resident process accounting."""
    row = bench.smi(device, ("utilization.gpu", "memory.used", "memory.free"))
    util, used, free = (int(row[key]) for key in ("utilization.gpu", "memory.used", "memory.free"))
    raw = bench.run_tool(
        "nvidia-smi",
        "-i",
        device,
        "--query-compute-apps=pid,process_name,used_gpu_memory",
        "--format=csv,noheader,nounits",
    )
    allowed, shared, desktop = process_snapshot(raw, allow_compositor_pid, processes, discover=discover)
    if not 0 <= util <= (0 if desktop else 5) or not 0 <= used - shared <= 1024 or free < 8192:
        raise ValueError(f"GPU is not idle: {row}, shared={shared} MiB")
    return {**row, "allow_compositor_pid": allowed, "allow_process_pid": list(processes), "shared_mib": shared}


def hardware_gate(run):
    args = run.args
    uuid = args.gpu_uuid
    sm86 = args.arch == "sm86"
    compositors, processes = args.allow_compositor_pid, args.allow_process_pid
    if not args.dry_run:
        try:
            info = bench.smi(uuid, ("uuid", "compute_cap", "pci.bus_id", "driver_version"))
            expected = "8.6" if sm86 else "7.5"
            if info["uuid"].lower() != uuid.lower() or info["compute_cap"] != expected:
                raise Failure(2, f"hardware requires UUID {uuid} with capability {expected}, got {info}")
            if args.allow_compositor or compositors or processes:
                info["idle"] = shared_idle(
                    uuid, compositors, processes=processes, discover=args.allow_compositor and not compositors
                )
                compositors = info["idle"]["allow_compositor_pid"]
            else:
                info["idle"] = bench.check_idle(uuid)
            run.row["device"] = info
        except (ValueError, OSError, RuntimeError, csv.Error, subprocess.SubprocessError) as exc:
            raise Failure(2, f"GPU preflight failed: {exc}") from exc
    flags = ["--allow-sm86"] if sm86 else []
    for flag, pids in (("--allow-compositor-pid", compositors), ("--allow-process-pid", processes)):
        for pid in pids:
            flags.extend([flag, str(pid)])
    return flags


def hardware_main(argv):
    """Child-only adapter for both idle checks made by the existing benchmark.

    The benchmark accepts compositor IDs but has no compute PID argument.
    Consume that argument here and reuse its UUID, driver and thermal checks.
    """
    mode, *flags = argv
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--allow-process-pid", type=int, action="append", default=[])
    shared, remaining = parser.parse_known_args(flags)
    original = bench.check_idle
    try:
        if shared.allow_process_pid or "--allow-compositor-pid" in remaining:
            bench.check_idle = partial(shared_idle, processes=shared.allow_process_pid)
        if mode == BENCH_SCRIPT:
            return bench.main(remaining)
        if mode == "pytest":
            return p0_main(remaining)
        raise ValueError(f"unknown hardware stage: {mode}")
    finally:
        bench.check_idle = original


def p0_main(argv):
    """Check the CUDA driver's identity in the same process as pytest."""
    import pytest

    split = argv.index("--")
    args = bench.parse_args(argv[:split])
    try:
        _, info = bench.preflight(args)
        if info["compute_cap"] != ("8.6" if args.allow_sm86 else "7.5"):
            raise ValueError(f"unexpected capability {info['compute_cap']}")
    except (RuntimeError, ValueError, OSError, csv.Error, subprocess.SubprocessError, ImportError) as exc:
        print(f"GPU preflight failed: {exc}", file=sys.stderr)
        return 2
    gate = bench.ThermalGate(args, lambda: bench.smi(info["uuid"], ("temperature.gpu",))["temperature.gpu"])

    class Temperature:
        def pytest_runtest_setup(self, item):
            try:
                gate.before_burst()
            except (RuntimeError, ValueError, OSError, subprocess.SubprocessError, ImportError) as exc:
                pytest.exit(str(exc), returncode=6)

    rc = pytest.main(argv[split + 1 :], plugins=[Temperature()])
    try:
        gate.poll()
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError, ImportError) as exc:
        print(str(exc), file=sys.stderr)
        return 6
    return rc


def thermal_options(args):
    return [
        "--expected-uuid",
        args.gpu_uuid,
        "--max-temp-c",
        str(args.max_temp_c),
        "--hard-abort-temp-c",
        str(args.hard_abort_temp_c),
        "--cooldown-target-c",
        str(args.cooldown_target_c),
    ]


def p0_cases():
    # Parameter IDs follow the decorator order in test_jetfire_sm75.py.
    axes = (("unclipped", "clipped"), ("nan", "posinf", "neginf"), ("rn", "sr"), ("fp32", "e8m0"))
    return {f"test_sm75_hardware_gradscaler_overflow[{'-'.join(ids)}]" for ids in itertools.product(*axes)}


def sm86_cases():
    """Read the dedicated tile matrix without importing CUDA or executing the test file."""
    path = ROOT / SM86_SUITE
    if not path.is_file():
        raise Failure(2, f"SM86 hardware suite missing: {SM86_SUITE}")
    try:
        module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in module.body:
            if not isinstance(node, ast.FunctionDef) or node.name != SM86_TEST:
                continue
            for mark in node.decorator_list:
                if not isinstance(mark, ast.Call) or ast.unparse(mark.func) != "pytest.mark.parametrize":
                    continue
                if len(mark.args) < 2:
                    continue
                params = ast.literal_eval(mark.args[1])
                ids = {f"{SM86_TEST}[{'-'.join(map(str, row))}]" for row in params}
                if len(ids) == len(params) and len(ids) >= 13:
                    return ids
    except (OSError, SyntaxError, TypeError, ValueError) as exc:
        raise Failure(2, f"cannot inspect SM86 hardware suite {SM86_SUITE}: {exc}") from exc
    raise Failure(2, f"SM86 hardware suite not applicable: {SM86_SUITE} lacks the complete {SM86_TEST} matrix")


def cpu_selection(*, collect_only=False):
    selection = ["-m", "not hardware"]
    if not collect_only:
        selection.extend(f"--deselect={node}" for node in CUDA_PARITY)
    for file in CPU:
        if file == DIT_FUSION:
            selection.extend(f"{file}::{name}" for name in DIT_CASES)
        else:
            selection.append(file)
    return selection


@cache
def cpu_cases():
    """Resolve fixture IDs and stacked parametrizations with the same pytest as the run."""
    result = subprocess.run(
        [
            sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--collect-only", "-q", "--color=no",
            *cpu_selection(collect_only=True),
        ],
        cwd=ROOT,
        env=os.environ | OFFLINE | PYTEST_ENV | {"PYTHONDONTWRITEBYTECODE": "1"},
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    # -q prints one node ID per line. Check the selected count independently so
    # a changed output format or a truncated listing cannot shrink the manifest.
    totals = re.findall(r"^(\d+)(?:/\d+)? tests? collected\b", result.stdout, re.MULTILINE)
    nodeids = [line for line in result.stdout.splitlines() if line.startswith("tests/") and ".py::" in line]
    if result.returncode or totals != [str(len(nodeids))]:
        raise Failure(4, f"cannot collect CPU cases: {result.stdout[-1000:]} {result.stderr[-500:]}")
    files = set()
    expected = set()
    selected = 0
    for nodeid in nodeids:
        # Like pytest's JUnit writer, leave '::' inside parameter IDs intact.
        address, bracket, params = nodeid.partition("[")
        # --deselect matches prefixes. An unrelated CPU test sharing a prefix
        # must still be required, even if pytest accidentally deselects it.
        if address in CUDA_PARITY:
            continue
        selected += 1
        file, *classes, name = address.split("::")
        files.add(file)
        classname = ".".join([file.removesuffix(".py").replace("/", "."), *classes])
        expected.add((classname, name + bracket + params))
    if files != set(CPU) or len(expected) != selected or not expected:
        raise Failure(4, f"incomplete or duplicate CPU collection, file differences: {sorted(files ^ set(CPU))}")
    return frozenset(expected)


def sm86_regressions():
    """The non-tile extension cases are required by identity too."""
    return {
        "test_cuda_ext_lazy_load_idempotent",
        "test_disable_cuda_ext_env_keeps_triton_fallback",
        "test_rejected_cubin_preserves_triton_dispatch",
        "test_amp_after_layer_norm_preserves_linear_dtype_and_gradients",
        "test_fp32_bias_cancels_dot_before_narrowing[dtype0-8.0]",
        "test_fp32_bias_cancels_dot_before_narrowing[dtype1-2048.0]",
        "test_cuda_prequantized_stacked_lora_parity",
        *(f"test_down_split_matches_full_grid[{fmt}]" for fmt in ("e8m0", "fp32")),
        *(f"test_cuda_fused_gelu_quant_fwd_bwd_parity[{mode}]" for mode in ("tanh", "none")),
        *(f"test_cuda_lora_up_add_any_ranks_and_grads[{rank}]" for rank in (17, 32, 64)),
        *(f"test_cuda_norm_mod_fwd_bwd_and_1pass_parity[{ln}-{width}]"
          for ln in (False, True) for width in (2048, 4096, 4160, 257)),
        *(f"test_cuda_fused_lora_epilogue_eager_and_compiled[{compiled}-{bias}]"
          for compiled, bias in itertools.product((False, True), repeat=2)),
    }


def read_counts(path, hardware, sm86_ids=None):
    root = ET.parse(path).getroot()
    cases = root.findall(".//testcase")
    failed = sum(c.find("failure") is not None or c.find("error") is not None for c in cases)
    skipped = sum(c.find("skipped") is not None for c in cases)
    names = {(c.get("classname"), c.get("name")) for c in cases}
    counts = {"passed": len(cases) - failed - skipped, "failed": failed, "skipped": skipped}
    if sm86_ids is not None:
        expected = {("tests.test_jetfire_cuda_ext", name) for name in sm86_ids | sm86_regressions()}
        if len(expected) < SM86_MIN_CASES:
            raise Failure(4, "incomplete SM86 case matrix")
    elif hardware:
        expected = {("tests.test_jetfire_sm75", name) for name in p0_cases()}
    else:
        expected = cpu_cases()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    complete = (
        root.tag in ("testsuites", "testsuite")
        and len(suites) == 1
        and len(suites[0].findall("testcase")) == len(cases) == len(names)
        and names == expected
        and not any(node.tag in ("skipped", "failure", "error") for node in root.iter())
        and all(node.get("tests", str(len(cases))) == str(len(cases)) for node in (root, *suites))
        and all(node.get(attr, "0") == "0" for node in (root, *suites) for attr in ("skipped", "errors", "failures"))
    )
    reasons = sorted({skip.get("message") or "skipped" for case in cases for skip in case.findall("skipped")})
    return counts, complete, reasons


def pytest_stage(run, hardware=False):
    xml = run.directory / f"{run.row['name']}.xml"
    options = ["-q", "-p", "no:cacheprovider", "--junitxml", xml]
    sm86_ids = None
    if hardware:
        if run.args.arch == "sm86":
            sm86_ids = sm86_cases()
            # This module gates CUDA via skipif. Filtering by "-m hardware" would deselect it.
            selection = [SM86_SUITE]
        else:
            selection = ["-m", "hardware", P0]
        run.row["suite"] = selection[-1]
        flags = thermal_options(run.args) + hardware_gate(run)
        command = [sys.executable, "-c", HARDWARE_MAIN, "pytest", *flags, "--", *options, *selection]
    else:
        command = [sys.executable, "-c", PYTEST_MAIN, *options, *cpu_selection()]
    result = run.command(command, 4, extra=PYTEST_ENV, defer=True)
    if run.args.dry_run:
        return
    if hardware and result.returncode in (2, 6):
        raise Failure(result.returncode, result.stderr[-1000:] or result.stdout[-1000:])
    if not xml.is_file():
        raise Failure(
            4, f"no pytest evidence, exit {result.returncode}: {result.stdout[-1000:]} {result.stderr[-500:]}"
        )
    counts, complete, reasons = read_counts(xml, hardware, sm86_ids)
    run.row["counts"] = counts
    if result.returncode or not complete or counts["skipped"] or counts["failed"] or not counts["passed"]:
        suite = "SM75 GradScaler" if hardware else "CPU"
        if sm86_ids is not None:
            suite = f"SM86 extension ({len(sm86_ids) + len(sm86_regressions())} cases including {len(sm86_ids)} tile cases)"
        details = f", skips: {', '.join(reasons)}" if reasons else ""
        raise Failure(
            4, f"incomplete or failing {suite} suite (exit {result.returncode}): {counts}{details}, see {xml}"
        )


PAIRS = (("F", "P"), ("U", "L"))
ARMS = ("P", "F", "L", "U")


def paired_speedups(directory, uuid):
    report = json.loads((directory / "summary.json").read_text())
    if (
        report["stage"] != "complete"
        or report["exit_code"] not in (0, 5)
        or report["device"]["uuid"].lower() != uuid.lower()
        or report["windows"] != bench.WINDOWS
        or report["arms"] != list(ARMS)
        or len(report["results"]) != len(bench.SHAPES)
    ):
        raise Failure(5, "unexpected or incomplete benchmark summary")
    samples = {}
    for line in (directory / "windows.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = (tuple(row["shape"]), row["window"], row["arm"])
        ms = row["mean_ms"]
        if key in samples or not math.isfinite(ms) or ms <= 0:
            raise Failure(5, f"invalid timing sample {key}")
        samples[key] = ms
    if len(samples) != len(bench.SHAPES) * bench.WINDOWS * len(ARMS):
        raise Failure(5, "wrong benchmark sample count")
    summary = {}
    for shape, row in zip(bench.SHAPES, report["results"], strict=True):
        if tuple(row[k] for k in "MNK") != shape or row["numerics"] != "exact":
            raise Failure(4, f"missing numeric acceptance for {shape}")
        ratios = {}
        for ref, arm in PAIRS:
            values = [samples[shape, i, ref] / samples[shape, i, arm] for i in range(bench.WINDOWS)]
            if not all(math.isfinite(value) and value > 0 for value in values):
                raise Failure(5, "invalid paired speedup")
            ratios[f"{ref}/{arm}"] = statistics.median(values)
        summary["x".join(map(str, shape))] = ratios
    return summary, report["exit_code"] == 0 and all(r["stable"] is True for r in report["results"])


def hw_bench(run):
    directory = run.directory / "bench"
    flags = hardware_gate(run)
    adapter = ["-c", HARDWARE_MAIN] if "--allow-process-pid" in flags or "--allow-compositor-pid" in flags else []
    result = run.command(
        [
            sys.executable,
            *adapter,
            BENCH_SCRIPT,
            "--out-dir",
            directory,
            "--arms",
            ",".join(ARMS),
            *thermal_options(run.args),
            *flags,
        ],
        5,
        defer=True,
        timeout=3600,
    )
    if run.args.dry_run:
        return
    if result.returncode not in (0, 5):
        code = result.returncode if result.returncode in (2, 3, 4, 6) else 5
        raise Failure(code, result.stderr[-1000:] or f"benchmark exit {result.returncode}")
    if not (directory / "summary.json").is_file() or not (directory / "windows.jsonl").is_file():
        raise Failure(5, "missing benchmark evidence")
    ratios, stable = paired_speedups(directory, run.args.gpu_uuid)
    run.row.update(paired_speedup=ratios, windows=bench.WINDOWS)
    if result.returncode or not stable:
        raise Failure(5, "unstable benchmark")


class Runner:
    def __init__(self, args, directory, tools):
        self.args = args
        self.directory = directory
        self.tools = tools
        self.row = {}

    def command(self, command, code, *, extra=None, defer=False, timeout=300):
        argv = list(map(str, command))
        mask = (
            {"CUDA_VISIBLE_DEVICES": self.args.gpu_uuid, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
            if (self.row["name"].startswith("hw_"))
            else OFFLINE
        )
        overrides = mask | {"PYTHONDONTWRITEBYTECODE": "1"} | (extra or {})
        prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in overrides.items())
        record = {"command": f"{prefix} {shlex.join(argv)}"}
        commands = self.row["commands"]
        commands.append(record)
        if self.args.dry_run:
            print(record["command"])
            return None
        start = time.monotonic()
        result = subprocess.run(
            argv,
            check=False,
            cwd=ROOT,
            env=os.environ | overrides,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        log = self.directory / f"{self.row['name']}-{len(commands)}.log"
        record.update(exit_code=result.returncode, seconds=round(time.monotonic() - start, 3), log=str(log))
        log.write_text(result.stdout + result.stderr)
        if result.returncode < 0:
            raise Failure(6, f"terminated by signal {-result.returncode}, see {log}")
        if result.returncode and not defer:
            raise Failure(code, f"{argv[0]} exited {result.returncode}, see {log}")
        return result

    def stage(self, row):
        self.row = row
        name = row["name"]
        start = time.monotonic()
        print(f"[{name}]", flush=True)
        try:
            if name == "static_compile":
                static_compile(self)
            elif name == "hw_bench":
                hw_bench(self)
            else:
                pytest_stage(self, name == "hw_p0")
            row.update(status="planned" if self.args.dry_run else "passed", exit_code=0)
        except (
            Failure,
            OSError,
            subprocess.SubprocessError,
            ValueError,
            TypeError,
            KeyError,
            ET.ParseError,
            KeyboardInterrupt,
        ) as exc:
            if isinstance(exc, Failure):
                code = exc.code
            elif isinstance(exc, (OSError, subprocess.SubprocessError, KeyboardInterrupt)):
                code = 6
            else:
                code = {"static_compile": 3, "cpu_tests": 4, "hw_p0": 4, "hw_bench": 5}[name]
            row.update(status="failed", exit_code=code, error=f"{type(exc).__name__}: {exc}")
            row["reason"] = str(exc)
            print(row["error"], file=sys.stderr)
        finally:
            row["seconds"] = 0 if self.args.dry_run else round(time.monotonic() - start, 3)
            if name == "static_compile" and not self.args.dry_run:
                passed = sum(c.get("exit_code") == 0 for c in row["commands"])
                failed = int(row["status"] == "failed")
                row["counts"].update(passed=min(passed, max(0, len(row["commands"]) - failed)), failed=failed)
            elif name == "hw_bench" and not self.args.dry_run:
                row["counts"].update(passed=int(row["status"] == "passed"), failed=int(row["status"] == "failed"))


def atomic_write(path, data):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def markdown(report):
    lines = [
        "# Jetfire acceptance",
        "",
        f"Commit `{report['commit']}` · {report['status']} · exit {report['exit_code']}",
        "",
        "## Rerun",
        "",
        "```sh",
        report["rerun"],
        "```",
        "",
        "## Toolchain",
        "",
    ]
    for name, tool in report["toolchain"].items():
        lines.append(f"- {name} `{tool['path']}` · {' '.join(tool['version'].splitlines())}")
    if "bench_scope" in report:
        lines.extend(["", "## Benchmark scope", "", report["bench_scope"]])
    if report.get("error"):
        lines.extend(["", report["error"]])
    lines.extend(
        [
            "",
            "## Stages",
            "",
            "| Stage | Status | Seconds | Passed | Failed | Skipped |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in report["stages"]:
        counts = row["counts"]
        lines.append(
            f"| {row['name']} | {row['status']} | {row['seconds']} | {counts['passed']} | "
            f"{counts['failed']} | {counts['skipped']} |"
        )
    for row in report["stages"]:
        if row["status"] == "not_run":
            continue
        lines.extend(["", f"### {row['name']}", ""])
        if "error" in row:
            lines.append(row["error"])
        for arch in TARGETS:
            if arch in row:
                lines.append(f"- {arch} `{json.dumps(row[arch])}`")
        if "audited_kernels" in row:
            lines.append(f"- SM75 cubin audit · {row['audited_kernels']} kernels · 56 SMs")
        if "paired_speedup" in row:
            lines.extend(
                [
                    "",
                    f"Median paired speedup over {row['windows']} windows",
                    "",
                    "| M×N×K | F/P | U/L |",
                    "|---|---:|---:|",
                ]
            )
            for shape, pairs in row["paired_speedup"].items():
                lines.append(f"| {shape} | {pairs['F/P']:.4f}× | {pairs['U/L']:.4f}× |")
        lines.extend(["", "```sh", *(c["command"] for c in row["commands"]), "```"])
    return "\n".join(lines) + "\n"


def execute(args, argv, out):
    stages = [
        {
            "name": name,
            "status": "not_run",
            "seconds": 0,
            "commands": [],
            "counts": {"passed": 0, "failed": 0, "skipped": 0},
        }
        for name in stage_names(args)
    ]
    rerun = shlex.join([sys.executable, SCRIPT, *argv])
    mask = args.gpu_uuid if args.stage != "offline" else ""
    report = {
        "commit": "not probed",
        "toolchain": {},
        "stages": stages,
        "arch": args.arch,
        "stage": args.stage,
        "dry_run": args.dry_run,
        "exit_code": 0,
        "rerun": f"cd {shlex.quote(str(ROOT))} && CUDA_VISIBLE_DEVICES={shlex.quote(mask)} {rerun}",
    }
    if args.stage != "offline":
        report["bench_scope"] = BENCH_SCOPE
        if args.dry_run:
            print(BENCH_SCOPE)
    start = time.monotonic()
    try:
        if not args.dry_run:
            git = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                check=False,
                cwd=ROOT,
                env=os.environ | OFFLINE,
                text=True,
                capture_output=True,
                timeout=10,
            )
            if git.returncode or not re.fullmatch(r"[0-9a-f]{40,64}", git.stdout.strip()):
                raise Failure(2, f"cannot identify git revision: {git.stderr}")
            report["commit"] = git.stdout.strip()
        report["toolchain"] = toolchain(args)
        directory = out / "plan" if args.dry_run else Path(tempfile.mkdtemp(prefix="run-", dir=out))
        runner = Runner(args, directory, report["toolchain"])
        for row in stages:
            runner.stage(row)
            if row["exit_code"]:
                report["exit_code"] = row["exit_code"]
                break
    except (Failure, OSError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        report.update(error=str(exc), exit_code=exc.code if isinstance(exc, Failure) else 6)
        print(str(exc), file=sys.stderr)
    report["seconds"] = 0 if args.dry_run else round(time.monotonic() - start, 3)
    report["status"] = "failed" if report["exit_code"] else ("planned" if args.dry_run else "passed")
    report["stage_counts"] = {
        s: sum(r["status"] == s for r in stages) for s in ("passed", "failed", "not_run", "planned")
    }
    if not args.dry_run or args.out_dir:
        payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        atomic_write(out / "report.md", markdown(report))
        atomic_write(out / "report.json", payload)
        print(f"{report['status']} · {out / 'report.json'}", flush=True)
    return report["exit_code"]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    try:
        if args.out_dir:
            out = args.out_dir.resolve()
            out.mkdir(parents=True, exist_ok=True)
        else:
            out = ROOT if args.dry_run else Path(tempfile.mkdtemp(prefix="jf-accept-"))
        return execute(args, argv, out)
    except OSError as exc:
        print(f"cannot write report: {exc}", file=sys.stderr)
        return 6


if __name__ == "__main__":
    sys.exit(main())
