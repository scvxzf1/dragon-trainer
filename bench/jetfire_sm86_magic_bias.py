"""GA102 K32 magic-bias A/B. --dry-run works without PyTorch or a driver.

Hardware run: expose one idle 82-SM device in CUDA_VISIBLE_DEVICES and pass
--expected-uuid GPU-... [--json NEW_FILE]. Uses a fresh, audited cubin only.
Every shape passes bitwise BF16 checks before the first timing event. Compare
base against mb0 and fused against live LoRA, using identical data per pair.
No host-side N-tail splitting. TOPS counts logical 2*M*N*K only.

--shapes-preset all adds two Krea-2 chunks and one Anima shape. For an idle
shared device, name each resident GPU PID with --allow-process-pid. This
never stops other processes or bypasses the utilization or free-memory gate.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager, nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Reuse the driver checks, independent K32 reference and CUDA event helpers.
# These modules only import the standard library at module scope.
from bench import jetfire_sm75_t10_accept as shared
from scripts.quantization import audit_sm86_cubin as audit

SHAPES = (
    (4608, 16384, 3072),
    (4608, 3072, 8192),
    (4608, 3072, 3072),
    (4573, 16384, 3072),
    (4200, 6144, 16384),
)
PRESETS = {
    "moss": SHAPES,
    "all": (*SHAPES, (576, 16384, 6144), (576, 6144, 16384), (4032, 8192, 2048)),
}
PROBE = (157, 256, 192)  # odd K64 count, 96 overlapping rows, zero dots and NaNs
SEED = 86
PAIRS = tuple(
    (audit.LIVE_LORA if "lora" in name else audit.BASE, name)
    for name in audit.MODES
    if name not in (audit.BASE, audit.LIVE_LORA)
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--expected-uuid")
    parser.add_argument(
        "--allow-process-pid",
        type=int,
        action="append",
        default=[],
        metavar="PID",
        help="allow one resident graphics or compute PID (repeat for each)",
    )
    parser.add_argument("--min-free-mib", type=int, default=4096, help="minimum free MiB before CUDA init")
    parser.add_argument("--shapes-preset", choices=PRESETS, default="moss")
    parser.add_argument("--opt", type=int, choices=(1, 2, 3), default=3, help="ptxas optimization level")
    parser.add_argument("--json", type=Path, help="write a new JSON file instead of stdout")
    parser.add_argument("--warmups", type=int, default=8)
    parser.add_argument("--windows", type=int, default=6, help="even number of AB/BA windows")
    parser.add_argument("--min-ms", type=int, default=25, help="per arm and window")
    parser.add_argument("--rank", type=int, default=32, choices=range(1, 65), metavar="1..64")
    parser.add_argument("--hard-abort-temp-c", type=int, default=82)
    args = parser.parse_args()
    if args.min_free_mib <= 0 or any(pid <= 0 or pid == os.getpid() for pid in args.allow_process_pid):
        parser.error("need positive free MiB and positive external process IDs")
    args.allow_process_pid = sorted(set(args.allow_process_pid))
    if args.windows < 2 or args.windows % 2 or min(args.warmups, args.min_ms, args.hard_abort_temp_c) < 1:
        parser.error("need even windows >= 2 and positive warmups, min-ms and temperature limit")
    if args.expected_uuid is not None and not shared.valid_uuid(args.expected_uuid):
        parser.error("expected a full GPU UUID")
    if not args.dry_run:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not args.expected_uuid or not (visible.isdecimal() or visible == args.expected_uuid):
            parser.error("pin --expected-uuid and expose just that UUID or one GPU index")
    return args


def process_snapshot(xml, expected):
    """The XML process list includes graphics-only clients missed by --query-compute-apps."""
    (gpu,) = ET.fromstring(xml).findall("gpu")
    if gpu.findtext("uuid", "").lower() != expected.lower():
        raise RuntimeError("process snapshot GPU UUID mismatch")
    processes = gpu.find("processes")
    if processes is None or (processes.text or "").strip():
        raise RuntimeError("GPU process list unavailable")
    rows = {}
    for entry in processes:
        pid = int(entry.findtext("pid", ""))
        if pid == os.getpid():
            continue
        name = entry.findtext("process_name", "").strip()
        memory = entry.findtext("used_memory", "").strip()
        if (
            pid <= 0
            or pid in rows
            or not name
            or name == "N/A"
            or not memory.removesuffix(" MiB").isdecimal()
        ):
            raise RuntimeError(f"unusable GPU process record: {pid}, {name}, {memory}")
        rows[pid] = {
            "pid": pid,
            "process_name": name,
            "used_memory": memory,
            "used_memory_mib": int(memory.removesuffix(" MiB")),
            "type": entry.findtext("type"),
        }
    return rows


def process_start(pid):
    # Linux /proc/<pid>/stat field 22, after the potentially space-containing comm.
    fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
    if fields[0] in (b"Z", b"X"):
        raise RuntimeError(f"PID {pid} is no longer running")
    return int(fields[19])


def check_processes(args, report, *, initial=False):
    """Require an exact match, including process lifetime on subsequent observations."""
    xml = shared.run_tool("nvidia-smi", "-i", args.expected_uuid, "-q", "-x")
    rows = process_snapshot(xml, args.expected_uuid)
    expected = set(args.allow_process_pid)
    pre = report["preflight"]
    if rows.keys() != expected:
        warning = (
            f"GPU process mismatch: unexpected={sorted(rows.keys() - expected)}, "
            f"missing={sorted(expected - rows.keys())}"
        )
        report["warnings"].append(warning)
        report["process_mismatch"] = {"time_ns": time.time_ns(), "observed": list(rows.values())}
        raise RuntimeError(warning)
    current = [rows[pid] for pid in sorted(rows)]
    for proc in current:
        proc["start_ticks"] = process_start(proc["pid"])
    if initial:
        pre["allowed_processes"] = current
        if current:
            report["warnings"].append(
                f"Shared GPU with PIDs {sorted(rows)}. Utilization includes their work."
            )
    else:
        for before, now in zip(pre["allowed_processes"], current, strict=True):
            if any(before[k] != now[k] for k in ("pid", "process_name", "start_ticks")):
                warning = f"GPU PID {now['pid']} changed identity during benchmark"
                report["warnings"].append(warning)
                raise RuntimeError(warning)
    report["process_checks"].append({"time_ns": time.time_ns(), "processes": current})


def check_idle(args, report):
    pre = report["preflight"]
    check_processes(args, report, initial=True)
    samples = pre["samples"] = []
    for i in range(2):
        if i:
            time.sleep(0.25)
        row = shared.smi(args.expected_uuid, ("utilization.gpu", "memory.used", "memory.free"))
        util, used, free = (int(row[k]) for k in ("utilization.gpu", "memory.used", "memory.free"))
        samples.append({"time_ns": time.time_ns(), "util_pct": util, "used_mib": used, "free_mib": free})
        if util:
            report["warnings"].append(f"Preflight GPU utilization sample {i + 1}: {util}%")
        if (
            not 0 <= util <= 5
            or used < 0
            or free < args.min_free_mib
            or (not args.allow_process_pid and used > 1024)
        ):
            raise RuntimeError(f"GPU not idle or below {args.min_free_mib} MiB free: {row}")
    check_processes(args, report)
    return row


def preflight(args, report):
    expected = args.expected_uuid
    visible = os.environ["CUDA_VISIBLE_DEVICES"]
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    info = shared.smi(
        expected,
        (
            "index",
            "uuid",
            "pci.bus_id",
            "name",
            "compute_cap",
            "driver_version",
            "power.limit",
            "memory.total",
        ),
    )
    if info["uuid"].lower() != expected.lower() or visible not in (expected, info["index"]):
        raise RuntimeError(f"GPU selection mismatch: {info}")
    if info["compute_cap"] != "8.6":
        raise RuntimeError(f"expected SM86: {info}")
    info["idle"] = check_idle(args, report)

    import torch

    driver = ct.CDLL("libcuda.so.1")
    actual, bus = shared.driver_identity(driver)
    if actual.lower() != expected.lower() or shared.pci_id(bus) != shared.pci_id(info["pci.bus_id"]):
        raise RuntimeError(f"driver device mismatch: {actual}, {bus}")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 6):
        raise RuntimeError("expected a single visible SM86 device")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    if sms != 82:
        raise RuntimeError(f"expected 82 SMs on GA102, found {sms}")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    info.update(sm_count=sms, torch=torch.__version__, cuda=torch.version.cuda, python=sys.version)
    return driver, info


@contextmanager
def load_kernels(driver, path, report):
    import torch

    torch.cuda.current_stream()
    module = ct.c_void_p()
    shared.cuda(driver.cuModuleLoad, ct.byref(module), os.fsencode(path))
    try:
        functions = {}
        occupancy = report["runtime_ctas_per_sm"] = {}
        for name in audit.MODES:
            func, count = ct.c_void_p(), ct.c_int()
            shared.cuda(driver.cuModuleGetFunction, ct.byref(func), module, name.encode())
            shared.cuda(
                driver.cuOccupancyMaxActiveBlocksPerMultiprocessor,
                ct.byref(count),
                func,
                256,
                ct.c_size_t(audit.dynamic_smem(name)),
            )
            if count.value <= 0:
                raise RuntimeError(f"zero occupancy: {name}")
            functions[name], occupancy[name] = func, count.value
        yield functions
    finally:
        shared.cuda(driver.cuModuleUnload, module)


def bind(driver, func, name, shape, operands, out, stream):
    """Bind the 18 jf_aligned arguments once and retain all underlying buffers."""
    a, b, sa, sb, hidden, up = operands
    m, n, k = shape
    mp = a.size(0)
    rank = hidden.size(1) if "lora" in name else 0
    params = [
        *(ct.c_void_p(t.data_ptr()) for t in (a, b, sa, sb)),
        ct.c_void_p(),
        ct.c_void_p(out.data_ptr()),
        *(ct.c_int(i) for i in (m, n, k, mp, n, k, mp // 32, n // 32, k // 32)),
        ct.c_void_p(hidden.data_ptr() if rank else 0),
        ct.c_void_p(up.data_ptr() if rank else 0),
        ct.c_int(rank),
    ]
    argv = (ct.c_void_p * 18)(*(ct.addressof(p) for p in params))
    grid = ((mp + 127) // 128) * (n // 128)
    launch = (func, grid, 1, 1, 256, 1, 1, audit.dynamic_smem(name), ct.c_void_p(stream), argv, None)

    def invoke(_keep_alive=(operands, params)):
        shared.cuda(driver.cuLaunchKernel, *launch)
        return out

    return invoke


def probe_inputs(a, b, sa, sb, hidden, up):
    """Use disjoint K32 slices so the exceptional values have known locations."""
    a[:], b[:], sa[:], sb[:] = 0, 0, 127, 127
    # Zero dot times NaN from either operand, including a zero scale.
    sa[0, 0], sb[0, -1], sa[1, -1] = 255, 255, 0
    # 2^127 * 2 overflows FP32. Cycle positive, negative and zero dots.
    sa[1, 1], sb[1, 1] = 254, 128
    a[32:64:3, 32], a[33:64:3, 32], b[32:64, 32] = 1, -1, 1
    a[64, :32], b[64, :32], b[65, :32] = -128, -128, 127
    sa[2, 0], sb[2, 0] = 123, 123
    # -2^-134 rounds to BF16 -0. Two adjacent halfway values round down/up.
    sa[3, 3], sb[3, 3] = 60, 60
    a[96:128, 96], b[96:128, 96] = -1, 1
    a[96:128, 128], a[96:128, 160], b[128:160, 128] = 1, 1, 1
    sa[3, 5], sb[4, 5] = 123, 123
    b[128:160:2, 160], b[129:160:2, 160] = 1, 3
    # Keep the tiny FP32 accumulator away from a zero HMMA update. Exercise
    # non-finite LoRA inputs on the last (sliding) tile, independently of E8M0.
    hidden[96:128], up[96:128], up[128:160] = 1 / 16, 1 / 16, 0
    hidden[128, 0], hidden[129, 0], hidden[130, 0] = math.inf, -math.inf, math.nan
    up[192:224, 0] = 1 / 16


def check_probe_refs(refs):
    import torch

    base, lora = refs[False], refs[True]
    mask = torch.zeros_like(base, dtype=torch.bool)
    mask[:32, :], mask[:, :32], mask[34:64:3, 32:64] = True, True, True
    if not torch.equal(base.isnan(), mask):
        raise ArithmeticError("incorrect K32 reference NaN mask")
    bits = base.view(torch.int16)
    if [bits[96, col].item() for col in (96, 128, 129)] != [-32768, 0x3F80, 0x3F82]:
        raise ArithmeticError("reference failed BF16 negative zero or ties-to-even")
    for values in (base[32:35, 32], lora[32:35, 32], lora[128:131, 192]):
        pos, neg, nan = values.tolist()
        if pos != math.inf or neg != -math.inf or not math.isnan(nan):
            raise ArithmeticError("reference failed +Inf, -Inf or NaN propagation")


def inputs(shape, rank):
    import torch

    m, n, k = shape
    mp = (m + 31) // 32 * 32
    rng = torch.Generator(device="cuda").manual_seed(SEED)

    def draw(rows, cols, lo=-7, hi=8, dtype=torch.int8):
        return torch.randint(lo, hi, (rows, cols), dtype=dtype, device="cuda", generator=rng)

    # Every partial sum is an integer multiple of 2^-8. Even at K=16384,
    # 49 * (16*K + rank) < 2^24, so reduction order cannot perturb BF16 ties.
    a, b = draw(mp, k), draw(n, k)
    a[m:].zero_()
    sa = draw(mp // 32, k // 32, 123, 126, torch.uint8)
    sb = draw(n // 32, k // 32, 123, 126, torch.uint8)
    hidden, up = draw(m, rank).bfloat16() / 16, draw(n, rank).bfloat16() / 16
    if shape == PROBE:
        probe_inputs(a, b, sa, sb, hidden, up)
    return a, b, sa, sb, hidden, up


def verify(driver, functions, shape, args, gate, report):
    import torch

    m, n, _ = shape
    operands = inputs(shape, args.rank)
    a, b, sa, sb, hidden, up = operands
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.current_stream().cuda_stream
    arms = {name: bind(driver, func, name, shape, operands, out, stream) for name, func in functions.items()}
    gate.poll()
    base = shared.k32_reference(a, b, sa, sb)[:m]
    refs = {False: base.bfloat16(), True: torch.addmm(base, hidden.float(), up.float().T).bfloat16()}
    if shape == PROBE:
        check_probe_refs(refs)
    anchors = {}
    order = [audit.BASE, audit.LIVE_LORA, *(test for _, test in PAIRS)]
    checked = {}
    report["parity"].append({"shape": shape, "checks": checked})
    for name in order:
        gate.check()
        lora = "lora" in name
        ref = refs[lora]
        # Poison all output, including the tail, to expose missing stores.
        if shape == PROBE:
            out.view(torch.int16).copy_(~ref.view(torch.int16))
        else:
            out.fill_(math.inf)
        got = arms[name]()
        if shape == PROBE:
            mask = ref.isnan()
            if not torch.equal(got.isnan(), mask):
                raise ArithmeticError(f"{name}: lost or unexpected NaNs")
            got, ref = got.masked_fill(mask, 0), ref.masked_fill(mask, 0)
        bits = got.view(torch.int16)
        for label, expected in (
            ("K32 FP32 rounded to BF16", ref.view(torch.int16)),
            anchors.get(lora, (None, None)),
        ):
            if expected is not None and not torch.equal(bits, expected):
                # Locate the first mismatch without allocating an index array for every error.
                mismatch = bits != expected
                i = mismatch.any(dim=1).nonzero()[0].item()
                j = mismatch[i].nonzero()[0].item()
                raise ArithmeticError(
                    f"{shape} {name} vs {label} at {(i, j)}: {bits[i, j].item()} != {expected[i, j].item()}"
                )
        if lora not in anchors:
            anchors[lora] = (name, bits.clone())
        checked[name] = "bit_exact" if shape != PROBE else "nan_mask_and_non_nan_bits"
    gate.poll()
    return arms


def thermal_gate(args, report):
    samples = report["telemetry"] = []

    def sample():
        row = shared.smi(args.expected_uuid, shared.TELEMETRY)
        power = float(row["power.draw"])
        if not math.isfinite(power) or power < 0:
            raise ValueError(f"invalid power reading: {row}")
        samples.append(
            {
                "time_ns": time.time_ns(),
                "temp_c": int(row["temperature.gpu"]),
                "power_w": power,
                "sm_mhz": int(row["clocks.sm"]),
                "used_mib": int(row["memory.used"]),
                "util_pct": int(row["utilization.gpu"]),
            }
        )
        return row["temperature.gpu"]

    # Hard abort at burst boundaries. No polling in a timed CUDA event pair.
    return shared.ThermalGate(
        argparse.Namespace(hard_abort_temp_c=args.hard_abort_temp_c, max_temp_c=None), sample
    )


def measure(shape, arms, args, gate, report):
    results = {}
    report["timings"].append({"shape": shape, "pairs": results})
    estimates = {}
    for name, invoke in arms.items():
        gate.before_burst()
        estimates[name] = shared.event_batch(invoke, args.warmups, gate) / args.warmups
    for control, test in PAIRS:
        windows = []
        item = results[test] = {"control": control, "windows": windows}
        for i in range(args.windows):
            pair = (control, test) if i % 2 == 0 else (test, control)
            samples = {}
            windows.append({"order": pair, "samples": samples})
            for name in pair:
                gate.before_burst()
                start = time.time_ns()
                batch = shared.measure(arms[name], estimates[name], args.min_ms, gate)
                estimates[name] = batch["mean_ms"]
                samples[name] = dict(start_ns=start, end_ns=time.time_ns(), **batch)
        gate.poll()
        times = {name: [w["samples"][name]["mean_ms"] for w in windows] for name in (control, test)}
        for name, values in times.items():
            summary = shared.aggregate(values, args.windows)
            summary["effective_tops"] = shared.effective_tops(shape, summary["median_ms"])
            item[name] = summary
        item["paired_speedup"] = statistics.median(a / b for a, b in zip(times[control], times[test]))
        item["stable"] = item[control]["stable"] and item[test]["stable"]


def hardware(args, report):
    # Complete the offline audit before the idle check, then load exactly that image.
    with tempfile.TemporaryDirectory(prefix="jf-sm86-bench-") as tmp:
        directory = Path(tmp)
        report["audit"] = audit.parse(*audit.compile_cubin(directory, args.opt), opt=args.opt)
        path = directory / "audit.cubin"
        report["cubin_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        driver, report["device"] = preflight(args, report)
        import torch

        gate = thermal_gate(args, report)
        with load_kernels(driver, path, report) as functions:
            verify(driver, functions, PROBE, args, gate, report)
            validated = {s: verify(driver, functions, s, args, gate, report) for s in report["shapes"]}
            for shape, arms in validated.items():
                check_processes(args, report)
                measure(shape, arms, args, gate, report)
            check_processes(args, report)
            report["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            report["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20


def main():
    args = arguments()
    report = {
        "dry_run": args.dry_run,
        "shapes_preset": args.shapes_preset,
        "shapes": PRESETS[args.shapes_preset],
        "opt": args.opt,
        "preflight": {
            "requested_pids": args.allow_process_pid,
            "min_free_mib": args.min_free_mib,
            "allowed_processes": [],
        },
        "process_checks": [],
        "warnings": [],
        "probe": PROBE,
        "pairs": PAIRS,
        "seed": SEED,
        "rank": args.rank,
        "warmups": args.warmups,
        "windows": args.windows,
        "min_ms": args.min_ms,
        "hard_abort_temp_c": args.hard_abort_temp_c,
        "expected_uuid": args.expected_uuid,
        "target": "GA102 SM86 82 SM",
        "schedule": "AB/BA",
        "parity": [],
        "timings": [],
        "smem_bytes": {name: audit.dynamic_smem(name) for name in audit.MODES},
    }
    with args.json.open("x") if args.json else nullcontext(sys.stdout) as stream:
        try:
            report["cpu"] = audit.cpu_check()
            if args.dry_run:
                report["status"] = "plan_only"
            else:
                hardware(args, report)
                stable = all(p["stable"] for t in report["timings"] for p in t["pairs"].values())
                report["status"] = "ok" if stable else "unstable"
        except Exception as exc:
            report.update(status="failed", error=str(exc))
            raise
        finally:
            util = [s["util_pct"] for s in report.get("telemetry", ())]
            if util:
                low, high = min(util), max(util)
                report["util_pct"] = {"min": low, "max": high, "samples": len(util)}
                if low != high:
                    report["warnings"].append(
                        f"Device utilization ranged from {low}% to {high}% at burst boundaries, "
                        "including benchmark work. Process checks are snapshots."
                    )
            print(json.dumps(report, indent=2, allow_nan=False), file=stream)
    return 5 if report["status"] == "unstable" else 0


if __name__ == "__main__":
    raise SystemExit(main())
