"""GA102 S12 vs stage, group, BM64 and fused LoRA tail experiments.

--dry-run prints the checked launch plan without PyTorch, a driver or a toolkit.
For hardware expose one idle GA102 and pass --expected-uuid GPU-... plus
--allow-process-pid PID for each resident client (e.g. Blender). The SM86
identity, process lifetime, idle, free-memory and thermal checks still apply.
--json NEW_FILE saves the results. Exit 5 denotes unstable timing windows.

All BF16 gates precede timing. A split arm always times both launches together.
TOPS uses logical 2*M*N*K, excluding padding, bias and LoRA operations.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import jetfire_sm75_t10_accept as shared
from bench import jetfire_sm86_magic_bias as ga102
from scripts.quantization import audit_sm86_tail as audit

PRESETS = {
    "all": audit.SHAPES,
    "krea": audit.KREA,
    "qwen": audit.QWEN,
    "moss": audit.MOSS,
    "anima": audit.ANIMA,
}
# Six parent tiles. Split the final three to exercise both the sliding and full
# rows on either side of the prefix boundary even with the small probe K.
PROBE = (157, 384, 192)
PROBE_RANKS = (1, 8, 15, 16, 17, 32, 63, 64)
CONTROLS = (audit.LIVE, audit.LIVE_LORA, audit.LIVE_BIAS)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--shapes-preset", choices=PRESETS, default="all")
    parser.add_argument("--expected-uuid")
    parser.add_argument(
        "--allow-process-pid", type=int, action="append", default=[], metavar="PID"
    )
    parser.add_argument("--min-free-mib", type=int, default=4096)
    parser.add_argument(
        "--rank", type=int, choices=range(1, 65), default=32, metavar="1..64"
    )
    parser.add_argument("--warmups", type=int, default=8)
    parser.add_argument(
        "--windows", type=int, default=6, help="even number of AB/BA windows"
    )
    parser.add_argument(
        "--min-ms", type=int, default=25, help="minimum per arm per window"
    )
    parser.add_argument("--hard-abort-temp-c", type=int, default=82)
    parser.add_argument("--json", type=Path, help="write to a new JSON file")
    args = parser.parse_args()
    if (
        args.windows < 2
        or args.windows % 2
        or min(args.warmups, args.min_ms, args.hard_abort_temp_c) < 1
    ):
        parser.error(
            "need even windows >= 2 and positive warmups, min-ms and thermal limit"
        )
    if args.min_free_mib < 1 or any(
        pid < 1 or pid == os.getpid() for pid in args.allow_process_pid
    ):
        parser.error("need positive free MiB and positive external PIDs")
    args.allow_process_pid = sorted(set(args.allow_process_pid))
    if args.expected_uuid is not None and not shared.valid_uuid(args.expected_uuid):
        parser.error("need a full GPU UUID")
    if not args.dry_run:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not args.expected_uuid or not (
            visible.isdecimal() or visible == args.expected_uuid
        ):
            parser.error("pin --expected-uuid and expose only its UUID or one index")
    return args


def plan(shape):
    """Map each arm to all its launches, including the unmodified S12 prefix."""
    split = 3 if shape == PROBE else audit.tail_tiles(shape)
    arms = {name: audit.launches(shape, name) for name in CONTROLS}
    pairs = []
    for name in audit.KERNELS:
        if name in CONTROLS or (name == audit.TAIL and not split):
            continue
        controls = CONTROLS[1:] if "lora" in name else CONTROLS[:1]
        for control in controls:
            bias = control == audit.LIVE_BIAS
            label = name + ("+bias" if bias else "")
            arms[label] = audit.launches(shape, name, bias=bias, split=split)
            pairs.append((control, label))
    return {"shape": shape, "split_tiles": split, "launches": arms, "pairs": pairs}


@contextmanager
def load_kernels(driver, path, report):
    import torch

    torch.cuda.current_stream()
    module = ct.c_void_p()
    shared.cuda(driver.cuModuleLoad, ct.byref(module), os.fsencode(path))
    try:
        functions = {}
        occupancy = report["runtime_ctas_per_sm"] = {}
        for name, tile in audit.KERNELS.items():
            func, count = ct.c_void_p(), ct.c_int()
            shared.cuda(
                driver.cuModuleGetFunction, ct.byref(func), module, name.encode()
            )
            shared.cuda(
                driver.cuOccupancyMaxActiveBlocksPerMultiprocessor,
                ct.byref(count),
                func,
                256,
                ct.c_size_t(tile.smem),
            )
            if count.value <= 0:
                raise RuntimeError(f"no active blocks: {name}")
            functions[name], occupancy[name] = func, count.value
        yield functions
    finally:
        shared.cuda(driver.cuModuleUnload, module)


def bind(driver, functions, shape, launches, operands, bias, out, stream):
    """Keep the 18 ABI values and tensor storage alive across every timed batch."""
    a, b, sa, sb, hidden, up = operands
    m, n, k = shape
    mp = a.size(0)
    rank = hidden.size(1) if "lora" in launches[-1][0] else 0
    params = [
        *(ct.c_void_p(t.data_ptr()) for t in (a, b, sa, sb)),
        ct.c_void_p(bias.data_ptr() if bias is not None else 0),
        ct.c_void_p(out.data_ptr()),
        *(ct.c_int(i) for i in (m, n, k, mp, n, k, mp // 32, n // 32, k // 32)),
        ct.c_void_p(hidden.data_ptr() if rank else 0),
        ct.c_void_p(up.data_ptr() if rank else 0),
        ct.c_int(rank),
    ]
    argv = (ct.c_void_p * 18)(*(ct.addressof(p) for p in params))
    calls = [
        (
            functions[name],
            grid,
            1,
            1,
            256,
            1,
            1,
            audit.KERNELS[name].smem,
            ct.c_void_p(stream),
            argv,
            None,
        )
        for name, grid in launches
    ]

    def invoke(_keep_alive=(params, operands, bias)):
        for call in calls:
            shared.cuda(driver.cuLaunchKernel, *call)
        return out

    return invoke


def check_bits(got, expected, label):
    import torch

    bits, target = got.view(torch.int16), expected.view(torch.int16)
    if not torch.equal(bits, target):
        mismatch = bits != target
        i = mismatch.any(dim=1).nonzero()[0].item()
        j = mismatch[i].nonzero()[0].item()
        raise ArithmeticError(
            f"{label} at {(i, j)}: BF16 bits {bits[i, j].item()} != {target[i, j].item()}"
        )


def verify(driver, functions, entry, rank, gate, report, *, wide=False):
    import torch

    shape = entry["shape"]
    m, n, _ = shape
    operands = ga102.inputs(shape, rank)
    a, b, sa, sb, hidden, up = operands
    bias = ((torch.arange(n, device="cuda") % 29 - 14) / 16).bfloat16()
    if wide:
        # Stress FP32 reduction order on inputs with a wide exponent range. Only live
        # HMMA is a valid bitwise anchor here, not a separately rounded delta.
        rng = torch.Generator(device="cuda").manual_seed(ga102.SEED + rank)
        for tensor in (a, b):
            tensor.random_(-128, 128, generator=rng)
        a[m:].zero_()
        for tensor in (sa, sb):
            tensor.random_(110, 134, generator=rng)
        for tensor in (hidden, up, bias):
            tensor.normal_(generator=rng)
    # Keep guard rows around the logical output, including all packed padding.
    storage = torch.full(
        (a.size(0) + 2, n), torch.nan, dtype=torch.bfloat16, device="cuda"
    )
    out = storage[1 : m + 1]
    stream = torch.cuda.current_stream().cuda_stream
    arms = {}
    for label, launches in entry["launches"].items():
        add = bias if label == audit.LIVE_BIAS or label.endswith("+bias") else None
        arms[label] = bind(
            driver, functions, shape, launches, operands, add, out, stream
        )

    gate.poll()
    checks = {}
    report["parity"].append(
        {"shape": shape, "rank": rank, "wide": wide, "checks": checks}
    )
    # The bounded inputs have exact FP32 partial sums in units of 2^-8.
    # Add bias in FP32 after LoRA and round only once as the control does.
    base = None if wide else shared.k32_reference(a, b, sa, sb)[:m]
    for control in CONTROLS:
        gate.check()
        out.fill_(torch.nan)
        anchor = arms[control]().clone()
        if not torch.isfinite(anchor).all().item():
            raise ArithmeticError(
                f"nonfinite or missing control output: {shape} {control}"
            )
        if not wide:
            ref = (
                base
                if control == audit.LIVE
                else torch.addmm(base, hidden.float(), up.float().T)
            )
            if control == audit.LIVE_BIAS:
                ref.add_(bias.float())
            check_bits(anchor, ref.bfloat16(), f"{shape} {control} vs K32")
            del ref
        checks[control] = "finite" if wide else "K32 bit_exact"
        for reference, label in entry["pairs"]:
            if reference != control:
                continue
            gate.check()
            out.fill_(torch.nan)
            check_bits(arms[label](), anchor, f"{shape} R={rank} {label} vs {control}")
            checks[label] = f"{control} bit_exact"
    if not storage[0].isnan().all().item() or not storage[m + 1 :].isnan().all().item():
        raise ArithmeticError(f"store outside logical rows: {shape} R={rank}")
    gate.poll()
    return arms


def schedule(control, test, windows):
    return [(control, test) if i % 2 == 0 else (test, control) for i in range(windows)]


def measure(entry, arms, args, gate, report):
    shape = entry["shape"]
    results = {}
    report["timings"].append({"shape": shape, "pairs": results})
    estimates = {}
    for name, invoke in arms.items():
        gate.before_burst()
        estimates[name] = shared.event_batch(invoke, args.warmups, gate) / args.warmups
    for control, test in entry["pairs"]:
        windows = []
        item = results[test] = {"control": control, "windows": windows}
        for pair in schedule(control, test, args.windows):
            samples = {}
            windows.append({"order": pair, "samples": samples})
            for name in pair:
                gate.before_burst()
                start = time.time_ns()
                batch = shared.measure(arms[name], estimates[name], args.min_ms, gate)
                estimates[name] = batch["mean_ms"]
                samples[name] = {"start_ns": start, "end_ns": time.time_ns(), **batch}
        gate.poll()
        times = {
            name: [w["samples"][name]["mean_ms"] for w in windows]
            for name in (control, test)
        }
        for name, values in times.items():
            summary = shared.aggregate(values, args.windows)
            summary["effective_tops"] = shared.effective_tops(
                shape, summary["median_ms"]
            )
            item[name] = summary
        item["paired_speedup"] = statistics.median(
            a / b for a, b in zip(times[control], times[test], strict=True)
        )
        item["stable"] = item[control]["stable"] and item[test]["stable"]


def hardware(args, report):
    with tempfile.TemporaryDirectory(prefix="jf-sm86-tail-bench-") as tmp:
        directory = Path(tmp)
        report["audit"] = audit.parse(*audit.compile_cubin(directory))
        path = directory / "audit.cubin"
        report["cubin_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        driver, report["device"] = ga102.preflight(args, report)
        import torch

        gate = ga102.thermal_gate(args, report)
        with load_kernels(driver, path, report) as functions:
            for rank in PROBE_RANKS:
                verify(driver, functions, report["probe"], rank, gate, report)
            verify(
                driver, functions, report["probe"], args.rank, gate, report, wide=True
            )
            validated = []
            for entry in report["plan"]:
                ga102.check_processes(args, report)
                validated.append(
                    verify(driver, functions, entry, args.rank, gate, report)
                )
            for entry, arms in zip(report["plan"], validated, strict=True):
                ga102.check_processes(args, report)
                measure(entry, arms, args, gate, report)
            ga102.check_processes(args, report)
            report["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            report["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20


def main():
    args = arguments()
    report = {
        "dry_run": args.dry_run,
        "target": "GA102 SM86 82 SM",
        "opt": 3,
        "expected_uuid": args.expected_uuid,
        "preflight": {
            "requested_pids": args.allow_process_pid,
            "min_free_mib": args.min_free_mib,
            "allowed_processes": [],
        },
        "process_checks": [],
        "warnings": [],
        "shapes_preset": args.shapes_preset,
        "shapes": PRESETS[args.shapes_preset],
        "probe": plan(PROBE),
        "probe_ranks": PROBE_RANKS,
        "seed": ga102.SEED,
        "rank": args.rank,
        "warmups": args.warmups,
        "windows": args.windows,
        "min_ms": args.min_ms,
        "hard_abort_temp_c": args.hard_abort_temp_c,
        "schedule": "AB/BA",
        "order": schedule("A", "B", args.windows),
        "smem_bytes": {name: t.smem for name, t in audit.KERNELS.items()},
        "plan": [plan(s) for s in PRESETS[args.shapes_preset]],
        "parity": [],
        "timings": [],
    }
    with args.json.open("x") if args.json else nullcontext(sys.stdout) as stream:
        try:
            report["cpu"] = audit.cpu_check()
            if args.dry_run:
                report["status"] = "plan_only"
            else:
                hardware(args, report)
                stable = all(
                    p["stable"] for t in report["timings"] for p in t["pairs"].values()
                )
                report["status"] = "ok" if stable else "unstable"
        except Exception as exc:
            report.update(status="failed", error=str(exc))
            raise
        finally:
            print(json.dumps(report, indent=2, allow_nan=False), file=stream)
    return 5 if report["status"] == "unstable" else 0


if __name__ == "__main__":
    raise SystemExit(main())
