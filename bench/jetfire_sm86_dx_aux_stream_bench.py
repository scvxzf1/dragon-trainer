"""W11 P0-1B GA102 dX chain. --dry-run needs neither torch nor a GPU.

For hardware, expose one idle GPU by full UUID and pass that same
--expected-uuid. Repeat --allow-process-pid for each permitted resident.
The benchmark opts into JETFIRE_DX_PREFETCH only in its own process.

Shapes are dX (M,N,K): dY[M,K] @ W[K,N]. The S12 kernel consumes W.T[N,K],
FP32 dY scales and E8M0 weight scales. Each layer has independent packed
inputs. No quantization, activation backward, LoRA or split tail is timed.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import random
import statistics
import sys
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import jetfire_sm75_t10_accept as shared
from bench import jetfire_sm86_magic_bias as ga102

CUBIN = Path(
    "/home/scv/.cache/torch_extensions/py313_cu130/dragon_jetfire_cuda_583b04c2265f/"  # guard-ok: W11 pins this cached cubin
    "jetfire_kernels_583b04c2265f_sm86.cubin"
)
TR, GEMM = "jf_tr_64x64_u8", "jf_aligned_fp_s12"
SMEM = 3 * (128 + 128) * 64
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
MIB = 1 << 20
SEED, WARMUPS, ROUNDS = 1101, 3, 8
ARMS = ("A", "B_default", "B_high", "C")
# Reverse layer and operation order, including the transition across layers.
SHAPES = {
    "moss": {"down": (4160, 8192, 3072), "up": (4160, 3072, 16384), "attn": (4160, 3072, 3072)},
    "anima": {"down": (4200, 8192, 2048), "up": (4200, 2048, 8192), "qkv": (4200, 2048, 6144)},
}


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--expected-uuid")
    parser.add_argument("--allow-process-pid", type=int, action="append", default=[])
    parser.add_argument("--json", type=Path, nargs="?", const=Path("-"), help="new file or '-' for stdout")
    parser.add_argument("--layers", type=int, default=12, metavar="1..42")
    args = parser.parse_args(argv)
    if not 1 <= args.layers <= 42:
        parser.error("expected 1..42 layers")
    if any(pid <= 0 or pid == os.getpid() for pid in args.allow_process_pid):
        parser.error("expected positive external PIDs")
    args.allow_process_pid = sorted(set(args.allow_process_pid))
    if args.expected_uuid is not None and not shared.valid_uuid(args.expected_uuid):
        parser.error("expected a full GPU UUID")
    if not args.dry_run:
        visible = os.getenv("CUDA_VISIBLE_DEVICES", "")
        if not args.expected_uuid or not (visible == args.expected_uuid or visible.isdecimal()):
            parser.error("pin --expected-uuid and expose only that GPU by UUID or index")
    return args


def layout(m, n, k):
    mp = (m + 31) // 32 * 32
    if mp < 128 or n % 128 or k < 128 or k % 64:
        raise ValueError(f"ineligible S12 shape: {(m, n, k)}")
    return {
        "dims": (m, n, k, mp, n, k, mp // 32, n // 32, k // 32),
        "tr_grid": ((n + 63) // 64, (k + 63) // 64),
        "gemm_grid": (((m + 127) // 128) * (n // 128), 1),
        "w_bytes": k * n + (k // 32) * (n // 32),
        "dy_bytes": mp * k + 4 * (mp // 32) * (k // 32),
        "dx_bytes": 2 * m * n,
    }


def plan(shapes, layers):
    ops = {name: layout(*shape) for name, shape in shapes.items()}
    resident = layers * sum(op["w_bytes"] for op in ops.values())
    scratch = 2 * max(op["w_bytes"] for op in ops.values())
    # Reference dX clones coexist with all candidate outputs during parity only.
    peak = 2 * resident + scratch + layers * sum(
        op["dy_bytes"] + 2 * op["dx_bytes"] for op in ops.values()
    )
    return {
        "ops": ops, "matrices": len(ops) * layers, "scratch_bytes": scratch,
        "c_resident_bytes": resident, "gate_payload_mib": math.ceil(peak / MIB),
    }


def schedule():
    """Two shuffled Latin squares balance arm positions over eight rounds."""
    rng = random.Random(SEED)
    orders = []
    row = rng.sample(ARMS, len(ARMS))
    for base in (row, row[::-1]):
        orders.extend(base[i:] + base[:i] for i in range(len(base)))
    rng.shuffle(orders)
    return orders


@contextmanager
def kernels(driver):
    import torch

    torch.cuda.current_stream()
    module = ct.c_void_p()
    shared.cuda(driver.cuModuleLoad, ct.byref(module), os.fsencode(CUBIN))
    try:
        funcs = {}
        for name in (TR, GEMM):
            func = ct.c_void_p()
            shared.cuda(driver.cuModuleGetFunction, ct.byref(func), module, name.encode())
            funcs[name] = func
        shared.cuda(driver.cuFuncSetAttribute, funcs[GEMM], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, SMEM)
        yield funcs
    finally:
        try:
            torch.cuda.synchronize()
        finally:
            shared.cuda(driver.cuModuleUnload, module)


def bind(driver, func, grid, args, smem=0):
    """Keep the ABI storage live. Only the GEMM B and SB pointers change."""
    import torch

    params = [
        ct.c_int(x) if isinstance(x, int) else ct.c_void_p(None if x is None else x.data_ptr())
        for x in args
    ]
    argv = (ct.c_void_p * len(params))(*(ct.addressof(p) for p in params))

    def launch(pair=None):
        if pair is not None:
            params[1].value, params[3].value = pair[0].data_ptr(), pair[1].data_ptr()
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        shared.cuda(driver.cuLaunchKernel, func, *grid, 1, 256, 1, 1, smem, stream, argv, None)

    return launch


@dataclass(slots=True)
class Job:
    key: tuple
    left: tuple
    source: tuple
    scratch: tuple
    resident: tuple
    out: object
    tr: Callable
    gemm: Callable

    def transpose(self, codes, scales, *, e8m0):
        if not e8m0 or codes is not self.source[0] or scales is not self.source[1]:
            raise ValueError("unexpected transpose binding")
        self.tr()
        return self.scratch


def bind_job(driver, funcs, key, spec, left, source, scratch, resident, out):
    dy, sa = left
    _, n, k = spec["dims"][:3]
    tr = bind(driver, funcs[TR], spec["tr_grid"], (*source, *scratch, k, n, k // 32, n // 32))
    gemm = bind(
        driver, funcs[GEMM], spec["gemm_grid"],
        (dy, None, sa, None, None, out, *spec["dims"], None, None, 0), SMEM,
    )
    return Job(key, left, source, scratch, resident, out, tr, gemm)


def make_chain(driver, funcs, family, layers):
    import torch

    specs = SHAPES[family]
    generator = torch.Generator(device="cuda").manual_seed(SEED)

    def draw(shape, lo=-127, hi=128, dtype=torch.int8):
        return torch.randint(lo, hi, shape, dtype=dtype, device="cuda", generator=generator)

    capacity = max(n * k for _, n, k in specs.values())
    buffers = [
        (torch.empty(capacity, device="cuda", dtype=torch.int8),
         torch.empty(capacity // 1024, device="cuda", dtype=torch.uint8))
        for _ in range(2)
    ]
    chain = []
    for layer in reversed(range(layers)):
        for name, (m, n, k) in specs.items():
            spec = layout(m, n, k)
            mp = spec["dims"][3]
            dy = draw((mp, k))
            dy[m:].zero_()
            sa = torch.rand((mp // 32, k // 32), device="cuda", generator=generator, dtype=torch.float32)
            left = (dy, sa.mul_(0.01))
            source = (draw((k, n)), draw((k // 32, n // 32), 116, 124, torch.uint8))
            # Independent transpose for C, outside events. No reuse across weights.
            resident = tuple(t.t().contiguous() for t in source)
            buf, sbuf = buffers[len(chain) % 2]
            scratch = (buf[:n * k].view(n, k), sbuf[:n * k // 1024].view(n // 32, k // 32))
            out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
            chain.append(bind_job(driver, funcs, (layer, name), spec, left, source, scratch, resident, out))
    return chain


def run_chain(chain, arm, compute, schedulers):
    if arm == "C":
        for job in chain:
            job.gemm(job.resident)
        return
    if arm == "A" or not schedulers:  # Single-layer control has no lookahead.
        for job in chain:
            job.tr()
            job.gemm(job.scratch)
        return

    scheduler = schedulers[arm]

    def submit(job):
        if not scheduler.prefetch(
            job.key, *job.source, e8m0=True, transpose_fn=job.transpose, compute_stream=compute,
        ):
            raise RuntimeError(f"{arm} prefetch bypassed at {job.key}")

    def unexpected_miss():
        raise RuntimeError(f"{arm} fell back to serial execution")

    submit(chain[0])
    for i, job in enumerate(chain):
        # Ready(i+1) follows GEMM(i-1), the previous reader of the same
        # ping-pong buffer. It must precede GEMM(i) to permit overlap.
        if i + 1 < len(chain):
            submit(chain[i + 1])
        q, s, hit = scheduler.take(job.key, compute, fallback_fn=unexpected_miss)
        if not hit:
            raise RuntimeError(f"missing {job.key}")
        job.gemm((q, s))


def verify(chain, compute, schedulers):
    """Compare every BF16 bit after whole chains, with no mid-chain host fences."""
    import torch

    for job in chain:
        job.out.fill_(float("nan"))
    run_chain(chain, "A", compute, schedulers)
    reference = [job.out.clone().view(torch.int16) for job in chain]
    checks = {}
    for arm in ARMS[1:]:
        for job in chain:
            job.out.zero_()
        run_chain(chain, arm, compute, schedulers)
        for job, expected in zip(chain, reference, strict=True):
            if not torch.equal(job.out.view(torch.int16), expected):
                raise RuntimeError(f"bitwise mismatch: {arm} vs A at {job.key}")
        checks[arm] = len(reference)
    return {"bitwise_equal": True, "reference": "A", "tensors_checked": checks}


def summarize(samples, layers):
    medians = {arm: statistics.median(values) for arm, values in samples.items()}
    gap = medians["A"] - medians["C"]
    results = {}
    for arm, values in samples.items():
        total = medians[arm]
        q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
        result = results[arm] = {
            "samples_us": values, "total_us": total, "layer_us": total / layers,
            "speedup_vs_A": medians["A"] / total, "iqr_pct": 100 * (q3 - q1) / total,
        }
        if arm.startswith("B"):
            # Keep slowdowns and values above 100%. A nonpositive baseline
            # makes the fraction uninterpretable, even for noise-free B.
            hidden = (medians["A"] - total) / gap if gap > 0 and layers > 1 else None
            result.update(hidden_fraction=hidden, hidden_pct=None if hidden is None else 100 * hidden)
    return {"serial_transpose_us": gap, "arms": results}


def measure(chain, compute, schedulers, args, report, gate):
    import torch

    for _ in range(WARMUPS):
        gate.before_burst()
        for arm in ARMS:
            run_chain(chain, arm, compute, schedulers)
        compute.synchronize()
    samples = {arm: [] for arm in ARMS}
    temperatures = []
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(compute)
    end.record(compute)
    end.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for order in report["orders"]:
        ga102.check_processes(args, report)
        gate.before_burst()
        before = report["telemetry"][-1]["temp_c"]
        for arm in order:
            begin.record(compute)
            run_chain(chain, arm, compute, schedulers)
            end.record(compute)
            end.synchronize()
            elapsed = begin.elapsed_time(end) * 1000
            if not 0 < elapsed < math.inf:
                raise RuntimeError(f"invalid {arm} timing: {elapsed}")
            samples[arm].append(elapsed)
        gate.poll()
        temperatures.append((before, report["telemetry"][-1]["temp_c"]))
    result = summarize(samples, args.layers)
    result["round_temp_c_before_after"] = temperatures
    result["schedulers"] = {arm: sched.stats() for arm, sched in schedulers.items()}
    if result["serial_transpose_us"] <= 0:
        report["warnings"].append(f"{chain[0].key}: A <= C, hidden fraction undefined")
    return result


def run_family(driver, funcs, family, phase, args, report, gate):
    import torch

    from library.quantization.jetfire_dx_prefetch import DxPrefetchScheduler

    compute = torch.cuda.current_stream()
    schedulers = {}
    if args.layers > 1:
        for arm, priority in (("B_default", 0), ("B_high", -1)):
            aux = torch.cuda.Stream(priority=priority)
            if aux.priority != priority:
                raise RuntimeError(f"unavailable auxiliary priority: {priority}")
            schedulers[arm] = DxPrefetchScheduler(0, aux_stream=aux)
    gate.before_burst()
    ga102.check_processes(args, report)
    torch.cuda.reset_peak_memory_stats()
    chain = make_chain(driver, funcs, family, args.layers)
    compute.synchronize()
    if phase == "parity":
        result = verify(chain, compute, schedulers)
    else:
        result = measure(chain, compute, schedulers, args, report, gate)
    compute.synchronize()
    result["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / MIB
    result["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / MIB
    gate.poll()
    ga102.check_processes(args, report)
    return result


@contextmanager
def prefetch_enabled():
    previous = os.environ.get("JETFIRE_DX_PREFETCH")
    os.environ["JETFIRE_DX_PREFETCH"] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("JETFIRE_DX_PREFETCH")
        else:
            os.environ["JETFIRE_DX_PREFETCH"] = previous


def hardware(args, report):
    report["cubin_sha256"] = hashlib.sha256(CUBIN.read_bytes()).hexdigest()
    driver, report["device"] = ga102.preflight(args, report)
    import torch

    gate = ga102.thermal_gate(args, report)
    with prefetch_enabled(), kernels(driver) as funcs:
        # Recreate each family from the same local seed. This keeps only one
        # family live and gates *both* families before any warmup or timing.
        for phase in ("parity", "timings"):
            report[phase] = {}
            for family in SHAPES:
                torch.cuda.empty_cache()
                report[phase][family] = run_family(driver, funcs, family, phase, args, report, gate)


def main(argv=None):
    args = arguments(argv)
    plans = {family: plan(specs, args.layers) for family, specs in SHAPES.items()}
    args.min_free_mib = max(p["gate_payload_mib"] for p in plans.values()) + 2048
    args.hard_abort_temp_c = 82
    report = {
        "dry_run": args.dry_run, "target": "GA102 SM86 82 SM", "expected_uuid": args.expected_uuid,
        "layers": args.layers, "plans": plans, "cubin": str(CUBIN), "kernels": [TR, GEMM],
        "block_threads": 256, "gemm_smem": SMEM, "seed": SEED,
        "arms": {"A": "serial", "B_default": "aux priority 0", "B_high": "aux priority -1", "C": "resident"},
        "prefetch": args.layers > 1, "warmups": WARMUPS, "rounds": ROUNDS, "orders": schedule(),
        "aggregation": "median chain us, inclusive IQR / median, hidden_fraction=(A-B)/(A-C)",
        "peak_scope": "per family and phase, including resident C and two shared A/B scratch slots",
        "preflight": {"requested_pids": args.allow_process_pid, "min_free_mib": args.min_free_mib},
        "hard_abort_temp_c": args.hard_abort_temp_c, "process_checks": [], "warnings": [],
    }
    if args.layers == 1:
        report["warnings"].append("Single layer: both B arms execute A without prefetch")
    output = args.json.open("x", encoding="utf-8") if args.json and args.json != Path("-") else nullcontext(sys.stdout)
    with output as stream:
        try:
            if args.dry_run:
                report["status"] = "plan_only"
            else:
                hardware(args, report)
                report["status"] = "complete"
        except Exception as exc:
            report.update(status="failed", error=str(exc))
            raise
        finally:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
