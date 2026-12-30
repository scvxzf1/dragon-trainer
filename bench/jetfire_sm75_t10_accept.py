"""Tesla T10 Jetfire microbenchmark. Use --dry-run for a CPU-only plan.

For hardware, set CUDA_VISIBLE_DEVICES to one physical index or full GPU UUID.
Optionally pin --expected-uuid and --expected-pci-bus-id. The output directory
must be new. SM86 is a regression run of the same compute_75 PTX, never T10
acceptance. No production extension or cubin is built, loaded or changed.

Exit status: 0 pass, 2 CLI/preflight, 3 build/load, 4 numerical mismatch,
5 unstable timing, 6 execution/telemetry/I/O failure. Power is an annotation.
"""

from __future__ import annotations

import argparse
import csv
import ctypes as ct
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.quantization.audit_sm75_cubin import CSRC, LAUNCHES

SHAPES = (
    (4608, 16384, 3072),
    (4608, 3072, 3072),
    (4608, 3072, 8192),
    (4200, 3072, 3072),
    (544, 3072, 3072),
    (4589, 16384, 3072),
    (4573, 16384, 3072),
)
KERNELS = {
    "P": "jf_sm75_e8_e8_fp16",
    "L": "jf_sm75_e8_fp16_lora",
    "B0": "jf_sm75_e8_bf16",
    **{arm: f"jf_sm75_candidate_{arm.lower()}" for arm in "ABCD"},
}
BF16 = ("B0", "A", "B", "C", "D")
ARMS = ("P", "L", "U", "F", *BF16)
WARMUPS, WINDOWS, MIN_MS = 30, 20, 500
MAX_IQR_RATIO = 0.05
TDP_W, TDP_MARK_W = 150, 150 * 0.95
SEED = 75


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dry-run", "--plan-only", action="store_true", help="no driver, tools or files")
    parser.add_argument("--allow-sm86", action="store_true", help="also permit GA102 regression")
    parser.add_argument("--expected-uuid", help="full GPU-... UUID")
    parser.add_argument("--expected-pci-bus-id", help="e.g. 0000:41:00.0")
    parser.add_argument("--out-dir", "--output-dir", type=Path, default=Path(f"jetfire-t10-{time.time_ns()}"))
    parser.add_argument("--rank", type=int, default=32, help="shared FP16 LoRA rank (1..64)")
    args = parser.parse_args(argv)
    if not 1 <= args.rank <= 64:
        parser.error("--rank must be in 1..64")
    if args.expected_uuid is not None and not valid_uuid(args.expected_uuid):
        parser.error("invalid --expected-uuid")
    if args.expected_pci_bus_id is not None:
        try:
            pci_id(args.expected_pci_bus_id)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def shape_plan(shape, sm_count=56):
    m, n, k = shape
    mp = max(128, (m + 31) // 32 * 32)
    rows = (mp + 127) // 128
    grids = {}
    for bn in (128, 64):
        ctas = rows * (n // bn)
        grids[bn] = {
            "ctas": ctas,
            "waves": {i: math.ceil(ctas / (sm_count * i)) for i in (1, 2, 3)},
            "remainder": {i: ctas % (sm_count * i) for i in (1, 2, 3)},
        }
    return {"M": m, "N": n, "K": k, "Mp": mp, "slide": rows * 128 - mp, "crop": mp - m, "grids": grids}


def rotated(items, index):
    offset = index % len(items)
    order = items[offset:] + items[:offset]
    return order[::-1] if index % 2 else order


def schedule():
    """Two samples per arm per round. Reverse the pairs and rotate the BF16 grid."""
    for rnd in range(WINDOWS // 2):
        for group in rotated((("P", "F"), ("L", "U"), BF16), rnd):
            if group == BF16:
                for window in (2 * rnd, 2 * rnd + 1):
                    yield from ((window, arm) for arm in rotated(group, window))
            else:
                a, b = group if rnd % 2 == 0 else group[::-1]
                for pos, arm in enumerate((a, b, b, a)):
                    yield 2 * rnd + pos // 2, arm


def decode_e8m0(scales):
    import torch

    bits = scales.int() << 23
    return (bits | ((scales == 255).int() << 22)).view(torch.float32)


def dense(codes, scales):
    block = decode_e8m0(scales)
    return (codes.view(block.size(0), 32, block.size(1), 32) * block[:, None, :, None]).reshape_as(codes)


def k32_reference(a, b, sa, sb, *, hidden=None, up=None):
    """INT8 [Mp,K] @ [N,K].T with a separate E8M0 product for each K32 dot.

    Return FP32 before final narrowing. LoRA inputs, when present, cover
    logical M only. No [M,N,K/32] intermediates are materialized.
    """
    import torch

    mp, k = a.shape
    n = b.size(0)
    if (
        mp % 32
        or n % 32
        or k % 32
        or b.size(1) != k
        or sa.shape != (mp // 32, k // 32)
        or sb.shape != (n // 32, k // 32)
        or (hidden is None) != (up is None)
    ):
        raise ValueError("expected aligned K32 operands, block scales and paired LoRA inputs")
    left, right = decode_e8m0(sa), decode_e8m0(sb)
    acc = torch.zeros((mp, n), device=a.device, dtype=torch.float32)
    tiles = acc.view(mp // 32, 32, n // 32, 32)
    for i, start in enumerate(range(0, k, 32)):
        x = a[:, start : start + 32].contiguous()
        w = b[:, start : start + 32].contiguous()
        dot = torch._int_mm(x, w.T)
        scale = left[:, i, None] * right[None, :, i]
        tiles.addcmul_(dot.view_as(tiles), scale[:, None, :, None])
    if hidden is not None:
        acc = acc[: hidden.size(0)]
        if hidden.is_cuda:
            delta = torch.mm(hidden, up.T, out_dtype=torch.float32)
        else:
            delta = torch.mm(hidden.float(), up.float().T)
        acc.add_(delta)
    return acc


def check_k32():
    import torch

    a = torch.ones((32, 64), dtype=torch.int8, device="cpu")
    b = a.clone()
    b[:, 32:] = -1
    sa = torch.tensor([[127, 128]], dtype=torch.uint8, device="cpu")
    sb = torch.tensor([[127, 128]], dtype=torch.uint8, device="cpu")
    got = k32_reference(a, b, sa, sb)
    naive = torch._int_mm(a, b.T)
    if not torch.equal(got, torch.full_like(got, -96)) or naive.any():
        raise ArithmeticError("K32 cancellation check failed")
    return "K32=-96 single-K=0"


def dry_run(args):
    print(
        f"CPU dry-run | {check_k32()} | rank={args.rank} | {WARMUPS} warmups | "
        f"{WINDOWS} windows >= {MIN_MS} ms/arm | IQR/median <= {MAX_IQR_RATIO:.0%}"
    )
    print(
        f"T10 {TDP_W} W x 95% = {TDP_MARK_W} W throttle marker | 56 SM estimates, "
        "waves/remainders at 1/2/3 CTAs per SM"
    )
    print("P/F base FP16, L/U LoRA FP16: ABBA/BAAB | B0/A/B/C/D BF16: rotated/reversed")
    order = list(schedule())
    for arm in ARMS:
        if [i for i, name in order if name == arm] != list(range(WINDOWS)):
            raise ValueError(f"incomplete schedule for {arm}")
    print(f"{len(SHAPES)} shapes x {len(ARMS)} arms x {WINDOWS} windows = {len(order) * len(SHAPES)} samples")
    print("U=K32 torch._int_mm + dequant + ATen LoRA | F=native cuBLAS FP16")
    for arm, name in KERNELS.items():
        spec = LAUNCHES[name]
        print(f"{arm}={name} BN={spec.bn} BK={spec.bk} threads={spec.threads} smem={spec.dynamic_smem}")
    for shape in SHAPES:
        plan = shape_plan(shape)
        grids = plan.pop("grids")
        print(" ".join(f"{key}={value}" for key, value in plan.items()), "arms=" + ",".join(ARMS))
        for bn, grid in grids.items():
            arms = ",".join(key for key, name in KERNELS.items() if LAUNCHES[name].bn == bn)
            print(
                f"  {arms} BN={bn} CTAs={grid['ctas']} waves={list(grid['waves'].values())} "
                f"remainders={list(grid['remainder'].values())}"
            )


def valid_uuid(value):
    return re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", value)


def pci_id(value):
    match = re.fullmatch(r"([0-9a-fA-F]{4,8}):([\da-fA-F]{2}):([\da-fA-F]{2})\.([0-7])", value)
    if not match:
        raise ValueError(f"invalid PCI bus ID {value!r}")
    return tuple(int(part, 16) for part in match.groups())


def run_tool(*command, timeout=10):
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"{command[0]} exited {result.returncode}: {result.stderr or result.stdout}")
    return (result.stdout + result.stderr).strip()


def smi(device, fields):
    raw = run_tool(
        "nvidia-smi", "-i", device, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"
    )
    (row,) = csv.reader(raw.splitlines(), skipinitialspace=True)
    return dict(zip(fields, row, strict=True))


def check_idle(device):
    row = smi(device, ("utilization.gpu", "memory.used", "memory.free"))
    procs = run_tool("nvidia-smi", "-i", device, "--query-compute-apps=pid", "--format=csv,noheader,nounits")
    others = [int(pid) for pid in procs.splitlines() if int(pid) != os.getpid()]
    util, used, free = map(int, row.values())
    if others or not 0 <= util <= 5 or not 0 <= used <= 1024 or free < 8192:
        raise RuntimeError(f"GPU is not idle: {row}, other compute PIDs={others}")
    return row


def cuda(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} failed with CUresult={status}")


def driver_identity(driver):
    device = ct.c_int()
    raw_uuid = (ct.c_ubyte * 16)()
    bus = ct.create_string_buffer(32)
    cuda(driver.cuInit, 0)
    cuda(driver.cuDeviceGet, ct.byref(device), 0)
    cuda(driver.cuDeviceGetUuid, ct.byref(raw_uuid), device)
    cuda(driver.cuDeviceGetPCIBusId, bus, len(bus), device)
    return "GPU-" + str(uuid.UUID(bytes=bytes(raw_uuid))), bus.value.decode()


def preflight(args):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not (re.fullmatch(r"0|[1-9][0-9]*", visible) or valid_uuid(visible)):
        raise ValueError("require CUDA_VISIBLE_DEVICES=<single index or full GPU UUID>")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    info = smi(
        visible,
        (
            "index",
            "uuid",
            "pci.bus_id",
            "name",
            "compute_cap",
            "memory.total",
            "power.limit",
            "driver_version",
        ),
    )
    gpu = info["uuid"]
    if not valid_uuid(gpu) or visible.lower() not in (info["index"], gpu.lower()):
        raise ValueError("nvidia-smi selection differs from CUDA_VISIBLE_DEVICES")
    if args.expected_uuid and gpu.lower() != args.expected_uuid.lower():
        raise ValueError(f"unexpected UUID {gpu}")
    bus = pci_id(info["pci.bus_id"])
    if args.expected_pci_bus_id and bus != pci_id(args.expected_pci_bus_id):
        raise ValueError(f"unexpected PCI bus ID {info['pci.bus_id']}")
    cap = tuple(map(int, info["compute_cap"].split(".")))
    if cap != (7, 5) and not (args.allow_sm86 and cap == (8, 6)):
        raise ValueError(f"unexpected capability {cap} (SM86 requires --allow-sm86)")
    info["idle"] = check_idle(gpu)

    import torch

    driver = ct.CDLL("libcuda.so.1")
    actual_uuid, actual_bus = driver_identity(driver)
    if actual_uuid.lower() != gpu.lower() or pci_id(actual_bus) != bus:
        raise ValueError(f"cuda:0 identity mismatch: {actual_uuid} {actual_bus}")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != cap:
        raise ValueError("CUDA device count or capability differs from nvidia-smi")
    info.update(
        visible=visible,
        cuda_uuid=actual_uuid,
        cuda_bus=actual_bus,
        sm_count=torch.cuda.get_device_properties(0).multi_processor_count,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        python=sys.version,
        mode="T10" if cap == (7, 5) and "T10" in info["name"] else "regression",
    )
    return driver, info


TELEMETRY = (
    "power.draw",
    "power.limit",
    "temperature.gpu",
    "clocks.sm",
    "clocks.mem",
    "utilization.gpu",
    "memory.used",
)


@contextmanager
def telemetry(directory, gpu, report):
    stop = threading.Event()
    stats = report["telemetry"] = {"samples": 0, "tdp_w": TDP_W, "marker_w": TDP_MARK_W, "marked": 0}

    def check():
        if "error" in stats:
            raise RuntimeError(f"telemetry failed: {stats['error']}")

    def sample():
        row = smi(gpu, TELEMETRY)
        power = float(row["power.draw"])
        if not math.isfinite(power) or power < 0:
            raise ValueError("invalid power.draw")
        marked = power >= TDP_MARK_W
        writer.writerow([time.time_ns(), gpu, *row.values(), int(marked)])
        stream.flush()
        stats["samples"] += 1
        stats["marked"] += int(marked)

    def poll():
        try:
            while not stop.wait(0.25):
                sample()
        except Exception as exc:  # noqa: BLE001 - surface worker failures on the benchmark thread
            stats["error"] = str(exc)

    with (directory / "telemetry.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "time_ns",
                "uuid",
                "power_w",
                "limit_w",
                "temp_c",
                "sm_mhz",
                "mem_mhz",
                "util_pct",
                "used_mib",
                "t10_throttle_marker_142.5w",
            ]
        )
        sample()
        thread = threading.Thread(target=poll, name="t10-telemetry")
        thread.start()
        try:
            yield check
        finally:
            stop.set()
            thread.join()
        check()


def build_audit(directory, cap, report):
    from library.quantization import _jetfire_cuda_ops as ops

    tools = report["toolchain"] = {}
    for key, find in (("nvcc", ops._find_nvcc), ("ptxas", ops._find_ptxas)):
        path = find()
        if not path:
            raise FileNotFoundError(key)
        tools[key] = {"path": path, "version": run_tool(path, "--version")}
    nvcc, ptxas = tools["nvcc"]["path"], tools["ptxas"]["path"]
    host = Path(nvcc).with_name("x86_64-conda-linux-gnu-g++")
    ccbin = ("-ccbin", host) if os.access(host, os.X_OK) else ()
    source, ptx, cubin = (directory / f"audit.{suffix}" for suffix in ("cu", "ptx", "cubin"))
    lines = ['#include "jetfire_sm75_gemm.cuh"']
    for name in KERNELS.values():
        spec = LAUNCHES[name]
        lines.append(f"static_assert({name}_smem_bytes == {spec.dynamic_smem});")
        lines.append(f"static_assert({name}_threads == {spec.threads});")
    source.write_text("\n".join(lines) + "\n")
    # __CUDA_ARCH__ == 750 guards both the entry points and their MMA primitives.
    # For GA102 only the assembler target changes. Do not use the production cache.
    arch = "sm_" + cap.replace(".", "")
    report.update(ptx_target="compute_75", cubin_target=arch, source_digest=ops._source_digest())
    run_tool(
        nvcc,
        *ccbin,
        "-std=c++17",
        "-O3",
        "-arch=compute_75",
        "-code=compute_75",
        "-ptx",
        "-I",
        CSRC,
        source,
        "-o",
        ptx,
        timeout=120,
    )
    log = run_tool(ptxas, f"-arch={arch}", "-O3", "-v", ptx, "-o", cubin, timeout=120)
    (directory / "ptxas.log").write_text(log)
    return cubin


@contextmanager
def audit_module(driver, cubin, report):
    import torch

    torch.cuda.set_device(0)
    torch.cuda.current_stream()  # Establish the primary context used by ATen.
    module = ct.c_void_p()
    cuda(driver.cuModuleLoad, ct.byref(module), os.fsencode(cubin))
    try:
        functions, occupancy = {}, {}
        for arm, name in KERNELS.items():
            func, count = ct.c_void_p(), ct.c_int()
            cuda(driver.cuModuleGetFunction, ct.byref(func), module, name.encode())
            spec = LAUNCHES[name]
            cuda(
                driver.cuOccupancyMaxActiveBlocksPerMultiprocessor,
                ct.byref(count),
                func,
                spec.threads,
                ct.c_size_t(spec.dynamic_smem),
            )
            if count.value < 1:
                raise RuntimeError(f"{name} has no resident CTAs")
            functions[arm], occupancy[arm] = func, count.value
        report.update(kernels=KERNELS, ctas_per_sm=occupancy)
        yield functions
    finally:
        cuda(driver.cuModuleUnload, module)


def bind_kernel(driver, func, arm, shape, operands, output, hidden, up, stream):
    """Bind the complete jf_aligned ABI once, outside the measured loop."""
    m, n, k = shape
    mp = operands[0].size(0)
    spec = LAUNCHES[KERNELS[arm]]
    grid = ((mp + 127) // 128) * (n // spec.bn)
    lora = arm == "L"
    args = [
        *(ct.c_void_p(x.data_ptr()) for x in operands),
        ct.c_void_p(),
        ct.c_void_p(output.data_ptr()),
        *(ct.c_int(v) for v in (m, n, k, mp, n, k, mp // 32, n // 32, k // 32)),
        ct.c_void_p(hidden.data_ptr() if lora else 0),
        ct.c_void_p(up.data_ptr() if lora else 0),
        ct.c_int(hidden.size(1) if lora else 0),
    ]
    params = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))
    launch = (func, grid, 1, 1, spec.threads, 1, 1, spec.dynamic_smem, ct.c_void_p(stream), params, None)

    def invoke(_keep_alive=(args, operands, hidden, up)):
        cuda(driver.cuLaunchKernel, *launch)
        return output

    return invoke


def make_arms(driver, functions, shape, rank):
    import torch

    m, n, k = shape
    mp = shape_plan(shape)["Mp"]
    rng = torch.Generator(device="cuda").manual_seed(SEED)

    def integers(rows, cols, low=-7, high=8, dtype=torch.int8):
        return torch.randint(low, high, (rows, cols), device="cuda", generator=rng, dtype=dtype)

    # Dyadic values keep every sum exact in FP32 even at K=8192. Check the
    # final cast bit for bit, including the last valid rows of a sliding tile.
    a, b = integers(mp, k), integers(n, k)
    a[m:].zero_()
    sa = integers(mp // 32, k // 32, 123, 126, torch.uint8)
    sb = integers(n // 32, k // 32, 123, 126, torch.uint8)
    hidden, up = integers(m, rank).half() / 16, integers(n, rank).half() / 16
    x, w = dense(a, sa)[:m].half(), dense(b, sb).half()
    fp16 = torch.empty((m, n), device="cuda", dtype=torch.float16)
    bf16 = torch.empty_like(fp16, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream().cuda_stream
    arms = {}
    for arm, func in functions.items():
        target = bf16 if arm in BF16 else fp16
        arms[arm] = bind_kernel(driver, func, arm, shape, (a, b, sa, sb), target, hidden, up, stream)

    def unfused():
        return k32_reference(a, b, sa, sb, hidden=hidden, up=up).half()

    arms["U"] = unfused
    arms["F"] = lambda: torch.mm(x, w.T, out=fp16)
    # Reference is independent of both the header and the K32 implementation.
    base = x.float() @ w.float().T
    lora = torch.addmm(base, hidden.float(), up.float().T).half()
    references = {"base": base.half(), "bf16": base.bfloat16(), "lora": lora}
    for arm in ARMS:
        ref = references["bf16" if arm in BF16 else "lora" if arm in ("U", "L") else "base"]
        if arm in KERNELS:
            (bf16 if arm in BF16 else fp16).fill_(math.nan)
        actual = arms[arm]()
        if actual.dtype != ref.dtype or not torch.equal(actual, ref):
            error = (actual.float() - ref.float()).abs().max().item()
            raise ArithmeticError(f"reference mismatch {shape} {arm}: max_abs={error}")
    return arms


def event_batch(invoke, iterations):
    import torch

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        invoke()
    end.record()
    end.synchronize()
    elapsed = start.elapsed_time(end)
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError(f"invalid CUDA Event interval: {elapsed}")
    return elapsed


def measure(invoke, estimate_ms):
    """Accumulate timed batches, excluding inter-batch host synchronizations."""
    duration, count = 0.0, 0
    while duration < MIN_MS:
        batch = max(1, math.ceil((MIN_MS - duration) / estimate_ms))
        elapsed = event_batch(invoke, batch)
        duration += elapsed
        count += batch
        estimate_ms = elapsed / batch
    return {"iterations": count, "duration_ms": duration, "mean_ms": duration / count}


def aggregate(samples):
    if len(samples) != WINDOWS or not all(math.isfinite(x) and x > 0 for x in samples):
        raise ValueError("incomplete or invalid timing samples")
    q1, median, q3 = statistics.quantiles(samples, n=4, method="inclusive")
    ratio = (q3 - q1) / median
    return {
        "median_ms": median,
        "iqr_ms": q3 - q1,
        "iqr_over_median": ratio,
        "stable": ratio <= MAX_IQR_RATIO,
    }


def measure_shape(shape, arms, log, check):
    estimates = {}
    samples = {arm: [] for arm in ARMS}
    for arm in ARMS:
        check()
        estimates[arm] = event_batch(arms[arm], WARMUPS) / WARMUPS
    for position, (window, arm) in enumerate(schedule()):
        check()
        start = time.time_ns()
        timing = measure(arms[arm], estimates[arm])
        row = dict(
            shape=shape,
            arm=arm,
            window=window,
            position=position,
            start_ns=start,
            end_ns=time.time_ns(),
            **timing,
        )
        log.write(json.dumps(row, allow_nan=False) + "\n")
        log.flush()
        estimates[arm] = timing["mean_ms"]
        samples[arm].append(timing["mean_ms"])
    stats = {arm: aggregate(values) for arm, values in samples.items()}
    pairs = [("F", "P"), ("U", "L"), *(("B0", arm) for arm in BF16[1:])]
    ratios = {f"{ref}/{arm}": stats[ref]["median_ms"] / stats[arm]["median_ms"] for ref, arm in pairs}
    return {"arms": stats, "speedup": ratios, "stable": all(item["stable"] for item in stats.values())}


def benchmark(args, driver, info, report):
    import torch

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    report["stage"] = "build"
    cubin = build_audit(args.out_dir, info["compute_cap"], report)
    report["stage"] = "preflight"
    info["before_load"] = check_idle(info["uuid"])
    report["stage"] = "load"
    with audit_module(driver, cubin, report) as functions:
        report["stage"] = "measure"
        with (
            (args.out_dir / "windows.jsonl").open("x") as log,
            telemetry(args.out_dir, info["uuid"], report) as check,
        ):
            for shape in SHAPES:
                check()
                result = shape_plan(shape, info["sm_count"])
                report["results"].append(result)
                arms = make_arms(driver, functions, shape, args.rank)
                result["numerics"] = "exact"
                result.update(measure_shape(shape, arms, log, check))
                del arms
                print(f"{shape} stable={result['stable']} speedup={result['speedup']}", flush=True)
            report["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            report["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    report["stage"] = "complete"
    return 0 if all(row["stable"] for row in report["results"]) else 5


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    report = {
        "stage": "preflight",
        "rank": args.rank,
        "seed": SEED,
        "warmups": WARMUPS,
        "windows": WINDOWS,
        "min_ms": MIN_MS,
        "max_iqr_ratio": MAX_IQR_RATIO,
        "results": [],
        "start_ns": time.time_ns(),
    }
    created = False
    try:
        if args.dry_run:
            dry_run(args)
            return 0
        driver, info = preflight(args)
        report.update(device=info, stage="output")
        args.out_dir.mkdir(parents=True, exist_ok=False)
        created = True
        code = benchmark(args, driver, info, report)
    except ArithmeticError as exc:
        code, report["error"] = 4, str(exc)
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - CLI boundary preserves partial results
        code = {"preflight": 2, "build": 3, "load": 3}.get(report["stage"], 6)
        report["error"] = f"{type(exc).__name__}: {exc}"
    if code:
        print(report.get("error", "IQR/median exceeds 5%"), file=sys.stderr)
    if created:
        report.update(exit_code=code, end_ns=time.time_ns())
        try:
            with (args.out_dir / "summary.json").open("x") as file:
                json.dump(report, file, indent=2, allow_nan=False)
                file.write("\n")
        except (ValueError, OSError) as exc:
            print(f"summary failed: {exc}", file=sys.stderr)
            return 6
    return code


if __name__ == "__main__":
    sys.exit(main())
