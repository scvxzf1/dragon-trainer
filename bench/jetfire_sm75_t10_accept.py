"""Tesla T10 Jetfire microbenchmark. Use --dry-run for a CPU-only plan.

For hardware, set CUDA_VISIBLE_DEVICES to one physical index or full GPU UUID.
Optionally pin --expected-uuid and --expected-pci-bus-id. The output directory
must be new. SM86 is a regression run of the same compute_75 PTX, never T10
acceptance. No production extension or cubin is built, loaded or changed.

Exit status: 0 pass, 2 CLI/preflight, 3 build/load, 4 numerical mismatch,
5 unstable timing, 6 thermal abort or execution/telemetry/I/O failure.
Power is an annotation. Thermal limits are opt-in, e.g. --max-temp-c 72
--cooldown-target-c 48 --warmups 10 --windows 8 --min-ms 150.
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
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.quantization.audit_sm75_cubin import CSRC, LAUNCHES, Launch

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
# F remains native cuBLAS. F_s3 and O use three shared-memory stages.
W4_CANDIDATES = {
    "E": "jf_sm75_candidate_e",
    "F_s3": "jf_sm75_candidate_f",
    "G": "jf_sm75_candidate_g",
    "H": "jf_sm75_candidate_h",
    "I": "jf_sm75_candidate_i",
    "J": "jf_sm75_candidate_j",
    "K": "jf_sm75_candidate_k",
    "M": "jf_sm75_candidate_m",
    "N": "jf_sm75_candidate_n",
    "O": "jf_sm75_candidate_o",
}
W4_KERNELS = {"P_nobias": "jf_sm75_e8_fp16", **W4_CANDIDATES}
W4_ARMS = ("F", "P", "P_nobias", "C", *W4_CANDIDATES)
W5_KERNELS = {
    "M": W4_KERNELS["M"],
    "N": W4_KERNELS["N"],
    **{arm: f"jf_sm75_candidate_{arm.lower()}" for arm in ("P375", "P625", "P750", "Q", "R", "S", "T")},
}
W5_ARMS = ("F", *(arm for arm in W5_KERNELS if arm != "T"))
W5_NOTES = {"R": "G12", "S": "G16", "T": "hoisted LDG"}
W5_PAIRS = (
    ("F", "M"),
    *(("M", arm) for arm in ("P375", "P625", "P750", "R", "S")),
    ("N", "Q"),
    ("F_lora", "Q"),
)
MAGIC_BIAS_PCT = {
    "J": 50, "K": 100, "M": 50, "N": 100, "O": 100,
    "P375": 37.5, "P625": 62.5, "P750": 75, "Q": 50, "R": 50, "S": 50, "T": 50,
}
LORA = ("L", "U", "I", "N")
W5_LORA = (*LORA, "Q", "F_lora")
WARMUPS, WINDOWS, MIN_MS = 30, 20, 500
MAX_IQR_RATIO = 0.05
TDP_W, TDP_MARK_W = 150, 150 * 0.95
SEED = 75


def launch_spec(name):
    """Allow the champion header to land before the audit registry update."""
    if name in LAUNCHES:
        return LAUNCHES[name]
    if name in W5_KERNELS.values():
        return Launch(bk=32, coalesced=True, lora=name in (W5_KERNELS["N"], W5_KERNELS["Q"]))
    if name not in W4_KERNELS.values():
        raise KeyError(name)
    # P_nobias keeps P's BK=64. build_audit checks threads and shared
    # memory against the included header before load.
    bk = 64 if name == W4_KERNELS["P_nobias"] else 32
    stages = 3 if name in (W4_KERNELS["F_s3"], W4_KERNELS["O"]) else 2
    return Launch(bk=bk, stages=stages)


def select_items(parser, flag, raw, choices):
    names = [name.strip() for name in raw.split(",")]
    if len(names) != len(set(names)) or any(name not in choices for name in names):
        parser.error(f"{flag} requires unique entries from {','.join(choices)}")
    return tuple(choices[name] for name in names)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dry-run", "--plan-only", action="store_true", help="no driver, tools or files")
    parser.add_argument("--allow-sm86", action="store_true", help="also permit GA102 regression")
    parser.add_argument("--expected-uuid", help="full GPU-... UUID")
    parser.add_argument("--expected-pci-bus-id", help="e.g. 0000:41:00.0")
    parser.add_argument("--out-dir", "--output-dir", type=Path, default=Path(f"jetfire-t10-{time.time_ns()}"))
    parser.add_argument("--rank", type=int, default=32, help="shared FP16 LoRA rank (1..64)")
    parser.add_argument("--candidate-set", choices=("w3", "w4", "w5"), default="w3")
    parser.add_argument("--shapes", help="comma-separated subset of MxNxK shapes (see --dry-run)")
    parser.add_argument(
        "--arms",
        help=f"comma-separated arms (w4 adds {','.join(W4_KERNELS)}, "
        f"w5 defaults to {','.join(W5_ARMS)}, optional T and F_lora)",
    )
    parser.add_argument("--warmups", type=int, default=WARMUPS, help="warmup calls per arm (default 30)")
    parser.add_argument("--windows", type=int, default=WINDOWS, help="windows per arm (default 20)")
    parser.add_argument("--min-ms", type=int, default=MIN_MS, help="minimum ms per window (default 500)")
    parser.add_argument("--max-temp-c", type=int, help="pause before a burst at or above this temperature")
    parser.add_argument("--hard-abort-temp-c", type=int, help="stop at this temperature (default max + 6)")
    parser.add_argument("--cooldown-target-c", type=int, help="resume at or below this value (default max - 1)")
    parser.add_argument("--cooldown-timeout-s", type=int, default=180, help="cooldown limit (default 180 s)")
    parser.add_argument(
        "--allow-compositor-pid", type=int, action="append", default=[],
        help="allow an idle kwin_wayland/Xorg PID using <=64 MiB (repeatable)",
    )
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
    if min(args.warmups, args.windows, args.min_ms, args.cooldown_timeout_s, *args.allow_compositor_pid) < 1:
        parser.error("warmups, windows, min-ms, cooldown timeout and PIDs must be positive")
    if args.max_temp_c is not None:
        if args.hard_abort_temp_c is None:
            args.hard_abort_temp_c = args.max_temp_c + 6
        if args.cooldown_target_c is None:
            args.cooldown_target_c = args.max_temp_c - 1
        if not 0 <= args.cooldown_target_c < args.max_temp_c < args.hard_abort_temp_c:
            parser.error("require 0 <= cooldown-target-c < max-temp-c < hard-abort-temp-c")
    elif args.cooldown_target_c is not None:
        parser.error("--cooldown-target-c requires --max-temp-c")
    elif args.hard_abort_temp_c is not None and args.hard_abort_temp_c < 1:
        parser.error("--hard-abort-temp-c must be positive")
    if args.shapes is None:
        args.shapes = SHAPES
    else:
        choices = {"x".join(map(str, shape)): shape for shape in SHAPES}
        args.shapes = select_items(parser, "--shapes", args.shapes, choices)
    kernels = KERNELS.copy()
    if args.candidate_set in ("w4", "w5"):
        kernels.update(W4_KERNELS)
    if args.candidate_set == "w5":
        kernels.update(W5_KERNELS)
    if args.arms is None:
        args.arms = {"w3": ARMS, "w4": W4_ARMS, "w5": W5_ARMS}[args.candidate_set]
    else:
        allowed = {arm: arm for arm in (*ARMS, *kernels)}
        if args.candidate_set == "w5":
            allowed["F_lora"] = "F_lora"
        args.arms = select_items(parser, "--arms", args.arms, allowed)
    args.kernels = {arm: kernels[arm] for arm in args.arms if arm in kernels}
    candidates = [name for arm, name in args.kernels.items() if arm in W4_CANDIDATES or arm in W5_KERNELS]
    if candidates and not args.dry_run:
        header = CSRC / "jetfire_sm75_gemm.cuh"
        source = header.read_text() if header.is_file() else ""
        if args.candidate_set == "w5":
            source = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.DOTALL)
        missing = [name for name in candidates if not re.search(rf"\b{name}\b", source)]
        if missing:
            hint = "omit T from --arms or " if W5_KERNELS["T"] in missing else ""
            wave = args.candidate_set[1:]
            parser.error(f"missing Wave {wave} kernels: {', '.join(missing)} ({hint}use --dry-run to plan)")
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


def schedule(arms=ARMS, windows=WINDOWS):
    """Reverse paired baselines and rotate the selected candidates, including odd final windows."""
    candidates = tuple(arm for arm in arms if arm not in ("P", "F", "L", "U"))
    for rnd in range((windows + 1) // 2):
        for group in rotated((("P", "F"), ("L", "U"), candidates), rnd):
            if not group:
                continue
            for window in range(2 * rnd, min(windows, 2 * rnd + 2)):
                if group == candidates:
                    order = rotated(group, window)
                else:
                    order = group if (rnd + window) % 2 == 0 else group[::-1]
                yield from ((window, arm) for arm in order if arm in arms)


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
        f"CPU dry-run | {check_k32()} | rank={args.rank} | {args.warmups} warmups | "
        f"{args.windows} windows >= {args.min_ms} ms/arm | IQR/median <= {MAX_IQR_RATIO:.0%}"
    )
    print(
        f"T10 {TDP_W} W x 95% = {TDP_MARK_W} W throttle marker | 56 SM estimates, "
        "waves/remainders at 1/2/3 CTAs per SM"
    )
    print(f"candidate-set={args.candidate_set}")
    if args.arms == ARMS:
        print("P/F base FP16, L/U LoRA FP16: ABBA/BAAB | B0/A/B/C/D BF16: rotated/reversed")
    if args.hard_abort_temp_c is not None:
        print(
            f"max_temp_c={args.max_temp_c} hard_abort_temp_c={args.hard_abort_temp_c} "
            f"cooldown_target_c={args.cooldown_target_c} cooldown_timeout_s={args.cooldown_timeout_s}"
        )
    order = list(schedule(args.arms, args.windows))
    for arm in args.arms:
        if [i for i, name in order if name == arm] != list(range(args.windows)):
            raise ValueError(f"incomplete schedule for {arm}")
    print(
        f"{len(args.shapes)} shapes x {len(args.arms)} arms x {args.windows} windows = "
        f"{len(order) * len(args.shapes)} samples"
    )
    native = {"U": "K32 torch._int_mm + dequant + ATen LoRA", "F": "native cuBLAS FP16"}
    if "F_lora" in args.arms:
        native["F_lora"] = f"native cuBLAS FP16 + LoRA r={args.rank} (unfused)"
    if labels := [f"{arm}={desc}" for arm, desc in native.items() if arm in args.arms]:
        print(" | ".join(labels))
    if "Q" in args.arms:
        print(f"Q includes fused LoRA r={args.rank}. F is base FP16 only. Use --arms F_lora,Q for matched work.")
    if args.candidate_set == "w5":
        pairs = [f"{ref}/{arm}" for ref, arm in speedup_pairs(args)]
        if pairs:
            print("Planned speedups: " + ", ".join(pairs))
    for arm, name in args.kernels.items():
        spec = launch_spec(name)
        note = " (pending audit registry)" if name not in LAUNCHES else ""
        line = f"{arm}={name}{note} BN={spec.bn} BK={spec.bk} threads={spec.threads} smem={spec.dynamic_smem}"
        if args.candidate_set in ("w4", "w5"):
            line += " BF16" if arm in BF16 else " FP16"
            line += " BIAS=true" if arm == "P" else " BIAS=false"
            if arm in W5_LORA:
                line += " LoRA"
            if arm in MAGIC_BIAS_PCT:
                line += f" magic-bias={MAGIC_BIAS_PCT[arm]}%"
        if args.candidate_set == "w5" and arm in W5_KERNELS:
            line += f" STAGES={spec.stages}"
            if spec.coalesced:
                line += " coalesced STG.E.128"
            if arm in W5_NOTES:
                line += f" {W5_NOTES[arm]}"
        print(line)
    for shape in args.shapes:
        plan = shape_plan(shape)
        grids = plan.pop("grids")
        print(" ".join(f"{key}={value}" for key, value in plan.items()), "arms=" + ",".join(args.arms))
        for bn, grid in grids.items():
            arms = ",".join(key for key, name in args.kernels.items() if launch_spec(name).bn == bn)
            if not arms:
                continue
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


def check_idle(device, allow_compositor_pid=()):
    row = smi(device, ("utilization.gpu", "memory.used", "memory.free"))
    util, used, free = map(int, row.values())
    procs = run_tool(
        "nvidia-smi", "-i", device, "--query-compute-apps=pid,process_name,used_gpu_memory",
        "--format=csv,noheader,nounits",
    )
    others = []
    for raw_pid, name, memory in csv.reader(procs.splitlines(), skipinitialspace=True):
        pid = int(raw_pid)
        if pid == os.getpid():
            continue
        if (
            pid in allow_compositor_pid
            and util == 0
            and os.path.basename(name) in ("kwin_wayland", "Xorg")
            and memory.isdecimal()
            and int(memory) <= 64
        ):
            continue
        others.append(pid)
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
    info["idle"] = check_idle(gpu, args.allow_compositor_pid)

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


class ThermalGate:
    """Share fresh burst-boundary readings and background telemetry without retrying a failure."""

    def __init__(self, args, sample):
        self.args = args
        self._sample = sample
        self._lock = threading.Lock()
        self._failed = threading.Event()
        self.error = None
        self.cooling = False

    def check(self):
        """Cheap enough for the launch loop. Never poll the device inside a timed batch."""
        if self.error is not None:
            raise RuntimeError(f"telemetry stopped: {self.error}")

    def _fail(self, reason):
        self.error = reason
        self._failed.set()

    def poll(self):
        with self._lock:
            self.check()
            try:
                reading = self._sample()
                if self.args.hard_abort_temp_c is None:
                    return
                if not str(reading).isdecimal():
                    raise ValueError(f"invalid temperature.gpu: {reading}")
                temp = int(reading)
                if temp >= self.args.hard_abort_temp_c:
                    raise RuntimeError(f"thermal hard abort: {temp} C >= {self.args.hard_abort_temp_c} C")
                if self.args.max_temp_c is not None:
                    if temp >= self.args.max_temp_c:
                        self.cooling = True
                    elif temp <= self.args.cooldown_target_c:
                        self.cooling = False
            except Exception as exc:
                self._fail(str(exc))
                raise

    def before_burst(self):
        if self.args.hard_abort_temp_c is None:
            self.check()
            return
        self.poll()
        if not self.cooling:
            return
        deadline = time.monotonic() + self.args.cooldown_timeout_s
        print(f"Cooling to <= {self.args.cooldown_target_c} C", flush=True)
        while self.cooling:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self._failed.wait(min(2, remaining))
            self.check()
            if time.monotonic() > deadline:
                break
            self.poll()
        self.check()
        # A late reading must not restart work after the timeout, even if it is cool.
        if self.cooling or time.monotonic() > deadline:
            self._fail(f"cooldown timeout after {self.args.cooldown_timeout_s} s")
            self.check()


@contextmanager
def telemetry(args, gpu, report):
    stop = threading.Event()
    stats = report["telemetry"] = {"samples": 0, "tdp_w": TDP_W, "marker_w": TDP_MARK_W, "marked": 0}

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
        return row["temperature.gpu"]

    gate = ThermalGate(args, sample)

    def poll():
        try:
            while not stop.wait(0.25):
                gate.poll()
        except Exception as exc:  # noqa: BLE001 - surface worker failures on the benchmark thread
            stats["error"] = str(exc)

    with (args.out_dir / "telemetry.csv").open("x", newline="") as stream:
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
        gate.poll()
        thread = threading.Thread(target=poll, name="t10-telemetry")
        thread.start()
        try:
            yield gate
        finally:
            stop.set()
            thread.join()
        gate.check()


def audit_source(kernels):
    """Require launch constants only for selected kernels, including opt-in T."""
    lines = ['#include "jetfire_sm75_gemm.cuh"']
    for name in kernels.values():
        spec = launch_spec(name)
        lines.append(f"static_assert({name}_smem_bytes == {spec.dynamic_smem});")
        lines.append(f"static_assert({name}_threads == {spec.threads});")
    return "\n".join(lines) + "\n"


def build_audit(directory, cap, report, kernels):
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
    source.write_text(audit_source(kernels))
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


def lookup_kernel(driver, module, arm, name):
    func = ct.c_void_p()
    try:
        cuda(driver.cuModuleGetFunction, ct.byref(func), module, name.encode())
    except RuntimeError as exc:
        if arm != "T":
            raise
        raise RuntimeError(f"cannot load optional T ({name}) from cubin. Omit T from --arms. {exc}") from exc
    return func


@contextmanager
def audit_module(driver, cubin, report, kernels):
    import torch

    torch.cuda.set_device(0)
    torch.cuda.current_stream()  # Establish the primary context used by ATen.
    module = ct.c_void_p()
    cuda(driver.cuModuleLoad, ct.byref(module), os.fsencode(cubin))
    try:
        functions, occupancy = {}, {}
        for arm, name in kernels.items():
            func = lookup_kernel(driver, module, arm, name)
            count = ct.c_int()
            spec = launch_spec(name)
            cuda(
                driver.cuOccupancyMaxActiveBlocksPerMultiprocessor,
                ct.byref(count),
                func,
                spec.threads,
                ct.c_size_t(spec.dynamic_smem),
            )
            if count.value < 1:
                raise RuntimeError(f"{name} has no resident CTAs")
            functions[arm], occupancy[arm] = (func, spec), count.value
        report.update(kernels=kernels, ctas_per_sm=occupancy)
        yield functions
    finally:
        cuda(driver.cuModuleUnload, module)


def bind_kernel(driver, func, spec, arm, shape, operands, output, hidden, up, stream):
    """Bind the complete jf_aligned ABI once, outside the measured loop."""
    m, n, k = shape
    mp = operands[0].size(0)
    grid = ((mp + 127) // 128) * (n // spec.bn)
    lora = arm in W5_LORA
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


def bind_fp16_lora(x, w, hidden, up, output):
    """Use the same logical rows and rank as Q/N, rounding only the final sum to FP16."""
    import torch

    product = torch.empty_like(output, dtype=torch.float32)
    delta = torch.empty_like(product)
    # CPU mm lacks the CUDA FP16-input / FP32-output overload.
    options = {"out_dtype": torch.float32} if x.is_cuda else {}
    if not x.is_cuda:
        x, w, hidden, up = (tensor.float() for tensor in (x, w, hidden, up))
    wt, upt = w.T, up.T

    def invoke():
        torch.mm(x, wt, out=product, **options)
        torch.mm(hidden, upt, out=delta, **options)
        return torch.add(product, delta, out=output)

    return invoke


def make_arms(driver, functions, shape, args, gate):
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
    hidden, up = integers(m, args.rank).half() / 16, integers(n, args.rank).half() / 16
    x, w = dense(a, sa)[:m].half(), dense(b, sb).half()
    fp16 = torch.empty((m, n), device="cuda", dtype=torch.float16)
    bf16 = torch.empty_like(fp16, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream().cuda_stream
    arms = {}
    for arm, (func, spec) in functions.items():
        target = bf16 if arm in BF16 else fp16
        arms[arm] = bind_kernel(driver, func, spec, arm, shape, (a, b, sa, sb), target, hidden, up, stream)

    def unfused():
        return k32_reference(a, b, sa, sb, hidden=hidden, up=up).half()

    if "U" in args.arms:
        arms["U"] = unfused
    if "F" in args.arms:
        arms["F"] = lambda: torch.mm(x, w.T, out=fp16)
    if "F_lora" in args.arms:
        arms["F_lora"] = bind_fp16_lora(x, w, hidden, up, fp16)
    # Reference is independent of both the header and the K32 implementation.
    gate.check()
    base = x.float() @ w.float().T
    references = {"base": base.half(), "bf16": base.bfloat16()}
    if any(arm in arms for arm in W5_LORA):
        references["lora"] = torch.addmm(base, hidden.float(), up.float().T).half()
    for arm in args.arms:
        gate.check()
        ref = references["bf16" if arm in BF16 else "lora" if arm in W5_LORA else "base"]
        if arm in functions:
            (bf16 if arm in BF16 else fp16).fill_(math.nan)
        actual = arms[arm]()
        if actual.dtype != ref.dtype or not torch.equal(actual, ref):
            error = (actual.float() - ref.float()).abs().max().item()
            raise ArithmeticError(f"reference mismatch {shape} {arm}: max_abs={error}")
    return arms


def event_batch(invoke, iterations, gate):
    import torch

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        gate.check()
        invoke()
    end.record()
    end.synchronize()
    gate.check()
    elapsed = start.elapsed_time(end)
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError(f"invalid CUDA Event interval: {elapsed}")
    return elapsed


def measure(invoke, estimate_ms, min_ms, gate):
    """Accumulate timed batches, excluding inter-batch host synchronizations."""
    duration, count = 0.0, 0
    while duration < min_ms:
        if count:
            gate.before_burst()
        batch = max(1, math.ceil((min_ms - duration) / estimate_ms))
        elapsed = event_batch(invoke, batch, gate)
        duration += elapsed
        count += batch
        estimate_ms = elapsed / batch
    return {"iterations": count, "duration_ms": duration, "mean_ms": duration / count}


def effective_tops(shape, median_ms):
    """Count logical GEMM operations, excluding padding and any LoRA work."""
    m, n, k = shape
    return 2 * m * n * k / median_ms / 1e9


def aggregate(samples, windows=WINDOWS):
    if not samples or len(samples) != windows or not all(math.isfinite(x) and x > 0 for x in samples):
        raise ValueError("incomplete or invalid timing samples")
    if windows == 1:
        q1 = median = q3 = samples[0]
    else:
        q1, median, q3 = statistics.quantiles(samples, n=4, method="inclusive")
    ratio = (q3 - q1) / median
    return {
        "median_ms": median,
        "iqr_ms": q3 - q1,
        "iqr_over_median": ratio,
        "stable": ratio <= MAX_IQR_RATIO,
    }


def speedup_pairs(args):
    pairs = [("F", "P"), ("U", "L"), *(("B0", arm) for arm in BF16[1:])]
    pairs.extend(("L" if arm in LORA else "P", arm) for arm in W4_KERNELS)
    pairs.extend(("P_nobias", arm) for arm in W4_CANDIDATES if arm not in LORA)
    pairs.append(("I", "N"))
    if args.candidate_set == "w5":
        pairs.extend(W5_PAIRS)
    return [(ref, arm) for ref, arm in pairs if ref in args.arms and arm in args.arms]


def measure_shape(shape, arms, log, gate, args):
    estimates = {}
    samples = {arm: [] for arm in args.arms}
    for arm in args.arms:
        gate.before_burst()
        estimates[arm] = event_batch(arms[arm], args.warmups, gate) / args.warmups
    for position, (window, arm) in enumerate(schedule(args.arms, args.windows)):
        gate.before_burst()
        start = time.time_ns()
        timing = measure(arms[arm], estimates[arm], args.min_ms, gate)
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
    stats = {arm: aggregate(values, args.windows) for arm, values in samples.items()}
    for item in stats.values():
        item["effective_tops"] = effective_tops(shape, item["median_ms"])
    ratios = {
        f"{ref}/{arm}": stats[ref]["median_ms"] / stats[arm]["median_ms"]
        for ref, arm in speedup_pairs(args)
    }
    return {"arms": stats, "speedup": ratios, "stable": all(item["stable"] for item in stats.values())}


def flush_summary(directory, report):
    """Replace a complete snapshot in one step, preserving the previous one on failure."""
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    fd, temp = tempfile.mkstemp(dir=directory, prefix=".summary-")
    try:
        with os.fdopen(fd, "w") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, directory / "summary.json")
    finally:
        Path(temp).unlink(missing_ok=True)


def run_shapes(args, driver, info, report, functions, log, gate):
    for shape in args.shapes:
        gate.before_burst()
        result = shape_plan(shape, info["sm_count"])
        report["results"].append(result)
        arms = make_arms(driver, functions, shape, args, gate)
        result["numerics"] = "exact"
        result.update(measure_shape(shape, arms, log, gate, args))
        flush_summary(args.out_dir, report)
        del arms
        for arm, stats in result["arms"].items():
            print(
                f"{shape} {arm} median_ms={stats['median_ms']:.3f} "
                f"effective={stats['effective_tops']:.1f} TOPS/TFLOPS"
            )
        print(f"{shape} stable={result['stable']} speedup={result['speedup']}", flush=True)


def benchmark(args, driver, info, report):
    import torch

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.hard_abort_temp_c is not None:
        report["stage"] = "thermal"
        ThermalGate(args, lambda: smi(info["uuid"], ("temperature.gpu",))["temperature.gpu"]).before_burst()
    module = nullcontext({})
    if args.kernels:
        report["stage"] = "build"
        cubin = build_audit(args.out_dir, info["compute_cap"], report, args.kernels)
        module = audit_module(driver, cubin, report, args.kernels)
    report["stage"] = "preflight"
    info["before_load"] = check_idle(info["uuid"], args.allow_compositor_pid)
    report["stage"] = "load"
    with module as functions:
        report["stage"] = "measure"
        with (
            (args.out_dir / "windows.jsonl").open("x") as log,
            telemetry(args, info["uuid"], report) as gate,
        ):
            run_shapes(args, driver, info, report, functions, log, gate)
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
        "candidate_set": args.candidate_set,
        "shapes": args.shapes,
        "arms": args.arms,
        "warmups": args.warmups,
        "windows": args.windows,
        "min_ms": args.min_ms,
        "max_temp_c": args.max_temp_c,
        "hard_abort_temp_c": args.hard_abort_temp_c,
        "cooldown_target_c": args.cooldown_target_c,
        "cooldown_timeout_s": args.cooldown_timeout_s,
        "allow_compositor_pid": args.allow_compositor_pid,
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
            flush_summary(args.out_dir, report)
        except (ValueError, OSError) as exc:
            print(f"summary failed: {exc}", file=sys.stderr)
            return 6
    return code


if __name__ == "__main__":
    sys.exit(main())
