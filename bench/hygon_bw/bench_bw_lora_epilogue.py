"""gfx936 BF16 LoRA16 epilogue microbenchmark. Emit JSON lines to stdout.

Run on an idle BW device with python bench/hygon_bw/bench_bw_lora_epilogue.py.
--check-only skips timing. --dry-run checks the wave64 layout without a GPU.
--audit-spills also checks hipcc device assembly, including with --dry-run.
The default timing arms are baseline, v3 and v4. --include-v2 also times v2.
Inputs are synthetic. Timings exclude quantization, INT8 GEMM and d_lx formation.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# (projection, input K, output N) from library/models/moss_image/math.py::_Block.
PROJECTIONS = (
    ("q", 3072, 3072), ("k", 3072, 3072), ("v", 3072, 3072), ("o", 3072, 3072),
    ("ffn_up_gate", 3072, 16384), ("ffn_down", 8192, 3072),
)
MIN_COS = 0.99999


def _emit(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def _check_layout():
    """Check the modeled 32-bank dword accesses and paired-column permutation."""
    def index(row, q, k):
        return (q * 64 + k * 16 + row) ^ (q << 2)

    words = {}
    for q, base in product(range(8), (0, 32)):
        banks = set()
        for lane in range(base, base + 32):
            row, lc0 = lane & 15, lane >> 4
            slot = index(row, q, lc0)
            if not 0 <= slot < 512 or slot in words or slot % 32 in banks:
                raise AssertionError(f"LDS write overlap at {slot=}, {lane=}")
            banks.add(slot % 32)
            col = (q // 4) * 16 + lc0 + (q % 4) * 4
            words[slot] = (row, col, col + 32)
    for i, k, base in product(range(2), range(4), (0, 32)):
        banks = set()
        for lane in range(base, base + 32):
            row, q = (lane >> 3) + 8 * i, lane & 7
            slot = index(row, q, k)
            if words[slot] != (row, 4 * q + k, 4 * q + k + 32) or slot % 32 in banks:
                raise AssertionError(f"LDS read mismatch at {slot=}, {lane=}")
            banks.add(slot % 32)
    _emit(layout="wave64", modeled_banks=32, v3_lds_bytes=4 * len(words) * 4, projections=PROJECTIONS)


def _check_v4_layout():
    """Check one wave's reusable 16x64 slab and both halves of the SB tile."""
    def offset(row, group):
        return row * 32 + ((group ^ (row & 7)) * 4)

    words = {}
    for j, pair, base in product(range(4), range(2), (0, 32)):
        banks = set()
        for lane in range(base, base + 32):
            row, k = lane & 15, lane >> 4
            slot = offset(row, 2 * j + pair) + (k ^ ((row >> 3) * 2))
            if not 0 <= slot < 512 or slot in words or slot % 32 in banks:
                raise AssertionError(f"v4 LDS write collision at {slot=}, {lane=}")
            banks.add(slot % 32)
            col = 16 * j + k + 8 * pair
            words[slot] = (row, col, col + 4)

    for row in range(16):
        banks = set()
        for group, k in product(range(8), range(4)):
            slot = offset(row, group) + (k ^ (2 if row >= 8 else 0))
            col = 8 * group + k
            if words[slot] != (row, col, col + 4) or slot % 32 in banks:
                raise AssertionError(f"v4 LDS read mismatch at {slot=}, {row=}, {group=}")
            banks.add(slot % 32)

    sb = [(t >> 4) * 64 + (t & 7) * 8 + ((t >> 3) & 1) * 4 for t in range(32)]
    for half, group, part in product(range(2), range(8), range(2)):
        if sb[half * 16 + group + part * 8] != half * 64 + 8 * group + 4 * part:
            raise AssertionError("v4 SB planes do not match the output columns")
    lds = 4 * len(words) * 4 + 128 * 16 * 2
    _emit(layout="v4_lds16", fwd_sb_lds_bytes=lds + 128 * 4, bwd_lds_bytes=lds, tile=[64, 128])


def _check_v4_spills(assembly):
    """Inspect the per-kernel AMDHSA metadata, including SGPR spills into VGPRs."""
    metadata = assembly.partition("amdhsa.kernels:")[2]
    records = {}
    keys = ("sgpr_spill_count", "vgpr_spill_count", "private_segment_fixed_size", "group_segment_fixed_size")
    for entry in re.split(r"(?m)(?=^  - \.)", metadata):
        fields = dict(re.findall(r"(?m)^  (?:- |  )\.(\w+):[ \t]+(\S+)", entry))
        name = fields.get("name", "")
        if "v4_lds16" not in name:
            continue
        if missing := set(keys).difference(fields):
            raise RuntimeError(f"Missing hipcc metadata for {name}: {sorted(missing)}")
        records[name] = {key: int(fields[key]) for key in keys}
    _emit(v4_assembly=records)
    if len(records) != 5:
        raise RuntimeError(f"Expected five v4 kernels in the hipcc assembly, found {len(records)}")
    for name, record in records.items():
        if any(record[k] for k in keys[:3]) or record["group_segment_fixed_size"] > 16384:
            raise RuntimeError(f"v4 spill, scratch or LDS budget exceeded for {name}: {record}")


def _audit_spills():
    from library.quantization._bw_lora_epilogue_ops import _FLAGS, _SRC
    from library.quantization._jetfire_hip_ops import _find_hipcc

    hipcc = _find_hipcc()
    if not hipcc:
        raise RuntimeError("--audit-spills requires the gfx936 hipcc toolchain")
    flags = [flag for flag in _FLAGS if flag != "-shared"]
    cmd = [hipcc, *flags, "--cuda-device-only", "-S", str(_SRC), "-o", "-"]
    _check_v4_spills(subprocess.check_output(cmd, text=True))


def _compare(label, y, ref):
    import torch

    x, r = y.float(), ref.float()
    # Float64 reductions avoid loss of resolution close to 1 on 70M-element tensors.
    xy = (x * r).sum(dtype=torch.float64)
    denom = (x.square().sum(dtype=torch.float64) * r.square().sum(dtype=torch.float64)).sqrt()
    cos = (xy / denom).item()
    finite = bool(torch.isfinite(x).all() & torch.isfinite(r).all())
    if not finite or not math.isfinite(cos) or cos < MIN_COS:
        raise AssertionError(f"{label} {finite=} {cos=} expected >= {MIN_COS}")
    return {"cos": cos, "finite": finite}


def _native(fn, inputs, y):
    """Bind pointers once outside the event window. Caller retains all tensors."""
    import torch

    m, n = y.shape
    args = tuple(x.data_ptr() if isinstance(x, torch.Tensor) else x for x in inputs)
    args += (y.data_ptr(), m, n, torch.cuda.current_stream(y.device).cuda_stream)

    def run():
        rc = fn(*args)
        if rc:
            raise RuntimeError(f"{fn.__name__} failed with HIP error {rc}")
        return y

    return run


def _backward_baseline(old, c, sa, a, dw, y):
    import torch

    base = torch.empty_like(y)
    delta = torch.empty_like(y)
    epi = _native(old.bw_epilogue_i32_bf16, (c, sa, None, None), base)

    def run():
        epi()
        torch.mm(a, dw, out=delta)
        return torch.add(base, delta, out=y)

    return run


def _time(arms, args):
    import torch

    names = list(arms)
    samples = {name: [] for name in names}
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(args.warmup):
        for run in arms.values():
            run()
    torch.cuda.synchronize()
    for rep in range(args.repeats):
        shift = rep % len(names)
        for name in names[shift:] + names[:shift]:
            run = arms[name]
            start.record()
            for _ in range(args.iters):
                run()
            stop.record()
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop) / args.iters)
    return samples


def _summary(samples):
    baseline = statistics.median(samples["baseline"])
    summary = {}
    for name, values in samples.items():
        median = statistics.median(values)
        summary[name] = {
            "samples_ms": values, "median_ms": median,
            "stdev_ms": statistics.pstdev(values), "speedup": baseline / median,
        }
    return summary


def _case(args, old, new, label, m, n, backward, *, has_sb=True, has_bias=False, timed=True):
    import torch

    device = torch.device("cuda", args.device)
    width = "K" if backward else "N"
    tag = f"{label} {'bwd' if backward else 'fwd'} M={m} {width}={n}"
    c = torch.randint(-8192, 8193, (m, n), dtype=torch.int32, device=device)
    a = torch.randn(m, 16, device=device, dtype=torch.bfloat16)
    b = torch.randn((16, n) if backward else (n, 16), device=device, dtype=torch.bfloat16)
    sb = torch.empty(n, device=device).uniform_(0.01, 0.03) if has_sb and not backward else None
    scale_range = (0.01, 0.03) if sb is not None else (0.00025, 0.00075)
    sa = torch.empty(m, device=device).uniform_(*scale_range)
    bias = torch.randn(n, device=device, dtype=torch.bfloat16) if has_bias else None
    scale = 1.0 if backward else 0.625
    ref = c.float().mul_(sa[:, None])
    if sb is not None:
        ref.mul_(sb)
    ref.addmm_(a.float(), (b if backward else b.T).float(), alpha=scale)
    if bias is not None:
        ref.add_(bias.float())

    baseline_y = torch.empty_like(c, dtype=torch.bfloat16)
    y = torch.empty_like(baseline_y)
    arms = {}
    if backward:
        arms["baseline"] = _backward_baseline(old, c, sa, a, b, baseline_y)
        inputs = (c, sa, a, b)
        arms["bwd_v2_reg"] = _native(new.bw_epilogue_i32_bf16_lora16_bwd_v2, inputs, y)
        arms["bwd_v3_lds8"] = _native(new.bw_epilogue_i32_bf16_lora16_bwd_v3, inputs, y)
        arms["bwd_v4_lds16"] = _native(new.bw_epilogue_i32_bf16_lora16_bwd_v4, inputs, y)
    else:
        # Legacy forward requires SB and a multiple-of-four width.
        if n % 4 == 0:
            old_sb = sb if sb is not None else torch.ones(n, device=device)
            arms["baseline"] = _native(old.bw_epilogue_i32_bf16_lora16,
                                       (c, sa, old_sb, bias, a, b, scale), baseline_y)
        inputs = (c, sa, sb, bias, a, b, scale)
        arms["v2_reg"] = _native(new.bw_epilogue_i32_bf16_lora16_v2, inputs, y)
        arms["v3_lds8"] = _native(new.bw_epilogue_i32_bf16_lora16_v3, inputs, y)
        arms["v4_lds16"] = _native(new.bw_epilogue_i32_bf16_lora16_v4, inputs, y)

    checks = {}
    for name, run in arms.items():
        # Poison each destination separately so missed tail stores cannot pass by reuse.
        (baseline_y if name == "baseline" else y).fill_(float("nan"))
        out = run()
        checks[name] = {"fp32": _compare(f"{tag} {name} vs fp32", out, ref)}
        if name != "baseline" and "baseline" in arms:
            checks[name]["baseline"] = _compare(f"{tag} {name} vs baseline", out, baseline_y)
    timing_arms = {k: v for k, v in arms.items() if args.include_v2 or not k.endswith("v2_reg")}
    samples = _time(timing_arms, args) if timed and not args.check_only else None
    _emit(case=tag, sb=sb is not None, bias=has_bias, scale=scale, checks=checks,
          v4_path="v3_fallback" if n % 8 else "v4_lds16", timing=_summary(samples) if samples else None)
    return samples


def _report_layer(backward, projections):
    # Sum matching windows first. A median of sums can differ from a sum of medians.
    totals = {
        name: [sum(window) for window in zip(*(p[name] for p in projections), strict=True)]
        for name in projections[0]
    }
    per_projection = {
        label: {name: statistics.median(ms) for name, ms in samples.items()}
        for (label, _, _), samples in zip(PROJECTIONS, projections, strict=True)
    }
    prefix = "bwd_" if backward else ""
    timing = _summary(totals)
    v4_ms = timing[prefix + "v4_lds16"]["median_ms"]
    target = 0.50 if backward else 0.80
    _emit(
        six_projection_sum="bwd" if backward else "fwd",
        projection_median_ms=per_projection,
        timing=timing,
        v4_speedup_vs_v3=timing[prefix + "v3_lds8"]["median_ms"] / v4_ms,
        v4_target_ms=target,
        v4_below_target=v4_ms < target,
    )


def _run_cases(args, old, new):
    for sb, bias in product((True, False), repeat=2):
        _case(args, old, new, "tile_tail", 17, 200, False, has_sb=sb, has_bias=bias, timed=False)
    for backward in (False, True):
        _case(args, old, new, "vec4_tail", 17, 132, backward, timed=False)
        _case(args, old, new, "odd_stride", 17, 67, backward, timed=False)
        _case(args, old, new, "vec8_tail", 81, 136, backward, timed=False)
        _case(args, old, new, "row_tail", 17, 3072, backward, timed=False)
        projections = [
            _case(args, old, new, label, 4370, k if backward else n, backward)
            for label, k, n in PROJECTIONS
        ]
        if not args.check_only:
            _report_layer(backward, projections)
    # Not an input width of the six real projections. Keep out of the layer sum.
    _case(args, old, new, "extra_K", 4370, 16384, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=936)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--include-v2", action="store_true", help="also time the register-only kernels")
    parser.add_argument("--audit-spills", action="store_true", help="check v4 hipcc spill counts before running")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.warmup, args.iters, args.repeats) < 1 or args.device < 0:
        parser.error("require positive timing counts and a nonnegative device index")
    _check_layout()
    _check_v4_layout()
    if args.audit_spills:
        _audit_spills()
    if args.dry_run:
        return

    import torch

    from library.quantization._bw_lora_epilogue_ops import (
        bw_lora16_v4_resources,
        check_bw_lora16_lane_mapping,
        ensure_bw_lora_epilogue_loaded,
    )
    from library.quantization._jetfire_hip_ops import ensure_bw_hip_loaded

    device = torch.device("cuda", args.device)
    new = ensure_bw_lora_epilogue_loaded(device)
    with torch.cuda.device(device), torch.inference_mode():
        old = ensure_bw_hip_loaded(device)
        if old is None:
            raise RuntimeError("Existing BW HIP backend unavailable for the baseline")
        props = torch.cuda.get_device_properties(device)
        torch.cuda.manual_seed(args.seed)
        torch.set_float32_matmul_precision("highest")
        torch.cuda.reset_peak_memory_stats()
        _emit(options=vars(args), gpu=props.name, arch=props.gcnArchName, torch=torch.__version__,
              hip=torch.version.hip, libs=[Path(lib._name).name for lib in (old, new)], min_cos=MIN_COS)
        resources = bw_lora16_v4_resources(new)
        _emit(v4_hip_attributes=resources)
        check_bw_lora16_lane_mapping(device)
        _emit(exact_basis_check=True)
        _run_cases(args, old, new)
        for mode, attrs in resources.items():
            if attrs["lds_bytes"] > 16384 or attrs["local_bytes_per_thread"] != 0:
                raise RuntimeError(f"v4 {mode} exceeds the LDS or private memory budget: {attrs}")
        _emit(peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20, passed=True)


if __name__ == "__main__":
    main()
