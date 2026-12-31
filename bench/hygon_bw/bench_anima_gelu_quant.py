"""Anima 28L exact GELU + rowwise INT8 microbenchmark for Hygon BW gfx936.

    python bench/hygon_bw/bench_anima_gelu_quant.py --m 4032,4200,4224,8400 --k 8192 \
        --threads 256,512 --emit-y 1,0 --warmup 10 --iters 50

JSONL reports median HIP event times for eager calls. The backward kernel is
independent of forward options and is measured once per implementation and M.
hbm_gbps estimates bandwidth using logical forward + backward bytes / total
time. saved_x28_ms extrapolates the per-call difference to 28 layers.
Forward compares to PyTorch BF16 + Jetfire. dx errors use an unrounded CPU
FP64 reference. Only emitted Y has a bitwise comparison.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.ops import bw_hip_gelu_quant as fused
from library.quantization import _jetfire_hip_ops as quant


def _csv(value):
    return tuple(dict.fromkeys(int(item) for item in value.split(",")))


def _args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=_csv, default="4032,4200,4224,8400")
    parser.add_argument("--k", type=int, default=8192)
    parser.add_argument("--threads", type=_csv, default="256,512")
    parser.add_argument("--emit-y", type=_csv, default="1,0", help="1, 0, or 1,0 for both")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=936)
    args = parser.parse_args()
    if any(not 0 < dim < 2**31 for dim in (*args.m, args.k)):
        parser.error("M and K must be positive signed int32 values")
    if any(t not in (256, 512) for t in args.threads) or any(e not in (0, 1) for e in args.emit_y):
        parser.error("expected threads in {256,512} and emit-y in {0,1}")
    if args.warmup < 0 or args.iters < 1:
        parser.error("warmup must be nonnegative and iters must be positive")
    return args


def _baseline(x, lib):
    y = F.gelu(x, approximate="none")
    q, s = quant.bw_quantize_rowwise(y, lib)
    return fused.GeluQuant(q, s, y)


def _check_forward(ref, result, emit):
    q, s, y = result
    if (y is not None) != emit:
        raise AssertionError("Unexpected GELU emission mode")
    y_equal = None if y is None else torch.equal(y.view(torch.int16), ref.y_bf16.view(torch.int16))
    # Subtract as int16 so that -127 vs +127 is a difference of 254.
    q_max = (q.short() - ref.q_y.short()).abs().amax().item()
    diff = (s - ref.s_y).abs()
    s_max = diff.amax().item()
    # An error at a zero reference has no finite relative value.
    zero = ref.s_y == 0
    zero_mismatch = (zero & (diff != 0)).sum().item()
    rel = None if zero_mismatch else (diff / ref.s_y.abs().masked_fill(zero, 1)).amax().item()
    return {
        "y_bitwise_equal": y_equal,
        "q_y_max_diff": q_max,
        "s_y_max_abs_err": s_max,
        "s_y_max_rel_err": rel,
        "s_y_zero_mismatches": zero_mismatch,
        "forward_exact": y_equal is not False and q_max == 0 and s_max == 0,
    }


def _check_backward(x, dy, baseline_dx, fused_dx):
    """Bound host memory by accumulating FP64 inner products a chunk at a time."""
    ref_norm_sq = 0.0
    dot, norm_sq, max_err = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
    max_vs_torch = 0.0
    chunk = 1 << 20
    flat = [t.flatten() for t in (x, dy, baseline_dx, fused_dx)]
    for start in range(0, x.numel(), chunk):
        a, b, native, candidate = (t[start:start + chunk].cpu().double() for t in flat)
        cdf = 0.5 * (1.0 + torch.erf(a / math.sqrt(2.0)))
        pdf = torch.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)
        ref = b * (cdf + a * pdf)
        ref_norm_sq += torch.dot(ref, ref).item()
        max_vs_torch = max(max_vs_torch, (candidate - native).abs().amax().item())
        for i, actual in enumerate((native, candidate)):
            dot[i] += torch.dot(actual, ref).item()
            norm_sq[i] += torch.dot(actual, actual).item()
            max_err[i] = max(max_err[i], (actual - ref).abs().amax().item())

    results = []
    for i in range(2):
        denom = math.sqrt(norm_sq[i] * ref_norm_sq)
        cos = dot[i] / denom if denom else float(max_err[i] == 0.0)
        if not math.isfinite(cos) or not math.isfinite(max_err[i]):
            raise RuntimeError("Non-finite GELU backward result")
        results.append({"dx_cos": cos, "dx_max_abs_err": max_err[i]})
    results[1]["dx_vs_torch_max_abs_err"] = max_vs_torch
    return results


def _measure(calls, warmup, iters):
    """Rotate eager calls between windows while keeping exactly iters per call."""
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for run in calls.values():
        for _ in range(warmup):
            run()
    torch.cuda.synchronize()
    samples = {key: [] for key in calls}
    order = list(calls)
    windows = min(5, iters)
    for window in range(windows):
        count = iters // windows + int(window < iters % windows)
        for key in order:
            run = calls[key]
            start.record()
            for _ in range(count):
                run()
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end) / count
            if not math.isfinite(ms) or ms <= 0:
                raise RuntimeError(f"Invalid time for {key}: {ms} ms")
            samples[key].append(ms)
        order = order[1:] + order[:1]
    return samples


def _traffic(m, k, baseline, emit):
    # Forward reads X and writes Q, optional Y, and one FP32 scale per row.
    # Jetfire reads Y once or twice. Fused fallback rereads either X or Y.
    if baseline:
        extra_reads = 1 if k % 8 == 0 and k <= 16384 else 2
    else:
        extra_reads = int(k not in (2048, 4096, 8192))
    fwd = m * (k * (3 + 2 * int(emit) + 2 * extra_reads) + 4)
    return fwd + 6 * m * k  # backward reads X, dY and writes dX


def _run_shape(m, args, generator, lib, metadata):
    k = args.k
    x = torch.randn((m, k), device=generator.device, dtype=torch.bfloat16, generator=generator)
    dy = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    if m > 1:
        x[0].zero_()
    if m > 2 and k >= 7:
        x[1, :7] = x.new_tensor([-20, -2, -1, 0, 1, 2, 20])

    # aten.gelu_backward is F.gelu's native backward, with no graph traversal.
    calls = {
        "baseline": partial(_baseline, x, lib),
        "torch_bwd": partial(torch.ops.aten.gelu_backward.default, dy, x, approximate="none"),
        "fused_bwd": partial(fused.bw_gelu_bwd_bf16, x, dy),
    }
    ref = calls["baseline"]()
    checks = {"baseline": {}}
    variants = {"baseline": (None, True)}
    for threads in args.threads:
        for emit in map(bool, args.emit_y):
            name = f"fused_{threads}_emit{int(emit)}"
            variants[name] = (threads, emit)
            calls[name] = partial(fused.bw_gelu_quant_rw_bf16, x, threads=threads, emit_y=emit)
            checks[name] = _check_forward(ref, calls[name](), emit)
    del ref
    backward = _check_backward(x, dy, calls["torch_bwd"](), calls["fused_bwd"]())
    samples = _measure(calls, args.warmup, args.iters)
    times = {key: statistics.median(values) for key, values in samples.items()}
    base_ms = times["baseline"] + times["torch_bwd"]
    for name, (threads, emit) in variants.items():
        baseline = name == "baseline"
        bwd = "torch_bwd" if baseline else "fused_bwd"
        total = times[name] + times[bwd]
        row = {
            **metadata, "m": m, "k": k, "variant": name, "threads": threads, "emit_y": emit,
            **checks[name], **backward[0 if baseline else 1],
            "fwd_ms": times[name], "bwd_ms": times[bwd], "total_ms": total,
            "speedup": base_ms / total,
            "hbm_gbps": _traffic(m, k, baseline, emit) / (total * 1e6),
            "saved_x28_ms": 28 * (base_ms - total),
            "fwd_samples_ms": samples[name], "bwd_samples_ms": samples[bwd],
        }
        print(json.dumps(row, allow_nan=False), flush=True)
    return all(check.get("forward_exact", True) for check in checks.values())


@torch.no_grad()
def main():
    args = _args()
    if not fused.bw_gelu_quant_enabled():
        raise RuntimeError("A visible Linux ROCm/DTK gfx936 Wave64 device is required")
    device = torch.device("cuda", torch.cuda.current_device())
    native = fused.ensure_bw_gelu_quant_loaded(device)
    lib = quant.ensure_bw_hip_loaded(device)
    if lib is None:
        raise RuntimeError("Reference bw_quantize_rowwise unavailable")
    generator = torch.Generator(device=device).manual_seed(args.seed)
    metadata = {
        "device": torch.cuda.get_device_name(device), "torch": torch.__version__, "hip": torch.version.hip,
        "kernel": Path(native._name).name, "quant": Path(lib._name).name,
        "seed": args.seed, "warmup": args.warmup, "iters": args.iters, "dx_reference": "cpu_fp64",
    }
    exact = True
    for m in args.m:
        exact &= _run_shape(m, args, generator, lib, metadata)
    if not exact:
        raise SystemExit("GELU, INT8 codes or row scales differ from the two-step reference")


if __name__ == "__main__":
    main()
