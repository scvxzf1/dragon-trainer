"""Compare BW v4 SiTU-GLU + Jetfire rowwise quantization with one fused launch.

    python bench/hygon_bw/bench_bw_situ_quant.py --audit-spills [--check-only]

HIP events cover eager calls, including any host dispatch gaps. Effective HBM
GB/s uses logical tensor traffic. The 42-layer saving extrapolates these calls.
"""
from __future__ import annotations

import argparse
import math
import re
import statistics
import subprocess
import sys
from functools import partial
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.ops import bw_hip_situ_quant as fused
from library.ops.bw_hip_situ import bw_fused_situ_glu, ensure_bw_situ_loaded
from library.quantization import _jetfire_hip_ops as quant

_SHAPES = ((4370, 8192), (4032, 8192), (4200, 8192), (129, 4096), (17, 33))
_BASE = "v4+quant"
_MIN_COS = 0.999999


def _audit_spills():
    """Check the AMDHSA metadata for every gfx936 specialization."""
    hipcc = quant._find_hipcc()
    if not hipcc:
        raise RuntimeError("--audit-spills requires DTK hipcc")
    flags = [flag for flag in fused._FLAGS if flag != "-shared"]
    cmd = [hipcc, *flags, "--cuda-device-only", "-S", str(fused._SRC), "-o", "-"]
    assembly = subprocess.check_output(cmd, text=True)
    metadata = assembly.partition("amdhsa.kernels:")[2]
    counts = {"situ_quant_1pass": 0, "situ_quant_2pass": 0}
    keys = ("sgpr_spill_count", "vgpr_spill_count", "private_segment_fixed_size",
            "group_segment_fixed_size", "wavefront_size", "vgpr_count")
    for entry in re.split(r"(?m)(?=^  - \.)", metadata):
        fields = dict(re.findall(r"(?m)^  (?:- |  )\.(\w+):[ \t]+(\S+)", entry))
        name = fields.get("name", "")
        kind = next((key for key in counts if key in name), None)
        if kind is None:
            continue
        counts[kind] += 1
        if missing := set(keys).difference(fields):
            raise RuntimeError(f"Missing hipcc metadata for {name}: {sorted(missing)}")
        record = {key: int(fields[key]) for key in keys}
        print(f"{name} {record}", flush=True)
        if (any(record[key] for key in keys[:3]) or record["group_segment_fixed_size"] > 16384
                or record["wavefront_size"] != 64):
            raise RuntimeError(f"Spill, scratch, LDS or Wave64 constraint failed for {name}")
    # Two block sizes x two output modes x (two fixed widths + one fallback).
    if counts != {"situ_quant_1pass": 8, "situ_quant_2pass": 4}:
        raise RuntimeError(f"Incomplete assembly audit: {counts}")


def _inputs(rows, k, generator, *, offset=0):
    buf = torch.randn(rows * 2 * k + offset, device=generator.device, dtype=torch.bfloat16, generator=generator)
    x = buf[offset:].view(rows, 2 * k)
    x[0].zero_()  # Jetfire uses scale=0 here.
    # Extremely small but nonzero output catches an accidental 1e-12 floor.
    x[2, :k].fill_(1)
    x[2, k:].fill_(-40)
    if k >= 8:
        x[1].view(2, k)[:, :8] = x.new_tensor([
            [256, -256, 225, -225, 1, -1, 0, 1e-5],
            [40, 40, 36, -36, -1000, 1000, 1e-5, -1],
        ])
    return x


def _reference(x, lib):
    y = bw_fused_situ_glu(x, variant="v4")
    q, s = quant.bw_quantize_rowwise(y.view(-1, y.shape[-1]), lib)
    return fused.SituQuant(q, s, y)


def _cos(a, b):
    # FP64 reductions resolve near-unit cosines even at 4370 x 8192.
    aa = a.square().sum(dtype=torch.float64)
    bb = b.square().sum(dtype=torch.float64)
    denom = (aa * bb).sqrt()
    if denom.item() == 0:
        return float(torch.equal(a, b))
    return ((a * b).sum(dtype=torch.float64) / denom).item()


def _validate(x, lib):
    ref = _reference(x, lib)
    y_ref = ref.y_bf16.float().view_as(ref.q_y)
    deq_ref = ref.q_y.float() * ref.s_y[:, None]
    proxy_cos = _cos(deq_ref, y_ref)
    if ref.s_y[0].item() != 0 or ref.q_y[0].any().item():
        raise AssertionError("Reference zero row must have zero scale and codes")
    if not 0 < ref.s_y[2].item() * 127 < 1e-12:
        raise AssertionError("Expected a nonzero reference peak below 1e-12")

    for threads in (512, 256):
        for emit in (True, False):
            label = f"threads={threads} emit_y={emit}"
            q, s, y = fused.bw_situ_glu_quant_rw_bf16(x, threads=threads, emit_y=emit)
            if (q.shape != ref.q_y.shape or q.dtype != torch.int8 or s.shape != ref.s_y.shape
                    or s.dtype != torch.float32 or not q.is_contiguous() or not s.is_contiguous()):
                raise AssertionError(f"{label} invalid Q/S output")
            if (y is not None) != emit or (emit and (y.shape != ref.y_bf16.shape or y.dtype != torch.bfloat16)):
                raise AssertionError(f"{label} invalid optional BF16 activation")

            deq = q.float() * s[:, None]
            # No Y buffer exists in quant-only mode. Compare dequantized Y to raw
            # reference Y and require the same cosine as the two-step quantizer.
            y_test = y.float().view_as(q) if emit else deq
            cos_y = _cos(y_test, y_ref)
            cos_deq = _cos(deq, deq_ref)
            max_abs_s = (s - ref.s_y).abs().amax().item()
            finite = (all(math.isfinite(v) for v in (cos_y, proxy_cos, cos_deq, max_abs_s))
                      and torch.isfinite(y_test).all().item() and torch.isfinite(deq).all().item())
            q_diff = torch.count_nonzero(q != ref.q_y).item()
            y_match = not emit or torch.equal(y, ref.y_bf16)
            print(f"  {label} cos_y={cos_y:.9f} cos_y_input={'bf16' if emit else 'deq'} "
                  f"cos_deq={cos_deq:.9f} max_abs_s={max_abs_s:.8g} finite={finite} "
                  f"q_diff={q_diff} y_exact={y_match if emit else 'n/a'}", flush=True)
            y_ok = cos_y >= _MIN_COS if emit else abs(cos_y - proxy_cos) <= 1e-7
            if not finite or not y_ok or cos_deq < _MIN_COS or max_abs_s != 0 or q_diff or not y_match:
                raise AssertionError(f"{label} differs from v4 + bw_quantize_rowwise")


def _benchmark(x, lib, args):
    rows, cols = x.shape
    k = cols // 2
    # Logical bytes per element, plus one FP32 scale per row. The reference
    # reads 4 B, writes Y (2 B), reads Y once or twice, then writes Q (1 B).
    ref_passes = 1 if k % 8 == 0 and k <= 16384 else 2
    calls = {_BASE: partial(_reference, x, lib)}
    traffic = {_BASE: 7 + 2 * ref_passes}
    one_pass = k in (4096, 8192) and x.data_ptr() % 16 == 0
    for threads in (512, 256):
        for emit in (True, False):
            label = f"fused_{threads}_emit{int(emit)}"
            calls[label] = partial(fused.bw_situ_glu_quant_rw_bf16, x, threads=threads, emit_y=emit)
            # Scalar fallback rereads Y (emit) or recomputes from combined (no emit).
            traffic[label] = 5 + 2 * int(emit) if one_pass else 9

    print(f"  ref_quant_passes={ref_passes} fused_passes={1 if one_pass else 2}")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for run in calls.values():
        for _ in range(args.warmup):
            run()
    end.record()
    end.synchronize()
    samples = {label: [] for label in calls}
    order = list(calls)
    for _ in range(args.repeats):
        for label in order:
            run = calls[label]
            start.record()
            for _ in range(args.iters):
                run()
            end.record()
            end.synchronize()
            samples[label].append(start.elapsed_time(end) / args.iters)
        order = order[1:] + order[:1]

    baseline = statistics.median(samples[_BASE])
    for label, values in samples.items():
        ms = statistics.median(values)
        if not math.isfinite(ms) or ms <= 0:
            raise RuntimeError(f"Invalid HIP event times for {label}: {values}")
        gb_s = rows * (k * traffic[label] + 4) / (ms * 1e6)
        print(f"  {label:<16} median_ms={ms:.6f} effective_HBM_GB_s={gb_s:.2f} "
              f"speedup={baseline / ms:.3f}x saved_42L_ms={42 * (baseline - ms):+.4f} "
              f"samples_ms={[round(v, 6) for v in values]}", flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-spills", action="store_true", help="verify Wave64, scratch, spills and LDS via hipcc")
    parser.add_argument("--check-only", action="store_true", help="skip event timings")
    parser.add_argument("--seed", type=int, default=936)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.warmup, args.iters, args.repeats) < 1:
        parser.error("warmup, iters and repeats must be positive")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("A visible Hygon BW gfx936 and ROCm PyTorch are required")
    device = torch.device("cuda", torch.cuda.current_device())
    if args.audit_spills:
        _audit_spills()
    native = fused.ensure_bw_situ_quant_loaded(device)
    situ = ensure_bw_situ_loaded(device)
    lib = quant.ensure_bw_hip_loaded(device)
    if lib is None:
        raise RuntimeError("Reference bw_quant_rw_bf16 unavailable")
    print(f"{device} {torch.cuda.get_device_properties(device)} torch={torch.__version__} HIP={torch.version.hip}")
    print(f"{args} fused={native._name} situ={situ._name} quant={lib._name}")
    print(f"Exact Q, S and emitted BF16 Y required. cos_deq>={_MIN_COS}. "
          "Quant-only cos_y compares dequantized Y with v4 BF16, matching reference within 1e-7.")
    generator = torch.Generator(device=device).manual_seed(args.seed)
    for rows, k in _SHAPES:
        print(f"\nM={rows} K={k}", flush=True)
        x = _inputs(rows, k, generator)
        _validate(x, lib)
        if not args.check_only:
            _benchmark(x, lib, args)

    for k, offset in ((1, 0), (4096, 1), (16392, 0)):
        print(f"\nB=2 T=3 K={k} offset={offset} (validation only)", flush=True)
        _validate(_inputs(6, k, generator, offset=offset).view(2, 3, 2 * k), lib)
    torch.cuda.synchronize()
    print("PASS")


if __name__ == "__main__":
    main()
