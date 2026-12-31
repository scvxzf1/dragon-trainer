"""Check and time Triton and three native BF16 SiTU-GLU variants on gfx936.

Run with python bench/hygon_bw/bench_bw_situ.py on the selected BW device.
Event windows include eager dispatch gaps, especially for the small scalar case.
Effective bandwidth counts tensor bytes, without hardware traffic counters.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from functools import partial
from pathlib import Path

import torch
import triton

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.ops import activations
from library.ops.bw_hip_situ import bw_fused_situ_glu, ensure_bw_situ_loaded

_SHAPES = ((4370, 8192), (4096, 8192), (17, 30))
_ROOF_GB_S = 1345.6
_MIN_COS = 0.99999
_MAX_REL_L2 = 0.002
_ARMS = {
    "triton": activations.fused_situ_glu,
    "hip_v2": partial(bw_fused_situ_glu, variant="v2"),
    "hip_v3": partial(bw_fused_situ_glu, variant="v3"),
    "hip_v4": partial(bw_fused_situ_glu, variant="v4"),
}


def _inputs(rows, half, device, generator):
    options = {"device": device, "dtype": torch.bfloat16, "generator": generator}
    x = torch.randn((rows, 2 * half), **options)
    dy = torch.randn((rows, half), **options)
    # Exercise both saturation thresholds and cancellation near zero in each path.
    probes = torch.tensor(
        [[256, -256, 225, -225, 1, -1, 0, 1e-5], [40, 40, 36, -36, -1000, 1000, 1e-5, -1]],
        device=device, dtype=x.dtype,
    )
    x[0].view(2, half)[:, :probes.size(1)] = probes
    return x.requires_grad_(), dy


def _reference(x, dy):
    # Use FP32 autograd so the reference derivative is independent of the HIP formula.
    x32 = x.detach().float().requires_grad_()
    h, g = x32.chunk(2, dim=-1)
    y = (4.0 * torch.tanh(g * 0.25) * torch.sigmoid(g)) * (25.0 * torch.tanh(h * 0.04))
    (dx,) = torch.autograd.grad(y, x32, dy.float())
    return y.detach(), dx


def _metrics(label, actual, reference, *, check_rel_l2):
    if actual.shape != reference.shape or actual.dtype != torch.bfloat16:
        raise AssertionError(f"{label} unexpected {actual.shape=} {actual.dtype=}, expected {reference.shape=}, BF16")
    a, b = actual.float(), reference.float()
    diff = a - b
    # Reduce in FP64 to resolve the cosine gate over tens of millions of entries.
    a2 = a.square().sum(dtype=torch.float64)
    b2 = b.square().sum(dtype=torch.float64)
    rel_l2 = (diff.square().sum(dtype=torch.float64) / b2).sqrt()
    cos = (a * b).sum(dtype=torch.float64) / (a2 * b2).sqrt()
    # A nonfinite entry in either tensor always produces a nonfinite difference.
    stats = torch.stack((diff.abs().amax(), rel_l2, cos, torch.isfinite(diff).all()))
    max_abs_err, rel_l2, cos_sim, all_finite = stats.tolist()
    finite = bool(all_finite) and math.isfinite(rel_l2) and math.isfinite(cos_sim)
    print(
        f"  {label:24s} max_abs_err={max_abs_err:.7g} rel_l2={rel_l2:.7g} "
        f"cos_sim={cos_sim:.9f} finite={finite}"
    )
    if not finite or cos_sim < _MIN_COS:
        raise AssertionError(f"{label} failed finite or cos_sim >= {_MIN_COS} check")
    if check_rel_l2 and rel_l2 > _MAX_REL_L2:
        raise AssertionError(f"{label} rel_l2={rel_l2:.7g} exceeds {_MAX_REL_L2}")


def _validate(x, dy):
    references = {"fp32": _reference(x, dy)}
    for name, op in _ARMS.items():
        y = op(x)
        (dx,) = torch.autograd.grad(y, x, dy)
        for ref, (y_ref, dx_ref) in references.items():
            check_l2 = ref == "fp32" and name in ("hip_v3", "hip_v4")
            _metrics(f"{name} vs {ref} fwd", y.detach(), y_ref, check_rel_l2=check_l2)
            _metrics(f"{name} vs {ref} bwd", dx, dx_ref, check_rel_l2=check_l2)
        if name == "triton":
            references[name] = (y.detach(), dx)


def _benchmark(x, dy, args):
    # Retain one graph per arm. The backward windows contain no forward or grad accumulation.
    calls = {}
    for name, op in _ARMS.items():
        y = op(x)
        calls[name, "fwd"] = partial(op, x)
        calls[name, "bwd"] = partial(torch.autograd.grad, y, x, dy, retain_graph=True)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for run in calls.values():
        for _ in range(args.warmup):
            run()
    end.record()
    end.synchronize()

    samples = {key: [] for key in calls}
    order = list(_ARMS)
    for _ in range(args.repeats):
        for direction in ("fwd", "bwd"):
            for name in order:
                key = (name, direction)
                run = calls[key]
                start.record()
                for _ in range(args.iters):
                    run()
                end.record()
                end.synchronize()
                samples[key].append(start.elapsed_time(end) / args.iters)
        order = order[1:] + order[:1]

    v2_total = sum(statistics.median(samples["hip_v2", d]) for d in ("fwd", "bwd"))
    for name in _ARMS:
        total = 0.0
        # fwd reads h,g and writes y. bwd reads h,g,dy and writes dh,dg.
        for direction, tensors in (("fwd", 3), ("bwd", 5)):
            values = samples[name, direction]
            ms = statistics.median(values)
            total += ms
            gb_s = tensors * dy.numel() * dy.element_size() / (ms * 1e6)
            raw = ", ".join(f"{v:.6f}" for v in values)
            print(
                f"  {name:7s} {direction} median={ms:.6f} ms  effective={gb_s:.2f} GB/s  "
                f"roof={100 * gb_s / _ROOF_GB_S:.2f}%  samples_ms=[{raw}]"
            )
        combined = 8 * dy.numel() * dy.element_size() / (total * 1e6)
        print(
            f"  {name:7s} fwd+bwd sum_of_medians={total:.6f} ms  effective={combined:.2f} GB/s  "
            f"roof={100 * combined / _ROOF_GB_S:.2f}%  speedup_vs_v2={v2_total / total:.3f}x"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.warmup < 0 or min(args.iters, args.repeats) < 1:
        parser.error("warmup must be non-negative and iters/repeats must be positive")
    if activations.libdevice is None:
        raise RuntimeError("Triton tanh unavailable. fused_situ_glu would use eager fallback, invalidating the baseline.")
    lib = ensure_bw_situ_loaded()
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    print(
        f"{device} {props.name} {props.gcnArchName} torch={torch.__version__} HIP={torch.version.hip} "
        f"triton={triton.__version__} native={Path(lib._name).name}"
    )
    print(
        f"{args} dtype=BF16 cos_sim>={_MIN_COS} v3/v4_vs_fp32_rel_l2<={_MAX_REL_L2} "
        f"HBM_roof={_ROOF_GB_S} GB/s (effective tensor bytes)"
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    for rows, half in _SHAPES:
        print(f"\nM={rows} half={half}", flush=True)
        x, dy = _inputs(rows, half, device, generator)
        _validate(x, dy)
        _benchmark(x, dy, args)

    # Exercise the single-vector remainder path independently of the timed shapes.
    print("\nM=3 half=2056 (validation only)", flush=True)
    _validate(*_inputs(3, 2056, device, generator))


if __name__ == "__main__":
    main()
