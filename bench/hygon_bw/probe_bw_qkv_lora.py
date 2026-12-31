"""Synthetic gfx936 BF16 Q/K/V rank-16 microbench. Requires only ROCm PyTorch.

Run: python bench/hygon_bw/probe_bw_qkv_lora.py --profile
All comparisons use the same inputs. The dx group isolates the LoRA term.
ALL_R2_FUSED already computes it inside the three INT8 backward epilogues.
"""
from __future__ import annotations

import argparse
import math
import random
import statistics

import torch

D, R = 3072, 16


def _forward(y, weights, packed):
    out = tuple(y.new_empty((y.size(0), R)) for _ in weights)
    combined = y.new_empty((y.size(0), 3 * R))
    batch_y = y.expand(3, -1, -1)
    batch_w = packed.view(3, R, D).transpose(1, 2)

    def split_contig(w):
        return tuple(t.contiguous() for t in torch.mm(y, w.T).split(R, 1))

    return {
        "separate": lambda: tuple(torch.mm(y, w.T) for w in weights),
        "separate_out": lambda: tuple(torch.mm(y, w.T, out=o) for w, o in zip(weights, out)),
        "bmm_packed": lambda: torch.bmm(batch_y, batch_w).unbind(0),
        "fused_view": lambda: torch.mm(y, packed.T).split(R, 1),
        "fused_view_out": lambda: torch.mm(y, packed.T, out=combined).split(R, 1),
        "fused_contig": lambda: split_contig(packed),
        "cat_fused_contig": lambda: split_contig(torch.cat(weights, 0)),
    }


def _dx(grads, weights, packed_g, packed_w):
    buf = tuple(g.new_empty((g.size(0), D)) for g in grads)
    batch_g = torch.stack(grads)
    batch_w = packed_w.view(3, R, D)

    def separate():
        a, b, c = (torch.mm(g, w) for g, w in zip(grads, weights))
        return a + b + c

    def separate_out():
        a, b, c = (torch.mm(g, w, out=o) for g, w, o in zip(grads, weights, buf))
        return torch.add(torch.add(a, b, out=a), c, out=a)

    def addmm():
        a = torch.mm(grads[0], weights[0])
        b = torch.addmm(a, grads[1], weights[1])
        return torch.addmm(b, grads[2], weights[2])

    def addmm_out():
        # Reinitialize the accumulator on every call, including warmup.
        a = torch.mm(grads[0], weights[0], out=buf[0])
        torch.addmm(a, grads[1], weights[1], out=a)
        return torch.addmm(a, grads[2], weights[2], out=a)

    def batched():
        a, b, c = torch.bmm(batch_g, batch_w).unbind(0)
        return a + b + c

    return {
        "separate": separate,
        "separate_out": separate_out,
        "addmm": addmm,
        "addmm_out": addmm_out,
        "bmm_packed": batched,
        "fused": lambda: torch.mm(packed_g, packed_w),
        "fused_out": lambda: torch.mm(packed_g, packed_w, out=buf[0]),
        "cat_g_fused": lambda: torch.mm(torch.cat(grads, 1), packed_w),
        "cat_g_w_fused": lambda: torch.mm(torch.cat(grads, 1), torch.cat(weights)),
    }


def _groups(m):
    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    y = rand(m, D)
    weights = tuple(rand(R, D) for _ in range(3))
    grads = tuple(rand(m, R) for _ in range(3))  # d_lx after scaling
    w, g = torch.cat(weights), torch.cat(grads, 1)
    yield "down", _forward(y, weights, w)
    yield "dx_lora", _dx(grads, weights, g, w)
    yield "d_down", {
        "separate": lambda: tuple(torch.mm(h.T, y) for h in grads),
        "fused": lambda: torch.mm(g.T, y).split(R, 0),
        "cat_g_fused": lambda: torch.mm(torch.cat(grads, 1).T, y).split(R, 0),
    }
    # Proxy for summing already complete dx_i, including their base paths.
    a, b, c = (rand(m, D) for _ in range(3))
    out = torch.empty_like(a)
    yield "dx_add_only", {
        "separate": lambda: a + b + c,
        "separate_out": lambda: torch.add(torch.add(a, b, out=out), c, out=out),
        "stack_sum": lambda: torch.stack((a, b, c)).sum(0),
    }


def _metrics(actual, reference):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise AssertionError(f"shape/dtype mismatch: {actual.shape}/{actual.dtype} vs "
                             f"{reference.shape}/{reference.dtype}")
    # BF16 products fit in FP32. Reduce in FP64 and compare every element.
    a, b = actual.float(), reference.float()
    diff = a - b
    aa, bb, ab, err, peak = torch.stack([
        a.square().sum(dtype=torch.float64), b.square().sum(dtype=torch.float64),
        (a * b).sum(dtype=torch.float64), diff.square().sum(dtype=torch.float64),
        diff.abs().amax().double(),
    ]).tolist()
    if not all(math.isfinite(t) for t in (aa, bb, ab, err, peak)):
        raise AssertionError("non-finite BF16 output or reference")
    cos = ab / math.sqrt(aa * bb) if aa and bb else float(aa == bb)
    return min(1.0, max(-1.0, cos)), math.sqrt(err / max(bb, 1e-30)), peak


def _check(arms, tag, threshold):
    reference = arms["separate"]()
    for name, run in arms.items():
        actual = run()
        if isinstance(reference, torch.Tensor):
            pairs = [(actual, reference)]
        else:
            pairs = zip(actual, reference, strict=True)
        for part, (a, b) in enumerate(pairs):
            cos, rel, peak = _metrics(a, b)
            label = "qkv"[part] if isinstance(reference, tuple) else "sum"
            print("check", *tag, name, label, f"{cos:.12f}", f"{rel:.8g}", f"{peak:.8g}",
                  int(peak == 0), sep="\t", flush=True)
            if cos < threshold:
                raise AssertionError(f"{tag} {name}/{label}: cos={cos} below {threshold}")


def _kernels(run):
    # One invocation in isolation. Include copies, packing and all add kernels.
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        run()
        torch.cuda.synchronize()
    events = prof.events()
    kernels = [(e.name, e.time_range.elapsed_us()) for e in events
               if e.device_type.name in ("CUDA", "HIP")]
    if not kernels:
        kernels = [(k.name, k.duration) for e in events for k in e.kernels if k.name != e.name]
    if not kernels:
        raise RuntimeError("No HIP kernel records. Check DTK Kineto device tracing.")
    return kernels


def _measure(arms, args):
    samples = {name: [] for name in arms}
    rng = random.Random(args.seed)
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(args.warmup):
        for run in arms.values():
            run()
    torch.cuda.synchronize()
    order = list(arms)
    for _ in range(args.repeats):
        rng.shuffle(order)
        for name in order:
            run = arms[name]
            start.record()
            for _ in range(args.iters):
                run()
            stop.record()
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop) / args.iters)
    return samples


def _report(group, m, arms, args):
    _check(arms, (m, group), args.min_cos)
    samples = _measure(arms, args)
    base = statistics.median(samples["separate"])
    for name, raw in samples.items():
        ms = statistics.median(raw)
        print("time", m, group, name, f"{ms:.6f}", f"{statistics.pstdev(raw):.6f}",
              f"{base / ms:.4f}", ",".join(f"{v:.6f}" for v in raw), sep="\t", flush=True)
    if args.profile:
        for name, run in arms.items():
            for i, (kernel, us) in enumerate(_kernels(run)):
                print("kernel", m, group, name, i, f"{us:.3f}", kernel, sep="\t")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", nargs="+", type=int, default=[4370])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=936)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--min-cos", type=float, default=0.9999)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if min(min(args.m), args.warmup, args.iters, args.repeats) < 1 or not 0 < args.min_cos <= 1:
        parser.error("positive sizes/counts and 0 < min-cos <= 1 required")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ROCm PyTorch and a visible gfx936 are required")
    torch.cuda.set_device(args.device)
    props = torch.cuda.get_device_properties(args.device)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
        raise RuntimeError(f"Expected gfx936, got {props}")
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    print(f"# {props} arch={props.gcnArchName} torch={torch.__version__} hip={torch.version.hip} "
          f"{args} D={D} r={R} BF16")
    print("check\tM\tgroup\tarm\tpart\tcos_vs_separate\trel_L2\tmax_abs\texact")
    print("time\tM\tgroup\tarm\tmedian_ms\tsd_ms\tspeedup\tsamples_ms")
    if args.profile:
        print("kernel\tM\tgroup\tarm\tindex\tdt_us\tname")
    for m in args.m:
        for group, arms in _groups(m):
            _report(group, m, arms, args)
    print(f"# peak_allocated_MiB={torch.cuda.max_memory_allocated() / 2**20:.1f} "
          f"peak_reserved_MiB={torch.cuda.max_memory_reserved() / 2**20:.1f}")


if __name__ == "__main__":
    main()
