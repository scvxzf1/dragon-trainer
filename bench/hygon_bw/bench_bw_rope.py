"""Check and time Triton vs gfx936 Q/K RMSNorm + split-half RoPE.

Run on a free BW device with python bench/hygon_bw/bench_bw_rope.py.
Use --no-save-inv to benchmark recomputation. The stress test compares Triton,
v2 and v3. v1 is checked for accuracy and optionally timed with --include-v1.
Default timings are stream events around PyTorch calls including dispatch gaps.
Use --graph for separate forward and backward graph replays on supported DTK.
For BHSD the Triton baseline materializes both forward transposes and accepts
strided gradients through their backward views. BSHD measures native Triton.

Effective decimal GB/s counts useful BF16 Q/K traffic only (read + write in
forward, two reads + write in backward). Tables, weights, temporary buffers,
inverse RMS, atomics and extra layout copies are excluded from the numerator.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.ops.bw_hip_rope import bw_fused_qknorm_rope_cos_sin, ensure_bw_rope_loaded
from library.ops.rope import fused_qknorm_rope_cos_sin

SHAPES = ((1, 4370, 24, 128), (2, 2048, 24, 128))
COS_MIN = 0.99999


def _metrics(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"got {actual.shape}/{actual.dtype}, expected {expected.shape}/{expected.dtype}")
    # BF16 products fit FP32. Keep FP32 weight-gradient products in double
    # too, so rounding before the reduction does not push cosine above one.
    dtype = torch.float32 if actual.dtype == torch.bfloat16 else torch.float64
    a, b = actual.detach().to(dtype), expected.detach().to(dtype)
    error = a - b
    maximum, diff2, a2, b2, dot = torch.stack([
        error.abs().amax().double(),
        error.square().sum(dtype=torch.float64),
        a.square().sum(dtype=torch.float64),
        b.square().sum(dtype=torch.float64),
        (a * b).sum(dtype=torch.float64),
    ]).tolist()
    if not all(math.isfinite(x) for x in (maximum, diff2, a2, b2, dot)):
        raise AssertionError("nonfinite RoPE output or gradient")
    cosine = dot / math.sqrt(a2 * b2) if a2 and b2 else float(a2 == b2)
    return {"max_abs_err": maximum, "rel_l2": math.sqrt(diff2 / max(b2, 1e-30)), "cos_sim": min(1.0, max(-1.0, cosine))}


def _tables(batch, length, width, dtype, device):
    phases = torch.randn(batch, length, 64, dtype=torch.float32, device=device)
    compact = phases.cos().to(dtype), phases.sin().to(dtype)
    # In rope.py, width 64 with interleaved=False means a 64-channel prefix.
    # Duplicate before calling it so both operators rotate the same 128 channels.
    full = tuple(torch.cat((t, t), dim=-1) for t in compact)
    return (compact if width == 64 else full), full


def _workload(shape, layout, trainable, width, save_inv, *, edge=False, device="cuda"):
    b, s, h, d = shape
    dtype = torch.bfloat16
    out_shape = (b, h, s, d) if layout == "bhsd" else shape
    if edge:
        # Packed projection views, singleton/broadcast tables, incomplete tiles,
        # a non-contiguous upstream, and a missing Q or K weight.
        # A two-element gap is aligned for v2 but requires a copy for v3.
        gap = 0 if s == 1 else 2
        packed = torch.randn(b, s, 3, h * d + gap, device=device, dtype=dtype)
        q, k = (packed[:, :, i, gap:].unflatten(-1, (h, d)) for i in (0, 1))
        dy = tuple(torch.randn(*out_shape[:-1], 2 * d, device=device, dtype=dtype)[..., ::2] for _ in range(2))
    else:
        q, k = (torch.randn(shape, device=device, dtype=dtype) for _ in range(2))
        dy = tuple(torch.randn(out_shape, device=device, dtype=dtype) for _ in range(2))
    q.requires_grad_(True)
    k.requires_grad_(True)
    coeff_dtype = torch.float32 if edge else dtype
    hip_tables, ref_tables = _tables(1 if edge else b, s, width, coeff_dtype, device)
    offset = 1.0 if edge else 0.0

    def weight():
        value = torch.randn(d, device=device, dtype=coeff_dtype) * 0.25 + (1.0 - offset)
        return value.requires_grad_(trainable)

    qw = None if edge and s == 1 else weight()
    kw = None if edge and s != 1 else weight()
    named = {"dq": q, "dk": k, "dqw": qw, "dkw": kw}
    inputs = {name: t for name, t in named.items() if t is not None and t.requires_grad}

    def triton():
        weights = tuple(w.float() + offset if w is not None and offset else w for w in (qw, kw))
        result = fused_qknorm_rope_cos_sin(q, k, *ref_tables, *weights, layout="bshd")
        if layout == "bhsd":
            return tuple(t.transpose(1, 2).contiguous() for t in result)
        return result

    def hip(variant):
        return bw_fused_qknorm_rope_cos_sin(
            q, k, *hip_tables, qw, kw, layout="bshd", out_layout=layout, weight_offset=offset,
            variant=variant, save_inv=save_inv,
        )

    def backward(outputs):
        return torch.autograd.grad(outputs, tuple(inputs.values()), dy)

    arms = {"triton": triton, "v1": lambda: hip("v1"), "v2": lambda: hip("v2"), "v3": lambda: hip("v3")}
    return arms, backward, tuple(inputs), 2 * q.numel() * q.element_size()


def _validate(calls, grad_names, mode):
    def run(fn, backward):
        out = fn()
        grads = backward(out)
        return dict(zip(("q", "k", *grad_names), (*out, *grads), strict=True))

    reference = run(*calls["triton"])
    results = {}
    for name, call in calls.items():
        if name == "triton":
            continue
        tensors = run(*call)
        if not all(t.is_contiguous() for t in tensors.values()):
            raise AssertionError(f"{name} returned a non-contiguous tensor")
        metrics = {key: _metrics(t, reference[key]) for key, t in tensors.items()}
        print(json.dumps({"mode": mode, "variant": name, "accuracy": metrics}), flush=True)
        results[name] = min(m["cos_sim"] for m in metrics.values())
    if min(results.values()) < COS_MIN:
        raise AssertionError(f"cos_sim below {COS_MIN}: {results}")


def _capture(fn, backward, stream):
    # Capture only after eager validation and warmup. Keep both graph pools and
    # outputs alive, including the weight-gradient zeroing inside backward.
    fwd, bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(fwd, stream=stream):
        outputs = fn()
    with torch.cuda.graph(bwd, stream=stream):
        grads = backward(outputs)

    def replay_fwd():
        fwd.replay()
        return outputs

    def replay_bwd(_):
        bwd.replay()
        return grads

    return replay_fwd, replay_bwd


def _measure(calls, grad_names, qk_bytes, args):
    # Prime compilation and autograd before graph capture or timing.
    if not args.include_v1:
        calls.pop("v1")
    for fn, bwd in calls.values():
        for _ in range(args.warmup):
            bwd(fn())
    if args.graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for name, (fn, bwd) in calls.items():
                bwd(fn())
                calls[name] = _capture(fn, bwd, stream)
        torch.cuda.current_stream().wait_stream(stream)
        for fn, bwd in calls.values():
            bwd(fn())
        _validate(calls, grad_names, "graph")
    events = [tuple(torch.cuda.Event(enable_timing=True) for _ in range(3)) for _ in range(args.iters)]
    for triplet in events:
        for event in triplet:
            event.record()
    torch.cuda.synchronize()

    samples = {name: {"fwd": [], "bwd": [], "total": []} for name in calls}
    order = list(calls)
    for _ in range(args.repeats):
        for name in order:
            fn, bwd = calls[name]
            for start, middle, stop in events:
                start.record()
                out = fn()
                middle.record()
                bwd(out)
                stop.record()
            events[-1][-1].synchronize()
            for phase, i, j in (("fwd", 0, 1), ("bwd", 1, 2), ("total", 0, 2)):
                ms = statistics.fmean(e[i].elapsed_time(e[j]) for e in events)
                if not math.isfinite(ms) or ms <= 0:
                    raise RuntimeError(f"invalid {name} {phase} event timing: {ms} ms")
                samples[name][phase].append(ms)
        order = order[1:] + order[:1]

    timings = {}
    for name, phases in samples.items():
        report = {}
        for phase, count in (("fwd", 2), ("bwd", 3), ("total", 5)):
            values = phases[phase]
            median = statistics.median(values)
            report[phase] = {
                "windows_ms": values, "median_ms": median, "stdev_ms": statistics.pstdev(values),
                "effective_gb_s": count * qk_bytes / (median * 1e6),
            }
        timings[name] = report
        print(json.dumps({"variant": name, "timings": report}), flush=True)
    return timings


def _case(args, shape, layout, trainable, *, edge=False):
    width = 64 if edge else args.table_width
    save_inv = False if edge else args.save_inv
    print(json.dumps({
        "shape_bshd": shape, "out_layout": layout, "trainable": trainable, "table_width": width,
        "save_inv": save_inv, "edge": edge,
    }), flush=True)
    arms, backward, names, qk_bytes = _workload(shape, layout, trainable, width, save_inv, edge=edge)
    calls = {name: (fn, backward) for name, fn in arms.items()}
    _validate(calls, names, "eager")
    if edge or args.check_only:
        return None
    timings = _measure(calls, names, qk_bytes, args)
    phase, limit = ("bwd", 0.45) if trainable else ("total", 0.32)
    times = {name: report[phase]["median_ms"] for name, report in timings.items()}
    gb_s = timings["v3"][phase]["effective_gb_s"]
    return {
        "shape_bshd": shape, "out_layout": layout, "trainable": trainable,
        "phase": phase, "median_ms": times, "v3_effective_gb_s": gb_s,
        "speedup_vs_triton": times["triton"] / times["v3"], "speedup_vs_v2": times["v2"] / times["v3"],
        "target_below_ms": limit, "target_met": times["v3"] < limit and (trainable or gb_s > 800),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=936)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--table-width", type=int, choices=(64, 128), default=128)
    parser.add_argument("--save-inv", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--include-v1", action="store_true")
    parser.add_argument("--graph", action="store_true", help="time graph replays instead of eager dispatch")
    args = parser.parse_args()
    if min(args.warmup, args.iters, args.repeats) < 1:
        parser.error("warmup, iters and repeats must be positive")
    library = ensure_bw_rope_loaded()
    if library is None:
        parser.error("requires a visible gfx936 wave64 HIP device")
    torch.manual_seed(args.seed)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    print(json.dumps({
        "device": props.name, "arch": props.gcnArchName, "torch": torch.__version__,
        "hip": torch.version.hip, "library": Path(library._name).name, "cos_min": COS_MIN,
        "timing": None if args.check_only else ("graph replay events" if args.graph else "eager stream events"),
        "bandwidth": "BF16 Q/K payload only",
        "options": vars(args),
    }), flush=True)
    _case(args, (2, 1, 9, 128), "bshd", True, edge=True)
    _case(args, (2, 7, 3, 128), "bhsd", True, edge=True)
    stress = []
    for shape in SHAPES:
        for trainable in (False, True):
            for layout in ("bshd", "bhsd"):
                result = _case(args, shape, layout, trainable)
                if result is not None:
                    stress.append(result)
    print(json.dumps({
        "accuracy_passed": True, "stress": stress,
        "targets_met": all(case["target_met"] for case in stress) if stress else None,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    }))


if __name__ == "__main__":
    main()
