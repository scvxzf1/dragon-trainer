"""Attribute Anima projection-gradient copies on one selected gfx936. JSONL on stdout.

Default: synthetic projection outputs and independent, dense BF16 cotangents.
--with-rope applies the native V3 Q/K transform in the self case.
--block-layers runs a separate production Block + FA2 + INT8/LoRA16 probe.
No checkpoints, optimizer, training data or model downloads.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

SHAPES = {"self": (2, 4200, 3, 16, 128), "cross": (2, 512, 2, 16, 128)}
METHODS = ("unbind", "split", "chunk", "slice")
CAT = "CatArrayBatchedCopy"
CONTIG = CAT + "_contig"
PHASES = ("forward", "backward")


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--case", choices=("both", *SHAPES), default="both")
    parser.add_argument("--method", choices=("all", *METHODS), default="all")
    parser.add_argument("--with-rope", action="store_true", help="Native V3 on self Q/K only")
    parser.add_argument("--block-layers", type=int, choices=(1, 28),
                        help="Instead run real Anima blocks with V3 and FA2 (28 needs substantial VRAM)")
    parser.add_argument("--warmup", type=int, default=3, help="Unprofiled warmups (default 3)")
    parser.add_argument("--iters", type=int, default=5, help="Unprofiled timing samples (default 5)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not (1 <= args.warmup <= 100 and 1 <= args.iters <= 100):
        parser.error("--warmup and --iters must each be in [1, 100]")
    if not 0 <= args.seed < 2**31:
        parser.error("--seed must be in [0, 2**31)")
    if args.with_rope and args.case == "cross":
        parser.error("--with-rope requires a self case")
    if args.block_layers and (args.with_rope or args.case != "both" or args.method != "all"):
        parser.error("--block-layers includes V3 and both original unbind sites. Omit micro options")
    return args


def unpack(t, method):
    if method == "unbind":
        return t.unbind(-3)
    if method == "slice":
        return tuple(t[:, :, i] for i in range(t.size(-3)))
    if method == "split":
        parts = t.split(1, dim=-3)
    elif method == "chunk":
        parts = t.chunk(t.size(-3), dim=-3)
    else:
        raise ValueError(method)
    return tuple(part.squeeze(-3) for part in parts)


def make_rope(device, length):
    from library.ops.bw_hip_rope import bw_fused_qknorm_rope_cos_sin

    angles = torch.randn(1, length, 64, device=device).repeat(1, 1, 2)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    weight = torch.ones(128, device=device, dtype=torch.bfloat16)

    def transform(parts):
        q, k, v = parts
        q, k = bw_fused_qknorm_rope_cos_sin(q, k, cos, sin, weight, weight, eps=1e-6, variant="v3")
        return q, k, v

    return transform


def region(name, profiling):
    return torch.profiler.record_function("probe::" + name) if profiling else nullcontext()


def micro_step(device, case, method, rope, seed):
    torch.manual_seed(seed)
    b, s, n, h, d = SHAPES[case]
    x = torch.randn(b, s, n * h * d, dtype=torch.bfloat16, device=device, requires_grad=True)
    dy = tuple(torch.randn(b, s, h, d, dtype=x.dtype, device=device) for _ in range(n))
    transform = make_rope(device, s) if rope else lambda parts: parts

    # Check the VJP against separate incoming gradients, outside Kineto. In
    # particular, do not use a reduction (expanded gradients) or a packed dY.
    views = unpack(x.unflatten(-1, (n, h, d)), method)
    outputs = transform(views)
    expected = torch.autograd.grad(outputs, views, dy, retain_graph=True) if rope else dy
    actual, = torch.autograd.grad(outputs, x, dy)
    packed = actual.view(b, s, n, h, d)
    if not all(torch.equal(packed[:, :, i], g) for i, g in enumerate(expected)):
        raise RuntimeError("Packed gradients disagree with the per-branch VJP")
    aliases = [y.untyped_storage().data_ptr() == x.untyped_storage().data_ptr() for y in outputs]
    if aliases != ([False, False, True] if rope else [True] * n):
        raise RuntimeError(f"Unexpected projection storage aliases: {aliases}")
    emit("layout", case=case, method=method, rope=rope, input_shape=SHAPES[case],
         output_shapes=[list(y.shape) for y in outputs], output_strides=[y.stride() for y in outputs],
         aliases=aliases, grad_strides=[g.stride() for g in expected], vjp_equal=True)

    def step(events=None, profiling=False):
        if events:
            events[0].record()
        with region("forward", profiling):
            parts = unpack(x.unflatten(-1, (n, h, d)), method)
            y = transform(parts)
        if events:
            events[1].record()
        with region("backward", profiling):
            dx, = torch.autograd.grad(y, x, dy)
        if events:
            events[2].record()
        return dx

    return step


def block_step(device, args):
    # FA2 custom-op registration happens at import. Reuse the existing
    # synthetic Block fixture, overriding its microbenchmark's fusion switches.
    os.environ["DRAGON_HIP_FA2_CUSTOMOP"] = "1"
    from bench.hygon_bw import bench_anima_bw_int8 as fixture

    switches = fixture.configure(fixture.FUSED)
    switches.update(DRAGON_DIT_TRITON_FUSION="norm,act,rope", DRAGON_BW_HIP_FUSE_ROPE="1",
                    DRAGON_BW_HIP_ROPE_VARIANT="v3", DRAGON_BW_INT8_CACHE_WT="1",
                    DRAGON_HIP_WARP_TUNE="1", DRAGON_DIT_TRITON_HIP_WAVE64="1")
    os.environ.update(switches)
    opts = argparse.Namespace(seed=args.seed, layers=args.block_layers, attn_mode="flash")
    fixture.preflight(opts)
    emit("block_config", switches=switches, layers=opts.layers, synthetic=True)
    blocks, network = fixture.build(fixture.FUSED, opts, device)
    x, dy, cond = fixture.inputs(8400, opts, device)

    def step(events=None, profiling=False):
        network.zero_grad(set_to_none=True)
        x.grad = None
        if events:
            events[0].record()
        with region("forward", profiling):
            y = x
            for index, block in enumerate(blocks):
                with region(f"block_{index}", profiling):
                    y = block(y, *cond)
        if events:
            events[1].record()
        with region("backward", profiling):
            y.backward(dy)
        if events:
            events[2].record()
        return x.grad

    return step


def measure(step, args, label):
    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    windows = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(args.iters)]
    for events in windows:
        step(events)
    torch.cuda.synchronize()
    samples = {}
    for name, i, j in (("forward", 0, 1), ("backward", 1, 2), ("total", 0, 2)):
        values = [row[i].elapsed_time(row[j]) * 1000 for row in windows]
        samples[name] = dict(raw_us=values, median_us=statistics.median(values),
                             stdev_us=statistics.pstdev(values))
    emit("timing", **label, samples=samples, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
         peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)


def join_recorder(records):
    # Kineto often reports [[], []] for TensorList arguments. Save only
    # metadata on the extra profiled VJP. Never keep tensor references here.
    from torch.utils._python_dispatch import TorchDispatchMode

    class Joins(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func not in (torch.ops.aten.cat.default, torch.ops.aten.stack.default):
                return func(*args, **kwargs)
            tag = f"probe::join_{len(records)}"
            row = records[tag] = dict(op=str(func), input_shapes=[list(x.shape) for x in args[0]],
                                      input_strides=[x.stride() for x in args[0]],
                                      dim=args[1] if len(args) > 1 else kwargs.get("dim", 0))
            with torch.profiler.record_function(tag):
                out = func(*args, **kwargs)
            row["output_shape"] = list(out.shape)
            return out

    return Joins()


def parents(event):
    while event is not None:
        yield event
        event = event.cpu_parent


def correlated_copies(prof, cpu, gpu):
    # CPU FunctionEvent.kernels holds direct links only. Independently check
    # the device event multiset. Some HIP builds expose links only in Kineto.
    copies = [(e, k.name, k.duration) for e in cpu for k in e.kernels if CAT in k.name]
    actual = Counter(e.name for e in gpu if CAT in e.name)
    if Counter(name for _, name, _ in copies) == actual:
        return copies
    raw = prof.profiler.kineto_results
    by_id = {e.id: e for e in cpu}
    copies = []
    for kernel in raw.events():
        if kernel.device_type().name not in ("CUDA", "HIP") or CAT not in kernel.name():
            continue
        parent = by_id.get(kernel.linked_correlation_id())
        copies.append((parent, kernel.name(), (kernel.end_ns() - kernel.start_ns()) / 1000))
    if Counter(name for _, name, _ in copies) != actual or any(e is None for e, _, _ in copies):
        raise RuntimeError(f"Missing CPU correlations for device events: {dict(actual)}")
    return copies


def forward_sites(cpu):
    # Kineto propagates the forward sequence number to the backward node.
    # Do not assume the order in which the engine visited branches.
    sites = {}
    for e in cpu:
        if e.name != "aten::unbind" or e.sequence_nr < 0 or not e.input_shapes:
            continue
        if tuple(e.input_shapes[0]) not in SHAPES.values():
            continue
        block = next((p.name for p in parents(e) if p.name.startswith("probe::block_")), None)
        sites[e.sequence_nr] = dict(input_shape=e.input_shapes[0], block=block)
    return sites


def describe_copy(event, name, duration, records, sites):
    chain = list(parents(event))
    names = [e.name for e in chain]
    phase = next((p for p in PHASES if "probe::" + p in names), "unknown")
    join = next((records[n] for n in names if n in records), None)
    # Some builds correlate to the outer dispatcher entry enclosing the tag.
    if join is None:
        tags = [child.name for e in chain if e.name in ("aten::cat", "aten::stack")
                for child in e.cpu_children if child.name in records]
        if len(tags) == 1:
            join = records[tags[0]]
    unbind = next((e for e in chain if e.name.startswith("UnbindBackward")), None)
    site = sites.get(unbind.sequence_nr) if unbind is not None else None
    frames = next((e.stack for e in chain if e.stack), [])
    # A stack may use cat on the original rank followed by a view. Report
    # the actual view operand separately from the logical stack result.
    views = [child.input_shapes[0] for e in chain if e.name == "aten::stack"
             for child in e.cpu_children if child.name == "aten::view" and child.input_shapes]
    source = "other"
    if join:
        for case, shape in SHAPES.items():
            if tuple(join["output_shape"]) == shape and len(join["input_shapes"]) == shape[2]:
                source = case
    return dict(kernel=name, duration_us=duration, phase=phase, source=source, join=join,
                forward_unbind=site, unbind_backward=unbind is not None,
                stack_view_inputs=views, cpu_parents=names, python_stack=frames[:12],
                cpu_op=event.name, cpu_id=event.id, profiler_input_shapes=event.input_shapes)


def profile(step, label):
    records = {}
    activity = torch.profiler.ProfilerActivity
    # Keep the CPU phase marker around autograd worker calls in this pass.
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        with torch.profiler.profile(activities=[activity.CPU, activity.CUDA],
                                    record_shapes=True, with_stack=True) as prof:
            with join_recorder(records):
                step(profiling=True)
            torch.cuda.synchronize()
    events = prof.events()
    cpu = [e for e in events if e.device_type.name == "CPU"]
    gpu = [e for e in events if e.device_type.name in ("CUDA", "HIP")]
    if not gpu:
        raise RuntimeError("No device events. Check DTK Kineto/ROCtracer before interpreting zero counts")
    copies = correlated_copies(prof, cpu, gpu)
    sites = forward_sites(cpu)
    counts = Counter()
    totals = Counter()
    unbind_hits = Counter()
    linked_layers = Counter()
    valid = True
    for e, name, duration in copies:
        row = describe_copy(e, name, duration, records, sites)
        emit("copy", **label, **row)
        key = "/".join((row["phase"], row["source"], "contig" if CONTIG in name else "other"))
        counts[key] += 1
        totals[key] += duration
        if CONTIG in name and row["unbind_backward"] and row["phase"] == "backward":
            unbind_hits[row["source"]] += 1
            site = row["forward_unbind"]
            if site and site["block"]:
                linked_layers[(site["block"], row["source"])] += 1
                if tuple(site["input_shape"]) != SHAPES.get(row["source"]):
                    valid = False
        if duration <= 0 or row["phase"] == "unknown" or row["join"] is None:
            valid = False
    ops = Counter(e.name for e in cpu if e.name in {
        "aten::stack", "aten::cat", "aten::unbind", "aten::split", "aten::chunk",
        "aten::select_backward", "aten::slice_backward", "aten::zero_", "aten::copy_",
        "aten::add", "aten::add_", "aten::contiguous", "aten::clone",
    })
    v3 = sum("rope_kernel_v3" in e.name for e in gpu)
    if label["rope"] and v3 != 2 * label.get("layers", 1):
        valid = False
    if label["method"] == "unbind" and not records:
        valid = False
    paired = None
    if "layers" in label:
        paired = (len(copies) == 2 * label["layers"] and all(
            linked_layers[(f"probe::block_{i}", case)] == 1
            for i in range(label["layers"]) for case in SHAPES
        ))
    emit("profile", **label, device_events=len(gpu), cpu_counts=ops, joins=list(records.values()),
         rope_v3_count=v3, cat_array_count=len(copies), contig_count=sum(CONTIG in n for _, n, _ in copies),
         triggering_cpu_calls=len({e.id for e, _, _ in copies}), contig_unbind_backward=unbind_hits,
         one_contig_per_unbind_per_block=paired,
         by_phase_source_variant=counts, kernel_us=totals, attribution_complete=valid)
    return valid


def run(args):
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Select one idle gfx936 GPU in a ROCm/DTK PyTorch environment")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    if str(getattr(props, "gcnArchName", "")).split(":")[0] != "gfx936" or props.warp_size != 64:
        raise RuntimeError(f"Expected gfx936 Wave64, got {props}")
    emit("setup", args=vars(args), torch=torch.__version__, hip=torch.version.hip,
         python=sys.version.split()[0], device=str(device), properties=str(props),
         free_gib=torch.cuda.mem_get_info(device)[0] / 2**30)
    if args.block_layers:
        label = dict(case="block", layers=args.block_layers, method="unbind", rope=True)
        step = block_step(device, args)
        measure(step, args, label)
        return profile(step, label)
    valid = True
    for case in SHAPES if args.case == "both" else (args.case,):
        for method in METHODS if args.method == "all" else (args.method,):
            label = dict(case=case, method=method, rope=args.with_rope and case == "self")
            step = micro_step(device, **label, seed=args.seed)
            measure(step, args, label)
            valid &= profile(step, label)
            del step
    return valid


if __name__ == "__main__":
    options = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        import torch

        ok = run(options)
    except Exception as exc:
        emit("error", error=type(exc).__name__, reason=str(exc))
        raise
    emit("complete", attribution_complete=ok)
    sys.exit(0 if ok else 1)
