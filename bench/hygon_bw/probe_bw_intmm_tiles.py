"""gfx936 synthetic MOSS INT8 tile sweep and optional real single-block trace.

python bench/hygon_bw/probe_bw_intmm_tiles.py --profile
python bench/hygon_bw/probe_bw_intmm_tiles.py --profile-layer

The sweep needs only ROCm PyTorch. The layer trace uses repository HIP ops,
Triton and FlashAttention with synthetic weights. No model downloads.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import os
from pathlib import Path
import random
import statistics
import sys

import torch

SHAPES = {
    "q": (3072, 3072), "k": (3072, 3072), "v": (3072, 3072), "o": (3072, 3072),
    "ffn_up_gate": (3072, 16384), "ffn_down": (8192, 3072),
}
ROWS = (4032, 4200, 4224, 4370, 4416, 8740)
ACTIVITIES = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]


@dataclass
class Arm:
    name: str
    lhs: torch.Tensor
    rhs: torch.Tensor
    rows: int
    align: str
    swap: bool = False
    materialize: bool = False
    pad_each: bool = False

    def __call__(self):
        a = self.lhs
        if self.pad_each:
            a = torch.nn.functional.pad(a, (0, 0, 0, self.rows - a.size(0)))
        result = torch._int_mm(a, self.rhs)
        if self.swap:
            result = result.T
        return result.contiguous() if self.materialize else result


def _arms(m, x, w, wt, direction):
    # W is the production packed [K,N] weight. WT is a separate [N,K] buffer.
    pads = defaultdict(list)
    pads[m].append("raw")
    for alignment in (64, 128, 256):
        pads[(m + alignment - 1) // alignment * alignment].append(str(alignment))
    rhs = w if direction == "fwd" else w.T
    for rows, labels in pads.items():
        align = ",".join(labels)
        a = x[:rows]
        yield Arm("current", a, rhs, rows, align)
        yield Arm("pre_NK", a, wt.T if direction == "fwd" else wt, rows, align)
        if direction == "bwd":
            yield Arm("swap_view", w, a.T, rows, align, swap=True)
            yield Arm("swap_contig", w, a.T, rows, align, swap=True, materialize=True)
        if rows > m:
            yield Arm("current_pad_each", x[:m], rhs, rows, align, pad_each=True)


def _check_reference(a, b, ref):
    # Independent integer dot products at corners and in the interior.
    m, n = ref.shape
    for i, j in ((0, 0), (m // 2, n // 2), (m - 1, n - 1)):
        expected = (a[i].long() * b[:, j].long()).sum()
        if ref.dtype != torch.int32 or ref[i, j].item() != expected.item():
            raise AssertionError(f"incorrect baseline INT32 value at {i},{j}")


def _validated(tag, arms, m):
    base = arms[0]
    ref = base()
    _check_reference(base.lhs, base.rhs, ref)
    valid = []
    for arm in arms:
        try:
            out = arm()
        except RuntimeError as exc:
            # In swapped GEMM the original M becomes output width, which
            # some _int_mm builds constrain to a multiple of eight.
            reason = " ".join(str(exc).split())
            if not arm.swap or not any(s in reason.lower() for s in (
                "multiple", "divisible", "align", "stride", "size", "shape", "not supported", "unsupported",
            )):
                raise
            torch.cuda.synchronize()
            print("unsupported", *tag, arm.name, arm.rows, reason, sep="\t", flush=True)
            continue
        if (out.dtype != torch.int32 or out.shape != (arm.rows, ref.size(1))
                or not torch.equal(out[:m], ref) or (arm.rows > m and torch.count_nonzero(out[m:]).item())):
            raise AssertionError(f"INT32 mismatch: {tag} {arm.name} padded_M={arm.rows}")
        if (not arm.swap or arm.materialize) and not out.is_contiguous():
            raise AssertionError(f"unexpected strided output: {tag} {arm.name}")
        valid.append(arm)
        del out
    return valid


def _measure(arms, args):
    samples = [[] for _ in arms]
    order = list(range(len(arms)))
    rng = random.Random(args.seed)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(args.warmup):
        for arm in arms:
            arm()
    torch.cuda.synchronize()
    for _ in range(args.repeats):
        rng.shuffle(order)
        for index in order:
            run = arms[index]
            start.record()
            for _ in range(args.iters):
                run()
            end.record()
            end.synchronize()
            samples[index].append(start.elapsed_time(end) / args.iters)
    return samples


def _linked(event):
    # Kineto attaches device kernels to launching CPU ops. Also visit nested
    # ops (e.g. aten::copy_ below aten::contiguous).
    yield from ((k.name, k.duration) for k in event.kernels if k.name != event.name)
    for child in event.cpu_children:
        yield from _linked(child)


def _device_events(events):
    return [(e.name, e.time_range.elapsed_us()) for e in events
            if e.device_type.name in ("CUDA", "HIP")]


def _profile(arms):
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=ACTIVITIES, record_shapes=True) as prof:
        for i, arm in enumerate(arms):
            with torch.profiler.record_function(f"tile/{i}"):
                arm()
        torch.cuda.synchronize()
    events = prof.events()
    by_arm = {e.name: list(_linked(e)) for e in events if e.name.startswith("tile/")}
    raw = _device_events(events)
    if raw and sum(map(len, by_arm.values())) != len(raw):
        # Partial correlations could leave only the pad/copy names for an arm.
        by_arm.clear()
    for i, arm in enumerate(arms):
        kernels = by_arm.get(f"tile/{i}", [])
        if not kernels:
            # DTK builds without CPU -> HIP correlations can still report
            # device events. Re-profile just this arm to avoid mixing names.
            with torch.profiler.profile(activities=ACTIVITIES) as one:
                arm()
                torch.cuda.synchronize()
            kernels = _device_events(one.events())
        if not kernels:
            raise RuntimeError(f"Missing Kineto HIP records for {arm.name}, M={arm.rows}")
        yield kernels


def _layout(tensor, rows=None):
    shape = (rows or tensor.size(0), tensor.size(1))
    return f"{shape[0]}x{shape[1]}@{tensor.stride(0)},{tensor.stride(1)}"


@torch.no_grad()
def _case(args, m, projection, direction):
    k, n = SHAPES[projection]
    tag = (m, projection, direction)
    outer = (m + 255) // 256 * 256
    w = torch.randint(-127, 128, (k, n), device="cuda", dtype=torch.int8)
    wt = w.T.contiguous()
    x = torch.randint(-127, 128, (outer, k if direction == "fwd" else n),
                      device="cuda", dtype=torch.int8)
    x[m:].zero_()
    arms = _validated(tag, list(_arms(m, x, w, wt, direction)), m)
    print(f"# {tag} int32_exact=True checked={len(arms)}", flush=True)
    samples = _measure(arms, args)
    baseline = statistics.median(samples[0])
    for arm, raw in zip(arms, samples, strict=True):
        ms = statistics.median(raw)
        useful = 2 * m * k * n / (ms * 1e9)
        actual = useful * arm.rows / m
        lhs = _layout(arm.lhs, arm.rows if arm.pad_each else None)
        print("time", *tag, k, n, arm.name, arm.rows, arm.align, lhs, _layout(arm.rhs),
              "strided" if arm.swap and not arm.materialize else "contiguous",
              f"{ms:.6f}", f"{statistics.pstdev(raw):.6f}", f"{useful:.3f}", f"{actual:.3f}",
              f"{baseline / ms:.4f}", ",".join(f"{v:.6f}" for v in raw), sep="\t", flush=True)
    if args.profile:
        for arm, kernels in zip(arms, _profile(arms), strict=True):
            for index, (name, us) in enumerate(kernels):
                print("kernel", *tag, arm.name, arm.rows, index, f"{us:.3f}", name, sep="\t")
    return baseline


def _sweep(args):
    print("time\tM\tprojection\tdir\tK\tN\tarm\tMp\talign\tA@stride\tB@stride\tout\tmedian_ms"
          "\tsd_ms\tuseful_TOPS\texecuted_TOPS\tspeedup_vs_raw\tsamples_ms")
    print("unsupported\tM\tprojection\tdir\tarm\tMp\treason")
    if args.profile:
        print("kernel\tM\tprojection\tdir\tarm\tMp\tindex\tdt_us\tname")
    for m in args.m:
        for direction in ("fwd", "bwd"):
            times = {p: _case(args, m, p, direction) for p in args.projections}
            slow = max(times, key=times.get)
            print(f"# M={m} {direction} current raw slowest={slow} median_ms={times[slow]:.6f}"
                  f" sum_of_medians_ms={sum(times.values()):.6f}", flush=True)


# Separate diagnostic window. The graph below uses the repository's actual
# projection Function, norm/quant, attention, SiTU and residual implementations.
def _node_marker(label):
    def mark(_):
        # A child marker identifies the enclosing engine evaluation, including
        # InputBuffer adds that happen after the Python backward has returned.
        with torch.profiler.record_function(f"node/{label}"):
            pass
    return mark


def _projection(name, layer, bw, lib, leaves):
    k, n = SHAPES[name]
    if layer.weight.shape != (n, k):
        raise RuntimeError(f"Unexpected {name} weight shape {layer.weight.shape}")
    bw.make_bw_rowwise_forward(layer, backend="rocblas", pack_device=layer.weight.device)
    down = layer.weight.new_empty((16, k)).normal_(std=0.02).requires_grad_()
    up = layer.weight.new_empty((n, 16)).normal_(std=0.02).requires_grad_()
    for kind, p in (("down", down), ("up", up)):
        p.register_post_accumulate_grad_hook(_node_marker(f"grad.{name}.{kind}"))
        leaves.append(p)

    def forward(x):
        if name in ("q", "ffn_up_gate"):
            if type(x.grad_fn).__name__ != "_BWNormModQuantBackward":
                raise RuntimeError(f"{name}: BW norm/quant fallback")
            branch = "norm1" if name == "q" else "res_norm2"
            x.grad_fn.register_prehook(_node_marker(branch))
        with torch.profiler.record_function(f"proj/{name}.fwd"):
            out = bw._BWRowwiseLoRA16Fn.apply(
                x, layer._bw_i8_weight, layer._bw_i8_scale_bits.view(torch.float32),
                None, down, up, 1.0, "rocblas", lib,
            )
        out.grad_fn.register_prehook(_node_marker(f"{name}.bwd"))
        return out

    return forward


def _layer_workload(device):
    os.environ.update(
        DRAGON_BW_INT8_BACKEND="rocblas", DRAGON_BW_INT8_FUSE_LORA="1",
        DRAGON_BW_INT8_FUSE_LORA_BWD="1", DRAGON_BW_HIP_LORA_FWD_VARIANT="v4_lds16",
        DRAGON_BW_HIP_LORA_BWD_VARIANT="v4_lds16", DRAGON_BW_HIP_FUSE_SITU="1",
        DRAGON_BW_HIP_SITU_VARIANT="v4", DRAGON_BW_HIP_FUSE_ROPE="1",
        DRAGON_BW_HIP_ROPE_VARIANT="v3", DRAGON_BW_HIP_FUSE_RESIDUAL="1",
        DRAGON_BW_HIP_FUSE_NORM_QUANT="1", DRAGON_BW_HIP_SHARE_QKV_QUANT="1",
        DRAGON_MOSS_HIP_TRITON_FUSION="1", MOSS_TRITON_FUSION="all",
        DRAGON_DIT_TRITON_FUSION="all", DRAGON_HIP_FA2_CUSTOMOP="1",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from library.models.moss_image.math import _Block, _rope_tables
    from library.quantization import _jetfire_hip_ops as bw

    lib = bw.ensure_bw_hip_loaded(device)
    if lib is None or any(bw._bw_lora16_epilogue(device, "v4_lds16", backward=b) is None
                          for b in (False, True)):
        raise RuntimeError("ALL_R2_FUSED needs BW HIP and both v4_lds16 epilogues")
    block = _Block(3072, 8192, 24).to(device=device, dtype=torch.bfloat16).requires_grad_(False)
    block.attn_mode = "flash"
    leaves = []
    for name, layer in block.proj.items():
        layer.forward = _projection(name, layer, bw, lib, leaves)

    x = torch.randn(1, 4370, 3072, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    modulation = x.new_empty((1, 6, 3072)).normal_(std=0.125)
    angle = torch.randn(1, 4370, 64, device=device)
    rope = torch.cat((angle.sin(), angle.cos()), -1)
    tables = _rope_tables(rope)

    def step():
        x.grad = None
        y = block(x, rope, modulation, tables=tables)
        if not getattr(y.grad_fn, "bw_residual", False):
            raise RuntimeError("BW residual fallback")
        y.backward(dy)

    return step, leaves, x


def _ancestors(event):
    while event is not None:
        yield event
        event = event.cpu_parent


def _owners(events):
    # Equal Q/K/V shapes must never be disambiguated by presumed execution order.
    tags = {}
    for event in events:
        if event.name.startswith("proj/"):
            tags[id(event)] = event.name.split("/", 1)[1]
        elif event.name.startswith("node/"):
            for parent in _ancestors(event):
                if parent.name.startswith("autograd::engine::evaluate_function"):
                    tags[id(parent)] = event.name.split("/", 1)[1]
                    break
    return tags


def _site(owner, event):
    if event.name == "aten::_int_mm":
        return "_jetfire_hip_ops.py:470" if owner.endswith(".fwd") else "_jetfire_hip_ops.py:308"
    if event.name == "aten::mm":
        if len(event.input_shapes) < 2 or any(len(s) != 2 for s in event.input_shapes[:2]):
            return "missing_shapes"
        a, b = event.input_shapes[:2]
        if owner.endswith(".fwd"):
            return "lx@_jetfire_hip_ops.py:447"
        if a[0] == 16:
            return "d_down@_jetfire_hip_ops.py:500"
        if a[1] == 16:
            return "dx_fallback@_jetfire_hip_ops.py:515"
        if b[1] == 16:
            return ("d_up@_jetfire_hip_ops.py:498" if a[1] == 4370
                    else "d_lx@_jetfire_hip_ops.py:499")
    if owner.startswith("grad."):
        return "AccumulateGrad"
    if (owner in ("q.bwd", "k.bwd", "v.bwd") and event.input_shapes
            and tuple(event.input_shapes[0]) == (1, 4370, 3072)):
        return "InputBuffer:shared_y@math.py:361"
    if owner == "norm1":
        return "InputBuffer:x@math.py:408,440"
    return "inspect_stack"


def _bf16_add(name):
    return "CUDAFunctor_add" in name and "BFloat16" in name


def _layer_events(events, mode):
    tags = _owners(events)
    counts = Counter()
    groups = defaultdict(list)
    missing = []
    for i, event in enumerate(events):
        if event.name not in {"aten::_int_mm", "aten::mm", "aten::add", "aten::add_"}:
            continue
        parents = list(_ancestors(event))
        owner = next((tags[id(p)] for p in parents if id(p) in tags), "?")
        site = _site(owner, event) if owner != "?" else "unresolved"
        stack = " > ".join(p.name for p in reversed(parents))
        py = " > ".join(" ".join(frame.split()) for frame in event.stack or []) or "-"
        kernels = list(_linked(event))
        counts[event.name] += 1
        if not kernels or site in {"unresolved", "missing_shapes", "inspect_stack"}:
            missing.append(i)
        for kernel, us in kernels or [("UNLINKED", None)]:
            dt = f"{us:.3f}" if us is not None else "NA"
            print("op", mode, i, owner, site, event.name, event.input_shapes, dt, kernel, stack, py, sep="\t")
            if us is not None:
                groups[event.name, kernel].append((i, us))
    for (op, kernel), hits in groups.items():
        print("group", mode, op, len(hits), f"{sum(t for _, t in hits):.3f}",
              ",".join(str(i) for i, _ in hits), kernel, sep="\t")
    adds = [us for (op, kernel), hits in groups.items() if _bf16_add(kernel) for _, us in hits]
    raw_adds = [us for name, us in _device_events(events) if _bf16_add(name)]
    if raw_adds and len(raw_adds) != len(adds):
        missing.append("device_add_count_mismatch")
    print(f"# {mode} ATen={dict(counts)} CUDAFunctor_add_BF16={len(adds)} "
          f"sum_us={sum(adds):.3f} unresolved={missing}", flush=True)
    return counts, missing


def _profile_layer(device):
    print("# synthetic MOSS B=1 M=4370 r=16 BF16 FA2 frozen norm/mod, no checkpoint, scale=1")
    step, leaves, x = _layer_workload(device)
    step()  # Compile and initialize outside both diagnostic windows.
    torch.cuda.synchronize()
    for p in leaves:
        p.grad = None
    print("op\tgrads\tevent_id\towner\tsite\taten\tinput_shapes\tdt_us\tkernel\tcpu_stack\tpython_stack")
    print("group\tgrads\taten\tcalls\tsum_us\tevent_ids\tkernel")
    incomplete = False
    for mode in ("cleared", "retained"):
        with torch.profiler.profile(activities=ACTIVITIES, record_shapes=True, with_stack=True) as prof:
            step()
            torch.cuda.synchronize()
        if any(p.grad is None or not torch.isfinite(p.grad).all().item() for p in [x, *leaves]):
            raise AssertionError(f"{mode}: missing or nonfinite gradients")
        events = prof.events()
        counts, unresolved = _layer_events(events, mode)
        for name in ("_BWSituGLUBackward", "_BWRoPEBackward"):
            if not any(name in e.name for e in events):
                raise RuntimeError(f"{mode}: missing {name}, check R2 flags and HIP libraries")
        if unresolved or counts["aten::_int_mm"] != 12 or counts["aten::mm"] != 24:
            incomplete = True
    if incomplete:
        raise RuntimeError("Incomplete layer attribution or unexpected GEMM count. Inspect op/group rows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, nargs="+", default=ROWS)
    parser.add_argument("--projections", choices=tuple(SHAPES), nargs="+", default=tuple(SHAPES))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=936)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--profile", action="store_true", help="record a separate Kineto pass per tile group")
    parser.add_argument("--profile-layer", action="store_true",
                        help="trace the M=4370 block only, or after the sweep if --profile is also set")
    args = parser.parse_args()
    if min(args.m) < 17 or min(args.warmup, args.iters, args.repeats) < 1:
        parser.error("M >= 17 and positive timing counts required")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ROCm PyTorch and a visible gfx936 are required")
    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    props = torch.cuda.get_device_properties(device)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
        raise RuntimeError(f"Expected gfx936, got {props}")
    torch.cuda.reset_peak_memory_stats()
    print(f"# {props} arch={props.gcnArchName} torch={torch.__version__} hip={torch.version.hip} {args}",
          flush=True)
    if not args.profile_layer or args.profile:
        torch.manual_seed(args.seed)
        _sweep(args)
    if args.profile_layer:
        torch.manual_seed(args.seed)
        _profile_layer(device)
    print(f"# peak_allocated_MiB={torch.cuda.max_memory_allocated() / 2**20:.1f} "
          f"peak_reserved_MiB={torch.cuda.max_memory_reserved() / 2**20:.1f}")


if __name__ == "__main__":
    main()
