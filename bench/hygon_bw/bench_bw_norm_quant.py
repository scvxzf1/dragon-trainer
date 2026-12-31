"""BW Wave64 operator check and event timings. Run on an idle gfx936:

    python bench/hygon_bw/bench_bw_norm_quant.py [--check-only]

Reference: the repository's Triton norm_mod and native bw_quant_rw_bf16.
Backward timings call the reference Function.backward on its real saved
context, excluding autograd graph traversal. Times include output allocation,
gradient zeroing/reductions and any host launch gaps in the event window.
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.ops import bw_hip_norm_quant as bw
from library.ops import norm_mod as ref
from library.quantization import _jetfire_hip_ops as quant

MIN_COS = 0.9999
MAX_SCALE_REL = 1e-4
MAX_LSB = 1


def _compare(name, actual, expected):
    if expected is None or actual is None:
        if actual is not expected:
            raise AssertionError(f"{name}: gradient presence differs")
        return
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: {actual.shape} vs {expected.shape}")
    a, b = actual.detach().float().reshape(-1), expected.detach().float().reshape(-1)
    if not (torch.isfinite(a).all().item() and torch.isfinite(b).all().item()):
        raise AssertionError(f"{name}: finite=False")
    na, nb = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    if (na * nb).item() == 0:
        cos = float(torch.equal(a, b))
    else:
        cos = ((a * b).sum() / (na * nb)).item()
    extra = ""
    if name == "q_y":
        lsb = int((a - b).abs().max().item())
        extra = f" max_lsb={lsb}"
        if lsb > MAX_LSB:
            raise AssertionError(f"{name}:{extra}")
    if name in ("s_y", "stats"):
        rel = torch.where(b == 0, torch.where(a == 0, 0.0, math.inf), (a - b).abs() / b.abs())
        error = rel.max().item()
        extra = f" max_rel_err={error:.7g}"
        if not error < MAX_SCALE_REL:
            raise AssertionError(f"{name}:{extra} row={rel.argmax().item()}")
    print(f"  {name:<9} finite=True cos={cos:.8f}{extra}")
    if not math.isfinite(cos) or cos < MIN_COS:
        raise AssertionError(f"{name}: cosine below {MIN_COS}")


def _check_forward(result, y, x_next, stats, q, s, emit):
    if result.q_y.dtype != torch.int8 or result.s_y.dtype != torch.float32 or result.stats.dtype != torch.float32:
        raise AssertionError("Invalid output dtypes")
    if x_next is not None:
        if result.x_next.dtype != torch.bfloat16:
            raise AssertionError("Expected BF16 X_NEXT")
        _compare("x_next", result.x_next, x_next)
    if emit:
        if result.y_bf16 is None or result.y_bf16.dtype != torch.bfloat16:
            raise AssertionError("Expected BF16 Y")
        _compare("y_bf16", result.y_bf16, y)
    elif result.y_bf16 is not None:
        raise AssertionError("Unexpected Y allocation with emit_y=False")
    _compare("stats", result.stats, stats)
    _compare("q_y", result.q_y, q)
    _compare("s_y", result.s_y, s)


def _check_grads(actual, params, outputs, upstream):
    active = {k: p for k, p in params.items() if p is not None and p.requires_grad}
    grads = torch.autograd.grad(outputs, tuple(active.values()), upstream, retain_graph=True)
    expected = dict(zip(active, grads, strict=True))
    for key, grad in actual._asdict().items():
        if grad is not None:
            dtype = torch.bfloat16 if key in ("dx", "dout") else torch.float32
            if grad.dtype != dtype:
                raise AssertionError(f"{key}: expected {dtype}, found {grad.dtype}")
        _compare(key, grad, expected.get(key))


@torch.no_grad()
def _time_group(label, arms, args):
    if args.check_only:
        return
    for run in arms.values():
        for _ in range(args.warmup):
            run()
    torch.cuda.synchronize()
    times = {name: [] for name in arms}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for rep in range(args.repeats):
        order = list(arms)
        if rep % 2:
            order.reverse()
        for name in order:
            run = arms[name]
            start.record()
            for _ in range(args.iters):
                run()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end) / args.iters)
    baseline = statistics.median(next(iter(times.values())))
    for name, samples in times.items():
        ms = statistics.median(samples)
        print(f"{label} {name} median_ms={ms:.6f} speedup={baseline / ms:.3f}x "
              f"samples_ms={[round(v, 6) for v in samples]}", flush=True)


def _norm_case(data, residual, lib, args):
    x, out, gate, w, scale, shift, dy, upstream, ids, offset = data
    label = "res_gate_norm_mod" if residual else "norm_mod"
    print(f"Checking {label}")
    kw = {"sample_ids": ids, "weight_offset": offset}
    if residual:
        inputs = (x, out, gate, w, scale, shift)
        reference = ref.fused_residual_gate_norm_mod
        native = bw.bw_res_gate_norm_mod_quant_rw_bf16
        x_next, y = reference(*inputs, **kw)
    else:
        inputs = (x, w, scale, shift)
        reference = ref.fused_rmsnorm_mod
        native = bw.bw_norm_mod_quant_rw_bf16
        x_next, y = None, reference(*inputs, **kw)
    ctx = y.grad_fn
    stats = ctx.saved_tensors[-1].reshape(-1)
    q, s = quant.bw_quantize_rowwise(y.view(-1, x.shape[-1]), lib)
    result = native(*inputs, **kw, emit_y=True)
    _check_forward(result, y, x_next, stats, q, s, True)
    print(f"Checking {label} emit_y=False")
    compact = native(*inputs, **kw, emit_y=False)
    _check_forward(compact, y, x_next, stats, q, s, False)
    if not torch.equal(result.q_y, compact.q_y) or not torch.equal(result.s_y, compact.s_y):
        raise AssertionError("emit_y changed quantization")

    def reference_fwd():
        value = reference(*inputs, **kw)
        return quant.bw_quantize_rowwise((value[1] if residual else value).view(-1, x.shape[-1]), lib)

    def native_bwd():
        return bw.bw_norm_mod_bwd_fast_bf16(
            result.x_next if residual else x, dy, result.stats, w, scale, shift, **kw,
            dx_next=upstream if residual else None, gate=gate if residual else None,
            out=out if residual and gate.requires_grad else None,
        )

    def reference_bwd():
        if residual:
            return ref._ResidualGateNormMod.backward(ctx, upstream, dy)
        return ref._NormMod.backward(ctx, dy)

    print(f"Checking {label} backward")
    params = {"dx": x, "dweight": w, "dscale": scale, "dshift": shift}
    if residual:
        params.update(dout=out, dgate=gate)
    _check_grads(native_bwd(), params, (x_next, y) if residual else (y,),
                 (upstream, dy) if residual else (dy,))
    _time_group(label + "_fwd", {
        "triton+bw_quant": reference_fwd,
        "hip+emit_y": lambda: native(*inputs, **kw, emit_y=True),
        "hip": lambda: native(*inputs, **kw, emit_y=False),
    }, args)
    _time_group(label + "_bwd", {"triton": reference_bwd, "hip": native_bwd}, args)


def _residual_case(data, args):
    x, out, gate, _, _, _, dy, _, ids, _ = data
    print("Checking residual")
    y = ref.fused_residual_gate(x, out, gate, sample_ids=ids)
    _compare("residual", bw.bw_res_gate_fwd_bf16(x, out, gate, sample_ids=ids), y)

    def native_bwd():
        return bw.bw_res_gate_bwd_bf16(dy, gate, out if gate.requires_grad else None, sample_ids=ids)

    _check_grads(native_bwd(), {"dx": x, "dout": out, "dgate": gate}, (y,), (dy,))
    _time_group("residual_fwd", {
        "triton": lambda: ref.fused_residual_gate(x, out, gate, sample_ids=ids),
        "hip": lambda: bw.bw_res_gate_fwd_bf16(x, out, gate, sample_ids=ids),
    }, args)
    _time_group("residual_bwd", {
        "triton": lambda: ref._ResidualGate.backward(y.grad_fn, dy),
        "hip": native_bwd,
    }, args)


def _inputs(device, train, rows=4370, dim=3072, *, packed=False):
    def rand(*shape, factor=1.0):
        return (torch.randn(shape, device=device, dtype=torch.float32) * factor).bfloat16()

    shape = (rows, dim) if packed else (1, rows, dim)
    batch = 2 if packed else 1
    x, out, dy, upstream = (rand(*shape) for _ in range(4))
    gate, scale, shift = (rand(batch, dim, factor=0.25).requires_grad_(train) for _ in range(3))
    w = (1 + rand(dim, factor=0.1)).requires_grad_(train)
    ids = None
    if packed:
        ids = torch.arange(rows, dtype=torch.int32, device=device) % batch
        x[0].zero_()
        out[0].zero_()
        if dim % 8:
            w, shift = None, None  # Also exercise zero amax and the unit-weight path.
    return (x.requires_grad_(), out.requires_grad_(), gate, w, scale, shift,
            dy, upstream, ids, 0.25 if packed else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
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
    print(f"{torch.cuda.get_device_properties(device)} torch={torch.__version__} hip={torch.version.hip}")
    print(f"{args} cos>={MIN_COS} max_lsb<={MAX_LSB} max_scale_rel_err<{MAX_SCALE_REL}")
    hip_lib = bw.ensure_bw_hip_norm_quant_loaded(device)
    lib = quant.ensure_bw_hip_loaded(device)
    if lib is None:
        raise RuntimeError("Reference bw_quant_rw_bf16 unavailable")
    print(f"native={hip_lib._name} reference={lib._name}")
    torch.manual_seed(args.seed)
    for train in (False, True):
        print(f"B=1 M=4370 D=3072 BF16 train_weight_mod_gate={train}", flush=True)
        data = _inputs(device, train)
        for residual in (False, True):
            _norm_case(data, residual, lib, args)
        _residual_case(data, args)
    args.check_only = True
    for dim in (13, 8192):
        print(f"Packed sample_ids boundary check B=2 M=7 D={dim}", flush=True)
        data = _inputs(device, True, rows=7, dim=dim, packed=True)
        _norm_case(data, True, lib, args)
        _residual_case(data, args)
    torch.cuda.synchronize()
    print("PASS")


if __name__ == "__main__":
    main()
