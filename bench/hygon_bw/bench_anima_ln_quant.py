"""Anima 28L pre-norm operator checks and event timings on an idle gfx936.

    python bench/hygon_bw/bench_anima_ln_quant.py --m 4032,4200,4224,8400 --batch 2 --dim 2048

Each M is total flattened rows. Compare Triton + Jetfire against one HIP
forward, then the real Triton Function.backward (_norm_mod_bwd_dx and any
reductions) against HIP backward including BF16 gradient casts. Event windows
include allocations and launch gaps, exclude compilation, checks and autograd
graph traversal. The 28-layer estimate weights one plain and two gated calls
per layer. It excludes Q/K norms, recomputation and the rest of the model.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.ops import bw_hip_layernorm_quant as bw
from library.ops import norm_mod as triton_ref
from library.quantization import _jetfire_hip_ops as jetfire

EPS = 1e-6
SEED = 936


def _emit(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


@torch.no_grad()
def _compare(name, actual, expected):
    if actual is None or expected is None:
        if actual is not expected:
            raise AssertionError(f"{name} presence differs")
        return None
    dtype = torch.float32 if name in ("dscale", "dshift", "dgate") else expected.dtype
    if actual.shape != expected.shape or actual.dtype != dtype:
        raise AssertionError(f"{name} expected {tuple(expected.shape)} {dtype}, got {actual.shape} {actual.dtype}")
    a, b = actual.float(), expected.float()
    delta = (a - b).abs()
    peak = delta.amax().item()
    if not math.isfinite(peak):
        raise AssertionError(f"{name} has nonfinite values")
    result = {"max_abs": peak}
    if name == "x_next":
        ok = peak == 0
    elif name == "q_y":
        result["mismatch_fraction"] = (delta != 0).float().mean().item()
        ok = peak <= 1 and result["mismatch_fraction"] <= 0.001
    elif name in ("s_y", "mean", "rstd"):
        # One BF16 bin at a peak near a rounding boundary can change the scale.
        rtol, atol = (0.008, 0.0) if name == "s_y" else (1e-5, 1e-6)
        ok = torch.allclose(a, b, rtol=rtol, atol=atol)
    else:
        norm = torch.linalg.vector_norm(b).item()
        rel = torch.linalg.vector_norm(delta).item() / max(norm, 1e-12)
        result["relative_l2"] = rel
        # Parameter references are reduced then cast to BF16 by norm_mod.
        limit = 0.004 if dtype == torch.float32 else 0.001
        ok = rel <= limit and peak <= 0.008 * b.abs().amax().item() + 1e-5
    if not ok:
        raise AssertionError(f"{name} outside tolerance: {result}")
    return result


@torch.no_grad()
def _checks(native, reference, native_grad, reference_grad, lib):
    x_next, y, q, s, stats = reference
    # norm_mod writes inv at row * 2 and mean at row * 2 + 1.
    pairs = {
        "x_next": (getattr(native, "x_next", None), x_next),
        "y": (native.y_bf16, y), "q_y": (native.q_y, q), "s_y": (native.s_y, s),
        "mean": (native.mean, stats[:, 1]), "rstd": (native.rstd, stats[:, 0]),
    }
    pairs.update({k: (v, getattr(reference_grad, k)) for k, v in native_grad._asdict().items()})
    metrics = {k: _compare(k, a, b) for k, (a, b) in pairs.items()}
    # Isolate quantization errors from any BF16 differences in the Triton Y.
    direct_q, direct_s = jetfire.bw_quantize_rowwise(native.y_bf16.view_as(q), lib)
    if not torch.equal(native.q_y, direct_q) or not torch.equal(native.s_y, direct_s):
        raise AssertionError("HIP quantization differs from Jetfire on identical BF16 input")
    return metrics


@torch.no_grad()
def _timings(arms, args):
    for run in arms.values():
        for _ in range(args.warmup):
            run()
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = {name: [] for name in arms}
    for rep in range(args.repeats):
        for name in (reversed(arms) if rep % 2 else arms):
            run = arms[name]
            start.record()
            for _ in range(args.iters):
                run()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / args.iters)
    return {
        name: {"median_ms": statistics.median(values), "samples_ms": values}
        for name, values in samples.items()
    }


def _case(data, args, lib, residual, train):
    x, branch, gate, scale, shift, dy, upstream = data
    x = x.detach().requires_grad_()
    branch = branch.detach().requires_grad_()
    gate, scale, shift = (t.detach().requires_grad_(train) for t in (gate, scale, shift))

    def reference_fwd():
        if residual:
            x_next, y = triton_ref.fused_residual_gate_norm_mod(
                x, branch, gate, None, scale, shift, eps=EPS, is_rms=False,
            )
        else:
            x_next = None
            y = triton_ref.fused_layernorm_mod(x, scale, shift, eps=EPS)
        q, s = jetfire.bw_quantize_rowwise(y.view(-1, args.dim), lib)
        return x_next, y, q, s

    def native_fwd(**kw):
        if residual:
            return bw.bw_res_gate_ln_mod_quant_rw_bf16(x, branch, gate, scale, shift, eps=EPS, **kw)
        return bw.bw_ln_mod_quant_rw_bf16(x, scale, shift, eps=EPS, **kw)

    reference = reference_fwd()
    ctx = reference[1].grad_fn
    stats = ctx.saved_tensors[-1]
    native = native_fwd()
    compact = native_fwd(emit_y=False, save_stats=False)
    if not torch.equal(native.q_y, compact.q_y) or not torch.equal(native.s_y, compact.s_y):
        raise AssertionError("Eliding BF16 output and stats changed the quantization")
    del compact

    def reference_bwd():
        if residual:
            dx, db, dg, _, ds, dh, *_ = triton_ref._ResidualGateNormMod.backward(ctx, upstream, dy)
            return bw.LayerNormGrad(dx, db, ds, dh, dg)
        dx, _, _, ds, dh, *_ = triton_ref._NormMod.backward(ctx, dy)
        return bw.LayerNormGrad(dx, None, ds, dh, None)

    def native_bwd():
        return bw.bw_ln_mod_bwd_bf16(
            native.x_next if residual else x, dy, scale, native.mean, native.rstd, shift,
            dx_next=upstream if residual else None, gate=gate if residual else None,
            branch=branch if residual and train else None,
        )

    def native_bwd_cast():
        grad = native_bwd()
        if not train:
            return grad
        return bw.LayerNormGrad(grad.dx, grad.dbranch, grad.dscale.bfloat16(), grad.dshift.bfloat16(),
                                grad.dgate.bfloat16() if residual else None)

    metrics = _checks(native, (*reference, stats), native_bwd(), reference_bwd(), lib)
    times = _timings({"triton_fwd": reference_fwd, "hip_fwd": native_fwd,
                      "triton_bwd": reference_bwd, "hip_bwd": native_bwd_cast}, args)
    tf, hf, tb, hb = (times[k]["median_ms"] for k in ("triton_fwd", "hip_fwd", "triton_bwd", "hip_bwd"))
    return {
        "fwd_ms": hf, "bwd_ms": hb, "triton_fwd_ms": tf, "triton_bwd_ms": tb,
        "fwd_speedup": tf / hf, "bwd_speedup": tb / hb, "speedup": (tf + tb) / (hf + hb),
        "saved_per_call_ms": tf + tb - hf - hb, "timings": times, "errors": metrics,
    }


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", default="4032,4200,4224,8400")
    parser.add_argument("--dim", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    try:
        args.m = [int(m) for m in args.m.split(",")]
    except ValueError:
        parser.error("--m must be comma-separated row counts")
    if args.batch <= 0 or any(not 0 < m < 2**31 or m % args.batch for m in args.m):
        parser.error("each M must fit positive int32 and be divisible by positive --batch")
    if not 0 < args.dim <= 8192 or max(args.m) * args.dim >= 2**31:
        parser.error("require D in [1,8192] and M*D within Triton's signed int32 offsets")
    if args.warmup < 0 or args.iters <= 0 or args.repeats <= 0:
        parser.error("require nonnegative warmup and positive iters and repeats")
    return args


def main():
    args = _arguments()
    if not bw.bw_ln_quant_enabled():
        raise SystemExit("Expected an idle gfx936 Wave64 device and ROCm PyTorch")
    device = torch.device("cuda", torch.cuda.current_device())
    native = bw.ensure_bw_ln_quant_loaded(device)
    lib = jetfire.ensure_bw_hip_loaded(device)
    if lib is None:
        raise RuntimeError("Jetfire HIP reference unavailable")
    props = torch.cuda.get_device_properties(device)
    _emit(kind="environment", device=str(device), gpu=props.name, arch=props.gcnArchName,
          wave_size=props.warp_size, torch=torch.__version__, hip=torch.version.hip,
          library=Path(native._name).name, args=vars(args), seed=SEED, eps=EPS)
    rng = torch.Generator(device=device).manual_seed(SEED)
    for m in args.m:
        def rand(tokens):
            return torch.randn((args.batch, tokens, args.dim), device=device, generator=rng, dtype=torch.bfloat16)

        tokens = m // args.batch
        data = rand(tokens), rand(tokens), rand(1), rand(1), rand(1), rand(tokens), rand(tokens)
        for train in (False, True):
            meta = dict(m=m, dim=args.dim, batch=args.batch, tokens=tokens, train_modulation=train)
            saved = []
            for residual in (False, True):
                try:
                    result = _case(data, args, lib, residual, train)
                except Exception as exc:
                    _emit(kind="failure", **meta, residual=residual, error=str(exc))
                    raise
                _emit(kind="case", **meta, residual=residual, **result)
                saved.append(result["saved_per_call_ms"])
            _emit(kind="estimate", **meta, plain_calls=28, gated_calls=56,
                  saved_x28_x3_ms=28 * (saved[0] + 2 * saved[1]))


if __name__ == "__main__":
    main()
