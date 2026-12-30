"""CPU error grid and DiT storage ledger, plus an opt-in CUDA forward Roofline.

    python scripts/quantization/bench_qtip_jetfire_static.py --mode error --json-out -
    python scripts/quantization/bench_qtip_jetfire_static.py --mode memory
    python scripts/quantization/bench_qtip_jetfire_static.py --mode cuda-roofline --device cuda

CPU uses BF16 source W/X and FP32 reductions throughout. The reference is X @ W.T
and dY @ W, with the same FP32 dY in all arms before optional gradient packing.
The INT8 arms quantize both operands. Weight-only forward holds X fixed. QTIP
codes are decoded in the signed Hadamard basis like qtip_triton, with a single
cast to BF16 or direct block quantization. dX is always returned to the input basis.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.quantization._qtip_bitshift import states_from_packed
from library.quantization.jetfire_block_int8 import (
    dequantize_block_int8_2d,
    estimate_block_int8_bytes,
    quantize_block_int8_2d,
)
from library.quantization.qtip_trellis import (
    QtipConfig,
    QtipTrellisTensor,
    decode_qtip_states,
    estimate_qtip_bytes,
    quantize_qtip_trellis,
)
from library.quantization.qtip_triton import _apply_hadamard64

FORMATS = ("e8m0", "fp32", "e8m0_k128")
KEEP_BF16_RATIO = 0.103


def _config(bits: int) -> QtipConfig:
    # Match the 3b/L8 and 4b/L10 exports. Use the default L8 for 2b.
    return QtipConfig(bits=bits, L=10 if bits == 4 else 8)


def _rotated_weight(q: QtipTrellisTensor) -> torch.Tensor:
    """CPU equivalent of triton_dequantize_qtip_1mad_rotated for aligned 1MAD V=1."""
    cfg = q.config
    states = states_from_packed(q.packed_codes, cfg.K, cfg.L, cfg.seq_len, 0, math.prod(q.shape))
    blocks = decode_qtip_states(states, cfg).view(-1, cfg.hadamard_block_size)
    return (blocks * q.scales[:, None]).view(q.shape)


def _rotate(x, cfg, *, inverse=False):
    return _apply_hadamard64(x, cfg, x.shape[1], torch.float32, inverse=inverse)


def _int8(x, fmt):
    return dequantize_block_int8_2d(quantize_block_int8_2d(x, scale_format=fmt))


def _bf16(x):
    return x.bfloat16().float()


def _rel(actual, ref):  # guard-ok: CPU-only reductions, outside CUDA timing
    norm = torch.linalg.vector_norm
    return (norm(actual - ref) / norm(ref)).item()


def _metrics(actual, ref):  # guard-ok: CPU-only report
    rel = _rel(actual, ref)
    cos = torch.nn.functional.cosine_similarity(actual.flatten(), ref.flatten(), dim=0).item()
    return {"rel_l2": rel, "cos": min(cos, 1.0), "max_abs": (actual - ref).abs().max().item()}


def _outlier_count(cols):
    return max(1, round(cols * 0.005))


def _weights(rows, cols, generator):
    gaussian = torch.randn(rows, cols, generator=generator)
    yield "normal", _bf16(gaussian)
    chi2 = torch.randn(4, rows, cols, generator=generator).square().sum(0)
    yield "student_t4", _bf16(gaussian / (chi2 / 4).sqrt())
    outlier = gaussian.clone()
    indices = torch.randperm(cols, generator=generator)[: _outlier_count(cols)]
    outlier[:, indices] *= 10
    yield "outlier", _bf16(outlier)


def _measure(w, x, dys, ref_w, ref_x, ref_y, ref_dx, *, rotation=None):
    """Use dequantized operands for like-for-like FP32 accumulation on CPU."""

    def restore(t):
        return _rotate(t, rotation, inverse=True) if rotation else t

    original_basis = restore(w)
    return {
        "weight_rel_l2": _rel(original_basis, ref_w),
        "weight_only_rel_l2": _rel(ref_x @ original_basis.T, ref_y),
        "forward": _metrics(x @ w.T, ref_y),
        "dx": {name: _metrics(restore(dy @ w), ref_dx) for name, dy in dys.items()},
    }


def _error_rows(distribution, w, x, dys):
    ref_y = x @ w.T
    ref_dx = dys["fp32"] @ w
    refs = (dys, w, x, ref_y, ref_dx)
    ref = _measure(w, x, *refs)
    # The rotation depends only on the sign seed and block width, shared across rates.
    cfg = _config(4)
    xr = _bf16(_rotate(x, cfg))
    wr = _rotate(w, cfg)
    inputs = {fmt: (_int8(x, fmt), _int8(xr, fmt)) for fmt in FORMATS}
    plain = {}
    rotated = {}
    for fmt, (x8, xr8) in inputs.items():
        plain[fmt] = _measure(_int8(w, fmt), x8, *refs)
        rotated[fmt] = _measure(_int8(wr, fmt), xr8, *refs, rotation=cfg)

    for bits in (2, 3, 4):
        cfg = _config(bits)
        decoded = _rotated_weight(quantize_qtip_trellis(w, cfg))
        unrotated = _rotate(decoded, cfg, inverse=True)
        base = _measure(_bf16(decoded), xr, *refs, rotation=cfg)
        for fmt, (x8, xr8) in inputs.items():
            w8 = _int8(decoded, fmt)
            w8_plain = _int8(unrotated, fmt)
            double = _measure(w8, xr8, *refs, rotation=cfg)
            control = _measure(w8_plain, x8, *refs)
            yield {
                "distribution": distribution,
                "bits": bits,
                "L": cfg.L,
                "scale_format": fmt,
                "bf16_ref": ref,
                "bf16_to_int8": plain[fmt],
                "rotated_bf16_to_int8": rotated[fmt],
                "qtip_to_bf16": base,
                "qtip_to_int8": double,
                "unrotated_qtip_to_int8": control,
                "delta_rel_l2": double["forward"]["rel_l2"] - base["forward"]["rel_l2"],
                "delta_weight_only_rel_l2": double["weight_only_rel_l2"] - base["weight_only_rel_l2"],
                "requant_rel_l2": _rel(w8, decoded),
                "unrotated_requant_rel_l2": _rel(w8_plain, unrotated),
            }


def error_report(args):
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    x = _bf16(torch.randn(args.batch, args.cols, generator=generator))
    dy = torch.randn(args.batch, args.rows, generator=generator)
    dys = {"fp32": dy, "int8_fp32": _int8(dy, "fp32"), "int8_e8m0": _int8(dy, "e8m0")}
    rows = [
        row for name, w in _weights(args.rows, args.cols, generator) for row in _error_rows(name, w, x, dys)
    ]
    return {
        "mode": "error",
        "device": "cpu",
        "seed": args.seed,
        "shape": [args.batch, args.rows, args.cols],
        "outlier_channels": _outlier_count(args.cols),
        "outlier_factor": 10,
        "qtip": [asdict(_config(bits)) for bits in (2, 3, 4)],
        "reference": "BF16 W/X, FP32 dY and GEMM, rel_l2 vs unquantized output or dX",
        "rows": rows,
    }


@dataclass(frozen=True)
class Projection:
    name: str
    shape: tuple[int, int]  # [N, K]
    per_block: int
    kept: int = 0  # whole matrices across the entire stack at the published budget


@dataclass(frozen=True)
class Family:
    name: str
    layers: int
    projections: tuple[Projection, ...]
    other_params: int  # BF16 norms, biases, refiners and shared inputs/outputs


def _families():
    """Shape counts, without constructing models or reading checkpoints.

    Source: library/models/{moss_image,krea2_raw}/dit.py, moss_image/math.py,
    z_image/configs/transformer/config.json and the Diffusers ZImage and
    QwenImage21Transformer2DModel constructors used by the loaders.

    Retained counts by shape follow the 0.103 main-block param_ratio exports
    in docs/findings/qtip_1mad_{multi_family_ga102_20261213,triton_m22_ga102_20261212}.md.
    Only aggregate sizes matter. No recomputation of weight-dependent scores.
    """
    d, f, layers = 3072, 8192, 42
    norms = 2 * d + 2 * 128
    text_block = 4 * d * d + 3 * d * f + norms + 5 * d + 2 * f
    inputs = (128 + 1 + 4096 + 1 + 256 + 1 + d + 1) * d
    heads = 8 * (d + 1) * d + d + 128 * d
    yield Family(
        "moss_image",
        layers,
        (
            Projection("q/k/v/o", (d, d), 4, 51),
            Projection("up_gate", (2 * f, d), 1),
            Projection("down", (d, f), 1),
        ),
        layers * norms + 2 * text_block + inputs + heads,
    )

    d, f, layers = 3840, 10240, 30
    norms = 4 * d + 2 * 128
    refiners = 4 * (4 * d * d + 3 * d * f + norms) + 2 * (256 + 1) * 4 * d
    image = 65 * d + (d + 1) * 64 + 257 * d + 2 * d
    time_text = 257 * 1024 + 1025 * 256 + 2560 + 2561 * d
    yield Family(
        "z_image",
        layers,
        (
            Projection("q/k/v/o", (d, d), 4, 37),
            Projection("up/gate", (f, d), 2),
            Projection("down", (d, f), 1),
            Projection("adaLN", (4 * d, 256), 1, 3),
        ),
        layers * (norms + 4 * d) + refiners + image + time_text,
    )

    d, f, layers = 6144, 16384, 28
    t = 2560
    text_fusion = 4 * (5 * t * t + 3 * t * 6912 + 2 * t + 2 * 128) + 12
    inputs = 65 * d + (257 + d + 1) * d + t + (t + 1 + d + 1) * d
    heads = (d + 1) * 64 + 3 * d + (d + 1) * 6 * d
    yield Family(
        "krea2_raw",
        layers,
        (
            Projection("q/gate/o", (d, d), 3, 21),
            Projection("k/v", (1536, d), 2, 48),
            Projection("up/gate", (f, d), 2),
            Projection("down", (d, f), 1),
        ),
        layers * (8 * d + 2 * 128) + text_fusion + inputs + heads,
    )

    d, f, layers = 4096, 12288, 32
    inputs = (64 + 2 * d + 1 + 256 + d) * d  # timestep projections have no bias
    heads = (4 * d + d + 64) * d
    yield Family(
        "qwen_image_2_1",
        layers,
        (
            Projection("q/k/v/o", (d, d), 4, 42),
            Projection("up/gate", (f, d), 2),
            Projection("down", (d, f), 1),
        ),
        layers * 2 * 128 + inputs + heads,
    )


def _ledger(family, m, fmt, scheme, bits=None):
    """One live Linear at a time. W is already resident for BF16 and Jetfire."""
    is_qtip = bits is not None
    int8 = scheme in ("jetfire_w8a8", "qtip_to_int8")
    other = family.other_params * 2
    static = other
    candidate = kept = 0
    buffers = []
    for p in family.projections:
        count = family.layers * p.per_block
        sizes = estimate_block_int8_bytes(p.shape, scale_format=fmt)
        candidate += count * sizes.bf16_bytes
        kept += p.kept * sizes.bf16_bytes
        if is_qtip:
            packed = estimate_qtip_bytes(p.shape, _config(bits))["total_bytes"]
            static += p.kept * sizes.bf16_bytes + (count - p.kept) * packed
        elif int8 and p.name != "adaLN":  # Jetfire main_blocks excludes modulation
            static += count * sizes.packed_bytes
        else:
            static += count * sizes.bf16_bytes

        activation = estimate_block_int8_bytes((m, p.shape[1]), scale_format=fmt)
        use_int8 = int8 and (is_qtip or p.name != "adaLN")
        w = sizes.packed_bytes if use_int8 else sizes.bf16_bytes
        x = activation.packed_bytes if use_int8 else activation.bf16_bytes
        buffers.append(
            {
                "projection": p.name,
                "weight_bytes": w,
                "activation_bytes": x,
                "extra_bytes": (w if is_qtip else 0) + x,
            }
        )

    return {
        "family": family.name,
        "scheme": scheme,
        "bits": bits,
        "static_bytes": static,
        "saved_bytes": other + candidate - static,
        "candidate_bf16_bytes": candidate,
        "other_bf16_bytes": other,
        "aqlora_kept_bytes": kept if is_qtip else 0,
        "transient_weight_bytes": max(b["weight_bytes"] for b in buffers),
        "transient_activation_bytes": max(b["activation_bytes"] for b in buffers),
        "static_plus_buffers_bytes": static + max(b["extra_bytes"] for b in buffers),
        "buffers": buffers,
    }


def memory_report(args):
    families = list(_families())
    rows = []
    for family in families:
        for scheme in ("bf16", "jetfire_w8a8"):
            rows.append(_ledger(family, args.batch, args.scale_format, scheme))
        for bits in (3, 4):
            for scheme in ("qtip_to_bf16", "qtip_to_int8"):
                rows.append(_ledger(family, args.batch, args.scale_format, scheme, bits))
    return {
        "mode": "memory",
        "device": "cpu",
        "M": args.batch,
        "scale_format": args.scale_format,
        "keep_bf16_ratio": KEEP_BF16_RATIO,
        "families": [asdict(f) for f in families],
        "rows": rows,
        "scope": "DiT tensors only. QTIP retention uses historical whole-matrix counts. Jetfire uses main_blocks.",
        "buffers": "Max W and X separately. Total adds X and decoded W (QTIP only) for the same Linear. "
        "Direct INT8 decode target. Excludes output, staging, allocator, LoRA and optimizer.",
    }


def _hybrid_op(x, qweight, fmt, jetfire):
    """Provisional high-level hook. Its presence alone cannot establish fusion.

    Pending low-level wiring: _qtip_jetfire_kernels.launch_qtip_dequant_block_int8
    and launch_qtip_wht64_quantize_block_int8 produce operands, not a Linear.
    Verify their signatures and packed layouts before timing a fused path.
    """
    from functools import partial
    from importlib import import_module
    from importlib.util import find_spec
    from inspect import signature

    from library.quantization.qtip_triton import triton_dequantize_qtip_1mad_rotated

    name = "library.quantization.qtip_jetfire"
    if find_spec(name) is not None:
        mod = import_module(name)
        op = getattr(mod, "qtip_jetfire_linear", None)
        if callable(op):
            try:
                signature(op).bind(x, qweight, scale_format=fmt)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    "Check qtip_jetfire_linear(x, qweight, scale_format=...) before timing"
                ) from exc
            label = "qtip_jetfire_cuda" if getattr(mod, "_CUDA_DISPATCH_ENABLED", False) else "qtip_jetfire_linear_unverified"
            return partial(op, x, qweight, scale_format=fmt), label

    backend = "fallback_staged_fp32"
    print(
        f"backend={backend}: no qtip_jetfire_linear hook. Low-level launchers are unwired. "
        "Timing unfused FP32 decode and INT8 repack on every call.",
        file=sys.stderr,
    )

    def staged():
        xr = _apply_hadamard64(x, qweight.config, x.shape[1], x.dtype)
        wr = triton_dequantize_qtip_1mad_rotated(qweight, x.shape[1], dtype=torch.float32)
        packed = jetfire.triton_quantize_block_int8_2d(wr, scale_format=fmt)
        return jetfire.jetfire_triton_linear(xr, None, prequantized_weight=packed, scale_format=fmt)

    return staged, backend


def _event_times(op, warmup, iterations):
    for _ in range(warmup):
        op()
    torch.cuda.synchronize()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iterations)
    ]
    for start, end in events:
        start.record()
        op()
        end.record()
    torch.cuda.synchronize()
    return [start.elapsed_time(end) for start, end in events]


def cuda_report(args):
    from library.quantization import jetfire_triton as jetfire
    from library.quantization.qtip_triton import triton_qtip_fused_linear
    from scripts.quantization.analyze_jetfire_dataflow_static import (
        _ga102_hardware_baseline,
    )

    m, n, k = args.batch, args.rows, args.cols
    fmt = args.scale_format
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    x = torch.randn(m, k, device="cuda", generator=generator, dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", generator=generator, dtype=x.dtype)
    qweight = quantize_qtip_trellis(w, _config(4))
    jweight = jetfire.triton_quantize_block_int8_2d(w, scale_format=fmt)
    hybrid, backend = _hybrid_op(x, qweight, fmt, jetfire)
    packed_bytes = estimate_qtip_bytes((n, k), qweight.config)["total_bytes"]
    int8_bytes = estimate_block_int8_bytes((n, k), scale_format=fmt).packed_bytes
    arms = (
        ("bf16", lambda: torch.nn.functional.linear(x, w), w.nbytes, "bf16_tflops"),
        (
            "jetfire_w8a8",
            lambda: jetfire.jetfire_triton_linear(x, None, prequantized_weight=jweight, scale_format=fmt),
            int8_bytes,
            "int8_tops",
        ),
        ("qtip_w4a16", lambda: triton_qtip_fused_linear(x, qweight), packed_bytes, "bf16_tflops"),
        ("qtip_to_int8_jetfire", hybrid, packed_bytes, "int8_tops"),
    )
    hw = _ga102_hardware_baseline()
    operations = 2 * m * n * k
    rows = []
    for name, op, weight_bytes, peak in arms:
        y = op()
        # guard-ok: validate once per arm before warmup, outside timed events.
        if y.shape != (m, n) or y.dtype != x.dtype or not y.is_cuda or not torch.isfinite(y).all():
            raise RuntimeError(f"{name} produced invalid output")
        times = _event_times(op, args.warmup, args.iterations)
        ms = statistics.median(times)
        if ms <= 0:
            raise RuntimeError(f"{name} has no measurable CUDA event duration")
        io = x.nbytes + y.nbytes + weight_bytes
        intensity = operations / io
        roof = min(hw[peak], intensity * hw["hbm_bandwidth_gb_s"] / 1000)
        rows.append(
            {
                "arm": name,
                "backend": backend if name == "qtip_to_int8_jetfire" else name,
                "samples_ms": times,
                "median_ms": ms,
                "stdev_ms": statistics.pstdev(times),
                "tops": operations / (ms * 1e9),
                "min_io_bytes": io,
                "min_io_gb_s": io / (ms * 1e6),
                "ops_per_byte": intensity,
                "ga102_roof_tops": roof,
            }
        )
    return {
        "mode": args.mode,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "shape": [m, n, k],
        "seed": args.seed,
        "scale_format": fmt,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "hybrid_backend": backend,
        "rows": rows,
        "ga102_assumptions": {key: hw[key] for key in ("bf16_tflops", "int8_tops", "hbm_bandwidth_gb_s")},
        "accounting": "Forward, resident weights, 2MNK. Minimum IO counts BF16 X/Y and stored W once. "
        "Intermediate traffic and cache effects excluded from roof, included in timings.",
    }


def _table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        print("| " + " | ".join(str(v) for v in row) + " |")


def _error_table(rows):
    for r in rows:
        for name in ("bf16_ref", "bf16_to_int8", "qtip_to_bf16", "qtip_to_int8"):
            if name.startswith("bf16") and r["bits"] != 2:
                continue
            if name in ("bf16_ref", "qtip_to_bf16") and r["scale_format"] != FORMATS[0]:
                continue
            arm = r[name]
            y = arm["forward"]
            yield (
                r["distribution"],
                name,
                r["bits"] if name.startswith("qtip") else "-",
                r["scale_format"] if name.endswith("int8") else "-",
                f"{arm['weight_rel_l2']:.7f}",
                f"{arm['weight_only_rel_l2']:.7f}",
                f"{y['rel_l2']:.7f}",
                f"{y['cos']:.7f}",
                f"{y['max_abs']:.5f}",
                f"{r['delta_rel_l2']:+.7f}" if name == "qtip_to_int8" else "-",
                *(f"{metric['rel_l2']:.7f}" for metric in arm["dx"].values()),
            )


def _markdown(report):
    mode, rows = report["mode"], report["rows"]
    print(f"## {mode} ({report['device']})\n")
    if mode == "error":
        print(
            f"M,N,K = {report['shape']}, seed = {report['seed']}. {report['reference']}. "
            "Δ = QTIP→INT8 minus QTIP→BF16. dX columns vary dY.\n"
        )
        _table(
            (
                "distribution",
                "arm",
                "bits",
                "scale",
                "W rel",
                "Y W-only rel",
                "Y rel",
                "cos",
                "max_abs",
                "Δrel_l2",
                "dX FP32",
                "dX INT8/F",
                "dX INT8/E",
            ),
            _error_table(rows),
        )
        print("\nSecond weight quantization vs decoded QTIP, and unrotated W8A8 control vs BF16.\n")
        _table(
            ("distribution", "bits", "scale", "requant rotated", "requant plain", "Y plain rel"),
            (
                (
                    r["distribution"],
                    r["bits"],
                    r["scale_format"],
                    f"{r['requant_rel_l2']:.7f}",
                    f"{r['unrotated_requant_rel_l2']:.7f}",
                    f"{r['unrotated_qtip_to_int8']['forward']['rel_l2']:.7f}",
                )
                for r in rows
            ),
        )
    elif mode == "memory":
        print(
            f"M = {report['M']}, {report['scale_format']}, keep_bf16_ratio = {report['keep_bf16_ratio']}. "
            f"{report['scope']} {report['buffers']}\n"
        )
        _table(
            ("family", "scheme", "bits", "static B", "saved B", "W B", "X B", "static + buffers B"),
            (
                (
                    r["family"],
                    r["scheme"],
                    r["bits"] or "-",
                    r["static_bytes"],
                    r["saved_bytes"],
                    r["transient_weight_bytes"],
                    r["transient_activation_bytes"],
                    r["static_plus_buffers_bytes"],
                )
                for r in rows
            ),
        )
    else:
        print(
            f"M,N,K = {report['shape']}, {report['scale_format']}, backend={report['hybrid_backend']}. "
            f"{report['accounting']}\n"
        )
        _table(
            ("arm", "median ms", "σ ms", "TOP/s", "min IO GB/s", "op/B", "GA102 roof TOP/s"),
            (
                (
                    r["arm"] if r["arm"] == r["backend"] else f"{r['arm']} ({r['backend']})",
                    *(
                        f"{r[k]:.4f}"
                        for k in (
                            "median_ms",
                            "stdev_ms",
                            "tops",
                            "min_io_gb_s",
                            "ops_per_byte",
                            "ga102_roof_tops",
                        )
                    ),
                )
                for r in rows
            ),
        )


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("error", "memory", "cuda-roofline"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--rows", type=_positive, help="weight N, multiple of 32, default 256 (CUDA 3072)")
    parser.add_argument(
        "--cols", type=_positive, help="K, multiple of 64 (128 for error/K128), default 512 (CUDA 8192)"
    )
    parser.add_argument("--batch", type=_positive, help="M, multiple of 32, default 64 (memory and CUDA 4096)")
    parser.add_argument("--full", action="store_true", help="error defaults to N=512, K=1024, M=128")
    parser.add_argument("--scale-format", choices=FORMATS, default="e8m0", help="memory and CUDA only")
    parser.add_argument("--warmup", type=_positive, default=10)
    parser.add_argument("--iterations", type=_positive, default=50)
    parser.add_argument("--json-out", type=Path, help="also write JSON, or '-' for JSON-only stdout")
    args = parser.parse_args(argv)
    cuda = args.mode == "cuda-roofline"
    if cuda:
        if args.device != "cuda":
            parser.error("cuda-roofline requires explicit --device cuda")
    elif args.device != "cpu":
        parser.error("error and memory are CPU-only")
    if args.full and args.mode != "error":
        parser.error("--full applies only to error")
    if args.mode == "memory" and (args.rows or args.cols):
        parser.error("memory uses fixed family shapes")
    args.rows = args.rows or (3072 if cuda else 512 if args.full else 256)
    args.cols = args.cols or (8192 if cuda else 1024 if args.full else 512)
    args.batch = args.batch or (4096 if args.mode != "error" else 128 if args.full else 64)
    # Benchmark only whole tiles, even when the CPU codec could pad a partial tile.
    if args.rows % 32:
        parser.error("--rows must be divisible by 32 for Block INT8")
    if args.batch % 32:
        parser.error("--batch must be divisible by 32 for Block INT8")
    if args.cols % 128 and (args.mode == "error" or args.scale_format == "e8m0_k128"):
        parser.error("--cols must be divisible by 128 for e8m0_k128")
    if cuda:
        if args.cols % 64:
            parser.error("--cols must be divisible by 64 for QTIP")
        if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1") or not torch.cuda.is_available():
            parser.error("CUDA unavailable or disabled by CUDA_VISIBLE_DEVICES")
        if torch.cuda.get_device_capability()[0] < 8:
            parser.error("BF16 and Jetfire require Ampere or newer")
    with torch.no_grad():
        if args.mode == "error":
            threads = torch.get_num_threads()
            try:
                torch.set_num_threads(min(4, threads))
                report = error_report(args)
            finally:
                torch.set_num_threads(threads)
        elif cuda:
            report = cuda_report(args)
        else:
            report = memory_report(args)
    # Validate finiteness even for a Markdown-only invocation.
    encoded = json.dumps(report, allow_nan=False, indent=2)
    if args.json_out == Path("-"):
        print(encoded)
    else:
        if args.json_out:
            args.json_out.write_text(encoded + "\n", encoding="utf-8")
        _markdown(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
