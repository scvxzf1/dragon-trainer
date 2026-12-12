"""Synthetic frozen-block and producer + linear A/B timings on an assigned CUDA device."""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.quantization import (
    JetfireTritonLinear,
    apply_jetfire_to_training_model,
    fused_gelu_quantize_block_int8_2d,
    fused_norm_mod_quantize_block_int8_2d,
    fused_situ_glu_quantize_block_int8_2d,
    fused_swiglu_quantize_block_int8_2d,
)


SHAPES = {"anima": (4200, 2048, 8192), "moss": (4096, 3072, 16384), "krea2": (4200, 6144, 16384)}
EAGER = ("jetfire_eager", "fused_jetfire_eager")
COMPILED = ("jetfire_compile", "fused_jetfire_compile", "bf16_compile")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=torch.device, required=True, help="Assigned visible CUDA device")
    parser.add_argument("--family", choices=("all", *SHAPES), default="all")
    parser.add_argument("--benchmark", choices=("all", "micro", "block"), default="all")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--scale-format", choices=("e8m0", "fp32"), default="e8m0")
    parser.add_argument("--reverse", action="store_true", help="Reverse arm order for thermal drift checks")
    args = parser.parse_args(argv)
    if args.device.type != "cuda" or min(args.warmup, args.iters) < 1:
        parser.error("Expected a CUDA device and positive warmup and iteration counts")
    return args


def _random(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def _micro_norm(family, source, scale, shift, weight, fused, scale_format):
    layernorm = family == "anima"
    eps = 1e-5 if family == "krea2" else 1e-6
    if fused:
        return fused_norm_mod_quantize_block_int8_2d(
            source, weight, scale=scale, shift=shift, is_layernorm=layernorm, eps=eps,
            scale_format=scale_format, write_fp=False, rounding="input" if family == "moss" else "affine",
        )
    if layernorm:
        normalized = F.layer_norm(source, (source.shape[-1],), eps=eps)
    elif family == "moss":
        values = source.float()
        normalized = (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)).to(source.dtype) * weight
    else:
        normalized = F.rms_norm(source.float(), (source.shape[-1],), weight.float(), eps).to(source.dtype)
    return normalized * (1 + scale) + shift


def _micro_activation(family, inputs, fused, scale_format):
    options = dict(write_fp=False, scale_format=scale_format)
    if family == "anima":
        return fused_gelu_quantize_block_int8_2d(*inputs, **options) if fused else F.gelu(*inputs)
    if family == "krea2":
        return fused_swiglu_quantize_block_int8_2d(*inputs, **options) if fused else F.silu(inputs[0]) * inputs[1]
    if fused:
        return fused_situ_glu_quantize_block_int8_2d(*inputs, **options)
    from library.models.moss_image.math import _situ

    return _situ(*inputs[0].chunk(2, -1))


def _micro(family, case, arm, scale_format):
    rows, dim, intermediate = SHAPES[family]
    width = dim if case == "norm" else intermediate
    inner = width // 2 if family == "moss" and case == "activation" else width
    inputs = tuple(_random(rows, width).requires_grad_()
                   for _ in range(2 if family == "krea2" and case == "activation" else 1))
    weight = _random(dim, inner) / inner**0.5
    layer = JetfireTritonLinear(weight, mode="bidirectional_int8", scale_format=scale_format)
    fused = arm == "fused_jetfire_eager"
    scale, shift = _random(1, width), _random(1, width)
    affine = None if family == "anima" else torch.ones_like(scale[0])

    def forward(*values):
        if case == "norm":
            result = _micro_norm(family, values[0], scale, shift, affine, fused, scale_format)
        else:
            result = _micro_activation(family, values, fused, scale_format)
        return layer.forward_prequantized(*result, scale_format) if fused else layer(result)

    return forward, inputs


def _make_block(family):
    rows, dim, intermediate = SHAPES[family]
    if family == "anima":
        from library.anima.models import Block
        from networks.attention_dispatch import AttentionParams

        block = Block(dim, dim, 16, mlp_ratio=intermediate / dim)
        inputs = (_random(1, 1, rows, 1, dim), _random(1, 1, dim), _random(1, 512, dim), AttentionParams("torch"))
    elif family == "moss":
        from library.models.moss_image.math import _Block

        block = _Block(dim, intermediate // 2, 24)
        phase = _random(1, rows, 64)
        inputs = (_random(1, rows, dim), torch.cat((phase.sin(), phase.cos()), -1), _random(1, 6, dim))
    else:
        from library.models.krea2_raw.dit import SingleStreamBlock

        block = SingleStreamBlock(dim, 48, 4, kvheads=12)
        block.attn.gradient_checkpointing = False
        inputs = (_random(1, rows, dim), _random(1, 1, 6 * dim), None)
    inputs[0].requires_grad_()
    return block.to(device="cuda", dtype=torch.bfloat16).requires_grad_(False), inputs


def _block(family, arm, scale_format):
    with torch.device("cuda"):
        block, inputs = _make_block(family)
    if arm != "bf16_compile":
        model = nn.Module()
        model.blocks = nn.ModuleList([block])
        apply_jetfire_to_training_model(
            model, nn.Module(), scale_format=scale_format, fused_nonlinear=arm.startswith("fused_"),
        )
    if arm in COMPILED:
        block = torch.compile(block, fullgraph=True, dynamic=False)
    return block, inputs


def _probe(value):
    flat = value.detach().flatten()
    stride = max(1, (flat.numel() + 65535) // 65536)
    return flat[::stride].float()


def _compare(probes, references):
    metrics = {}
    for name, value in probes.items():
        value = value.contiguous().double()
        target = references[name].contiguous().double()
        if not value.count_nonzero() or not target.count_nonzero():
            raise FloatingPointError(f"All-zero probe for {name}")
        metrics[name] = {
            "count": value.numel(),
            "relative_l2": float((value - target).norm() / target.norm()),
            "cosine": float(F.cosine_similarity(value, target, dim=0)),
        }
    return metrics


def _measure(forward, inputs, args):
    targets = tuple(value for value in inputs if isinstance(value, torch.Tensor) and value.requires_grad)
    initial = forward(*inputs)
    generator = torch.Generator(device=initial.device).manual_seed(args.seed + 1)
    dy = torch.randn(initial.shape, dtype=initial.dtype, device=initial.device, generator=generator)
    gradients = torch.autograd.grad(initial, targets, dy)
    finite = torch.stack([value.isfinite().all() for value in (initial, *gradients)])
    if not finite.all().item():
        raise FloatingPointError("Non-finite output or gradient before timing")
    names = ["output", *(f"dx_{index}" for index in range(len(gradients)))]
    samples = [_probe(value) for value in (initial, *gradients)]
    lengths = [sample.numel() for sample in samples]
    probes = dict(zip(names, torch.cat(samples).cpu().split(lengths), strict=True))
    del initial, gradients, samples

    def step():
        torch.autograd.grad(forward(*inputs), targets, dy)

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(args.iters)]
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for start, end in events:
        start.record()
        step()
        end.record()
    torch.cuda.synchronize()
    samples = [start.elapsed_time(end) for start, end in events]
    timing = dict(
        samples_ms=samples, median_ms=statistics.median(samples), stdev_ms=statistics.pstdev(samples),
        baseline_allocated_bytes=baseline, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    return timing, probes


def _run_case(args, family, case, arm):
    torch.compiler.reset()
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(args.seed)
    if case == "block":
        forward, inputs = _block(family, arm, args.scale_format)
    else:
        forward, inputs = _micro(family, case, arm, args.scale_format)
    return _measure(forward, inputs, args)


def _cases(args):
    families = SHAPES if args.family == "all" else (args.family,)
    for family in families:
        if args.benchmark != "block":
            yield family, "norm", EAGER
            yield family, "activation", EAGER
        if args.benchmark != "micro":
            yield family, "block", EAGER + COMPILED if family == "anima" else EAGER


def main(argv=None):
    args = parse_args(argv)
    with torch.cuda.device(args.device):
        for family, case, arms in _cases(args):
            results, probes = {}, {}
            for arm in reversed(arms) if args.reverse else arms:
                results[arm], probes[arm] = _run_case(args, family, case, arm)
            baseline = results[EAGER[0]]["median_ms"]
            for arm, result in results.items():
                result["speedup_vs_unfused"] = baseline / result["median_ms"]
                result["sampled_vs_unfused"] = _compare(probes[arm], probes[EAGER[0]])
            if "jetfire_compile" in results:
                compiled = results["fused_jetfire_compile"]
                compiled["speedup_vs_unfused_compile"] = results["jetfire_compile"]["median_ms"] / compiled["median_ms"]
            print(json.dumps(dict(
                family=family, case=case, shapes=SHAPES[family], arms=results, config=vars(args),
                torch_version=torch.__version__, device_name=torch.cuda.get_device_name(),
                workload="frozen BF16 block or producer + projection, forward and input VJP",
            ), default=str, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
