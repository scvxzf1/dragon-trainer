"""Probe QTIP rate–distortion, five-step LoRA alignment and dense-decode throughput."""
from __future__ import annotations

import argparse
import platform
import statistics
import sys
from functools import partial
from pathlib import Path

import torch
from safetensors import SafetensorError
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.quantization import QtipReferenceLinear, QtipTrellisTensor, dequantize_qtip_trellis, estimate_qtip_bytes
from scripts.quantization.compare_qtip_rd import (
    SCHEMA_VERSION,
    CodecArm,
    add_comparison_args,
    compare_weight,
    comparison_setup,
    comparison_table,
    load_samples,
    payload_buffers,
    payload_bytes,
    report_config,
    synchronize,
    timed,
    write_json,
)

DEFAULT_LAYERS = (
    "blocks.0.attn.wq", "blocks.0.attn.wo", "blocks.15.mlp.gate", "blocks.15.mlp.down",
)
LORA_STEPS = 5
LORA_LR = 0.005
LORA_TOKENS = 32
CUDA_SHAPES = ((4096, 4096), (4096, 12288))


def _normal(shape: tuple[int, ...], rng: torch.Generator, device: torch.device) -> torch.Tensor:
    return torch.randn(shape, dtype=torch.float32, device=rng.device, generator=rng).to(device)


def _lora_fixture(weight: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    rank = min(8, *weight.shape)
    inputs = _normal((LORA_TOKENS, weight.shape[1]), rng, weight.device).bfloat16()
    down = _normal((rank, weight.shape[1]), rng, weight.device) * 0.02
    teacher_up = _normal((weight.shape[0], rank), rng, weight.device) * 0.1
    target = F.linear(inputs, weight.bfloat16()).float() + F.linear(F.linear(inputs.float(), down), teacher_up)
    return inputs, down, target


def _train_lora(base, inputs: torch.Tensor, initial_down: torch.Tensor, target: torch.Tensor) -> tuple[dict, torch.Tensor]:
    down = torch.nn.Parameter(initial_down.clone())
    up = torch.nn.Parameter(target.new_zeros((target.shape[-1], down.shape[0])))
    optimizer = torch.optim.AdamW((down, up), lr=LORA_LR)
    losses, checks = [], []
    for step in range(LORA_STEPS):
        optimizer.zero_grad(set_to_none=True)
        prediction = base(inputs).float() + F.linear(F.linear(inputs.float(), down), up)
        loss = F.mse_loss(prediction, target)
        loss.backward()
        grads = torch.cat((down.grad.flatten(), up.grad.flatten())).detach()
        if step == 0:
            first_grad = grads
        optimizer.step()
        checks.append(torch.isfinite(grads).all() & torch.isfinite(down).all() & torch.isfinite(up).all())
        losses.append(loss.detach())
    trajectory = torch.stack(losses)
    if not (torch.stack(checks).all() & torch.isfinite(trajectory).all()):
        raise ValueError("Nonfinite LoRA loss, gradient or parameter")
    return {"loss": trajectory.tolist(), "gradient_finite": True, "grad_norm_step0": first_grad.norm().item()}, first_grad


def _lora_arm(arm: CodecArm, weight: torch.Tensor, fixture: tuple, oracle_grad: torch.Tensor) -> dict:
    payload = arm.encode(weight)
    if arm.config is not None:
        base = QtipReferenceLinear(payload)
    else:
        def base(inputs):
            return F.linear(inputs, arm.decode(payload).to(inputs.dtype))
    before = tuple((buffer.dtype, buffer.view(torch.uint8).clone()) for buffer in payload_buffers(payload))
    size = payload_bytes(payload)
    report, grad = _train_lora(base, *fixture)
    current = base.qweight if isinstance(base, QtipReferenceLinear) else payload
    unchanged = all(
        buffer.dtype == dtype and torch.equal(buffer.view(torch.uint8), original)
        for buffer, (dtype, original) in zip(payload_buffers(current), before, strict=True)
    )
    size_after = payload_bytes(current)
    if not unchanged or size_after != size:
        raise ValueError(f"{arm.name} changed its frozen payload during LoRA training")
    return {
        "codec": arm.name, **report, "grad_cos": F.cosine_similarity(grad, oracle_grad, dim=0).item(),
        "base_bytes_before": size, "base_bytes_after": size_after, "base_bitwise_unchanged": unchanged,
    }


def _lora_comparison(weight: torch.Tensor, arms: list[CodecArm], seed: int) -> list[dict]:
    fixture = _lora_fixture(weight, seed)
    bf16 = weight.bfloat16()
    snapshot = bf16.view(torch.uint8).clone()
    oracle, gradient = _train_lora(lambda inputs: F.linear(inputs, bf16), *fixture)
    unchanged = torch.equal(bf16.view(torch.uint8), snapshot)
    if not unchanged:
        raise ValueError("BF16 oracle changed its frozen payload during LoRA training")
    size = snapshot.numel()
    return [
        {"codec": "bf16", **oracle, "grad_cos": F.cosine_similarity(gradient, gradient, dim=0).item(),
         "base_bytes_before": size, "base_bytes_after": size, "base_bitwise_unchanged": unchanged},
        *(_lora_arm(arm, weight, fixture, gradient) for arm in arms),
    ]


def _probe_layers(samples: list[tuple[dict, torch.Tensor]], arms: list[CodecArm], seed: int) -> tuple[list, list]:
    rate_distortion = [{**info, "results": compare_weight(weight, arms)} for info, weight in samples]
    attention = next((index for index, (info, _) in enumerate(samples) if ".attn." in info["layer"]), 0)
    mlp = next((index for index, (info, _) in enumerate(samples) if ".mlp." in info["layer"]), None)
    if mlp is None:
        mlp = next((index for index in range(len(samples)) if index != attention), attention)
    lora = [
        {**samples[index][0], "results": _lora_comparison(samples[index][1], arms, seed)}
        for index in dict.fromkeys((attention, mlp))
    ]
    return rate_distortion, lora


def _benchmark(operation, args: argparse.Namespace) -> dict:
    device = args.device
    for _ in range(args.warmup):
        operation()
    synchronize(device)
    cuda = device.type == "cuda"
    baseline = torch.cuda.memory_allocated(device) if cuda else None
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(args.iters):
        output, elapsed = timed(operation, device)
        times.append(elapsed)
        del output
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    return {
        "latency_ms": statistics.median(times), "samples_ms": times,
        "baseline_allocated_bytes": baseline, "peak_allocated_bytes": peak,
        "peak_extra_allocated_bytes": peak - baseline if cuda else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
    }


def _benchmark_payload(shape: tuple[int, int], arm: CodecArm, rng: torch.Generator) -> QtipTrellisTensor:
    size = estimate_qtip_bytes(shape, arm.config)
    packed = torch.randint(0, 256, (size["code_bytes"],), dtype=torch.uint8, device=rng.device, generator=rng)
    scales = torch.ones(size["scale_bytes"] // 4, dtype=torch.float32, device=rng.device)
    return QtipTrellisTensor(shape, packed, scales, arm.config)


@torch.inference_mode()
def _throughput_shape(shape: tuple[int, int], args: argparse.Namespace, arms: list[CodecArm], rng) -> dict:
    inputs = torch.randn((args.tokens, shape[1]), dtype=torch.bfloat16, device=args.device, generator=rng)
    bf16 = torch.randn(shape, dtype=torch.bfloat16, device=args.device, generator=rng)
    baseline = _benchmark(partial(F.linear, inputs, bf16), args)
    del bf16
    results = []
    for arm in arms:
        if arm.config is None:
            continue
        payload = _benchmark_payload(shape, arm, rng)
        base = QtipReferenceLinear(payload)
        decode = _benchmark(partial(dequantize_qtip_trellis, payload), args)
        forward = _benchmark(partial(base, inputs), args)
        results.append({
            "codec": arm.name, "base_bytes": payload_bytes(payload), "dequantize": decode, "forward": forward,
            "forward_vs_bf16": forward["latency_ms"] / baseline["latency_ms"],
            "decode_weights_per_second": shape[0] * shape[1] * 1000 / decode["latency_ms"],
            "forward_tokens_per_second": args.tokens * 1000 / forward["latency_ms"],
        })
        del base, payload
    baseline["forward_tokens_per_second"] = args.tokens * 1000 / baseline["latency_ms"]
    return {"shape": shape, "bf16": {**baseline, "base_bytes": 2 * shape[0] * shape[1]}, "results": results}


def _device_info(device: torch.device) -> dict:
    info = {"device": str(device), "python": platform.python_version(), "torch": str(torch.__version__),
            "cuda_build": torch.version.cuda, "gpu": None}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["gpu"] = {"name": props.name, "capability": [props.major, props.minor],
                       "total_memory_bytes": props.total_memory, "uuid": str(getattr(props, "uuid", ""))}
    return info


def _memory_cell(measurement: dict) -> str:
    value = measurement["peak_allocated_bytes"]
    return "—" if value is None else f"{value / 2**20:.2f}"


def _summary(report: dict) -> str:
    lines = ["# QTIP GA102 reference probe", "", f"Device `{report['environment']['device']}`. "
             f"Weight source `{report['source']}`.", "", "## Exp A · Rate–distortion"]
    for layer in report["exp_a"]:
        lines.extend(["", f"### `{layer['layer']}` · {tuple(layer['shape'])}", "", *comparison_table(layer["results"])])
    lines.extend(["", "## Exp B · Five-step LoRA alignment"])
    for layer in report["exp_b"]:
        lines.extend(["", f"### `{layer['layer']}`", "",
                      "| Codec | Step 0 grad cosine | Loss (steps 0–4) | Frozen bytes | Bitwise unchanged |",
                      "| --- | ---: | --- | ---: | --- |"])
        for arm in layer["results"]:
            losses = ", ".join(f"{loss:.5g}" for loss in arm["loss"])
            lines.append(f"| {arm['codec']} | {arm['grad_cos']:.5f} | {losses} | {arm['base_bytes_before']} "
                         f"| {arm['base_bitwise_unchanged']} |")
    lines.extend(["", "## Exp C · Decode and linear latency", "",
                  "Median synchronized wall time and peak allocated device memory for each operation.",
                  "QTIP uses seeded packed transitions and unit scales.", ""])
    for case in report["exp_c"]["cases"]:
        bf16 = case["bf16"]
        lines.extend([f"### Weight shape {tuple(case['shape'])}", "",
                      "| Codec | Decode (ms) | Forward (ms) | Forward / BF16 | Decode peak (MiB) | Forward peak (MiB) |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |",
                      f"| bf16 | — | {bf16['latency_ms']:.5g} | 1 | — | {_memory_cell(bf16)} |"])
        for arm in case["results"]:
            decode, forward = arm["dequantize"], arm["forward"]
            lines.append(f"| {arm['codec']} | {decode['latency_ms']:.5g} | {forward['latency_ms']:.5g} "
                         f"| {arm['forward_vs_bf16']:.4g} | {_memory_cell(decode)} | {_memory_cell(forward)} |")
        lines.append("")
    return "\n".join(lines)


def _run(args: argparse.Namespace) -> dict:
    config, arms = comparison_setup(args)
    layers = [name for group in args.layers for name in group.split(",") if name]
    if not layers or args.warmup < 0 or min(args.iters, args.tokens, args.bench_dim) < 1:
        raise ValueError("Specify at least one layer and positive iteration, token and benchmark sizes")
    samples = load_samples(args.checkpoint, layers, (args.rows, args.cols), args.seed, args.device)
    exp_a, exp_b = _probe_layers(samples, arms, args.seed)
    del samples
    shapes = CUDA_SHAPES if args.device.type == "cuda" else ((args.bench_dim, args.bench_dim),)
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    return {
        "schema_version": SCHEMA_VERSION, "environment": _device_info(args.device),
        "source": str(args.checkpoint) if args.checkpoint else "synthetic", "seed": args.seed, "threads": args.threads,
        "config": report_config(config, args.higgs_block_size),
        "exp_a": exp_a, "exp_b": exp_b, "lora": {"steps": LORA_STEPS, "lr": LORA_LR, "tokens": LORA_TOKENS},
        "exp_c": {"tokens": args.tokens, "warmup": args.warmup, "iterations": args.iters,
                  "cases": [_throughput_shape(shape, args, arms, rng) for shape in shapes]},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_comparison_args(parser, device="cuda", rows=256, cols=256)
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for results.json and summary.md")
    parser.add_argument("--layers", nargs="+", default=DEFAULT_LAYERS, help="Weight keys separated by spaces or commas")
    parser.add_argument("--bench-dim", type=int, default=256, help="Square Exp C weight size on CPU")
    parser.add_argument("--tokens", type=int, default=32, help="Input token count for Exp C")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        directory = args.output_dir.expanduser()
        results, summary = directory / "results.json", directory / "summary.md"
        if results.exists() or summary.exists():
            raise ValueError(f"Report files already exist in {directory}; choose a new output directory")
        report = _run(args)
        directory.mkdir(parents=True, exist_ok=True)
        write_json(results, report)
        with summary.open("x", encoding="utf-8") as output:
            output.write(_summary(report))
    except (OSError, ValueError, SafetensorError) as exc:
        parser.error(str(exc))
    print(f"Wrote {results} and {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
