"""Measure Jetfire linear accuracy, training memory, and GEMM latency."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn.functional import linear, mse_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.quantization import (
    block_int8_matmul,
    estimate_block_int8_bytes,
    jetfire_linear,
    quantize_block_int8_2d,
)


DEFAULT_SOURCE = Path("/mnt/ssd/训练器相关/dragon-trainer/models/diffusion_models/krea2_raw_bf16.safetensors")
WEIGHT_KEYS = ("blocks.0.attn.wq.weight", "blocks.0.mlp.gate.weight")
DEFAULT_MM_SHAPES = ((4096, 4096, 4096), (4096, 4096, 12288))
SCALE_FORMATS = ("fp16", "e8m0", "fp32")
ARMS = {
    "bf16_linear": None,
    "jetfire_fwd_int8_bwd_bf16": "forward_int8_backward_bf16",
    "jetfire_bidirectional_int8": "bidirectional_int8",
}
MIB = 1024**2
LORA_RANK = 16
LORA_STEPS = 5
LORA_LR = 0.005


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=torch.device, default="cuda:0")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic Block 0 weights")
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--numeric-tokens", type=int, default=128)
    parser.add_argument("--numeric-dim", type=int, default=256, help="Maximum side of the Block 0 weight slices")
    parser.add_argument("--mem-layers", type=int, default=8)
    parser.add_argument("--mem-tokens", type=int, default=4096)
    parser.add_argument("--mem-dim", type=int, default=2048)
    parser.add_argument("--mm-shape", action="append", nargs=3, type=int, metavar=("M", "K", "N"))
    parser.add_argument("--ref-max-dim", type=int, default=1024, help="Maximum axis in reference GEMM comparisons")
    args = parser.parse_args(argv)
    args.mm_shape = [tuple(shape) for shape in args.mm_shape] if args.mm_shape else DEFAULT_MM_SHAPES
    if args.device.type not in ("cpu", "cuda"):
        parser.error("--device must be CPU or CUDA")
    sizes = (args.iters, args.numeric_tokens, args.numeric_dim, args.mem_layers, args.mem_tokens,
             args.mem_dim, args.ref_max_dim, *map(min, args.mm_shape))
    if args.warmup < 0 or min(sizes) < 1:
        parser.error("Warmup must be nonnegative and iteration counts and dimensions must be positive")
    if not args.synthetic and not args.source.is_file():
        parser.error(f"Weight file {args.source} is missing; pass --source or --synthetic")
    return args


def _rand(shape: tuple[int, ...], rng: torch.Generator, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.randn(shape, device=rng.device, generator=rng, dtype=dtype)


def _load_weights(args: argparse.Namespace, rng: torch.Generator) -> tuple[dict, dict[str, torch.Tensor]]:
    if args.synthetic:
        shape = (args.numeric_dim, args.numeric_dim)
        weights = {key: (_rand(shape, rng) / math.sqrt(shape[-1])).bfloat16() for key in WEIGHT_KEYS}
        return {"kind": "synthetic"}, weights

    with safe_open(args.source, framework="pt", device="cpu") as source:
        available = set(source.keys())
        keys = [key for key in WEIGHT_KEYS if key in available]
        if not keys:
            raise ValueError(f"{args.source} has no supported Krea-2 Block 0 weight; expected one of {WEIGHT_KEYS}")
        slices = {key: source.get_slice(key) for key in keys}
        shapes = {key: part.get_shape() for key, part in slices.items()}
        dtypes = {key: part.get_dtype() for key, part in slices.items()}
        if any(len(shape) != 2 or min(shape) == 0 for shape in shapes.values()):
            raise ValueError(f"Expected nonempty matrices, got {shapes}")
        dim = min(args.numeric_dim, *(min(shape) for shape in shapes.values()))
        weights = {key: part[:dim, :dim].to(device=args.device, dtype=torch.bfloat16) for key, part in slices.items()}
    return {"kind": "safetensors", "path": str(args.source), "full_shapes": shapes, "source_dtypes": dtypes}, weights


def _metrics(actual: torch.Tensor, reference: torch.Tensor) -> dict:
    actual, reference = actual.detach().double().flatten(), reference.flatten().double()
    finite = bool(actual.isfinite().all() & reference.isfinite().all())
    if not finite:
        return {"rel_l2": None, "cos": None, "all_finite": False}
    actual_norm = actual.norm().item()
    reference_norm = reference.norm().item()
    cosine = actual.dot(reference).item() / (actual_norm * reference_norm) if actual_norm and reference_norm else None
    return {
        "rel_l2": (actual - reference).norm().item() / reference_norm if reference_norm else None,
        "cos": max(-1.0, min(1.0, cosine)) if cosine is not None else None,
        "all_finite": True,
    }


def _linear_rows(activation: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor) -> list[dict]:
    normal_dy = dy.float()
    peak = normal_dy.abs().amax()
    outlier_x, outlier_dy = activation.clone(), dy.clone()
    outlier_x[0, 0] = 100 * activation[:32, :32].abs().amax()
    outlier_dy[0, 0] = 100 * dy[:32, :32].abs().amax()
    cases = [
        ("normal", activation, dy),
        *((f"dy_{level:.0e}", activation, (normal_dy * (level / peak)).bfloat16())
          for level in (1e-9, 1e-8, 1e-7)),
        ("outlier_100x", outlier_x, dy),
        ("dy_outlier_100x", activation, outlier_dy),
    ]
    weight_fp32 = weight.float()
    trainable_weight = weight.detach().requires_grad_()
    peaks = torch.stack([upstream.abs().amax() for _, _, upstream in cases]).tolist()
    rows = []
    for (case, values, upstream), dy_peak in zip(cases, peaks, strict=True):
        x_fp32, dy_fp32 = values.float(), upstream.float()
        y_ref = linear(x_fp32, weight_fp32)
        dx_ref = dy_fp32 @ weight_fp32
        dw_ref = dy_fp32.T @ x_fp32
        x = values.detach().requires_grad_()
        for mode in filter(None, ARMS.values()):
            for scale in SCALE_FORMATS:
                y = jetfire_linear(x, trainable_weight, mode=mode, scale_format=scale)
                dx, dw = torch.autograd.grad(y, (x, trainable_weight), upstream)
                row = {"y": _metrics(y, y_ref), "dx": _metrics(dx, dx_ref), "dw": _metrics(dw, dw_ref)}
                rows.append({
                    "case": case, "mode": mode, "scale_format": scale,
                    "dy_absmax": dy_peak,
                    "all_finite": all(item["all_finite"] for item in row.values()),
                    **row,
                })
    return rows


def _linear(activation: torch.Tensor, weight: torch.Tensor, mode: str | None) -> torch.Tensor:
    if mode is None:
        return linear(activation, weight)
    return jetfire_linear(activation, weight, mode=mode, scale_format="e8m0")


def _finite_value(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _lora_arm(
    activation: torch.Tensor, bases: tuple[torch.Tensor, torch.Tensor], down_init: torch.Tensor,
    target: torch.Tensor, mode: str | None,
) -> dict:
    first, second = (base.detach().clone() for base in bases)
    original = [base.view(torch.uint8).clone() for base in (first, second)]
    down = down_init.clone().requires_grad_()
    up = down.new_zeros((first.shape[0], LORA_RANK), requires_grad=True)
    optimizer = torch.optim.Adam((down, up), lr=LORA_LR)
    activation_fp32 = activation.float()
    loss_points = []
    for step in range(LORA_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(step < LORA_STEPS):
            residual = linear(linear(activation_fp32, down), up)
            hidden = (_linear(activation, first, mode).float() + residual).bfloat16()
            loss = mse_loss(_linear(hidden, second, mode).float(), target)
        loss_points.append(loss.detach())
        if step < LORA_STEPS:
            loss.backward()
            optimizer.step()
    losses = [_finite_value(value) for value in torch.stack(loss_points).tolist()]
    down_delta = _finite_value((down.detach() - down_init).norm().item())
    up_delta = _finite_value(up.detach().norm().item())
    update = _finite_value((up.detach() @ down.detach()).norm().item())
    finite = None not in (*losses, down_delta, up_delta, update)
    return {
        "losses": losses, "all_finite": finite,
        "monotonic_loss": finite and all(after <= before for before, after in zip(losses[:-1], losses[1:], strict=True)),
        "loss_decreased": finite and losses[-1] < losses[0],
        "base_unchanged": all(torch.equal(base.view(torch.uint8), saved)
                              for base, saved in zip((first, second), original, strict=True)),
        "down_delta_l2": down_delta, "up_delta_l2": up_delta, "effective_update_l2": update,
        "lora_updated": finite and down_delta > 0 and up_delta > 0 and update > 0,
    }


def _numeric_experiment(args: argparse.Namespace, rng: torch.Generator) -> dict:
    source, weights = _load_weights(args, rng)
    layers = {}
    for key, weight in weights.items():
        activation = _rand((args.numeric_tokens, weight.shape[1]), rng).bfloat16()
        dy = _rand((args.numeric_tokens, weight.shape[0]), rng).bfloat16()
        layers[key] = {"weight_shape": list(weight.shape), "rows": _linear_rows(activation, weight, dy)}
    first_key, second_key = next(iter(weights)), next(reversed(weights))
    first, second = weights[first_key], weights[second_key]
    activation = _rand((args.numeric_tokens, first.shape[1]), rng).bfloat16()
    down_init = _rand((LORA_RANK, first.shape[1]), rng) / math.sqrt(first.shape[1])
    teacher_up = _rand((first.shape[0], LORA_RANK), rng) / math.sqrt(LORA_RANK)
    hidden = linear(activation.float(), first.float()) + linear(linear(activation.float(), down_init), teacher_up)
    target = linear(hidden, second.float())
    return {
        "source": source, "reference": "FP32 linear and VJPs on BF16 operands (TF32 disabled)",
        "activation_dtype": "bfloat16", "dy_dtype": "bfloat16", "tokens": args.numeric_tokens,
        "outlier": "Independent X and dY cases set [0,0] to 100 times the original first tile absmax",
        "layers": layers,
        "lora": {
            "rank": LORA_RANK, "steps": LORA_STEPS, "optimizer": "Adam (FP32 parameters)", "lr": LORA_LR,
            "weight_keys": [first_key, second_key], "jetfire_scale_format": "e8m0",
            "target": "fixed FP32 two-layer teacher with a rank-16 residual on the first layer",
            "arms": {name: _lora_arm(activation, (first, second), down_init, target, mode)
                     for name, mode in ARMS.items()},
        },
    }


def _linear_stack(activation: torch.Tensor, weights: list[torch.Tensor], mode: str | None) -> torch.Tensor:
    output = activation
    for weight in weights:
        output = _linear(output, weight, mode)
    return output


def _memory_arm(
    activation: torch.Tensor, weights: list[torch.Tensor], upstream: torch.Tensor, mode: str | None,
) -> dict:
    device = activation.device
    cuda = device.type == "cuda"
    baseline = forward = peak = None
    if cuda:
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    output = _linear_stack(activation, weights, mode)
    if cuda:
        torch.cuda.synchronize(device)
        forward = torch.cuda.memory_allocated(device)
    gradients = torch.autograd.grad(output, (activation, *weights), upstream)
    if cuda:
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device)
    return {
        "status": "measured" if cuda else "skipped_not_cuda",
        "baseline_allocated_mib": baseline / MIB if cuda else None,
        "forward_allocated_mib": forward / MIB if cuda else None,
        "saved_delta_mib": (forward - baseline) / MIB if cuda else None,
        "peak_allocated_mib": peak / MIB if cuda else None,
        "peak_delta_mib": (peak - baseline) / MIB if cuda else None,
        "all_finite": all(bool(tensor.isfinite().all()) for tensor in (output, *gradients)),
    }


def _memory_experiment(args: argparse.Namespace, rng: torch.Generator) -> dict:
    shape = (args.mem_tokens, args.mem_dim)
    weight_shape = (args.mem_dim, args.mem_dim)
    activation = _rand(shape, rng, torch.bfloat16).requires_grad_()
    upstream = torch.ones_like(activation)
    weights = [(_rand(weight_shape, rng) / math.sqrt(args.mem_dim)).bfloat16().requires_grad_()
               for _ in range(args.mem_layers)]
    warmup_steps = int(activation.is_cuda)
    if warmup_steps:
        for mode in ARMS.values():
            torch.autograd.grad(_linear_stack(activation, weights, mode), (activation, *weights), upstream)
        torch.cuda.synchronize(activation.device)
    activation_size = estimate_block_int8_bytes(shape, scale_format="e8m0")
    weight_size = estimate_block_int8_bytes(weight_shape, scale_format="e8m0")
    arms = {}
    for name, mode in ARMS.items():
        row = _memory_arm(activation, weights, upstream, mode)
        saved_x = args.mem_layers * (activation_size.packed_bytes if mode else activation_size.bf16_bytes)
        saved_weights = args.mem_layers * weight_size.packed_bytes if mode else 0
        # Dense saved X includes the input already counted at baseline. The output is still live in every arm.
        live_delta = saved_x + saved_weights + activation_size.bf16_bytes - (0 if mode else activation_size.bf16_bytes)
        row.update({
            "theory_saved_activation_bytes": saved_x,
            "theory_extra_saved_weight_bytes": saved_weights,
            "theory_saved_delta_mib": live_delta / MIB,
            "saved_delta_minus_theory_mib": (row["saved_delta_mib"] - live_delta / MIB
                                             if row["saved_delta_mib"] is not None else None),
        })
        arms[name] = row
    return {
        "activation_shape": shape, "weight_shape": weight_shape, "layers": args.mem_layers,
        "warmup_steps_per_arm": warmup_steps, "gradient_checkpointing": False,
        "weight_gradients": True, "jetfire_scale_format": "e8m0",
        "arms": arms,
    }


def _time_mm(run: Callable[[], torch.Tensor], args: argparse.Namespace) -> dict:
    device = args.device
    cuda = device.type == "cuda"
    for _ in range(args.warmup):
        run()
    if cuda:
        torch.cuda.synchronize(device)
        stream = torch.cuda.current_stream(device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        end.record(stream)
        end.synchronize()
    samples = []
    for _ in range(args.iters):
        if cuda:
            start.record(stream)
            run()
            end.record(stream)
            end.synchronize()
            samples.append(start.elapsed_time(end))
        else:
            begin = time.perf_counter()
            run()
            samples.append((time.perf_counter() - begin) * 1000)
    return {
        "status": "measured", "samples_ms": samples,
        "median_ms": statistics.median(samples), "mean_ms": statistics.mean(samples),
    }


def _native_int8_mm(shape: tuple[int, ...], args: argparse.Namespace, rng: torch.Generator) -> dict:
    if args.device.type != "cuda":
        return {"status": "skipped_not_cuda", "reason": "The CUDA Tensor Core arm requires CUDA"}
    if torch.cuda.get_device_capability(args.device) < (8, 0):
        return {"status": "skipped_not_cuda", "reason": "The CUDA Tensor Core arm targets SM80+"}
    int_mm = getattr(torch, "_int_mm", None)
    if int_mm is None:
        return {"status": "skipped_unsupported", "reason": "This PyTorch build has no torch._int_mm"}
    rows, inner, cols = shape
    if rows <= 16 or inner % 8 or cols % 8:
        return {"status": "skipped_unsupported", "reason": f"Shape {shape} fails torch._int_mm dimension requirements"}
    stage = "operands"
    try:
        left = torch.randint(-127, 128, (rows, inner), device=args.device, dtype=torch.int8, generator=rng)
        right = torch.randint(-127, 128, (cols, inner), device=args.device, dtype=torch.int8, generator=rng).T
        stage = "warmup_or_timing"
        return _time_mm(lambda: int_mm(left, right), args)
    except RuntimeError as exc:
        status = "failed_oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "failed"
        return {
            "status": status, "stage": stage, "reason": str(exc),
            "left_strides": (inner, 1), "right_strides": (1, inner),
        }


def _mm_row(shape: tuple[int, ...], args: argparse.Namespace, rng: torch.Generator) -> dict:
    rows, inner, cols = shape
    left = _rand((rows, inner), rng, torch.bfloat16)
    right = _rand((cols, inner), rng, torch.bfloat16).T
    bf16 = _time_mm(lambda: torch.mm(left, right), args)
    native = _native_int8_mm(shape, args, rng)
    divisor = math.ceil(max(shape) / args.ref_max_dim)
    ref_rows, ref_inner, ref_cols = (max(1, axis // divisor) for axis in shape)
    ref_shape = (ref_rows, ref_inner, ref_cols)
    ref_bf16 = bf16
    if ref_shape != shape:
        left = left[:ref_rows, :ref_inner].contiguous()
        right = right[:ref_inner, :ref_cols].T.contiguous().T
        ref_bf16 = _time_mm(lambda: torch.mm(left, right), args)
    packed_left = quantize_block_int8_2d(left, scale_format="e8m0")
    packed_right = quantize_block_int8_2d(right, scale_format="e8m0")
    reference = _time_mm(lambda: block_int8_matmul(packed_left, packed_right, dtype=torch.bfloat16), args)
    reference["ratio_vs_bf16"] = reference["median_ms"] / ref_bf16["median_ms"]
    return {
        "shape_mkn": shape, "bf16_mm": bf16, "native_int8_mm": native,
        "reference_shape_mkn": ref_shape, "reference_bf16_mm": ref_bf16, "jetfire_block_int8_ref_mm": reference,
    }


def _timing_experiment(args: argparse.Namespace, rng: torch.Generator) -> dict:
    return {
        "timer": "cuda_event" if args.device.type == "cuda" else "perf_counter",
        "warmup": args.warmup, "iters": args.iters, "reference_max_dim": args.ref_max_dim,
        "includes_quantization": False, "reference_scale_format": "e8m0",
        "dense_operand_layout": {"left": "row_major", "right": "column_major"},
        "shapes": [_mm_row(shape, args, rng) for shape in args.mm_shape],
    }


def _cell(value: float | None) -> str:
    return "—" if value is None else f"{value:.6g}"


def _markdown(report: dict) -> str:
    numeric, memory, timing = (report[name] for name in ("experiment_a", "experiment_b", "experiment_c"))
    lines = [
        "# Jetfire GA102 probe", "",
        f"Device `{report['device']}` ({report['device_name']}), PyTorch `{report['torch_version']}`, "
        f"CUDA build `{report['cuda_version']}`, seed `{report['seed']}`.", "",
        "## A. Linear accuracy and LoRA", "",
        f"Weights `{numeric['source'].get('path', 'synthetic')}`. {numeric['reference']}.",
        "Each accuracy cell shows relative L2 / cosine. A dash marks an undefined metric.", "",
        "| Weight slice | Case | Mode | Scale | Y | dX | dW | Finite |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, layer in numeric["layers"].items():
        for row in layer["rows"]:
            errors = " | ".join(f"{_cell(row[name]['rel_l2'])} / {_cell(row[name]['cos'])}" for name in ("y", "dx", "dw"))
            lines.append(f"| `{key}` {layer['weight_shape']} | {row['case']} | {row['mode']} | {row['scale_format']} | "
                         f"{errors} | {row['all_finite']} |")
    lines.extend([
        "", "Rank-16 LoRA on the first of two frozen linear layers. Loss points include step 0 and all five updates.", "",
        "| Arm | Losses | Finite | Monotonic | Base bytes unchanged | Effective update L2 |",
        "| --- | --- | --- | --- | --- | ---: |",
    ])
    for name, row in numeric["lora"]["arms"].items():
        losses = " → ".join(map(_cell, row["losses"]))
        lines.append(f"| {name} | {losses} | {row['all_finite']} | {row['monotonic_loss']} | "
                     f"{row['base_unchanged']} | {_cell(row['effective_update_l2'])} |")
    lines.extend([
        "", "## B. Forward residency and full-step peak", "",
        f"{memory['layers']} layers, X `{memory['activation_shape']}`, W `{memory['weight_shape']}`, "
        f"trainable weights, checkpointing disabled and {memory['warmup_steps_per_arm']} preflight step(s) per arm.",
        "The baseline includes the dense weights, input and upstream gradient. The forward delta includes the live "
        "output and saved tensors, including packed weight copies in Jetfire. Peak is absolute allocator usage.",
        "Theory uses the logical packed bytes including padding. It excludes allocator rounding and transient workspace.", "",
        "| Arm | Status | Saved delta (MiB) | Theory delta (MiB) | Measured − theory (MiB) | Peak allocated (MiB) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for name, row in memory["arms"].items():
        lines.append(f"| {name} | {row['status']} | {_cell(row['saved_delta_mib'])} | "
                     f"{_cell(row['theory_saved_delta_mib'])} | {_cell(row['saved_delta_minus_theory_mib'])} | "
                     f"{_cell(row['peak_allocated_mib'])} |")
    lines.extend([
        "", "## C. GEMM latency", "",
        f"Timer `{timing['timer']}`, {timing['warmup']} warmups and {timing['iters']} samples per operation.",
        "Operands are prepared before timing. Dense operands use a row-major left and column-major right. "
        "Native INT8 returns INT32. The reference ratio uses the BF16 median at the reference's actual shape.", "",
        "| M × K × N | Operation | Median (ms) | Mean (ms) | Reference / BF16 | Status |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ])
    for row in timing["shapes"]:
        for key in ("bf16_mm", "native_int8_mm", "reference_bf16_mm", "jetfire_block_int8_ref_mm"):
            result = row[key]
            shape = row["shape_mkn"] if key in ("bf16_mm", "native_int8_mm") else row["reference_shape_mkn"]
            status = result["status"]
            if "reason" in result:
                status += f" ({result['reason'].splitlines()[0].replace('|', '/')})"
            lines.append(f"| {' × '.join(map(str, shape))} | {key} | {_cell(result.get('median_ms'))} | "
                         f"{_cell(result.get('mean_ms'))} | {_cell(result.get('ratio_vs_bf16'))} | {status} |")
    return "\n".join(lines) + "\n"


def _write_report(report: dict, run_dir: Path) -> None:
    json_path = run_dir / "jetfire_ga102_probe.json"
    md_path = run_dir / "jetfire_ga102_probe.md"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if "failure" in report:
        failure = report["failure"]
        markdown = (
            "# Jetfire GA102 probe (partial)\n\n"
            f"`{failure['experiment']}` raised `{failure['type']}`. "
            "The JSON report contains the exception and completed experiments.\n"
        )
    else:
        markdown = _markdown(report)
    md_path.write_text(markdown, encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.device.type == "cpu":
        torch.set_num_threads(1)
    else:
        args.device = torch.device("cuda", args.device.index if args.device.index is not None else torch.cuda.current_device())
    torch.set_float32_matmul_precision("highest")
    device = args.device
    report = {
        "device": str(device), "seed": args.seed, "torch_version": torch.__version__,
        "python_version": sys.version.split()[0], "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "cuda_capability": torch.cuda.get_device_capability(device) if device.type == "cuda" else None,
        "cuda_total_memory_mib": torch.cuda.get_device_properties(device).total_memory / MIB if device.type == "cuda" else None,
    }
    args.run_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for key, experiment in (("experiment_a", _numeric_experiment), ("experiment_b", _memory_experiment),
                            ("experiment_c", _timing_experiment)):
        print(f"Running {key} on {device}", flush=True)
        rng = torch.Generator(device=device).manual_seed(args.seed)
        try:
            report[key] = experiment(args, rng)
        except Exception as exc:
            report["failure"] = {"experiment": key, "type": type(exc).__name__, "message": str(exc)}
            report["elapsed_s"] = time.perf_counter() - started
            _write_report(report, args.run_dir)
            raise
    report["elapsed_s"] = time.perf_counter() - started
    _write_report(report, args.run_dir)
    return int(any(row["native_int8_mm"]["status"].startswith("failed") for row in report["experiment_c"]["shapes"]))


if __name__ == "__main__":
    raise SystemExit(main())
