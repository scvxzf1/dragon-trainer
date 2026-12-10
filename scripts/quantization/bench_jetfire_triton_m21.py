"""Compare Jetfire M2.1 with dense and reference INT8 on CUDA."""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import statistics
import sys
import time
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from library.quantization import (
    BlockInt8Tensor,
    JetfireTritonLinear,
    block_int8_matmul,
    jetfire_linear,
    jetfire_triton_linear,
    quantize_block_int8_2d,
    triton_block_int8_matmul,
    triton_quantize_block_int8_2d,
)


DEFAULT_SOURCE = REPO_ROOT / "models/diffusion_models/krea2_raw_bf16.safetensors"
DEFAULT_DATASET = REPO_ROOT / "post_image_dataset/lora"
OP_SHAPES = ((4096, 4096, 4096), (4096, 4096, 12288), (6144, 6144, 6144), (4200, 6144, 16384))
KREA2_STEPS = 10
LORA_RANK = 16
MIB = 1024**2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", choices=("all", "op", "edge", "krea2"), default="all")
    parser.add_argument("--device", type=torch.device, default="cuda:0")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--bf16-swap", type=int, default=20)
    parser.add_argument("--max-latent-side", type=int, default=64)
    args = parser.parse_args(argv)
    if args.device.type != "cuda":
        parser.error("--device must be a CUDA device")
    if min(args.warmup, args.iters, args.max_latent_side) <= 0 or args.bf16_swap < 0:
        parser.error("Warmup, iterations and latent side must be positive and BF16 swap nonnegative")
    if args.max_latent_side % 2:
        parser.error("--max-latent-side must be divisible by the Krea-2 patch size (2)")
    return args


def _metrics(actual, reference):
    actual, reference = actual.detach().float().flatten(), reference.detach().float().flatten()
    error = actual - reference
    actual_norm, reference_norm = actual.norm(), reference.norm()
    finite = actual.isfinite().all() & reference.isfinite().all()
    return torch.stack((
        error.abs().max(), error.norm() / reference_norm,
        (actual.dot(reference) / (actual_norm * reference_norm)).clamp(-1, 1), finite.float(),
    ))


def _metric_rows(entries):
    names = ("max_abs", "rel_l2", "cosine", "all_finite")
    values = torch.stack(tuple(entries.values())).tolist()
    return {
        key: dict(zip(names, [*(value if math.isfinite(value) else None for value in row[:3]),
                             bool(row[3])], strict=True))
        for key, row in zip(entries, values, strict=True)
    }


def _time_op(run, args):
    for _ in range(args.warmup):
        run()
    torch.cuda.synchronize(args.device)
    base = torch.cuda.memory_allocated(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)
    stream = torch.cuda.current_stream(args.device)
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(args.iters)]
    for start, end in events:
        start.record(stream)
        run()
        end.record(stream)
    torch.cuda.synchronize(args.device)
    samples = [start.elapsed_time(end) for start, end in events]
    peak = torch.cuda.max_memory_allocated(args.device)
    return {
        "median_ms": statistics.median(samples), "samples_ms": samples,
        "baseline_allocated_mib": base / MIB, "peak_allocated_mib": peak / MIB,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(args.device) / MIB,
        "peak_delta_mib": (peak - base) / MIB,
    }


def _global_quantize(x):
    dense = x.float()
    scale = (dense.abs().amax() / 127).clamp_min(torch.finfo(torch.float32).tiny)
    return (dense / scale).round().clamp(-127, 127).to(torch.int8), scale


def _ref_operand(tensor, device):
    packed = quantize_block_int8_2d(tensor, scale_format="e8m0")
    return BlockInt8Tensor(packed.shape, packed.codes.to(device), packed.scales.to(device))


def _op_shape(shape, args, rng):
    rows, inner, cols = shape
    cpu_x = torch.randn((rows, inner), generator=rng, dtype=torch.bfloat16)
    cpu_w = torch.randn((cols, inner), generator=rng, dtype=torch.bfloat16)
    results = _op_timings(cpu_x, cpu_w, args)
    reference = block_int8_matmul(
        _ref_operand(cpu_x, args.device), _ref_operand(cpu_w, args.device), transpose_right=True,
    )
    x, w = cpu_x.to(args.device), cpu_w.to(args.device)
    metrics = {
        "bf16_mm": _metrics(x @ w.T, reference),
        "jetfire_triton_online": _metrics(jetfire_triton_linear(x, w), reference),
        "jetfire_triton_prequant": _metrics(_prequant_mm(x, triton_quantize_block_int8_2d(w)), reference),
    }
    qx, sx = _global_quantize(x)
    qw, sw = _global_quantize(w)
    metrics["native_int8_mm"] = _metrics(torch._int_mm(qx, qw.T).float() * (sx * sw), reference)
    return results, metrics


def _prequant_mm(x, weight):
    return triton_block_int8_matmul(
        triton_quantize_block_int8_2d(x), weight, transpose_right=True, dtype=x.dtype,
    )


def _op_timings(cpu_x, cpu_w, args):
    x, w = cpu_x.to(args.device), cpu_w.to(args.device)
    results = {
        "bf16_mm": _time_op(lambda: x @ w.T, args),
        "jetfire_triton_online": _time_op(lambda: jetfire_triton_linear(x, w), args),
    }
    packed = triton_quantize_block_int8_2d(w)
    del w
    torch.cuda.empty_cache()
    results["jetfire_triton_prequant"] = _time_op(lambda: _prequant_mm(x, packed), args)
    del packed
    qx, _ = _global_quantize(x)
    del x
    qw, _ = _global_quantize(cpu_w.to(args.device))
    torch.cuda.empty_cache()
    results["native_int8_mm"] = _time_op(lambda: torch._int_mm(qx, qw.T), args)
    return results


def _bench_op(args):
    rng = torch.Generator().manual_seed(args.seed)
    timings, metrics = {}, {}
    for shape in OP_SHAPES:
        torch.cuda.empty_cache()
        timings[shape], per_arm = _op_shape(shape, args, rng)
        metrics.update({(shape, name): values for name, values in per_arm.items()})
    for (shape, name), values in _metric_rows(metrics).items():
        arms = timings[shape]
        arms[name]["vs_block_int8_ref"] = values
        arms[name]["speedup_vs_bf16"] = arms["bf16_mm"]["median_ms"] / arms[name]["median_ms"]
    return [{"shape_mkn": shape, "arms": arms} for shape, arms in timings.items()]


def _linear_vjps(linear, x, w, dy):
    x, w = x.detach().requires_grad_(), w.detach().requires_grad_()
    y = linear(x, w)
    return (y.detach(), *torch.autograd.grad(y, (x, w), dy))


def _edge_cases(x, w, dy, device):
    outlier = x.clone()
    outlier[0, 0] = x[:32, :32].abs().amax() * 100
    peak = dy.float().abs().amax()
    cases = {
        "dy_1e-9": (x, (dy.float() * (1e-9 / peak)).bfloat16()),
        "dy_1e-7": (x, (dy.float() * (1e-7 / peak)).bfloat16()),
        "outlier_100x": (outlier, dy),
    }
    entries = {}
    for label, (values, upstream) in cases.items():
        x_gpu, w_gpu, dy_gpu = values.to(device), w.to(device), upstream.to(device)
        candidate = _linear_vjps(jetfire_triton_linear, x_gpu, w_gpu, dy_gpu)
        dense = _linear_vjps(F.linear, x_gpu, w_gpu, dy_gpu)
        ref = _linear_vjps(partial(jetfire_linear, scale_format="e8m0"), values, w, upstream)
        for name, actual, baseline, reference in zip(("y", "dx", "dw"), candidate, dense, ref, strict=True):
            entries[f"{label}/{name}/vs_bf16"] = _metrics(actual, baseline)
            entries[f"{label}/{name}/vs_jetfire_reference"] = _metrics(actual, reference.to(device))
    return _metric_rows(entries)


def _frozen_linear(weight):
    layer = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    return layer


def _attach_lora(name, layer, device):
    from networks.lora_modules.lora import LoRAModule

    adapter = LoRAModule(name, layer, lora_dim=LORA_RANK, alpha=LORA_RANK)
    adapter.apply_to()
    return adapter.to(device)


def _edge_lora_arm(name, weights, x, teacher, args):
    device = torch.device("cpu") if name == "jetfire_reference" else args.device
    first, second = [weight.to(device) for weight in weights]
    if name == "jetfire_triton_prequant":
        front, tail = JetfireTritonLinear(first), JetfireTritonLinear(second)
        frozen = tuple(front.buffers()) + tuple(tail.buffers())
    else:
        front, tail = _frozen_linear(first), _frozen_linear(second)
        frozen = (first, second)
        if name == "jetfire_reference":
            front.forward = partial(jetfire_linear, weight=first, scale_format="e8m0")
            tail.forward = partial(jetfire_linear, weight=second, scale_format="e8m0")
    snapshots = [tensor.detach().view(torch.uint8).clone() for tensor in frozen]
    torch.random.default_generator.manual_seed(args.seed)
    adapter = _attach_lora("edge_lora", front, device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.005, weight_decay=0)
    init_down = adapter.lora_down.weight.detach().clone()
    x, teacher = x.to(device), teacher.to(device)
    losses, gradient_norms = [], []
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(tail(front(x)).float(), teacher)
        loss.backward()
        gradient_norms.append(torch.stack(tuple(p.grad.detach().norm() for p in adapter.parameters())))
        optimizer.step()
        losses.append(loss.detach())
    with torch.no_grad():
        losses.append(F.mse_loss(tail(front(x)).float(), teacher))
        update = (adapter.lora_up.weight @ adapter.lora_down.weight).norm()
        unchanged = torch.stack([tensor.detach().view(torch.uint8).eq(before).all()
                                 for tensor, before in zip(frozen, snapshots, strict=True)]).all()
    return {
        "losses": torch.stack(losses).tolist(), "grad_norms": torch.stack(gradient_norms).tolist(),
        "effective_update_l2": update.item(), "down_delta_l2": (adapter.lora_down.weight - init_down).norm().item(),
        "base_unchanged": bool(unchanged), "base_grad_tensors": sum(t.grad is not None for t in frozen),
    }


def _bench_edge(args, rng):
    x = torch.randn((128, 256), generator=rng, dtype=torch.bfloat16)
    dy = torch.randn(x.shape, generator=rng, dtype=x.dtype)
    weights = tuple(torch.randn((256, 256), generator=rng, dtype=x.dtype) / 16 for _ in range(2))
    down = torch.randn((LORA_RANK, 256), generator=rng) / 16
    up = torch.randn((256, LORA_RANK), generator=rng) / 8
    teacher = F.linear(F.linear(x.float(), weights[0].float()) + x.float() @ down.T @ up.T, weights[1].float())
    return {
        "vjp_metrics": _edge_cases(x, weights[0], dy, args.device),
        "rank": LORA_RANK, "steps": 5,
        "lora": {
            "bf16_linear": _edge_lora_arm("bf16_linear", weights, x, teacher, args),
            "jetfire_reference": _edge_lora_arm("jetfire_reference", weights, x, teacher, args),
            "jetfire_triton_prequant": _edge_lora_arm("jetfire_triton_prequant", weights, x, teacher, args),
        },
    }


def _cached_krea_inputs(args, rng):
    from library.io.cache import load_cached_latents
    from library.models.krea2_raw.strategy import Krea2TextEncoderOutputsCachingStrategy

    for latent_path in sorted(args.dataset.rglob("*_anima.npz")):
        match = re.fullmatch(r"(.+)_\d+x\d+_anima\.npz", latent_path.name)
        if match is None:
            continue
        text_path = latent_path.with_name(f"{match[1]}_krea2_te.safetensors")
        if text_path.is_file():
            break
    else:
        raise FileNotFoundError(f"No paired Anima latent and Krea-2 text caches in {args.dataset}")
    latent, *_ = load_cached_latents(str(latent_path))
    if latent.ndim == 4 and latent.shape[1] == 1:
        latent = latent.squeeze(1)
    if latent.ndim != 3:
        raise ValueError(f"Expected cached (C,H,W) latent, got {tuple(latent.shape)}")
    height, width = (min(size - size % 2, args.max_latent_side) for size in latent.shape[-2:])
    if not (height and width):
        raise ValueError("Cached latent is smaller than the Krea-2 patch size")
    row = (latent.shape[-2] - height) // 2
    col = (latent.shape[-1] - width) // 2
    latent = latent[:, row:row + height, col:col + width][None, :, None, :, :]
    hidden, mask, _ = Krea2TextEncoderOutputsCachingStrategy().load_outputs_npz(str(text_path))
    noise = torch.randn(latent.shape, generator=rng)
    inputs = ((latent + noise) * 0.5, (hidden.unsqueeze(0), mask.unsqueeze(0)), noise - latent)
    return inputs, {"latent": str(latent_path), "text": str(text_path), "input_shape": list(latent.shape)}


def _krea_modules(model, args, use_triton):
    from library.models.krea2_raw.lora_targets import KREA2_LORA_INJECTION_POINTS

    adapters, frozen = {}, {}
    torch.random.default_generator.manual_seed(args.seed)
    for index, block in enumerate(model.blocks):
        for target in KREA2_LORA_INJECTION_POINTS:
            suffix = target.removeprefix("blocks.N.")
            parent_path, attr = suffix.rsplit(".", 1)
            parent = block.get_submodule(parent_path)
            layer = getattr(parent, attr)
            name = f"blocks.{index}.{suffix}"
            if use_triton:
                bias = layer.bias.to(args.device) if layer.bias is not None else None
                packed = triton_quantize_block_int8_2d(layer.weight.to(args.device))
                layer = JetfireTritonLinear(packed, bias)
                setattr(parent, attr, layer)
                frozen[name] = layer
            adapters[name] = _attach_lora(name, layer, args.device)
    return adapters, frozen


def _packed_matches_checkpoint(frozen, args):
    from safetensors import safe_open

    if not frozen:
        return None
    matches = []
    with safe_open(args.source, framework="pt", device="cpu") as checkpoint:
        for name, layer in frozen.items():
            dense = checkpoint.get_tensor(f"{name}.weight").to(args.device, torch.bfloat16)
            baseline = triton_quantize_block_int8_2d(dense)
            matches.append(layer.codes.eq(baseline.codes).all() & layer.scale_bits.eq(baseline.scales).all())
    return bool(torch.stack(matches).all())


def _krea_arm(args, inputs, use_triton):
    from library.models.krea2_raw.attention_backend import prepare_krea2_attention
    from library.models.krea2_raw.family import forward_for_loss
    from library.models.krea2_raw.weights import load_krea2_dit

    device = args.device
    model = load_krea2_dit(args.source, device="cpu", dtype=torch.bfloat16, eval=False)
    model.requires_grad_(False)
    model.enable_gradient_checkpointing()
    prepare_krea2_attention(model, "torch", dtype=torch.bfloat16)
    adapters, frozen = _krea_modules(model, args, use_triton)
    swap = 0 if use_triton else args.bf16_swap
    if swap:
        model.enable_block_swap(swap, device, restore_mode="foreach")
        model.move_to_device_except_swap_blocks(device)
    else:
        model.to(device)
    params = [parameter for adapter in adapters.values() for parameter in adapter.parameters()]
    initial = torch.cat([param.detach().flatten() for param in params])
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    x, (hidden, mask), target = inputs
    x, hidden = x.to(device, torch.bfloat16), hidden.to(device, torch.bfloat16)
    target, mask = target.to(device), mask.to(device)
    sigma = torch.full((1,), 0.5, device=device, dtype=torch.bfloat16)
    model.prepare_block_swap_before_forward(free_cache=False)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    output, gradients = None, None
    samples, losses, finite = [], [], []
    for step in range(KREA2_STEPS):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        model.prepare_block_swap_before_forward(free_cache=False)
        velocity = forward_for_loss(model, x, (hidden, mask), sigma)
        loss = F.mse_loss(velocity.float(), target)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000)
        losses.append(loss.detach())
        finite.append(torch.stack([param.grad.isfinite().all() for param in params]).all())
        if step == 0:
            output = velocity.detach()
            gradients = torch.cat([param.grad.detach().flatten() for param in params])

    peak, reserved = torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)
    if swap:
        model.offloader.set_forward_only(False)
    final = torch.cat([param.detach().flatten() for param in params])
    param_ids = {id(param) for param in params}
    base_parameters = tuple(model.parameters())
    report = {
        "samples_ms": samples, "steady_median_ms": statistics.median(samples[2:]),
        "peak_allocated_mib": peak / MIB, "peak_reserved_mib": reserved / MIB,
        "blocks_to_swap": swap, "losses": torch.stack(losses).tolist(),
        "finite_grad_by_step": torch.stack(finite).tolist(), "lora_delta_l2": (final - initial).norm().item(),
        "lora_modules": list(adapters), "lora_parameters": initial.numel(),
        "packed_modules": len(frozen), "packed_bytes_unchanged": _packed_matches_checkpoint(frozen, args),
        "trainable_or_grad_base_tensors": sum(p.requires_grad or p.grad is not None for p in base_parameters),
        "base_parameters_in_optimizer": sum(id(p) in param_ids for p in base_parameters),
        "packed_grad_tensors": sum(t.grad is not None for layer in frozen.values() for t in layer.buffers()),
    }
    report["invariants_passed"] = (
        (not frozen or report["packed_bytes_unchanged"])
        and not (report["trainable_or_grad_base_tensors"] or report["base_parameters_in_optimizer"]
                 or report["packed_grad_tensors"])
        and all(report["finite_grad_by_step"])
        and all(math.isfinite(loss) for loss in report["losses"])
        and math.isfinite(report["lora_delta_l2"]) and report["lora_delta_l2"] > 0
    )
    return report, output.to("cpu"), gradients.to("cpu")


def _bench_krea2(args):
    if not args.source.is_file():
        raise FileNotFoundError(f"Missing Krea-2 checkpoint: {args.source}")
    inputs, source = _cached_krea_inputs(args, torch.Generator().manual_seed(args.seed))
    dense, dense_output, dense_grad = _krea_arm(args, inputs, False)
    gc.collect()
    torch.cuda.empty_cache()
    triton, triton_output, triton_grad = _krea_arm(args, inputs, True)
    gc.collect()
    torch.cuda.empty_cache()
    if dense["lora_modules"] != triton["lora_modules"] or dense["lora_parameters"] != triton["lora_parameters"]:
        raise RuntimeError("LoRA targets differ between Krea-2 arms")
    metrics = _metric_rows({
        "forward_step_0": _metrics(triton_output, dense_output),
        "lora_grad_step_0": _metrics(triton_grad, dense_grad),
    })
    return {
        "source": str(args.source), "cache": source, "steps": KREA2_STEPS,
        "rank": LORA_RANK, "sigma": 0.5, "optimizer": "AdamW", "lr": 1e-4,
        "gradient_checkpointing": True, "bf16": dense, "jetfire_triton": triton, **metrics,
        "grad_cos": metrics["lora_grad_step_0"]["cosine"],
        "steady_speedup_vs_bf16": dense["steady_median_ms"] / triton["steady_median_ms"],
        "invariants_passed": dense["invariants_passed"] and triton["invariants_passed"],
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import triton

    args.run_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.device.index is not None:
        torch.cuda.set_device(args.device)
    properties = torch.cuda.get_device_properties(args.device)
    report = {
        "gpu": properties.name, "capability": [properties.major, properties.minor],
        "gpu_total_mib": properties.total_memory / MIB, "torch": torch.__version__,
        "triton": triton.__version__, "cuda_build": torch.version.cuda, "seed": args.seed,
        "warmup": args.warmup, "iterations": args.iters,
    }
    path = args.run_dir / "jetfire_triton_m21.json"
    with path.open("x", encoding="utf-8") as artifact:
        def save_report():
            artifact.seek(0)
            json.dump(report, artifact, indent=2)
            artifact.truncate()
            artifact.flush()

        save_report()
        if args.benchmarks in ("all", "op"):
            report["op"] = _bench_op(args)
            save_report()
        if args.benchmarks in ("all", "edge"):
            report["edge"] = _bench_edge(args, torch.Generator().manual_seed(args.seed))
            save_report()
        if args.benchmarks in ("all", "krea2"):
            report["krea2"] = _bench_krea2(args)
            save_report()
    print(path)
    return int(not report.get("krea2", {}).get("invariants_passed", True))


if __name__ == "__main__":
    raise SystemExit(main())
