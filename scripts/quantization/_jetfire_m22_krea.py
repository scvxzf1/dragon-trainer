"""Swap-controlled Krea-2 LoRA probes for Jetfire M2.2."""
from __future__ import annotations

import gc
import math
import re
import statistics
import time
from dataclasses import replace
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from library.quantization import JetfireTritonLinear, triton_quantize_block_int8_2d
from scripts.quantization._jetfire_m22_helpers import JETFIRE_MODES, M21, M22, host_snapshot
from scripts.quantization.bench_jetfire_triton_m21 import LORA_RANK, MIB, _attach_lora, _metric_rows, _metrics


KREA_WARMUP = 2
KREA_STEPS = 10


def _cached_inputs(dataset, rng, *, full):
    from library.io.cache import load_cached_latents
    from library.models.krea2_raw.strategy import Krea2TextEncoderOutputsCachingStrategy

    pattern = "*_0896x1200_anima.npz" if full else "*_anima.npz"
    for latent_path in sorted(dataset.rglob(pattern)):
        match = re.fullmatch(r"(.+)_\d+x\d+_anima\.npz", latent_path.name)
        if match is None:
            continue
        text_path = latent_path.with_name(f"{match[1]}_krea2_te.safetensors")
        if not text_path.is_file():
            continue
        latent, *_ = load_cached_latents(str(latent_path))
        if latent.ndim == 4 and latent.shape[1] == 1:
            latent = latent.squeeze(1)
        if latent.ndim != 3 or latent.shape[0] != 16:
            continue
        if full:
            if latent.shape[-2:] != (150, 112):
                continue
        else:
            height, width = latent.shape[-2:]
            if min(height, width) < 64:
                continue
            top, left = (height - 64) // 2, (width - 64) // 2
            latent = latent[:, top:top + 64, left:left + 64]
        latent = latent[None, :, None, :, :].contiguous()
        hidden, mask, _ = Krea2TextEncoderOutputsCachingStrategy().load_outputs_npz(str(text_path))
        noise = torch.randn(latent.shape, generator=rng)
        inputs = ((latent + noise) * 0.5, (hidden.unsqueeze(0), mask.unsqueeze(0)), noise - latent)
        return inputs, {
            "latent": str(latent_path), "text": str(text_path), "input_shape": list(latent.shape),
            "image_tokens": latent.shape[-2] * latent.shape[-1] // 4,
        }
    raise FileNotFoundError(f"No paired Krea-2 cache with {'150x112' if full else 'at least 64x64'} latent in {dataset}")


def _load_krea_model(source, *, full):
    if full:
        from library.models.krea2_raw.weights import load_krea2_dit

        return load_krea2_dit(source, device="cpu", dtype=torch.bfloat16, eval=False)

    from safetensors import safe_open

    from library.models.krea2_raw.dit import SingleMMDiTConfig, SingleStreamDiT

    config = replace(SingleMMDiTConfig.krea2_raw(), layers=6)
    with torch.device("meta"):
        model = SingleStreamDiT(config)
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        weights = {name: checkpoint.get_tensor(name) for name in model.state_dict()}
    model.load_state_dict(weights, strict=True, assign=True)
    return model.to(dtype=torch.bfloat16)


def _mount_krea_lora(model, args, mode):
    from library.models.krea2_raw.lora_targets import KREA2_LORA_INJECTION_POINTS

    adapters, packed = nn.ModuleList(), {}
    torch.random.default_generator.manual_seed(args.seed)
    for index, block in enumerate(model.blocks):
        for target in KREA2_LORA_INJECTION_POINTS:
            relative_path = target.removeprefix("blocks.N.")
            name = f"blocks.{index}.{relative_path}"
            layer = block.get_submodule(relative_path)
            if mode is not None:
                bias = layer.bias.to(args.device) if layer.bias is not None else None
                layer = JetfireTritonLinear(layer.weight.detach().to(args.device), bias, mode=mode)
                block.set_submodule(relative_path, layer)
                packed[name] = layer
            adapters.append(_attach_lora(name, layer, args.device))
    return adapters, packed


def _packed_unchanged(packed, args):
    from safetensors import safe_open

    matches = []
    with safe_open(args.source, framework="pt", device="cpu") as checkpoint:
        for name, layer in packed.items():
            weight = checkpoint.get_tensor(f"{name}.weight").to(args.device, torch.bfloat16)
            original = triton_quantize_block_int8_2d(weight, scale_format=layer.scale_format)
            matches.append(layer.codes.eq(original.codes).all() & layer.scale_bits.eq(original.scales).all())
    return torch.stack(matches).all()


def _flatten_params(params):
    return torch.cat(tuple(param.detach().flatten() for param in params))


def _train_step(model, optimizer, x, context, target, sigma):
    from library.models.krea2_raw.family import forward_for_loss

    optimizer.zero_grad(set_to_none=True)
    model.prepare_block_swap_before_forward(free_cache=False)
    velocity = forward_for_loss(model, x, context, sigma)
    loss = F.mse_loss(velocity.float(), target)
    loss.backward()
    optimizer.step()
    return velocity.detach(), loss.detach()


def _time_training(model, optimizer, params, inputs, device):
    x, (hidden, mask), target = inputs
    x, hidden = x.to(device, torch.bfloat16), hidden.to(device, torch.bfloat16)
    target, mask = target.to(device), mask.to(device)
    sigma = torch.full((1,), 0.5, device=device, dtype=torch.bfloat16)
    step = partial(_train_step, model, optimizer, x, (hidden, mask), target, sigma)
    initial = host_snapshot(_flatten_params(params))
    velocity, loss = step()
    forward_zero = host_snapshot(velocity)
    grad_zero = host_snapshot(_flatten_params(param.grad for param in params))
    losses = [loss]
    for _ in range(KREA_WARMUP - 1):
        losses.append(step()[1])
    torch.cuda.synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(KREA_STEPS):
        start = time.perf_counter()
        losses.append(step()[1])
        torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000)
    peak = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    final = host_snapshot(_flatten_params(params))
    loss_cpu = host_snapshot(torch.stack(losses))
    final_grad_finite = host_snapshot(torch.stack([param.grad.isfinite().all() for param in params]).all())
    torch.cuda.synchronize(device)
    report = {
        "samples_ms": samples, "steady_median_ms": statistics.median(samples),
        "baseline_allocated_mib": baseline / MIB, "peak_allocated_mib": peak / MIB,
        "peak_reserved_mib": reserved / MIB, "peak_delta_mib": (peak - baseline) / MIB,
        "losses": loss_cpu.tolist(), "step_0_and_final_grad_finite": bool(grad_zero.isfinite().all() & final_grad_finite),
        "lora_delta_l2": float((final - initial).norm()), "lora_parameters": initial.numel(),
    }
    return report, forward_zero, grad_zero


def _training_integrity(model, adapters, packed, optimizer, args):
    adapter_ids = {id(param) for param in adapters.parameters()}
    optimizer_ids = {id(param) for group in optimizer.param_groups for param in group["params"]}
    packed_buffers = [buffer for layer in packed.values() for buffer in layer.buffers()]
    unchanged = None
    if packed:
        unchanged_cpu = host_snapshot(_packed_unchanged(packed, args))
        torch.cuda.synchronize(args.device)
        unchanged = bool(unchanged_cpu)
    return {
        "packed_modules": len(packed), "packed_bytes_unchanged": unchanged,
        "packed_grad_tensors": sum(buffer.grad is not None for buffer in packed_buffers),
        "trainable_or_grad_base_tensors": sum(param.requires_grad or param.grad is not None for param in model.parameters()),
        "base_parameters_in_optimizer": sum(id(param) in optimizer_ids for param in model.parameters()),
        "packed_buffers_in_lora_parameters": sum(id(buffer) in adapter_ids for buffer in packed_buffers),
        "unexpected_lora_dtypes": sorted({str(param.dtype) for param in adapters.parameters() if param.dtype != torch.float32}),
        "optimizer_is_lora_only": optimizer_ids == adapter_ids == {id(param) for param in optimizer.state},
    }


def _krea_arm(args, inputs, mode, *, full, swap):
    from library.models.krea2_raw.attention_backend import prepare_krea2_attention

    model = _load_krea_model(args.source, full=full).requires_grad_(False)
    model.enable_gradient_checkpointing()
    prepare_krea2_attention(model, "torch", dtype=torch.bfloat16)
    adapters, packed = _mount_krea_lora(model, args, mode)
    if swap:
        model.enable_block_swap(swap, args.device, restore_mode="foreach")
        model.move_to_device_except_swap_blocks(args.device)
    else:
        model.to(args.device)

    params = tuple(adapters.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    report, output, grad = _time_training(model, optimizer, params, inputs, args.device)
    report.update(_training_integrity(model, adapters, packed, optimizer, args))
    report.update(blocks_to_swap=swap, lora_modules=[adapter.lora_name for adapter in adapters])
    report["invariants_passed"] = (
        (not packed or report["packed_bytes_unchanged"])
        and not any(report[key] for key in (
            "packed_grad_tensors", "trainable_or_grad_base_tensors", "base_parameters_in_optimizer",
            "packed_buffers_in_lora_parameters", "unexpected_lora_dtypes",
        ))
        and report["optimizer_is_lora_only"] and report["step_0_and_final_grad_finite"]
        and all(math.isfinite(loss) for loss in report["losses"])
        and math.isfinite(report["lora_delta_l2"]) and report["lora_delta_l2"] > 0.0
    )
    return report, output, grad


def bench_krea(args, *, full):
    if not args.source.is_file():
        raise FileNotFoundError(f"Missing Krea-2 checkpoint: {args.source}")
    inputs, cache = _cached_inputs(args.dataset, torch.Generator().manual_seed(args.seed), full=full)
    arms, outputs, gradients = {}, {}, {}
    for name, mode in ({"bf16": None} | JETFIRE_MODES).items():
        swap = args.full_bf16_swap if full and mode is None else 0
        arms[name], outputs[name], gradients[name] = _krea_arm(args, inputs, mode, full=full, swap=swap)
        gc.collect()
        torch.cuda.empty_cache()
    dense = arms["bf16"]
    for name in JETFIRE_MODES:
        candidate = arms[name]
        if (candidate["lora_modules"], candidate["lora_parameters"]) != (dense["lora_modules"], dense["lora_parameters"]):
            raise RuntimeError("LoRA targets or parameter counts differ between Krea-2 arms")
        candidate["vs_bf16_step_0"] = _metric_rows({
            "forward": _metrics(outputs[name], outputs["bf16"]), "lora_grad": _metrics(gradients[name], gradients["bf16"]),
        })
        candidate["rel_l2"] = candidate["vs_bf16_step_0"]["forward"]["rel_l2"]
        candidate["grad_cos"] = candidate["vs_bf16_step_0"]["lora_grad"]["cosine"]
        if candidate["blocks_to_swap"] == dense["blocks_to_swap"]:
            candidate["speedup_vs_bf16"] = dense["steady_median_ms"] / candidate["steady_median_ms"]
    arms[M22]["speedup_vs_m21"] = arms[M21]["steady_median_ms"] / arms[M22]["steady_median_ms"]
    arms[M22]["vs_m21_step_0"] = _metric_rows({
        "forward": _metrics(outputs[M22], outputs[M21]), "lora_grad": _metrics(gradients[M22], gradients[M21]),
    })
    return {
        "arms": arms, "source": str(args.source), "cache": cache, "main_blocks": 28 if full else 6,
        "checkpointing": True, "attention": "torch", "rank": LORA_RANK, "alpha": LORA_RANK,
        "optimizer": "AdamW", "lr": 1e-4, "sigma": 0.5, "warmup_steps": KREA_WARMUP, "steady_steps": KREA_STEPS,
        "bf16_same_swap": dense["blocks_to_swap"] == 0,
        "invariants_passed": all(arm["invariants_passed"] for arm in arms.values()),
    }
