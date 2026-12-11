"""Six-block and full Krea-2 training probes with one shared AQLoRA v2 partition."""
from __future__ import annotations

import gc
import math
import statistics
import time
from dataclasses import asdict
from functools import partial
from itertools import chain

import torch
from torch import nn

from library.quantization import apply_qtip_aqlora_to_model, plan_qtip_aqlora_layers
from library.quantization.qtip_aqlora import _snapshot_to_cpu, _tensor_sha256
from scripts.quantization._jetfire_m22_krea import _cached_inputs, _flatten_params, _load_krea_model, _train_step
from scripts.quantization._qtip_m21_helpers import MIB, QTIP_3B_L8, QTIP_4B_L10, nf4_linear
from scripts.quantization.bench_jetfire_triton_m21 import _metric_rows, _metrics


KREA_STEPS = 10
KREA_WARMUP = 2
KREA_BF16_SWAP = 20
LORA_RANK = 16
LORA_ALPHA = 8
LR = 1e-4
NF4 = "nf4_aqlora_alpha2"
QTIP_4B = "qtip_4b_1mad_aqlora_alpha2"
QTIP_3B = "qtip_3b_1mad_aqlora_alpha2"


def _mount_lora(model, args):
    from library.models.krea2_raw.lora_targets import KREA2_LORA_INJECTION_POINTS
    from networks.lora_modules.lora import LoRAModule

    torch.random.default_generator.manual_seed(args.seed)
    adapters = nn.ModuleList()
    for index in range(len(model.blocks)):
        for target in KREA2_LORA_INJECTION_POINTS:
            name = target.replace("blocks.N.", f"blocks.{index}.")
            adapter = LoRAModule(name, model.get_submodule(name), lora_dim=LORA_RANK, alpha=LORA_ALPHA)
            adapter.apply_to()
            adapters.append(adapter.to(args.device))
    return adapters


def _mount_codec(model, arm, plan, args):
    if arm == "bf16":
        return {}
    if arm == NF4:
        for name in plan.quantized_modules:
            linear = model.get_submodule(name)
            model.set_submodule(name, nf4_linear(linear.weight, linear.bias, args.device))
        return {"quantized_modules": plan.quantized_modules, "runtime_codec": "bnb_nf4_double_quant"}
    config = QTIP_4B_L10 if arm == QTIP_4B else QTIP_3B_L8
    summary = apply_qtip_aqlora_to_model(
        model, kept_bf16_modules=plan.kept_bf16_modules, quantized_modules=plan.quantized_modules,
        qtip_config=config, cache_dir=args.cache_dir, quant_device=args.device, target_device=args.device,
        family=plan.family, scope=plan.scope, keep_bf16_ratio=plan.keep_bf16_ratio, alpha_attn=plan.alpha_attn,
    )
    return asdict(summary) | {"runtime_codec": "qtip_1mad_triton"}


def _frozen_payload(model, nf4_paths):
    yield from chain(model.named_parameters(), model.named_buffers())
    for path in nf4_paths:
        state = model.get_submodule(path).weight.quant_state
        for prefix, section in ((f"{path}.quant_state", state), (f"{path}.quant_state.state2", state.state2)):
            for name in ("absmax", "code", "offset"):
                value = getattr(section, name)
                if isinstance(value, torch.Tensor):
                    yield f"{prefix}.{name}", value


def _frozen_digests(model, nf4_paths):
    return {name: _tensor_sha256(tensor) for name, tensor in _frozen_payload(model, nf4_paths)}


def _snapshot_step(params, output):
    gradients = _flatten_params(param.grad for param in params)
    return _snapshot_to_cpu(output, gradients)


def _time_training(model, adapters, inputs, device):
    activation, (hidden, mask), target = inputs
    activation, hidden = activation.to(device, torch.bfloat16), hidden.to(device, torch.bfloat16)
    params = tuple(adapters.parameters())
    optimizer = torch.optim.AdamW(params, lr=LR)
    sigma = torch.full((1,), 0.5, device=device, dtype=torch.bfloat16)
    step = partial(_train_step, model, optimizer, activation, (hidden, mask.to(device)), target.to(device), sigma)
    (initial,) = _snapshot_to_cpu(_flatten_params(params))
    losses, samples_ms = [], []
    output_zero = grad_zero = None
    base = 0
    torch.cuda.synchronize(device)
    for index in range(KREA_STEPS):
        if index == KREA_WARMUP:
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        output, loss = step()
        torch.cuda.synchronize(device)
        samples_ms.append((time.perf_counter() - start) * 1000)
        losses.append(loss)
        if index == 0:
            output_zero, grad_zero = _snapshot_step(params, output)
        del output
    peak = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    last_grad_finite = torch.stack([param.grad.isfinite().all() for param in params]).all()
    final, host_losses, last_grad_finite = _snapshot_to_cpu(_flatten_params(params), torch.stack(losses), last_grad_finite)
    changed = float((final - initial).norm())
    losses = host_losses.tolist()
    return {
        "samples_ms": samples_ms, "steady_median_ms": statistics.median(samples_ms[KREA_WARMUP:]),
        "baseline_allocated_mib": base / MIB, "peak_allocated_mib": peak / MIB,
        "peak_reserved_mib": reserved / MIB, "peak_delta_mib": (peak - base) / MIB,
        "losses": losses, "lora_delta_l2": changed, "lora_parameters": initial.numel(),
        "finite": all(math.isfinite(loss) for loss in losses) and bool(
            output_zero.isfinite().all() & grad_zero.isfinite().all() & last_grad_finite
        ),
        "optimizer_is_lora_only": {id(param) for param in params} == {id(param) for param in optimizer.state},
    }, output_zero, grad_zero


def _train_arm(model, arm, plan, args, inputs, *, full):
    from library.models.krea2_raw.attention_backend import prepare_krea2_attention

    model.train().requires_grad_(False)
    start = time.perf_counter()
    codec = _mount_codec(model, arm, plan, args)
    torch.cuda.synchronize(args.device)
    codec_preparation_s = time.perf_counter() - start
    prepare_krea2_attention(model, "torch", dtype=torch.bfloat16)
    model.enable_gradient_checkpointing()
    adapters = _mount_lora(model, args)
    swap = KREA_BF16_SWAP if full and arm == "bf16" else 0
    if swap:
        model.enable_block_swap(swap, args.device, restore_mode="foreach", transfer_dtype="bf16")
        model.move_to_device_except_swap_blocks(args.device)
        model.switch_block_swap_for_training()
    else:
        model.to(args.device)
    nf4_paths = plan.quantized_modules if arm == NF4 else ()
    before = _frozen_digests(model, nf4_paths)
    report, output, grad = _time_training(model, adapters, inputs, args.device)
    model.prepare_block_swap_before_forward(free_cache=False)
    torch.cuda.synchronize(args.device)
    after = _frozen_digests(model, nf4_paths)
    changed = sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
    base_grad_tensors = sum(
        tensor.requires_grad or tensor.grad is not None for _, tensor in _frozen_payload(model, nf4_paths)
    )
    report.update(
        codec=codec, codec_preparation_s=codec_preparation_s, blocks_to_swap=swap,
        swap_transfer_dtype="bf16" if swap else None,
        lora_modules=[adapter.lora_name for adapter in adapters], base_grad_tensors=base_grad_tensors,
        frozen_tensor_count=len(before), frozen_bytes_unchanged=not changed, frozen_changed_tensors=changed,
    )
    report["invariants_passed"] = (
        not changed and base_grad_tensors == 0 and report["finite"] and report["optimizer_is_lora_only"]
        and 0 < report["lora_delta_l2"] < math.inf
    )
    return report, output, grad


def _compare_arms(arms, outputs, grads):
    oracle = arms["bf16"]
    for name, report in arms.items():
        if (report["lora_modules"], report["lora_parameters"]) != (oracle["lora_modules"], oracle["lora_parameters"]):
            raise RuntimeError(f"LoRA target inventory differs from BF16 for {name}")
        comparison = _metric_rows({
            "forward": _metrics(outputs[name], outputs["bf16"]), "lora_grad": _metrics(grads[name], grads["bf16"]),
        })
        report.update(
            rel_l2=comparison["forward"]["rel_l2"], grad_cos=comparison["lora_grad"]["cosine"],
            vs_bf16_step_0=comparison,
        )
        if report["blocks_to_swap"] == oracle["blocks_to_swap"]:
            report["speedup_vs_bf16"] = oracle["steady_median_ms"] / report["steady_median_ms"]
    for name in (QTIP_4B, QTIP_3B):
        if name in arms:
            arms[name]["speedup_vs_nf4"] = arms[NF4]["steady_median_ms"] / arms[name]["steady_median_ms"]


def bench_krea(args, *, full):
    if not args.source.is_file():
        raise FileNotFoundError(f"Missing Krea-2 BF16 checkpoint: {args.source}")
    inputs, cache = _cached_inputs(args.dataset, torch.Generator().manual_seed(args.seed), full=full)
    model = _load_krea_model(args.source, full=full)
    start = time.perf_counter()
    plan = plan_qtip_aqlora_layers(model)
    scoring_s = time.perf_counter() - start
    arms, outputs, grads = {}, {}, {}
    for name in (("bf16", NF4, QTIP_4B) if full else ("bf16", NF4, QTIP_4B, QTIP_3B)):
        print(f"Krea-2 {'full' if full else 'sub'}: {name}", flush=True)
        if name != "bf16":
            model = _load_krea_model(args.source, full=full)
        arms[name], outputs[name], grads[name] = _train_arm(model, name, plan, args, inputs, full=full)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    _compare_arms(arms, outputs, grads)
    return {
        "source": str(args.source), "cache": cache, "main_blocks": 28 if full else 6,
        "steps": KREA_STEPS, "warmup_steps": KREA_WARMUP, "steady_window": [KREA_WARMUP, KREA_STEPS - 1],
        "checkpointing": True, "attention": "torch", "precision": "bf16", "rank": LORA_RANK, "alpha": LORA_ALPHA,
        "optimizer": "AdamW", "lr": LR, "sigma": 0.5, "scoring_s": scoring_s, "partition": plan.to_report_dict(),
        "arms": arms, "invariants_passed": all(report["invariants_passed"] for report in arms.values()),
    }
