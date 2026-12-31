"""Synthetic Qwen Image 2.1 block on gfx936: BF16 vs bw_rocblas with attention LoRA16.

Print JSONL accuracy, HIP event timings and an extra Kineto Core% profile.
No checkpoints, datasets, gradient checkpointing or optimizer updates.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

D, FF, HEADS, RANK = 4096, 12288, 32, 16
PROJECTIONS = {
    "attn.to_q": (D, D),
    "attn.to_k": (D, D),
    "attn.to_v": (D, D),
    "attn.to_out.0": (D, D),
    "img_mlp.gate_layer": (D, FF),
    "img_mlp.proj": (D, FF),
    "img_mlp.out": (FF, D),
}


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--height", type=int, default=64, help="Latent grid rows")
    parser.add_argument("--width", type=int, default=64, help="Latent grid columns")
    parser.add_argument("--text-tokens", type=int, default=75)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--attn-mode", choices=("flash", "torch"), default="flash")
    parser.add_argument("--cache-wt", type=int, choices=(0, 1), default=0)
    parser.add_argument("--seed", type=int, default=936)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--min-cos", type=float, default=0.99, help="Output and input gradient cosine floor")
    parser.add_argument("--min-grad-cos", type=float, default=0.95, help="Each LoRA gradient cosine floor")
    parser.add_argument("--no-profile", action="store_true", help="Skip Kineto and kernel count checks")
    args = parser.parse_args()
    if min(args.height, args.width, args.batch_size, args.text_tokens, args.warmup, args.iters) < 1:
        parser.error("dimensions, warmup and iterations must be positive")
    if (
        args.height % 2
        or args.width % 2
        or args.batch_size * (args.height * args.width + args.text_tokens) < 17
    ):
        parser.error("use an even latent grid and at least 17 total token rows")
    if not (0 <= args.min_cos <= 1 and 0 <= args.min_grad_cos <= 1):
        parser.error("cosine floors must be in [0, 1]")
    return args


def configure(int8, cache_wt):
    os.environ.update(
        DRAGON_BW_INT8_BACKEND="rocblas" if int8 else "off",
        DRAGON_BW_INT8_CACHE_WT=str(cache_wt) if int8 else "0",
        DRAGON_BW_INT8_FUSE_LORA=str(int(int8)),
        DRAGON_BW_INT8_FUSE_LORA_BWD=str(int(int8)),
        DRAGON_BW_HIP_LORA_FWD_VARIANT="v4_lds16",
        DRAGON_BW_HIP_LORA_BWD_VARIANT="v4_lds16",
        DRAGON_BW_INT8_SKIP="",
        DRAGON_JETFIRE_K128_BLOCKS="",
        DRAGON_DIT_TRITON_FUSION="off",
        DRAGON_BW_HIP_FUSE_ROPE="0",
        DRAGON_BW_HIP_SHARE_QKV_QUANT="0",
        DRAGON_HIP_FA2_CUSTOMOP="1",
    )


def preflight(args):
    import torch

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("Select a single idle gfx936 device with DTK/ROCm PyTorch")
    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    if props.gcnArchName.split(":")[0] != "gfx936" or props.warp_size != 64:
        raise RuntimeError(f"Expected gfx936 wave64, got {props}")
    emit(
        "setup",
        torch=torch.__version__,
        hip=torch.version.hip,
        device=str(props),
        free_gib=torch.cuda.mem_get_info(device)[0] / 2**30,
        args=vars(args),
    )
    from library.quantization import _bw_lora_epilogue_ops as epilogue
    from library.quantization import _jetfire_hip_ops as hip

    if hip.ensure_bw_hip_loaded(device) is None:
        raise RuntimeError(f"BW HIP INT8 unavailable: {hip._LOAD_FAILED}")
    for backward in (False, True):
        if hip._bw_lora16_epilogue(device, "v4_lds16", backward=backward) is None:
            raise RuntimeError(f"v4_lds16 unavailable (backward={backward})")
    epilogue.check_bw_lora16_lane_mapping(device)
    return device


def build(args, device, int8):
    import torch
    from diffusers.models.transformers.transformer_qwenimage21 import (
        QwenImage21TransformerBlock,
    )
    from torch import nn

    from library.models.qwen_image_2_1.attention_backend import (
        prepare_qwen_image_2_1_attention,
    )
    from library.quantization.jetfire_wiring import apply_jetfire_to_training_model
    from networks.lora_modules.lora import LoRAModule

    torch.manual_seed(args.seed)
    model, network = nn.Module(), nn.Module()
    network.unet_loras = nn.ModuleList()
    with torch.device(device):
        block = QwenImage21TransformerBlock(D, HEADS, D // HEADS, mlp_ratio=3).bfloat16()
        model.transformer_blocks = nn.ModuleList([block.requires_grad_(False)])
    prepare_qwen_image_2_1_attention(model, args.attn_mode, dtype=torch.bfloat16, device=device)
    for norm in (block.img_norm1, block.img_norm2):
        if not isinstance(norm, nn.LayerNorm) or norm.weight is not None or norm.bias is not None:
            raise RuntimeError("Expected non-affine image LayerNorm")
    # Backend initialization can consume random numbers on the first arm.
    torch.manual_seed(args.seed + 2)
    with torch.device(device):
        for name, shape in PROJECTIONS.items():
            layer = block.get_submodule(name)
            if (layer.in_features, layer.out_features) != shape or layer.bias is not None:
                raise RuntimeError(f"Unexpected projection {name}: {layer}")
            if name.startswith("attn."):
                adapter = LoRAModule(name.replace(".", "_"), layer, lora_dim=RANK, alpha=RANK)
                # Exercise both dDown and dUp on the first backward pass.
                nn.init.normal_(adapter.lora_up.weight, std=0.01)
                adapter.apply_to()
                network.unet_loras.append(adapter)
    model.train()
    network.train()
    if int8:
        summary = apply_jetfire_to_training_model(
            model,
            network,
            mode="bidirectional_int8",
            scope="main_blocks",
            pack_device=device,
            stochastic_rounding=False,
            fused_nonlinear=False,
        )
        emit("packing", **asdict(summary))
        if (summary.mode, summary.lora_patched, summary.module_replaced) != ("bw_rocblas_rowwise", 4, 3):
            raise RuntimeError(f"Unexpected BW wiring: {summary}")
        for adapter in network.unet_loras:
            layer = adapter.org_module_ref[0]
            if getattr(layer, "_bw_i8_backend", None) != "rocblas" or layer.forward == adapter.forward:
                raise RuntimeError(f"Expected fused LoRA16 on {adapter.lora_name}")
    return block, network


def inputs(args, device):
    import torch
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Rope

    torch.manual_seed(args.seed + 1)
    b, t = args.batch_size, args.text_tokens
    length = t + args.height * args.width
    x = torch.randn(b, length, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    modulation = torch.randn(b + 1, 4 * D, device=device, dtype=torch.bfloat16) * 0.25
    target = torch.arange(length, device=device) >= t
    rope = QwenImage21Rope(10000, [16, 56, 56])([(1, args.height, args.width)], target, device)
    kwargs = {
        "rotary_emb": rope,
        "target_token_mask": target,
        "segments": [(0, t, True)],
        "key_valid": torch.ones(b, length, device=device, dtype=torch.bool),
    }
    return x, torch.randn_like(x), modulation, kwargs


def snapshot(y, x, network):
    tensors = {"y": y, "dx": x.grad}
    tensors.update((key, p.grad) for key, p in network.named_parameters() if p.requires_grad)
    if len(tensors) != 10:
        raise RuntimeError("Expected output, dX and eight attention LoRA gradients")
    result = {}
    for key, value in tensors.items():
        if value is None or not value.isfinite().all() or not value.count_nonzero():
            raise RuntimeError(f"Missing, non-finite or zero tensor: {key}")
        result[key] = value.detach().cpu()
    return result


def accuracy(sample, reference, args):
    if sample.keys() != reference.keys():
        raise RuntimeError("Mismatched gradient sets")
    scores = {}
    for name, tensor in sample.items():
        a, b = tensor.flatten().double(), reference[name].flatten().double()
        scores[name] = (a.dot(b) / (a.norm() * b.norm())).clamp(-1, 1).item()
    passed = all(v >= (args.min_cos if k in ("y", "dx") else args.min_grad_cos) for k, v in scores.items())
    emit("accuracy", reference="bf16", arm="bw_rocblas", cosine=scores, passed=passed)
    return passed


def measure(step, args):
    import torch

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(args.iters)]
    for triple in events:
        step(triple)
    torch.cuda.synchronize()
    metrics = {
        "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    for name, start, end in (("fwd", 0, 1), ("bwd", 1, 2), ("total", 0, 2)):
        samples = [row[start].elapsed_time(row[end]) for row in events]
        metrics[name] = {
            "samples_ms": samples,
            "median_ms": statistics.median(samples),
            "stdev_ms": statistics.pstdev(samples),
        }
    return metrics


def profile(step, arm, rows):
    """Core% = device time of seven base GEMMs + seven dX GEMMs / all device time."""
    import torch

    activities = torch.profiler.ProfilerActivity
    with torch.profiler.profile(activities=[activities.CPU, activities.CUDA], record_shapes=True) as prof:
        step()
        torch.cuda.synchronize()
    events = prof.events()
    gpu = [e for e in events if e.device_type.name in ("CUDA", "HIP")]
    total_us = sum(e.device_time_total for e in gpu)
    if total_us <= 0:
        raise RuntimeError("Kineto has no device events. Check DTK tracing or use --no-profile.")
    int8 = arm == "bw_rocblas"
    op = "aten::_int_mm" if int8 else "aten::mm"
    # Use correlated device durations, never add CPU dispatch time to the denominator.
    expected = Counter(((rows, k), (k, n)) for k, n in PROJECTIONS.values())
    expected.update(((rows, n), (n, k)) for k, n in PROJECTIONS.values())
    core = []
    for event in events:
        if event.device_type.name == "CPU" and event.name == op:
            pair = tuple(tuple(shape) for shape in event.input_shapes[:2])
            if pair in expected:
                core.append((pair, event.device_time_total))
    core_us = sum(duration for _, duration in core)
    if Counter(pair for pair, _ in core) != expected or any(t <= 0 for _, t in core) or core_us > total_us:
        raise RuntimeError(f"Incomplete Kineto attribution for 14 {op} projections: {core}")
    epilogues = [e for e in gpu if "k_bw_epilogue_i32_bf16_lora16_v4_lds16" in e.name]
    if len(epilogues) != (8 if int8 else 0):
        raise RuntimeError(f"Unexpected LoRA16 v4 kernel count: {len(epilogues)}")
    emit(
        "profile",
        arm=arm,
        op=op,
        calls=len(core),
        core_us=core_us,
        device_us=total_us,
        lora_v4_calls=len(epilogues),
        lora_v4_us=sum(e.device_time_total for e in epilogues),
        **{"Core%": 100 * core_us / total_us},
    )


def run_arm(args, device, arm):
    int8 = arm == "bw_rocblas"
    configure(int8, args.cache_wt)
    block, network = build(args, device, int8)
    x, dy, modulation, kwargs = inputs(args, device)

    def step(events=None):
        network.zero_grad(set_to_none=True)
        x.grad = None
        if events:
            events[0].record()
        y = block(x, modulation, **kwargs)
        if events:
            events[1].record()
        y.backward(dy)
        if events:
            events[2].record()
        return y.detach()

    sample = snapshot(step(), x, network)
    timing = measure(step, args)
    emit("timing", arm=arm, **timing)
    profile_ok = True
    if not args.no_profile:
        try:
            profile(step, arm, x.numel() // D)
        except RuntimeError as exc:
            # Preserve timing and accuracy evidence even if DTK lacks kernel attribution.
            emit("profile_failed", arm=arm, error=str(exc))
            profile_ok = False
    return sample, timing["total"]["median_ms"], profile_ok


def main():
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    configure(False, 0)
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = preflight(args)
    reference, bf16_ms, bf16_ok = run_arm(args, device, "bf16")
    gc.collect()
    torch.cuda.empty_cache()
    sample, int8_ms, int8_ok = run_arm(args, device, "bw_rocblas")
    passed = accuracy(sample, reference, args) and bf16_ok and int8_ok
    emit("complete", passed=passed, speedup_vs_bf16=bf16_ms / int8_ms)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
