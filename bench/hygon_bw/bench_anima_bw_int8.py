"""Eager Anima Block + plain LoRA16 on gfx936. Emit JSON lines to stdout.

Run on an idle, selected BW with python bench/hygon_bw/bench_anima_bw_int8.py
or add --layers 28 --m 8400 for a synthetic 2 x 4200 stack. No optimizer,
checkpointing, input padding, model files or training data. M counts image
rows across the batch. The frozen cross-attention context always has 512 rows
per sample. The extra Kineto pass is outside the timing and memory windows.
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

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from library.anima.models import Block, VideoRopePosition3DEmb
from library.quantization import _bw_lora_epilogue_ops as epilogue
from library.quantization import _jetfire_hip_ops as hip
from library.quantization.jetfire_wiring import apply_jetfire_to_training_model
from networks import attention_dispatch
from networks.lora_modules.lora import LoRAModule

# B, patch H, patch W. 4224 is an independent grid, never padding for 4200.
CASES = {4032: (1, 63, 64), 4200: (1, 60, 70), 4224: (1, 64, 66), 8400: (2, 60, 70)}
PROJECTIONS = {
    "self_attn.qkv_proj": (2048, 6144),
    "self_attn.output_proj": (2048, 2048),
    "cross_attn.q_proj": (2048, 2048),
    "cross_attn.kv_proj": (1024, 4096),
    "cross_attn.output_proj": (2048, 2048),
    "mlp.layer1": (2048, 8192),
    "mlp.layer2": (8192, 2048),
}
BASE, INT8, FUSED = "bf16_eager", "bw_rocblas", "bw_rocblas+fuse_lora_v4_lds16"
RANK = 16
BF16 = torch.bfloat16


def emit(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def configure(arm):
    # Override inherited MOSS settings. Only INT8 and the two LoRA epilogues vary.
    options = {
        "DRAGON_BW_INT8_BACKEND": "off" if arm == BASE else "rocblas",
        "DRAGON_BW_INT8_FUSE_LORA": "1" if arm == FUSED else "0",
        "DRAGON_BW_INT8_FUSE_LORA_BWD": "1" if arm == FUSED else "0",
        "DRAGON_BW_HIP_LORA_FWD_VARIANT": "v4_lds16",
        "DRAGON_BW_HIP_LORA_BWD_VARIANT": "v4_lds16",
        "DRAGON_BW_INT8_SKIP": "",
        "DRAGON_JETFIRE_K128_BLOCKS": "",
        "DRAGON_DIT_TRITON_FUSION": "off",
        "DRAGON_BW_HIP_FUSE_ROPE": "0",
        "DRAGON_BW_HIP_FUSE_NORM_QUANT": "0",
        "DRAGON_BW_HIP_FUSE_RESIDUAL": "0",
        "DRAGON_BW_HIP_SHARE_QKV_QUANT": "0",
    }
    os.environ.update(options)
    return options


def preflight(args):
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Requires Linux DTK/ROCm PyTorch and an idle, visible gfx936 GPU")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    if hip._detect_offload_arch(device) != "gfx936" or getattr(props, "warp_size", None) != 64:
        raise RuntimeError(f"Expected gfx936 wave64, got {props}")
    if args.attn_mode == "flash" and not attention_dispatch.check_flash_attn_for_dtype(BF16, device=device):
        raise RuntimeError("BF16 FlashAttention unavailable. Use --attn-mode torch for a separate SDPA run.")
    emit(event="setup", args=vars(args), torch=torch.__version__, hip=torch.version.hip,
         python=sys.version.split()[0], device=str(device), properties=str(props),
         free_gib=torch.cuda.mem_get_info(device)[0] / 2**30, rank=RANK, alpha=RANK,
         context_tokens=512, hip_fa2_wrapper=attention_dispatch.flash_attn_hip_compat_active)
    if hip.ensure_bw_hip_loaded(device) is None:
        raise RuntimeError(f"BW INT8 library unavailable: {hip._LOAD_FAILED}")
    epilogue.ensure_bw_lora_epilogue_loaded(device)
    for backward, expected in ((False, epilogue.bw_epilogue_i32_bf16_lora16_v4),
                               (True, epilogue.bw_epilogue_i32_bf16_lora16_bwd_v4)):
        if hip._bw_lora16_epilogue(device, "v4_lds16", backward=backward) is not expected:
            raise RuntimeError(f"v4_lds16 resolver would fall back (backward={backward})")
    epilogue.check_bw_lora16_lane_mapping(device)
    return device


def build(arm, args, device):
    torch.manual_seed(args.seed)
    unet, network = nn.Module(), nn.Module()
    unet.blocks = nn.ModuleList()
    network.unet_loras = nn.ModuleList()
    with torch.device(device):
        for i in range(args.layers):
            block = Block(x_dim=2048, context_dim=1024, num_heads=16, mlp_ratio=4.0,
                          use_adaln_lora=True, adaln_lora_dim=256)
            block._block_idx = i
            block.init_weights()
            unet.blocks.append(block.requires_grad_(False).to(BF16))
            for name, shape in PROJECTIONS.items():
                layer = block.get_submodule(name)
                if (layer.in_features, layer.out_features) != shape or layer.bias is not None:
                    raise RuntimeError(f"Anima projection changed: {name} {layer}")
                key = f"lora_unet_blocks_{i}_{name.replace('.', '_')}"
                adapter = LoRAModule(key, layer, lora_dim=RANK, alpha=RANK)
                # Nonzero B exercises dA on the first VJP. Keep FP32 master parameters.
                nn.init.normal_(adapter.lora_up.weight, std=0.01)
                adapter.apply_to()
                network.unet_loras.append(adapter)
    unet.train()
    network.train()
    if arm != BASE:
        summary = apply_jetfire_to_training_model(
            unet, network, scope="main_blocks", mode="bidirectional_int8",
            pack_device=device, fused_nonlinear=False, stochastic_rounding=False,
        )
        emit(event="packing", arm=arm, **asdict(summary))
        if (summary.mode != "bw_rocblas_rowwise" or summary.module_replaced
                or summary.lora_patched != len(PROJECTIONS) * args.layers):
            raise RuntimeError(f"Unexpected BW coverage: {summary}")
        for adapter in network.unet_loras:
            layer = adapter.org_module_ref[0]
            if (getattr(layer, "_bw_i8_backend", None) != "rocblas"
                    or (layer.forward == adapter.forward) != (arm == INT8)):
                raise RuntimeError(f"Unexpected LoRA wiring: {adapter.lora_name}")
    return unet.blocks, network


def inputs(m, args, device):
    torch.manual_seed(args.seed + m)
    b, h, w = CASES[m]
    x = torch.randn(b, 1, h, w, 2048, device=device, dtype=BF16, requires_grad=True)
    dy = torch.randn_like(x)
    emb = torch.randn(b, 1, 2048, device=device, dtype=BF16)
    context = torch.randn(b, 512, 1024, device=device, dtype=BF16)
    # The initialized AdaLN up weights are zero. The shared modulation must supply gates.
    adaln = torch.randn(b, 1, 3 * 2048, device=device, dtype=BF16) * 0.25
    pos = VideoRopePosition3DEmb(
        head_dim=128, len_h=256, len_w=256, len_t=128, enable_fps_modulation=False,
        h_extrapolation_ratio=4.0, w_extrapolation_ratio=4.0,
    ).to(device)
    rope = tuple(t.to(BF16) for t in pos.generate_embeddings(x.shape))
    params = attention_dispatch.AttentionParams.create_attention_params(args.attn_mode)
    return x, dy, (emb, context, params, rope, adaln)


def step(blocks, network, data, events=None):
    x, dy, cond = data
    network.zero_grad(set_to_none=True)
    x.grad = None
    if events:
        events[0].record()
    y = x
    for block in blocks:
        y = block(y, *cond)
    if events:
        events[1].record()
    y.backward(dy)
    if events:
        events[2].record()
    return y.detach()


def measure(blocks, network, data, args):
    for _ in range(args.warmup):
        step(blocks, network, data)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(args.iters):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        step(blocks, network, data, events)
        samples.append(events)
    torch.cuda.synchronize()
    metrics = dict(alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
                   reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
    for label, i, j in (("fwd", 0, 1), ("bwd", 1, 2), ("total", 0, 2)):
        times = [e[i].elapsed_time(e[j]) for e in samples]
        metrics[label] = dict(median_ms=statistics.median(times),
                              stdev_ms=statistics.pstdev(times), samples_ms=times)
    return metrics


def snapshot(y, x, network):
    tensors = {"y": y, "dx": x.grad}
    for adapter in network.unet_loras:
        for name, param in adapter.named_parameters():
            tensors[f"{adapter.lora_name}.{name}"] = param.grad
    missing = [key for key, value in tensors.items() if value is None]
    if missing or len(tensors) != 2 + 2 * len(network.unet_loras):
        raise RuntimeError(f"Missing/incorrect LoRA or input gradients: {missing}")
    return {key: value.detach().cpu() for key, value in tensors.items()}


def compare(actual, reference, args):
    if actual.keys() != reference.keys():
        raise RuntimeError("Mismatched LoRA gradient sets")
    scores, nonfinite, zeros = {}, [], []
    for key, value in actual.items():
        a, b = value.flatten().double(), reference[key].flatten().double()
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            nonfinite.append(key)
        elif not a.any() or not b.any():
            zeros.append(key)
        else:
            cos = a.dot(b) / (a.norm() * b.norm())
            scores[key] = cos.clamp(-1, 1).item()
    grads = {key: cos for key, cos in scores.items() if key not in ("y", "dx")}
    worst = min(grads, key=grads.get) if grads else None
    passed = (not nonfinite and not zeros and scores.get("y", -2) >= args.min_cos
              and scores.get("dx", -2) >= args.min_cos and grads.get(worst, -2) >= args.min_grad_cos)
    return dict(cos_y=scores.get("y"), cos_dx=scores.get("dx"), min_lora_g=grads.get(worst),
                worst_lora_g=worst, finite=not nonfinite, nonfinite=nonfinite, zero=zeros, passed=passed)


def category(event):
    # HIP ctypes kernels have no aten parent. Count their device events once.
    if event.device_type.name in ("CUDA", "HIP"):
        if "k_bw_quant_rw_" in event.name:
            return "k_bw_quant"
        if "k_bw_epilogue_i32_bf16_lora16_v4_lds16" in event.name:
            return "lora_v4_epilogue"
    elif event.device_type.name == "CPU":
        if event.name == "aten::_int_mm":
            return "_int_mm"
        if event.name in ("aten::mm", "aten::bmm") and any(
            RANK in shape[-2:] for shape in event.input_shapes[:2]
        ):
            return "lora_mm"
    return None


class ProfileMismatch(RuntimeError):
    """Timing attribution is unavailable. Still collect the other arms' numeric evidence."""


def check_int_mm(shapes, data, n):
    """Check the seven actual forward operand pairs and six dX pairs per layer."""
    x, _, cond = data
    context = cond[1]
    forward, backward = [], []
    for name, (k, width) in PROJECTIONS.items():
        kv = name == "cross_attn.kv_proj"
        source = context if kv else x
        rows = source.numel() // source.size(-1)
        forward.append(((rows, k), (k, width)))
        if not kv:
            backward.append(((rows, width), (width, k)))
    split = n * len(forward)
    if shapes[:split] != forward * n:
        raise ProfileMismatch(f"Unexpected forward _int_mm operands: {shapes[:len(forward)]}")
    for i in range(n):
        start = split + i * len(backward)
        actual = shapes[start:start + len(backward)]
        if Counter(actual) != Counter(backward):
            raise ProfileMismatch(f"Unexpected block {n - i - 1} dX _int_mm operands: {actual}")


def profile_layers(blocks, network, data, arm):
    """Trace one extra VJP. Cut only the profile graph so each layer's backward is contiguous."""
    x, dy, cond = data
    network.zero_grad(set_to_none=True)
    x.grad = None
    pairs = []
    activity = torch.profiler.ProfilerActivity
    with torch.profiler.profile(activities=[activity.CPU, activity.CUDA], record_shapes=True) as prof:
        for block in blocks:
            leaf = x.detach().requires_grad_()
            x = block(leaf, *cond)
            pairs.append((leaf, x))
        while pairs:
            leaf, out = pairs.pop()
            out.backward(dy)
            dy = leaf.grad
        torch.cuda.synchronize()

    # Each category uses one clock: device launches for HIP, CPU dispatch order
    # with correlated device duration for aten. No host/device clock matching.
    # Frozen context means KV needs both parameter gradients but no dContext.
    counts = {
        "k_bw_quant": (0, 0) if arm == BASE else (7, 6),
        "_int_mm": (0, 0) if arm == BASE else (7, 6),
        "lora_mm": (7, 21) if arm == FUSED else (14, 27),
        "lora_v4_epilogue": (7, 6) if arm == FUSED else (0, 0),
    }
    times = {key: [] for key in counts}
    shapes = []
    for event in sorted(prof.events(), key=lambda e: e.time_range.start):
        key = category(event)
        if key:
            times[key].append(event.device_time_total / 1000)
        if key == "_int_mm":
            shapes.append(tuple(tuple(s) for s in event.input_shapes[:2]))
    n = len(blocks)
    result = []
    for key, (nf, nb) in counts.items():
        values = times[key]
        if len(values) != (nf + nb) * n or any(t <= 0 for t in values):
            raise ProfileMismatch(
                f"{arm} Kineto {key}: expected {(nf + nb) * n} positive device times, "
                f"got {len(values)} events ({sum(t <= 0 for t in values)} empty). "
                "Check HIP tracing, dispatch and fallback before attributing timings."
            )
    if arm != BASE:
        check_int_mm(shapes, data, n)
    for i in range(n):
        layer = {"block": i}
        for key, (nf, nb) in counts.items():
            start = n * nf + (n - 1 - i) * nb
            layer[key] = dict(fwd_ms=sum(times[key][i * nf:(i + 1) * nf]),
                              bwd_ms=sum(times[key][start:start + nb]), fwd_calls=nf, bwd_calls=nb)
        result.append(layer)
    return result


def run_arm(arm, args, device, references, baseline_ms):
    emit(event="arm", arm=arm, switches=configure(arm))
    blocks, network = build(arm, args, device)
    passed, profile_ok = True, True
    for m in args.m:
        b, h, w = CASES[m]
        case = dict(arm=arm, layers=len(blocks), m=m, batch=b, image_tokens=h * w, text_tokens=512)
        emit(event="case", **case)
        data = inputs(m, args, device)
        y = step(blocks, network, data)
        sample = snapshot(y, data[0], network)
        del y
        accuracy = compare(sample, sample if arm == BASE else references[BASE][m], args)
        if arm == FUSED:
            accuracy["vs_unfused_int8"] = compare(sample, references[INT8][m], args)
            passed &= accuracy["vs_unfused_int8"]["passed"]
        else:
            references[arm][m] = sample
        emit(event="accuracy", **case, **accuracy)
        if not accuracy["finite"] or accuracy["zero"]:
            raise RuntimeError(f"Invalid output or gradient at {case}")
        passed &= accuracy["passed"]
        torch.cuda.empty_cache()
        metrics = measure(blocks, network, data, args)
        median = metrics["total"]["median_ms"]
        if arm == BASE:
            baseline_ms[m] = median
        emit(event="timing", **case, **metrics, speedup_vs_bf16=baseline_ms[m] / median)
        if not args.no_profile:
            try:
                rows = profile_layers(blocks, network, data, arm)
            except ProfileMismatch as exc:
                emit(event="profile_failed", **case, reason=str(exc))
                profile_ok = False
            else:
                emit(event="profile", **case, per_layer=rows)
        del data
    return passed, profile_ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, choices=(1, 28), default=1)
    parser.add_argument("--m", type=int, choices=tuple(CASES), nargs="+", default=list(CASES))
    parser.add_argument("--attn-mode", choices=("flash", "torch"), default="flash")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--min-cos", type=float, default=0.99, help="Synthetic y and dx cosine floor")
    parser.add_argument("--min-grad-cos", type=float, default=0.95, help="Per-LoRA-weight cosine floor")
    parser.add_argument("--no-profile", action="store_true", help="Skip Kineto and kernel-count verification")
    args = parser.parse_args()
    if args.warmup < 1 or args.iters < 1 or len(args.m) != len(set(args.m)):
        parser.error("expected positive warmup/iters and unique M values")
    if not (0 <= args.min_cos <= 1 and 0 <= args.min_grad_cos <= 1):
        parser.error("cosine floors must be in [0, 1]")
    # Avoid launching a full host thread pool for every small adapter gradient.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = preflight(args)
    references, baseline_ms = {BASE: {}, INT8: {}}, {}
    passed, profile_ok = True, True
    for arm in (BASE, INT8, FUSED):
        # Release the previous arm's bound forward methods, adapters and HIP buffers.
        gc.collect()
        torch.cuda.empty_cache()
        arm_passed, arm_profile_ok = run_arm(arm, args, device, references, baseline_ms)
        passed &= arm_passed
        profile_ok &= arm_profile_ok
    emit(event="complete", accuracy_passed=passed, kernel_counts_passed=None if args.no_profile else profile_ok)
    return 0 if passed and profile_ok else 1


if __name__ == "__main__":
    sys.exit(main())
