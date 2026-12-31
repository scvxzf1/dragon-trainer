"""Synthetic Z-Image main block, BF16 vs bw_rocblas + LoRA16 on one gfx936.

Emit JSONL for a forward/backward pair with fixed inputs and no optimizer or
checkpointing. Kineto runs separately. Core% counts GEMM and FlashAttention
device time as a fraction of all traced device time, not device utilization.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE, INT8 = "bf16", "bw_rocblas"
RANK = 16


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=4352, help="Combined image and text tokens per sample")
    parser.add_argument("--masked", action="store_true", help="Mask the last 16 keys of sample 0 (batch >= 2)")
    parser.add_argument("--attn-mode", choices=("flash", "torch"), default="flash")
    parser.add_argument("--fusion", action="store_true", help="Use norm,act,rope in both arms")
    parser.add_argument("--cache-wt", type=int, choices=(0, 1), default=0)
    parser.add_argument("--seed", type=int, default=936)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--min-cos", type=float, default=0.99, help="Output and input gradient cosine floor")
    parser.add_argument("--min-grad-cos", type=float, default=0.95, help="Per-LoRA-weight cosine floor")
    parser.add_argument("--no-profile", action="store_true", help="Skip Kineto and kernel coverage checks")
    args = parser.parse_args()
    if min(args.batch, args.warmup, args.iters) < 1 or args.tokens < 17:
        parser.error("expected positive batch/warmup/iters and at least 17 tokens")
    if args.masked and args.batch < 2:
        parser.error("--masked requires --batch >= 2")
    if not (0 <= args.min_cos <= 1 and 0 <= args.min_grad_cos <= 1):
        parser.error("cosine floors must be in [0, 1]")
    return args


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def prepare(args):
    import torch

    if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one idle gfx936 GPU with DTK/ROCm PyTorch")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    if getattr(props, "gcnArchName", "").partition(":")[0] != "gfx936" or props.warp_size != 64:
        raise RuntimeError(f"Expected gfx936 wave64, got {props}")
    os.environ.update(
        DRAGON_DIT_TRITON_FUSION="norm,act,rope" if args.fusion else "off",
        DRAGON_DIT_TRITON_HIP_WAVE64=str(int(args.fusion)),
        DRAGON_HIP_WARP_TUNE=str(int(args.fusion)),
        DRAGON_BW_INT8_BACKEND="off", DRAGON_BW_INT8_FUSE_LORA="0",
        DRAGON_BW_HIP_FUSE_ROPE="0", DRAGON_BW_HIP_FUSE_NORM_QUANT="0",
        DRAGON_BW_HIP_SHARE_QKV_QUANT="0", DRAGON_BW_HIP_FUSE_RESIDUAL="0",
        DRAGON_JETFIRE_K128_BLOCKS="", DRAGON_BW_INT8_SKIP="",
    )
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    emit("setup", args=vars(args), torch=torch.__version__, hip=torch.version.hip,
         properties=str(props), free_gib=torch.cuda.mem_get_info(device)[0] / 2**30, rank=RANK)
    return device


def build(args, device):
    import torch
    from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock
    from torch import nn

    from library.models.z_image.attention_backend import prepare_z_image_attention
    from library.models.z_image.lora_targets import Z_IMAGE_LORA_INJECTION_POINTS
    from networks.lora_modules.lora import LoRAModule

    cfg = json.loads((ROOT / "library/models/z_image/configs/transformer/config.json").read_text())
    dim, heads = cfg["dim"], cfg["n_heads"]
    with torch.device(device):
        block = ZImageTransformerBlock(0, dim, heads, cfg["n_kv_heads"], cfg["norm_eps"],
                                       qk_norm=cfg["qk_norm"], modulation=True)
        block.requires_grad_(False).to(torch.bfloat16)
        model, network = nn.Module(), nn.Module()
        model.layers = nn.ModuleList([block])
        network.unet_loras = nn.ModuleList()
        prepare_z_image_attention(model, args.attn_mode, dtype=torch.bfloat16)
        for path in Z_IMAGE_LORA_INJECTION_POINTS:
            name = path.replace("layers.N.", "layers.0.")
            layer = model.get_submodule(name)
            k = 10240 if name.endswith(".w2") else 3840
            n = 10240 if name.endswith((".w1", ".w3")) else 3840
            if layer.weight.shape != (n, k) or layer.bias is not None:
                raise RuntimeError(f"Unexpected projection {name}: {layer}")
            adapter = LoRAModule("lora_unet_" + name.replace(".", "_"), layer, lora_dim=RANK, alpha=RANK)
            # A zero up matrix would hide errors in the first down gradient.
            nn.init.normal_(adapter.lora_up.weight, std=0.01)
            adapter.apply_to()
            network.unet_loras.append(adapter)
        x = torch.randn(args.batch, args.tokens, dim, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)
        phase = torch.randn(args.batch, args.tokens, dim // heads // 2)
        freqs_cis = torch.polar(torch.ones_like(phase), phase)
        condition = torch.randn(args.batch, 256, dtype=x.dtype)
        mask = None
        if args.masked:
            mask = torch.ones(args.batch, args.tokens, dtype=torch.bool)
            mask[0, -16:] = False
    return model.train(), network.train(), (x, dy, mask, freqs_cis, condition)


def pack(model, network, device, args):
    from library.quantization import _bw_lora_epilogue_ops as epilogue
    from library.quantization import _jetfire_hip_ops as hip
    from library.quantization.jetfire_wiring import apply_jetfire_to_training_model

    os.environ.update(
        DRAGON_BW_INT8_BACKEND="rocblas", DRAGON_BW_INT8_CACHE_WT=str(args.cache_wt),
        DRAGON_BW_INT8_FUSE_LORA="1", DRAGON_BW_INT8_FUSE_LORA_BWD="1",
        DRAGON_BW_HIP_LORA_FWD_VARIANT="v4_lds16", DRAGON_BW_HIP_LORA_BWD_VARIANT="v4_lds16",
    )
    for backward in (False, True):
        if hip._bw_lora16_epilogue(device, "v4_lds16", backward=backward) is None:
            raise RuntimeError(f"Missing BW LoRA16 v4_lds16 epilogue (backward={backward})")
    epilogue.check_bw_lora16_lane_mapping(device)
    summary = apply_jetfire_to_training_model(
        model, network, mode="bidirectional_int8", scope="main_blocks",
        pack_device=device, fused_nonlinear=False,
    )
    emit("packing", **asdict(summary))
    if (summary.mode != "bw_rocblas_rowwise" or summary.lora_patched != 7 or summary.module_replaced
            or summary.packed_bytes != 177_105_920 + args.cache_wt * 176_947_200):
        raise RuntimeError(f"Unexpected Z-Image INT8 coverage: {summary}")
    for adapter in network.unet_loras:
        layer = adapter.org_module_ref[0]
        if layer.forward == adapter.forward or getattr(layer, "_bw_i8_backend", None) != "rocblas":
            raise RuntimeError(f"LoRA16 fusion missing on {adapter.lora_name}")


def step(block, network, data, events=None):
    x, dy, mask, freqs_cis, condition = data
    network.zero_grad(set_to_none=True)
    x.grad = None
    if events:
        events[0].record()
    y = block(x, mask, freqs_cis, condition)
    if events:
        events[1].record()
    y.backward(dy)
    if events:
        events[2].record()
    return y.detach()


def snapshot(block, network, data):
    import torch

    tensors = {"y": step(block, network, data), "dx": data[0].grad}
    for adapter in network.unet_loras:
        for name, param in adapter.named_parameters():
            tensors[f"{adapter.lora_name}.{name}"] = param.grad
    if len(tensors) != 16:
        raise RuntimeError("Expected y, dx and 14 LoRA gradients")
    result = {}
    for key, tensor in tensors.items():
        if tensor is None:
            raise RuntimeError(f"Missing gradient: {key}")
        value = tensor.detach().flatten().cpu().float()
        if not torch.isfinite(value).all() or not value.any():
            raise FloatingPointError(f"Invalid or zero tensor: {key}")
        result[key] = value
    return result


def compare(reference, actual, args):
    if reference.keys() != actual.keys():
        raise RuntimeError("Gradient sets differ")
    scores = {}
    for name, value in actual.items():
        ref = reference[name]
        cos = (ref.dot(value) / (ref.norm() * value.norm())).clamp(-1, 1).item()
        scores[name] = dict(cos=cos, relative_l2=((value - ref).norm() / ref.norm()).item())
    passed = all(s["cos"] >= (args.min_cos if k in ("y", "dx") else args.min_grad_cos)
                 for k, s in scores.items())
    emit("accuracy", arm=INT8, reference=BASE, scores=scores, passed=passed)
    return passed


def measure(block, network, data, args, arm):
    import torch

    torch.cuda.empty_cache()
    for _ in range(args.warmup):
        step(block, network, data)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(args.iters)]
    for events in samples:
        step(block, network, data, events)
    torch.cuda.synchronize()
    timings = {}
    for name, i, j in (("fwd", 0, 1), ("bwd", 1, 2), ("total", 0, 2)):
        ms = [events[i].elapsed_time(events[j]) for events in samples]
        timings[name] = dict(median_ms=statistics.median(ms), stdev_ms=statistics.pstdev(ms), samples_ms=ms)
    emit("timing", arm=arm, **timings, peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
         peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)


def category(name):
    lower = name.lower()
    if "k_bw_epilogue_i32_bf16_lora16_v4_lds16" in lower:
        return "v4_lds16"
    if "k_bw_quant_rw_" in lower:
        return "quant"
    if "flash" in lower or "fmha" in lower:
        return "flash"
    if "_BW_" in name or "Cijk_" in name or "gemm" in lower or "tensile" in lower:
        return "gemm"
    return "other"


def profile(block, network, data, arm, args):
    import torch

    activity = torch.profiler.ProfilerActivity
    with torch.profiler.profile(activities=[activity.CPU, activity.CUDA]) as prof:
        step(block, network, data)
        torch.cuda.synchronize()
    # Only raw device events enter the time denominator. CPU dispatches are counts only.
    ms, calls, other = Counter(), Counter(), Counter()
    for event in prof.events():
        if event.device_type.name == "CPU" and event.name == "aten::_int_mm":
            calls["_int_mm"] += 1
        if event.device_type.name not in ("CUDA", "HIP"):
            continue
        key = category(event.name)
        elapsed = event.device_time_total / 1000
        ms[key] += elapsed
        calls[key] += 1
        if key == "other":
            other[event.name] += elapsed
    expected = 14 if arm == INT8 else 0
    valid = (ms["gemm"] > 0 and (args.attn_mode != "flash" or ms["flash"] > 0)
             and calls["_int_mm"] == calls["v4_lds16"] == calls["quant"] == expected)
    total = sum(ms.values())
    core = 100 * (ms["gemm"] + ms["flash"]) / total if valid else None
    emit("profile", arm=arm, calls=calls, device_ms=ms, total_ms=total, top_other=other.most_common(5),
         passed=valid, **{"Core%": core})
    return valid


def main():
    args = parse_args()
    sys.path.insert(0, str(ROOT))
    device = prepare(args)
    model, network, data = build(args, device)
    block = model.layers[0]
    reference = snapshot(block, network, data)
    measure(block, network, data, args, BASE)
    ok = args.no_profile or profile(block, network, data, BASE, args)
    # Pack the very same frozen weights only after collecting the BF16 reference.
    pack(model, network, device, args)
    passed = compare(reference, snapshot(block, network, data), args)
    measure(block, network, data, args, INT8)
    if not args.no_profile:
        ok &= profile(block, network, data, INT8, args)
    emit("complete", accuracy_passed=passed, profile_passed=None if args.no_profile else ok)
    return 0 if passed and ok else 1


if __name__ == "__main__":
    sys.exit(main())
