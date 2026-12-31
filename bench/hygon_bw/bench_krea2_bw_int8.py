"""Synthetic Krea-2 SingleStreamBlock + LoRA16 on Hygon BW (gfx936).

Compare BF16, bw_rocblas and bw_rocblas + v4_lds16. Emit JSONL with
output/gradient cosines, event timings and a separate Kineto Core% pass.
No model files, optimizer, checkpointing or dataset. M includes text and padding.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT = 512
# Combined padded sequence -> image patch grid. The 4200-token grid needs 152 extra rows.
GRIDS = {1536: (32, 32), 4352: (60, 64), 4608: (64, 64), 4864: (60, 70)}
CHUNKS = 8
RANK, ALPHA = 16, 8
CORE_GROUPS = ("flash", "_int_mm", "lora_v4_epilogue", "bf16_gemm")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, nargs="+", choices=tuple(GRIDS), default=[4608])
    parser.add_argument("--valid-text", type=int, default=256, help="Valid rows in the 512-row text prefix")
    parser.add_argument("--attn-mode", choices=("flash", "torch"), default="flash")
    parser.add_argument("--cache-wt", type=int, choices=(0, 1), default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=936)
    parser.add_argument("--min-cos", type=float, default=0.99, help="Minimum y and dX cosine")
    parser.add_argument("--min-grad-cos", type=float, default=0.95, help="Minimum per-LoRA gradient cosine")
    parser.add_argument("--no-profile", action="store_true", help="Skip Kineto and kernel verification")
    args = parser.parse_args()
    if args.iters < 1 or args.warmup < 1 or len(args.m) != len(set(args.m)):
        parser.error("expected positive warmup/iters and unique M values")
    if not 1 <= args.valid_text <= TEXT or not (0 <= args.min_cos <= 1 and 0 <= args.min_grad_cos <= 1):
        parser.error("expected valid-text in [1,512] and cosine floors in [0,1]")
    return args


def preflight(args):
    import torch
    from bench.hygon_bw.bench_anima_bw_int8 import emit
    from library.models.krea2_raw.attention_backend import validate_krea2_attention_mode
    from library.quantization import _bw_lora_epilogue_ops as epilogue
    from library.quantization import _jetfire_hip_ops as hip

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Select an idle gfx936 GPU with DTK/ROCm PyTorch")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    if hip._detect_offload_arch(device) != "gfx936" or getattr(props, "warp_size", None) != 64:
        raise RuntimeError(f"Expected gfx936 wave64, got {props}")
    validate_krea2_attention_mode(args.attn_mode, dtype=torch.bfloat16, device=device)
    emit(event="setup", args=vars(args), torch=torch.__version__, hip=torch.version.hip,
         python=sys.version.split()[0], device=str(device), properties=str(props),
         free_gib=torch.cuda.mem_get_info(device)[0] / 2**30, rank=RANK, alpha=ALPHA, mlp_chunks=CHUNKS)
    if hip.ensure_bw_hip_loaded(device) is None:
        raise RuntimeError(f"BW HIP INT8 unavailable: {hip._LOAD_FAILED}")
    for backward in (False, True):
        if hip._bw_lora16_epilogue(device, "v4_lds16", backward=backward) is None:
            raise RuntimeError(f"LoRA16 v4_lds16 would fall back (backward={backward})")
    epilogue.check_bw_lora16_lane_mapping(device)
    return device


def build(arm, args, device):
    import torch
    from torch import nn
    from bench.hygon_bw.bench_anima_bw_int8 import BASE, FUSED, emit
    from library.models.krea2_raw.dit import SingleMMDiTConfig, SingleStreamBlock
    from library.models.krea2_raw.lora_targets import KREA2_LORA_INJECTION_POINTS
    from library.quantization.jetfire_wiring import apply_jetfire_to_training_model
    from networks.lora_modules.lora import LoRAModule

    torch.manual_seed(args.seed)
    cfg = SingleMMDiTConfig.krea2_raw()
    unet, network = nn.Module(), nn.Module()
    network.unet_loras = nn.ModuleList()
    with torch.device(device):
        block = SingleStreamBlock(cfg.features, cfg.heads, cfg.multiplier, cfg.bias, cfg.kvheads)
        unet.blocks = nn.ModuleList([block.requires_grad_(False).bfloat16()])
        block.attn.attn_mode = args.attn_mode
        # The attention submodule defaults to an independent QKV checkpoint.
        block.attn.gradient_checkpointing = False
        for path in KREA2_LORA_INJECTION_POINTS:
            name = path.replace("blocks.N.", "blocks.0.")
            layer = unet.get_submodule(name)
            adapter = LoRAModule("lora_unet_" + name.replace(".", "_"), layer, lora_dim=RANK, alpha=ALPHA)
            nn.init.normal_(adapter.lora_up.weight, std=0.01)  # Exercise dA on the first backward.
            adapter.apply_to()
            network.unet_loras.append(adapter)
    unet.train()
    network.train()
    if arm != BASE:
        summary = apply_jetfire_to_training_model(
            unet, network, scope="main_blocks", mode="bidirectional_int8", pack_device=device,
            fused_nonlinear=False, stochastic_rounding=False,
        )
        emit(event="packing", arm=arm, **asdict(summary))
        if summary.mode != "bw_rocblas_rowwise" or summary.lora_patched != 7 or summary.module_replaced:
            raise RuntimeError(f"Unexpected BW projection coverage: {summary}")
        for adapter in network.unet_loras:
            layer = adapter.org_module_ref[0]
            if (getattr(layer, "_bw_i8_backend", None) != "rocblas"
                    or (layer.forward != adapter.forward) != (arm == FUSED)):
                raise RuntimeError(f"Unexpected LoRA binding: {adapter.lora_name}")
    return unet.blocks, network


def inputs(m, args, device):
    import torch
    from torch.nn import functional as F
    from library.models.krea2_raw.dit import PositionalEncoding, SingleMMDiTConfig, _mask
    from library.models.krea2_raw.family import _cached_krea2_pos_and_imgmask

    cfg = SingleMMDiTConfig.krea2_raw()
    torch.manual_seed(args.seed + m)
    h, w = GRIDS[m]
    pad = m - TEXT - h * w
    pos, image_mask = _cached_krea2_pos_and_imgmask(1, h, w, TEXT, device)
    text_mask = torch.arange(TEXT, device=device)[None, :] < args.valid_text
    valid = F.pad(torch.cat((text_mask, image_mask), dim=1), (0, pad), value=False)
    # SingleStreamDiT.__init__ splits D=128 into [32,48,48].
    rope = PositionalEncoding(cfg.features, [32, 48, 48], theta=cfg.theta)
    freqs = rope(F.pad(pos, (0, 0, 0, pad)))
    x = torch.randn(1, m, cfg.features, device=device, dtype=torch.bfloat16)
    x[:, TEXT + h * w:] = 0
    dy = torch.randn_like(x)
    dy[:, :TEXT] = 0
    dy[:, TEXT + h * w:] = 0
    vec = torch.randn(1, 1, 6 * cfg.features, device=device, dtype=x.dtype) * 0.25
    return x.requires_grad_(), dy, (vec, freqs, _mask(valid, args.attn_mode))


def kernel_group(name, owner):
    """Use the linked ATen op to distinguish INT8 from BF16 Tensile kernels."""
    lower = name.lower()
    if "k_bw_epilogue_i32_bf16_lora16_v4_lds16" in lower:
        return "lora_v4_epilogue"
    if "k_bw_quant_rw_" in lower:
        return "k_bw_quant"
    if "flash" in lower or "fmha" in lower:
        return "flash"
    if "memcpy" in lower or "memset" in lower:
        return "other"
    if owner == "aten::_int_mm":
        return "_int_mm"
    if owner in ("aten::mm", "aten::addmm"):
        return "bf16_gemm"
    if owner == "aten::bmm":
        # The diagnostic SDPA math path can launch FP32 batched GEMMs.
        return "bmm"
    if any(token in lower for token in ("gemm", "cijk_", "tensile", "rocblas")):
        return "unattributed_gemm"
    return "other"


def core_percent(times):
    """Wave 2 four-group share of the summed device durations for one VJP."""
    total = sum(times.values())
    if not total or times.get("unattributed_gemm", 0):
        return None
    return 100 * sum(times.get(key, 0) for key in CORE_GROUPS) / total


def profile(blocks, network, data, arm, args):
    import torch
    from bench.hygon_bw.bench_anima_bw_int8 import BASE, FUSED, step

    activity = torch.profiler.ProfilerActivity
    with torch.profiler.profile(activities=[activity.CPU, activity.CUDA]) as prof:
        step(blocks, network, data)
        torch.cuda.synchronize()

    # Count each Kineto device event once. CPU records supply names and IDs only.
    cpu = {e.id: e.name for e in prof.events() if e.device_type.name == "CPU"}
    times, calls, names, aten = Counter(), Counter(), Counter(), Counter()
    flash_kernels = Counter()
    linked_mm = set()
    for op in cpu.values():
        if op in ("aten::_int_mm", "aten::mm", "aten::addmm") or "scaled_dot_product" in op:
            aten[op] += 1
    for event in prof.profiler.kineto_results.events():
        if event.device_type().name not in ("CUDA", "HIP"):
            continue
        name = event.name()
        owner_id = event.linked_correlation_id()
        key = kernel_group(name, cpu.get(owner_id))
        ms = (event.end_ns() - event.start_ns()) / 1e6
        calls[key] += 1
        times[key] += ms
        names[name] += ms
        if key == "flash":
            flash_kernels[name] += ms
        if key in ("_int_mm", "bf16_gemm") and ms > 0:
            linked_mm.add(owner_id)
    expected = 2 * (4 + 3 * CHUNKS)  # wq/wk/wv/wo + chunked gate/up/down, forward and dX.
    errors = []
    if times["bf16_gemm"] <= 0 or (args.attn_mode == "flash" and times["flash"] <= 0):
        errors.append("Missing GEMM or Flash device times. Inspect DTK kernel names and fallback.")
    mm_count = sum(aten[op] for op in ("aten::_int_mm", "aten::mm", "aten::addmm"))
    if calls["unattributed_gemm"] or len(linked_mm) != mm_count:
        errors.append(f"Incomplete Kineto GEMM attribution: {len(linked_mm)}/{mm_count} linked calls")
    int8_calls = 0 if arm == BASE else expected
    if aten["aten::_int_mm"] != int8_calls:
        errors.append(f"Expected {int8_calls} _int_mm calls")
    for key, count in (("k_bw_quant", int8_calls), ("lora_v4_epilogue", expected if arm == FUSED else 0)):
        if calls[key] != count or (count and times[key] <= 0):
            errors.append(f"Expected {count} timed {key} calls")
    return dict(core_pct=None if errors else core_percent(times), device_ms=sum(times.values()), groups_ms=times,
                calls=calls, aten=aten, flash_kernels_ms=flash_kernels, top_kernels_ms=names.most_common(15),
                errors=errors)


def run_arm(arm, args, device, references, baseline_ms):
    import torch
    from bench.hygon_bw import bench_anima_bw_int8 as shared

    switches = shared.configure(arm)
    switches.update(DRAGON_BW_INT8_SKIP="attn.gate", DRAGON_BW_INT8_CACHE_WT=str(args.cache_wt))
    os.environ.update(switches)
    shared.emit(event="arm", arm=arm, switches=switches)
    blocks, network = build(arm, args, device)
    passed = profile_ok = True
    for m in args.m:
        h, w = GRIDS[m]
        case = dict(arm=arm, layers=1, m=m, batch=1, image_tokens=h * w, text_tokens=TEXT,
                    valid_text=args.valid_text, padding=m - TEXT - h * w)
        data = inputs(m, args, device)
        y = shared.step(blocks, network, data)
        sample = shared.snapshot(y, data[0], network)
        del y
        ref = sample if arm == shared.BASE else references[shared.BASE][m]
        accuracy = shared.compare(sample, ref, args)
        if arm == shared.FUSED:
            extra = shared.compare(sample, references[shared.INT8][m], args)
            accuracy["vs_unfused_int8"] = extra
            passed &= extra["passed"]
        else:
            references[arm][m] = sample
        shared.emit(event="accuracy", **case, **accuracy)
        if not accuracy["finite"] or accuracy["zero"]:
            raise RuntimeError(f"Invalid output or gradient at {case}")
        passed &= accuracy["passed"]
        torch.cuda.empty_cache()
        metrics = shared.measure(blocks, network, data, args)
        median = metrics["total"]["median_ms"]
        if arm == shared.BASE:
            baseline_ms[m] = median
        shared.emit(event="timing", **case, **metrics, speedup_vs_bf16=baseline_ms[m] / median)
        if not args.no_profile:
            stats = profile(blocks, network, data, arm, args)
            shared.emit(event="profile_failed" if stats["errors"] else "profile", **case, **stats)
            profile_ok &= not stats["errors"]
        del data
    return passed, profile_ok


def main():
    args = parse_args()  # Keep --help usable without torch, Triton or DTK.
    sys.path.insert(0, str(ROOT))
    os.environ.update(KREA2_PP_SIMPLIFY="0", KREA2_PP_MLP_CHUNKS=str(CHUNKS),
                      DRAGON_DIT_TRITON_FUSION="off", DRAGON_HIP_FA2_CUSTOMOP="1")
    import torch
    from bench.hygon_bw.bench_anima_bw_int8 import BASE, INT8, FUSED, emit

    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = preflight(args)
    references, baseline_ms = {BASE: {}, INT8: {}}, {}
    passed = profile_ok = True
    for arm in (BASE, INT8, FUSED):
        gc.collect()
        torch.cuda.empty_cache()
        ok, traced = run_arm(arm, args, device, references, baseline_ms)
        passed &= ok
        profile_ok &= traced
    emit(event="complete", accuracy_passed=passed, kernel_counts_passed=None if args.no_profile else profile_ok)
    return 0 if passed and profile_ok else 1


if __name__ == "__main__":
    sys.exit(main())
