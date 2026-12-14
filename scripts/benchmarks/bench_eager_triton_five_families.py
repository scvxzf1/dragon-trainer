"""GA102 BF16 eager single-block forward + input backward, relative to off.

grad_rel_l2 compares hidden-state gradients. Z-Image also differentiates the
AdaLN condition and reports its separate condition_grad_rel_l2 in JSON.
"""

import argparse
import gc
import json
import math
import os
from copy import deepcopy
from pathlib import Path
from statistics import median

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from library import ops

FAMILIES = ("anima", "krea2_raw", "moss_image", "z_image", "qwen_image_2_1")


def randn(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def make_case(family, tokens):
    if family == "anima":
        from library.anima.models import Block, VideoRopePosition3DEmb
        from networks.attention_dispatch import AttentionParams

        block = Block(2048, 1024, 16, use_adaln_lora=True)
        block.enable_gradient_checkpointing()
        height = next(size for size in range(math.isqrt(tokens), 0, -1) if tokens % size == 0)
        width = tokens // height
        hidden = randn(1, 1, height, width, 2048)
        rope = VideoRopePosition3DEmb(
            head_dim=128, len_h=height, len_w=width, len_t=1, enable_fps_modulation=False,
            h_extrapolation_ratio=4, w_extrapolation_ratio=4,
        ).cuda().generate_embeddings(hidden.shape)
        params = AttentionParams.create_attention_params("torch")
        return block, hidden, (randn(1, 1, 2048), randn(1, 512, 1024), params, rope, randn(1, 1, 6144)), {}

    if family == "krea2_raw":
        from library.models.krea2_raw.dit import PositionalEncoding, SingleStreamBlock

        block = SingleStreamBlock(6144, 48, 4, kvheads=12)
        block.enable_gradient_checkpointing()
        positions = torch.randint(0, 64, (1, 2048, 3), device="cuda").float()
        rope = PositionalEncoding(6144, [32, 48, 48], theta=1e3)(positions)
        return block, randn(1, 2048, 6144), (0.3 * randn(1, 1, 6 * 6144), rope), {}

    if family == "moss_image":
        from library.models.moss_image.math import _Block, _RoPE

        block = _Block(3072, 8192, 24)
        block.gradient_checkpointing = True
        rope = _RoPE(128, 10000).cuda()(30, 32, 64, "cuda").bfloat16()
        return block, randn(2, 1024, 3072), (rope, randn(2, 6, 3072)), {}

    if family == "z_image":
        from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock

        block = ZImageTransformerBlock(0, 3840, 30, 30, 1e-5, qk_norm=True)
        phase = torch.randn(1, 1024, 64, device="cuda")
        rope = torch.polar(torch.ones_like(phase), phase)
        condition = randn(1, 256).requires_grad_()
        return block, randn(1, 1024, 3840), (None, rope, condition), {}

    if family == "qwen_image_2_1":
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Rope, QwenImage21TransformerBlock

        block = QwenImage21TransformerBlock(4096, 32, 128)
        mask = torch.arange(1024, device="cuda") >= 64
        rope = QwenImage21Rope(10000, [16, 56, 56])([(1, 30, 32)], mask, mask.device)
        kwargs = dict(target_token_mask=mask, segments=[(0, 64, True)])
        return block, randn(1, 1024, 4096), (randn(2, 16384), rope), kwargs
    raise ValueError(family)


def install(family, block):
    if family == "krea2_raw":
        from library.models.krea2_raw.eager_fusion import install_krea2_packed_projections

        if ops.pack_fusion_enabled() and install_krea2_packed_projections(block) != 2:
            raise RuntimeError("Expected packed Krea-2 attention and MLP projections")
    elif family == "z_image":
        from library.models.z_image.eager_fusion import install_z_image_eager_fusion

        install_z_image_eager_fusion(block)
    elif family == "qwen_image_2_1":
        from library.models.qwen_image_2_1.eager_fusion import install_qwen_image_2_1_eager_fusion

        model = nn.Module()
        model.transformer_blocks = nn.ModuleList([block])
        install_qwen_image_2_1_eager_fusion(model)


def measure(family, mode, case, upstream, args, capture):
    template, hidden, inputs, kwargs = case
    ops.configure_dit_triton_fusion(mode)
    block = deepcopy(template).cuda()
    install(family, block)
    targets = (hidden, inputs[2]) if family == "z_image" else (hidden,)

    def step():
        if family in ("z_image", "qwen_image_2_1"):
            output = checkpoint(block, hidden, *inputs, use_reentrant=False, **kwargs)
        else:
            output = block(hidden, *inputs)
        return output.detach(), *torch.autograd.grad(output, targets, upstream)

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.iters - 1):
        step()
    values = step()
    end.record()
    end.synchronize()
    elapsed = start.elapsed_time(end) / args.iters
    allocated = torch.cuda.max_memory_allocated() / 2**20
    reserved = torch.cuda.max_memory_reserved() / 2**20
    return elapsed, allocated, reserved, tuple(value.cpu() for value in values) if capture else None


def relative(actual, reference):
    expected = reference.float()
    error = ((actual.float() - expected).norm() / expected.norm()).item()
    if not math.isfinite(error):
        raise ValueError("Non-finite relative L2")
    return error


def benchmark(family, args):
    torch.manual_seed(319)
    case = make_case(family, args.anima_tokens)
    case[0].train().requires_grad_(False).bfloat16()
    hidden = case[1].requires_grad_()
    upstream = torch.randn_like(hidden)
    modes = list(dict.fromkeys(["off", *args.modes]))
    rows = {mode: dict(family=family, mode=mode, samples_ms=[], peak_alloc_mib=0, peak_res_mib=0) for mode in modes}
    for repeat in range(args.repeats):
        offset = repeat % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            gc.collect()
            torch.cuda.empty_cache()
            elapsed, allocated, reserved, values = measure(family, mode, case, upstream, args, repeat == 0)
            row = rows[mode]
            row["samples_ms"].append(elapsed)
            row["peak_alloc_mib"] = max(row["peak_alloc_mib"], allocated)
            row["peak_res_mib"] = max(row["peak_res_mib"], reserved)
            if repeat == 0:
                if mode == "off":
                    reference = values
                metrics = ("fwd_rel_l2", "grad_rel_l2", "condition_grad_rel_l2")
                row.update(zip(metrics, map(relative, values, reference)))
    for row in rows.values():
        row["median_ms"] = median(row["samples_ms"])
        row["speedup"] = rows["off"]["median_ms"] / row["median_ms"]
    return [rows[mode] for mode in args.modes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--modes", default="off,auto,all", help="Comma-separated modes. Always measures off as baseline.")
    parser.add_argument("--anima-tokens", type=int, default=4032)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    args.families = [name.strip() for name in args.families.split(",")]
    args.modes = [name.strip() for name in args.modes.split(",")]
    if set(args.families) - set(FAMILIES) or set(args.modes) - set(ops.DIT_TRITON_FUSION_CHOICES):
        parser.error("Unknown family or fusion mode")
    if args.warmup < 0 or min(args.iters, args.repeats, args.anima_tokens) < 1:
        parser.error("Expected positive counts and nonnegative warmup")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("Native CUDA BF16 required")
    os.environ.pop("DRAGON_DIT_TRITON_FUSION", None)
    os.environ.pop("MOSS_TRITON_FUSION", None)
    results = []
    for family in args.families:
        results.extend(benchmark(family, args))
        gc.collect()
        torch.cuda.empty_cache()

    print("| family | mode | median_ms | speedup | peak_alloc_mib | peak_res_mib | fwd_rel_l2 | grad_rel_l2 |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in results:
        print(("| {family} | {mode} | {median_ms:.3f} | {speedup:.3f}x | {peak_alloc_mib:.1f} | "
               "{peak_res_mib:.1f} | {fwd_rel_l2:.5g} | {grad_rel_l2:.5g} |").format(**row))
    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
