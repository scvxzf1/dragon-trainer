"""CLI entrypoint for five-family VRAM budget planning (`python tasks.py plan-vram`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from library.training.vram_planner import detect_local_gpu_budget, plan_vram_profiles


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recommend legality-filtered training profiles for a GPU VRAM budget."
    )
    parser.add_argument("--model_family", default="anima", help="Registered model family (anima, krea2_raw, z_image, qwen_image_2_1, moss_image)")
    parser.add_argument("--vram_gb", type=float, default=None, help="Total GPU VRAM in GiB (auto-detects local CUDA GPU 0 if omitted)")
    parser.add_argument("--sm", default=None, help="GPU compute capability, e.g. 8.6 or 7.0 (auto-detects when a local CUDA device is available)")
    parser.add_argument("--resolution", type=int, default=1024, help="Target training bucket resolution (default 1024)")
    parser.add_argument("--batch_size", type=int, default=1, help="Micro-batch size (default 1)")
    parser.add_argument("--lora_rank", type=int, default=16, help="LoRA rank/network_dim (default 16)")
    parser.add_argument("--task", default=None, help="Optional family task (e.g. t2i or edit for qwen_image_2_1)")
    parser.add_argument("--num_blocks", type=int, default=None, help="Optional structural block count override (e.g. 40 for Anima large)")
    parser.add_argument("--top_k", type=int, default=3, help="Number of top recommendations to return")
    parser.add_argument("--include_prequantized", action=argparse.BooleanOptionalAction, default=True, help="Include Mixed-NF4 and QTIP 1MAD prequantized candidates")
    parser.add_argument("--include_experimental", action="store_true", help="Include experimental variants (e.g. QTIP 2-bit, Krea-2 sm<80 nf4_dir1)")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    return parser


def _format_table(plan: dict) -> str:
    hw = plan["hardware"]
    wl = plan["workload"]
    lines = [
        f"Family: {plan['display_name']} ({plan['model_family']}) | blocks={plan['num_blocks']} | max_swap={plan['max_swappable_blocks']}",
        f"Hardware: {hw['vram_gib']} GiB (usable {hw['usable_vram_gib']} GiB), sm={hw['sm'][0]}.{hw['sm'][1]}, bf16={'yes' if hw['supports_bf16'] else 'no'}",
        f"Workload: {wl['resolution']}px, bs={wl['batch_size']}, rank={wl['lora_rank']}" + (f", task={wl['task']}" if wl["task"] else ""),
        "",
    ]
    for idx, rec in enumerate(plan["recommendations"], start=1):
        patch = rec["config_patch"]
        fit = "OK" if rec["fits_vram"] else "OVER_BUDGET"
        lines.append(
            f"[{idx}] {rec['label']} ({rec['tier']}) — {fit} | peak~{rec['estimated_peak_vram_gib']} GiB | "
            f"speed~{rec['estimated_relative_speed']:.2f}x | swap={patch['blocks_to_swap']} | "
            f"base_compute={patch['base_compute']} | mp={patch['mixed_precision']} | attn={patch['attn_mode']}"
        )
    if not plan["recommendations"]:
        lines.append("(no legal candidates passed compatibility checks)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    vram_gib = args.vram_gb
    sm = args.sm
    if vram_gib is None or sm is None:
        detected = detect_local_gpu_budget()
        if vram_gib is None:
            if detected is None:
                parser.error("--vram_gb is required when no local CUDA device is available")
            vram_gib = detected["vram_gib"]
        if sm is None:
            if detected is None:
                parser.error("--sm is required when local CUDA capability detection is unavailable")
            sm = detected["sm"]

    plan = plan_vram_profiles(
        model_family=args.model_family,
        vram_gib=vram_gib,
        sm=sm,
        resolution=args.resolution,
        batch_size=args.batch_size,
        lora_rank=args.lora_rank,
        task=args.task,
        num_blocks=args.num_blocks,
        include_prequantized=args.include_prequantized,
        include_experimental=args.include_experimental,
        top_k=args.top_k,
    )
    if args.json:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    else:
        print(_format_table(plan))
    return 0


if __name__ == "__main__":
    sys.exit(main())
