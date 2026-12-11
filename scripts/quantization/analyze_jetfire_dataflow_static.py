#!/usr/bin/env python3
"""Pure-CPU static Roofline, HBM byte, and launch analyzer for Jetfire INT8 dataflow.

Models all five registered dragon-trainer model families using exact layer shapes
inspected from the codebase under gradient-checkpointed frozen-base + LoRA training.
Does NOT import CUDA or touch any GPU device.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class LinearOpSpec:
    """One frozen base linear projection inside a transformer block."""

    name: str
    tokens: int
    in_features: int
    out_features: int
    fanout_group: str
    fed_by_fused_producer: bool


@dataclass(frozen=True)
class FamilyWorkloadSpec:
    """Representative block workload for a registered model family."""

    family: str
    label: str
    num_layers: int
    linears: tuple[LinearOpSpec, ...]


def _scale_bytes_per_elem(block_size: int = 32, scale_bytes: int = 4) -> float:
    return scale_bytes / float(block_size * block_size)


def _ga102_hardware_baseline() -> dict[str, float]:
    """Analytical GA102 (RTX 3090/3080 20GB class) throughput & launch constants.

    Note: ``extra_quant_hbm_gb`` and ``quant_launches`` are exact algebraic counts;
    ``linear_stack_ms`` is a calibrated analytical estimate accounting for Python+Triton
    eager dispatch (~18 us/launch) and BLOCK_K=32 inner FP32 scaling overhead vs cuBLAS BF16.
    """
    return {
        "hbm_bandwidth_gb_s": 912.0,
        "bf16_tflops": 142.0,
        "int8_tops": 284.0,
        "kernel_launch_us": 18.0,
        "m1_gemm_eff": 0.40,
        "m2_gemm_eff": 0.42,
        "m3_gemm_eff": 0.68,
        "bf16_gemm_eff": 0.82,
    }


def build_five_family_workloads() -> tuple[FamilyWorkloadSpec, ...]:
    """Return exact codebase-grounded block linear workloads for all 5 families."""
    return (
        FamilyWorkloadSpec(
            family="anima",
            label="Anima 28L (dim=2048, 4200 tok, bs=1)",
            num_layers=28,
            linears=(
                LinearOpSpec("self_attn.qkv_proj", 4200, 2048, 6144, "sa_norm", True),
                LinearOpSpec("self_attn.output_proj", 4200, 2048, 2048, "sa_out", False),
                LinearOpSpec("cross_attn.q_proj", 4200, 2048, 2048, "ca_norm", True),
                LinearOpSpec("cross_attn.kv_proj", 512, 1024, 4096, "ca_kv", False),
                LinearOpSpec("cross_attn.output_proj", 4200, 2048, 2048, "ca_out", False),
                LinearOpSpec("mlp.layer1", 4200, 2048, 8192, "mlp_norm", True),
                LinearOpSpec("mlp.layer2", 4200, 8192, 2048, "mlp_act", True),
            ),
        ),
        FamilyWorkloadSpec(
            family="krea2_raw",
            label="Krea-2 13B 28L (dim=6144, 4200 tok, bs=1)",
            num_layers=28,
            linears=(
                LinearOpSpec("attn.wq", 4200, 6144, 6144, "pre_norm", True),
                LinearOpSpec("attn.wk", 4200, 6144, 1536, "pre_norm", True),
                LinearOpSpec("attn.wv", 4200, 6144, 1536, "pre_norm", True),
                LinearOpSpec("attn.gate", 4200, 6144, 6144, "pre_norm", True),
                LinearOpSpec("attn.wo", 4200, 6144, 6144, "attn_out", False),
                LinearOpSpec("mlp.gate", 4200, 6144, 16384, "pre_norm_mlp", True),
                LinearOpSpec("mlp.up", 4200, 6144, 16384, "pre_norm_mlp", True),
                LinearOpSpec("mlp.down", 4200, 16384, 6144, "swiglu_act", True),
            ),
        ),
        FamilyWorkloadSpec(
            family="z_image",
            label="Z-Image 30L (dim=3840, 4096 tok, bs=1)",
            num_layers=30,
            linears=(
                LinearOpSpec("attention.to_q", 4096, 3840, 3840, "attn_norm", True),
                LinearOpSpec("attention.to_k", 4096, 3840, 3840, "attn_norm", True),
                LinearOpSpec("attention.to_v", 4096, 3840, 3840, "attn_norm", True),
                LinearOpSpec("attention.to_out.0", 4096, 3840, 3840, "attn_out", False),
                LinearOpSpec("feed_forward.w1", 4096, 3840, 10240, "ffn_norm", True),
                LinearOpSpec("feed_forward.w3", 4096, 3840, 10240, "ffn_norm", True),
                LinearOpSpec("feed_forward.w2", 4096, 10240, 3840, "swiglu_act", True),
            ),
        ),
        FamilyWorkloadSpec(
            family="qwen_image_2_1",
            label="Qwen Image 2.1 32L (dim=4096, 4096 tok, bs=1)",
            num_layers=32,
            linears=(
                LinearOpSpec("attn.to_q", 4096, 4096, 4096, "attn_norm", True),
                LinearOpSpec("attn.to_k", 4096, 4096, 4096, "attn_norm", True),
                LinearOpSpec("attn.to_v", 4096, 4096, 4096, "attn_norm", True),
                LinearOpSpec("attn.to_out.0", 4096, 4096, 4096, "attn_out", False),
                LinearOpSpec("img_mlp.gate_layer", 4096, 4096, 12288, "ffn_norm", True),
                LinearOpSpec("img_mlp.proj", 4096, 4096, 12288, "ffn_norm", True),
                LinearOpSpec("img_mlp.out", 4096, 12288, 4096, "gated_act", True),
            ),
        ),
        FamilyWorkloadSpec(
            family="moss_image_512",
            label="MOSS-Image 42L (512x512, 1024 tok, bs=1)",
            num_layers=42,
            linears=(
                LinearOpSpec("proj.q", 1024, 3072, 3072, "norm1", True),
                LinearOpSpec("proj.k", 1024, 3072, 3072, "norm1", True),
                LinearOpSpec("proj.v", 1024, 3072, 3072, "norm1", True),
                LinearOpSpec("proj.o", 1024, 3072, 3072, "attn_out", False),
                LinearOpSpec("proj.ffn_up_gate", 1024, 3072, 16384, "norm2", True),
                LinearOpSpec("proj.ffn_down", 1024, 8192, 3072, "situ_act", True),
            ),
        ),
        FamilyWorkloadSpec(
            family="moss_image_1024",
            label="MOSS-Image 42L (1024x1024, 4096 tok, bs=1)",
            num_layers=42,
            linears=(
                LinearOpSpec("proj.q", 4096, 3072, 3072, "norm1", True),
                LinearOpSpec("proj.k", 4096, 3072, 3072, "norm1", True),
                LinearOpSpec("proj.v", 4096, 3072, 3072, "norm1", True),
                LinearOpSpec("proj.o", 4096, 3072, 3072, "attn_out", False),
                LinearOpSpec("proj.ffn_up_gate", 4096, 3072, 16384, "norm2", True),
                LinearOpSpec("proj.ffn_down", 4096, 8192, 3072, "situ_act", True),
            ),
        ),
    )


def _group_stats(linears: tuple[LinearOpSpec, ...]) -> dict[str, tuple[int, int, bool]]:
    groups: dict[str, tuple[int, int, bool]] = {}
    for op in linears:
        if op.fanout_group not in groups:
            groups[op.fanout_group] = (op.tokens, op.in_features, op.fed_by_fused_producer)
    return groups


def _estimate_regime_step(spec: FamilyWorkloadSpec, regime: str) -> dict[str, float | int | str]:
    """Estimate one gradient-checkpointed step across all layers in `spec`."""
    hw = _ga102_hardware_baseline()
    scale_overhead = 1.0 + _scale_bytes_per_elem(32, 4)
    groups = _group_stats(spec.linears)

    total_flops = 0.0
    gemm_hbm_bytes = 0.0
    extra_quant_hbm_bytes = 0.0
    extra_quant_launches = 0
    gemm_launches = 0

    for op in spec.linears:
        # Forward + gradient-checkpointing recompute + backward dX => 3 GEMMs.
        flops = 3.0 * (2.0 * op.tokens * op.in_features * op.out_features)
        total_flops += flops
        gemm_launches += 3
        act_in = op.tokens * op.in_features
        act_out = op.tokens * op.out_features
        wt_elems = op.in_features * op.out_features

        if regime == "M0_bf16":
            # 2 fwd passes (read A_bf16, W_bf16, write Y_bf16) + 1 bwd dX (read dY, W, write dX).
            gemm_hbm_bytes += 2.0 * 2.0 * (act_in + wt_elems + act_out)
            gemm_hbm_bytes += 2.0 * (act_out + wt_elems + act_in)
        else:
            # INT8 weights (~1.004 B/elem), quantized activation input + BF16 GEMM output.
            int8_w = wt_elems * (1.0 + _scale_bytes_per_elem(32, 1))
            int8_in = act_in * scale_overhead
            int8_dy = act_out * scale_overhead
            gemm_hbm_bytes += 2.0 * (int8_in + int8_w + 2.0 * act_out)
            gemm_hbm_bytes += int8_dy + int8_w + 2.0 * act_in

        if regime == "M1_linear_dropin":
            # Forward + recompute standalone quantize(X) + backward standalone quantize(dY).
            extra_quant_hbm_bytes += 2.0 * (2.0 * act_in + act_in * scale_overhead)
            extra_quant_hbm_bytes += 2.0 * act_out + act_out * scale_overhead
            extra_quant_launches += 3
        elif regime in {"M2_fused_producer_fanout", "M3_widek_epilogue"}:
            # Backward dY standalone quantize remains in M2; M3 folds half via epilogue/producer.
            bwd_quant_factor = 1.0 if regime == "M2_fused_producer_fanout" else 0.4
            extra_quant_hbm_bytes += bwd_quant_factor * (2.0 * act_out + act_out * scale_overhead)
            extra_quant_launches += 1

    if regime in {"M2_fused_producer_fanout", "M3_widek_epilogue"}:
        # Shared-input fan-out: only non-producer groups need standalone forward quant (once per group).
        for tokens, in_features, fused_prod in groups.values():
            act_in = tokens * in_features
            if not fused_prod:
                extra_quant_hbm_bytes += 2.0 * (2.0 * act_in + act_in * scale_overhead)
                extra_quant_launches += 2
            else:
                # Producer emits INT8+scale alongside fused op: marginal extra HBM write only.
                extra_quant_hbm_bytes += 2.0 * (act_in * scale_overhead)

    layers = spec.num_layers
    total_flops *= layers
    gemm_hbm_bytes *= layers
    extra_quant_hbm_bytes *= layers
    extra_quant_launches *= layers
    gemm_launches *= layers

    if regime == "M0_bf16":
        compute_ms = (total_flops / (hw["bf16_tflops"] * hw["bf16_gemm_eff"] * 1e12)) * 1e3
    else:
        eff_key = {"M1_linear_dropin": "m1_gemm_eff", "M2_fused_producer_fanout": "m2_gemm_eff", "M3_widek_epilogue": "m3_gemm_eff"}[regime]
        compute_ms = (total_flops / (hw["int8_tops"] * hw[eff_key] * 1e12)) * 1e3

    hbm_bw = hw["hbm_bandwidth_gb_s"] * 1e9
    gemm_bw_ms = (gemm_hbm_bytes / hbm_bw) * 1e3
    quant_bw_ms = (extra_quant_hbm_bytes / hbm_bw) * 1e3
    launch_ms = ((gemm_launches + extra_quant_launches) * hw["kernel_launch_us"]) / 1e3
    linear_stack_ms = max(compute_ms, gemm_bw_ms) + quant_bw_ms + launch_ms

    return {
        "regime": regime,
        "gemm_tflops": round(total_flops / 1e12, 3),
        "gemm_hbm_gb": round(gemm_hbm_bytes / 1e9, 3),
        "extra_quant_hbm_gb": round(extra_quant_hbm_bytes / 1e9, 3),
        "quant_launches": extra_quant_launches,
        "total_linear_launches": gemm_launches + extra_quant_launches,
        "linear_stack_ms": round(linear_stack_ms, 2),
        "quant_plus_launch_ms": round(quant_bw_ms + (extra_quant_launches * hw["kernel_launch_us"]) / 1e3, 2),
    }


def analyze_all_families() -> list[dict[str, object]]:
    """Compute cross-regime comparison metrics for every registered family."""
    regimes = ("M0_bf16", "M1_linear_dropin", "M2_fused_producer_fanout", "M3_widek_epilogue")
    rows: list[dict[str, object]] = []
    for spec in build_five_family_workloads():
        by_regime = {reg: _estimate_regime_step(spec, reg) for reg in regimes}
        base_ms = float(by_regime["M0_bf16"]["linear_stack_ms"])
        m1_q_gb = float(by_regime["M1_linear_dropin"]["extra_quant_hbm_gb"])
        m2_q_gb = float(by_regime["M2_fused_producer_fanout"]["extra_quant_hbm_gb"])
        m1_l = int(by_regime["M1_linear_dropin"]["quant_launches"])
        m2_l = int(by_regime["M2_fused_producer_fanout"]["quant_launches"])
        for reg, entry in by_regime.items():
            entry["speedup_vs_m0"] = round(base_ms / float(entry["linear_stack_ms"]), 3)
        rows.append(
            {
                "family": spec.family,
                "label": spec.label,
                "num_layers": spec.num_layers,
                "num_linears_per_layer": len(spec.linears),
                "m2_vs_m1_quant_hbm_reduction_pct": round((1.0 - m2_q_gb / max(m1_q_gb, 1e-9)) * 100.0, 1),
                "m2_vs_m1_quant_launch_reduction_pct": round((1.0 - m2_l / max(m1_l, 1)) * 100.0, 1),
                "regimes": by_regime,
            }
        )
    return rows


def format_markdown(rows: list[dict[str, object]]) -> str:
    """Render concise Markdown summary table for documentation and CLI inspection."""
    lines = [
        "| 模型族与规格 | `M0_bf16` 线性栈 (ms) | `M1` 外挂 量化量/launch/耗时 | `M2` Producer+扇出 量化量/launch/耗时 | `M2` 量化字节降幅 | `M3` 宽K+Epilogue 相对 `M0` 加速 |",
        "| --- | ---: | --- | --- | ---: | ---: |",
    ]
    for row in rows:
        reg = row["regimes"]
        m0, m1, m2, m3 = reg["M0_bf16"], reg["M1_linear_dropin"], reg["M2_fused_producer_fanout"], reg["M3_widek_epilogue"]
        lines.append(
            f"| {row['label']} | {m0['linear_stack_ms']:.1f} | "
            f"{m1['extra_quant_hbm_gb']:.2f} GB / {m1['quant_launches']} / {m1['linear_stack_ms']:.1f} ms | "
            f"{m2['extra_quant_hbm_gb']:.2f} GB / {m2['quant_launches']} / {m2['linear_stack_ms']:.1f} ms | "
            f"-{row['m2_vs_m1_quant_hbm_reduction_pct']:.1f}% (launch -{row['m2_vs_m1_quant_launch_reduction_pct']:.1f}%) | "
            f"{m3['speedup_vs_m0']:.2f}x ({m3['linear_stack_ms']:.1f} ms) |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Static Jetfire INT8 dataflow Roofline analyzer (CPU-only)")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args()
    rows = analyze_all_families()
    if args.format == "json":
        print(json.dumps({"hardware": _ga102_hardware_baseline(), "families": rows}, indent=2, ensure_ascii=False))
    else:
        print(format_markdown(rows))


if __name__ == "__main__":
    main()
