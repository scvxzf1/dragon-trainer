"""Tesla T10 FP16 SDPA, training block and isolated nonlinear producer ablations.

Use --dry-run for the CPU-only plan. For hardware, expose one idle T10 and
pass its full --expected-uuid. --json [FILE] includes raw CUDA event samples.
Block timings include rank-32 LoRA and optional recomputation. s/step is a
linear extrapolation excluding the optimizer, transfers and non-block work.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import statistics
import subprocess
import sys
from collections.abc import Callable
from contextlib import contextmanager, nullcontext, redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass(frozen=True)
class Model:
    family: str
    tokens: int
    heads: int
    depth: int
    head_dim: int = 128
    ffn: int = 8192
    rank: int = 32

    @property
    def width(self):
        return self.heads * self.head_dim


MODELS = (Model("MOSS", 4608, 24, 42), Model("Anima", 4200, 16, 28))
SEED = 1010
TEXT_TOKENS = 512
CONTEXT_DIM = 1024


@dataclass(frozen=True)
class Arm:
    name: str
    attn: str
    int8: bool = False
    sr: bool = False
    producer: str = "off"


ATTENTION = (Arm("MATH", "math"), Arm("AUTO(torch)", "torch"), Arm("MEM_EFFICIENT", "mem_efficient"))
BLOCKS = (
    Arm("A", "mem_efficient"),
    Arm("B", "mem_efficient", int8=True),
    Arm("C", "mem_efficient", int8=True, sr=True),
    Arm("D", "mem_efficient", int8=True, sr=True, producer="triton_fp16"),
    Arm("E", "mem_efficient", int8=True, sr=True, producer="aten_fp32"),
    Arm("F", "math", int8=True),
)
# The isolated producers quantize forward activations. SR belongs to GEMM dY only.
PRODUCERS = (Arm("ATen", "off", producer="aten_fp32"), Arm("Triton", "off", producer="triton_fp16"))
BLOCK_PAIRS = (("B", "A"), ("C", "B"), ("D", "C"), ("E", "C"), ("D", "E"), ("F", "B"))


def cases(mode):
    for model in MODELS:
        if mode in ("all", "attn"):
            yield model, "attn", ATTENTION
        if mode in ("all", "block"):
            yield model, "block", BLOCKS
        if mode in ("all", "fused"):
            yield model, "norm_mod", PRODUCERS
            yield model, "situ_glu" if model.family == "MOSS" else "gelu", PRODUCERS


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mode", choices=("all", "block", "attn", "fused"), default="all")
    parser.add_argument("--expected-uuid", help="full GPU UUID, required on hardware")
    parser.add_argument("--allow-process-pid", type=int, action="append", default=[],
                        help="repeat for each known idle resident PID (exploration only)")
    parser.add_argument("--min-free-mib", type=int, default=8192)
    parser.add_argument("--json", type=Path, nargs="?", const=Path("-"), help="stdout or a new file")
    parser.add_argument("--checkpoint", "--gradient-checkpointing",
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args(argv)
    if min(args.warmup, args.iters, args.min_free_mib) < 1:
        parser.error("warmup, iters and min-free-mib must be positive")
    if any(pid <= 0 or pid == os.getpid() for pid in args.allow_process_pid):
        parser.error("invalid --allow-process-pid")
    if args.json and args.json != Path("-") and (args.json.exists() or not args.json.parent.is_dir()):
        parser.error("--json requires a new path in an existing directory")
    if args.expected_uuid:
        from bench.jetfire_sm75_t10_accept import valid_uuid

        if not valid_uuid(args.expected_uuid):
            parser.error("invalid --expected-uuid")
    if not args.dry_run:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not args.expected_uuid or not (visible.isdecimal() or visible == args.expected_uuid):
            parser.error("pin --expected-uuid and expose only its UUID or device index")
    return args


def preflight(args, report):
    from bench import jetfire_sm75_t10_accept as shared
    from bench.jetfire_sm86_magic_bias import check_idle

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    uuid = args.expected_uuid
    info = shared.smi(uuid, ("index", "uuid", "pci.bus_id", "name", "compute_cap", "driver_version", "memory.total"))
    if info["uuid"].lower() != uuid.lower() or os.environ["CUDA_VISIBLE_DEVICES"] not in (uuid, info["index"]):
        raise RuntimeError(f"GPU selection mismatch: {info}")
    if info["compute_cap"] != "7.5" or "T10" not in info["name"].split():
        raise RuntimeError(f"expected a Tesla T10 (SM75): {info}")
    info["idle"] = check_idle(args, report)
    actual, bus = shared.driver_identity(ctypes.CDLL("libcuda.so.1"))
    if actual.lower() != uuid.lower() or shared.pci_id(bus) != shared.pci_id(info["pci.bus_id"]):
        raise RuntimeError(f"CUDA driver identity mismatch: {actual}, {bus}")

    import torch

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (7, 5):
        raise RuntimeError("expected exactly one visible SM75 device")
    torch.cuda.set_device(0)
    info.update(torch=torch.__version__, cuda=torch.version.cuda,
                sm_count=torch.cuda.get_device_properties(0).multi_processor_count)
    return info


@dataclass
class Workload:
    forward: Callable[[], Tensor]
    leaves: tuple[Tensor, ...]
    grad: Tensor
    wiring: dict | None = None


def attention_work(model, arm, device):
    import torch

    from networks.attention_dispatch import AttentionParams, dispatch_attention

    shape = (1, model.heads, model.tokens, model.head_dim)
    qkv = tuple(torch.randn(shape, device=device, dtype=torch.float16, requires_grad=True) for _ in range(3))
    # Feed BLHD views to the dispatcher so SDPA receives contiguous BHLD.
    params = AttentionParams(attn_mode="mem_efficient" if arm.attn == "mem_efficient" else "torch")

    def forward():
        return dispatch_attention(*(x.transpose(1, 2) for x in qkv), attn_params=params)

    grad = torch.randn(1, model.tokens, model.width, device=device, dtype=torch.float16)
    return Workload(forward, qkv, grad)


def wire_block(block, model, arm, device):
    import torch
    from torch import nn

    from library.quantization.frozen_linear_wiring import is_in_quant_scope
    from networks.lora_modules.lora import LoRAModule

    block.requires_grad_(False).to(device=device, dtype=torch.float16).train()
    stack = nn.Module()
    stack.blocks = nn.ModuleList([block])
    network = nn.Module()
    network.unet_loras = nn.ModuleList()
    for name, layer in stack.named_modules():
        if type(layer) is nn.Linear and is_in_quant_scope(name, "main_blocks"):
            adapter = LoRAModule(name, layer, lora_dim=model.rank, alpha=model.rank)
            adapter.apply_to()
            nn.init.normal_(adapter.lora_up.weight, std=1e-3)
            network.unet_loras.append(adapter)
    network.to(device=device, dtype=torch.float32).train()
    count = len(network.unet_loras)
    if count != (6 if model.family == "MOSS" else 7):
        raise RuntimeError(f"unexpected {model.family} LoRA projection count: {count}")
    wiring = {"projections": count}
    if arm.int8:
        from library.quantization.jetfire_wiring import apply_jetfire_to_training_model

        fused = arm.producer != "off"
        summary = apply_jetfire_to_training_model(
            stack, network, scope="main_blocks", mode="bidirectional_int8",
            stochastic_rounding=arm.sr, fused_nonlinear=fused,
        )
        expected = (3 if model.family == "MOSS" else 4) if fused else 0
        if summary.lora_patched != count or summary.module_replaced or summary.fused_nonlinear_producers != expected:
            raise RuntimeError(f"incomplete Jetfire wiring: {summary}")
        wiring.update(asdict(summary))
    return tuple(network.parameters()), wiring


def block_work(model, arm, device, checkpoint):
    import torch

    moss = model.family == "MOSS"
    if moss:
        from library.models.moss_image.math import _Block, _rope_tables

        block = _Block(model.width, model.ffn, model.heads)
        block.attn_mode = "torch" if arm.attn == "math" else arm.attn
    else:
        from library.anima.models import Block
        from networks.attention_dispatch import AttentionParams

        block = Block(model.width, CONTEXT_DIM, model.heads, mlp_ratio=model.ffn / model.width, use_adaln_lora=True)
        params = AttentionParams(attn_mode="torch" if arm.attn == "math" else arm.attn)
    block.gradient_checkpointing = checkpoint
    adapters, wiring = wire_block(block, model, arm, device)

    # Generate identical inputs independently of weight packing and extension initialization.
    generator = torch.Generator(device=device).manual_seed(SEED + 1)

    def randn(*shape):
        return torch.randn(*shape, device=device, dtype=torch.float16, generator=generator)

    x = randn(1, model.tokens, model.width)
    phase = randn(1, model.tokens, model.head_dim // 2)
    if moss:
        rope = torch.cat((phase.sin(), phase.cos()), dim=-1)
        tables = _rope_tables(rope)
        modulation = randn(1, 6, model.width) * 0.1

        def forward():
            return block(x, rope, modulation, tables=tables)
    else:
        x = x.view(1, 1, 1, model.tokens, model.width)
        angles = phase.repeat(1, 1, 2).reshape(model.tokens, 1, 1, model.head_dim)
        tables = angles.cos(), angles.sin()
        emb = randn(1, 1, model.width)
        context = randn(1, TEXT_TOKENS, CONTEXT_DIM)  # Keep all max-padded cross-attention tokens.
        adaln = randn(1, 1, 3 * model.width) * 0.1

        def forward():
            # Explicit FP16 block ablation. Anima's full-model FP32 residual
            # path would bypass Jetfire nonlinear fusion.
            return block(x, emb, context, params, tables, adaln, use_fp32=False)

    x.requires_grad_(True)
    return Workload(forward, (x, *adapters), randn(*x.shape) * 0.01, wiring)


def producer_work(model, op, device):
    import torch

    from library.quantization import jetfire_fused_nonlinear as nonlinear

    def randn(width):
        return torch.randn(1, model.tokens, width, device=device, dtype=torch.float16)

    width = model.width if op == "norm_mod" else model.ffn
    x = randn(width * (2 if op == "situ_glu" else 1)).requires_grad_(True)
    if op == "norm_mod":
        layernorm = model.family == "Anima"
        weight = None if layernorm else x.new_ones(width)
        scale, shift = (x.new_empty(1, width).normal_(std=0.1) for _ in range(2))

        def forward():
            return nonlinear.fused_norm_mod_quantize_block_int8_2d(
                x, weight, scale=scale, shift=shift, is_layernorm=layernorm,
                rounding="affine" if layernorm else "input",
            )[0]
    elif op == "situ_glu":
        def forward():
            return nonlinear.fused_situ_glu_quantize_block_int8_2d(x)[0]
    else:
        def forward():
            return nonlinear.fused_gelu_quantize_block_int8_2d(x)[0]
    return Workload(forward, (x,), randn(width))


@contextmanager
def producer_backend(backend):
    """Switch only the nonlinear producers, leaving native INT8 GEMM and dX intact."""
    if backend == "off":
        yield
        return
    from library.quantization import jetfire_fused_nonlinear as nonlinear

    # In jetfire_cuda_host.cpp the fused kernels require BF16. For FP16 the
    # extension runs the original ATen float32 branches (GELU, SiTU and norm).
    # Bypass that extension only in this module to run its real Triton kernels.
    original = nonlinear.ensure_jetfire_cuda_loaded
    orig_guard = getattr(nonlinear, "_cuda_fused_nonlinear_ext", None)
    calls = 0

    def select(*args, **kwargs):
        nonlocal calls
        calls += 1
        if backend == "triton_fp16":
            return None
        ext = original(*args, **kwargs)
        if ext is None:
            raise RuntimeError("legacy FP32 ATen path requires the Jetfire extension")
        return ext

    def select_guard(tensor, out_dtype=None):
        if backend == "triton_fp16":
            nonlocal calls
            calls += 1
            return None
        return select(device=tensor.device)

    nonlinear.ensure_jetfire_cuda_loaded = select
    if orig_guard is not None:
        nonlinear._cuda_fused_nonlinear_ext = select_guard
    try:
        yield
        if not calls:
            raise RuntimeError(f"no nonlinear producer reached {backend}")
    finally:
        nonlinear.ensure_jetfire_cuda_loaded = original
        if orig_guard is not None:
            nonlinear._cuda_fused_nonlinear_ext = orig_guard


def attention_backend(mode):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from networks.attention_dispatch import sdpa_backend_context

    # MOSS math.py does not yet forward AttentionParams. Keep this outer scope
    # active across both forward and checkpoint recomputation in backward.
    if mode == "math":
        return sdpa_kernel(SDPBackend.MATH)
    if mode == "mem_efficient":
        return sdpa_backend_context(mode)
    return nullcontext()


def sdpa_backward_node(output):
    """Report the actual training graph node, independent of AUTO timing."""
    pending = [output.grad_fn]
    seen = set()
    while pending:
        node = pending.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        name = node.name()
        if "ScaledDotProduct" in name or "Softmax" in name:
            return name
        pending.extend(parent for parent, _ in node.next_functions)
    return "unknown"


def measure(work, args, *, backward, trace_sdpa=False):
    """Medians of paired samples. No loss, grad clearing or validation in the events."""
    import torch

    from library.quantization.jetfire_telemetry import (
        collect_jetfire_runtime_telemetry,
        compute_telemetry_delta,
    )

    start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    samples = []
    with torch.set_grad_enabled(backward):
        for i in range(-args.warmup, args.iters):
            for leaf in work.leaves:
                leaf.grad = None
            if i == 0:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = collect_jetfire_runtime_telemetry()
            start.record()
            output = work.forward()
            middle.record()
            if backward:
                output.backward(work.grad)
            end.record()
            end.synchronize()
            if i >= 0:
                samples.append({
                    "fwd_ms": start.elapsed_time(middle),
                    "bwd_ms": middle.elapsed_time(end) if backward else 0.0,
                    "total_ms": start.elapsed_time(end) if backward else start.elapsed_time(middle),
                })
            if i != args.iters - 1:
                del output

    peak = torch.cuda.max_memory_allocated() / 2**20
    telemetry = compute_telemetry_delta(before, collect_jetfire_runtime_telemetry())
    if output.dtype != torch.float16 or not torch.isfinite(output).all().item():
        raise RuntimeError("expected finite FP16 output")
    if backward:
        if any(leaf.grad is None for leaf in work.leaves):
            raise RuntimeError("missing input or LoRA gradient")
        norms = torch.stack([leaf.grad.float().norm() for leaf in work.leaves])
        if not (torch.isfinite(norms) & (norms > 0)).all().item():
            raise RuntimeError(f"invalid gradient norms: {norms.tolist()}")
    medians = {key: statistics.median(row[key] for row in samples) for key in samples[0]}
    if not math.isfinite(medians["total_ms"]) or medians["total_ms"] <= 0:
        raise RuntimeError("invalid CUDA event duration")
    result = dict(**medians, peak_alloc_mib=peak, samples=samples, telemetry=telemetry,
                  total_stdev_ms=statistics.pstdev(row["total_ms"] for row in samples))
    if trace_sdpa:
        result["sdpa_backward_node"] = sdpa_backward_node(output)
    return result, output.detach()


def relative_error(output, references, key):
    # Store reference off-device between arms so it never biases the next peak.
    if key not in references:
        references[key] = output.cpu()
        return 0.0
    reference = references[key].to(output.device).float()
    return ((output.float() - reference).norm() / reference.norm().clamp_min(1e-12)).item()


def block_time_changes(rows):
    """Fractional changes in total time. Positive is slower."""
    times = {row["arm"]: row["total_ms"] for row in rows}
    return {f"{arm}/{base}": times[arm] / times[base] - 1 for arm, base in BLOCK_PAIRS
            if arm in times and base in times}


def measure_arm(model, group, arm, args, references):
    import torch

    device = torch.device("cuda:0")
    torch.manual_seed(SEED)
    if group == "attn":
        work = attention_work(model, arm, device)
    elif group == "block":
        work = block_work(model, arm, device, args.checkpoint)
    else:
        work = producer_work(model, group, device)
    with attention_backend(arm.attn), producer_backend(arm.producer):
        if group == "attn":
            fwd, output = measure(work, args, backward=False)
            fwd["rel_l2"] = relative_error(output, references, "fwd")
            del output
        result, output = measure(work, args, backward=True, trace_sdpa=group == "attn")
    result.update(arm=arm.name, rel_l2=relative_error(output, references, "train"))
    if group == "attn":
        result["fwd_only"] = fwd
    if group == "block":
        references.setdefault("fp16_ms", result["total_ms"])
        result.update(
            wiring=work.wiring, vs_FP16=result["total_ms"] / references["fp16_ms"],
            estimated_s_per_step=model.depth * result["total_ms"] / 1000,
        )
    return result


def run_hardware(args, report):
    from bench.jetfire_sm86_magic_bias import check_processes

    report["device"] = preflight(args, report)
    import torch

    ext = None
    if args.mode != "attn":
        from library.models.moss_image.triton_ops import moss_triton_fusion_mode
        from library.ops.fusion_config import dit_triton_fusion_mode
        from library.quantization.jetfire_triton import ensure_jetfire_cuda_loaded

        if dit_triton_fusion_mode() != "off" or moss_triton_fusion_mode() != "off":
            raise RuntimeError("disable DRAGON_DIT_TRITON_FUSION and MOSS_TRITON_FUSION for isolated ablations")
        ext = ensure_jetfire_cuda_loaded(torch.device("cuda:0"))
        if ext is None:
            raise RuntimeError("native Jetfire CUDA extension unavailable")
    for (model, group, arms), case in zip(cases(args.mode), report["cases"], strict=True):
        references = {}
        for arm in arms:
            check_processes(args, report)
            gc.collect()
            if ext is not None:
                ext.jf_dx_transpose_cache_clear(0)
            label = f"{model.family} {group} {arm.name}"
            print(f"Measuring {label}", file=sys.stderr, flush=True)
            row = measure_arm(model, group, arm, args, references)
            case["results"].append(row)
            if group == "block":
                case["time_changes"] = block_time_changes(case["results"])
            if arm.int8:
                stats = row["telemetry"]
                if not stats["dx_cache"]["available"] or not stats.get("native_hits"):
                    raise RuntimeError(f"{label}: missing dX cache or native dispatch telemetry")
                if stats["breaker_open"] or stats["dispatch"].get("fallback_count"):
                    report["warnings"].append(f"{label}: check Jetfire dispatch fallbacks")
        check_processes(args, report)


def print_table(case, stream):
    rows = case["results"]
    if not rows:
        return
    group = case["group"]
    print(f"\n{case['family']} {case['tokens']} / {group}  (rel_l2 vs {rows[0]['arm']})", file=stream)
    columns = ["arm", "fwd_ms", "bwd_ms", "total_ms", "std_ms", "peak_alloc_mib", "rel_l2"]
    if group == "block":
        columns.extend(["vs_FP16", f"est_{case['depth']}L_s/step", "dx_cache(H/M)", "native_dispatch"])
    if group == "attn":
        columns.extend(["fwd_only_ms", "fwd_peak_mib", "fwd_rel_l2", "sdpa_backward_node"])
    lines = [columns]
    for row in rows:
        line = [row["arm"], *(f"{row[key]:.3f}" for key in ("fwd_ms", "bwd_ms", "total_ms", "total_stdev_ms")),
                f"{row['peak_alloc_mib']:.1f}", f"{row['rel_l2']:.3e}"]
        if group == "block":
            telemetry = row["telemetry"]
            dx = telemetry["dx_cache"]
            hits = ",".join(f"{k}={v}" for k, v in telemetry.get("native_dispatch", {}).items() if v)
            cache = f"{dx['hits']}/{dx['misses']}" if dx["available"] else "-"
            line.extend([f"{row['vs_FP16'] - 1:+.1%}", f"{row['estimated_s_per_step']:.3f}", cache, hits or "-"])
        if group == "attn":
            fwd = row["fwd_only"]
            line.extend([f"{fwd['fwd_ms']:.3f}", f"{fwd['peak_alloc_mib']:.1f}",
                         f"{fwd['rel_l2']:.3e}", row["sdpa_backward_node"]])
        lines.append(line)
    widths = [max(map(len, col)) for col in zip(*lines, strict=True)]
    for line in lines:
        print("  ".join(value.rjust(width) for value, width in zip(line, widths, strict=True)), file=stream)
    if changes := case.get("time_changes"):
        print("total_ms change  " + "  ".join(f"{pair} {delta:+.1%}" for pair, delta in changes.items()), file=stream)


def main(argv=None):
    args = parse_args(argv)
    report = {
        "status": "dry_run",
        "dry_run": args.dry_run,
        "mode": args.mode,
        "warmup": args.warmup,
        "iters": args.iters,
        "checkpoint": args.checkpoint,
        "seed": SEED,
        "dtype": "fp16",
        "anima_context": [1, TEXT_TOKENS, CONTEXT_DIM],
        "preflight": {
            "expected_uuid": args.expected_uuid,
            "requested_pids": args.allow_process_pid,
            "min_free_mib": args.min_free_mib,
        },
        "process_checks": [],
        "warnings": [],
        "cases": [
            {
                **asdict(m),
                "width": m.width,
                "bhld": [1, m.heads, m.tokens, m.head_dim],
                "group": group,
                "arms": [asdict(arm) for arm in arms],
                "results": [],
            }
            for m, group, arms in cases(args.mode)
        ],
    }
    if not args.dry_run:
        try:
            with redirect_stdout(sys.stderr):
                run_hardware(args, report)
            report["status"] = "passed"
        except (RuntimeError, ValueError, OSError, ImportError, AssertionError, subprocess.SubprocessError) as exc:
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}", notes=getattr(exc, "__notes__", []))
            print(report["error"], *report["notes"], sep="\n", file=sys.stderr)
        stream = sys.stderr if args.json == Path("-") else sys.stdout
        print(f"FP16  checkpoint={args.checkpoint}  warmup={args.warmup}  samples={args.iters}  median CUDA ms", file=stream)
        if args.mode in ("all", "block"):
            print("A FP16 | B INT8 | C B+SR | D C+Triton FP16 | E C+ATen FP32 | F B+MATH", file=stream)
            print("A-E MEM_EFFICIENT | vs_FP16 = time change | s/step = block x depth only", file=stream)
        for case in report["cases"]:
            print_table(case, stream)
        for warning in report["warnings"]:
            print(f"WARNING: {warning}", file=sys.stderr)
    if args.json or args.dry_run:
        payload = json.dumps(report, allow_nan=False, indent=2)
        if args.json and args.json != Path("-"):
            with args.json.open("x", encoding="utf-8") as out:
                print(payload, file=out)
        else:
            print(payload)
    return int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
