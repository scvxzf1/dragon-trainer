"""Bounded Jetfire FFN training with synthetic inputs and real LoRA adapters.

Dry runs need only Python. For hardware, expose one idle GPU and supply its
full UUID. Each family runs independently, using frozen E8M0 weights, INT8
dX, and FP32 adapter parameters. The narrow GEMM tests Python dispatch
separately because resident Linear custom ops launch directly from C++.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path

@dataclass(frozen=True)
class Case:
    family: str
    tokens: int
    width: int
    hidden: int
    rank: int
    alpha: int


CASES = (
    Case("anima", 512, 2048, 8192, 32, 32),
    Case("moss_image", 544, 3072, 8192, 32, 32),
    Case("krea2_raw", 4608, 6144, 16384, 16, 8),
)
# Capability, reference SM count (dry run only), compute dtype, probe M/N/K.
ARCHES = {
    "sm75": ((7, 5), 56, "fp16", (512, 1024, 4096)),
    "sm86": ((8, 6), 82, "bf16", (1152, 1536, 6144)),
}
MODE = "bidirectional_int8"
SEED = 1010


def dispatch_plan(arch, sm_count):
    from library.quantization.jetfire_adaptive_policy import DeviceProfile, GemmRequest, decide_dispatch

    cap, _, dtype, shape = ARCHES[arch]
    profile = DeviceProfile(cap, sm_count=sm_count, native_loaded=True)
    decision = decide_dispatch(profile, GemmRequest(*shape, out_dtype=dtype, ptr_aligned16=True))
    return dict(mnk=shape, sm_count=sm_count, tier=decision.tier, tail_hint=decision.tail_hint)


def build_block(case, device, dtype):
    import torch
    from torch import nn

    from library.quantization.jetfire_wiring import apply_jetfire_to_training_model
    from networks.lora_modules.lora import LoRAModule

    if case.family == "anima":
        from library.anima.models import GPT2FeedForward

        block = GPT2FeedForward(case.width, case.hidden)
    elif case.family == "moss_image":
        from library.models.moss_image.math import _situ

        class MossFFN(nn.Module):
            def __init__(self):
                super().__init__()
                self.ffn_up_gate = nn.Linear(case.width, 2 * case.hidden, bias=False)
                self.ffn_down = nn.Linear(case.hidden, case.width, bias=False)

            def forward(self, x):
                hidden, gate = self.ffn_up_gate(x).chunk(2, -1)
                return self.ffn_down(_situ(hidden, gate))

        block = MossFFN()
    elif case.family == "krea2_raw":
        from library.models.krea2_raw.dit import SwiGLU

        block = SwiGLU(case.width, multiplier=4)
        if block.down.in_features != case.hidden:
            raise ValueError("incorrect Krea-2 FFN width")
    else:
        raise ValueError(f"unsupported family {case.family}")

    block.requires_grad_(False).to(device=device, dtype=dtype).train()
    network = nn.Module()
    network.unet_loras = nn.ModuleList()
    for name, layer in block.named_modules():
        if type(layer) is nn.Linear:
            adapter = LoRAModule(name, layer, lora_dim=case.rank, alpha=case.alpha)
            adapter.apply_to()
            # Exercise both factors from step one, including the down gradient.
            nn.init.normal_(adapter.lora_up.weight, std=1e-3)
            network.unet_loras.append(adapter)
    network.to(device=device, dtype=torch.float32).train()
    summary = apply_jetfire_to_training_model(block, network, scope="all", mode=MODE)
    if summary.lora_patched != len(network.unet_loras) or summary.lora_patched == 0 or summary.skipped:
        raise RuntimeError(f"incomplete Jetfire wiring: {summary}")
    return block, network, summary


def positive_norm(tensor, label):
    if tensor is None:
        raise RuntimeError(f"missing {label}")
    norm = tensor.detach().float().norm().item()
    if not math.isfinite(norm) or norm <= 0:
        raise RuntimeError(f"invalid {label} norm: {norm}")
    return norm


def train_steps(case, block, network, steps, device, dtype):
    import torch

    params = dict(network.named_parameters())
    optimizer = torch.optim.AdamW(params.values(), lr=1e-4, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=1024.0)
    metrics = []
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        x = torch.randn(1, case.tokens, case.width, device=device, dtype=dtype, requires_grad=True)
        target = torch.randn_like(x, dtype=torch.float32)
        loss = torch.nn.functional.mse_loss(block(x).float(), target)
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError(f"{case.family} step {step}: nonfinite loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        dx = positive_norm(x.grad, "dX") / scaler.get_scale()
        grads = {name: positive_norm(p.grad, f"{name} gradient") for name, p in params.items()}
        before = {name: p.detach().clone() for name, p in params.items()}
        scaler.step(optimizer)
        scaler.update()
        updates = {name: positive_norm(p.detach() - before[name], f"{name} update") for name, p in params.items()}
        metrics.append(dict(step=step, loss=value, dx_norm=dx, grad_norms=grads, update_norms=updates))
    return metrics


def check_telemetry(snapshot, projections, steps):
    dispatch, dx = snapshot["dispatch"], snapshot["dx_cache"]
    if (not dispatch["available"] or dispatch["fallback_count"] or dispatch["rejects"]
            or snapshot["breaker_open"] is not False):
        raise RuntimeError(f"unhealthy Jetfire dispatch: {snapshot}")
    # At most three frozen projections per family fit together in the default cache.
    if (not dx["available"] or dx["misses"] != projections or dx["bypasses"] or not dx["bytes_live"]
            or dx["hits"] < projections * (steps - 1) or (dx["hits"] and not dx["bytes_saved_est"])):
        raise RuntimeError(f"unexpected dX transpose cache stats: {dx}")


def run_hardware(args, report):
    from bench import jetfire_sm75_t10_accept as shared

    _, info = shared.preflight(argparse.Namespace(
        expected_uuid=args.expected_uuid, expected_pci_bus_id=None, allow_compositor_pid=(),
        allow_sm86=args.arch == "sm86",
    ))
    report["device"] = info
    import torch

    from library.quantization import jetfire_triton as jt
    from library.quantization.jetfire_telemetry import collect_jetfire_runtime_telemetry, compute_telemetry_delta

    cap = ARCHES[args.arch][0]
    if torch.cuda.get_device_capability(0) != cap:
        raise RuntimeError(f"expected {args.arch}, found {info['compute_cap']}")
    device = torch.device("cuda:0")
    dtype = torch.float16 if args.arch == "sm75" else torch.bfloat16
    if jt.ensure_jetfire_cuda_loaded(device) is None:
        raise RuntimeError("native Jetfire CUDA extension unavailable")
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)
    probe = report["dispatch_probe"] = dispatch_plan(args.arch, info["sm_count"])
    m, n, k = probe["mnk"]
    left = jt.triton_quantize_block_int8_2d(torch.randn(m, k, device=device, dtype=dtype))
    right = jt.triton_quantize_block_int8_2d(torch.randn(n, k, device=device, dtype=dtype))
    out = jt.triton_block_int8_matmul(left, right, transpose_right=True, dtype=dtype)
    positive_norm(out, "dispatch probe")
    previous = collect_jetfire_runtime_telemetry()
    if previous["dispatch"].get("tier_hits", {}).get(probe["tier"], 0) < 1:
        raise RuntimeError(f"missing native dispatch probe: {previous}")
    for case, result in zip(CASES, report["cases"], strict=True):
        block, network, summary = build_block(case, device, dtype)
        result["wiring"] = asdict(summary)
        result["metrics"] = train_steps(case, block, network, args.steps, device, dtype)
        current = collect_jetfire_runtime_telemetry()
        result["telemetry"] = compute_telemetry_delta(previous, current)
        check_telemetry(result["telemetry"], summary.lora_patched, args.steps)
        previous = current
        del block, network
    report["telemetry"] = previous
    report["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=ARCHES)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--steps", type=int, default=4, help="steps per family (1-16)")
    parser.add_argument("--json", type=Path, nargs="?", const=Path("-"), help="stdout or a new JSON file")
    parser.add_argument("--expected-uuid", help="full GPU UUID, required on hardware")
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= 16:
        parser.error("--steps must be between 1 and 16")
    if args.expected_uuid is not None:
        from bench.jetfire_sm75_t10_accept import valid_uuid

        if not valid_uuid(args.expected_uuid):
            parser.error("invalid --expected-uuid")
    if not args.dry_run and not args.expected_uuid:
        parser.error("provide --expected-uuid for a hardware run")
    path = args.json if args.json != Path("-") else None
    if path and (path.exists() or not path.parent.is_dir()):
        parser.error("--json requires a new file in an existing directory")
    report = dict(
        arch=args.arch, dry_run=args.dry_run, steps=args.steps, mode=MODE, seed=SEED,
        dtype=ARCHES[args.arch][2], cases=[asdict(case) for case in CASES],
    )
    if args.dry_run:
        report["dispatch_probe"] = dispatch_plan(args.arch, ARCHES[args.arch][1])
        report["status"] = "dry_run"
    else:
        try:
            with redirect_stdout(sys.stderr):
                run_hardware(args, report)
            report["status"] = "passed"
        except Exception as exc:
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    payload = json.dumps(report, allow_nan=False, indent=2)
    print(payload)
    if path:
        with path.open("x", encoding="utf-8") as handle:
            print(payload, file=handle)
    return int(report["status"] == "failed")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
