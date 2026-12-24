"""Fixed-shape Anima Jetfire checkpoint replay on one assigned CUDA device."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import partial
import json
import os
from pathlib import Path
import random
from statistics import median
import sys

import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bench.adaptive_runtime.anima_inputs import load_anima_inputs
from bench.adaptive_runtime.probe_anima_train import forward_prediction, seed_all
from library.anima.weights import load_anima_model
from library.ops.fusion_config import configure_dit_triton_fusion
from library.quantization import apply_jetfire_to_training_model, fused_gelu_quantize_block_int8_2d
from library.quantization._jetfire_cuda_ops import ensure_jetfire_cuda_loaded
from library.quantization.jetfire_fused_wiring import checkpoint_anima_down, project
from library.quantization.jetfire_triton import triton_quantize_block_int8_2d
from networks.lora_anima.config import LoRANetworkCfg
from networks.lora_anima.network import LoRANetwork
from networks.lora_modules.lora import LoRAModule


INT8_ARMS = ("pre_gelu_int8", "post_gelu_int8")
ARMS = ("full", "split", "split_attention", *INT8_ARMS)
FUSION_MODES = {
    # Each pair sets the Jetfire nonlinear producers and the DiT fusion mode.
    "plain": (False, "off"),
    "jetfire_only": (True, "off"),
    "dit_only": (False, "auto"),
    "jetfire_norm": (True, "norm"),
    "jetfire_rope": (True, "rope"),
}
SEED = 731
GRADIENT_LIMIT = 0.05


def _build(weights):
    configure_dit_triton_fusion("auto")
    if ensure_jetfire_cuda_loaded() is None:
        raise RuntimeError("Native Jetfire CUDA extension required")
    model = load_anima_model(
        device=torch.device("cuda:0"), dit_path=str(weights), attn_mode="torch",
        loading_device="cpu", dit_weight_dtype=torch.bfloat16,
    ).requires_grad_(False)
    cfg = LoRANetworkCfg.from_kwargs(
        {}, network_dim=16, network_alpha=16, neuron_dropout=None, module_class=LoRAModule,
    )
    net = LoRANetwork(text_encoders=[], unet=model, cfg=cfg, multiplier=1.)
    net.apply_to(text_encoders=[], unet=model, apply_text_encoder=False, apply_unet=True)
    net.to(device="cuda", dtype=torch.float32).train()
    model.enable_gradient_checkpointing()
    model.cuda().train()
    summary = apply_jetfire_to_training_model(model, net, pack_device="cuda", fused_nonlinear=True)
    if len(model.blocks) != 28 or summary.lora_patched != 196 or summary.fused_nonlinear_producers != 112:
        raise ValueError(f"Expected 28 Anima blocks and 196 Jetfire LoRA projections, got {summary}")
    return model, net


def _mlp_inputs(block, *args, **kwargs):
    residual, gate, normalized, bypass, _ = block._forward_to_mlp(*args, **kwargs)
    mlp = block.mlp
    if (bypass or gate.requires_grad or not mlp._jetfire_layer2_ok
            or not mlp._jetfire_layer2_fp or mlp._jetfire_layer2_format != "e8m0"):
        raise RuntimeError("Expected frozen gates and a K32 GELU producer with a floating LoRA input")
    return residual, gate, normalized


def _activate(mlp, hidden):
    return fused_gelu_quantize_block_int8_2d(
        hidden, approximate=mlp.activation.approximate, scale_format="e8m0", write_fp=True,
    )


@triton.jit
def _unpack_hidden(Q, S, Y, M: tl.constexpr, K: tl.constexpr):
    # Read four complete K32 tiles, including the zero-padded rows.
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    cols = tl.program_id(1) * 128 + tl.arange(0, 128)
    offsets = rows[:, None] * K + cols[None, :]
    codes = tl.load(Q + offsets).to(tl.float32)
    scales = tl.load(S + tl.program_id(0) * (K // 32) + tl.program_id(1) * 4 + tl.arange(0, 4))
    values = codes.reshape((32, 4, 32)) * scales[None, :, None]
    tl.store(Y + offsets, values.reshape((32, 128)), rows[:, None] < M)


class _CachedUp(TorchDispatchMode):
    """Intercept only the Up GEMM below autograd, keeping LoRA saves in order."""

    def __init__(self, counts):
        super().__init__()
        self.counts = counts
        self.payload = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is not torch.ops.dragon_jetfire.prequantized_lora_forward.default:
            return func(*args, **(kwargs or {}))
        if self.payload is None:
            hidden = func(*args, **(kwargs or {}))
            if hidden.dtype != torch.bfloat16 or hidden.shape[-1] != 8192:
                raise ValueError("Expected Anima BF16 Up output with width 8192")
            self.payload = triton_quantize_block_int8_2d(hidden, scale_format="fp32")
            self.counts["save"] += 1
            return hidden
        packed = self.payload
        self.payload = None
        self.counts["reuse"] += 1
        hidden = packed.codes.new_empty(packed.shape, dtype=torch.bfloat16)
        width = packed.shape[-1]
        _unpack_hidden[(packed.scales.shape[0], width // 128)](
            packed.codes, packed.scales, hidden, hidden.numel() // width, width, num_warps=4,
        )
        return hidden


def _int8_block(block, *args, name, counts, **kwargs):
    # Each checkpoint invocation owns one payload, including during graph capture.
    mlp = block.mlp
    up = _CachedUp(counts) if name == "pre_gelu_int8" else None
    cached_post = None

    def forward(*values, **options):
        nonlocal cached_post
        residual, gate, normalized = _mlp_inputs(block, *values, **options)
        if up is not None:
            with up:
                hidden = project(mlp.layer1, normalized)
            activated = _activate(mlp, hidden)
        elif cached_post is None:
            activated = _activate(mlp, project(mlp.layer1, normalized))
            cached_post = activated[1:]
            counts["save"] += 1
        else:
            # The original GELU backward still needs hidden, and LoRA needs FP.
            hidden = project(mlp.layer1, normalized)
            activated = (mlp.activation(hidden), *cached_post)
            cached_post = None
            counts["reuse"] += 1
        return block._gated_residual_add(residual, gate, project(mlp.layer2, activated))

    return checkpoint(forward, *args, **kwargs, use_reentrant=False)


def _attention_policy(ctx, op, *args, counts, **kwargs):
    if op is torch.ops.aten._scaled_dot_product_flash_attention.default:
        query, key = args[:2]
        if query.shape[-2] == key.shape[-2]:
            counts["reuse" if ctx.is_recompute else "save"] += 1
            return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _producer_flags(model):
    # The generic residual + norm kernel also checks each producer flag.
    for block in model.blocks:
        yield block, "_jetfire_fused_enabled"
        yield block.mlp, "_jetfire_fused_enabled"
        yield block.mlp, "_jetfire_layer2_ok"
        for group in ("qkv", "cross", "mlp"):
            yield block, f"_jetfire_{group}_ok"


@contextmanager
def _fusion_control(model, name):
    """Keep all INT8 linears active while toggling the two producer paths."""
    jetfire, dit_mode = FUSION_MODES[name]
    disabled = [] if jetfire else list(_producer_flags(model))
    if not all(getattr(module, flag) for module, flag in disabled):
        raise RuntimeError("Expected all Anima producers enabled")
    try:
        if configure_dit_triton_fusion(dit_mode) != dit_mode:
            raise RuntimeError("Unset DRAGON_DIT_TRITON_FUSION for the fusion comparison")
        for module, flag in disabled:
            setattr(module, flag, False)
        yield
    finally:
        for module, flag in disabled:
            setattr(module, flag, True)
        configure_dit_triton_fusion("auto")


@contextmanager
def _arm(model, name):
    counts = Counter()
    if name == "split":
        yield counts
        return
    if name == "full" or name in FUSION_MODES:
        # Isolate the original full checkpoint even when both fusions are on.
        flags = [block._jetfire_down_checkpoint for block in model.blocks]
        try:
            for block in model.blocks:
                block._jetfire_down_checkpoint = False
            with _fusion_control(model, name) if name in FUSION_MODES else nullcontext():
                yield counts
        finally:
            for block, flag in zip(model.blocks, flags, strict=True):
                block._jetfire_down_checkpoint = flag
        return
    if name not in ("split_attention", *INT8_ARMS):
        raise ValueError(name)
    if any("forward" in vars(block) for block in model.blocks):
        raise RuntimeError("Expected a resident uncompiled Anima block")
    contexts = partial(create_selective_checkpoint_contexts, partial(_attention_policy, counts=counts))
    changed = []
    try:
        for block in model.blocks:
            if name in INT8_ARMS:
                block.forward = partial(_int8_block, block, name=name, counts=counts)
            else:
                block.forward = partial(checkpoint_anima_down, block, context_fn=contexts)
            changed.append(block)
        yield counts
    finally:
        for block in changed:
            del block.forward


def _compute(model, inputs, sigma):
    noisy = (1 - sigma) * inputs["latents"] + sigma * inputs["noise"]
    prediction = forward_prediction(model, noisy, sigma, inputs["prompt"], "bf16")
    loss = F.mse_loss(prediction.float(), inputs["noise"] - inputs["latents"])
    loss.backward()
    return prediction.detach(), loss.detach()


def _grads(net):
    grads = [p.grad for p in net.parameters() if p.requires_grad]
    if not grads or any(g is None for g in grads):
        raise RuntimeError("Missing LoRA gradients")
    return grads


def _warmup(model, net, inputs, sigma, name):
    # Measure eager allocation before any private graph pools exist.
    with _arm(model, name):
        for _ in range(2):
            net.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            _compute(model, inputs, sigma)
            torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / 2**20


def _capture(model, net, inputs, sigma, name):
    with _arm(model, name) as counts:
        net.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            pred, loss = _compute(model, inputs, sigma)
        if name in ("split_attention", *INT8_ARMS) and counts != {"save": 28, "reuse": 28}:
            raise RuntimeError(f"Unexpected {name} replay counts: {counts}")
        grads = _grads(net)
        graph.replay()
        torch.cuda.synchronize()
        return graph, pred, loss, grads


class _ProjectionCounts(TorchDispatchMode):
    """Identify each actual fused Up/Down call by its resident packed weight."""

    def __init__(self, model):
        super().__init__()
        self.projections = {
            layer._jetfire_codes.data_ptr(): (index, name)
            for index, block in enumerate(model.blocks)
            for name, layer in (("up", block.mlp.layer1), ("down", block.mlp.layer2))
        }
        self.calls = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.dragon_jetfire.prequantized_lora_forward.default:
            projection = self.projections.get(args[3].data_ptr())
            if projection is not None:
                self.calls[projection] += 1
        return func(*args, **(kwargs or {}))


def _check_replay(model, net, inputs, sigma):
    totals = {}
    for name, down_count in (("full", 2), ("split", 1)):
        net.zero_grad(set_to_none=True)
        with _arm(model, name), _ProjectionCounts(model) as trace:
            _compute(model, inputs, sigma)
        expected = {(i, key): n for i in range(len(model.blocks)) for key, n in (("up", 2), ("down", down_count))}
        if trace.calls != expected:
            raise RuntimeError(f"Unexpected {name} per-block projection calls: {trace.calls}")
        totals[name] = {key: sum(trace.calls[i, key] for i in range(len(model.blocks))) for key in ("up", "down")}
    return totals


def _verify(model, net, inputs, sigma, graphs):
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    results = []
    for index, value in enumerate((0.5, 0.5, 0.2, 0.8)):
        sigma.fill_(value)
        net.zero_grad(set_to_none=True)
        with _arm(model, "full"):
            expected, expected_loss = _compute(model, inputs, sigma)
        expected_grads = torch.cat([g.flatten() for g in _grads(net)])
        if (not torch.isfinite(expected_loss) or not torch.isfinite(expected_grads).all()
                or not expected_grads.count_nonzero()):
            raise RuntimeError("Invalid reference gradients")
        errors = {}
        for name, (graph, pred, loss, grads) in graphs.items():
            graph.replay()
            actual = torch.cat([g.flatten() for g in grads])
            if not torch.equal(pred, expected) or not torch.equal(loss, expected_loss) or not torch.isfinite(actual).all():
                raise RuntimeError(f"{name} forward mismatch or nonfinite gradient at sigma={value}")
            errors[name] = float((actual - expected_grads).norm() / expected_grads.norm())
            if name != "pre_gelu_int8" and not torch.equal(actual, expected_grads):
                raise RuntimeError(f"{name} gradient mismatch at sigma={value}: {errors[name]}")
        results.append(dict(
            sigma=value, loss=float(expected_loss), grad_norm=float(expected_grads.norm()),
            relative_gradient_l2=errors, pre_gelu_int8_within_limit=errors["pre_gelu_int8"] <= GRADIENT_LIMIT,
        ))
        if index == 0:
            for param, grad in zip(params, graphs["split"][3], strict=True):
                param.grad = grad
            before = torch.cat([p.detach().flatten() for p in params])
            optimizer.step()
            after = torch.cat([p.detach().flatten() for p in params])
            if not torch.isfinite(after).all() or torch.equal(before, after):
                raise RuntimeError("Invalid AdamW update")
    if results[0]["loss"] == results[1]["loss"]:
        raise RuntimeError("The update did not change the prediction loss")
    return results


def _measure(graphs, iterations):
    rng = random.Random(SEED)
    events = []
    for _ in range(iterations):
        order = list(graphs)
        rng.shuffle(order)
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[name][0].replay()
            end.record()
            events.append((name, start, end))
    torch.cuda.synchronize()
    result = {}
    for name, (_, _, loss, grads) in graphs.items():
        samples = [a.elapsed_time(b) for arm, a, b in events if name == arm]
        norm = torch.cat([g.flatten() for g in grads]).norm()
        if not torch.isfinite(loss) or not torch.isfinite(norm) or norm == 0:
            raise RuntimeError(f"Invalid loss or gradients in {name}")
        result[name] = dict(ms=samples, median_ms=median(samples), loss=float(loss), grad_norm=float(norm))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Check exact arms and report pre-GELU INT8 error after AdamW")
    mode.add_argument("--fusion-ablation", action="store_true", help="Time Jetfire and DiT fusion under full checkpointing")
    parser.add_argument("--iters", type=int, default=7)
    args = parser.parse_args()
    if args.verify:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    if args.iters < 1 or torch.cuda.device_count() != 1:
        parser.error("Select one CUDA device and a positive iteration count")
    seed_all(SEED)
    inputs, digest = load_anima_inputs(args.inputs, device="cuda:0", dtype=torch.float32)
    height, width = inputs["latents"].shape[-2:]
    if height % 2 or width % 2 or height * width != 4200 * 4:
        parser.error("This benchmark requires 4200 image tokens")
    model, net = _build(args.weights)
    sigma = torch.tensor([0.5], device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    arms = (*FUSION_MODES, "full") if args.fusion_ablation else ARMS
    with torch.cuda.stream(stream):
        calls = _check_replay(model, net, inputs, sigma) if not args.fusion_ablation else None
        peaks = {name: _warmup(model, net, inputs, sigma, name) for name in arms}
        graphs = {name: _capture(model, net, inputs, sigma, name) for name in arms}
        results = _verify(model, net, inputs, sigma, graphs) if args.verify else _measure(graphs, args.iters)
        torch.cuda.synchronize()
    print(json.dumps(dict(
        inputs_sha256=digest, verify=args.verify, results=results, projection_calls=calls, eager_peak_allocated_mib=peaks,
        gradient_limit=GRADIENT_LIMIT, combined_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    )))


if __name__ == "__main__":
    main()
