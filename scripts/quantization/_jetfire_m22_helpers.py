"""Operator, saved-tensor, and numerical probes for Jetfire M2.2."""
from __future__ import annotations

import math
from functools import partial

import torch
from torch.nn import functional as F

from library.quantization import JetfireTritonLinear, jetfire_linear, jetfire_triton_linear
from scripts.quantization.bench_jetfire_triton_m21 import (
    LORA_RANK,
    OP_SHAPES,
    _attach_lora,
    _frozen_linear,
    _linear_vjps,
    _metric_rows,
    _metrics,
    _time_op,
)


M21 = "jetfire_m21_fwd_int8"
M22 = "jetfire_m22_bidir_int8"
JETFIRE_MODES = {M21: "forward_int8_backward_bf16", M22: "bidirectional_int8"}
VJP_NAMES = ("forward", "dx", "dw")
VRAM_SIZE = 4096
EDGE_LIMITS = {"reference": 0.006, "bf16": 0.05, "outlier_100x_bf16": 0.10}


def host_snapshot(tensor):
    """Enqueue a readback; the caller synchronizes before consuming it."""
    host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
    return host.copy_(tensor.detach(), non_blocking=True)


def _host_metric_rows(entries, device):
    values = host_snapshot(torch.stack(tuple(entries.values())))
    torch.cuda.synchronize(device)
    return _metric_rows(dict(zip(entries, values, strict=True)))


def _operator_arms(x, weight, dy, args):
    arms = {"bf16_mm": F.linear} | {
        name: partial(jetfire_triton_linear, mode=mode) for name, mode in JETFIRE_MODES.items()
    }
    timings = {}
    for name, linear in arms.items():
        torch.cuda.empty_cache()
        timings[name] = _time_op(partial(_linear_vjps, linear, x, weight, dy), args)
    reference = _linear_vjps(F.linear, x.float(), weight.float(), dy.float())
    metrics = {}
    for name, linear in arms.items():
        actual = _linear_vjps(linear, x, weight, dy)
        for kind, value, expected in zip(VJP_NAMES, actual, reference, strict=True):
            metrics[name, kind] = _metrics(value, expected)
    for timing in timings.values():
        timing["speedup_vs_bf16"] = timings["bf16_mm"]["median_ms"] / timing["median_ms"]
    return timings, metrics


def bench_op(args):
    rng = torch.Generator().manual_seed(args.seed)
    timings, metrics = {}, {}
    for shape in OP_SHAPES:
        rows, inner, columns = shape
        x, weight, dy = (
            torch.randn(size, generator=rng, dtype=torch.bfloat16).to(args.device)
            for size in ((rows, inner), (columns, inner), (rows, columns))
        )
        timings[shape], values = _operator_arms(x, weight, dy, args)
        metrics.update({(shape, *key): value for key, value in values.items()})
        del x, weight, dy
    for (shape, name, kind), row in _host_metric_rows(metrics, args.device).items():
        timings[shape][name].setdefault("vs_fp32", {})[kind] = row
    return [{"shape_mkn": shape, "arms": arms} for shape, arms in timings.items()]


def _make_linear(cpu_weight, device, mode, *, trainable=False, backward_scale_format="fp32"):
    weight = cpu_weight.to(device)
    if mode is None:
        layer = _frozen_linear(weight)
        layer.weight.requires_grad_(trainable)
        return layer
    return JetfireTritonLinear(
        weight, trainable=trainable, mode=mode, backward_scale_format=backward_scale_format,
    )


def _saved_activation_bytes(layer, x, persistent_tensors=()):
    persistent = {tensor.untyped_storage().data_ptr() for tensor in persistent_tensors}
    saved_bytes = 0

    def pack(tensor):
        nonlocal saved_bytes
        if tensor.untyped_storage().data_ptr() not in persistent:
            saved_bytes += tensor.nbytes
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        layer(x)
    return saved_bytes


def _vram_arm(args, values, mode, *, trainable):
    cpu_x, weight, cpu_dy = values
    x = cpu_x.to(args.device).requires_grad_()
    dy = cpu_dy.to(args.device)
    base = _make_linear(weight, args.device, mode, trainable=trainable)
    if trainable:
        params = tuple(base.parameters())
        activation_bytes = _saved_activation_bytes(base, x.detach())
    else:
        torch.random.default_generator.manual_seed(args.seed)
        adapter = _attach_lora("vram_lora", base, args.device).to(dtype=x.dtype)
        params = tuple(adapter.parameters())
        persistent = (*base.parameters(), *base.buffers(), *params, *adapter.buffers())
        activation_bytes = _saved_activation_bytes(base, x, persistent)

    def step():
        return torch.autograd.grad(base(x), (x, *params), dy)

    return {"saved_activation_bytes": activation_bytes, **_time_op(step, args)}


def bench_vram(args):
    rng = torch.Generator().manual_seed(args.seed)
    values = tuple(torch.randn((VRAM_SIZE, VRAM_SIZE), generator=rng, dtype=torch.bfloat16) for _ in range(3))
    result = {}
    for case in ("trainable_linear", "frozen_rank16_lora"):
        arms = {}
        for name, mode in ({"bf16_linear": None} | JETFIRE_MODES).items():
            torch.cuda.empty_cache()
            arms[name] = _vram_arm(args, values, mode, trainable=case == "trainable_linear")
        m21, m22 = arms[M21], arms[M22]
        m21_activation = m21["saved_activation_bytes"]
        result[case] = {
            "arms": arms,
            "saved_activation_reduction_vs_m21": (1 - m22["saved_activation_bytes"] / m21_activation
                                                  if m21_activation else None),
            "peak_allocated_change_mib_vs_m21": m22["peak_allocated_mib"] - m21["peak_allocated_mib"],
            "peak_delta_change_mib_vs_m21": m22["peak_delta_mib"] - m21["peak_delta_mib"],
        }
    trainable = result["trainable_linear"]
    result["invariants_passed"] = (trainable["saved_activation_reduction_vs_m21"] or 0.0) >= 0.47
    return result


def probe_e8m0_reciprocal(device):
    import triton
    import triton.language as tl

    from library.quantization._jetfire_triton_kernels import _decode_e8m0, _inverse_e8m0

    @triton.jit
    def probe(Encoded, Values):
        encoded = tl.load(Encoded).to(tl.uint32)
        inverse = _inverse_e8m0(encoded)
        scale = _decode_e8m0(encoded)
        tl.store(Values, scale)
        tl.store(Values + 1, inverse)
        tl.store(Values + 2, scale * inverse)

    encoded = torch.full((1,), 254, dtype=torch.uint8, device=device)
    values = torch.empty(3, dtype=torch.float32, device=device)
    with torch.cuda.device(values.device):
        probe[(1,)](encoded, values, num_warps=1)
    return values


def _edge_vjps(args, rng):
    x = torch.randn((128, 256), generator=rng, dtype=torch.bfloat16)
    weight = torch.randn((256, 256), generator=rng, dtype=x.dtype) / 16
    dy = torch.randn((128, 256), generator=rng, dtype=x.dtype)
    normalizer = dy.float().abs().amax()
    outlier = x.clone()
    outlier[0, 0] = x[:32, :32].abs().amax() * 100
    cases = {
        "dy_1e-9": (x, (dy.float() * (1e-9 / normalizer)).bfloat16()),
        "dy_1e-7": (x, (dy.float() * (1e-7 / normalizer)).bfloat16()),
        "outlier_100x": (outlier, dy),
    }
    entries, nonzero = {}, {}
    for case, (activation, upstream) in cases.items():
        args_gpu = tuple(tensor.to(args.device) for tensor in (activation, weight, upstream))
        dense = _linear_vjps(F.linear, *args_gpu)
        for scale_format in ("fp32", "e8m0"):
            options = {"mode": JETFIRE_MODES[M22], "scale_format": "e8m0", "backward_scale_format": scale_format}
            reference = _linear_vjps(partial(jetfire_linear, **options), activation, weight, upstream)
            actual = _linear_vjps(partial(jetfire_triton_linear, **options), *args_gpu)
            for name, value, baseline, expected in zip(VJP_NAMES, actual, dense, reference, strict=True):
                key = f"{case}/{scale_format}/{name}"
                entries[f"{key}/reference"] = _metrics(value, expected.to(args.device))
                entries[f"{key}/bf16"] = _metrics(value, baseline)
                nonzero[key] = value.ne(0).any()
    flags = host_snapshot(torch.stack(tuple(nonzero.values())))
    metrics = _host_metric_rows(entries, args.device)
    return metrics, dict(zip(nonzero, flags.tolist(), strict=True))


def _edge_lora_arm(args, mode, values, weights, backward_scale_format):
    x, target = values
    front, tail = (_make_linear(weight, args.device, mode, backward_scale_format=backward_scale_format)
                   for weight in weights)
    frozen = (*front.parameters(), *tail.parameters(), *front.buffers(), *tail.buffers())
    before = tuple(tensor.detach().view(torch.uint8).clone() for tensor in frozen)
    torch.random.default_generator.manual_seed(args.seed)
    adapter = _attach_lora("edge_lora", front, args.device)
    params = tuple(adapter.parameters())
    initial_up = adapter.lora_up.weight.detach().clone()
    optimizer = torch.optim.AdamW(params, lr=0.005, weight_decay=0)
    losses, gradients = [], []
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(tail(front(x)).float(), target)
        loss.backward()
        gradients.append(torch.cat(tuple(param.grad.flatten() for param in params)))
        optimizer.step()
        losses.append(loss.detach())
    with torch.no_grad():
        losses.append(F.mse_loss(tail(front(x)).float(), target))
        unchanged = torch.stack(tuple(
            tensor.view(torch.uint8).eq(snapshot).all() for tensor, snapshot in zip(frozen, before, strict=True)
        )).all()
        delta = (adapter.lora_up.weight - initial_up).norm()
    return torch.stack(losses), torch.stack(gradients), unchanged, delta, sum(t.grad is not None for t in frozen)


def _edge_lora(args, rng):
    x = torch.randn((128, 256), generator=rng, dtype=torch.bfloat16)
    weights = tuple(torch.randn((256, 256), generator=rng, dtype=x.dtype) / 16 for _ in range(2))
    down = torch.randn((LORA_RANK, 256), generator=rng) / 16
    up = torch.randn((256, LORA_RANK), generator=rng) / 8
    target = (F.linear(x.float(), weights[0].float()) + x.float() @ down.T @ up.T) @ weights[1].float().T
    values = (x.to(args.device), target.to(args.device))
    arms = {
        "bf16_linear": (None, "fp32"),
        M21: (JETFIRE_MODES[M21], "fp32"),
        f"{M22}_fp32": (JETFIRE_MODES[M22], "fp32"),
        f"{M22}_e8m0": (JETFIRE_MODES[M22], "e8m0"),
    }
    raw = {name: _edge_lora_arm(args, mode, values, weights, fmt) for name, (mode, fmt) in arms.items()}
    reference = raw["bf16_linear"][1]
    summary = host_snapshot(torch.stack(tuple(torch.cat((
        losses, F.cosine_similarity(grads, reference, dim=1), unchanged.float().reshape(1), delta.reshape(1),
    )) for losses, grads, unchanged, delta, _ in raw.values())))
    torch.cuda.synchronize(args.device)
    return {
        name: {
            "losses": row[:6], "grad_cos_by_step": row[6:11], "base_unchanged": bool(row[11]),
            "lora_up_delta_l2": row[12], "base_grad_tensors": raw[name][-1],
        }
        for name, row in zip(raw, summary.tolist(), strict=True)
    }


def _edge_rel_l2_limit(key):
    if key.endswith("/reference"):
        return EDGE_LIMITS["reference"]
    return EDGE_LIMITS["outlier_100x_bf16" if key.startswith("outlier_100x/") else "bf16"]


def bench_edge(args):
    rng = torch.Generator().manual_seed(args.seed)
    values = host_snapshot(probe_e8m0_reciprocal(args.device))
    metrics, nonzero = _edge_vjps(args, rng)
    lora = _edge_lora(args, rng)
    torch.cuda.synchronize(args.device)
    scale, inverse, product = values.tolist()
    encoded = {"scale": scale, "inverse": inverse, "inverse_bits": int(values.view(torch.int32)[1]), "product": product}
    passed = scale == 2.0**127 and encoded["inverse_bits"] == 0x00400000 and product == 1.0
    passed &= all(nonzero.values()) and all(
        row["all_finite"] and row["rel_l2"] is not None and row["rel_l2"] < _edge_rel_l2_limit(key)
        for key, row in metrics.items()
    )
    passed &= all(
        arm["base_unchanged"] and not arm["base_grad_tensors"] and arm["lora_up_delta_l2"] > 0
        and math.isfinite(arm["lora_up_delta_l2"]) and all(math.isfinite(loss) for loss in arm["losses"])
        and arm["losses"][-1] < arm["losses"][0] and all(cosine > 0.99 for cosine in arm["grad_cos_by_step"])
        for arm in lora.values()
    )
    return {
        "encoded_254": encoded, "vjp": metrics, "vjp_nonzero": nonzero, "vjp_rel_l2_limits": EDGE_LIMITS, "lora": lora,
        "lora_steps": 5, "lora_rank": LORA_RANK, "invariants_passed": passed,
    }
