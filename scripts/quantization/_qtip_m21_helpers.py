"""Operator comparison and shared NF4 baseline for the QTIP M2.1 probe."""
from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from functools import partial
from importlib.util import find_spec

import torch
from torch import nn
from torch.nn import functional as F

from library.quantization import QtipConfig, QtipReferenceLinear, QtipTritonLinear
from library.quantization.qtip_aqlora import _cached_qweight, _snapshot_to_cpu
from library.quantization.qtip_triton import _apply_hadamard64
from scripts.quantization.bench_jetfire_triton_m21 import MIB, _metric_rows, _metrics, _time_op


OP_SHAPES = ((4096, 6144, 6144), (4096, 6144, 16384))
QTIP_4B_L10 = QtipConfig(bits=4, L=10)
QTIP_3B_L8 = QtipConfig(bits=3, L=8)
OP_CONFIGS = (QTIP_4B_L10, QtipConfig(bits=4, L=8), QTIP_3B_L8)
REFERENCE_REL_L2_LIMIT = 0.006
REFERENCE_COSINE_LIMIT = 0.9999


def nf4_linear(weight, bias, device):
    from bitsandbytes.nn import Params4bit

    from library.quantization.nf4 import BF16AutocastLinear4bit

    outputs, inputs = weight.shape
    layer = BF16AutocastLinear4bit(
        inputs, outputs, bias=bias is not None, compute_dtype=torch.bfloat16,
        compress_statistics=True, quant_type="nf4", device="meta",
    )
    layer.weight = Params4bit(
        weight.detach(), requires_grad=False, compress_statistics=True, quant_type="nf4", module=layer,
    )
    if bias is not None:
        layer.bias = nn.Parameter(bias.detach(), requires_grad=False)
    return layer.to(device)


def _linear_vjp(linear, inputs, upstream):
    outputs = linear(inputs)
    (dx,) = torch.autograd.grad(outputs, inputs, upstream)
    return outputs.detach(), dx


def _operator_arm(linear, inputs, upstream, args, *, short=False):
    @torch.no_grad()
    def forward():
        return linear(inputs)

    iterations = argparse.Namespace(**(vars(args) | {"warmup": 1, "iters": min(args.iters, 2)})) if short else args
    torch.cuda.empty_cache()
    timings = {
        "forward": _time_op(forward, iterations),
        "forward_dx": _time_op(partial(_linear_vjp, linear, inputs, upstream), iterations),
        "warmup": iterations.warmup, "iterations": iterations.iters,
    }
    return timings, _snapshot_to_cpu(*_linear_vjp(linear, inputs, upstream))


def _fp32_truth(weight, inputs, upstream):
    dense = weight.to(device=inputs.device, dtype=torch.float32)
    return _snapshot_to_cpu(inputs.detach().float() @ dense.T, upstream.float() @ dense)


def _compare(actual, reference):
    metrics = _metric_rows({
        name: _metrics(value, expected)
        for name, value, expected in zip(("forward", "dx"), actual, reference, strict=True)
    })
    for values in metrics.values():
        error = values["rel_l2"]
        values["sqnr_db"] = -20 * math.log10(error) if error is not None and error > 0 else None
    return metrics


def _report_operator(report, actual, reference, truth, reference_name):
    report.update(
        reference_arm=reference_name,
        vs_qtip_ref=_compare(actual, reference),
        vs_fp32=_compare(actual, truth),
    )
    report["invariants_passed"] = all(values["all_finite"] for values in report["vs_fp32"].values())
    return report


def _qtip_pair(args, config, weight, inputs, upstream, truth):
    label = f"{config.bits}b_L{config.L}"
    ref_name = "qtip_ref" if config == QTIP_4B_L10 else f"qtip_ref_{label}"
    triton_name = f"qtip_triton_1mad_{label}"
    qweight = _cached_qweight(
        weight, config, name="op", cache_dir=args.cache_dir, quant_device=args.device, target_device=args.device,
    )
    ref_report, reference = _operator_arm(QtipReferenceLinear(qweight), inputs, upstream, args, short=True)
    report, actual = _operator_arm(QtipTritonLinear(qweight), inputs, upstream, args)
    _report_operator(ref_report, reference, reference, truth, ref_name)
    _report_operator(report, actual, reference, truth, ref_name)
    for result in (report, ref_report):
        result.update(qtip_config=asdict(config), packed_bytes=qweight.packed_codes.nbytes + qweight.scales.nbytes)
    report.update(
        speedup_vs_qtip_ref_forward=ref_report["forward"]["median_ms"] / report["forward"]["median_ms"],
        speedup_vs_qtip_ref_forward_dx=ref_report["forward_dx"]["median_ms"] / report["forward_dx"]["median_ms"],
    )
    report["invariants_passed"] &= all(
        values["rel_l2"] is not None and values["rel_l2"] <= REFERENCE_REL_L2_LIMIT
        and values["cosine"] is not None and values["cosine"] >= REFERENCE_COSINE_LIMIT
        for values in report["vs_qtip_ref"].values()
    )
    return {ref_name: ref_report, triton_name: report}, reference


def _dense_arms(args, weight, inputs, upstream, reference, truth):
    dense = partial(F.linear, weight=weight.to(args.device))
    report, actual = _operator_arm(dense, inputs, upstream, args)
    arms = {"bf16_mm": _report_operator(report, actual, reference, truth, "qtip_ref")}
    del dense, actual
    if find_spec("bitsandbytes") is None:
        arms["bnb_nf4"] = {"skipped": "bitsandbytes is not installed"}
    else:
        packed = nf4_linear(weight, None, args.device)
        report, actual = _operator_arm(packed, inputs, upstream, args)
        arms["bnb_nf4"] = _report_operator(report, actual, reference, truth, "qtip_ref")
    return arms


def _op_shape(args, shape, generator):
    rows, inner, outputs = shape
    weight = torch.randn((outputs, inner), generator=generator, dtype=torch.bfloat16)
    inputs = torch.randn((rows, inner), generator=generator, dtype=torch.bfloat16).to(args.device).requires_grad_()
    upstream = torch.randn((rows, outputs), generator=generator, dtype=torch.bfloat16).to(args.device)
    truth = _fp32_truth(weight, inputs, upstream)
    arms, reference = _qtip_pair(args, QTIP_4B_L10, weight, inputs, upstream, truth)
    arms.update(_dense_arms(args, weight, inputs, upstream, reference, truth))
    del reference
    for config in OP_CONFIGS[1:]:
        comparison, _ = _qtip_pair(args, config, weight, inputs, upstream, truth)
        arms.update(comparison)
    with torch.no_grad():
        rotation = _time_op(partial(_apply_hadamard64, inputs, QTIP_4B_L10, inner, inputs.dtype), args)
    return {"shape_mkn": shape, "signed_wht_only": rotation, "arms": arms}


def bench_op(args):
    generator = torch.Generator().manual_seed(args.seed)
    cases = [_op_shape(args, shape, generator) for shape in OP_SHAPES]
    return {
        "cases": cases,
        "reference_rel_l2_limit": REFERENCE_REL_L2_LIMIT, "reference_cosine_limit": REFERENCE_COSINE_LIMIT,
        "invariants_passed": all(
            arm.get("invariants_passed", bool(arm.get("skipped")))
            for case in cases for arm in case["arms"].values()
        ),
    }
