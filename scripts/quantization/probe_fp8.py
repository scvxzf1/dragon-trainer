"""Probe FP8 scaled_mm support, correctness, linear timings and a synthetic training step."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.quantization import fp8_linear as fp8
from library.quantization.fp8_reference import mxfp8_weight_errors, reference_fp8_forward_backward

SUITES = ("capability", "correctness", "linear", "train")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default=",".join(SUITES))
    parser.add_argument("--recipes", default=",".join(fp8.RECIPES))
    parser.add_argument("--tokens", default="1024,4032,4200")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    args.suite = args.suite.split(",")
    args.recipes = args.recipes.split(",")
    if set(args.suite) - set(SUITES) or set(args.recipes) - set(fp8.RECIPES):
        parser.error("Unknown suite or FP8 recipe")
    try:
        args.tokens = [int(token) for token in args.tokens.split(",")]
    except ValueError:
        parser.error("--tokens requires comma-separated integers")
    if min(args.tokens) < 1 or args.repeat < 1 or args.warmup < 0:
        parser.error("tokens and repeat must be positive, warmup must be nonnegative")
    return args


def _environment():
    info = dict(torch=torch.__version__, cuda=torch.version.cuda, driver=None, uuid=None, name=None, sm=None)
    try:
        info["triton"] = version("triton")
    except PackageNotFoundError:
        info["triton"] = None
    if not torch.cuda.is_available():
        return info
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    info.update(uuid=str(props.uuid), name=props.name, sm=f"sm_{props.major}{props.minor}")
    try:
        info["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True, timeout=5,
        ).splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return info


def _relative(actual, expected):
    return ((actual.float() - expected).norm() / expected.norm().clamp_min(1e-30)).item()


def _correctness(recipe):
    source = nn.Linear(193, 137, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    source.weight[0, 1] = 32
    layer = fp8.Fp8Linear.from_linear(source, recipe=recipe)
    before = [tensor.clone() for tensor in layer.buffers()]
    inputs = torch.randn(65, 193, device="cuda", dtype=torch.bfloat16)
    inputs[0, 0] = 512
    gradients = torch.randn(65, 137, device="cuda", dtype=torch.bfloat16) * 1e-12
    output = layer(inputs.requires_grad_())
    dx, = torch.autograd.grad(output, inputs, gradients)
    expected, expected_dx = reference_fp8_forward_backward(
        inputs.detach(), source.weight, gradients, recipe=recipe, bias=source.bias,
    )
    unchanged = all(torch.equal(old, new) for old, new in zip(before, layer.buffers(), strict=True))
    errors = {"forward_rel_l2": _relative(output.detach(), expected), "dx_rel_l2": _relative(dx, expected_dx)}
    if not unchanged or not all(error < 0.02 for error in errors.values()):
        raise RuntimeError(f"FP8 correctness failed: {errors}, frozen_payload_unchanged={unchanged}")
    return dict(**errors, frozen_payload_unchanged=unchanged, weight_rel_l2=mxfp8_weight_errors(source.weight))


def _time_ms(run, args):
    for _ in range(args.warmup):
        run()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.repeat):
        run()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / args.repeat


def _linear(recipe, tokens, args):
    width = 4096
    source = nn.Linear(width, width, bias=False, device="cuda", dtype=torch.bfloat16)
    layer = fp8.Fp8Linear.from_linear(source, recipe=recipe)
    packed = layer.packed_weight
    dense_bytes = source.weight.nbytes
    del source
    inputs = torch.randn(tokens, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gradients = torch.randn_like(inputs)

    def total():
        return torch.autograd.grad(layer(inputs), inputs, gradients)

    torch.cuda.reset_peak_memory_stats()
    total_ms = _time_ms(total, args)
    peak = torch.cuda.max_memory_allocated()
    inputs = inputs.detach()

    def quantize():
        return fp8._quantize_input(inputs, packed, False), fp8._quantize_input(gradients, packed, True)

    quant_ms = _time_ms(quantize, args)
    transpose_ms = _time_ms(lambda: fp8._weight_matrix(packed, True), args)
    (left, scales), (dy, dy_scales) = quantize()
    right, transposed = fp8._weight_matrix(packed, False), fp8._weight_matrix(packed, True)

    def gemm():
        fp8._scaled_mm(left, right, scales, packed, False)
        fp8._scaled_mm(dy, transposed, dy_scales, packed, True)

    return dict(tokens=tokens, width=width, quant_ms=quant_ms, transpose_ms=transpose_ms,
                gemm_ms=_time_ms(gemm, args), total_ms=total_ms, peak_allocated_bytes=peak,
                packed_bytes=sum(tensor.nbytes for tensor in layer.buffers()), bf16_bytes=dense_bytes)


def _train(recipe):
    layer = fp8.Fp8Linear.from_linear(nn.Linear(256, 128, device="cuda", dtype=torch.bfloat16), recipe=recipe)
    inputs = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16)
    adapter = nn.Linear(256, 256, device="cuda", dtype=torch.float32)
    optimizer = torch.optim.SGD(adapter.parameters(), lr=0.01)
    before = adapter.weight.detach().clone()
    output = layer(adapter(inputs.float()).bfloat16())
    loss = output.float().square().mean()
    loss.backward()
    optimizer.step()
    update = (adapter.weight.detach() - before).norm()
    if not torch.isfinite(update) or update == 0:
        raise RuntimeError("Invalid synthetic adapter update")
    return dict(steps=1, loss=loss.item(), update_norm=update.item(), kind="synthetic_adapter")


def _run_recipe(recipe, args):
    supported, reason = fp8.probe_fp8_hardware_support(recipe)
    record = {"capability": dict(supported=supported, reason=reason)}
    stages = {
        "correctness": lambda: _correctness(recipe),
        "linear": lambda: [_linear(recipe, tokens, args) for tokens in args.tokens],
        "train": lambda: _train(recipe),
    }
    for name, run in stages.items():
        if name not in args.suite:
            continue
        if not supported or "error" in record:
            record[name] = {"skipped": record.get("error", reason)}
            continue
        try:
            record[name] = run()
        except Exception as error:
            record["error"] = f"{name}: {type(error).__name__}: {error}"
    return record


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(42)
    report = dict(environment=_environment(), suite=args.suite, warmup=args.warmup, repeat=args.repeat,
                  recipes={recipe: _run_recipe(recipe, args) for recipe in args.recipes})
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.json_out:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return int(any("error" in record for record in report["recipes"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
