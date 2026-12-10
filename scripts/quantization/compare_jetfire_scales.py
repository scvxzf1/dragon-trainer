"""Compare Jetfire-style block scales and linear gradients on deterministic CPU inputs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.quantization import (
    BlockInt8Tensor,
    dequantize_block_int8_2d,
    estimate_block_int8_bytes,
    jetfire_linear,
    quantize_block_int8_2d,
)


_SCALE_FORMATS = ("fp16", "e8m0", "fp32")
_MODES = ("forward_int8_backward_bf16", "bidirectional_int8")
_BLOCK_SIZE = 32
_SEED = 20261210


def _errors(actual: torch.Tensor, reference: torch.Tensor) -> dict:
    actual, reference = actual.double().flatten(), reference.double().flatten()
    actual_norm = actual.norm().item()
    reference_norm = reference.norm().item()
    return {
        "rel_l2": (actual - reference).norm().item() / reference_norm,
        "cosine": actual.dot(reference).item() / (actual_norm * reference_norm) if actual_norm else None,
    }


def _reconstruction_row(
    case: str, original: torch.Tensor, packed: BlockInt8Tensor, scale_format: str,
    unaffected: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict:
    restored = dequantize_block_int8_2d(packed)
    estimate = estimate_block_int8_bytes(tuple(original.shape), scale_format=scale_format)
    other_delta = None
    if unaffected is not None:
        mask, baseline = unaffected
        other_delta = (restored[mask] - baseline[mask]).abs().max().item()
    return {
        "case": case, "scale_format": scale_format, **_errors(restored, original),
        "zero_scale_blocks": (packed.scales == 0).sum().item(),
        "total_blocks": packed.scales.numel(),
        "max_unaffected_block_delta": other_delta,
        "packed_bytes": estimate.packed_bytes,
        "bf16_bytes": estimate.bf16_bytes,
    }


def _reconstruction_rows(matrix: torch.Tensor, gradients: dict[str, torch.Tensor]) -> list[dict]:
    outlier = matrix.clone()
    outlier[0, 0] = 100 * matrix[:_BLOCK_SIZE, :_BLOCK_SIZE].abs().amax()
    other_blocks = torch.ones_like(matrix, dtype=torch.bool)
    other_blocks[:_BLOCK_SIZE, :_BLOCK_SIZE] = False
    rows = []
    for scale_format in _SCALE_FORMATS:
        normal = quantize_block_int8_2d(matrix, scale_format=scale_format)
        rows.append(_reconstruction_row("normal", matrix, normal, scale_format))
        for case, original in gradients.items():
            packed = quantize_block_int8_2d(original, scale_format=scale_format)
            rows.append(_reconstruction_row(case, original, packed, scale_format))
        packed_outlier = quantize_block_int8_2d(outlier, scale_format=scale_format)
        unaffected = (other_blocks, dequantize_block_int8_2d(normal))
        rows.append(_reconstruction_row("outlier_100x", outlier, packed_outlier, scale_format, unaffected))
    return rows


def _linear_row(
    activation: torch.Tensor, weight: torch.Tensor, grad: torch.Tensor, mode: str, scale_format: str,
) -> dict:
    activation = activation.detach().requires_grad_()
    weight = weight.detach().requires_grad_()
    saved_bytes = []

    def record(tensor: torch.Tensor) -> torch.Tensor:
        saved_bytes.append(tensor.untyped_storage().nbytes())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        output = jetfire_linear(activation, weight, mode=mode, scale_format=scale_format)
    grad_x, grad_weight = torch.autograd.grad(output, (activation, weight), grad)
    x_codes, x_scales, weight_codes, weight_scales = saved_bytes
    return {
        "mode": mode, "scale_format": scale_format,
        "dx": _errors(grad_x, grad @ weight.detach()),
        "dw": _errors(grad_weight, grad.T @ activation.detach()),
        "saved_activation_bytes": x_codes + x_scales,
        "saved_weight_bytes": weight_codes + weight_scales,
        "bf16_activation_bytes": activation.numel() * 2,
        "bf16_weight_bytes": weight.numel() * 2,
    }


def _run_comparison() -> dict:
    generator = torch.Generator(device="cpu").manual_seed(_SEED)
    activation = torch.randn(93, 125, generator=generator, device="cpu")
    weight = torch.randn(61, 125, generator=generator, device="cpu")
    grad = torch.randn(activation.shape[0], weight.shape[0], generator=generator, device="cpu")
    unit_peak_grad = grad / grad.abs().max()
    tiny_gradients = {f"dy_{peak:.0e}": unit_peak_grad * peak for peak in (1e-9, 1e-8, 1e-7)}
    return {
        "device": "cpu", "seed": _SEED, "block_size": _BLOCK_SIZE,
        "activation_shape": list(activation.shape), "weight_shape": list(weight.shape),
        "reconstruction": _reconstruction_rows(activation, tiny_gradients),
        "autograd": [
            {"case": case, **_linear_row(activation, weight, dy, mode, scale_format)}
            for case, dy in {"normal": grad, **tiny_gradients}.items()
            for mode in _MODES
            for scale_format in _SCALE_FORMATS
        ],
    }


def _cell(value: float | None) -> str:
    return "—" if value is None else f"{value:.7g}"


def _markdown_report(report: dict) -> str:
    lines = [
        "## CPU block reconstruction",
        "",
        f"Fixture: X={report['activation_shape']}, W={report['weight_shape']}, block size={report['block_size']}.",
        "",
        "| Case | Scale | Rel. L2 | Cosine | Zero scale blocks | Unaffected block max Δ | Packed / BF16 bytes |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["reconstruction"]:
        lines.append(
            f"| {row['case']} | {row['scale_format']} | {_cell(row['rel_l2'])} | {_cell(row['cosine'])} "
            f"| {row['zero_scale_blocks']}/{row['total_blocks']} | {_cell(row['max_unaffected_block_delta'])} "
            f"| {row['packed_bytes']}/{row['bf16_bytes']} |"
        )
    lines.extend([
        "",
        "## CPU linear autograd",
        "",
        "| dY case | Mode | Scale | dX rel. L2 | dX cosine | dW rel. L2 | dW cosine | Saved X / BF16 bytes |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in report["autograd"]:
        lines.append(
            f"| {row['case']} | {row['mode']} | {row['scale_format']} "
            f"| {_cell(row['dx']['rel_l2'])} | {_cell(row['dx']['cosine'])} "
            f"| {_cell(row['dw']['rel_l2'])} | {_cell(row['dw']['cosine'])} "
            f"| {row['saved_activation_bytes']}/{row['bf16_activation_bytes']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", type=Path, help="Also write the machine-readable report")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    report = _run_comparison()
    if args.output_json is not None:
        try:
            args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        except OSError as exc:
            parser.error(str(exc))
    print(_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
