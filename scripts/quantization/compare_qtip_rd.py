"""Compare QTIP, HIGGS 2D and NF4 rate–distortion on identical weight slices."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors import SafetensorError, safe_open

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.quantization import (
    HiggsConfig, QtipConfig, QtipTrellisTensor, dequantize_qtip_trellis, quantize_qtip_trellis,
)
from library.quantization.hybrid_codecs import (
    CpuQuantizedWeight, dequantize_higgs, dequantize_nf4, quantize_higgs, quantize_nf4,
)

SCHEMA_VERSION = 1
_FLOAT_DTYPES = {"F16", "BF16", "F32", "F64"}
_NATIVE_PROJECTIONS = {
    "attn.q_proj": "attn.wq", "attn.k_proj": "attn.wk", "attn.v_proj": "attn.wv", "attn.o_proj": "attn.wo",
    "mlp.gate_proj": "mlp.gate", "mlp.up_proj": "mlp.up", "mlp.down_proj": "mlp.down",
}
WeightPayload = QtipTrellisTensor | CpuQuantizedWeight


class CodecArm(NamedTuple):
    name: str
    encode: Callable[[torch.Tensor], WeightPayload]
    decode: Callable[[WeightPayload], torch.Tensor]
    config: QtipConfig | None = None


def codec_arms(config: QtipConfig, higgs_block_size: int) -> list[CodecArm]:
    arms = []
    for bits in (2, 3, 4):
        for mode in ("1mad", "3inst"):
            variant = replace(config, bits=bits, decoder_mode=mode)
            arms.append(CodecArm(f"qtip_{bits}b_{mode}", partial(quantize_qtip_trellis, config=variant),
                                 dequantize_qtip_trellis, variant))
    higgs = partial(quantize_higgs, config=HiggsConfig(block_size=higgs_block_size))
    return [*arms, CodecArm("higgs_2d4b", higgs, dequantize_higgs), CodecArm("nf4", quantize_nf4, dequantize_nf4)]


def payload_buffers(payload: WeightPayload) -> tuple[torch.Tensor, torch.Tensor]:
    codes = payload.packed_codes if isinstance(payload, QtipTrellisTensor) else payload.codes
    return codes, payload.scales


def payload_bytes(payload: WeightPayload) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in payload_buffers(payload))


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(operation, device: torch.device):
    synchronize(device)
    start = time.perf_counter()
    result = operation()
    synchronize(device)
    return result, (time.perf_counter() - start) * 1000


@torch.no_grad()
def compare_weight(weight: torch.Tensor, arms: list[CodecArm]) -> list[dict]:
    reference = weight.to(torch.float64)
    errors = [reference.square().mean()]
    timings = []
    for arm in arms:
        payload, encode_ms = timed(partial(arm.encode, weight), weight.device)
        restored, decode_ms = timed(partial(arm.decode, payload), weight.device)
        errors.append((restored - reference).square().mean())
        timings.append((arm.name, payload_bytes(payload), encode_ms, decode_ms))
        del restored, payload
    power, *mses = torch.stack(errors).tolist()
    results = []
    for (name, size, encode_ms, decode_ms), mse in zip(timings, mses, strict=True):
        results.append({
            "codec": name,
            "mse": mse,
            "rel_l2": math.sqrt(mse / power) if power else None,
            "sqnr_db": 10 * math.log10(power / mse) if power and mse else None,
            "total_bytes": size,
            "effective_bpw": 8 * size / weight.numel(),
            "encode_ms": encode_ms,
            "decode_ms": decode_ms,
        })
    return results


def _is_float_matrix(handle, key: str) -> bool:
    sample = handle.get_slice(key)
    shape = sample.get_shape()
    return len(shape) == 2 and min(shape) > 0 and sample.get_dtype() in _FLOAT_DTYPES


def _resolve_layer(handle, keys: list[str], name: str | None) -> str:
    if name is None:
        first = next((key for key in sorted(keys) if key.endswith(".weight") and _is_float_matrix(handle, key)), None)
        if first is None:
            raise ValueError("Checkpoint has no supported floating-point 2D *.weight matrix")
        return first
    exact = name if name.endswith(".weight") else f"{name}.weight"
    native = exact
    for alias, raw in _NATIVE_PROJECTIONS.items():
        if f".{alias}.weight" in native:
            native = native.replace(f".{alias}.weight", f".{raw}.weight")
    for candidate in dict.fromkeys((exact, native)):
        if candidate in keys:
            return candidate
        matches = [key for key in keys if key.endswith(f".{candidate}")]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError(f"Ambiguous layer {name!r}: {', '.join(matches)}")
    raise ValueError(f"Layer {name!r} missing from checkpoint; pass the full *.weight key")


def load_samples(
    checkpoint: Path | None, layers: list[str | None], shape: tuple[int, int], seed: int, device: torch.device,
) -> list[tuple[dict, torch.Tensor]]:
    rows, cols = shape
    if checkpoint is None:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return [
            ({"layer": layer or "gaussian", "shape": shape, "source_shape": shape, "source_dtype": "F32"},
             torch.randn(shape, generator=generator, dtype=torch.float32).to(device))
            for layer in layers
        ]
    samples = []
    with safe_open(checkpoint.expanduser(), framework="pt", device="cpu") as handle:
        keys = handle.keys()
        for layer in layers:
            key = _resolve_layer(handle, keys, layer)
            if not _is_float_matrix(handle, key):
                raise ValueError(f"Layer {key!r} is not a supported floating-point 2D matrix")
            sample = handle.get_slice(key)
            source_shape = sample.get_shape()
            sliced = sample[:min(rows, source_shape[0]), :min(cols, source_shape[1])]
            metadata = {"layer": key, "requested_layer": layer, "shape": list(sliced.shape),
                        "source_shape": source_shape, "source_dtype": sample.get_dtype()}
            samples.append((metadata, sliced.to(device)))
    return samples


def comparison_table(results: list[dict]) -> list[str]:
    lines = [
        "| Codec | MSE | rel_l2 | SQNR (dB) | Effective bpw | Encode (ms) | Decode (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        metrics = [result[name] for name in ("mse", "rel_l2", "sqnr_db", "effective_bpw", "encode_ms", "decode_ms")]
        cells = [result["codec"], *("—" if value is None else f"{value:.6g}" for value in metrics)]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def add_comparison_args(parser: argparse.ArgumentParser, *, device: str, rows: int, cols: int) -> None:
    parser.add_argument("--device", type=torch.device, default=device, help="CPU or CUDA device, e.g. cuda:0")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path, help="Local floating-point safetensors checkpoint")
    source.add_argument("--synthetic", action="store_true", help="Use seeded Gaussian weights (also the default)")
    parser.add_argument("--rows", type=int, default=rows, help="Maximum rows per weight")
    parser.add_argument("--cols", type=int, default=cols, help="Maximum columns per weight")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--state-bits", type=int, default=8, help="Trellis register width L")
    parser.add_argument("--vector-size", type=int, choices=(1, 2), default=1, help="Scalars per trellis step V")
    parser.add_argument("--block-size", type=int, default=64, help="QTIP Hadamard block size")
    parser.add_argument("--higgs-block-size", type=int, default=64, help="HIGGS Hadamard block size")
    parser.add_argument("--seq-len", type=int, default=256, help="Trellis steps per sequence")
    parser.add_argument("--two-sided", action="store_true", help="Also rotate QTIP blocks along the row axis")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")


def comparison_setup(args: argparse.Namespace) -> tuple[QtipConfig, list[CodecArm]]:
    if min(args.rows, args.cols, args.threads) <= 0:
        raise ValueError("Rows, columns and CPU threads must be positive")
    if args.device.type not in ("cpu", "cuda"):
        raise ValueError("Expected a CPU or CUDA device")
    if args.device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment")
    torch.set_num_threads(args.threads)
    config = QtipConfig(L=args.state_bits, V=args.vector_size, hadamard_block_size=args.block_size,
                        seq_len=args.seq_len, seed=args.seed, two_sided=args.two_sided)
    return config, codec_arms(config, args.higgs_block_size)


def report_config(config: QtipConfig, higgs_block_size: int) -> dict:
    values = asdict(config)
    del values["bits"], values["decoder_mode"]
    return {**values, "higgs_block_size": higgs_block_size}


def write_json(path: Path, report: dict) -> None:
    with path.expanduser().open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_comparison_args(parser, device="cpu", rows=128, cols=512)
    parser.add_argument("--layer", help="Checkpoint layer key (default: first floating-point weight matrix)")
    parser.add_argument("--output-json", type=Path, help="Also write a new machine-readable report")
    args = parser.parse_args(argv)
    try:
        config, arms = comparison_setup(args)
        (sample, weight), = load_samples(args.checkpoint, [args.layer], (args.rows, args.cols), args.seed, args.device)
        report = {
            "schema_version": SCHEMA_VERSION, "device": str(args.device), "seed": args.seed,
            "source": str(args.checkpoint) if args.checkpoint else "synthetic",
            "threads": args.threads, "config": report_config(config, args.higgs_block_size),
            **sample, "results": compare_weight(weight, arms),
        }
        if args.output_json:
            write_json(args.output_json, report)
    except (OSError, ValueError, SafetensorError) as exc:
        parser.error(str(exc))
    print("\n".join(comparison_table(report["results"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
