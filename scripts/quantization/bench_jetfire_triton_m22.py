"""Jetfire M2.2 CUDA acceptance probes (run on an assigned GPU)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from functools import partial
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.quantization._jetfire_m22_helpers import bench_edge, bench_op, bench_vram
from scripts.quantization._jetfire_m22_krea import bench_krea


DEFAULT_SOURCE = REPO_ROOT / "models/diffusion_models/krea2_raw_bf16.safetensors"
DEFAULT_DATASET = REPO_ROOT / "post_image_dataset/lora"
DEFAULT_RUN_DIR = REPO_ROOT / "output/tests/jetfire_triton_m22"
BENCHMARKS = {
    "op": bench_op, "vram": bench_vram, "edge": bench_edge,
    "krea2_sub": partial(bench_krea, full=False), "krea2_full": partial(bench_krea, full=True),
}
CSV_FIELDS = (
    "benchmark", "case", "arm", "median_ms", "speedup_vs_bf16", "speedup_vs_m21",
    "baseline_allocated_mib", "peak_allocated_mib", "peak_reserved_mib", "saved_activation_bytes",
    "blocks_to_swap", "rel_l2", "cosine", "invariants_passed",
)


def _benchmarks(value):
    names = tuple(part.strip() for part in value.split(","))
    if names == ("all",):
        return tuple(BENCHMARKS)
    if any(name not in BENCHMARKS for name in names):
        raise argparse.ArgumentTypeError(f"expected all or a comma-separated list of {', '.join(BENCHMARKS)}")
    return tuple(dict.fromkeys(names))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=_benchmarks, default="all", metavar="all|op,vram,edge,krea2_sub,krea2_full")
    parser.add_argument("--device", type=torch.device, default="cuda:0")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--warmup", type=int, default=5, help="op and vram warmups")
    parser.add_argument("--iters", type=int, default=20, help="op and vram measured iterations")
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--full-bf16-swap", type=int, default=20, help="full BF16 reference only; INT8 and sub never swap")
    args = parser.parse_args(argv)
    if args.device.type != "cuda":
        parser.error("--device must be a CUDA device")
    if min(args.warmup, args.iters) < 1 or args.full_bf16_swap < 0:
        parser.error("warmup and iters must be positive; full BF16 swap must be nonnegative")
    return args


def _summary_rows(benchmark, result):
    if benchmark == "op":
        for shape in result:
            case = "x".join(str(axis) for axis in shape["shape_mkn"])
            for name, values in shape["arms"].items():
                yield {"case": case, "arm": name, **values}
                for metric, error in values["vs_fp32"].items():
                    yield {"case": f"{case}/{metric}/vs_fp32", "arm": name, **error}
    elif benchmark == "vram":
        for case in ("trainable_linear", "frozen_rank16_lora"):
            for name, values in result[case]["arms"].items():
                yield {"case": case, "arm": name, **values}
    elif benchmark == "edge":
        for name, values in result["vjp"].items():
            yield {"case": name, **values}
        for name, values in result["lora"].items():
            yield {
                "case": "rank16_lora", "arm": name, "cosine": min(values["grad_cos_by_step"]),
                "invariants_passed": values["base_unchanged"] and not values["base_grad_tensors"],
            }
    else:
        for name, values in result["arms"].items():
            yield {
                "case": f'{result["cache"]["image_tokens"]}_image_tokens', "arm": name, **values,
                "median_ms": values["steady_median_ms"], "cosine": values.get("grad_cos"),
            }


def _json_values(value):
    if isinstance(value, dict):
        return {key: _json_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_values(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _write_report(stream, report):
    text = json.dumps(_json_values(report), indent=2, allow_nan=False)
    stream.seek(0)
    stream.write(text)
    stream.truncate()
    stream.flush()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import triton

    torch.cuda.set_device(args.device if args.device.index is not None else torch.cuda.current_device())
    properties = torch.cuda.get_device_properties(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    report = {
        "gpu": properties.name, "capability": [properties.major, properties.minor],
        "gpu_total_mib": properties.total_memory / 1024**2, "torch": torch.__version__,
        "triton": triton.__version__, "cuda_build": torch.version.cuda, "seed": args.seed,
        "device": str(args.device), "benchmarks": args.benchmarks, "warmup": args.warmup, "iterations": args.iters,
        "forward_scale_format": "e8m0", "backward_scale_format": "fp32", "results": {},
    }
    args.run_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.run_dir / "jetfire_triton_m22.json"
    csv_path = args.run_dir / "jetfire_triton_m22.csv"
    passed = True
    with json_path.open("x", encoding="utf-8") as json_stream, csv_path.open("x", newline="", encoding="utf-8") as csv_stream:
        writer = csv.DictWriter(csv_stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for name in args.benchmarks:
            report["running"] = name
            _write_report(json_stream, report)
            try:
                result = BENCHMARKS[name](args)
            except Exception as exc:
                report["failure"] = {"benchmark": name, "type": type(exc).__name__, "message": str(exc)}
                _write_report(json_stream, report)
                raise
            report["results"][name] = result
            report.pop("running")
            _write_report(json_stream, report)
            writer.writerows(_json_values({"benchmark": name, **row}) for row in _summary_rows(name, result))
            csv_stream.flush()
            if isinstance(result, dict):
                passed &= result["invariants_passed"]
    print(json_path)
    print(csv_path)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
