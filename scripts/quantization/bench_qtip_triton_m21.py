"""QTIP M2.1 operator and Krea-2 LoRA acceptance probes for an assigned CUDA device."""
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

from scripts.quantization._qtip_m21_helpers import MIB, bench_op
from scripts.quantization._qtip_m21_krea import bench_krea


BENCHMARKS = {"op": bench_op, "krea2_sub": partial(bench_krea, full=False), "krea2_full": partial(bench_krea, full=True)}
CSV_FIELDS = (
    "benchmark", "case", "arm", "phase", "median_ms", "baseline_allocated_mib", "peak_allocated_mib",
    "peak_reserved_mib", "rel_l2", "cosine", "sqnr_db_vs_fp32", "speedup_vs_qtip_ref",
    "blocks_to_swap", "grad_cos", "frozen_bytes_unchanged", "invariants_passed", "skipped",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", choices=("all", *BENCHMARKS), default="all")
    parser.add_argument("--device", type=torch.device, default="cuda:0")
    parser.add_argument("--source", type=Path, default=REPO_ROOT / "models/diffusion_models/krea2_raw_bf16.safetensors")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "post_image_dataset/lora")
    parser.add_argument("--cache-dir", type=Path, help="Optional reusable safetensors cache for Viterbi payloads")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5, help="Operator warmups (reference capped separately)")
    parser.add_argument("--iters", type=int, default=20, help="Operator samples (reference capped separately)")
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args(argv)
    if args.device.type != "cuda":
        parser.error("--device must identify a CUDA device")
    if min(args.warmup, args.iters) < 1:
        parser.error("--warmup and --iters must be positive")
    if args.cache_dir is not None:
        args.cache_dir = args.cache_dir.expanduser()
    return args


def _op_rows(result):
    for case in result["cases"]:
        shape = "x".join(str(axis) for axis in case["shape_mkn"])
        for name, arm in case["arms"].items():
            identity = {"case": shape, "arm": name}
            if "skipped" in arm:
                yield identity | {"skipped": arm["skipped"]}
                continue
            for phase, metric in (("forward", "forward"), ("forward_dx", "dx")):
                yield identity | arm[phase] | arm["vs_qtip_ref"][metric] | {
                    "phase": phase, "sqnr_db_vs_fp32": arm["vs_fp32"][metric]["sqnr_db"],
                    "speedup_vs_qtip_ref": arm.get(f"speedup_vs_qtip_ref_{phase}"),
                    "invariants_passed": arm["invariants_passed"],
                }
        yield {"case": shape, "arm": "signed_wht_only", "phase": "forward"} | case["signed_wht_only"]


def _summary_rows(benchmark, result):
    if benchmark == "op":
        yield from _op_rows(result)
    else:
        for name, arm in result["arms"].items():
            yield arm | {
                "case": f'{result["cache"]["image_tokens"]}_image_tokens', "arm": name, "phase": "train",
                "median_ms": arm["steady_median_ms"],
            }


def _json_values(value):
    if isinstance(value, dict):
        return {key: _json_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_values(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _write_report(stream, report):
    stream.seek(0)
    stream.write(json.dumps(_json_values(report), indent=2, allow_nan=False) + "\n")
    stream.truncate()
    stream.flush()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import triton

    selections = tuple(BENCHMARKS) if args.benchmarks == "all" else (args.benchmarks,)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.run_dir / "qtip_triton_m21.json"
    csv_path = args.run_dir / "qtip_triton_m21.csv"
    with json_path.open("x", encoding="utf-8") as stream, csv_path.open("x", newline="", encoding="utf-8") as table:
        torch.cuda.set_device(args.device if args.device.index is not None else torch.cuda.current_device())
        torch.set_float32_matmul_precision("highest")
        props = torch.cuda.get_device_properties(args.device)
        report = {
            "gpu": props.name, "gpu_uuid": str(props.uuid), "capability": [props.major, props.minor],
            "gpu_total_mib": props.total_memory / MIB, "torch": torch.__version__, "triton": triton.__version__,
            "cuda_build": torch.version.cuda, "seed": args.seed, "device": str(args.device),
            "cache_dir": str(args.cache_dir) if args.cache_dir is not None else None,
            "benchmarks": selections, "op_warmup": args.warmup, "op_iterations": args.iters, "results": {},
        }
        writer = csv.DictWriter(table, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for name in selections:
            report["running"] = name
            _write_report(stream, report)
            try:
                result = BENCHMARKS[name](args)
            except Exception as error:
                report["failure"] = {"benchmark": name, "type": type(error).__name__, "message": str(error)}
                _write_report(stream, report)
                raise
            report["results"][name] = result
            report.pop("running")
            _write_report(stream, report)
            writer.writerows(_json_values({"benchmark": name, **row}) for row in _summary_rows(name, result))
            table.flush()
    print(json_path)
    print(csv_path)
    return int(not all(result["invariants_passed"] for result in report["results"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
