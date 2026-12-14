"""Collect offline QTIP Hessians from calibration sidecars or deterministic synthetic inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.quantization.base_export import apply_cpu_thread_config
from library.quantization.qtip_format import QTIP_RUNTIME_FAMILIES
from library.quantization.qtip_hessian_collect import collect_qtip_hessian
from scripts.quantization.convert_qtip_1mad import (
    SUPPORTED_FAMILIES,
    _load_source_model,
    _validate_ordinary_safetensors,
    _validate_source_path,
)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=SUPPORTED_FAMILIES)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=("diag_h", "block_ldlq"), default="diag_h")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--num-samples", type=int, default=12)
    parser.add_argument("--timesteps", default="0.2,0.5,0.8")
    parser.add_argument("--aqlora-scope", default="main-blocks")
    parser.add_argument("--module-filter", action="append", default=None)
    parser.add_argument("--max-modules-per-pass", type=int, default=0)
    parser.add_argument("--bits", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--L", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--interop-threads", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--acc-device", default="cpu")
    parser.add_argument("--dtype", choices=("bf16",), default="bf16")
    parser.add_argument(
        "--stream-blocks",
        action="store_true",
        help="Stream main transformer blocks between CPU and --device one block at a time to fit large models in 20 GiB VRAM.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report-json", default=None)
    args = parser.parse_args(argv)
    if args.family not in QTIP_RUNTIME_FAMILIES:
        parser.error(f"unsupported family: {args.family}")
    source = Path(args.source).expanduser()
    files = _validate_source_path(args.family, source)
    _validate_ordinary_safetensors(files)
    apply_cpu_thread_config(args.threads, args.interop_threads)
    dtype = torch.bfloat16
    model = _load_source_model(args.family, source, dtype)
    result = collect_qtip_hessian(
        model=model,
        family=args.family,
        output_dir=args.output_dir,
        mode=args.mode,
        cache_dir=args.cache_dir,
        synthetic=args.synthetic,
        num_samples=args.num_samples,
        timesteps=args.timesteps,
        aqlora_scope=args.aqlora_scope,
        module_filter=args.module_filter,
        max_modules_per_pass=args.max_modules_per_pass,
        bits=args.bits,
        L=args.L,
        seq_len=args.seq_len,
        seed=args.seed,
        device=args.device,
        acc_device=args.acc_device,
        dtype=dtype,
        stream_blocks=args.stream_blocks,
        resume=args.resume,
        dry_run=args.dry_run,
    )
    if args.report_json:
        report = Path(args.report_json).expanduser()
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
