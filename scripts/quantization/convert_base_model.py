"""Unified CLI for QTIP 1MAD and mixed NF4 base exports."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.quantization.base_export import (
    BASE_QUANT_FORMATS,
    get_base_quant_catalog,
    validate_base_quant_request,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-catalog", action="store_true")
    parser.add_argument("--format", choices=BASE_QUANT_FORMATS)
    parser.add_argument("--action", choices=("plan", "convert", "verify"), default="convert")
    parser.add_argument("--family")
    parser.add_argument("--source")
    parser.add_argument("--output")
    parser.add_argument("--report-json")
    parser.add_argument("--bits", type=int)
    parser.add_argument("--L", type=int)
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--encoder-mode")
    parser.add_argument("--scale-refit-iters", type=int)
    parser.add_argument("--hessian-damp", type=float)
    parser.add_argument("--hessian-dir")
    parser.add_argument("--cache-dir")
    parser.add_argument("--score-quant-format")
    parser.add_argument("--alpha-attn", type=float)
    parser.add_argument("--policy")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--interop-threads", type=int)
    parser.add_argument("--aqlora-scope")
    parser.add_argument("--aqlora-metric")
    parser.add_argument("--aqlora-budget-mode")
    parser.add_argument("--keep-bf16-ratio", type=float)
    parser.add_argument("--score-device")
    parser.add_argument("--quantize-device")
    args = parser.parse_args(argv)
    if args.print_catalog:
        print(json.dumps(get_base_quant_catalog(), ensure_ascii=False, sort_keys=True))
        return
    if not args.format or not args.family:
        parser.error("--format and --family are required unless --print-catalog is used")
    params = {key: value for key, value in vars(args).items() if key not in {
        "print_catalog", "format", "action", "family", "source", "output", "report_json"
    } and value is not None}
    try:
        values = validate_base_quant_request(
            fmt=args.format, action=args.action, family=args.family,
            source=args.source, output=args.output, params=params,
        )
        if args.format == "qtip_1mad":
            from scripts.quantization import convert_qtip_1mad as converter
            if args.action == "verify":
                result = converter.verify(family=args.family, output=args.output, source=args.source)
            else:
                convert_params = {k: values.get(k) for k in ("bits", "L", "seq_len", "seed", "threads", "interop_threads", "encoder_mode", "scale_refit_iters", "hessian_damp", "hessian_dir", "cache_dir", "score_quant_format", "alpha_attn", "aqlora_scope", "aqlora_metric", "aqlora_budget_mode", "keep_bf16_ratio", "score_device", "quantize_device") if values.get(k) is not None}
                result = converter.convert(family=args.family, source=args.source, output=args.output, report_json=args.report_json, plan_only=args.action == "plan", **convert_params)
        else:
            from scripts.quantization import convert_mixed_nf4 as converter
            if args.action == "verify":
                result = converter.verify(family=args.family, output=args.output, source=args.source)
            else:
                convert_params = {k: values.get(k) for k in ("policy", "threads", "interop_threads", "keep_bf16_ratio", "aqlora_scope", "aqlora_metric", "aqlora_budget_mode", "score_device", "quantize_device") if values.get(k) is not None}
                result = converter.convert(family=args.family, source=args.source, output=args.output, report_json=args.report_json, plan_only=args.action == "plan", **convert_params)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
