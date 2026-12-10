"""Compare CPU static mixed-BF16 NF4 and HIGGS plans under one protection budget."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.models.family_registry import MODEL_FAMILY_REGISTRY
from library.quantization import HiggsConfig, HybridWeightSource, compare_hybrid_rd
from library.quantization.aqlora import (
    AQLORA_BUDGET_MODES,
    AQLORA_METRICS,
    AQLORA_SCOPES,
)
from library.quantization.hybrid_scorer import linear_weight_module
from library.quantization.policy import static_mlp_spec, static_scope_candidates

_SOURCE_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})
_CHECKPOINT_PREFIXES = ("", "net.", "model.diffusion_model.", "diffusion_model.", "transformer.", "model.")


def synthetic_fixture(family: str = "krea2_raw") -> dict[str, torch.Tensor]:
    """Generate repeatable projection matrices with distinct Attention/MLP distributions."""
    generator = torch.Generator(device="cpu").manual_seed(20261210)
    root = MODEL_FAMILY_REGISTRY[family].topology.block_container
    mlp_path, mlp_names = static_mlp_spec(family)
    weights = {}
    for block in range(4):
        for projection in ("attn.q_proj", "attn.o_proj"):
            matrix = torch.randn(8, 1024, device="cpu", generator=generator) * 0.02
            weights[f"{root}.{block}.{projection}.weight"] = matrix.to(torch.bfloat16)
        for projection in mlp_names[:2]:
            matrix = torch.randn(8, 1024, device="cpu", generator=generator) * 0.02 + 0.003
            matrix[:, ::64] = 0.105
            weights[f"{root}.{block}.{mlp_path}.{projection}.weight"] = matrix.to(torch.bfloat16)
    for module in ("first", "last.linear", "tmlp.0", "tmlp.2", "tproj.1"):
        matrix = torch.randn(8, 1024, device="cpu", generator=generator) * 0.02
        weights[f"{module}.weight"] = matrix.to(torch.bfloat16)
    return weights


def _checkpoint_inventory(handle) -> dict[str, tuple[tuple[int, int], str]]:
    inventory = {}
    tensor_keys = handle.keys()
    for key in tensor_keys:
        if linear_weight_module(key) is None:
            continue
        entry = handle.get_slice(key)
        shape = entry.get_shape()
        dtype = entry.get_dtype()
        if len(shape) == 2 and all(dim > 0 for dim in shape) and dtype in _SOURCE_DTYPES:
            inventory[key] = (tuple(shape), dtype)
    return inventory


def _prefixed_inventory(inventory: dict, prefix: str) -> dict:
    return {
        module: entry for key, entry in inventory.items()
        if (module := linear_weight_module(key, prefix)) is not None
    }


def _checkpoint_source(handle, family: str, prefix: str | None) -> HybridWeightSource:
    inventory = _checkpoint_inventory(handle)
    if prefix is None:
        options = [
            candidate for candidate in _CHECKPOINT_PREFIXES
            if static_scope_candidates(_prefixed_inventory(inventory, candidate), family, "main-blocks")
        ]
        if len(options) != 1:
            raise ValueError("Cannot uniquely identify the DiT prefix; specify --family and --prefix")
        prefix = options[0]
    if prefix and not prefix.endswith("."):
        raise ValueError("--prefix must be empty or end with a dot")
    entries = _prefixed_inventory(inventory, prefix)
    return HybridWeightSource(
        {name: shape for name, (shape, _) in entries.items()},
        lambda name: handle.get_tensor(f"{prefix}{name}.weight"),
        frozenset(name for name, (_, dtype) in entries.items() if dtype == "BF16"),
    )


def _run_comparison(args: argparse.Namespace) -> dict:
    options = {
        "family": args.family,
        "scope": args.scope,
        "metric": args.metric,
        "budget_mode": args.budget_mode,
        "keep_bf16_ratio": args.keep_bf16_ratio,
    }
    config = HiggsConfig(block_size=args.higgs_block_size)
    if args.synthetic_fixture:
        if args.prefix is not None:
            raise ValueError("--prefix is only for --checkpoint")
        source = "synthetic-fixture"
        plans = compare_hybrid_rd(synthetic_fixture(args.family), **options, alpha_attn=args.alpha_attn,
                                  higgs_config=config)
    else:
        checkpoint = args.checkpoint.expanduser()
        source = str(checkpoint)
        with safe_open(source, framework="pt", device="cpu") as handle:
            weights = _checkpoint_source(handle, args.family, args.prefix)
            plans = compare_hybrid_rd(weights, **options, alpha_attn=args.alpha_attn, higgs_config=config)
    return {"source": source, **options, "results": [plan.to_report_dict() for plan in plans]}


def _cell(value: float | None, spec: str = ".6g") -> str:
    return format(value, spec) if value is not None else "—"


def _markdown_report(report: dict) -> str:
    rows = [
        f"BF16 budget: `{report['budget_mode']}` = {report['keep_bf16_ratio']:.1%} of `{report['scope']}` candidates.",
        "",
        ("| Format | alpha_attn | Effective bpw | Est. bytes | Overall rel_l2 | Overall MSE | "
         "Attention rel_l2 | Attention MSE | MLP rel_l2 | MLP MSE | BF16 Attention share |"),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in report["results"]:
        errors = [
            _cell(arm["metrics"][group][metric])
            for group in ("overall", "attention", "mlp")
            for metric in ("mean_rel_l2", "mean_mse")
        ]
        cells = [
            arm["quant_format"], _cell(arm["alpha_attn"]), _cell(arm["effective_bpw"]), str(arm["estimated_bytes"]),
            *errors, _cell(arm["bf16_attention_fraction"], ".1%"),
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Path to a local DiT safetensors checkpoint")
    source.add_argument("--synthetic-fixture", action="store_true", help="Use a deterministic small DiT fixture")
    parser.add_argument("--family", choices=tuple(MODEL_FAMILY_REGISTRY), default="krea2_raw")
    parser.add_argument("--prefix", help="Checkpoint key prefix (autodetected by default)")
    parser.add_argument("--scope", choices=AQLORA_SCOPES, default="main-blocks")
    parser.add_argument("--metric", choices=AQLORA_METRICS, default="rel_l2")
    parser.add_argument("--budget-mode", choices=AQLORA_BUDGET_MODES, default="param_ratio")
    parser.add_argument("--keep-bf16-ratio", type=float, default=0.25)
    parser.add_argument("--alpha-attn", type=float, default=2.0, help="Attention multiplier (>1) for the weighted arms")
    parser.add_argument("--higgs-block-size", type=int, default=HiggsConfig().block_size)
    parser.add_argument("--threads", type=int, default=1, help="Number of PyTorch CPU threads")
    parser.add_argument("--output-json", type=Path, help="Also write the machine-readable report")
    return parser


def _same_file(first: Path, second: Path) -> bool:
    first, second = first.expanduser(), second.expanduser()
    return first.resolve() == second.resolve() or (
        first.is_file() and second.is_file() and first.samefile(second)
    )


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.threads <= 0:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        if args.checkpoint is not None and args.output_json is not None and _same_file(args.checkpoint, args.output_json):
            raise ValueError("--output-json must not overwrite --checkpoint")
        report = _run_comparison(args)
        if args.output_json is not None:
            args.output_json.expanduser().write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, SafetensorError) as exc:
        parser.error(str(exc))
    print(_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
