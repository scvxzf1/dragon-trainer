"""CLI entrypoint for five-family cache sidecar health audit and governed cleanup."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from library.datasets.cache_governance import (
    CLEANABLE_STATUSES,
    apply_cache_cleanup_plan,
    audit_cache_directory,
    build_cache_cleanup_plan,
)
from library.models.moss_image.cache_policy import MOSS_CACHE_QUANTIZATIONS


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit five-family preprocess caches and safely plan/apply non-active sidecar cleanup."
    )
    parser.add_argument("--cache_dir", required=True, help="Directory holding preprocessed cache sidecars")
    parser.add_argument("--model_family", default="anima", help="Active model family")
    parser.add_argument("--image_dir", default=None, help="Optional source image directory for orphan detection")
    parser.add_argument("--moss_te_quantization", default="nf4", choices=MOSS_CACHE_QUANTIZATIONS, help="Expected MOSS TE cache identity")
    parser.add_argument("--moss_max_token_length", type=int, default=None, help="Expected MOSS TE max_text_tokens")
    parser.add_argument("--plan_cleanup", action="store_true", help="Print dry-run cleanup plan + plan_revision")
    parser.add_argument("--apply", action="store_true", help="Execute cleanup plan (requires --confirm and --plan_revision)")
    parser.add_argument("--confirm", action="store_true", help="Explicit confirmation required with --apply")
    parser.add_argument("--plan_revision", default=None, help="Exact plan_revision from --plan_cleanup")
    parser.add_argument(
        "--categories",
        default="foreign_family,orphan_no_image,schema_drifted",
        help="Comma-separated cleanup categories (default: foreign_family,orphan_no_image,schema_drifted)",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    return parser


def _parse_categories(raw: str) -> list[str]:
    cats = [item.strip() for item in str(raw or "").split(",") if item.strip()]
    if not cats:
        raise ValueError(f"categories must not be empty; allowed: {sorted(CLEANABLE_STATUSES)}")
    return cats


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    categories = _parse_categories(args.categories)

    if args.apply:
        if not args.confirm or not args.plan_revision:
            parser.error("--apply requires both --confirm and --plan_revision")
        preview = build_cache_cleanup_plan(
            args.cache_dir,
            active_family=args.model_family,
            categories=categories,
            image_dir=args.image_dir,
            moss_te_quantization=args.moss_te_quantization,
            moss_max_token_length=args.moss_max_token_length,
        )
        result = apply_cache_cleanup_plan(
            args.cache_dir,
            active_family=args.model_family,
            categories=categories,
            plan_revision=args.plan_revision,
            expected_items=preview["expected_items"],
            confirmed=True,
            image_dir=args.image_dir,
            moss_te_quantization=args.moss_te_quantization,
            moss_max_token_length=args.moss_max_token_length,
        )
    elif args.plan_cleanup:
        result = build_cache_cleanup_plan(
            args.cache_dir,
            active_family=args.model_family,
            categories=categories,
            image_dir=args.image_dir,
            moss_te_quantization=args.moss_te_quantization,
            moss_max_token_length=args.moss_max_token_length,
        )
    else:
        result = audit_cache_directory(
            args.cache_dir,
            active_family=args.model_family,
            image_dir=args.image_dir,
            moss_te_quantization=args.moss_te_quantization,
            moss_max_token_length=args.moss_max_token_length,
        )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
