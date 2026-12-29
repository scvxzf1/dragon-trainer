#!/usr/bin/env python3
"""Cache frozen MOSS Qwen3.5 text states with the effective quantization identity."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from library.log import setup_logging  # noqa: E402
from library.preprocess.adaptive_batch import batch_size_arg  # noqa: E402
from scripts.krea2.preprocess_te_cache import _cache_items, _iter_caption_sources  # noqa: E402

logger = logging.getLogger(__name__)


def run_task(row, extra, shuffle_variants=None, tag_dropout_rate=None):
    """Thin task adapter; preserve shared dataset selection and cache policy."""
    from scripts.tasks import preprocess as tasks
    from library.models.moss_image.cache_policy import validate_quantization

    shuffle = str(
        os.environ.get("CAPTION_SHUFFLE_VARIANTS", "0")
        if shuffle_variants is None
        else shuffle_variants
    )
    dropout = str(
        os.environ.get("CAPTION_TAG_DROPOUT_RATE", "0")
        if tag_dropout_rate is None
        else tag_dropout_rate
    )
    quantization = validate_quantization(
        tasks._path_overrides_value().get("moss_te_quantization", "nf4")
    )
    mp_args, extra = tasks._resolve_lowres_filter(extra)
    prefer_json_env = os.environ.get("CAPTION_PREFER_JSON")
    prefer_json = tasks._truthy(
        prefer_json_env if prefer_json_env is not None else row.get("prefer_json_caption")
    )
    source_mode = os.environ.get("CAPTION_SOURCE_MODE") or row.get("caption_source_mode")
    tasks.run([
        tasks.PY, "-m", "scripts.moss_image.preprocess_te_cache",
        "--dir", str(row.get("source_image_dir") or tasks._path("source_image_dir", "image_dataset")),
        "--cache_dir", tasks._text_cache_dir_for_row(row),
        "--qwen3", tasks._path("qwen3", "models/text_encoders/MOSS-Image/text_encoder"),
        "--batch_size", "1", "--dtype", "bfloat16",
        "--moss_te_quantization", quantization,
        # The token cap is part of the MOSS text cache identity: a cache built
        # at 4096 must not be reused by a capped tier (and vice versa).
        "--max_token_length",
        str(tasks._path_overrides_value().get("max_token_length", 4096) or 4096),
        "--caption_shuffle_variants", shuffle,
        "--caption_tag_dropout_rate", dropout,
        *tasks._keep_tokens_args_for_row(row),
        *tasks._caption_source_args(source_mode, prefer_json),
        *tasks._caption_extension_args_for_row(row),
        *(["--prefer_json_caption"] if prefer_json else []),
        *tasks._recursive_args(row), *tasks._path_pattern_args(row),
        *mp_args, *tasks._reuse_overwrite_args(row, kind="te"), *extra,
    ])


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=False, default=None)
    parser.add_argument("--cache_dir", required=False, default=None)
    parser.add_argument("--qwen3", required=True)
    parser.add_argument("--write_uncond_cache", action="store_true")
    parser.add_argument("--uncond_output", default=None)
    parser.add_argument("--batch_size", type=batch_size_arg, default=1)
    parser.add_argument("--dtype", choices=["bfloat16"], default="bfloat16")
    parser.add_argument("--moss_te_quantization", choices=["nf4", "bf16", "auto"], default="nf4")
    parser.add_argument("--max_token_length", type=int, default=4096)
    parser.add_argument("--caption_shuffle_variants", type=int, default=0)
    parser.add_argument("--caption_tag_dropout_rate", type=float, default=0.0)
    parser.add_argument("--keep_tokens", type=int, default=0)
    parser.add_argument("--keep_tokens_separator", type=str, default=None)
    parser.add_argument("--path_pattern", default="*")
    parser.add_argument("--min_pixels", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--require_cache_identity", action="store_true")
    parser.add_argument("--prefer_json_caption", action="store_true")
    parser.add_argument("--caption_source_mode", choices=["auto", "txt", "json", "captions_json"])
    parser.add_argument("--caption_extension", default=".txt")
    parser.add_argument("--recursive", action="store_true")
    args = parser.parse_args()
    if not args.write_uncond_cache and (not args.dir or not args.cache_dir):
        parser.error("--dir and --cache_dir are required unless --write_uncond_cache is set")
    if args.batch_size not in (1, "auto"):
        parser.error("MOSS text caching requires --batch_size 1 (auto resolves to 1)")
    if args.keep_tokens < 0:
        parser.error("--keep_tokens must be >= 0")
    if args.caption_shuffle_variants < 0:
        parser.error("--caption_shuffle_variants must be >= 0")
    if not 0 <= args.caption_tag_dropout_rate <= 1:
        parser.error("--caption_tag_dropout_rate must be between 0 and 1")

    from library.models.moss_image.strategy import (
        MossImageTextCache, MossImageTextEncodingStrategy, MossImageTokenizeStrategy,
    )
    from library.models.moss_image.text_encoder_runtime import load_moss_text_encoder
    from library.models.moss_image.cache_policy import effective_quantization, resolve_text_token_cap
    from library.models.moss_image.caption_dropout import resolve_moss_uncond_path, save_moss_uncond_cache

    token_cap = resolve_text_token_cap(args.max_token_length)
    tokenizer = MossImageTokenizeStrategy(args.qwen3, max_length=token_cap)
    encoder = load_moss_text_encoder(
        args.qwen3, dtype=torch.bfloat16, device="cpu", quantization=args.moss_te_quantization,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder.to(device)
    encoding_strategy = MossImageTextEncodingStrategy()
    try:
        if args.write_uncond_cache:
            eff_quant = effective_quantization(args.qwen3, args.moss_te_quantization)
            out_path = (
                Path(args.uncond_output)
                if args.uncond_output
                else resolve_moss_uncond_path(args.cache_dir or "post_image_dataset", eff_quant, token_cap)
            )
            hiddens, masks = encoding_strategy.encode_tokens(
                tokenizer, [encoder], tokenizer.tokenize([""])
            )
            length = int(masks[0].sum().item())
            save_moss_uncond_cache(
                out_path,
                hiddens[0, :length].to(dtype=torch.bfloat16),
                masks[0, :length].to(dtype=torch.bool),
                quantization=eff_quant,
                max_text_tokens=token_cap,
                encoder_path=args.qwen3,
            )
            logger.info("MOSS uncond TE cache written: %s (tokens=%d, quant=%s)", out_path, length, eff_quant)
            if not args.dir or not args.cache_dir:
                return
        data_dir, cache_dir = Path(args.dir), Path(args.cache_dir)
        items = list(_iter_caption_sources(
            data_dir, recursive=args.recursive, path_pattern=args.path_pattern,
            min_pixels=max(0, args.min_pixels), prefer_json_caption=args.prefer_json_caption,
            caption_source_mode=args.caption_source_mode, caption_extension=args.caption_extension,
        ))
        caching = MossImageTextCache(
            True, 1, False, quantization=args.moss_te_quantization,
            max_text_tokens=token_cap, encoder_path=args.qwen3,
            require_cache_identity=args.require_cache_identity,
        )
        written, skipped = _cache_items(
            items, data_dir=data_dir, cache_dir=cache_dir, batch_size=1,
            caption_shuffle_variants=args.caption_shuffle_variants,
            caption_tag_dropout_rate=args.caption_tag_dropout_rate,
            overwrite=args.overwrite, keep_tokens=args.keep_tokens,
            keep_tokens_separator=args.keep_tokens_separator, caching_strategy=caching,
            tokenize_strategy=tokenizer, encoding_strategy=encoding_strategy,
            text_encoder=encoder,
        )
        logger.info("MOSS TE caching complete: %d written, %d reused", written, skipped)
    finally:
        encoder.to("cpu")


if __name__ == "__main__":
    main()
