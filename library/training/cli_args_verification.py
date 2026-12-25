"""Training CLI checks and dataset / saving argument groups.

Resolve shared dependencies through cli_args at call time so patches on
the original module still apply without a circular import at startup.
"""

from __future__ import annotations

import argparse


def get_sanitized_config_or_none(args: argparse.Namespace):
    if not args.log_config:
        return None

    sensitive_args = ["wandb_api_key", "huggingface_token"]
    sensitive_path_args = [
        "pretrained_model_name_or_path",
        "vae",
        "tokenizer_cache_dir",
        "train_data_dir",
        "conditioning_data_dir",
        "reg_data_dir",
        "output_dir",
        "logging_dir",
    ]
    filtered_args = {}
    for k, v in vars(args).items():
        if k not in sensitive_args + sensitive_path_args:
            if (
                v is None
                or isinstance(v, bool)
                or isinstance(v, str)
                or isinstance(v, float)
                or isinstance(v, int)
            ):
                filtered_args[k] = v
            elif isinstance(v, list):
                filtered_args[k] = f"{v}"
            elif isinstance(v, object):
                filtered_args[k] = f"{v}"

    return filtered_args


def verify_command_line_training_args(args: argparse.Namespace):
    from library.training import cli_args

    wandb_enabled = args.log_with is not None and args.log_with != "tensorboard"
    if not wandb_enabled:
        return

    sensitive_args = ["wandb_api_key", "huggingface_token"]
    sensitive_path_args = [
        "pretrained_model_name_or_path",
        "vae",
        "tokenizer_cache_dir",
        "train_data_dir",
        "conditioning_data_dir",
        "reg_data_dir",
        "output_dir",
        "logging_dir",
    ]

    for arg in sensitive_args:
        if getattr(args, arg, None) is not None:
            cli_args.logger.warning(
                f"wandb is enabled, but option `{arg}` is included in the command line. It is recommended to move it to the `.toml` file."
            )

    for arg in sensitive_path_args:
        if getattr(args, arg, None) is not None and cli_args.os.path.isabs(getattr(args, arg)):
            cli_args.logger.info(
                f"wandb is enabled, but option `{arg}` is included in the command line and it is an absolute path. It is recommended to move it to the `.toml` file or use relative path."
            )

    if getattr(args, "config_file", None) is not None:
        cli_args.logger.info(
            "wandb is enabled, but option `config_file` is included in the command line. Please be careful about the information included in the path."
        )

    if (
        args.huggingface_repo_id is not None
        and args.huggingface_repo_visibility != "public"
    ):
        cli_args.logger.info(
            "wandb is enabled, but option huggingface_repo_id is included in the command line and huggingface_repo_visibility is not 'public'. It is recommended to move it to the `.toml` file."
        )


def enable_high_vram(args: argparse.Namespace):
    from library.training import cli_args

    if args.highvram:
        cli_args.logger.info("highvram is enabled")
        cli_args._datasets_base.enable_high_vram()


def verify_training_args(args: argparse.Namespace):
    from library.models.qwen_image_2_1.preview_memory import validate_config
    from library.training import cli_args

    validate_config(args)
    cli_args.enable_high_vram(args)

    if getattr(args, "blocks_to_swap", None) is not None and args.blocks_to_swap < 0:
        raise ValueError("blocks_to_swap must be greater than or equal to 0")

    if args.v2 and args.clip_skip is not None:
        cli_args.logger.warning("v2 with clip_skip will be unexpected")

    # Expand the two semantic cache knobs into the legacy internal flags that
    # the dataset / strategy / metadata code still reads. `use_vae_cache` and
    # `use_text_cache` are the only config-facing surface; disk caching is the
    # only supported mode (RAM-only was never used), so the `_to_disk` siblings
    # always track their base flag. The old keys survive as schema aliases
    # (see library/config/schema.py) so pre-existing configs still resolve.
    args.cache_latents = args.cache_latents_to_disk = bool(args.use_vae_cache)
    args.cache_text_encoder_outputs = args.cache_text_encoder_outputs_to_disk = bool(
        args.use_text_cache
    )

    from library.training.regularization_compat import validate_no_dataset_regularization

    reg_issues = validate_no_dataset_regularization(args)
    if reg_issues:
        raise ValueError(reg_issues[0].cli_message)

    if args.adaptive_noise_scale is not None and args.noise_offset is None:
        raise ValueError("adaptive_noise_scale requires noise_offset")

    if args.scale_v_pred_loss_like_noise_pred and not args.v_parameterization:
        raise ValueError(
            "scale_v_pred_loss_like_noise_pred can be enabled only with v_parameterization"
        )

    if args.v_pred_like_loss and args.v_parameterization:
        raise ValueError("v_pred_like_loss cannot be enabled with v_parameterization")

    if args.zero_terminal_snr and not args.v_parameterization:
        cli_args.logger.warning(
            "zero_terminal_snr is enabled, but v_parameterization is not enabled. training will be unexpected"
        )

    if args.sample_every_n_epochs is not None and args.sample_every_n_epochs <= 0:
        cli_args.logger.warning(
            "sample_every_n_epochs is less than or equal to 0, so it will be disabled"
        )
        args.sample_every_n_epochs = None

    if args.sample_every_n_steps is not None and args.sample_every_n_steps <= 0:
        cli_args.logger.warning(
            "sample_every_n_steps is less than or equal to 0, so it will be disabled"
        )
        args.sample_every_n_steps = None

    from library.training.validation_pacing import normalize_validation_pacing_args

    normalize_validation_pacing_args(args)


def add_dataset_arguments(  # guard-ok: Keep the existing argparse declarations together in their original order.
    parser: argparse.ArgumentParser,
    support_dreambooth: bool,
    support_caption: bool,
    support_caption_dropout: bool,
):
    from library.training import cli_args

    parser.add_argument(
        "--train_data_dir", type=str, default=None, help="directory for train images"
    )
    parser.add_argument(
        "--cache_info",
        action="store_true",
        help="cache meta information for faster dataset loading",
    )
    parser.add_argument(
        "--caption_separator", type=str, default=",", help="separator for caption"
    )
    parser.add_argument(
        "--caption_extension",
        type=str,
        default=".caption",
        help="extension of caption files",
    )
    parser.add_argument(
        "--caption_extention",
        type=str,
        default=None,
        help="extension of caption files (backward compatibility)",
    )
    parser.add_argument(
        "--keep_tokens",
        type=int,
        default=0,
        help="keep heading N tokens when shuffling caption tokens",
    )
    parser.add_argument(
        "--keep_tokens_separator",
        type=str,
        default="",
        help="A custom separator to divide the caption into fixed and flexible parts.",
    )
    parser.add_argument(
        "--secondary_separator",
        type=str,
        default=None,
        help="a secondary separator for caption.",
    )
    parser.add_argument(
        "--enable_wildcard", action="store_true", help="enable wildcard for caption"
    )
    parser.add_argument(
        "--caption_prefix", type=str, default=None, help="prefix for caption text"
    )
    parser.add_argument(
        "--caption_suffix", type=str, default=None, help="suffix for caption text"
    )
    parser.add_argument(
        "--color_aug", action="store_true", help="enable weak color augmentation"
    )
    parser.add_argument(
        "--flip_aug", action="store_true", help="enable horizontal flip augmentation"
    )
    parser.add_argument(
        "--face_crop_aug_range",
        type=str,
        default=None,
        help="enable face-centered crop augmentation and its range (e.g. 2.0,4.0)",
    )
    parser.add_argument("--random_crop", action="store_true", help="enable random crop")
    parser.add_argument(
        "--multigpu_startup_probe",
        action="store_true",
        default=False,
        help="Multi-process only (opt-in, default off): run one tiny collective "
        "right after the accelerator is built, so a broken transport fails "
        "loudly instead of hanging inside the first gradient bucket. A failed "
        "probe aborts the run; it never downgrades to a single card.",
    )
    parser.add_argument(
        "--multigpu_seedable_sampler",
        action="store_true",
        default=False,
        help="Validation only (opt-in, default off): pass "
        "DataLoaderConfiguration(use_seedable_sampler=True, data_seed=<seed>) so a "
        "single-worker and a multi-worker run shuffle into the same permutation. "
        "Required for the single-vs-dual per-sample comparison; it changes the "
        "sample order of the run that enables it.",
    )
    parser.add_argument(
        "--debug_dataset",
        action="store_true",
        help="show images for debugging (do not train)",
    )
    parser.add_argument(
        "--use_vae_cache",
        action=cli_args.argparse.BooleanOptionalAction,
        default=True,
        help="Cache VAE-encoded latents to disk and read them during training. "
        "Set false for live VAE encoding (e.g. IP-Adapter live mode, where "
        "batch['images'] carries the raw reference). Subsumes the legacy "
        "cache_latents{,_to_disk} pair.",
    )
    parser.add_argument(
        "--vae_batch_size", type=int, default=1, help="batch size for caching latents"
    )
    parser.add_argument(
        "--skip_cache_check",
        action="store_true",
        help="skip the content validation of cache",
    )
    parser.add_argument(
        "--require_cache_identity",
        action="store_true",
        help=(
            "Treat preprocessed sidecars without a cache-identity stamp as "
            "stale and refuse them, instead of reusing them silently. Sidecars "
            "stamped with different text-encoder / VAE / tokenizer weights are "
            "always rejected. Re-run preprocessing (or pass --overwrite to the "
            "preprocess task) to stamp and rebuild."
        ),
    )
    parser.add_argument(
        "--resize_interpolation",
        type=str,
        default=None,
        choices=[
            "lanczos",
            "nearest",
            "bilinear",
            "linear",
            "bicubic",
            "cubic",
            "area",
        ],
        help="Resize interpolation",
    )
    parser.add_argument(
        "--token_warmup_min", type=int, default=1, help="start learning at N tags"
    )
    parser.add_argument(
        "--token_warmup_step",
        type=float,
        default=0,
        help="tag length reaches maximum on N steps",
    )
    parser.add_argument(
        "--alpha_mask",
        action="store_true",
        help="use alpha channel as mask for training",
    )
    parser.add_argument(
        "--dataset_class",
        type=str,
        default=None,
        help="dataset class for arbitrary dataset (package.module.Class)",
    )
    parser.add_argument(
        "--sample_ratio",
        type=float,
        default=None,
        help=(
            "Global override applied to every subset's sample_ratio (0<r≤1). "
            "Unset = use each subset's own value. Exposed here so presets like "
            "`[half]` can propagate a single value across the dataset blueprint."
        ),
    )
    parser.add_argument(
        "--path_pattern",
        type=str,
        default=None,
        help=(
            "fnmatch glob applied to each image's path relative to its "
            "subset's image_dir. `|` separates alternatives — e.g. "
            "`char_a/*` keeps only the char_a/ subfolder, "
            "`char_a/*|char_b/*` keeps either. Unset / `*` = use everything. "
            "Validation and image-count thresholds honour the filtered pool."
        ),
    )

    if support_caption_dropout:
        parser.add_argument(
            "--caption_dropout_rate",
            type=float,
            default=0.0,
            help="Rate out dropout caption(0.0~1.0)",
        )
        parser.add_argument(
            "--caption_dropout_every_n_epochs",
            type=int,
            default=0,
            help="Dropout all captions every N epochs",
        )
        parser.add_argument(
            "--caption_tag_dropout_rate",
            type=float,
            default=0.0,
            help="Rate out dropout comma separated tokens(0.0~1.0)",
        )

    if support_dreambooth:
        parser.add_argument(
            "--reg_data_dir",
            type=str,
            default=None,
            help="directory for regularization images",
        )

    if support_caption:
        parser.add_argument(
            "--in_json", type=str, default=None, help="json metadata for dataset"
        )
        parser.add_argument(
            "--dataset_repeats",
            type=int,
            default=1,
            help="repeat dataset when training with captions",
        )


def add_sd_saving_arguments(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--save_model_as",
        type=str,
        default="safetensors",
        choices=[None, "ckpt", "pt", "safetensors"],
        help="format to save the model (default is .safetensors)",
    )
    parser.add_argument(
        "--use_safetensors", action="store_true", help="use safetensors format to save"
    )
