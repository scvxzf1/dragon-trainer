"""Text-encoder cache preprocessing runners used by :mod:`preprocess`."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PreprocessTeDependencies:
    """Callbacks supplied by ``preprocess.py`` for compatibility and tests."""

    python: str
    environ: Mapping[str, str]
    path: Callable[[str, str], str]
    run: Callable[[list[str]], Any]
    path_overrides_value: Callable[[], dict[str, Any]]
    model_family: Callable[[], str]
    preprocess_family_policy: Callable[[str], Any]
    run_caption_backup: Callable[[dict[str, Any]], None]
    run_preprocess_te_from_plugin: Callable[..., None]
    resolve_lowres_filter: Callable[[list[str]], tuple[list[str], list[str]]]
    preprocess_cache_batch_sizes: Callable[[], tuple[int | str, int | str]]
    preprocess_precision_dtype: Callable[[], str]
    truthy: Callable[[Any], bool]
    caption_source_args: Callable[[Any, Any], list[str]]
    caption_extension_args_for_row: Callable[[dict[str, Any]], list[str]]
    keep_tokens_args_for_row: Callable[[dict[str, Any]], list[str]]
    recursive_args: Callable[[dict[str, Any]], list[str]]
    path_pattern_args: Callable[[dict[str, Any]], list[str]]
    split_diff_output_preservation_args: Callable[[list[str]], tuple[list[str], list[str]]]
    diff_output_preservation_args: Callable[[list[str]], list[str]]
    vocab_pack_args: Callable[[], list[str]]
    reuse_overwrite_args: Callable[..., list[str]]
    text_cache_dir_for_row: Callable[[dict[str, Any]], str]


TE_PREPROCESS_SYMBOLS = (
    "_run_preprocess_te",
    "_run_preprocess_te_from_plugin",
    "_run_preprocess_te_moss_image",
    "_run_preprocess_te_qwen_image_2_1",
    "_run_preprocess_te_krea2",
    "_run_preprocess_te_z_image",
    "_run_preprocess_te_anima",
    "_text_cache_dir_for_row",
)

__all__ = ("PreprocessTeDependencies", "TE_PREPROCESS_SYMBOLS", *TE_PREPROCESS_SYMBOLS)


def _run_preprocess_te(
    row: dict[str, Any],
    extra: list[str],
    shuffle_variants: str | None = None,
    tag_dropout_rate: str | None = None,
    backup_captions: bool = True,
    *,
    deps: PreprocessTeDependencies,
) -> None:
    from library.models.family_registry import (
        ModelFamilyHandlerError,
        get_family_plugin,
    )

    family = deps.model_family()
    policy = deps.preprocess_family_policy(family)
    if backup_captions:
        deps.run_caption_backup(row)

    plugin = get_family_plugin(family, capability="cache")
    spec = plugin.text_preprocess_spec
    if spec.runner == "special":
        if policy.special_te_runner is None:
            raise ModelFamilyHandlerError(f"unsupported special text preprocess family: {family}")
        policy.special_te_runner(row, extra, shuffle_variants, tag_dropout_rate)
        return
    deps.run_preprocess_te_from_plugin(
        row, extra, shuffle_variants, tag_dropout_rate, plugin=plugin
    )


def _run_preprocess_te_from_plugin(
    row: dict[str, Any],
    extra: list[str],
    shuffle_variants: str | None,
    tag_dropout_rate: str | None,
    *,
    plugin,
    deps: PreprocessTeDependencies,
) -> None:
    """Build the common Anima/Krea-2/Z-Image text-cache command."""
    policy = deps.preprocess_family_policy(plugin.family)
    spec = plugin.text_preprocess_spec
    if spec.module is None:
        raise RuntimeError(f"text preprocess plugin has no module: {plugin.family}")
    if spec.strip_diff_output_preservation:
        extra, _ = deps.split_diff_output_preservation_args(list(extra))
    mp_args, extra = deps.resolve_lowres_filter(extra)
    shuffle_variants = shuffle_variants or deps.environ.get(
        "CAPTION_SHUFFLE_VARIANTS", spec.default_shuffle_variants
    )
    tag_dropout_rate = tag_dropout_rate or deps.environ.get(
        "CAPTION_TAG_DROPOUT_RATE", spec.default_tag_dropout_rate
    )
    prefer_json_env = deps.environ.get("CAPTION_PREFER_JSON")
    prefer_json = (
        deps.truthy(prefer_json_env)
        if prefer_json_env is not None
        else deps.truthy(row.get("prefer_json_caption"))
    )
    source_mode_env = deps.environ.get("CAPTION_SOURCE_MODE")
    source_mode = (
        source_mode_env
        if source_mode_env is not None
        else row.get("caption_source_mode")
    )
    _, text_batch_size = deps.preprocess_cache_batch_sizes()
    cmd = [
        deps.python,
        "-m",
        spec.module,
        "--dir",
        str(row.get("source_image_dir") or deps.path("source_image_dir", "image_dataset")),
        "--cache_dir",
        deps.text_cache_dir_for_row(row),
    ]
    if spec.qwen3_config_key:
        cmd.extend(
            [
                "--qwen3",
                deps.path(spec.qwen3_config_key, spec.qwen3_default or ""),
            ]
        )
    if spec.dit_config_key:
        cmd.extend(
            [
                "--dit",
                deps.path(spec.dit_config_key, spec.dit_default or ""),
            ]
        )
    cmd.extend(
        [
            "--batch_size",
            str(text_batch_size),
            "--dtype",
            deps.preprocess_precision_dtype(),
            "--caption_shuffle_variants",
            str(shuffle_variants),
        ]
    )
    if spec.supports_tag_dropout:
        cmd.extend(["--caption_tag_dropout_rate", str(tag_dropout_rate)])
    optional_args = [
        *deps.caption_source_args(source_mode, prefer_json),
        *deps.caption_extension_args_for_row(row),
        *deps.keep_tokens_args_for_row(row),
        *( ["--prefer_json_caption"] if prefer_json else [] ),
        *deps.recursive_args(row),
        *deps.path_pattern_args(row),
        *mp_args,
    ]
    if spec.supports_diff_output_preservation:
        optional_args.extend(deps.diff_output_preservation_args(extra))
    if policy.supports_vocab_pack:
        optional_args.extend(deps.vocab_pack_args())
    optional_args.extend([*deps.reuse_overwrite_args(row, kind="te"), *extra])
    cmd.extend(optional_args)
    deps.run(cmd)


def _run_preprocess_te_moss_image(row, extra, shuffle_variants=None, tag_dropout_rate=None):
    from scripts.moss_image.preprocess_te_cache import run_task

    run_task(row, extra, shuffle_variants, tag_dropout_rate)


def _run_preprocess_te_qwen_image_2_1(
    row: dict[str, Any], extra: list[str],
    shuffle_variants: str | None = None, tag_dropout_rate: str | None = None,
    *, deps: PreprocessTeDependencies,
) -> None:
    from library.models.qwen_image_2_1.cache_policy import validate_cache_policy

    policy = validate_cache_policy(deps.path_overrides_value().get("qwen_text_encoder_cache_policy", "auto"))
    if float(tag_dropout_rate or 0):
        raise ValueError("Qwen Image 2.1 caption tag dropout is not supported")
    mp_args, extra = deps.resolve_lowres_filter(extra)
    _, text_batch_size = deps.preprocess_cache_batch_sizes()
    prefer_json_env = deps.environ.get("CAPTION_PREFER_JSON")
    prefer_json = (
        deps.truthy(prefer_json_env)
        if prefer_json_env is not None
        else deps.truthy(row.get("prefer_json_caption"))
    )
    source_mode = deps.environ.get("CAPTION_SOURCE_MODE") or row.get("caption_source_mode")
    deps.run([
        deps.python, "-m", "scripts.qwen_image_2_1.preprocess_te_cache",
        "--cache_policy", policy,
        "--dir", str(row.get("source_image_dir") or deps.path("source_image_dir", "image_dataset")),
        "--cache_dir", deps.text_cache_dir_for_row(row),
        "--qwen3", deps.path("qwen3", "models/text_encoders/Qwen-Image-2.1"),
        "--batch_size", str(text_batch_size),
        "--dtype", deps.preprocess_precision_dtype(),
        "--caption_shuffle_variants", str(shuffle_variants or 0),
        *deps.caption_source_args(source_mode, prefer_json),
        *deps.caption_extension_args_for_row(row),
        *deps.keep_tokens_args_for_row(row),
        *( ["--prefer_json_caption"] if prefer_json else [] ),
        *deps.recursive_args(row),
        *deps.path_pattern_args(row),
        *mp_args,
        *deps.reuse_overwrite_args(row, kind="te"),
        *extra,
    ])


def _run_preprocess_te_krea2(
    row: dict[str, Any],
    extra: list[str],
    shuffle_variants: str | None = None,
    tag_dropout_rate: str | None = None,
    *,
    deps: PreprocessTeDependencies,
) -> None:
    """Krea-2 TE cache: writes ``{stem}_krea2_te.safetensors`` via the
    Qwen3-VL ChatML path. T5/LLM-adapter/crossattn remain anima-only, while
    caption variants use the shared preprocessing contract."""
    shuffle_variants = shuffle_variants or deps.environ.get("CAPTION_SHUFFLE_VARIANTS", "4")
    tag_dropout_rate = tag_dropout_rate or deps.environ.get("CAPTION_TAG_DROPOUT_RATE", "0.1")
    extra, _dop_args = deps.split_diff_output_preservation_args(list(extra))
    mp_args, extra = deps.resolve_lowres_filter(extra)
    prefer_json_env = deps.environ.get("CAPTION_PREFER_JSON")
    prefer_json = (
        deps.truthy(prefer_json_env)
        if prefer_json_env is not None
        else deps.truthy(row.get("prefer_json_caption"))
    )
    source_mode_env = deps.environ.get("CAPTION_SOURCE_MODE")
    caption_source_value = source_mode_env if source_mode_env is not None else row.get("caption_source_mode")
    json_args = ["--prefer_json_caption"] if prefer_json else []
    source_args = deps.caption_source_args(caption_source_value, prefer_json)
    _, text_batch_size = deps.preprocess_cache_batch_sizes()
    dtype = deps.preprocess_precision_dtype()
    deps.run(
        [
            deps.python,
            "-m",
            "scripts.krea2.preprocess_te_cache",
            "--dir",
            # TE encode only needs captions (no image pixels); run on the source
            # dir so ``captions.json`` / ``.txt`` sidecars are found (the resize
            # step mirrors ``.txt`` sidecars but not the ``captions.json`` master,
            # so the resized dir may have no captions at all). The cache file's
            # stem is derived from the image path sans extension, so a source
            # ``foo.jpg`` writes ``foo_krea2_te.safetensors`` into ``cache_dir`` —
            # matching the resized ``.png``'s latent ``foo_{WxH}_anima.npz`` stem
            # (resize keeps the stem, only swaps the extension). Mirrors anima's
            # ``_run_preprocess_te_anima`` which also uses ``source_image_dir``.
            str(row.get("source_image_dir") or deps.path("source_image_dir", "image_dataset")),
            "--cache_dir",
            deps.text_cache_dir_for_row(row),
            "--qwen3",
            deps.path("qwen3", "models/text_encoders/qwen3vl_4b_bf16.safetensors"),
            "--batch_size",
            str(text_batch_size),
            "--dtype",
            dtype,
            "--caption_shuffle_variants",
            shuffle_variants,
            "--caption_tag_dropout_rate",
            tag_dropout_rate,
            *deps.keep_tokens_args_for_row(row),
            *source_args,
            *deps.caption_extension_args_for_row(row),
            *json_args,
            *deps.recursive_args(row),
            *deps.path_pattern_args(row),
            *mp_args,
            *deps.reuse_overwrite_args(row, kind="te"),
            *extra,
        ]
    )


def _run_preprocess_te_z_image(
    row: dict[str, Any],
    extra: list[str],
    shuffle_variants: str | None = None,
    tag_dropout_rate: str | None = None,
    *,
    deps: PreprocessTeDependencies,
) -> None:
    shuffle_variants = shuffle_variants or deps.environ.get(
        "CAPTION_SHUFFLE_VARIANTS", "0"
    )
    tag_dropout_rate = tag_dropout_rate or deps.environ.get(
        "CAPTION_TAG_DROPOUT_RATE", "0.0"
    )
    mp_args, extra = deps.resolve_lowres_filter(extra)
    _, text_batch_size = deps.preprocess_cache_batch_sizes()
    dtype = deps.preprocess_precision_dtype()
    prefer_json_env = deps.environ.get("CAPTION_PREFER_JSON")
    prefer_json = (
        deps.truthy(prefer_json_env)
        if prefer_json_env is not None
        else deps.truthy(row.get("prefer_json_caption"))
    )
    source_mode_env = deps.environ.get("CAPTION_SOURCE_MODE")
    source_mode = (
        source_mode_env
        if source_mode_env is not None
        else row.get("caption_source_mode")
    )
    deps.run(
        [
            deps.python,
            "-m",
            "scripts.z_image.preprocess_te_cache",
            "--dir",
            str(row.get("source_image_dir") or deps.path("source_image_dir", "image_dataset")),
            "--cache_dir",
            deps.text_cache_dir_for_row(row),
            "--qwen3",
            deps.path("qwen3", "models/diffusion_models/Z-Image"),
            "--batch_size",
            str(text_batch_size),
            "--dtype",
            dtype,
            "--caption_shuffle_variants",
            shuffle_variants,
            "--caption_tag_dropout_rate",
            tag_dropout_rate,
            *deps.caption_source_args(source_mode, prefer_json),
            *deps.keep_tokens_args_for_row(row),
            *deps.caption_extension_args_for_row(row),
            *( ["--prefer_json_caption"] if prefer_json else [] ),
            *deps.recursive_args(row),
            *deps.path_pattern_args(row),
            *mp_args,
            *deps.reuse_overwrite_args(row, kind="te"),
            *extra,
        ]
    )


def _run_preprocess_te_anima(
    row: dict[str, Any],
    extra: list[str],
    shuffle_variants: str | None = None,
    tag_dropout_rate: str | None = None,
    *,
    deps: PreprocessTeDependencies,
) -> None:
    shuffle_variants = shuffle_variants or deps.environ.get("CAPTION_SHUFFLE_VARIANTS", "4")
    tag_dropout_rate = tag_dropout_rate or deps.environ.get("CAPTION_TAG_DROPOUT_RATE", "0.1")
    mp_args, extra = deps.resolve_lowres_filter(extra)
    prefer_json_env = deps.environ.get("CAPTION_PREFER_JSON")
    prefer_json = (
        deps.truthy(prefer_json_env)
        if prefer_json_env is not None
        else deps.truthy(row.get("prefer_json_caption"))
    )
    source_mode_env = deps.environ.get("CAPTION_SOURCE_MODE")
    caption_source_value = source_mode_env if source_mode_env is not None else row.get("caption_source_mode")
    json_args = ["--prefer_json_caption"] if prefer_json else []
    source_args = deps.caption_source_args(caption_source_value, prefer_json)
    _, text_batch_size = deps.preprocess_cache_batch_sizes()
    dtype = deps.preprocess_precision_dtype()
    deps.run(
        [
            deps.python,
            "-m",
            "scripts.preprocess.cache_text_embeddings",
            "--dir",
            str(row.get("source_image_dir") or deps.path("source_image_dir", "image_dataset")),
            "--cache_dir",
            deps.text_cache_dir_for_row(row),
            "--qwen3",
            deps.path("qwen3", "models/text_encoders/qwen_3_06b_base.safetensors"),
            "--dit",
            deps.path(
                "pretrained_model_name_or_path",
                "models/diffusion_models/anima-base-v1.0.safetensors",
            ),
            "--caption_shuffle_variants",
            shuffle_variants,
            "--caption_tag_dropout_rate",
            tag_dropout_rate,
            *deps.keep_tokens_args_for_row(row),
            "--batch_size",
            str(text_batch_size),
            "--dtype",
            dtype,
            *deps.vocab_pack_args(),
            *source_args,
            *deps.caption_extension_args_for_row(row),
            *json_args,
            *deps.diff_output_preservation_args(extra),
            *deps.recursive_args(row),
            *deps.path_pattern_args(row),
            *mp_args,
            *deps.reuse_overwrite_args(row, kind="te"),
            *extra,
        ]
    )


def _text_cache_dir_for_row(row: dict[str, Any], *, deps: PreprocessTeDependencies) -> str:
    explicit = str(row.get("text_cache_dir") or "").strip()
    if explicit:
        return explicit
    return str(
        row.get("lora_cache_dir")
        or deps.path("lora_cache_dir", "post_image_dataset/lora")
    )
