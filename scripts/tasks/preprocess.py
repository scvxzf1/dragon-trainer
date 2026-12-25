"""Default-dataset preprocessing: resize → VAE latents → text-embedding caches."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import preprocess_config as _preprocess_config
from . import preprocess_te as _preprocess_te
from ._common import PY, ROOT, _path, run

RUNTIME_PREPROCESS_ATTR_KEY = _preprocess_config.RUNTIME_PREPROCESS_ATTR_KEY
CAPTION_SOURCE_MODES = _preprocess_config.CAPTION_SOURCE_MODES
_CAPTION_INDEX_VOCAB = _preprocess_config._CAPTION_INDEX_VOCAB
_PREPROCESS_PRECISION_ALIASES = _preprocess_config._PREPROCESS_PRECISION_ALIASES
_DIFF_OUTPUT_PRESERVATION_FLAGS = _preprocess_config._DIFF_OUTPUT_PRESERVATION_FLAGS
PreprocessConfigDependencies = _preprocess_config.PreprocessConfigDependencies
CONFIG_PREPROCESS_SYMBOLS = _preprocess_config.CONFIG_PREPROCESS_SYMBOLS


def _preprocess_config_dependencies() -> PreprocessConfigDependencies:
    return PreprocessConfigDependencies(
        python=PY,
        root=ROOT,
        environ=os.environ,
        path=_path,
        run=run,
        path_overrides_value=_path_overrides_value,
        load_toml_file=_load_toml_file,
        exists=lambda value: Path(value).exists(),
        cmd_caption_index=cmd_caption_index,
        model_family=_model_family,
        preprocess_family_policy=_preprocess_family_policy,
        preprocess_cache_batch_sizes=_preprocess_cache_batch_sizes,
        preprocess_precision_dtype=_preprocess_precision_dtype,
        truthy=_truthy,
        optional_bool=_optional_bool,
        explicit_caption_source_mode=_explicit_caption_source_mode,
        caption_source_mode=_caption_source_mode,
        first_explicit_caption_source_mode=_first_explicit_caption_source_mode,
        optional_nonnegative_int=_optional_nonnegative_int,
        keep_tokens_args_for_row=_keep_tokens_args_for_row,
        positive_int=_positive_int,
        min_pixels_args=_min_pixels_args,
        config_min_pixels=_config_min_pixels,
        reuse_overwrite_args=_reuse_overwrite_args,
        require_cache_identity_args=_require_cache_identity_args,
        recursive_args=_recursive_args,
        path_pattern_args=_path_pattern_args,
        diff_output_preservation_args=_diff_output_preservation_args,
        preprocess_settings_from_custom_attributes=_preprocess_settings_from_custom_attributes,
        resolve_project_path=_resolve_project_path,
        dataset_path_value=_dataset_path_value,
        same_path_text=_same_path_text,
    )


def _min_pixels_args() -> list[str]:
    return _preprocess_config._min_pixels_args(deps=_preprocess_config_dependencies())


def _config_min_pixels() -> int:
    return _preprocess_config._config_min_pixels(deps=_preprocess_config_dependencies())


def _resolve_lowres_filter(extra: list[str]) -> tuple[list[str], list[str]]:
    return _preprocess_config._resolve_lowres_filter(extra, deps=_preprocess_config_dependencies())


_truthy = _preprocess_config._truthy


def _optional_bool(value: Any) -> bool | None:
    return _preprocess_config._optional_bool(value, deps=_preprocess_config_dependencies())


def _caption_source_mode(value: Any = None, prefer_json: Any = None) -> str:
    return _preprocess_config._caption_source_mode(
        value, prefer_json, deps=_preprocess_config_dependencies(),
    )


_explicit_caption_source_mode = _preprocess_config._explicit_caption_source_mode


def _caption_source_args(value: Any, prefer_json: Any = None) -> list[str]:
    return _preprocess_config._caption_source_args(
        value, prefer_json, deps=_preprocess_config_dependencies(),
    )


def _vocab_pack_args() -> list[str]:
    return _preprocess_config._vocab_pack_args(deps=_preprocess_config_dependencies())


_first_explicit_caption_source_mode = _preprocess_config._first_explicit_caption_source_mode
_optional_nonnegative_int = _preprocess_config._optional_nonnegative_int


def _keep_tokens_args_for_row(row: dict[str, Any]) -> list[str]:
    return _preprocess_config._keep_tokens_args_for_row(
        row, deps=_preprocess_config_dependencies(),
    )


_positive_int = _preprocess_config._positive_int


def _reuse_overwrite_args(row: dict, *, kind: str) -> list[str]:
    return _preprocess_config._reuse_overwrite_args(
        row, kind=kind, deps=_preprocess_config_dependencies(),
    )


def _require_cache_identity_args(row: dict) -> list[str]:
    return _preprocess_config._require_cache_identity_args(
        row, deps=_preprocess_config_dependencies(),
    )


def _preprocess_cache_batch_sizes() -> tuple[int | str, int | str]:
    return _preprocess_config._preprocess_cache_batch_sizes(
        deps=_preprocess_config_dependencies(),
    )


def _preprocess_precision_dtype() -> str:
    return _preprocess_config._preprocess_precision_dtype(
        deps=_preprocess_config_dependencies(),
    )


def _preprocess_settings_from_custom_attributes(attrs: dict[str, Any]) -> dict[str, Any]:
    return _preprocess_config._preprocess_settings_from_custom_attributes(
        attrs, deps=_preprocess_config_dependencies(),
    )


def _resolve_project_path(value: Any) -> Path | None:
    return _preprocess_config._resolve_project_path(
        value, deps=_preprocess_config_dependencies(),
    )


_load_toml_file = _preprocess_config._load_toml_file


def _dataset_path_value(value: Any, overrides: dict[str, Any]) -> str:
    return _preprocess_config._dataset_path_value(
        value, overrides, deps=_preprocess_config_dependencies(),
    )


_same_path_text = _preprocess_config._same_path_text
_has_extra_path_override = _preprocess_config._has_extra_path_override


def _split_diff_output_preservation_args(extra: list[str]) -> tuple[list[str], list[str]]:
    return _preprocess_config._split_diff_output_preservation_args(
        extra, deps=_preprocess_config_dependencies(),
    )


def _diff_output_preservation_args(explicit_args: list[str]) -> list[str]:
    return _preprocess_config._diff_output_preservation_args(
        explicit_args, deps=_preprocess_config_dependencies(),
    )


def _dataset_rows(dataset_config: Any, overrides: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    return _preprocess_config._dataset_rows(
        dataset_config, overrides, deps=_preprocess_config_dependencies(),
    )


def _first_dataset_settings(dataset_config: Any) -> dict[str, Any]:
    return _preprocess_config._first_dataset_settings(
        dataset_config, deps=_preprocess_config_dependencies(),
    )


def _preprocess_rows() -> list[dict[str, Any]]:
    """Return one preprocess row per dataset_config subset, or legacy top-level paths."""
    from ._common import _path_overrides  # local import: avoids unused circular

    overrides = _path_overrides()
    dataset_config = overrides.get("dataset_config")
    rows = _dataset_rows(dataset_config, overrides)
    if rows:
        return rows
    if dataset_config not in (None, ""):
        raise ValueError(
            f"dataset_config contains no valid dataset subsets: "
            f"{_resolve_project_path(dataset_config)}"
        )
    return [
        {
            **dict(overrides),
            "source_image_dir": _path("source_image_dir", "image_dataset"),
            "resized_image_dir": _path("resized_image_dir", "post_image_dataset/resized"),
            "lora_cache_dir": _path("lora_cache_dir", "post_image_dataset/lora"),
            "recursive": True,
        }
    ]


@dataclass(frozen=True)
class _PreprocessFamilyPolicy:
    resize_family_args: tuple[str, ...] = ()
    config_vae_family_args: tuple[str, ...] = ()
    vae_dtype_override: str | None = None
    special_te_runner: Callable[[dict[str, Any], list[str], str | None, str | None], None] | None = None
    config_te_runner: Callable[[dict[str, Any], list[str]], None] | None = None
    supports_vocab_pack: bool = False

    def vae_dtype(self) -> str:
        return self.vae_dtype_override or _preprocess_precision_dtype()


def _preprocess_family_policy(family: str) -> _PreprocessFamilyPolicy:
    """Keep the legacy preprocess-config argv and TE runner separate from normal tasks."""
    from library.models.family_registry import (
        ModelFamilyHandlerError,
        dispatch_model_family,
    )

    handlers = {
        "anima": _PreprocessFamilyPolicy(supports_vocab_pack=True),
        "krea2_raw": _PreprocessFamilyPolicy(),
        "z_image": _PreprocessFamilyPolicy(),
        "qwen_image_2_1": _PreprocessFamilyPolicy(
            resize_family_args=("--model_family", "qwen_image_2_1"),
            special_te_runner=_run_preprocess_te_qwen_image_2_1,
        ),
        "moss_image": _PreprocessFamilyPolicy(
            config_vae_family_args=("--model_family", "moss_image"),
            vae_dtype_override="float32",
            special_te_runner=_run_preprocess_te_moss_image,
            config_te_runner=_run_preprocess_te_moss_image,
        ),
    }
    try:
        return dispatch_model_family(family, operation="preprocess", handlers=handlers)
    except ValueError as exc:
        raise ModelFamilyHandlerError(str(exc)) from exc


def _resize_bucket_args(settings: dict[str, Any] | None = None) -> list[str]:
    """Forward dataset bucket settings to resize_images.py.

    WebUI stores these in dataset_config, while tasks.py preprocess historically
    only read top-level path keys. Callers pass one dataset row at a time so
    multi-dataset WebUI presets get matching resized images and caches.
    """
    from ._common import _path_overrides  # local import: avoids unused circular

    overrides = _path_overrides()
    if settings is None:
        settings = dict(overrides)
        rows = _dataset_rows(overrides.get("dataset_config"), overrides)
        if rows:
            settings.update(rows[0])
        settings.update(_first_dataset_settings(overrides.get("dataset_config")))
    else:
        merged = dict(overrides)
        merged.update(settings)
        settings = merged

    out = list(_preprocess_family_policy(_model_family()).resize_family_args)
    mapping = (
        ("resolution", "--resolution"),
        ("min_bucket_reso", "--min_bucket_reso"),
        ("max_bucket_reso", "--max_bucket_reso"),
        ("bucket_reso_steps", "--bucket_reso_steps"),
    )
    for key, flag in mapping:
        n = _positive_int(settings.get(key))
        if n is not None:
            out.extend([flag, str(n)])
    if _truthy(settings.get("bucket_no_upscale")):
        out.append("--bucket_no_upscale")
    if not _truthy(settings.get("enable_bucket", True)):
        out.append("--no_enable_bucket")
    return out


def _recursive_args(row: dict[str, Any]) -> list[str]:
    return ["--recursive"] if _truthy(row.get("recursive", True)) else []


def _path_pattern_args(row: dict[str, Any]) -> list[str]:
    pattern = str(row.get("path_pattern") or "*").strip() or "*"
    return ["--path_pattern", pattern] if pattern != "*" else []


def _caption_extension_for_row(row: dict[str, Any]) -> str:
    from ._common import _path_overrides  # local import: avoids unused circular

    return str(
        row.get("caption_extension")
        or _path_overrides().get("caption_extension")
        or ".txt"
    )


def _caption_extension_args_for_row(row: dict[str, Any]) -> list[str]:
    return ["--caption_extension", _caption_extension_for_row(row)]


def _caption_backup_dir_for_row(row: dict[str, Any]) -> Path | None:
    cache_raw = str(row.get("lora_cache_dir") or _path("lora_cache_dir", "post_image_dataset/lora"))
    cache_dir = _resolve_project_path(cache_raw)
    if cache_dir is None:
        return None
    return cache_dir.parent / "caption_backup"


def _run_caption_backup(row: dict[str, Any]) -> None:
    from library.preprocess import backup_caption_sidecars

    src = _resolve_project_path(row.get("source_image_dir") or _path("source_image_dir", "image_dataset"))
    backup_dir = _caption_backup_dir_for_row(row)
    if src is None or backup_dir is None:
        print("warn: caption backup skipped: source or backup directory is empty")
        return
    stats = backup_caption_sidecars(
        src,
        backup_dir,
        recursive=_truthy(row.get("recursive", True)),
        path_pattern=str(row.get("path_pattern") or "*"),
        caption_extension=_caption_extension_for_row(row),
        warn=lambda msg: print(f"warn: {msg}"),
    )
    print(
        "caption backup: "
        f"{stats.copied} files copied to {backup_dir} "
        f"({stats.missing} images without sidecar, {stats.failed} failed)"
    )


def _run_preprocess_resize(row: dict[str, Any], extra: list[str], *, copy_captions: bool = False) -> None:
    mp_args, extra = _resolve_lowres_filter(extra)
    src = str(row.get("source_image_dir") or _path("source_image_dir", "image_dataset"))
    dst = str(row.get("resized_image_dir") or _path("resized_image_dir", "post_image_dataset/resized"))
    if _same_path_text(src, dst) and not _has_extra_path_override(extra, "--src", "--dst"):
        print(f"skip resize: source_image_dir and resized_image_dir are the same: {src}")
        return
    run(
        [
            PY,
            "-m",
            "scripts.preprocess.resize_images",
            "--src",
            src,
            "--dst",
            dst,
            *([] if copy_captions else ["--no_copy_captions"]),
            *_recursive_args(row),
            *_path_pattern_args(row),
            *_resize_bucket_args(row),
            *mp_args,
            *extra,
        ]
    )


def _run_preprocess_vae(row: dict[str, Any], extra: list[str]) -> None:
    family = _model_family()
    dtype = _preprocess_family_policy(family).vae_dtype()
    vae_batch_size, _ = _preprocess_cache_batch_sizes()
    run(
        [
            PY,
            "-m",
            "scripts.preprocess.cache_latents",
            "--dir",
            str(row.get("resized_image_dir") or _path("resized_image_dir", "post_image_dataset/resized")),
            "--cache_dir",
            str(row.get("lora_cache_dir") or _path("lora_cache_dir", "post_image_dataset/lora")),
            "--vae",
            _path("vae", "models/vae/qwen_image_vae.safetensors"),
            "--model_family",
            family,
            "--batch_size",
            str(vae_batch_size),
            "--dtype",
            dtype,
            "--chunk_size",
            "64",
            *_recursive_args(row),
            *_path_pattern_args(row),
            *_reuse_overwrite_args(row, kind="vae"),
            *extra,
        ]
    )


def cmd_preprocess_te(extra):
    from .qwen_edit_preprocess import uses_qwen_edit

    if uses_qwen_edit(_model_family(), _path_overrides_value()):
        raise ValueError("Qwen Image 2.1 Edit requires the full `preprocess` task; preprocess-te is unsupported")
    from library.preprocess.caption_cache_settings import resolve_caption_cache_settings

    shuffle_variants, tag_dropout_rate = resolve_caption_cache_settings(
        _path_overrides_value()
    )
    for row in _preprocess_rows():
        _run_preprocess_te(row, extra, str(shuffle_variants), str(tag_dropout_rate))


def _preprocess_te_dependencies() -> _preprocess_te.PreprocessTeDependencies:
    """Bind TE runners to live ``preprocess`` globals for monkeypatch safety."""
    return _preprocess_te.PreprocessTeDependencies(
        python=PY,
        environ=os.environ,
        path=_path,
        run=run,
        path_overrides_value=_path_overrides_value,
        model_family=_model_family,
        preprocess_family_policy=_preprocess_family_policy,
        run_caption_backup=_run_caption_backup,
        run_preprocess_te_from_plugin=_run_preprocess_te_from_plugin,
        resolve_lowres_filter=_resolve_lowres_filter,
        preprocess_cache_batch_sizes=_preprocess_cache_batch_sizes,
        preprocess_precision_dtype=_preprocess_precision_dtype,
        truthy=_truthy,
        caption_source_args=_caption_source_args,
        caption_extension_args_for_row=_caption_extension_args_for_row,
        keep_tokens_args_for_row=_keep_tokens_args_for_row,
        recursive_args=_recursive_args,
        path_pattern_args=_path_pattern_args,
        split_diff_output_preservation_args=_split_diff_output_preservation_args,
        diff_output_preservation_args=_diff_output_preservation_args,
        vocab_pack_args=_vocab_pack_args,
        reuse_overwrite_args=_reuse_overwrite_args,
        text_cache_dir_for_row=_text_cache_dir_for_row,
    )


def _run_preprocess_te(
    row: dict[str, Any],
    extra: list[str],
    shuffle_variants: str | None = None,
    tag_dropout_rate: str | None = None,
    backup_captions: bool = True,
) -> None:
    return _preprocess_te._run_preprocess_te(
        row, extra, shuffle_variants, tag_dropout_rate, backup_captions,
        deps=_preprocess_te_dependencies(),
    )


def _run_preprocess_te_from_plugin(
    row: dict[str, Any],
    extra: list[str],
    shuffle_variants: str | None,
    tag_dropout_rate: str | None,
    *,
    plugin,
) -> None:
    return _preprocess_te._run_preprocess_te_from_plugin(
        row, extra, shuffle_variants, tag_dropout_rate,
        plugin=plugin, deps=_preprocess_te_dependencies(),
    )


def _run_preprocess_te_moss_image(row, extra, shuffle_variants=None, tag_dropout_rate=None):
    return _preprocess_te._run_preprocess_te_moss_image(
        row, extra, shuffle_variants, tag_dropout_rate,
    )


def _run_preprocess_te_qwen_image_2_1(
    row: dict[str, Any], extra: list[str],
    shuffle_variants: str | None = None, tag_dropout_rate: str | None = None,
) -> None:
    return _preprocess_te._run_preprocess_te_qwen_image_2_1(
        row, extra, shuffle_variants, tag_dropout_rate,
        deps=_preprocess_te_dependencies(),
    )


def _model_family() -> str:
    """Preprocess-side model family (anima default; krea2_raw → _krea2_te).

    Mirrors ``library.env.resolve_model_family`` but reads from the same
    ``_path_overrides`` merge chain the preprocess task already uses (runtime
    config / base.toml / method) so a WebUI run with ``model_family =
    "krea2_raw"`` in its runtime config dispatches TE caching to the Krea-2
    Qwen3-VL ChatML path + ``_krea2_te.safetensors`` suffix. Anim-only scripts
    and runs without the key fall back to anima. Explicit blank strings
    go through the same validation as other unregistered family names.
    """
    from library.env import normalize_model_family
    from library.models.family_registry import ModelFamilyHandlerError

    raw = _path_overrides_value().get("model_family")
    if not raw and not isinstance(raw, str):
        return "anima"
    try:
        return normalize_model_family(raw, source="preprocess model_family")
    except ValueError as exc:
        class _PreprocessModelFamilyError(ValueError, ModelFamilyHandlerError):
            pass

        raise _PreprocessModelFamilyError(str(exc)) from exc


def _path_overrides_value() -> dict[str, Any]:
    from ._common import _path_overrides  # local import: avoids unused circular

    return _path_overrides()


def _run_preprocess_te_krea2(
    row: dict[str, Any],
    extra: list[str],
    shuffle_variants: str | None = None,
    tag_dropout_rate: str | None = None,
) -> None:
    return _preprocess_te._run_preprocess_te_krea2(
        row, extra, shuffle_variants, tag_dropout_rate,
        deps=_preprocess_te_dependencies(),
    )


def _run_preprocess_te_z_image(
    row: dict[str, Any],
    extra: list[str],
    shuffle_variants: str | None = None,
    tag_dropout_rate: str | None = None,
) -> None:
    return _preprocess_te._run_preprocess_te_z_image(
        row, extra, shuffle_variants, tag_dropout_rate,
        deps=_preprocess_te_dependencies(),
    )


def _run_preprocess_te_anima(
    row: dict[str, Any],
    extra: list[str],
    shuffle_variants: str | None = None,
    tag_dropout_rate: str | None = None,
) -> None:
    return _preprocess_te._run_preprocess_te_anima(
        row, extra, shuffle_variants, tag_dropout_rate,
        deps=_preprocess_te_dependencies(),
    )


def _text_cache_dir_for_row(row: dict[str, Any]) -> str:
    return _preprocess_te._text_cache_dir_for_row(
        row, deps=_preprocess_te_dependencies(),
    )


def cmd_preprocess_resize(extra):
    for row in _preprocess_rows():
        _run_preprocess_resize(row, extra)


def cmd_preprocess_vae(extra):
    from .qwen_edit_preprocess import uses_qwen_edit

    if uses_qwen_edit(_model_family(), _path_overrides_value()):
        raise ValueError("Qwen Image 2.1 Edit requires the full `preprocess` task; preprocess-vae is unsupported")
    for row in _preprocess_rows():
        _run_preprocess_vae(row, extra)


def cmd_preprocess_pooled(extra):
    """Cache pooled text embeddings (max over seq dim) from existing TE caches.

    Reads ``{stem}_anima_te.safetensors`` from the LoRA cache dir and writes
    ``{stem}_anima_pooled.safetensors`` sidecars next to them. Consumed by
    ``make distill-mod`` to skip a redundant ``.max(dim=1)`` per training
    microstep / val sigma. No GPU needed.
    """
    for row in _preprocess_rows():
        run(
            [
                PY,
                "-m",
                "scripts.preprocess.cache_pooled_text",
                "--dir",
                str(row.get("lora_cache_dir") or _path("lora_cache_dir", "post_image_dataset/lora")),
                *extra,
            ]
        )


def cmd_preprocess_pe(extra):
    """Cache PE-Core-L14-336 vision-encoder features.

    Reads pre-resized images from ``post_image_dataset/resized/`` (the
    standard LoRA pipeline source) and writes
    ``{stem}_anima_pe.safetensors`` sidecars into the LoRA cache dir so the
    dataset's existing ``cache_dir`` lookup finds them.

    Consumed by IP-Adapter when reading PE features off disk and by the
    DCW v4 fusion head's pooled-image-feature input channel.
    """
    for row in _preprocess_rows():
        run(
            [
                PY,
                "-m",
                "scripts.preprocess.cache_pe_encoder",
                "--dir",
                str(row.get("resized_image_dir") or _path("resized_image_dir", "post_image_dataset/resized")),
                "--cache_dir",
                str(row.get("lora_cache_dir") or _path("lora_cache_dir", "post_image_dataset/lora")),
                "--encoder",
                "pe",
                *_recursive_args(row),
                *_path_pattern_args(row),
                *extra,
            ]
        )


def cmd_caption_index(extra):
    """Build the method-agnostic typed-tag caption index."""
    run(
        [
            PY,
            "-m",
            "scripts.preprocess.build_caption_index",
            "--src",
            _path("source_image_dir", "image_dataset"),
            *extra,
        ]
    )


def _build_caption_index_best_effort() -> None:
    return _preprocess_config._build_caption_index_best_effort(
        deps=_preprocess_config_dependencies(),
    )


def cmd_preprocess(extra):
    # PE features are intentionally NOT cached here — only IP-Adapter / CMMD /
    # DCW v4 need them, and those paths chain `preprocess-pe` explicitly (see
    # `exp-ip-adapter-preprocess`). Leaving PE out keeps the default LoRA
    # preprocess fast on machines that won't ever use the vision tower.
    non_te_extra, explicit_dop_args = _split_diff_output_preservation_args(list(extra))
    from .qwen_edit_preprocess import (
        run_edit_preprocess, snapshot_edit_captions, split_edit_options, uses_qwen_edit,
    )

    overrides = _path_overrides_value()
    if uses_qwen_edit(_model_family(), overrides):
        rows = _preprocess_rows()
        resize_extra, _ = split_edit_options(non_te_extra)
        rebuild = {
            kind: any("--overwrite" in _reuse_overwrite_args({**overrides, **row}, kind=kind) for row in rows)
            for kind in ("vae", "te")
        }
        require_identity = any(_require_cache_identity_args({**overrides, **row}) for row in rows)
        if rebuild["vae"] != rebuild["te"] and "--overwrite" not in extra:
            raise ValueError("Qwen Image 2.1 Edit cannot rebuild only VAE or TE caches; use `preprocess --overwrite` to rebuild both")
        for row in rows:
            _run_caption_backup(row)
            _run_preprocess_resize(row, resize_extra, copy_captions=True)
            snapshot_edit_captions(
                row["source_image_dir"], row["resized_image_dir"], _caption_extension_for_row(row),
            )
        run_edit_preprocess(
            overrides, run=run, python=PY, path=_path,
            dtype=_preprocess_precision_dtype(),
            extra=[
                *extra,
                *(["--overwrite"] if rebuild["vae"] else []),
                *(["--require_cache_identity"] if require_identity else []),
            ],
        )
        return
    _, vae_extra = _resolve_lowres_filter(non_te_extra)
    for row in _preprocess_rows():
        _run_caption_backup(row)
        _run_preprocess_resize(row, non_te_extra)
        _run_preprocess_vae(row, vae_extra)
        _run_preprocess_te(row, explicit_dop_args, backup_captions=False)
    _build_caption_index_best_effort()


def cmd_preprocess_config(extra):
    return _preprocess_config.cmd_preprocess_config(
        extra, deps=_preprocess_config_dependencies(),
    )
