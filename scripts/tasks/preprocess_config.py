"""Configuration and caption-index helpers used by :mod:`preprocess`."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 fallback
    tomllib = None
    import toml as _toml  # type: ignore[no-redef]
else:
    _toml = None


RUNTIME_PREPROCESS_ATTR_KEY = "preprocess"
CAPTION_SOURCE_MODES = {"auto", "txt", "json", "captions_json"}
_CAPTION_INDEX_VOCAB = "models/captioners/anima-tagger-v2/vocab.json"
_PREPROCESS_PRECISION_ALIASES = {
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp16": "float16",
    "float16": "float16",
    "fp32": "float32",
    "float32": "float32",
    "float": "float32",
}
_DIFF_OUTPUT_PRESERVATION_FLAGS = (
    "--diff_output_preservation_trigger",
    "--diff_output_preservation_class",
)
_CACHE_REUSE_KEYS = (
    "reuse_dataset_cache_copy",
    "reuse_vae_latents",
    "reuse_text_encoder_cache",
    "cache_fingerprint_mode",
    "force_rebuild_preprocess_cache",
)


@dataclass(frozen=True)
class PreprocessConfigDependencies:
    """Callbacks supplied by ``preprocess.py`` for compatibility and tests."""

    python: str
    root: Path
    environ: Mapping[str, str]
    path: Callable[[str, str], str]
    run: Callable[[list[str]], Any]
    path_overrides_value: Callable[[], dict[str, Any]]
    load_toml_file: Callable[[Path], dict[str, Any]]
    exists: Callable[[str], bool]
    cmd_caption_index: Callable[[list[str]], Any]
    model_family: Callable[[], str]
    preprocess_family_policy: Callable[[str], Any]
    preprocess_cache_batch_sizes: Callable[[], tuple[int | str, int | str]]
    preprocess_precision_dtype: Callable[[], str]
    truthy: Callable[[Any], bool]
    optional_bool: Callable[[Any], bool | None]
    explicit_caption_source_mode: Callable[[Any], bool]
    caption_source_mode: Callable[[Any, Any], str]
    first_explicit_caption_source_mode: Callable[..., Any]
    optional_nonnegative_int: Callable[[Any], int | None]
    keep_tokens_args_for_row: Callable[[dict[str, Any]], list[str]]
    positive_int: Callable[[Any], int | None]
    min_pixels_args: Callable[[], list[str]]
    config_min_pixels: Callable[[], int]
    reuse_overwrite_args: Callable[..., list[str]]
    require_cache_identity_args: Callable[[dict[str, Any]], list[str]]
    recursive_args: Callable[[dict[str, Any]], list[str]]
    path_pattern_args: Callable[[dict[str, Any]], list[str]]
    diff_output_preservation_args: Callable[[list[str]], list[str]]
    preprocess_settings_from_custom_attributes: Callable[[dict[str, Any]], dict[str, Any]]
    resolve_project_path: Callable[[Any], Path | None]
    dataset_path_value: Callable[[Any, dict[str, Any]], str]
    same_path_text: Callable[[Any, Any], bool]


CONFIG_PREPROCESS_SYMBOLS = (
    "_min_pixels_args",
    "_config_min_pixels",
    "_resolve_lowres_filter",
    "_truthy",
    "_optional_bool",
    "_caption_source_mode",
    "_explicit_caption_source_mode",
    "_caption_source_args",
    "_vocab_pack_args",
    "_first_explicit_caption_source_mode",
    "_optional_nonnegative_int",
    "_keep_tokens_args_for_row",
    "_positive_int",
    "_reuse_overwrite_args",
    "_require_cache_identity_args",
    "_preprocess_cache_batch_sizes",
    "_preprocess_precision_dtype",
    "_preprocess_settings_from_custom_attributes",
    "_resolve_project_path",
    "_load_toml_file",
    "_dataset_path_value",
    "_same_path_text",
    "_has_extra_path_override",
    "_split_diff_output_preservation_args",
    "_diff_output_preservation_args",
    "_dataset_rows",
    "_first_dataset_settings",
    "_build_caption_index_best_effort",
    "cmd_preprocess_config",
)

__all__ = (
    "PreprocessConfigDependencies",
    "CONFIG_PREPROCESS_SYMBOLS",
    *CONFIG_PREPROCESS_SYMBOLS,
)


def _min_pixels_args(*, deps: PreprocessConfigDependencies) -> list[str]:
    """Resolve the low-resolution threshold from the merged runtime config."""
    overrides = deps.path_overrides_value()
    if "drop_lowres_images" not in overrides and "min_pixels" not in overrides:
        return []
    if overrides.get("drop_lowres_images") is False:
        return ["--min_pixels", "0"]
    raw = overrides.get("min_pixels", 500_000)
    try:
        n = max(0, int(raw))
    except (TypeError, ValueError):
        return []
    return ["--min_pixels", str(n)]


def _config_min_pixels(*, deps: PreprocessConfigDependencies) -> int:
    """The configured ``min_pixels`` threshold, default 0.5MP."""
    raw = deps.path_overrides_value().get("min_pixels", 500_000)
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 500_000


def _resolve_lowres_filter(
    extra: list[str], *, deps: PreprocessConfigDependencies,
) -> tuple[list[str], list[str]]:
    """Reconcile low-res filtering convenience flags with forwarded args."""
    cleaned = list(extra)
    no_drop = "--no_drop_lowres" in cleaned
    drop = "--drop_lowres" in cleaned
    cleaned = [arg for arg in cleaned if arg not in ("--no_drop_lowres", "--drop_lowres")]

    if "--min_pixels" in cleaned:
        return [], cleaned
    if no_drop:
        return ["--min_pixels", "0"], cleaned
    if drop:
        return ["--min_pixels", str(deps.config_min_pixels())], cleaned
    return deps.min_pixels_args(), cleaned


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _optional_bool(value: Any, *, deps: PreprocessConfigDependencies) -> bool | None:
    if value is None:
        return None
    return deps.truthy(value)


def _caption_source_mode(
    value: Any = None,
    prefer_json: Any = None,
    *,
    deps: PreprocessConfigDependencies,
) -> str:
    raw = str(value or "").strip().lower().replace("-", "_")
    if raw in CAPTION_SOURCE_MODES:
        return raw
    aliases = {
        "text": "txt",
        ".txt": "txt",
        "same_stem_json": "json",
        ".json": "json",
        "captions.json": "captions_json",
        "captions-json": "captions_json",
        "diffpipeforge": "captions_json",
    }
    if raw in aliases:
        return aliases[raw]
    return "json" if deps.truthy(prefer_json) else "auto"


def _explicit_caption_source_mode(value: Any) -> bool:
    return bool(str(value or "").strip())


def _caption_source_args(
    value: Any,
    prefer_json: Any = None,
    *,
    deps: PreprocessConfigDependencies,
) -> list[str]:
    if not deps.explicit_caption_source_mode(value):
        return []
    return ["--caption_source_mode", deps.caption_source_mode(value, prefer_json)]


def _vocab_pack_args(*, deps: PreprocessConfigDependencies) -> list[str]:
    """Forward the optional Anima pack only when the merged config selects one."""
    value = str(deps.path_overrides_value().get("vocab_pack_path") or "").strip()
    return ["--vocab_pack_path", value] if value else []


def _first_explicit_caption_source_mode(*values: Any) -> Any:
    for value in values:
        if _explicit_caption_source_mode(value):
            return value
    return None


def _optional_nonnegative_int(value: Any) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def _keep_tokens_args_for_row(
    row: dict[str, Any], *, deps: PreprocessConfigDependencies,
) -> list[str]:
    env_tokens = deps.environ.get("KEEP_TOKENS")
    tokens = (
        deps.optional_nonnegative_int(env_tokens)
        if env_tokens and env_tokens.strip()
        else deps.optional_nonnegative_int(row.get("keep_tokens"))
    )
    separator = deps.environ.get("KEEP_TOKENS_SEPARATOR")
    if separator is None:
        separator = row.get("keep_tokens_separator")
    out: list[str] = []
    if tokens is not None and tokens > 0:
        out.extend(["--keep_tokens", str(tokens)])
    separator = str(separator or "").strip()
    if separator:
        out.extend(["--keep_tokens_separator", separator])
    return out


def _positive_int(value: Any) -> int | None:
    if isinstance(value, (list, tuple)):
        nums = [_positive_int(item) for item in value]
        nums = [item for item in nums if item is not None]
        return max(nums) if nums else None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _cache_reuse_values(source: Any) -> dict[str, Any]:
    if not isinstance(source, dict):
        return {}
    return {key: source[key] for key in _CACHE_REUSE_KEYS if key in source}


def _path_cache_reuse_overrides() -> dict[str, Any]:
    try:
        from library.config.io import load_path_overrides
    except ImportError:
        return {}
    try:
        overrides = load_path_overrides()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(
            f"[preprocess] warning: failed to load cache reuse path overrides ({type(exc).__name__})",
            file=sys.stderr,
            flush=True,
        )
        return {}
    return _cache_reuse_values(overrides)


def _cache_reuse_overrides(row: dict) -> dict[str, Any]:
    cfg = _cache_reuse_values(row)
    for source in (
        row.get("settings") if isinstance(row.get("settings"), dict) else {},
        _path_cache_reuse_overrides(),
    ):
        for key, value in _cache_reuse_values(source).items():
            cfg.setdefault(key, value)
    return cfg


def _reuse_overwrite_args(
    row: dict, *, kind: str, deps: PreprocessConfigDependencies,
) -> list[str]:
    """Return ``--overwrite`` when policy asks to rebuild VAE or TE."""
    from library.cache_pool.policy import parse_cache_reuse_policy

    policy = parse_cache_reuse_policy(_cache_reuse_overrides(row))
    overwrite = []
    if policy.force_rebuild:
        overwrite = ["--overwrite"]
    elif kind == "vae" and not policy.reuse_vae_latents:
        overwrite = ["--overwrite"]
    elif kind == "te" and not policy.reuse_text_encoder_cache:
        overwrite = ["--overwrite"]
    return [*overwrite, *deps.require_cache_identity_args(row)]


def _require_cache_identity_args(
    row: dict, *, deps: PreprocessConfigDependencies,
) -> list[str]:
    """Forward ``--require_cache_identity`` when the merged config asks for it."""
    settings = row.get("settings") if isinstance(row.get("settings"), dict) else {}
    for source in (row, settings):
        if "require_cache_identity" in source:
            return ["--require_cache_identity"] if deps.truthy(source["require_cache_identity"]) else []
    try:
        overrides = deps.path_overrides_value()
    except Exception:  # defensive: overrides are best-effort
        overrides = {}
    if "require_cache_identity" in overrides:
        return ["--require_cache_identity"] if deps.truthy(overrides["require_cache_identity"]) else []
    return []


def _preprocess_cache_batch_sizes(*, deps: PreprocessConfigDependencies) -> tuple[int | str, int | str]:
    from library.preprocess.batch_config import resolve_cache_batch_sizes

    return resolve_cache_batch_sizes(deps.path_overrides_value())


def _preprocess_precision_dtype(*, deps: PreprocessConfigDependencies) -> str:
    overrides = deps.path_overrides_value()
    raw = str(overrides.get("preprocess_precision_preference") or "").strip().lower()
    if not raw:
        mixed_precision = str(overrides.get("mixed_precision") or "").strip().lower()
        if mixed_precision == "fp16":
            raw = "fp16"
        elif mixed_precision == "no":
            raw = "fp32"
        else:
            raw = "bf16"
    return _PREPROCESS_PRECISION_ALIASES.get(raw, "bfloat16")


def _preprocess_settings_from_custom_attributes(
    attrs: dict[str, Any], *, deps: PreprocessConfigDependencies,
) -> dict[str, Any]:
    raw = attrs.get(RUNTIME_PREPROCESS_ATTR_KEY) if isinstance(attrs, dict) else None
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key in ("resolution", "min_bucket_reso", "max_bucket_reso", "bucket_reso_steps"):
        value = deps.positive_int(raw.get(key))
        if value is not None:
            out[key] = value
    if "bucket_no_upscale" in raw:
        out["bucket_no_upscale"] = raw.get("bucket_no_upscale")
    if "enable_bucket" in raw:
        out["enable_bucket"] = raw.get("enable_bucket")
    return out


def _resolve_project_path(value: Any, *, deps: PreprocessConfigDependencies) -> Path | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_absolute() else deps.root / path


def _load_toml_file(path: Path) -> dict[str, Any]:
    if tomllib is not None:
        with path.open("rb") as f:
            return tomllib.load(f)
    return _toml.load(path)


def _dataset_path_value(
    value: Any, overrides: dict[str, Any], *, deps: PreprocessConfigDependencies,
) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        return text.format_map({key: str(val) for key, val in overrides.items()})
    except (KeyError, ValueError, IndexError):
        return text


def _same_path_text(left: Any, right: Any) -> bool:
    def normalize(value: Any) -> str:
        return str(value or "").replace("\\", "/").rstrip("/")

    return bool(normalize(left)) and normalize(left) == normalize(right)


def _has_extra_path_override(extra: list[str], *flags: str) -> bool:
    prefixes = tuple(f"{flag}=" for flag in flags)
    return any(arg in flags or arg.startswith(prefixes) for arg in extra)


def _split_diff_output_preservation_args(
    extra: list[str], *, deps: PreprocessConfigDependencies,
) -> tuple[list[str], list[str]]:
    cleaned: list[str] = []
    dop_args: list[str] = []
    i = 0
    while i < len(extra):
        arg = extra[i]
        if arg in _DIFF_OUTPUT_PRESERVATION_FLAGS and i + 1 < len(extra):
            dop_args.extend([arg, extra[i + 1]])
            i += 2
        elif any(arg.startswith(f"{flag}=") for flag in _DIFF_OUTPUT_PRESERVATION_FLAGS):
            dop_args.append(arg)
            i += 1
        else:
            cleaned.append(arg)
            i += 1
    return cleaned, dop_args


def _diff_output_preservation_args(
    explicit_args: list[str], *, deps: PreprocessConfigDependencies,
) -> list[str]:
    if explicit_args:
        return explicit_args

    overrides = deps.path_overrides_value()
    out: list[str] = []
    for key, flag in (
        ("diff_output_preservation_trigger", "--diff_output_preservation_trigger"),
        ("diff_output_preservation_class", "--diff_output_preservation_class"),
    ):
        value = str(overrides.get(key) or "").strip()
        if value:
            out.extend([flag, value])
    return out


def _dataset_general_values(
    data: dict[str, Any], *, deps: PreprocessConfigDependencies,
) -> dict[str, Any]:
    general = data.get("general") if isinstance(data.get("general"), dict) else {}
    return {
        "general": general,
        "caption_extension": str(general.get("caption_extension") or "").strip(),
        "prefer_json": deps.optional_bool(
            general.get("prefer_json_caption", general.get("prefer_json"))
        ),
        "caption_source_mode": str(general.get("caption_source_mode") or "").strip(),
        "keep_tokens": general.get("keep_tokens"),
        "keep_tokens_separator": general.get("keep_tokens_separator"),
    }


def _dataset_row(
    dataset: dict[str, Any],
    subset: dict[str, Any],
    *,
    general_values: dict[str, Any],
    overrides: dict[str, Any],
    fallback_source: str,
    fallback_image: str,
    fallback_cache: str,
    deps: PreprocessConfigDependencies,
) -> dict[str, Any] | None:
    general = general_values["general"]
    image_dir = deps.dataset_path_value(subset.get("image_dir") or fallback_image, overrides)
    cache_dir = deps.dataset_path_value(subset.get("cache_dir") or fallback_cache, overrides)
    text_cache_dir = (
        deps.dataset_path_value(subset.get("text_cache_dir"), overrides)
        if str(subset.get("text_cache_dir") or "").strip()
        else ""
    )
    cond_cache_dir = (
        deps.dataset_path_value(subset.get("cond_cache_dir"), overrides)
        if str(subset.get("cond_cache_dir") or "").strip()
        else ""
    )
    attrs = subset.get("custom_attributes")
    if not isinstance(attrs, dict):
        attrs = {}
    if attrs.get("source_dir"):
        source_dir = deps.dataset_path_value(attrs.get("source_dir"), overrides)
    elif image_dir and deps.same_path_text(image_dir, fallback_image):
        source_dir = deps.dataset_path_value(fallback_source or image_dir, overrides)
    else:
        source_dir = image_dir or deps.dataset_path_value(fallback_source, overrides)
    if not image_dir and not source_dir:
        return None
    row = dict(dataset)
    row.pop("subsets", None)
    row.update(deps.preprocess_settings_from_custom_attributes(attrs))
    row.update(
        {
            "source_image_dir": source_dir,
            "resized_image_dir": image_dir,
            "lora_cache_dir": cache_dir,
            "text_cache_dir": text_cache_dir,
            "cond_cache_dir": cond_cache_dir,
            "recursive": subset.get("recursive", dataset.get("recursive", True)),
            "path_pattern": subset.get("path_pattern", dataset.get("path_pattern", "*")),
        }
    )
    prefer_json = deps.optional_bool(
        dataset.get("prefer_json_caption", subset.get("prefer_json_caption"))
    )
    if prefer_json is None:
        prefer_json = general_values["prefer_json"]
    if prefer_json is not None:
        row["prefer_json_caption"] = prefer_json
    caption_source_mode = deps.first_explicit_caption_source_mode(
        dataset.get("caption_source_mode"),
        subset.get("caption_source_mode"),
        general_values["caption_source_mode"],
    )
    if caption_source_mode is not None:
        row["caption_source_mode"] = deps.caption_source_mode(caption_source_mode, prefer_json)
    caption_extension = str(
        dataset.get(
            "caption_extension",
            subset.get("caption_extension", general_values["caption_extension"]),
        )
        or ""
    ).strip()
    if caption_extension:
        row["caption_extension"] = caption_extension
    keep_tokens = subset.get("keep_tokens", dataset.get("keep_tokens", general_values["keep_tokens"]))
    if keep_tokens is not None:
        row["keep_tokens"] = keep_tokens
    if "keep_tokens_separator" in subset:
        row["keep_tokens_separator"] = subset["keep_tokens_separator"]
    elif "keep_tokens_separator" in dataset:
        row["keep_tokens_separator"] = dataset["keep_tokens_separator"]
    elif "keep_tokens_separator" in general:
        row["keep_tokens_separator"] = general_values["keep_tokens_separator"]
    return row


def _dataset_rows(
    dataset_config: Any,
    overrides: dict[str, Any] | None = None,
    *,
    deps: PreprocessConfigDependencies,
) -> list[dict[str, Any]]:
    overrides = overrides or {}
    explicit = dataset_config not in (None, "")
    path = deps.resolve_project_path(dataset_config)
    if path is None or not path.is_file():
        if explicit:
            raise FileNotFoundError(f"dataset_config does not exist: {path or dataset_config}")
        return []
    try:
        data = deps.load_toml_file(path)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"could not parse dataset_config {path}: {exc}") from exc
    datasets = data.get("datasets")
    if not isinstance(datasets, list):
        raise TypeError(f"dataset_config.datasets must be a list in {path}")
    if not datasets:
        raise ValueError(f"dataset_config contains no datasets: {path}")
    general_values = _dataset_general_values(data, deps=deps)

    rows: list[dict[str, Any]] = []
    fallback_source = str(overrides.get("source_image_dir") or "")
    fallback_image = str(overrides.get("resized_image_dir") or fallback_source)
    fallback_cache = str(overrides.get("lora_cache_dir") or "")
    for dataset in datasets:
        if not isinstance(dataset, dict):
            continue
        subsets = dataset.get("subsets") or []
        if not isinstance(subsets, list):
            continue
        for subset in subsets:
            if not isinstance(subset, dict):
                continue
            row = _dataset_row(
                dataset,
                subset,
                general_values=general_values,
                overrides=overrides,
                fallback_source=fallback_source,
                fallback_image=fallback_image,
                fallback_cache=fallback_cache,
                deps=deps,
            )
            if row is not None:
                rows.append(row)
    if not rows:
        raise ValueError(f"dataset_config contains no valid dataset subsets: {path}")
    return rows


def _first_dataset_settings(
    dataset_config: Any, *, deps: PreprocessConfigDependencies,
) -> dict[str, Any]:
    explicit = dataset_config not in (None, "")
    path = deps.resolve_project_path(dataset_config)
    if path is None or not path.is_file():
        if explicit:
            raise FileNotFoundError(f"dataset_config does not exist: {path or dataset_config}")
        return {}
    try:
        data = deps.load_toml_file(path)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"could not parse dataset_config {path}: {exc}") from exc
    datasets = data.get("datasets")
    if not isinstance(datasets, list):
        raise TypeError(f"dataset_config.datasets must be a list in {path}")
    if not datasets:
        raise ValueError(f"dataset_config contains no datasets: {path}")
    first = datasets[0] if datasets and isinstance(datasets[0], dict) else {}
    if not isinstance(first, dict):
        return {}
    first = dict(first)
    first.pop("subsets", None)
    return first


def _build_caption_index_best_effort(*, deps: PreprocessConfigDependencies) -> None:
    """Build caption-index when its optional vocab is already available."""
    vocab = deps.path("caption_index_vocab", _CAPTION_INDEX_VOCAB)
    if not deps.exists(vocab):
        print(
            "  [preprocess] skipping caption-index: tagger vocab not found at "
            f"{vocab}. Run `python tasks.py download-tagger`, then "
            "`python tasks.py caption-index` if the selected method needs it."
        )
        return

    try:
        deps.cmd_caption_index([])
    except (SystemExit, OSError, Exception) as e:  # noqa: BLE001
        print(f"  [preprocess] caption-index build failed: {e}")


def _parse_preprocess_config_args(
    extra: list[str], *, deps: PreprocessConfigDependencies,
) -> tuple[str, str, str, str, str, list[str], list[str]]:
    args = list(extra)
    cfg_path: str | None = None
    src_dir: str | None = None
    vae_path = deps.path("vae", "models/vae/qwen_image_vae.safetensors")
    qwen3_path = deps.path("qwen3", "models/text_encoders/qwen_3_06b_base.safetensors")
    dit_path = deps.path(
        "pretrained_model_name_or_path",
        "models/diffusion_models/anima-base-v1.0.safetensors",
    )
    explicit_dop_args: list[str] = []
    rest: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--dataset_config" and i + 1 < len(args):
            cfg_path = args[i + 1]
            i += 2
        elif args[i] == "--src" and i + 1 < len(args):
            src_dir = args[i + 1]
            i += 2
        elif args[i] == "--vae" and i + 1 < len(args):
            vae_path = args[i + 1]
            i += 2
        elif args[i] == "--qwen3" and i + 1 < len(args):
            qwen3_path = args[i + 1]
            i += 2
        elif args[i] == "--dit" and i + 1 < len(args):
            dit_path = args[i + 1]
            i += 2
        elif args[i] in _DIFF_OUTPUT_PRESERVATION_FLAGS and i + 1 < len(args):
            explicit_dop_args.extend([args[i], args[i + 1]])
            i += 2
        elif any(args[i].startswith(f"{flag}=") for flag in _DIFF_OUTPUT_PRESERVATION_FLAGS):
            explicit_dop_args.append(args[i])
            i += 1
        else:
            rest.append(args[i])
            i += 1
    if not cfg_path or not src_dir:
        raise SystemExit("preprocess-config requires --dataset_config <path> and --src <dir>")
    return cfg_path, src_dir, vae_path, qwen3_path, dit_path, explicit_dop_args, rest


def _load_preprocess_config(
    cfg_path: str, *, deps: PreprocessConfigDependencies,
) -> dict[str, Any]:
    last_err: OSError | None = None
    for attempt in range(10):
        try:
            return deps.load_toml_file(Path(cfg_path))
        except PermissionError as e:
            last_err = e
            time.sleep(0.2 * (attempt + 1))
    raise SystemExit(
        f"could not read {cfg_path} after retrying (last error: {last_err}). "
        "If this persists, exclude the dataset/temp dir from your antivirus."
    )


def _collect_preprocess_config_entries(
    cfg: dict[str, Any], *, cfg_path: str, deps: PreprocessConfigDependencies,
) -> list[dict[str, Any]]:
    general = cfg.get("general") if isinstance(cfg.get("general"), dict) else {}
    general_prefer_json = deps.optional_bool(general.get("prefer_json_caption", general.get("prefer_json")))
    general_caption_source_mode = str(general.get("caption_source_mode") or "").strip()
    general_caption_extension = str(general.get("caption_extension") or ".txt").strip() or ".txt"
    general_keep_tokens = general.get("keep_tokens")
    general_keep_tokens_separator = general.get("keep_tokens_separator")

    subset_entries: list[dict[str, Any]] = []
    for dataset in cfg.get("datasets") or []:
        if not isinstance(dataset, dict):
            continue
        for subset in dataset.get("subsets") or []:
            if not isinstance(subset, dict) or not subset.get("image_dir"):
                continue
            prefer_json = deps.optional_bool(
                dataset.get("prefer_json_caption", subset.get("prefer_json_caption"))
            )
            if prefer_json is None:
                prefer_json = general_prefer_json
            prefer_json = bool(prefer_json)
            caption_source_mode = deps.first_explicit_caption_source_mode(
                dataset.get("caption_source_mode"),
                subset.get("caption_source_mode"),
                general_caption_source_mode,
            )
            caption_extension = str(
                dataset.get(
                    "caption_extension",
                    subset.get("caption_extension", general_caption_extension),
                )
                or ".txt"
            ).strip() or ".txt"
            keep_tokens = subset.get("keep_tokens", dataset.get("keep_tokens", general_keep_tokens))
            if "keep_tokens_separator" in subset:
                keep_tokens_separator = subset["keep_tokens_separator"]
            elif "keep_tokens_separator" in dataset:
                keep_tokens_separator = dataset["keep_tokens_separator"]
            else:
                keep_tokens_separator = general_keep_tokens_separator
            subset_entries.append({
                "subset": subset,
                "keep_tokens": keep_tokens,
                "keep_tokens_separator": keep_tokens_separator,
                "prefer_json": prefer_json,
                "caption_source_mode": caption_source_mode,
                "caption_extension": caption_extension,
                "recursive": subset.get("recursive", dataset.get("recursive", True)),
                "path_pattern": subset.get("path_pattern", dataset.get("path_pattern", "*")),
            })
    if not subset_entries:
        raise SystemExit(f"no [[datasets.subsets]] with image_dir in {cfg_path}")
    return subset_entries


def _preprocess_config_filter_row(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "recursive": entry.get("recursive", True),
        "path_pattern": entry.get("path_pattern", "*"),
    }


def _preprocess_config_resize_command(
    entry: dict[str, Any], src_dir: str, rest: list[str], *, deps: PreprocessConfigDependencies,
) -> list[str]:
    filter_row = _preprocess_config_filter_row(entry)
    return [
        deps.python,
        "-m",
        "scripts.preprocess.resize_images",
        "--src",
        src_dir,
        "--dst",
        entry["subset"]["image_dir"],
        "--no_copy_captions",
        "--min_pixels",
        "0",
        "--bucket_reso_steps",
        "64",
        *deps.recursive_args(filter_row),
        *deps.path_pattern_args(filter_row),
        *rest,
    ]


def _preprocess_config_vae_command(
    entry: dict[str, Any],
    vae_path: str,
    dtype: str,
    vae_batch_size: int | str,
    policy: Any,
    *,
    deps: PreprocessConfigDependencies,
) -> list[str]:
    filter_row = _preprocess_config_filter_row(entry)
    subset = entry["subset"]
    command = [
        deps.python,
        "-m",
        "scripts.preprocess.cache_latents",
        "--dir",
        subset["image_dir"],
        *( ["--cache_dir", str(subset["cache_dir"]).strip()] if str(subset.get("cache_dir") or "").strip() else [] ),
        "--vae",
        vae_path,
        *policy.config_vae_family_args,
        "--batch_size",
        str(vae_batch_size),
        "--dtype",
        dtype,
        "--chunk_size",
        "64",
        *deps.recursive_args(filter_row),
        *deps.path_pattern_args(filter_row),
    ]
    return command


def _preprocess_config_te_command(
    entry: dict[str, Any],
    src_dir: str,
    qwen3_path: str,
    dit_path: str,
    dtype: str,
    text_batch_size: int | str,
    explicit_dop_args: list[str],
    *,
    deps: PreprocessConfigDependencies,
) -> list[str]:
    subset = entry["subset"]
    image_dir = subset["image_dir"]
    latent_cache_dir = str(subset.get("cache_dir") or "").strip()
    text_cache_dir = str(subset.get("text_cache_dir") or "").strip() or latent_cache_dir or str(image_dir)
    prefer_json = bool(entry["prefer_json"])
    filter_row = _preprocess_config_filter_row(entry)
    source_args = _caption_source_args(entry.get("caption_source_mode"), prefer_json, deps=deps)
    return [
        deps.python,
        "-m",
        "scripts.preprocess.cache_text_embeddings",
        "--dir",
        src_dir,
        "--cache_dir",
        text_cache_dir,
        "--qwen3",
        qwen3_path,
        "--dit",
        dit_path,
        "--batch_size",
        str(text_batch_size),
        "--dtype",
        dtype,
        *source_args,
        "--caption_extension",
        str(entry.get("caption_extension") or ".txt"),
        *deps.keep_tokens_args_for_row(entry),
        *( ["--prefer_json_caption"] if prefer_json else [] ),
        *deps.diff_output_preservation_args(explicit_dop_args),
        *deps.recursive_args(filter_row),
        *deps.path_pattern_args(filter_row),
    ]


def _run_preprocess_config_entry(
    entry: dict[str, Any],
    *,
    src_dir: str,
    vae_path: str,
    qwen3_path: str,
    dit_path: str,
    dtype: str,
    vae_batch_size: int | str,
    text_batch_size: int | str,
    policy: Any,
    explicit_dop_args: list[str],
    rest: list[str],
    deps: PreprocessConfigDependencies,
) -> None:
    deps.run(_preprocess_config_resize_command(entry, src_dir, rest, deps=deps))
    deps.run(_preprocess_config_vae_command(
        entry, vae_path, dtype, vae_batch_size, policy, deps=deps,
    ))
    subset = entry["subset"]
    image_dir = subset["image_dir"]
    latent_cache_dir = str(subset.get("cache_dir") or "").strip()
    text_cache_dir = str(subset.get("text_cache_dir") or "").strip() or latent_cache_dir or str(image_dir)
    filter_row = _preprocess_config_filter_row(entry)
    if policy.config_te_runner is not None:
        policy.config_te_runner(
            {
                **filter_row,
                "source_image_dir": src_dir,
                "text_cache_dir": text_cache_dir,
                "prefer_json_caption": bool(entry["prefer_json"]),
                "caption_source_mode": entry.get("caption_source_mode"),
                "caption_extension": entry.get("caption_extension"),
                "keep_tokens": entry.get("keep_tokens"),
                "keep_tokens_separator": entry.get("keep_tokens_separator"),
            },
            ["--qwen3", qwen3_path, "--min_pixels", "0"],
        )
        return
    deps.run(_preprocess_config_te_command(
        entry,
        src_dir,
        qwen3_path,
        dit_path,
        dtype,
        text_batch_size,
        explicit_dop_args,
        deps=deps,
    ))


def cmd_preprocess_config(extra, *, deps: PreprocessConfigDependencies):
    """Preprocess the exact directories named in a ``--dataset_config`` TOML."""
    (
        cfg_path,
        src_dir,
        vae_path,
        qwen3_path,
        dit_path,
        explicit_dop_args,
        rest,
    ) = _parse_preprocess_config_args(extra, deps=deps)
    policy = deps.preprocess_family_policy(deps.model_family())
    dtype = policy.vae_dtype()
    vae_batch_size, text_batch_size = deps.preprocess_cache_batch_sizes()
    cfg = _load_preprocess_config(cfg_path, deps=deps)
    entries = _collect_preprocess_config_entries(cfg, cfg_path=cfg_path, deps=deps)
    for entry in entries:
        _run_preprocess_config_entry(
            entry,
            src_dir=src_dir,
            vae_path=vae_path,
            qwen3_path=qwen3_path,
            dit_path=dit_path,
            dtype=dtype,
            vae_batch_size=vae_batch_size,
            text_batch_size=text_batch_size,
            policy=policy,
            explicit_dop_args=explicit_dop_args,
            rest=rest,
            deps=deps,
        )
