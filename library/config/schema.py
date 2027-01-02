"""Config key schema and TOML validation.

The schema is seeded at runtime by walking ``train.setup_parser()._actions``
(via :func:`populate_schema`). TOML-only or non-argparse keys are registered
manually via ``extras``.

Once populated, :func:`validate_entry` is the single place that decides:

* whether a key is known (or an alias of one),
* whether a value is within declared ``choices``,
* type-coercion of soft mismatches (e.g. TOML ``1`` where ``float`` is wanted).

Warnings get a ``file:line`` locator when possible so a typo in
``configs/methods/lora.toml`` surfaces with the exact offending line before
a two-hour run starts.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, replace
from typing import Any, Optional

from library.config.normalize import (
    JETFIRE_DX_CACHE_DEFAULTS,
    normalize_base_compute_input,
    normalize_block_int8_alias,
    normalize_jetfire_dx_cache_option,
)


class ConfigSchemaError(ValueError):
    """Raised when strict-mode schema validation rejects a key/value."""


@dataclass(frozen=True)
class ConfigKey:
    name: str
    type: str = "str"  # "int" | "float" | "str" | "bool" | "path" | "list[str]" | ...
    default: Any = None
    choices: tuple = ()
    nargs: Any = None
    action: str = "store"
    help: str = ""
    aliases: tuple = ()
    source: str = "argparse"


CONFIG_SCHEMA: dict[str, ConfigKey] = {}
ALIAS_MAP: dict[str, str] = {}


# ---------------------------------------------------------------------------
# Introspection helpers
# ---------------------------------------------------------------------------

_BOOL_ACTIONS = {"_StoreTrueAction", "_StoreFalseAction"}


def _action_type_str(action: argparse.Action) -> str:
    cls = action.__class__.__name__
    if cls in _BOOL_ACTIONS or cls == "BooleanOptionalAction":
        return "bool"
    t = action.type
    if t is None:
        return "str"
    if t is int:
        return "int"
    if t is float:
        return "float"
    if t in (str, normalize_block_int8_alias, normalize_base_compute_input):
        return "str"
    name = getattr(t, "__name__", str(t))
    if name in ("Path", "PosixPath", "WindowsPath"):
        return "path"
    return name


def _nargs_wrap(base: str, nargs: Any) -> str:
    if nargs in ("*", "+") or isinstance(nargs, int):
        return f"list[{base}]"
    return base


def _key_from_action(action: argparse.Action) -> Optional[ConfigKey]:
    name: Optional[str] = None
    for opt in action.option_strings:
        if opt.startswith("--"):
            name = opt[2:]
            break
    if name is None:
        return None
    name = name.replace("-", "_")
    base = _action_type_str(action)
    tstr = base if base == "bool" else _nargs_wrap(base, action.nargs)
    choices = tuple(action.choices) if action.choices else ()
    return ConfigKey(
        name=name,
        type=tstr,
        default=action.default,
        choices=choices,
        nargs=action.nargs,
        action=action.__class__.__name__,
        help=(action.help or "").strip(),
    )



def ensure_cache_reuse_schema_keys() -> None:
    """Register WebUI preprocess cache-reuse keys (manual, not argparse)."""
    CONFIG_SCHEMA.setdefault(
        "reuse_dataset_cache_copy",
        ConfigKey(
            name="reuse_dataset_cache_copy",
            type="bool",
            default=True,
            help=(
                "When true, WebUI mounts shared cache_pool resized/lora into the "
                "run dataset_cache instead of always copytree-ing a private tree."
            ),
            source="manual",
        ),
    )
    CONFIG_SCHEMA.setdefault(
        "reuse_vae_latents",
        ConfigKey(
            name="reuse_vae_latents",
            type="bool",
            default=True,
            help="When true, skip VAE latent encode if matching sidecars exist.",
            source="manual",
        ),
    )
    CONFIG_SCHEMA.setdefault(
        "reuse_text_encoder_cache",
        ConfigKey(
            name="reuse_text_encoder_cache",
            type="bool",
            default=True,
            help="When true, skip text-encoder cache encode if matching sidecars exist.",
            source="manual",
        ),
    )
    CONFIG_SCHEMA.setdefault(
        "cache_fingerprint_mode",
        ConfigKey(
            name="cache_fingerprint_mode",
            type="str",
            default="light",
            choices=("light", "content"),
            help=(
                "Fingerprint mode for shared cache pool keys: light uses "
                "path+size+mtime; content also hashes input image/caption bytes."
            ),
            source="manual",
        ),
    )
    CONFIG_SCHEMA.setdefault(
        "force_rebuild_preprocess_cache",
        ConfigKey(
            name="force_rebuild_preprocess_cache",
            type="bool",
            default=False,
            help=(
                "When true, rebuild preprocess caches for this run into private "
                "run dirs (does not silently overwrite shared pool)."
            ),
            source="manual",
        ),
    )


def populate_schema(
    parser: argparse.ArgumentParser,
    extras: Optional[dict[str, ConfigKey]] = None,
) -> None:
    """(Re)populate ``CONFIG_SCHEMA`` from a parser's actions + manual extras.

    Idempotent: replaces the previous contents. Call this once after
    ``setup_parser()`` in ``train.py``; tests may call it directly.
    """
    CONFIG_SCHEMA.clear()
    ALIAS_MAP.clear()
    for action in parser._actions:
        if isinstance(action, (argparse._HelpAction,)):
            continue
        if action.__class__.__name__ == "_VersionAction":
            continue
        key = _key_from_action(action)
        if key is None:
            continue
        CONFIG_SCHEMA[key.name] = key

    # Back-compat aliases: the cache surface collapsed from four flags
    # (cache_latents{,_to_disk}, cache_text_encoder_outputs{,_to_disk}) to two
    # semantic knobs. Old configs / snapshots still resolve onto the new keys.
    for _canon, _old in (
        ("use_vae_cache", ("cache_latents", "cache_latents_to_disk")),
        ("sample_vae_decode", ("qwen_sample_vae_decode",)),
        (
            "use_text_cache",
            ("cache_text_encoder_outputs", "cache_text_encoder_outputs_to_disk"),
        ),
    ):
        if _canon in CONFIG_SCHEMA:
            CONFIG_SCHEMA[_canon] = replace(
                CONFIG_SCHEMA[_canon],
                aliases=CONFIG_SCHEMA[_canon].aliases + _old,
            )

    # Manual TOML-only / non-argparse extras. `base_config` is the only one
    # essential today; future methods can extend via ``extras``.
    CONFIG_SCHEMA.setdefault(
        "base_config",
        ConfigKey(
            name="base_config",
            type="str",
            default=None,
            help=(
                "Relative path to a parent TOML whose keys are merged before "
                "this file. Resolved recursively."
            ),
            source="manual",
        ),
    )

    # Top-level dataset path overrides — consumed by tasks.py preprocess and
    # by load_dataset_config_from_base for `{...}` template substitution in
    # the dataset blueprint subset. Presets / methods can override.
    for _key, _default, _help in (
        (
            "source_image_dir",
            "image_dataset",
            "Where raw images and .txt captions live. Read by scripts/preprocess/resize_images.py and scripts/preprocess/cache_text_embeddings.py.",
        ),
        (
            "resized_image_dir",
            "post_image_dataset/resized",
            "Where scripts/preprocess/resize_images.py writes VAE-aligned PNGs. Also resolved into the dataset subset's image_dir at training time.",
        ),
        (
            "lora_cache_dir",
            "post_image_dataset/lora",
            "Where scripts/preprocess/cache_latents.py and cache_text_embeddings.py write VAE/TE caches. Also resolved into the dataset subset's cache_dir.",
        ),
    ):
        CONFIG_SCHEMA.setdefault(
            _key,
            ConfigKey(
                name=_key,
                type="path",
                default=_default,
                help=_help,
                source="manual",
            ),
        )

    # Preprocess input filter — consumed by scripts/tasks/preprocess.py (forwarded
    # to scripts/preprocess/resize_images.py and scripts/preprocess/cache_text_embeddings.py as
    # ``--min_pixels``). Not an argparse arg on train.py — preprocess reads it
    # straight from the merged config chain via load_path_overrides().
    CONFIG_SCHEMA.setdefault(
        "drop_lowres_images",
        ConfigKey(
            name="drop_lowres_images",
            type="bool",
            default=True,
            help=(
                "When true, the preprocess auto-chain skips source images "
                "smaller than ``min_pixels`` (see below) so they never enter "
                "the resize/VAE/TE caches. Set false to keep every image."
            ),
            source="manual",
        ),
    )
    CONFIG_SCHEMA.setdefault(
        "min_pixels",
        ConfigKey(
            name="min_pixels",
            type="int",
            default=500_000,
            help=(
                "Pixel-count threshold for ``drop_lowres_images`` "
                "(default 500_000 = 0.5MP). Forwarded to "
                "scripts/preprocess/resize_images.py + cache_text_embeddings.py as "
                "``--min_pixels``. Ignored when ``drop_lowres_images=false``."
            ),
            source="manual",
        ),
    )

    ensure_cache_reuse_schema_keys()

    # Percent-based multi-dataset curriculum (WebUI 分阶段调度).
    # stage_schedule is a TOML array of tables, e.g.
    #   [[stage_schedule]]  — not valid; use inline array of tables:
    #   stage_schedule = [ { name = "low", subset_index = 0, start_pct = 0.0, end_pct = 0.5 }, ... ]
    CONFIG_SCHEMA.setdefault(
        "stage_schedule_enabled",
        ConfigKey(
            name="stage_schedule_enabled",
            type="bool",
            default=False,
            help=(
                "When true, training switches active dataset subsets by percent of "
                "max_train_steps using ``stage_schedule``. Caches must be prebuilt."
            ),
            source="manual",
        ),
    )
    CONFIG_SCHEMA.setdefault(
        "stage_schedule",
        ConfigKey(
            name="stage_schedule",
            type="list",
            default=None,
            help=(
                "Curriculum stages: list of {name, subset_index, start_pct, end_pct}. "
                "Percentages are 0..1 of max_train_steps; stages must cover 0..1 without gaps."
            ),
            source="manual",
        ),
    )
    CONFIG_SCHEMA.setdefault(
        "stage_schedule_target_groups",
        ConfigKey(
            name="stage_schedule_target_groups",
            type="list",
            default=None,
            help=(
                "Internal Web runtime mapping from source dataset rows to "
                "materialized DatasetGroup member indices."
            ),
            source="manual",
        ),
    )
    for _key, _default, _help in (
        (
            "preprocess_memory_profile",
            "auto",
            "Preprocess cache memory profile. auto probes VAE/text batches upward from 1 with CUDA OOM backoff; other profiles use fixed batch sizes.",
        ),
        (
            "preprocess_vae_cache_batch_size",
            "auto",
            "VAE cache batch size. auto follows the profile; with profile=auto it searches per resolution from 1 and retries CUDA OOM at a smaller batch.",
        ),
        (
            "preprocess_text_cache_batch_size",
            "auto",
            "Text cache batch size. auto follows the profile; with profile=auto it searches from 1 over flattened captions. Positive integers remain fixed.",
        ),
        (
            "preprocess_precision_preference",
            "bf16",
            "Preprocess compute precision preference. Controls the dtype forwarded to scripts/preprocess/cache_latents.py and cache_text_embeddings.py.",
        ),
    ):
        CONFIG_SCHEMA.setdefault(
            _key,
            ConfigKey(
                name=_key,
                type="str",
                default=_default,
                choices=("bf16", "fp16", "fp32")
                if _key == "preprocess_precision_preference"
                else (),
                help=_help,
                source="manual",
            ),
        )

    if extras:
        for k, v in extras.items():
            CONFIG_SCHEMA[k] = v

    for k, v in CONFIG_SCHEMA.items():
        for a in v.aliases:
            ALIAS_MAP[a] = k


def get_schema() -> dict[str, ConfigKey]:
    return CONFIG_SCHEMA


def resolve_alias(key: str) -> str:
    return ALIAS_MAP.get(key, key)


def is_known_key(key: str) -> bool:
    return resolve_alias(key) in CONFIG_SCHEMA


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _coerce_value(spec: ConfigKey, value: Any) -> Any:
    t = spec.type
    if spec.name in JETFIRE_DX_CACHE_DEFAULTS:
        return normalize_jetfire_dx_cache_option(spec.name, value)
    if spec.name == "base_compute" and isinstance(value, str):
        return normalize_base_compute_input(value)
    if spec.name == "seed":
        if value is None:
            return None
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value <= 0xFFFFFFFF
        ):
            raise ValueError(
                f"expected integer seed in 0..2**32-1, got {value!r}"
            )
        return value
    if t.startswith("list["):
        return value
    if value is None:
        return value
    if t == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                return True
            if normalized in {"0", "false", "no", "off"}:
                return False
        if isinstance(value, int) and not isinstance(value, bool) and value in {0, 1}:
            return bool(value)
        raise ValueError(f"expected bool, got {value!r}")
    if t == "float":
        if isinstance(value, bool):
            raise ValueError(f"expected float, got {value!r}")
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str) and value.strip():
            try:
                return float(value.strip())
            except ValueError as exc:
                raise ValueError(f"expected float, got {value!r}") from exc
        raise ValueError(f"expected float, got {value!r}")
    if t == "int":
        if isinstance(value, bool):
            raise ValueError(f"expected int, got {value!r}")
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str) and value.strip():
            try:
                return int(value.strip(), 10)
            except ValueError as exc:
                raise ValueError(f"expected int, got {value!r}") from exc
        raise ValueError(f"expected int, got {value!r}")
    if t == "path" and not isinstance(value, str):
        return str(value)
    return value


def find_line(text: Optional[str], key: str) -> Optional[int]:
    """Best-effort line locator for a flat TOML assignment."""
    if not text:
        return None
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=")
    for i, line in enumerate(text.splitlines(), 1):
        if pattern.match(line):
            return i
    return None


def validate_entry(
    key: str,
    value: Any,
    *,
    source: Optional[str] = None,
    line: Optional[int] = None,
    strict: bool = False,
    logger: Any = None,
) -> tuple[str, Any]:
    """Validate & coerce a single (key, value).

    Returns ``(resolved_key, coerced_value)``. If the schema is empty (not yet
    populated), returns the input unchanged — this keeps ``load_method_preset``
    usable in contexts that never call ``populate_schema``.
    """
    if not CONFIG_SCHEMA:
        return key, value

    resolved = resolve_alias(key)
    loc = source or "<config>"
    if line is not None:
        loc = f"{loc}:{line}"

    if resolved not in CONFIG_SCHEMA:
        msg = f"[config] {loc}: unknown key {key!r}"
        if strict:
            raise ConfigSchemaError(msg)
        if logger is not None:
            logger.warning(msg)
        return key, value

    spec = CONFIG_SCHEMA[resolved]
    try:
        coerced = _coerce_value(spec, value)
    except (TypeError, ValueError) as exc:
        if resolved in JETFIRE_DX_CACHE_DEFAULTS:
            raise ConfigSchemaError(f"[config] {loc}: {exc}") from exc
        msg = (
            f"[config] {loc}: {resolved!r} expects {spec.type}, "
            f"got {value!r}"
        )
        raise ConfigSchemaError(msg) from exc

    if spec.choices and coerced not in spec.choices:
        # argparse tolerates ``None`` when it's the declared default; argparse
        # puts ``None`` into ``choices`` explicitly in a few places.
        if not (coerced is None and None in spec.choices):
            msg = (
                f"[config] {loc}: {resolved!r} = {coerced!r} "
                f"not in choices {list(spec.choices)}"
            )
            if strict:
                raise ConfigSchemaError(msg)
            if logger is not None:
                logger.warning(msg)

    return resolved, coerced
