"""Dataset row normalize/document helpers extracted from datasets service.

Pure-ish helpers for converting dataset editor rows, defaults, and TOML docs.
Path display/resolution stays local so this module can be shared by the editor
and preset APIs without depending on the config facade.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import tomlkit

logger = logging.getLogger(__name__)

from library.config.normalize import to_plain_config
from library.datasets.mask_mode import (
    MASK_MODE_EXTERNAL,
    MASK_MODE_NONE,
    normalize_mask_mode,
)
from library.datasets.subsets import normalize_sample_ratio
from library.env import expand_env_vars, get_configs_root, load_dotenv
from library.preprocess.captions import normalize_caption_source_mode
from web.services.config import paths as _config_paths
from web.services.config.dataset_edit_pairs import LAYOUT_KEY
from web.services.config.common import (
    _bool_value,
    _nonnegative_float,
    _nonnegative_int,
    _positive_int,
)
from web.services.config.metadata import (
    CAPTION_SOURCE_AUTO,
    CAPTION_SOURCE_JSON,
    DATASET_SETTING_KEYS,
    DEFAULT_LORA_CACHE_DIR,
    DEFAULT_NL_TAG_MIX_TAG_RATIO,
    DEFAULT_RESIZED_IMAGE_DIR,
    NL_TAG_MIX_ATTR_KEY,
    PREPROCESS_DATASET_SETTING_ORDER,
    RUNTIME_PREPROCESS_ATTR_KEY,
    TRIGGER_CLONE_ATTR_KEY,
    WEBUI_DATASET_DEFAULTS_ATTR_KEY,
)

ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = get_configs_root()

load_dotenv()

_PRESERVED_DATASET_FIELDS = "preserved_dataset_fields"
_PRESERVED_SUBSET_FIELDS = "preserved_subset_fields"
_PRESERVED_CUSTOM_ATTRIBUTES = "preserved_custom_attributes"
_PRESERVED_GENERAL_FIELDS = "preserved_general_fields"
_PRESERVED_GENERAL_CUSTOM_ATTRIBUTES = "preserved_general_custom_attributes"
_MANAGED_GENERAL_FIELDS = frozenset(
    {"caption_extension", "keep_tokens", "keep_tokens_separator", "custom_attributes"}
)
_MANAGED_GENERAL_CUSTOM_ATTRIBUTES = frozenset(
    {WEBUI_DATASET_DEFAULTS_ATTR_KEY, LAYOUT_KEY}
)
_MANAGED_DATASET_FIELDS = frozenset(DATASET_SETTING_KEYS | {"batch_size", "subsets"})
_MANAGED_SUBSET_FIELDS = frozenset(
    {
        "image_dir",
        "cache_dir",
        "num_repeats",
        "is_reg",
        "recursive",
        "path_pattern",
        "mask_mode",
        "mask_dir",
        "alpha_mask",
        "flip_aug",
        "text_cache_dir",
        "cond_cache_dir",
        "reference_image_dir",
        "sample_ratio",
        "custom_attributes",
    }
)
_MANAGED_CUSTOM_ATTRIBUTES = frozenset(
    {"source_dir", NL_TAG_MIX_ATTR_KEY, TRIGGER_CLONE_ATTR_KEY, RUNTIME_PREPROCESS_ATTR_KEY}
)
_LEGACY_REG_MASK_DIR = "post_image_dataset/reg_masks"


def _sync_from_facade() -> None:
    """Keep path roots aligned with the config_service facade / test patches.

    Avoid importing the facade here so pure helper callers can stay facade-free.
    """
    import sys

    global ROOT, CONFIGS_DIR
    facade = sys.modules.get("web.services.config_service")
    if facade is None:
        return
    if hasattr(facade, "ROOT"):
        ROOT = facade.ROOT
    if hasattr(facade, "CONFIGS_DIR"):
        CONFIGS_DIR = facade.CONFIGS_DIR


def _normalize_config_rel_path(rel_path: str) -> str:
    return _config_paths.normalize_config_rel_path(rel_path)


def _safe_resolve(rel_path: str) -> Path | None:
    _sync_from_facade()
    return _config_paths.safe_resolve(rel_path, root=ROOT, configs_dir=CONFIGS_DIR)


def _safe_config_subdir(subdir: str) -> Path | None:
    _sync_from_facade()
    return _config_paths.safe_config_subdir(subdir, configs_dir=CONFIGS_DIR)


def _resolve_project_path(value: str) -> Path:
    _sync_from_facade()
    return _config_paths.resolve_display_path(
        value,
        root=ROOT,
        configs_dir=CONFIGS_DIR,
        expand_env_vars_fn=expand_env_vars,
    )


def _display_path(path: Path) -> str:
    _sync_from_facade()
    return _config_paths.display_path(path, root=ROOT, configs_dir=CONFIGS_DIR)


def _derived_data_dir(source_path: Path, suffix: str) -> Path:
    parent = source_path.parent if source_path.name else source_path
    name = source_path.name or "dataset"
    return (parent / f"{name}_{suffix}").resolve()


def _single_dataset_config_from_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    source_dir = str(cfg.get("source_image_dir") or "image_dataset")
    image_dir = str(cfg.get("resized_image_dir") or DEFAULT_RESIZED_IMAGE_DIR)
    cache_dir = str(cfg.get("lora_cache_dir") or DEFAULT_LORA_CACHE_DIR)
    return {
        "general": {
            "caption_extension": ".txt",
            "keep_tokens": 3,
            "prefer_json_caption": False,
            "caption_source_mode": CAPTION_SOURCE_AUTO,
        },
        "datasets": [
            {
                "resolution": 1024,
                "batch_size": 1,
                "enable_bucket": True,
                "min_bucket_reso": 256,
                "max_bucket_reso": 1024,
                "bucket_reso_steps": 64,
                "bucket_no_upscale": False,
                "validation_split": 0.0,
                "validation_seed": 42,
                "subsets": [
                    {
                        "image_dir": image_dir,
                        "cache_dir": cache_dir,
                        "num_repeats": 1,
                        "mask_mode": MASK_MODE_NONE,
                        "custom_attributes": {"source_dir": source_dir},
                    }
                ],
            }
        ],
    }

def _webui_dataset_defaults_from_config(data: dict[str, Any]) -> dict[str, Any]:
    general = data.get("general") if isinstance(data, dict) else None
    attrs = general.get("custom_attributes") if isinstance(general, dict) else None
    raw = attrs.get(WEBUI_DATASET_DEFAULTS_ATTR_KEY) if isinstance(attrs, dict) else None
    return dict(raw) if isinstance(raw, dict) else {}


def _dataset_defaults_from_config(
    data: dict[str, Any],
    *,
    include_webui_defaults: bool = True,
) -> dict[str, Any]:
    defaults = {
        "resolution": _positive_int(_first_dataset_value(data, "resolution"), 1024),
        "batch_size": _positive_int(_first_dataset_value(data, "batch_size"), 1),
        "prior_loss_weight": _nonnegative_float(_first_dataset_value(data, "prior_loss_weight", 1.0), 1.0),
        "enable_bucket": bool(_first_dataset_value(data, "enable_bucket", True)),
        "min_bucket_reso": _positive_int(_first_dataset_value(data, "min_bucket_reso"), 256),
        "max_bucket_reso": _positive_int(_first_dataset_value(data, "max_bucket_reso"), 1024),
        "bucket_reso_steps": _positive_int(_first_dataset_value(data, "bucket_reso_steps"), 64),
        "bucket_no_upscale": bool(_first_dataset_value(data, "bucket_no_upscale", False)),
        "validation_split": _nonnegative_float(_first_dataset_value(data, "validation_split", 0.0), 0.0),
        "validation_split_num": _nonnegative_int(_first_dataset_value(data, "validation_split_num", 0), 0),
        "validation_seed": _nonnegative_int(_first_dataset_value(data, "validation_seed", 42), 42),
        "caption_extension": str(_first_dataset_value(
            data,
            "caption_extension",
            (data.get("general") or {}).get("caption_extension") or ".txt",
        )),
        "keep_tokens": _nonnegative_int(
            _first_dataset_value(data, "keep_tokens", (data.get("general") or {}).get("keep_tokens")), 3
        ),
        "keep_tokens_separator": str(
            _first_dataset_value(data, "keep_tokens_separator", (data.get("general") or {}).get("keep_tokens_separator")) or ""
        ).strip(),
        "prefer_json_caption": _bool_value(_first_dataset_value(data, "prefer_json_caption"), False),
        "caption_source_mode": normalize_caption_source_mode(
            _first_dataset_value(data, "caption_source_mode"),
            _bool_value(_first_dataset_value(data, "prefer_json_caption"), False),
        ),
    }
    if not include_webui_defaults:
        return defaults
    stored_defaults = _webui_dataset_defaults_from_config(data)
    if not stored_defaults:
        return defaults
    return _normalize_dataset_defaults({**defaults, **stored_defaults})

def _dataset_defaults_from_dataset(dataset: dict[str, Any], data: dict[str, Any] | None = None) -> dict[str, Any]:
    source: dict[str, Any] = {"datasets": [dataset]}
    if isinstance(data, dict) and isinstance(data.get("general"), dict):
        source["general"] = data["general"]
    return _dataset_defaults_from_config(source, include_webui_defaults=False)

def _dataset_summary_from_rows(rows: list[dict[str, Any]], defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    clean_rows = _normalize_dataset_rows(rows)
    clean_defaults = _normalize_dataset_defaults(defaults or _first_dataset_settings(clean_rows))
    first = _first_training_dataset_row(clean_rows) if clean_rows else {}
    runtime_rows = [row for row in clean_rows if row.get("edit_role") != "before"]
    repeats = sum(_positive_int(row.get("num_repeats"), 1) for row in runtime_rows)
    reg_rows = [row for row in runtime_rows if _bool_value(row.get("is_reg"), False)]
    train_rows = [row for row in runtime_rows if not _bool_value(row.get("is_reg"), False)]
    return {
        "ok": True,
        "dataset_count": len(clean_rows),
        "train_dataset_count": len(train_rows),
        "reg_dataset_count": len(reg_rows),
        "repeat_total": repeats,
        "reg_repeat_total": sum(_positive_int(row.get("num_repeats"), 1) for row in reg_rows),
        "source_dir": first.get("source_dir", ""),
        "image_dir": first.get("image_dir", ""),
        "cache_dir": first.get("cache_dir", ""),
        "resolution": clean_defaults.get("resolution", 1024),
        "batch_size": clean_defaults.get("batch_size", 1),
        "enable_bucket": clean_defaults.get("enable_bucket", True),
        "prior_loss_weight": clean_defaults.get("prior_loss_weight", 1.0),
    }

def _first_training_dataset_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    for row in rows:
        if row.get("edit_role") != "before" and not _bool_value(row.get("is_reg"), False):
            return row
    return rows[0] if rows else {}

def _ensure_training_dataset_rows(rows: list[dict[str, Any]]) -> None:
    if rows and not any(not _bool_value(row.get("is_reg"), False) for row in rows):
        raise ValueError("至少需要一组普通训练数据集，正则化数据集只能作为辅助保留集")

def _dataset_rows_from_config(data: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not isinstance(data, dict):
        raise ValueError("外部数据集配置顶层必须是对象")
    datasets = data.get("datasets")
    if not isinstance(datasets, list):
        raise ValueError("外部数据集配置 datasets 必须是非空列表")
    if not datasets:
        raise ValueError("外部数据集配置 datasets 不能为空")

    fallback_source = str(cfg.get("source_image_dir") or "")
    fallback_image = str(cfg.get("resized_image_dir") or fallback_source)
    fallback_cache = str(cfg.get("lora_cache_dir") or "")
    fallback_path_pattern = cfg.get("path_pattern")
    general = data.get("general") if isinstance(data.get("general"), dict) else {}
    general_attrs = (
        general.get("custom_attributes")
        if isinstance(general.get("custom_attributes"), dict)
        else {}
    )

    for dataset_index, dataset in enumerate(datasets):
        if not isinstance(dataset, dict):
            raise ValueError(
                f"外部数据集配置 datasets[{dataset_index}] 必须是对象"
            )
        subsets = dataset.get("subsets")
        if not isinstance(subsets, list):
            raise ValueError(
                f"外部数据集配置 datasets[{dataset_index}].subsets 必须是列表"
            )
        if not subsets:
            raise ValueError(
                f"外部数据集配置 datasets[{dataset_index}].subsets 不能为空"
            )
        for subset_index, subset in enumerate(subsets):
            if not isinstance(subset, dict):
                raise ValueError(
                    f"外部数据集配置 datasets[{dataset_index}].subsets[{subset_index}] 必须是对象"
                )
            attrs = subset.get("custom_attributes")
            if not isinstance(attrs, dict):
                attrs = {}
            image_dir = _dataset_path_value(subset.get("image_dir") or fallback_image, cfg)
            cache_dir = _dataset_path_value(subset.get("cache_dir") or fallback_cache, cfg)
            source_dir = _dataset_path_value(attrs.get("source_dir") or fallback_source or image_dir, cfg)
            is_reg = _bool_value(subset.get("is_reg"), False)
            mask_mode = subset.get("mask_mode")
            mask_dir = str(subset.get("mask_dir") or "").strip() or None
            if mask_mode is None and is_reg and mask_dir == _LEGACY_REG_MASK_DIR:
                mask_mode = MASK_MODE_NONE
                mask_dir = None
            mask_config = normalize_mask_mode(
                mask_mode,
                alpha_mask=_bool_value(subset.get("alpha_mask"), False),
                mask_dir=mask_dir,
            )
            settings = _dataset_defaults_from_dataset(dataset, data)
            settings.update(_preprocess_settings_from_custom_attributes(attrs))
            row = {
                "source_dir": source_dir,
                "image_dir": image_dir,
                "cache_dir": cache_dir,
                "num_repeats": _positive_int(subset.get("num_repeats"), 1),
                "is_reg": is_reg,
                "recursive": _bool_value(subset.get("recursive", dataset.get("recursive")), True),
                "path_pattern": _normalize_path_pattern(
                    subset.get("path_pattern", dataset.get("path_pattern", fallback_path_pattern))
                ),
                "nl_tag_mix": _normalize_nl_tag_mix(attrs.get(NL_TAG_MIX_ATTR_KEY)),
                "trigger_clone": _normalize_trigger_clone(attrs.get(TRIGGER_CLONE_ATTR_KEY)),
                "mask_mode": mask_config.mode,
                "mask_dir": _optional_dataset_path(mask_config.mask_dir, cfg),
                "alpha_mask": mask_config.alpha_mask,
                "flip_aug": _bool_value(subset.get("flip_aug"), False),
                "text_cache_dir": _optional_dataset_path(subset.get("text_cache_dir"), cfg),
                "cond_cache_dir": _optional_dataset_path(subset.get("cond_cache_dir"), cfg),
                "reference_image_dir": _optional_dataset_path(subset.get("reference_image_dir"), cfg),
                _PRESERVED_DATASET_FIELDS: _preserved_fields(dataset, _MANAGED_DATASET_FIELDS),
                _PRESERVED_SUBSET_FIELDS: _preserved_fields(subset, _MANAGED_SUBSET_FIELDS),
                _PRESERVED_CUSTOM_ATTRIBUTES: _preserved_fields(attrs, _MANAGED_CUSTOM_ATTRIBUTES),
                _PRESERVED_GENERAL_FIELDS: _preserved_fields(general, _MANAGED_GENERAL_FIELDS),
                _PRESERVED_GENERAL_CUSTOM_ATTRIBUTES: _preserved_fields(
                    general_attrs,
                    _MANAGED_GENERAL_CUSTOM_ATTRIBUTES,
                ),
                "settings": settings,
            }
            if "sample_ratio" in subset:
                row["sample_ratio"] = normalize_sample_ratio(subset["sample_ratio"])
            rows.append(row)

    return rows

def _normalize_dataset_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean_rows: list[dict[str, Any]] = []
    for row_index, raw in enumerate(rows or []):
        if not isinstance(raw, dict):
            raise ValueError(f"数据集行[{row_index}] 必须是对象")
        source = str(raw.get("source_dir") or raw.get("source_image_dir") or "").strip()
        image = str(raw.get("image_dir") or raw.get("resized_image_dir") or "").strip()
        cache = str(raw.get("cache_dir") or raw.get("lora_cache_dir") or "").strip()
        if not source and not image and not cache:
            raise ValueError(
                f"数据集行[{row_index}] 至少需要填写 source、image 或 cache"
            )
        if not source:
            source = image
        source_path = _resolve_project_path(source)
        image_path = _resolve_project_path(image) if image else _derived_data_dir(source_path, "resized")
        cache_path = _resolve_project_path(cache) if cache else _derived_data_dir(source_path, "lora_cache")
        raw_mask_mode = raw.get("mask_mode")
        if raw_mask_mode is None and not raw.get("mask_dir") and not _bool_value(raw.get("alpha_mask"), False):
            raw_mask_mode = MASK_MODE_NONE
        mask_config = normalize_mask_mode(
            raw_mask_mode,
            alpha_mask=_bool_value(raw.get("alpha_mask"), False),
            mask_dir=str(raw.get("mask_dir") or "").strip() or None,
        )
        clean_row = {
            "source_dir": _display_path(source_path),
            "image_dir": _display_path(image_path),
            "cache_dir": _display_path(cache_path),
            "num_repeats": _positive_int(raw.get("num_repeats"), 1),
            "is_reg": _bool_value(raw.get("is_reg"), False),
            "recursive": _bool_value(raw.get("recursive"), True),
            "path_pattern": _normalize_path_pattern(raw.get("path_pattern")),
            "nl_tag_mix": _normalize_nl_tag_mix(raw.get(NL_TAG_MIX_ATTR_KEY) or raw.get("nl_tag_mix")),
            "trigger_clone": _normalize_trigger_clone(
                raw.get(TRIGGER_CLONE_ATTR_KEY) or raw.get("trigger_clone")
            ),
            "mask_mode": mask_config.mode,
            "mask_dir": _normalize_optional_path(mask_config.mask_dir),
            "alpha_mask": mask_config.alpha_mask,
            "flip_aug": _bool_value(raw.get("flip_aug"), False),
            "text_cache_dir": _normalize_optional_path(raw.get("text_cache_dir")),
            "cond_cache_dir": _normalize_optional_path(raw.get("cond_cache_dir")),
            "reference_image_dir": _normalize_optional_path(raw.get("reference_image_dir")),
            "edit_role": str(raw.get("edit_role") or "normal"),
            "edit_pair_id": str(raw.get("edit_pair_id") or "").strip(),
            _PRESERVED_DATASET_FIELDS: _plain_mapping(raw.get(_PRESERVED_DATASET_FIELDS)),
            _PRESERVED_SUBSET_FIELDS: _plain_mapping(raw.get(_PRESERVED_SUBSET_FIELDS)),
            _PRESERVED_CUSTOM_ATTRIBUTES: _plain_mapping(raw.get(_PRESERVED_CUSTOM_ATTRIBUTES)),
            _PRESERVED_GENERAL_FIELDS: _plain_mapping(raw.get(_PRESERVED_GENERAL_FIELDS)),
            _PRESERVED_GENERAL_CUSTOM_ATTRIBUTES: _plain_mapping(
                raw.get(_PRESERVED_GENERAL_CUSTOM_ATTRIBUTES)
            ),
            "settings": _normalize_dataset_row_settings(raw),
        }
        if "sample_ratio" in raw and raw.get("sample_ratio") not in (None, ""):
            clean_row["sample_ratio"] = normalize_sample_ratio(raw["sample_ratio"])
        clean_rows.append(clean_row)
    return clean_rows

def _normalize_dataset_row_settings(raw: dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw.get("settings"), dict):
        settings = dict(raw["settings"])
        for key in DATASET_SETTING_KEYS:
            if key in raw and key not in settings:
                settings[key] = raw[key]
        return settings
    if any(key in raw for key in DATASET_SETTING_KEYS):
        return {key: raw[key] for key in DATASET_SETTING_KEYS if key in raw}
    return {}

def _fill_missing_dataset_row_settings(rows: list[dict[str, Any]], defaults: dict[str, Any]) -> list[dict[str, Any]]:
    fallback = _normalize_dataset_defaults(defaults)
    next_rows: list[dict[str, Any]] = []
    for row in rows:
        next_row = dict(row)
        settings = next_row.get("settings")
        if isinstance(settings, dict) and settings:
            merged = dict(fallback)
            merged.update(settings)
            next_row["settings"] = _normalize_dataset_defaults(merged)
        else:
            next_row["settings"] = fallback
        next_rows.append(next_row)
    return next_rows

def _normalize_dataset_defaults(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    out["resolution"] = _positive_int(raw.get("resolution"), 1024)
    out["batch_size"] = _positive_int(raw.get("batch_size"), 1)
    out["prior_loss_weight"] = _nonnegative_float(raw.get("prior_loss_weight"), 1.0)
    out["enable_bucket"] = str(raw.get("enable_bucket", True)).lower() not in {"0", "false", "no", "off"}
    out["min_bucket_reso"] = _positive_int(raw.get("min_bucket_reso"), 256)
    out["max_bucket_reso"] = _positive_int(raw.get("max_bucket_reso"), 1024)
    if out["max_bucket_reso"] < out["resolution"]:
        out["max_bucket_reso"] = out["resolution"]
    out["bucket_reso_steps"] = _positive_int(raw.get("bucket_reso_steps"), 64)
    out["bucket_no_upscale"] = str(raw.get("bucket_no_upscale", False)).lower() in {"1", "true", "yes", "on"}
    if raw.get("validation_split_num") not in (None, ""):
        out["validation_split_num"] = _nonnegative_int(raw.get("validation_split_num"), 0)
    out["validation_split"] = _nonnegative_float(raw.get("validation_split"), 0.0)
    out["validation_seed"] = _nonnegative_int(raw.get("validation_seed"), 42)
    out["caption_extension"] = str(raw.get("caption_extension") or ".txt").strip() or ".txt"
    out["keep_tokens"] = _nonnegative_int(raw.get("keep_tokens"), 3)
    out["keep_tokens_separator"] = str(raw.get("keep_tokens_separator") or "").strip()
    prefer_json = _bool_value(raw.get("prefer_json_caption"), False)
    out["prefer_json_caption"] = prefer_json
    out["caption_source_mode"] = normalize_caption_source_mode(
        raw.get("caption_source_mode"),
        prefer_json,
    )
    if "qwen_edit_enabled" in raw:
        out["qwen_edit_enabled"] = _bool_value(raw.get("qwen_edit_enabled"), False)
    return out

def _normalize_preprocess_dataset_settings(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    if "resolution" in raw:
        out["resolution"] = _positive_int(raw.get("resolution"), 1024)
    if "enable_bucket" in raw:
        out["enable_bucket"] = str(raw.get("enable_bucket", True)).lower() not in {"0", "false", "no", "off"}
    if "min_bucket_reso" in raw:
        out["min_bucket_reso"] = _positive_int(raw.get("min_bucket_reso"), 256)
    if "max_bucket_reso" in raw:
        out["max_bucket_reso"] = _positive_int(raw.get("max_bucket_reso"), 1024)
    if (
        "resolution" in out
        and "max_bucket_reso" in out
        and out["max_bucket_reso"] < out["resolution"]
    ):
        out["max_bucket_reso"] = out["resolution"]
    if "bucket_reso_steps" in raw:
        out["bucket_reso_steps"] = _positive_int(raw.get("bucket_reso_steps"), 64)
    if "bucket_no_upscale" in raw:
        out["bucket_no_upscale"] = str(raw.get("bucket_no_upscale", False)).lower() in {"1", "true", "yes", "on"}
    return out

def _normalize_nl_tag_mix(raw: Any) -> dict[str, Any]:
    source = raw if isinstance(raw, dict) else {}
    enabled = _bool_value(source.get("enabled"), False)
    try:
        tag_ratio = float(source.get("tag_ratio", DEFAULT_NL_TAG_MIX_TAG_RATIO))
    except (TypeError, ValueError):
        tag_ratio = DEFAULT_NL_TAG_MIX_TAG_RATIO
    if tag_ratio > 1:
        tag_ratio = tag_ratio / 100
    tag_ratio = min(1.0, max(0.0, tag_ratio))
    return {
        "enabled": enabled,
        "tag_ratio": tag_ratio,
    }

def _normalize_trigger_clone(raw: Any) -> dict[str, Any]:
    source = raw if isinstance(raw, dict) else {}
    return {
        "enabled": _bool_value(source.get("enabled"), False),
        "prompt": str(source.get("prompt") or "").strip(),
        "num_repeats": _positive_int(source.get("num_repeats"), 1),
    }

def _trigger_clone_should_persist(clone: dict[str, Any]) -> bool:
    normalized = _normalize_trigger_clone(clone)
    return (
        bool(normalized["enabled"])
        or bool(normalized["prompt"])
        or _positive_int(normalized.get("num_repeats"), 1) != 1
    )

def _nl_tag_mix_enabled(row: dict[str, Any]) -> bool:
    return bool(_normalize_nl_tag_mix(row.get("nl_tag_mix")).get("enabled"))

def _preprocess_settings_from_custom_attributes(attrs: dict[str, Any]) -> dict[str, Any]:
    raw = attrs.get(RUNTIME_PREPROCESS_ATTR_KEY) if isinstance(attrs, dict) else None
    return _normalize_preprocess_dataset_settings(raw) if isinstance(raw, dict) else {}

def _preprocess_settings_for_runtime_attrs(row_cfg: dict[str, Any]) -> dict[str, Any]:
    normalized = _normalize_dataset_defaults(row_cfg)
    return {key: normalized[key] for key in PREPROCESS_DATASET_SETTING_ORDER if key in normalized}


def _normalize_stage_schedule_list(raw: Any) -> list[dict[str, Any]]:
    """Normalize stage_schedule payloads for dataset / training configs."""
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        import json

        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    if isinstance(raw, dict):
        raw = raw.get("stages", [raw])
    if not isinstance(raw, list):
        return []
    stages: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        start = item.get("start_pct", item.get("startPct", 0))
        end = item.get("end_pct", item.get("endPct", 1))
        try:
            start_f = float(start)
            end_f = float(end)
        except (TypeError, ValueError):
            start_f, end_f = 0.0, 1.0
        if start_f > 1.0 or end_f > 1.0:
            start_f /= 100.0
            end_f /= 100.0
        subset_raw = item.get("subset_index", item.get("subsetIndex", item.get("dataset_index", index)))
        try:
            subset_i = int(subset_raw)
        except (TypeError, ValueError):
            subset_i = index
        stages.append(
            {
                "name": str(item.get("name") or f"阶段{index + 1}").strip() or f"阶段{index + 1}",
                "subset_index": max(0, subset_i),
                "start_pct": max(0.0, min(1.0, start_f)),
                "end_pct": max(0.0, min(1.0, end_f)),
            }
        )
    return stages


def _stage_schedule_fields_from_dataset_data(data: dict[str, Any] | None) -> dict[str, Any]:
    """Extract stage_schedule* from a dataset TOML mapping.

    Prefers top-level keys, then ``[general]``. Only returns keys that exist.
    """
    if not isinstance(data, dict):
        return {}
    sources: list[dict[str, Any]] = [data]
    general = data.get("general")
    if isinstance(general, dict):
        sources.append(general)
    out: dict[str, Any] = {}
    for src in sources:
        if "stage_schedule_enabled" in src and "stage_schedule_enabled" not in out:
            out["stage_schedule_enabled"] = _bool_value(src.get("stage_schedule_enabled"), False)
        if "stage_schedule" in src and "stage_schedule" not in out:
            out["stage_schedule"] = _normalize_stage_schedule_list(src.get("stage_schedule"))
    return out


def merge_stage_schedule_from_dataset_config(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Overlay stage_schedule* from the linked dataset_config onto training cfg.

    Dataset ownership wins when the dataset file defines the keys. Training-only
    legacy schedules remain when the dataset file has no stage fields.
    """
    if not isinstance(cfg, dict):
        return {}
    merged = dict(cfg)
    try:
        from web.services.config.dataset_editor import _dataset_config_path_from_cfg as _path_from_cfg
    except ImportError as exc:
        logger.debug("dataset_editor unavailable while merging stage schedule: %s", exc)
        return merged
    dataset_path = _path_from_cfg(merged)
    if dataset_path is None or not dataset_path.exists():
        return merged
    try:
        data = tomlkit.parse(dataset_path.read_text(encoding="utf-8"))
        # tomlkit document behaves like mapping
        payload = dict(data)
        if "general" in data and isinstance(data.get("general"), dict):
            payload["general"] = dict(data.get("general") or {})
    except Exception as tomlkit_exc:
        try:
            import toml as _toml

            payload = _toml.loads(dataset_path.read_text(encoding="utf-8"))
        except Exception as toml_exc:
            raise ValueError(
                f"数据集配置阶段调度解析失败: {dataset_path}"
            ) from toml_exc
    fields = _stage_schedule_fields_from_dataset_data(payload if isinstance(payload, dict) else {})
    if not fields:
        return merged
    if "stage_schedule_enabled" in fields:
        merged["stage_schedule_enabled"] = bool(fields["stage_schedule_enabled"])
    if "stage_schedule" in fields:
        merged["stage_schedule"] = list(fields["stage_schedule"])
    return merged


def _toml_stage_schedule_array(stages: list[dict[str, Any]]):
    arr = tomlkit.array()
    arr.multiline(True)
    for stage in stages:
        item = tomlkit.inline_table()
        item["name"] = str(stage.get("name") or "阶段")
        item["subset_index"] = int(stage.get("subset_index") or 0)
        item["start_pct"] = float(stage.get("start_pct") or 0.0)
        item["end_pct"] = float(stage.get("end_pct") or 1.0)
        arr.append(item)
    return arr


def _build_dataset_config_doc(
    clean_rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    prefer_train_batch_size: bool = False,
    include_preprocess_settings: bool = True,
    edit_layout: list[dict[str, Any]] | None = None,
) -> str:
    doc = tomlkit.document()
    doc.add(tomlkit.comment("Web UI 自动生成的数据集配置。"))
    doc.add(tomlkit.comment("原始数据集路径保存在 custom_attributes.source_dir，训练读取 image_dir/cache_dir。"))

    general = tomlkit.table()
    first_row = clean_rows[0] if clean_rows else {}
    _add_preserved_fields(
        general,
        first_row.get(_PRESERVED_GENERAL_FIELDS),
        _MANAGED_GENERAL_FIELDS,
    )
    general.add("caption_extension", str(cfg.get("caption_extension") or ".txt"))
    general_keep_tokens = _nonnegative_int(cfg.get("keep_tokens"), 3)
    general_sep = str(cfg.get("keep_tokens_separator") or "").strip()
    general.add("keep_tokens", general_keep_tokens)
    if general_sep:
        general.add("keep_tokens_separator", general_sep)
    # UI defaults are distinct from the effective settings stored on each dataset row.
    custom_attributes = tomlkit.table()
    _add_preserved_fields(
        custom_attributes,
        first_row.get(_PRESERVED_GENERAL_CUSTOM_ATTRIBUTES),
        _MANAGED_GENERAL_CUSTOM_ATTRIBUTES,
    )
    stored_defaults = tomlkit.table()
    for key, value in _normalize_dataset_defaults(cfg).items():
        if key == "qwen_edit_enabled" and not value:
            continue
        stored_defaults.add(key, value)
    custom_attributes.add(WEBUI_DATASET_DEFAULTS_ATTR_KEY, stored_defaults)
    if edit_layout:
        custom_attributes.add(LAYOUT_KEY, tomlkit.item(edit_layout))
    general.add("custom_attributes", custom_attributes)
    doc.add("general", general)

    # Stage schedule is owned by the dataset config (WebUI 分阶段调度).
    # Keep keys top-level so training runtime/preflight can merge them cleanly.
    if "stage_schedule_enabled" in cfg:
        doc.add("stage_schedule_enabled", bool(cfg.get("stage_schedule_enabled")))
    if "stage_schedule" in cfg and cfg.get("stage_schedule") is not None:
        stages = _normalize_stage_schedule_list(cfg.get("stage_schedule"))
        doc.add("stage_schedule", _toml_stage_schedule_array(stages))

    datasets = tomlkit.aot()
    for row in clean_rows:
        row_cfg = _dataset_row_settings(row, cfg)
        dataset = tomlkit.table()
        if include_preprocess_settings:
            dataset.add("resolution", _positive_int(row_cfg.get("resolution"), 1024))
        batch_size = row_cfg.get("batch_size")
        if prefer_train_batch_size and cfg.get("train_batch_size") not in (None, ""):
            batch_size = cfg.get("train_batch_size")
        dataset.add("batch_size", _positive_int(batch_size, 1))
        dataset.add("prior_loss_weight", _nonnegative_float(row_cfg.get("prior_loss_weight"), 1.0))
        caption_source_mode = normalize_caption_source_mode(
            row_cfg.get("caption_source_mode"),
            _bool_value(row_cfg.get("prefer_json_caption"), False),
        )
        dataset.add("caption_source_mode", caption_source_mode)
        dataset.add("caption_extension", str(row_cfg.get("caption_extension") or cfg.get("caption_extension") or ".txt"))
        raw_row_settings = row.get("settings") if isinstance(row.get("settings"), dict) else {}
        row_keep_tokens = (
            _nonnegative_int(raw_row_settings.get("keep_tokens"), general_keep_tokens)
            if "keep_tokens" in raw_row_settings
            else general_keep_tokens
        )
        row_sep = (
            str(raw_row_settings.get("keep_tokens_separator") or "").strip()
            if "keep_tokens_separator" in raw_row_settings
            else general_sep
        )
        dataset.add("keep_tokens", row_keep_tokens)
        if row_sep or general_sep:
            dataset.add("keep_tokens_separator", row_sep)
        dataset.add(
            "prefer_json_caption",
            caption_source_mode == CAPTION_SOURCE_JSON
            or _bool_value(row_cfg.get("prefer_json_caption"), False),
        )
        if include_preprocess_settings:
            dataset.add("enable_bucket", bool(row_cfg.get("enable_bucket", True)))
            dataset.add("min_bucket_reso", _positive_int(row_cfg.get("min_bucket_reso"), 256))
            dataset.add("max_bucket_reso", _positive_int(row_cfg.get("max_bucket_reso"), 1024))
            dataset.add("bucket_reso_steps", _positive_int(row_cfg.get("bucket_reso_steps"), 64))
            dataset.add("bucket_no_upscale", bool(row_cfg.get("bucket_no_upscale", False)))
        validation_split_num = _nonnegative_int(row_cfg.get("validation_split_num"), 0)
        if validation_split_num > 0:
            dataset.add("validation_split_num", validation_split_num)
        dataset.add("validation_split", _nonnegative_float(row_cfg.get("validation_split"), 0.0))
        dataset.add("validation_seed", _nonnegative_int(row_cfg.get("validation_seed"), 42))
        _add_preserved_fields(dataset, row.get(_PRESERVED_DATASET_FIELDS), _MANAGED_DATASET_FIELDS)

        subsets = tomlkit.aot()
        subset = tomlkit.table()
        subset.add("image_dir", row["image_dir"])
        subset.add("cache_dir", row["cache_dir"])
        subset.add("num_repeats", _positive_int(row.get("num_repeats"), 1))
        if _bool_value(row.get("is_reg"), False):
            subset.add("is_reg", True)
        mask_config = normalize_mask_mode(
            row.get("mask_mode", MASK_MODE_NONE),
            alpha_mask=_bool_value(row.get("alpha_mask"), False),
            mask_dir=str(row.get("mask_dir") or "").strip() or None,
        )
        subset.add("mask_mode", mask_config.mode)
        if mask_config.mode == MASK_MODE_EXTERNAL and mask_config.mask_dir:
            subset.add("mask_dir", mask_config.mask_dir)
        if _bool_value(row.get("flip_aug"), False):
            subset.add("flip_aug", True)
        if "sample_ratio" in row:
            subset.add("sample_ratio", normalize_sample_ratio(row["sample_ratio"]))
        for key in ("text_cache_dir", "cond_cache_dir"):
            value = str(row.get(key) or "").strip()
            if value:
                subset.add(key, value)
        reference_image_dir = str(row.get("reference_image_dir") or "").strip()
        if reference_image_dir:
            subset.add("reference_image_dir", reference_image_dir)
        if not _bool_value(row.get("recursive"), True):
            subset.add("recursive", False)
        path_pattern = _normalize_path_pattern(row.get("path_pattern"))
        if path_pattern != "*":
            subset.add("path_pattern", path_pattern)
        attrs = tomlkit.inline_table()
        _add_preserved_fields(
            attrs,
            row.get(_PRESERVED_CUSTOM_ATTRIBUTES),
            _MANAGED_CUSTOM_ATTRIBUTES,
        )
        attrs.add("source_dir", row["source_dir"])
        mix = _normalize_nl_tag_mix(row.get("nl_tag_mix"))
        if mix["enabled"]:
            mix_attrs = tomlkit.inline_table()
            mix_attrs.add("enabled", True)
            mix_attrs.add("tag_ratio", mix["tag_ratio"])
            attrs.add(NL_TAG_MIX_ATTR_KEY, mix_attrs)
        trigger_clone = _normalize_trigger_clone(row.get("trigger_clone"))
        if _trigger_clone_should_persist(trigger_clone):
            clone_attrs = tomlkit.inline_table()
            clone_attrs.add("enabled", bool(trigger_clone["enabled"]))
            clone_attrs.add("prompt", trigger_clone["prompt"])
            clone_attrs.add("num_repeats", _positive_int(trigger_clone.get("num_repeats"), 1))
            attrs.add(TRIGGER_CLONE_ATTR_KEY, clone_attrs)
        if not include_preprocess_settings:
            preprocess_attrs = tomlkit.inline_table()
            for key, value in _preprocess_settings_for_runtime_attrs(row_cfg).items():
                preprocess_attrs.add(key, value)
            attrs.add(RUNTIME_PREPROCESS_ATTR_KEY, preprocess_attrs)
        subset.add("custom_attributes", attrs)
        _add_preserved_fields(subset, row.get(_PRESERVED_SUBSET_FIELDS), _MANAGED_SUBSET_FIELDS)
        subsets.append(subset)
        dataset.add("subsets", subsets)
        datasets.append(dataset)
    doc.add("datasets", datasets)
    return tomlkit.dumps(doc)

def _dataset_row_settings(row: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    raw = row.get("settings")
    if isinstance(raw, dict):
        return _normalize_dataset_defaults(raw)
    return _normalize_dataset_defaults(fallback)

def _dataset_training_defaults(rows: list[dict[str, Any]], fallback: dict[str, Any]) -> dict[str, Any]:
    defaults = _normalize_dataset_defaults(fallback)
    for row in rows:
        if not _bool_value(row.get("is_reg"), False):
            continue
        settings = row.get("settings")
        if isinstance(settings, dict) and "prior_loss_weight" in settings:
            defaults["prior_loss_weight"] = _nonnegative_float(settings.get("prior_loss_weight"), defaults["prior_loss_weight"])
            break
    return defaults

def _first_dataset_settings(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if rows and isinstance(rows[0].get("settings"), dict):
        return rows[0]["settings"]
    return {}

def _first_dataset_value(data: dict[str, Any], key: str, default: Any = None) -> Any:
    datasets = data.get("datasets") if isinstance(data, dict) else []
    if isinstance(datasets, list) and datasets and isinstance(datasets[0], dict):
        if key in datasets[0]:
            return datasets[0].get(key)
    general = data.get("general") if isinstance(data, dict) else {}
    if isinstance(general, dict) and key in general:
        return general.get(key)
    return default

def _dataset_path_value(value: Any, cfg: dict[str, Any]) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    for key, raw in cfg.items():
        if isinstance(raw, str):
            text = text.replace("{" + key + "}", raw)
    return _display_path(_resolve_project_path(expand_env_vars(text)))


def _optional_dataset_path(value: Any, cfg: dict[str, Any]) -> str:
    return _dataset_path_value(value, cfg) if str(value or "").strip() else ""


def _normalize_optional_path(value: Any) -> str:
    text = str(value or "").strip()
    return _display_path(_resolve_project_path(text)) if text else ""


def _plain_mapping(value: Any) -> dict[str, Any]:
    return to_plain_config(value) if isinstance(value, dict) else {}


def _preserved_fields(source: dict[str, Any], managed: frozenset[str]) -> dict[str, Any]:
    return {
        str(key): to_plain_config(value)
        for key, value in source.items()
        if str(key) not in managed
    }


def _add_preserved_fields(table, value: Any, managed: frozenset[str]) -> None:
    for key, item in _plain_mapping(value).items():
        if key not in managed and key not in table:
            table.add(key, item)

def _safe_file_stem(value: str) -> str:
    stem = Path(str(value or "").replace("\\", "/")).stem
    chars: list[str] = []
    for ch in stem:
        if ch.isascii() and (ch.isalnum() or ch in {"-", "_"}):
            chars.append(ch)
        elif ch.isspace():
            chars.append("_")
    return "".join(chars).strip("_-") or "dataset"

def _normalize_path_pattern(value: Any) -> str:
    return str(value or "*").strip() or "*"
