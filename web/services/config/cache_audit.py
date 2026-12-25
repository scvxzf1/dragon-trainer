"""Read-only cache completeness audit matching training dataset semantics."""

from __future__ import annotations

import logging
import os
from copy import copy
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable

from PIL import Image

from library.datasets.mask_mode import (
    LEGACY_AUTO_MASK_DIRS,
    MASK_MODE_AUTO,
    MASK_MODE_EXTERNAL,
    normalize_mask_mode,
)
from library.io.cache_names import pe_cache_suffix, text_cache_suffix
from library.datasets.buckets import BucketManager
from library.datasets.qwen_image_geometry import align_qwen_bucket_manager, align_qwen_resolution
from library.models.family_registry import (
    dispatch_model_family,
    get_family_plugin,
    get_model_family_spec,
    normalize_registered_family,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _CacheAuditPolicy:
    resolve_qwen3: bool = False
    align_bucket_manager: Callable[[BucketManager], None] | None = None
    align_resolution: Callable[[tuple[int, int]], tuple[int, int]] | None = None


_CACHE_AUDIT_POLICIES = {
    "anima": _CacheAuditPolicy(),
    "krea2_raw": _CacheAuditPolicy(),
    "z_image": _CacheAuditPolicy(),
    "qwen_image_2_1": _CacheAuditPolicy(
        align_bucket_manager=align_qwen_bucket_manager,
        align_resolution=align_qwen_resolution,
    ),
    "moss_image": _CacheAuditPolicy(resolve_qwen3=True),
}


def _cache_audit_policy(family: str) -> _CacheAuditPolicy:
    return dispatch_model_family(family, operation="cache audit", handlers=_CACHE_AUDIT_POLICIES)


def audit_dataset_row_caches(
    cfg: dict[str, Any],
    row: dict[str, Any],
    images: Iterable[Path],
    *,
    resolve_path: Callable[[str], Path],
) -> list[dict[str, Any]]:
    """Audit every runtime image against the cache modes training will use."""

    images = list(images)
    image_dir = resolve_path(str(row.get("image_dir") or row.get("source_dir") or ""))
    cache_dir = _optional_path(row.get("cache_dir"), resolve_path)
    text_cache_dir = _optional_path(row.get("text_cache_dir"), resolve_path) or cache_dir
    cond_cache_dir = _optional_path(row.get("cond_cache_dir"), resolve_path)
    raw_family = cfg.get("model_family")
    family = normalize_registered_family(
        "anima" if raw_family is None else raw_family,
        allow_aliases=True,
    )
    family_spec = get_model_family_spec(family)
    skip_check = _bool_value(cfg.get("skip_cache_check"), False)
    use_vae_cache = _cache_flag(cfg, "use_vae_cache", "cache_latents_to_disk")
    use_text_cache = _cache_flag(cfg, "use_text_cache", "cache_text_encoder_outputs_to_disk")
    qwen_edit = use_text_cache and _is_qwen_edit(cfg, family)
    mask_config = _resolved_mask_config(row, resolve_path)

    # Each row owns its geometry caches. Sidecar contents are always checked.
    image_size = cache(_audit_image_size)
    select_bucket = _row_bucket_selector(row, family)

    def bucket_reso(image: Path) -> tuple[int, int] | None:
        size = image_size(image)
        return select_bucket(size) if size is not None else None

    results: list[dict[str, Any]] = []
    if use_vae_cache or cond_cache_dir is not None or qwen_edit:
        latent_strategy = _latent_strategy(family, skip_check, cfg=cfg)
    if use_vae_cache:
        results.append(
            _audit_files(
                "latent_cache",
                "VAE latent 缓存",
                images,
                cache_dir or image_dir,
                lambda image: _validate_latent(
                    image,
                    image_dir=image_dir,
                    cache_dir=cache_dir,
                    suffix=family_spec.latent_space.cache_suffix,
                    strategy=latent_strategy,
                    flip_aug=_bool_value(row.get("flip_aug"), False),
                    embedded_alpha=mask_config.mode == "embedded",
                    bucket_reso=bucket_reso(image),
                    image_size=image_size(image),
                ),
            )
        )

    if cond_cache_dir is not None:
        results.append(
            _audit_files(
                "condition_latent_cache",
                "条件 latent 缓存",
                images,
                cond_cache_dir,
                lambda image: _validate_condition_latent(
                    image,
                    image_dir=image_dir,
                    cache_dir=cond_cache_dir,
                    suffix=family_spec.latent_space.cache_suffix,
                    strategy=latent_strategy,
                    flip_aug=_bool_value(row.get("flip_aug"), False),
                    bucket_reso=bucket_reso(image),
                ),
            )
        )

    if use_text_cache:
        # Only resolve paths for plugins that expect them. Others receive the raw config value.
        resolve_encoder = _cache_audit_policy(family).resolve_qwen3
        text_strategy = _text_strategy(
            family, skip_check, cfg=cfg,
            moss_encoder_path=_optional_path(cfg.get("qwen3"), resolve_path) if resolve_encoder else None,
        )
        if qwen_edit:
            edit_infos, _reference_root = _edit_infos(
                cfg, row, images, image_dir, resolve_path, bucket_reso,
            )
            results.append(
                _audit_files(
                    "text_cache",
                    "文本编码器缓存",
                    images,
                    text_cache_dir or image_dir,
                    lambda image: _validate_edit_text(
                        image, edit_infos.get(image), text_cache_dir, image_dir, text_strategy
                    ),
                )
            )
            results.append(
                _audit_files(
                    "edit_reference_latent_cache",
                    "Edit 参考图 latent 缓存",
                    images,
                    cache_dir or image_dir,
                    lambda image: _validate_edit_reference(
                        image, edit_infos.get(image), cache_dir, image_dir, latent_strategy
                    ),
                )
            )
        else:
            results.append(
                _audit_files(
                    "text_cache",
                    "文本编码器缓存",
                    images,
                    text_cache_dir or image_dir,
                    lambda image: _validate_text(
                        image,
                        image_dir=image_dir,
                        cache_dir=text_cache_dir,
                        suffix=text_cache_suffix(family, text_strategy),
                        strategy=text_strategy,
                    ),
                )
            )

    if _bool_value(cfg.get("ip_features_cache_to_disk"), False):
        encoder = str(cfg.get("ip_encoder") or "pe").strip() or "pe"
        results.append(
            _audit_files(
                "pe_cache",
                f"{encoder} 图像特征缓存",
                images,
                cache_dir or image_dir,
                lambda image: _validate_pe(
                    image,
                    image_dir=image_dir,
                    cache_dir=cache_dir,
                    suffix=pe_cache_suffix(encoder),
                ),
            )
        )

    if mask_config.mode == MASK_MODE_EXTERNAL:
        mask_dir = Path(mask_config.mask_dir or "")
        results.append(
            _audit_files(
                "external_masks",
                "外部遮罩",
                images,
                mask_dir,
                lambda image: _validate_external_mask(
                    image,
                    image_dir=image_dir,
                    mask_dir=mask_dir,
                ),
                missing_level="warning",
            )
        )
    return results


def _cache_flag(cfg: dict[str, Any], primary: str, legacy: str) -> bool:
    key = primary if primary in cfg else legacy
    return _bool_value(cfg.get(key), False)


def _optional_path(value: Any, resolve_path: Callable[[str], Path]) -> Path | None:
    text = str(value or "").strip()
    return resolve_path(text) if text else None


def _resolved_mask_config(
    row: dict[str, Any], resolve_path: Callable[[str], Path]
):
    raw_dir = str(row.get("mask_dir") or "").strip() or None
    config = normalize_mask_mode(
        row.get("mask_mode"),
        alpha_mask=_bool_value(row.get("alpha_mask"), False),
        mask_dir=raw_dir,
    )
    if config.mode == MASK_MODE_AUTO and config.mask_dir is None:
        default_dir = next(
            (
                resolve_path(candidate)
                for candidate in LEGACY_AUTO_MASK_DIRS
                if resolve_path(candidate).is_dir()
            ),
            None,
        )
        if default_dir is not None:
            config = normalize_mask_mode(
                MASK_MODE_EXTERNAL,
                alpha_mask=True,
                mask_dir=os.fspath(default_dir),
            )
    elif config.mask_dir:
        config = normalize_mask_mode(
            config.mode,
            alpha_mask=config.alpha_mask,
            mask_dir=os.fspath(resolve_path(config.mask_dir)),
        )
    return config


def _latent_strategy(family: str, skip_check: bool, *, cfg: dict[str, Any] | None = None):
    cfg = cfg or {}
    args = SimpleNamespace(
        cache_latents_to_disk=True,
        vae_batch_size=1,
        skip_cache_check=skip_check,
        vae=cfg.get("vae"),
        require_cache_identity=_bool_value(cfg.get("require_cache_identity"), False),
    )
    return get_family_plugin(family, capability="cache").build_latent_cache_strategy(args)


def _text_strategy(
    family: str, skip_check: bool, *, moss_te_quantization="nf4",
    moss_max_token_length=4096, moss_encoder_path=None, cfg: dict[str, Any] | None = None,
):
    cfg = cfg or {}
    # Let the training plugin select the identity fields, including Anima's
    # mandatory vocab-pack check and MOSS's separate quantization/token schema.
    args = SimpleNamespace(
        cache_text_encoder_outputs_to_disk=True,
        text_encoder_batch_size=1,
        skip_cache_check=skip_check,
        require_cache_identity=_bool_value(cfg.get("require_cache_identity"), False),
        use_shuffled_caption_variants=_bool_value(cfg.get("use_shuffled_caption_variants"), False),
        qwen3=moss_encoder_path if moss_encoder_path is not None else cfg.get("qwen3"),
        tokenizer_path=cfg.get("tokenizer_path"),
        t5_tokenizer_path=cfg.get("t5_tokenizer_path"),
        vocab_pack_path=cfg.get("vocab_pack_path"),
        pretrained_model_name_or_path=cfg.get("pretrained_model_name_or_path"),
        cache_llm_adapter_outputs=_bool_value(cfg.get("cache_llm_adapter_outputs"), False),
        diff_output_preservation_trigger=cfg.get("diff_output_preservation_trigger"),
        diff_output_preservation_class=cfg.get("diff_output_preservation_class"),
        qwen_image_2_1_task="edit" if _is_qwen_edit(cfg, family) else "t2i",
        moss_te_quantization=cfg.get("moss_te_quantization", moss_te_quantization),
        max_token_length=cfg.get("max_token_length", moss_max_token_length),
    )
    return get_family_plugin(family, capability="cache").build_text_cache_strategy(
        args, _cache_weight_dtype(cfg)
    )


def _cache_weight_dtype(cfg: dict[str, Any]):
    """Mirror prepare_dtype for the configured precision without probing a GPU."""
    import torch

    if cfg.get("adaptive_precision") in {"auto", "fp16_fp32"}:
        from library.training.adaptive_runtime.training_config import islands_enabled

        if islands_enabled(cfg):
            return torch.float32
    precision = str(cfg.get("mixed_precision", "bf16")).strip().lower()
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision, torch.float32)


def _is_qwen_edit(cfg: dict[str, Any], family: str) -> bool:
    spec = get_model_family_spec(family)
    if "edit" not in spec.supported_tasks or not spec.training_task_key:
        return False
    task = cfg.get(spec.training_task_key) or cfg.get("task") or "t2i"
    return str(task).strip().lower() == "edit"


def _edit_infos(
    cfg: dict[str, Any],
    row: dict[str, Any],
    images: list[Path],
    image_dir: Path,
    resolve_path: Callable[[str], Path],
    bucket_reso: Callable[[Path], tuple[int, int] | None],
) -> tuple[dict[Path, Any], Path]:
    from library.datasets.dreambooth import read_caption
    from library.datasets.qwen_image_edit import inspect_edit_pairs

    reference_root = resolve_path(str(row.get("reference_image_dir") or ""))
    report = inspect_edit_pairs(
        [os.fspath(path) for path in images],
        target_dir=os.fspath(image_dir),
        reference_dir=os.fspath(reference_root),
        recursive=_bool_value(row.get("recursive"), True),
    )
    settings = row.get("settings") if isinstance(row.get("settings"), dict) else {}
    extension = str(settings.get("caption_extension") or cfg.get("caption_extension") or ".txt")
    if not extension.startswith("."):
        extension = f".{extension}"
    infos: dict[Path, Any] = {}
    for image in images:
        resolution = bucket_reso(image)
        if resolution is None:
            continue
        reference = report.pairs.get(os.fspath(image))
        caption = read_caption(
            os.fspath(image), extension,
            _bool_value(settings.get("enable_wildcard", cfg.get("enable_wildcard")), False),
        )
        if caption is None:
            caption = row.get("class_tokens") or ""
        infos[image] = SimpleNamespace(
            absolute_path=os.fspath(image),
            reference_image_path=reference,
            caption=caption,
            bucket_reso=resolution,
        )
    return infos, reference_root


def _audit_files(
    kind: str,
    label: str,
    images: list[Path],
    root: Path,
    validator,
    *,
    missing_level: str = "error",
) -> dict[str, Any]:
    missing: list[str] = []
    invalid: list[str] = []
    for image in images:
        status, path = validator(image)
        if status == "missing":
            missing.append(path)
        elif status == "invalid":
            invalid.append(path)
    return {
        "kind": kind,
        "label": label,
        "root": root,
        "total": len(images),
        "valid": len(images) - len(missing) - len(invalid),
        "missing": missing,
        "invalid": invalid,
        "missing_level": missing_level,
    }


def _validate_latent(
    image: Path,
    *,
    image_dir: Path,
    cache_dir: Path | None,
    suffix: str,
    strategy,
    flip_aug: bool,
    embedded_alpha: bool,
    bucket_reso: tuple[int, int] | None,
    image_size: tuple[int, int] | None = None,
) -> tuple[str, str]:
    if bucket_reso is None:
        return "invalid", os.fspath(image)
    size = image_size or _audit_image_size(image)
    if size is None:
        return "invalid", os.fspath(image)
    resolution_suffix = f"_{size[0]:04d}x{size[1]:04d}{suffix}"
    path = _mirrored_cache_path(image, resolution_suffix, cache_dir, image_dir)
    if not path.is_file():
        return "missing", os.fspath(path)
    try:
        valid = strategy.is_disk_cached_latents_expected(
            bucket_reso,
            os.fspath(path),
            flip_aug,
            embedded_alpha,
        )
    except Exception:
        valid = False
    return ("valid" if valid else "invalid"), os.fspath(path)


def _validate_condition_latent(
    image: Path,
    *,
    image_dir: Path,
    cache_dir: Path,
    suffix: str,
    strategy,
    flip_aug: bool,
    bucket_reso: tuple[int, int] | None,
) -> tuple[str, str]:
    if bucket_reso is None:
        return "invalid", os.fspath(image)
    resolution_suffix = (
        f"_{bucket_reso[0]:04d}x{bucket_reso[1]:04d}{suffix}"
    )
    path = _mirrored_cache_path(image, resolution_suffix, cache_dir, image_dir)
    if not path.is_file():
        return "missing", os.fspath(path)
    try:
        valid = strategy.is_disk_cached_latents_expected(
            bucket_reso,
            os.fspath(path),
            flip_aug,
            False,
        )
    except Exception:
        valid = False
    return ("valid" if valid else "invalid"), os.fspath(path)


def _image_size(image: Path) -> tuple[int, int]:
    with Image.open(image) as opened:
        return opened.size


def _audit_image_size(image: Path) -> tuple[int, int] | None:
    # Cache failed reads per row too. Bucket selection errors must still surface.
    try:
        return _image_size(image)
    except (OSError, EOFError, ValueError, Image.DecompressionBombError) as exc:
        logger.debug("Cache audit image size probe failed (%s)", type(exc).__name__)
        return None


def _row_bucket_selector(row: dict[str, Any], family: str):
    """Mirror DatasetBucketsMixin, sharing managers only for equivalent settings."""
    policy = _cache_audit_policy(family)
    settings = row.get("settings") if isinstance(row.get("settings"), dict) else {}

    @cache
    def manager_for(resolution: int) -> BucketManager:
        manager = BucketManager(
            max_reso=(resolution, resolution),
            min_size=_positive_int(settings.get("min_bucket_reso"), 256),
            max_size=max(resolution, _positive_int(settings.get("max_bucket_reso"), 2048)),
            reso_steps=_positive_int(settings.get("bucket_reso_steps"), 64),
        )
        manager.make_buckets(constant_token_buckets=True)
        if policy.align_bucket_manager:
            policy.align_bucket_manager(manager)
        return manager

    @cache
    def select(size: tuple[int, int]) -> tuple[int, int]:
        # Without an explicit resolution, different images can need different managers.
        resolution = _positive_int(settings.get("resolution"), max(size))
        if not _bool_value(settings.get("enable_bucket"), True):
            size = (resolution, resolution)
        elif settings and not _bool_value(settings.get("bucket_no_upscale"), False):
            bucket, _resized, _error = manager_for(resolution).select_bucket(*size)
            return bucket
        return policy.align_resolution(size) if policy.align_resolution else size

    return select


def _bucket_reso(
    image: Path, row: dict[str, Any], model_family: str = "anima"
) -> tuple[int, int]:
    family = normalize_registered_family(model_family, allow_aliases=True)
    return _row_bucket_selector(row, family)(_image_size(image))


def _positive_int(value: Any, fallback: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return fallback
    return parsed if parsed > 0 else fallback


def _validate_text(
    image: Path,
    *,
    image_dir: Path,
    cache_dir: Path | None,
    suffix: str,
    strategy,
) -> tuple[str, str]:
    path = _mirrored_cache_path(image, suffix, cache_dir, image_dir)
    if not path.is_file():
        return "missing", os.fspath(path)
    try:
        valid = strategy.is_disk_cached_outputs_expected(os.fspath(path))
    except Exception:
        valid = False
    return ("valid" if valid else "invalid"), os.fspath(path)


def _validate_edit_text(
    image: Path,
    info: Any,
    cache_dir: Path | None,
    image_dir: Path,
    strategy: Any,
) -> tuple[str, str]:
    if info is None or not info.reference_image_path:
        return "invalid", os.fspath(image)
    try:
        path = _edit_cache_path(image, info, "te", cache_dir, image_dir)
        if not Path(path).is_file():
            return "missing", os.fspath(path)
        valid = strategy.is_expected_for_info(path, info)
    except Exception:
        path = os.fspath(image)
        valid = False
    return ("valid" if valid else "invalid"), os.fspath(path)


def _validate_edit_reference(
    image: Path,
    info: Any,
    cache_dir: Path | None,
    image_dir: Path,
    strategy: Any,
) -> tuple[str, str]:
    if info is None or not info.reference_image_path:
        return "invalid", os.fspath(image)
    try:
        path = _edit_cache_path(image, info, "ref", cache_dir, image_dir)
        if not Path(path).is_file():
            return "missing", os.fspath(path)
        # Qwen's validator otherwise calls resolve_cache_path, which runs
        # makedirs even for an existing cache. Keep the shared strategy intact.
        reader = copy(strategy)
        reader.get_edit_reference_latent_path = lambda _info, _subset: os.fspath(path)
        valid = reader.is_edit_reference_cache_expected(info, None)
    except Exception:
        path = os.fspath(image)
        valid = False
    return ("valid" if valid else "invalid"), os.fspath(path)


def _edit_cache_path(
    image: Path, info: Any, task: str, cache_dir: Path | None, image_dir: Path,
) -> Path:
    from library.datasets.qwen_image_edit import edit_cache_suffix, edit_condition_fingerprint

    # Training's path resolver creates directories; a preflight must stay read-only.
    fingerprint = edit_condition_fingerprint(
        info.reference_image_path, info.caption, info.bucket_reso,
    )
    suffix = edit_cache_suffix(
        task=task, fingerprint=fingerprint, target_bucket=info.bucket_reso,
    )
    return _mirrored_cache_path(image, suffix, cache_dir, image_dir)


def _validate_pe(
    image: Path,
    *,
    image_dir: Path,
    cache_dir: Path | None,
    suffix: str,
) -> tuple[str, str]:
    expected = _mirrored_cache_path(image, suffix, cache_dir, image_dir)
    candidates = [expected]
    if cache_dir is not None:
        flat = cache_dir / f"{image.stem}{suffix}"
        if flat != expected:
            candidates.append(flat)
    source_sidecar = image.with_name(f"{image.stem}{suffix}")
    if source_sidecar not in candidates:
        candidates.append(source_sidecar)
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        return "missing", os.fspath(expected)
    try:
        from safetensors import safe_open

        with safe_open(os.fspath(path), framework="pt") as handle:
            valid = "image_features" in set(handle.keys())
    except Exception:
        valid = False
    return ("valid" if valid else "invalid"), os.fspath(path)


def _validate_external_mask(
    image: Path,
    *,
    image_dir: Path,
    mask_dir: Path,
) -> tuple[str, str]:
    expected = _mirrored_cache_path(image, "_mask.png", mask_dir, image_dir)
    candidates = [expected]
    flat = mask_dir / f"{image.stem}_mask.png"
    if flat != expected:
        candidates.append(flat)
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    return ("valid", os.fspath(path)) if path else ("missing", os.fspath(expected))


def _mirrored_cache_path(
    image: Path,
    suffix: str,
    cache_dir: Path | None,
    image_dir: Path,
) -> Path:
    if cache_dir is None:
        return image.with_name(f"{image.stem}{suffix}")
    try:
        rel_parent = image.parent.relative_to(image_dir)
    except ValueError:
        rel_parent = Path()
    return cache_dir / rel_parent / f"{image.stem}{suffix}"


def _bool_value(value: Any, fallback: bool) -> bool:
    if value is None:
        return fallback
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}
