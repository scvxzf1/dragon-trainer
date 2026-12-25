"""Torch-free cache-filename conventions for preprocessed sidecars.

Single source of truth for the suffixes the preprocess pipeline writes next to
(or under ``cache_dir`` for) each source image, plus the by-name classifier /
counter built on them (:func:`classify_cache_file`, :func:`count_preprocess_caches`).
Deliberately stdlib-only at import time — no torch / numpy / safetensors — so
lightweight consumers share the exact naming and counting rules instead of
hand-copying drift-prone string literals.

This module remains deliberately torch-free so lightweight tooling can inspect
cache directories without importing the training stack. Centralizing the rules
also prevents preprocess and runtime consumers from drifting on suffix changes.
"""

from __future__ import annotations

import os
from pathlib import Path

# VAE latents: ``{stem}_{WxH}_anima.npz`` (resolution infix added by the caller).
LATENT_CACHE_SUFFIX = "_anima.npz"
# Text-encoder cross-attention embeddings: ``{stem}_anima_te.safetensors``.
TE_CACHE_SUFFIX = "_anima_te.safetensors"


def latent_cache_suffix(space_name: str | None = None) -> str:
    """Latent sidecar suffix for a latent-space spec.

    ``space_name=None`` resolves to the original Anima space (``_anima.npz``),
    preserving every existing filename. DC-Gen spaces get their own suffix so
    old and new latent caches never collide.
    """
    if space_name is None:
        return LATENT_CACHE_SUFFIX
    if space_name == "anima":
        return LATENT_CACHE_SUFFIX
    return f"_{space_name}.npz"


# Default REPA / PE vision encoder. Its sidecars are named
# ``{stem}_anima_pe_spatial.safetensors``; the PE-Core encoder (``pe``) writes
# ``{stem}_anima_pe.safetensors``. The active encoder is configurable via the
# ``repa_encoder`` training knob, so the PE suffix is encoder-parameterized.
DEFAULT_PE_ENCODER = "pe_spatial"


def pe_cache_suffix(encoder: str | None = None) -> str:
    """Sidecar suffix for a PE/vision encoder: ``_anima_{encoder}.safetensors``.

    ``encoder=None`` (or blank) resolves to :data:`DEFAULT_PE_ENCODER`
    (``pe_spatial``), matching the default ``repa_encoder``.
    """
    name = (encoder or "").strip() or DEFAULT_PE_ENCODER
    return f"_anima_{name}.safetensors"


def classify_cache_file(
    name: str,
    pe_encoder: str | None = None,
    *,
    model_family: str = "anima",
    text_cache_strategy=None,
    moss_te_quantization: str = "nf4",
) -> str | None:
    """Bucket a cache filename into ``"latents"`` / ``"te"`` / ``"pe"`` (or None).

    The single place that maps a sidecar name → cache kind, so no consumer has to
    re-encode the suffix rules. ``pe_encoder`` picks which PE variant counts as
    ``"pe"`` (defaults to the REPA default ``pe_spatial``). Note ``TE`` is tested
    before ``pe`` so the ``pe`` encoder can never shadow a ``_anima_te`` sidecar.
    """
    latent_suffix, text_suffix = family_cache_suffixes(
        model_family, text_cache_strategy=text_cache_strategy,
        moss_te_quantization=moss_te_quantization,
    )
    if name.endswith(text_suffix):
        return "te"
    if name.endswith(pe_cache_suffix(pe_encoder)):
        return "pe"
    if name.endswith(latent_suffix):
        return "latents"
    return None


def count_preprocess_caches(
    cache_dir: str | os.PathLike,
    path_pattern: str | None = None,
    pe_encoder: str | None = None,
    *,
    model_family: str = "anima",
    text_cache_strategy=None,
    moss_te_quantization: str = "nf4",
) -> dict[str, int]:
    """Count latent / TE / PE cache sidecars under ``cache_dir`` by filename.

    Returns ``{"latents", "te", "pe"}`` counts (zeros, without raising, if the
    directory is missing). Walks recursively so nested caches mirroring a
    subfoldered source tree are counted; ``path_pattern`` (a glob relative to
    ``cache_dir``) optionally narrows the walk the same way training's
    ``path_pattern`` filter does. ``pe_encoder`` selects the PE variant counted
    (defaults to ``pe_spatial`` — the default ``repa_encoder``).

    Kept here, next to the suffix definitions, so every consumer shares one
    by-name classifier instead of re-deriving the rules.
    """
    out = {"latents": 0, "te": 0, "pe": 0}
    cache_dir = Path(cache_dir)
    if not cache_dir.is_dir():
        return out
    paths = [p for p in cache_dir.rglob("*") if p.is_file()]
    if path_pattern and path_pattern != "*":
        # Lazy import: keeps this module a stdlib-only leaf at import time (the
        # lightweight tools import it just for suffixes); path_filter is torch-free.
        from library.datasets.path_filter import filter_paths_by_glob

        keep = filter_paths_by_glob(
            [str(p) for p in paths], str(cache_dir), path_pattern
        )
        paths = [p for p, k in zip(paths, keep) if k]
    for p in paths:
        kind = classify_cache_file(
            p.name,
            pe_encoder,
            model_family=model_family,
            text_cache_strategy=text_cache_strategy,
            moss_te_quantization=moss_te_quantization,
        )
        if kind:
            out[kind] += 1
    return out


def text_cache_suffix(model_family: str, strategy=None, *, moss_te_quantization="nf4") -> str:
    """Use the active quantized text-cache identity; retain other families' names."""
    from library.models.family_registry import get_model_family_spec, normalize_registered_family

    family = normalize_registered_family(model_family, allow_aliases=True)
    spec = get_model_family_spec(family)
    variants = spec.text_cache.quantization_variants
    if variants:
        if strategy is not None and getattr(strategy, "MODEL_FAMILY", None) == family:
            return strategy.cache_suffix
        if moss_te_quantization not in variants:
            allowed = ", ".join(repr(item) for item in variants)
            raise ValueError(f"moss_te_quantization must be one of {allowed}")
        base = spec.text_cache.suffix
        for variant in variants:
            token = f"_{variant}.safetensors"
            if base.endswith(token):
                return f"{base[:-len(token)]}_{moss_te_quantization}.safetensors"
        raise ValueError(f"Cannot derive quantized cache suffix from {base!r}")
    return spec.text_cache.suffix


def family_cache_suffixes(
    model_family: str, *, text_cache_strategy=None, moss_te_quantization="nf4",
) -> tuple[str, str]:
    from library.models.family_registry import (
        get_model_family_spec,
        normalize_registered_family,
    )

    family = normalize_registered_family(model_family, allow_aliases=True)
    spec = get_model_family_spec(family)
    suffix = spec.text_cache.suffix
    if spec.text_cache.quantization_variants:
        suffix = text_cache_suffix(
            family, text_cache_strategy, moss_te_quantization=moss_te_quantization,
        )
    return spec.latent_space.cache_suffix, suffix


# Backwards-compatible private spelling for lightweight callers.
_family_cache_suffixes = family_cache_suffixes
