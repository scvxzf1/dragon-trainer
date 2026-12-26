"""CPU coverage for caption-source fingerprints in family TE caches."""

from __future__ import annotations

from dataclasses import replace
import importlib
import sys
from types import ModuleType, SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from library.preprocess.captions import (
    CaptionSource,
    StructuredCaption,
    structured_caption_from_json,
)
from library.preprocess.text import caption_source_sha256, generate_caption_variants
from library.strategies.text_cache import FamilySafetensorsTextCacheStrategy
from scripts.krea2.preprocess_te_cache import _cache_items


class _MinimalFamilyTextCache(FamilySafetensorsTextCacheStrategy):
    MODEL_FAMILY = "krea2_raw"

    def _encode_captions(self, _tokenize_strategy, _models, _encoding_strategy, captions):
        hiddens = torch.zeros(
            (len(captions), 1, 2560), dtype=torch.bfloat16
        )
        mask = torch.ones((len(captions), 1), dtype=torch.bool)
        return hiddens, mask


def _write_minimal_cache(strategy, path, *, caption_sha256: str | None = None) -> None:
    info = SimpleNamespace(
        caption="caption",
        caption_variants=None,
        cache_caption_variants=False,
        caption_multi_source=False,
        caption_dropout_rate=0.0,
        text_encoder_outputs_npz=str(path),
    )
    if caption_sha256 is not None:
        info.caption_sha256 = caption_sha256
    strategy.cache_batch_outputs(None, [], None, [info])


def test_caption_source_sha256_is_canonical_and_excludes_random_variants() -> None:
    plain = CaptionSource(text="猫, red hair")
    assert caption_source_sha256(plain) == caption_source_sha256(plain)

    captions = CaptionSource(captions=["first", "第二"])
    assert caption_source_sha256(captions) != caption_source_sha256(
        CaptionSource(captions=["first", "changed"])
    )

    structured = StructuredCaption(
        fixed=["portrait"],
        appearance=["red hair", "blue eyes"],
        tags=["smile"],
        environment=["studio"],
        nl="soft light",
    )
    source = CaptionSource(structured=structured)
    digest = caption_source_sha256(source)
    generate_caption_variants(source, 4, 0.5)
    generate_caption_variants(source, 4, 0.5)
    assert caption_source_sha256(source) == digest

    changed_fields = {
        "fixed": ["landscape"],
        "appearance": ["green hair"],
        "tags": ["serious"],
        "environment": ["outdoors"],
        "nl": "hard light",
    }
    for field, value in changed_fields.items():
        changed = CaptionSource(structured=replace(structured, **{field: value}))
        assert caption_source_sha256(changed) != digest

    tuple_and_set = CaptionSource(
        structured=replace(
            structured,
            fixed=("portrait",),
            tags={"smile", "friendly"},
        )
    )
    reversed_set = CaptionSource(
        structured=replace(
            structured,
            fixed=("portrait",),
            tags={"friendly", "smile"},
        )
    )
    assert caption_source_sha256(tuple_and_set) == caption_source_sha256(reversed_set)


def test_caption_source_sha256_accepts_real_structured_caption_parser_output() -> None:
    structured = structured_caption_from_json(
        {
            "fixed": {"quality": "best"},
            "character": {"name": "Alice", "variant": "summer"},
            "from_path": {"appearance": ["red hair"]},
            "ai_output": {
                "tags": ["smile"],
                "environment": "studio",
                "nl": "soft light",
            },
        }
    )
    source = CaptionSource(structured=structured)
    assert isinstance(structured, StructuredCaption)
    assert all(
        isinstance(value, (list, str))
        for value in (
            structured.fixed,
            structured.appearance,
            structured.tags,
            structured.environment,
            structured.nl,
        )
    )
    digest = caption_source_sha256(source)
    assert caption_source_sha256(source) == digest
    assert caption_source_sha256(
        CaptionSource(structured=replace(structured, nl="different light"))
    ) != digest


def test_family_cache_stamps_and_enforces_caption_sha256(tmp_path) -> None:
    digest = caption_source_sha256(CaptionSource(text="old caption"))
    strategy = _MinimalFamilyTextCache()
    cache_path = tmp_path / "caption.safetensors"
    _write_minimal_cache(strategy, cache_path, caption_sha256=digest)

    with safe_open(str(cache_path), framework="pt") as handle:
        assert handle.metadata()["caption_sha256"] == digest

    assert strategy.is_disk_cached_outputs_expected(
        str(cache_path), expected_caption_sha256=digest
    )
    assert not strategy.is_disk_cached_outputs_expected(
        str(cache_path),
        expected_caption_sha256=caption_source_sha256(CaptionSource(text="new caption")),
    )

    legacy_path = tmp_path / "legacy.safetensors"
    _write_minimal_cache(_MinimalFamilyTextCache(), legacy_path)
    assert _MinimalFamilyTextCache().is_disk_cached_outputs_expected(
        str(legacy_path), expected_caption_sha256=digest
    )
    assert not _MinimalFamilyTextCache(
        require_cache_identity=True
    ).is_disk_cached_outputs_expected(
        str(legacy_path), expected_caption_sha256=digest
    )

    fast = _MinimalFamilyTextCache(skip_disk_cache_validity_check=True)
    assert fast.is_disk_cached_outputs_expected(
        str(cache_path), expected_caption_sha256=digest
    )
    assert not fast.is_disk_cached_outputs_expected(
        str(cache_path), expected_caption_sha256="different"
    )
    assert _MinimalFamilyTextCache(
        skip_disk_cache_validity_check=True
    ).is_disk_cached_outputs_expected(
        str(legacy_path), expected_caption_sha256=digest
    )
    assert not _MinimalFamilyTextCache(
        skip_disk_cache_validity_check=True,
        require_cache_identity=True,
    ).is_disk_cached_outputs_expected(
        str(legacy_path), expected_caption_sha256=digest
    )


class _RecordingKreaCache:
    preprocess_batch_size = 1

    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        self.checks = []
        self.writes = []

    def get_outputs_npz_path(self, image_path, *, cache_dir, image_dir):
        del cache_dir, image_dir
        return str(self.cache_dir / (image_path.rsplit("/", 1)[-1] + ".safetensors"))

    def is_disk_cached_outputs_expected(self, path, **kwargs):
        self.checks.append(kwargs)
        try:
            with safe_open(path, framework="pt") as handle:
                return handle.metadata().get("caption_sha256") == kwargs["expected_caption_sha256"]
        except (OSError, ValueError):
            return False

    def cache_batch_outputs(self, _tokenize, _models, _encoding, batch):
        for info in batch:
            self.writes.append(info)
            save_file(
                {
                    "hiddens": torch.zeros((1, 1, 4), dtype=torch.bfloat16),
                    "mask": torch.ones((1,), dtype=torch.bool),
                    "caption_dropout_rate": torch.tensor(0.0),
                },
                info.text_encoder_outputs_npz,
                metadata={"caption_sha256": info.caption_sha256},
            )


def test_krea_cache_items_rebuilds_changed_caption_and_reuses_stable_variants(
    tmp_path,
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    image_path = tmp_path / "sample.png"
    strategy = _RecordingKreaCache(cache_dir)
    first = CaptionSource(text="red hair, blue eyes")
    common = dict(
        data_dir=tmp_path,
        cache_dir=cache_dir,
        batch_size=1,
        caption_shuffle_variants=2,
        caption_tag_dropout_rate=0.0,
        overwrite=False,
        caching_strategy=strategy,
        tokenize_strategy=object(),
        encoding_strategy=object(),
        text_encoder=object(),
    )

    assert _cache_items([(image_path, first)], **common) == (1, 0)
    changed = CaptionSource(text="green hair, blue eyes")
    assert _cache_items([(image_path, changed)], **common) == (1, 0)
    assert _cache_items([(image_path, changed)], **common) == (0, 1)

    changed_digest = caption_source_sha256(changed)
    with safe_open(strategy.writes[-1].text_encoder_outputs_npz, framework="pt") as handle:
        assert handle.metadata()["caption_sha256"] == changed_digest
    assert strategy.checks[-1]["expected_caption_sha256"] == changed_digest
    assert len(strategy.writes) == 2


def test_krea_empty_caption_sources_reuse_shuffled_dropout_cache(tmp_path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    image_path = tmp_path / "empty.png"
    strategy = _RecordingKreaCache(cache_dir)
    source = CaptionSource(captions=[])
    common = dict(
        data_dir=tmp_path,
        cache_dir=cache_dir,
        batch_size=1,
        caption_shuffle_variants=3,
        caption_tag_dropout_rate=0.75,
        overwrite=False,
        caching_strategy=strategy,
        tokenize_strategy=object(),
        encoding_strategy=object(),
        text_encoder=object(),
    )

    assert _cache_items([(image_path, source)], **common) == (1, 0)
    assert _cache_items([(image_path, source)], **common) == (0, 1)
    assert len(strategy.writes) == 1
    assert strategy.checks[-1]["expected_caption_sha256"] == caption_source_sha256(source)


def _load_qwen_preprocess_module(monkeypatch):
    module_name = "library.models.qwen_image_2_1.strategy"
    fake_strategy_module = ModuleType(module_name)
    fake_strategy_module.QwenImage21TextCache = object
    fake_strategy_module.QwenImage21TextEncodingStrategy = object
    fake_strategy_module.QwenImage21TokenizeStrategy = object
    monkeypatch.setitem(sys.modules, module_name, fake_strategy_module)
    return importlib.import_module("scripts.qwen_image_2_1.preprocess_te_cache")


def test_qwen_pending_items_marks_changed_caption_pending(monkeypatch, tmp_path) -> None:
    qwen_preprocess = _load_qwen_preprocess_module(monkeypatch)
    try:
        image_path = tmp_path / "sample.png"
        old = CaptionSource(text="old caption")
        changed = CaptionSource(text="new caption")

        class _PendingStrategy:
            def __init__(self, stored_digest):
                self.stored_digest = stored_digest
                self.checks = []

            def get_outputs_npz_path(self, image_path, *, cache_dir, image_dir):
                del image_path, image_dir
                return str(cache_dir) + "/sample.safetensors"

            def is_disk_cached_outputs_expected(self, _path, **kwargs):
                self.checks.append(kwargs)
                return kwargs["expected_caption_sha256"] == self.stored_digest

        strategy = _PendingStrategy(caption_source_sha256(old))
        assert qwen_preprocess._pending_items(
            [(image_path, old)],
            data_dir=tmp_path,
            cache_dir=tmp_path,
            strategy=strategy,
            variants=0,
            overwrite=False,
        ) == []
        assert qwen_preprocess._pending_items(
            [(image_path, changed)],
            data_dir=tmp_path,
            cache_dir=tmp_path,
            strategy=strategy,
            variants=0,
            overwrite=False,
        ) == [(image_path, changed)]
        assert strategy.checks[-1]["expected_caption_sha256"] == caption_source_sha256(changed)
    finally:
        sys.modules.pop("scripts.qwen_image_2_1.preprocess_te_cache", None)


def test_qwen_shared_cache_items_writes_caption_sha256(monkeypatch, tmp_path) -> None:
    qwen_preprocess = _load_qwen_preprocess_module(monkeypatch)
    try:
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        image_path = tmp_path / "sample.png"
        source = CaptionSource(text="qwen caption")
        strategy = _RecordingKreaCache(cache_dir)
        assert qwen_preprocess._cache_items is _cache_items
        assert qwen_preprocess._cache_items(
            [(image_path, source)],
            data_dir=tmp_path,
            cache_dir=cache_dir,
            batch_size=1,
            caption_shuffle_variants=0,
            caption_tag_dropout_rate=0.0,
            overwrite=False,
            caching_strategy=strategy,
            tokenize_strategy=object(),
            encoding_strategy=object(),
            text_encoder=object(),
        ) == (1, 0)
        with safe_open(strategy.writes[0].text_encoder_outputs_npz, framework="pt") as handle:
            assert handle.metadata()["caption_sha256"] == caption_source_sha256(source)
    finally:
        sys.modules.pop("scripts.qwen_image_2_1.preprocess_te_cache", None)
