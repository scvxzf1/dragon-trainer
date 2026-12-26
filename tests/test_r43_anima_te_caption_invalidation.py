"""CPU coverage for caption-aware reuse of Anima text sidecars."""

import pytest
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load, load_file, save_file

from library import cache_identity
from library.preprocess import text
from library.preprocess.captions import CaptionSource, read_caption_source


@pytest.fixture
def anima_cache(tmp_path, monkeypatch):
    Image.new("RGB", (8, 8)).save(tmp_path / "scene.png")
    calls = []

    def encode(captions, _tokenize, _encoding, _encoder, adapter, device, dtype):
        assert device.type == "cpu"
        calls.append(list(captions))
        n = len(captions)
        return (
            torch.zeros(n, 2, 3, dtype=dtype),
            torch.ones(n, 2, dtype=torch.int32),
            torch.zeros(n, 2, dtype=torch.long),
            torch.ones(n, 2, dtype=torch.int32),
            torch.zeros(n, 2, 4, dtype=dtype) if adapter is not None else None,
        )

    monkeypatch.setattr(text, "_encode_batch", encode)

    def run(**options):
        return text.cache_text_embeddings(
            tmp_path, object(), object(), object(),
            device=torch.device("cpu"), batch_size=4, min_pixels=0, verbose=False,
            **options,
        )

    return run, calls, tmp_path / "scene_anima_te.safetensors"


def _metadata(path):
    with safe_open(path, framework="pt") as handle:
        return handle.metadata()


@pytest.mark.parametrize("variants", [0, 3], ids=["single", "multi"])
def test_batch_keeps_caption_digest_out_of_shared_metadata(
    tmp_path, anima_cache, monkeypatch, variants
):
    run, _, _ = anima_cache
    Image.new("RGB", (8, 8)).save(tmp_path / "other.png")
    captions = {"scene": "river, hill", "other": "lake, sky"}
    for stem, caption in captions.items():
        (tmp_path / f"{stem}.txt").write_text(caption, encoding="utf-8")

    # Check the shared dict itself as well as the serialized copies.
    shared = {"model_family": "anima", "cache_schema": "anima_te_v1"}
    monkeypatch.setattr(cache_identity, "stamp", lambda *_: shared)
    assert run(caption_shuffle_variants=variants).written == 2
    assert "caption_sha256" not in shared
    for stem, caption in captions.items():
        assert _metadata(tmp_path / f"{stem}_anima_te.safetensors") == {
            **shared,
            "caption_sha256": text.caption_source_sha256(CaptionSource(text=caption)),
        }


@pytest.mark.parametrize("identity_inputs", [None, {"t5_tokenizer": "fixture"}])
@pytest.mark.parametrize("require_identity", [False, True])
def test_changed_text_only_rebuilds_edited_entry(
    tmp_path, anima_cache, identity_inputs, require_identity
):
    run, calls, path = anima_cache
    options = dict(identity_inputs=identity_inputs, require_cache_identity=require_identity)
    caption = tmp_path / "scene.txt"
    caption.write_text("red", encoding="utf-8")
    Image.new("RGB", (8, 8)).save(tmp_path / "other.png")
    (tmp_path / "other.txt").write_text("sky", encoding="utf-8")

    assert run(**options).written == 2
    original = _metadata(path)
    assert original["caption_sha256"] == text.caption_source_sha256(CaptionSource(text="red"))
    assert ("cache_identity" in original) == (identity_inputs is not None)
    assert run(**options).skipped == 2
    assert len(calls) == 1

    caption.write_text("tan", encoding="utf-8")
    stats = run(**options)
    assert (stats.written, stats.skipped) == (1, 1)
    assert calls[1:] == [["tan"]]
    assert _metadata(path) == {
        **original,
        "caption_sha256": text.caption_source_sha256(CaptionSource(text="tan")),
    }


def test_random_variants_reuse_source_digest_and_preserve_prior(tmp_path, anima_cache):
    run, calls, path = anima_cache
    caption = "tree, hill, lake, cloud, sun"
    (tmp_path / "scene.txt").write_text(caption, encoding="utf-8")
    options = dict(
        caption_shuffle_variants=4, caption_tag_dropout_rate=0.5,
        identity_inputs={"t5_tokenizer": "fixture"}, require_cache_identity=True,
        llm_adapter=object(), diff_output_preservation_class="landscape",
    )
    assert run(**options).written == 1
    assert len(calls[0]) == 4 and calls[0][0] == caption
    expected_sha = text.caption_source_sha256(CaptionSource(text=caption))
    assert _metadata(path)["caption_sha256"] == expected_sha
    tensors = load_file(path)
    assert tensors["v0_intact"].item() == 1
    assert all(f"prior_crossattn_emb_v{i}" in tensors for i in range(4))
    assert run(**options).skipped == 1
    assert len(calls) == 2  # Original batch and its prior batch, both on the first run.


@pytest.mark.parametrize("identity_inputs", [None, {"t5_tokenizer": "fixture"}])
@pytest.mark.parametrize("legacy_sha", [None, "   "], ids=["missing", "whitespace"])
def test_legacy_caption_warns_once_then_strict_rebuilds(
    tmp_path, anima_cache, monkeypatch, caplog, identity_inputs, legacy_sha
):
    run, calls, path = anima_cache
    monkeypatch.setattr(cache_identity, "_warned", set())
    (tmp_path / "scene.txt").write_text("river", encoding="utf-8")
    Image.new("RGB", (8, 8)).save(tmp_path / "other.png")
    options = dict(identity_inputs=identity_inputs)
    assert run(**options).written == 2
    paths = (path, tmp_path / "other_anima_te.safetensors")
    originals = {p: _metadata(p) for p in paths}
    for p in paths:
        legacy = dict(originals[p])
        if legacy_sha is None:
            del legacy["caption_sha256"]
        else:
            legacy["caption_sha256"] = legacy_sha
        save_file(load(p.read_bytes()), p, metadata=legacy)

    for _ in range(2):
        assert run(**options).skipped == 2
    assert len(calls) == 1
    assert caplog.text.count("unstamped text encoder caption cache") == 1
    assert all(_metadata(p).get("caption_sha256") == legacy_sha for p in paths)
    assert run(**options, require_cache_identity=True).written == 2
    assert len(calls) == 2
    assert {p: _metadata(p) for p in paths} == originals


def test_matching_digest_with_outer_whitespace_is_valid_in_strict_mode(tmp_path):
    path = tmp_path / "scene_anima_te.safetensors"
    digest = text.caption_source_sha256(CaptionSource(text="river"))
    save_file({"prompt_embeds": torch.zeros(2, 3)}, path, metadata={"caption_sha256": f" {digest} "})
    assert text._te_cache_reusable(path, None, True, expected_caption_sha256=f"\t{digest}\n")


@pytest.mark.parametrize(
    "mode, filename, before, after, expected",
    [
        ("json", "scene.json", '{"tags":["red"]}', '{"tags":["blue"]}', ["blue"]),
        (
            "captions_json", "captions.json",
            '{"scene.png":["sky","red"]}', '{"scene.png":["sky","blue"]}', ["sky", "blue"],
        ),
    ],
)
def test_json_source_edit_rebuilds_cache(
    tmp_path, anima_cache, mode, filename, before, after, expected
):
    run, calls, path = anima_cache
    source = tmp_path / filename
    source.write_text(before, encoding="utf-8")
    assert run(caption_source_mode=mode).written == 1
    first = _metadata(path)["caption_sha256"]
    assert run(caption_source_mode=mode).skipped == 1

    source.write_text(after, encoding="utf-8")
    assert run(caption_source_mode=mode).written == 1
    assert calls[1:] == [expected]
    resolved = read_caption_source(tmp_path / "scene.png", caption_source_mode=mode)
    updated = _metadata(path)
    assert updated == {
        "model_family": "anima",
        "cache_schema": "anima_te_v1",
        "caption_sha256": text.caption_source_sha256(resolved),
    }
    assert updated["caption_sha256"] != first
    if mode == "captions_json":
        tensors = load_file(path)
        assert tensors["caption_multi_source"].item() == tensors["v0_intact"].item() == 1


def test_unreadable_header_rebuilds_without_identity(anima_cache, caplog):
    run, calls, path = anima_cache
    path.write_bytes(b"broken")
    assert text._te_cache_reusable(path, None, False)  # Legacy three-argument fast path.
    assert run(identity_inputs=None).written == 1
    assert "re-encoding unreadable text cache" in caplog.text
    assert calls == [[""]]
    assert _metadata(path)["caption_sha256"] == text.caption_source_sha256(CaptionSource())
