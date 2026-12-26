"""CPU regression tests for TE/PE cache replacement and the MOSS identity flag."""

import argparse
import errno
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import safetensors.torch as st
import torch
from PIL import Image
from safetensors import safe_open

from library.io import cache
from library.models.moss_image import strategy as moss
from library.preprocess import pe, text
from library.strategies import text_cache
from scripts.moss_image import preprocess_te_cache as moss_cli


@pytest.mark.parametrize("metadata", [None, {"encoder": "test", "version": "1"}])
def test_atomic_save_round_trip(tmp_path, metadata):
    target = tmp_path / "nested" / "cache.safetensors"
    tensors = {"features": torch.arange(6).reshape(2, 3)}
    cache.atomic_save_safetensors(tensors, target, metadata=metadata)

    with safe_open(str(target), framework="pt", device="cpu") as handle:
        assert handle.metadata() == metadata
        assert torch.equal(handle.get_tensor("features"), tensors["features"])
    assert not list(tmp_path.rglob("*.tmp"))


def test_relative_target_and_closed_handle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = Path("foo.safetensors")
    target.write_bytes(b"previous cache")
    create = cache.tempfile.NamedTemporaryFile
    handles = []

    def track_temp(**kwargs):
        handles.append(create(**kwargs))
        return handles[-1]

    def save_legacy(tensors, filename):
        assert handles[-1].closed
        assert Path(filename) == Path(handles[-1].name)
        assert Path(filename).parent == tmp_path
        assert target.read_bytes() == b"previous cache"
        st.save_file(tensors, filename)

    monkeypatch.setattr(cache.tempfile, "NamedTemporaryFile", track_temp)
    tensors = {"features": torch.arange(3, dtype=torch.bfloat16)}
    cache.atomic_save_safetensors(tensors, str(target), save_fn=save_legacy)
    torch.testing.assert_close(st.load_file(str(target))["features"], tensors["features"])
    assert not list(tmp_path.glob("*.tmp"))

    # A two-argument writer must never silently drop requested identity metadata.
    original = target.read_bytes()
    with pytest.raises(TypeError, match="metadata"):
        cache.atomic_save_safetensors(tensors, target, metadata={"family": "test"}, save_fn=save_legacy)
    assert target.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))


def test_relative_destination_is_bound_before_save(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    unrelated = other / "foo.safetensors"
    unrelated.write_bytes(b"unrelated")

    def save_then_change_directory(tensors, filename):
        st.save_file(tensors, filename)
        monkeypatch.chdir(other)

    cache.atomic_save_safetensors({"new": torch.ones(1)}, "foo.safetensors", save_fn=save_then_change_directory)
    assert unrelated.read_bytes() == b"unrelated"
    assert (tmp_path / "foo.safetensors").is_file()
    assert not list(tmp_path.rglob("*.tmp"))


def test_real_replace_failure_preserves_directory_and_other_temp(tmp_path):
    target = tmp_path / "cache.safetensors"
    target.mkdir()
    existing = target / "existing"
    existing.write_bytes(b"keep")
    other = tmp_path / f".{target.name}.other.tmp"
    other.write_bytes(b"other writer")
    with pytest.raises(OSError) as exc:
        cache.atomic_save_safetensors({"new": torch.ones(1)}, str(target))
    assert Path(exc.value.filename2) == target
    assert existing.read_bytes() == b"keep"
    assert list(tmp_path.glob("*.tmp")) == [other]
    assert other.read_bytes() == b"other writer"


def _interrupt_save(tensors, path, metadata=None):
    Path(path).write_bytes(b"partial")
    raise KeyboardInterrupt("interrupted save")


@pytest.mark.parametrize("failure", ["close", "save", "replace"])
def test_atomic_save_failure(tmp_path, monkeypatch, failure):
    target = tmp_path / "cache.safetensors"
    original = st.save({"old": torch.tensor([1])})
    target.write_bytes(original)
    tensors = {"new": torch.arange(3)}

    def fail_replace(src, dst):
        assert dst == target
        assert src.parent == target.parent
        assert src.name.startswith(f".{target.name}.") and src.suffix == ".tmp"
        assert torch.equal(st.load_file(str(src))["new"], tensors["new"])
        raise OSError(errno.EXDEV, "replace failed")

    if failure == "close":
        create = cache.tempfile.NamedTemporaryFile

        @contextmanager
        def fail_close(**kwargs):
            with create(**kwargs) as handle:
                yield handle
            raise OSError("close failed")

        monkeypatch.setattr(cache.tempfile, "NamedTemporaryFile", fail_close)
        with pytest.raises(OSError, match="close failed"):
            cache.atomic_save_safetensors(tensors, target)
    elif failure == "save":
        with pytest.raises(KeyboardInterrupt, match="interrupted save"):
            cache.atomic_save_safetensors(tensors, target, save_fn=_interrupt_save)
    else:
        monkeypatch.setattr(cache.os, "replace", fail_replace)
        with pytest.raises(OSError, match="replace failed"):
            cache.atomic_save_safetensors(tensors, target)

    assert target.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))


def test_cleanup_denied_keeps_original_error(tmp_path, monkeypatch):
    target = tmp_path / "cache.safetensors"
    target.write_bytes(b"previous cache")
    primary = PermissionError("replace denied")

    def deny_replace(src, dst):
        raise primary

    def deny_unlink(path, *, missing_ok):
        raise PermissionError("cleanup denied")

    with monkeypatch.context() as patch:
        patch.setattr(cache.os, "replace", deny_replace)
        patch.setattr(Path, "unlink", deny_unlink)
        with pytest.raises(PermissionError, match="replace denied") as exc:
            cache.atomic_save_safetensors({"new": torch.ones(1)}, target)

    assert exc.value is primary
    assert target.read_bytes() == b"previous cache"
    (leftover,) = tmp_path.glob("*.tmp")
    leftover.unlink()
    assert any("cleanup denied" in note and leftover.name in note for note in primary.__notes__)


@pytest.mark.parametrize("enabled", [False, True])
def test_moss_identity_flag(tmp_path, monkeypatch, enabled):
    from scripts.krea2 import preprocess_te_cache as krea_cli
    from scripts.tasks import preprocess as tasks

    row = {"source_image_dir": str(tmp_path), "require_cache_identity": enabled}
    commands = []
    monkeypatch.setattr(tasks, "run", commands.append)
    monkeypatch.setattr(tasks, "_path", lambda *args: str(tmp_path))
    monkeypatch.setattr(tasks, "_text_cache_dir_for_row", lambda row: str(tmp_path))
    monkeypatch.setattr(tasks, "_path_overrides_value", lambda: {"moss_te_quantization": "bf16"})
    moss_cli.run_task(row, [], shuffle_variants=0, tag_dropout_rate=0)
    (moss_cmd,) = commands
    assert moss_cmd.count("--require_cache_identity") == int(enabled)

    parse = argparse.ArgumentParser.parse_args

    def check_krea_args(parser, *args, **kwargs):
        assert parse(parser, *args, **kwargs).require_cache_identity is enabled
        raise StopIteration("Krea args parsed")

    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", [
            "preprocess_te_cache.py", "--dir", str(tmp_path), "--cache_dir", str(tmp_path),
            "--qwen3", str(tmp_path), *tasks._reuse_overwrite_args(row, kind="te"),
        ])
        patch.setattr(krea_cli, "setup_logging", lambda: None)
        patch.setattr(argparse.ArgumentParser, "parse_args", check_krea_args)
        with pytest.raises(StopIteration, match="Krea args parsed"):
            krea_cli.main()

    monkeypatch.setattr(sys, "argv", moss_cmd[2:])
    monkeypatch.setattr(moss_cli, "setup_logging", lambda: None)
    real_cache = moss.MossImageTextCache

    def check_cache(*args, **kwargs):
        assert kwargs["require_cache_identity"] is enabled
        assert real_cache(*args, **kwargs).require_cache_identity is enabled
        raise StopIteration("cache constructed")

    monkeypatch.setattr(moss, "MossImageTextCache", check_cache)
    with pytest.raises(StopIteration, match="cache constructed"):
        moss_cli.main()


@contextmanager
def _check_interrupted_writer(monkeypatch, module, target):
    monkeypatch.setattr(module, "save_file", _interrupt_save)
    with pytest.raises(KeyboardInterrupt, match="interrupted save"):
        yield
    assert target.read_bytes() == b"previous cache"
    assert not list(target.parent.glob("*.tmp"))


@pytest.mark.parametrize("variants", [0, 2])
def test_anima_text_writer(tmp_path, monkeypatch, variants):
    image = tmp_path / "sample.png"
    Image.new("RGB", (16, 16)).save(image)
    image.with_suffix(".txt").write_text("red, blue", encoding="utf-8")
    target = text._te_cache_path(image, None, tmp_path)
    target.write_bytes(b"previous cache")

    def encode(captions, *args):
        size = len(captions)
        return torch.ones(size, 2, 3), torch.ones(size, 2), torch.zeros(size, 2), torch.ones(size, 2), None

    monkeypatch.setattr(text, "_encode_batch", encode)
    with _check_interrupted_writer(monkeypatch, st, target):
        text.cache_text_embeddings(
            tmp_path, None, None, None, device=torch.device("cpu"), batch_size=1,
            min_pixels=0, overwrite=True, caption_shuffle_variants=variants,
        )


def test_pooled_writer(tmp_path, monkeypatch):
    source, target = tmp_path / "te.safetensors", tmp_path / "nested" / "pooled.safetensors"
    features = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    st.save_file({"crossattn_emb": features}, str(source), metadata=None)
    save_file = st.save_file
    monkeypatch.setattr(st, "save_file", lambda tensors, filename: save_file(tensors, filename))
    assert text._emit_pooled(source, target)
    with safe_open(str(target), framework="pt", device="cpu") as handle:
        assert handle.metadata() is None
        torch.testing.assert_close(handle.get_tensor("pooled"), features.amax(dim=0))

    target.write_bytes(b"previous cache")
    with _check_interrupted_writer(monkeypatch, st, target):
        text._emit_pooled(source, target)


def test_pe_feature_writer(tmp_path, monkeypatch):
    from library.vision import buckets

    image = tmp_path / "sample.png"
    Image.new("RGB", (16, 16)).save(image)
    bundle = SimpleNamespace(
        name="pe", d_enc=3, bucket_spec=SimpleNamespace(patch=16), device=torch.device("cpu"),
    )
    target = pe.cache_path_for(image, bundle.name)

    def encode(*args, **kwargs):
        # Simulate another writer publishing after the pre-skip check.
        target.write_bytes(b"previous cache")
        return [torch.ones(2, 3)]

    monkeypatch.setattr(buckets, "pick_bucket", lambda *args: (1, 1))
    monkeypatch.setattr(pe, "encode_pe_from_imageminus1to1", encode)
    with _check_interrupted_writer(monkeypatch, st, target):
        pe.cache_pe_features(tmp_path, bundle, num_workers=0)


def test_pe_centroid_writer(tmp_path, monkeypatch):
    source = pe.cache_path_for(tmp_path / "sample.png", "pe")
    st.save_file({"image_features": torch.ones(2, 3)}, str(source))
    target = tmp_path / "centroid.safetensors"
    target.write_bytes(b"previous cache")
    with _check_interrupted_writer(monkeypatch, st, target):
        pe.write_pe_centroid(tmp_path, target, encoder="pe")


@pytest.mark.parametrize("family", ["krea2_raw", "z_image", "qwen_image_2_1", "moss_image"])
def test_strategy_writer(tmp_path, monkeypatch, family):
    if family == "moss_image":
        module = moss
        strategy = moss.MossImageTextCache(True, 1, False, quantization="bf16")
    else:
        module = text_cache
        strategy = text_cache.FamilySafetensorsTextCacheStrategy(batch_size=1)
        strategy.MODEL_FAMILY = family

    target = tmp_path / "te.safetensors"
    target.write_bytes(b"previous cache")
    info = SimpleNamespace(caption="blue", caption_dropout_rate=0, text_encoder_outputs_npz=str(target))
    tokenizer = SimpleNamespace(tokenize=lambda captions: captions)
    encoder = SimpleNamespace(encode_tokens=lambda *args: (torch.ones(1, 2, 3), torch.ones(1, 2)))
    with _check_interrupted_writer(monkeypatch, module, target):
        strategy.cache_batch_outputs(tokenizer, [SimpleNamespace(quantization="bf16")], encoder, [info])
