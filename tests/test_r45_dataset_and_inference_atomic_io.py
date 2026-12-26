import argparse
import json
import os
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from library.config.loader import DreamBoothDatasetParams, DreamBoothSubsetParams
from library.datasets import dreambooth
from library.inference import output, uncond


def _assert_temp_path(path, target):
    path = Path(path)
    assert path.parent == target.parent
    assert path.name.startswith(f".{target.name}.")
    assert path.suffix == ".tmp"


def test_dataset_writes_relative_paths_and_unicode(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = Path("images")
    folder.mkdir()
    image = folder / "sample.png"
    Image.new("RGB", (32, 24)).save(image)
    caption = "雪山，café 🌲"
    image.with_suffix(".caption").write_text(caption, encoding="utf-8")
    params = DreamBoothSubsetParams(image_dir=str(folder), cache_info=True, caption_separator=",")
    subset = dreambooth.DreamBoothSubset(**asdict(params))
    dreambooth.DreamBoothDataset(
        [subset], is_training_dataset=True, **asdict(DreamBoothDatasetParams())
    )

    target = folder / dreambooth.DreamBoothDataset.IMAGE_INFO_CACHE_FILE
    raw = target.read_text(encoding="utf-8")
    expected = {str(image): {"caption": caption, "resolution": [32, 24]}}
    assert raw == json.dumps(expected, ensure_ascii=False, indent=2)
    assert not list(folder.glob("*.tmp"))


@pytest.mark.parametrize("stage", ["dump", "replace"])
def test_info_cache_failure_preserves_old_file(tmp_path, monkeypatch, stage):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "metadata_cache.json"
    old = b'{"old": {}}'
    target.write_bytes(old)

    def fail_dump(data, stream, **kwargs):
        _assert_temp_path(stream.name, target)
        stream.write("{")
        raise KeyboardInterrupt("interrupted dump")

    def fail_replace(src, dst):
        _assert_temp_path(src, target)
        assert dst == target
        assert json.loads(src.read_text(encoding="utf-8")) == {"new": {}}
        raise OSError("failed replace")

    if stage == "dump":
        monkeypatch.setattr(json, "dump", fail_dump)
        error = KeyboardInterrupt
    else:
        monkeypatch.setattr(os, "replace", fail_replace)
        error = OSError
    with pytest.raises(error, match=stage):
        dreambooth._write_image_info_cache(target.name, {"new": {}})
    assert target.read_bytes() == old
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("stage", ["close", "dump", "flush"])
def test_info_cache_close_failure(tmp_path, monkeypatch, stage):
    target = tmp_path / "metadata_cache.json"
    old = b'{"old": {}}'
    target.write_bytes(old)
    create = dreambooth.tempfile.NamedTemporaryFile
    flush_error = OSError("flush failed")

    def fail_flush():
        raise flush_error

    @contextmanager
    def fail_close(**kwargs):
        try:
            with create(**kwargs) as stream:
                if stage == "flush":
                    monkeypatch.setattr(stream, "flush", fail_flush)
                yield stream
        finally:
            raise OSError("close failed")

    monkeypatch.setattr(dreambooth.tempfile, "NamedTemporaryFile", fail_close)
    if stage == "close":
        with pytest.raises(OSError, match="close failed"):
            dreambooth._write_image_info_cache(target, {"new": {}})
    else:
        data = {"bad": object()} if stage == "dump" else {"new": {}}
        with pytest.raises(TypeError if stage == "dump" else OSError) as exc:
            dreambooth._write_image_info_cache(target, data)
        if stage == "flush":
            assert exc.value is flush_error
        assert any("close failed" in note for note in exc.value.__notes__)
    assert target.read_bytes() == old
    assert not list(tmp_path.glob("*.tmp"))


def test_info_cache_cleanup_failure_keeps_original_error(tmp_path, monkeypatch):
    def fail_unlink(self, **kwargs):
        raise PermissionError("cleanup denied")

    target = tmp_path / "metadata_cache.json"
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail_unlink)
        with pytest.raises(TypeError, match="not JSON serializable") as exc:
            dreambooth._write_image_info_cache(str(target), {"bad": object()})
    (temp,) = tmp_path.glob("*.tmp")
    assert any(str(temp) in note and "cleanup denied" in note for note in exc.value.__notes__)
    assert not target.exists()
    temp.unlink()


def test_uncond_round_trip_creates_parent(tmp_path):
    target = tmp_path / "missing" / uncond.UNCOND_TE_FILENAME
    crossattn = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    pooled = torch.ones(4)
    uncond._write_sidecar(target, crossattn, pooled)

    saved = load_file(target)
    assert set(saved) == {"crossattn_emb", "pooled"}
    torch.testing.assert_close(saved["crossattn_emb"], crossattn, rtol=0, atol=0)
    torch.testing.assert_close(saved["pooled"], pooled, rtol=0, atol=0)
    assert not list(target.parent.glob("*.tmp"))


@pytest.fixture
def latent_args(tmp_path, monkeypatch):
    monkeypatch.setattr(output, "get_time_flag", lambda: "fixed")
    return argparse.Namespace(
        save_path=str(tmp_path), seed=42, no_metadata=False,
        prompt="雪山", negative_prompt="fog", infer_steps=12, guidance_scale=3.5,
    )


@pytest.mark.parametrize("no_metadata", [True, False])
def test_latent_round_trip(tmp_path, latent_args, no_metadata):
    latent_args.no_metadata = no_metadata
    latent = torch.arange(12, dtype=torch.float16).reshape(3, 4).t()
    path = output.save_latent(latent, latent_args, height=256, width=384)

    assert path == str(tmp_path / "fixed_42_latent.safetensors")
    with safe_open(path, framework="pt", device="cpu") as saved:
        assert saved.keys() == ["latent"]
        torch.testing.assert_close(saved.get_tensor("latent"), latent, rtol=0, atol=0)
        expected = None if no_metadata else {
            "seeds": "42", "prompt": "雪山", "negative_prompt": "fog",
            "height": "256", "width": "384", "infer_steps": "12", "guidance_scale": "3.5",
        }
        assert saved.metadata() == expected
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("module", [uncond, output], ids=["sidecar", "latent"])
def test_legacy_writer_and_relative_paths(tmp_path, monkeypatch, latent_args, module):
    monkeypatch.chdir(tmp_path)
    name = uncond.UNCOND_TE_FILENAME if module is uncond else "fixed_42_latent.safetensors"
    target = tmp_path / "relative" / name
    calls = []

    def save_legacy(tensors, path):
        assert isinstance(path, str)
        _assert_temp_path(path, target)
        calls.append(set(tensors))
        save_file(tensors, path)

    monkeypatch.setattr(module, "save_file", save_legacy)
    if module is uncond:
        uncond._write_sidecar(Path("relative") / name, torch.ones(3, 4), torch.ones(4))
        assert calls == [{"crossattn_emb", "pooled"}]
    else:
        latent_args.save_path = "relative"
        latent_args.no_metadata = True
        path = output.save_latent(torch.ones(2, 3), latent_args, height=256, width=384)
        assert path == "relative/fixed_42_latent.safetensors"
        assert calls == [{"latent"}]

        # A legacy writer cannot store requested metadata. Never silently drop it.
        old = target.read_bytes()
        latent_args.no_metadata = False
        with pytest.raises(TypeError, match="metadata"):
            output.save_latent(torch.zeros(2, 3), latent_args, height=256, width=384)
        assert target.read_bytes() == old
    assert target.is_file()
    assert not list(target.parent.glob("*.tmp"))


@pytest.mark.parametrize("module", [uncond, output], ids=["sidecar", "latent"])
@pytest.mark.parametrize("stage", ["save_file", "replace"])
def test_safetensors_failure_preserves_old_file(tmp_path, monkeypatch, latent_args, module, stage):
    name = uncond.UNCOND_TE_FILENAME if module is uncond else "fixed_42_latent.safetensors"
    target = tmp_path / name
    save_file({"old": torch.zeros(1)}, target)
    old = target.read_bytes()

    def fail_save(tensors, path, **kwargs):
        _assert_temp_path(path, target)
        Path(path).write_bytes(b"partial")
        raise OSError("failed save_file")

    def fail_replace(src, dst):
        _assert_temp_path(src, target)
        assert dst == target
        raise OSError("failed replace")

    if stage == "save_file":
        monkeypatch.setattr(module, "save_file", fail_save)
    else:
        monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match=stage):
        if module is uncond:
            uncond._write_sidecar(target, torch.ones(3, 4), torch.ones(4))
        else:
            output.save_latent(torch.ones(2, 3), latent_args, height=256, width=384)
    assert target.read_bytes() == old
    assert not list(tmp_path.glob("*.tmp"))
