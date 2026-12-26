"""CPU checks for publishing complete Anima weights and training previews."""

import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

from library.anima import training as anima
from library.anima import weights
from library.models.krea2_raw import training_preview as krea2
from library.models.moss_image import training_preview as moss
from library.models.qwen_image_2_1 import training_preview as qwen
from library.models.z_image import training_preview as z_image
from library.training.sample_preview_common import atomic_save_preview_latent


@pytest.mark.parametrize("metadata,dtype", [(None, None), ({"name": "anima"}, torch.float32)])
def test_anima_weights_round_trip(tmp_path, monkeypatch, metadata, dtype):
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.chdir(run)
    target = run / "model.safetensors"
    target.write_bytes(b"previous")
    tensor = torch.arange(6).reshape(2, 3).T
    expected_metadata = {**(metadata or {}), "format": "pt"}
    save_file = weights.save_file
    written = []

    def observe_save(tensors, filename, metadata):
        path = Path(filename)
        assert path.parent == run and path.suffix == ".tmp"
        monkeypatch.chdir(tmp_path)
        save_file(tensors, filename, metadata=metadata)
        assert target.read_bytes() == b"previous"
        written.append(path)

    monkeypatch.setattr(weights, "save_file", observe_save)
    weights.save_anima_model(target.name, {"block.weight": tensor}, metadata, dtype)
    assert len(written) == 1
    assert list(tmp_path.iterdir()) == [run]
    assert list(run.iterdir()) == [target]
    if metadata is not None:
        assert metadata == expected_metadata
    with safe_open(target, framework="pt", device="cpu") as saved:
        assert saved.metadata() == expected_metadata
        assert saved.keys() == ["net.block.weight"]
        expected_tensor = tensor if dtype is None else tensor.to(dtype)
        torch.testing.assert_close(saved.get_tensor("net.block.weight"), expected_tensor)


def test_preview_creates_relative_parent_and_round_trips(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    relative = Path("sample/latents/preview.pt")
    target = tmp_path / relative
    payload = {"latents": torch.arange(4), "prompt": "sunrise"}
    save = torch.save

    def change_cwd_and_save(payload, filename):
        monkeypatch.chdir(target.parent)
        assert Path(filename).parent == target.parent
        save(payload, filename)

    monkeypatch.setattr(torch, "save", change_cwd_and_save)
    atomic_save_preview_latent(payload, str(relative))
    assert list(target.parent.iterdir()) == [target]
    saved = torch.load(target, map_location="cpu")
    torch.testing.assert_close(saved.pop("latents"), payload["latents"])
    assert saved == {"prompt": "sunrise"}


@pytest.mark.parametrize("filename", ["model.safetensors", "preview.pt"])
@pytest.mark.parametrize("failure", ["save", "replace"])
def test_failed_publish_preserves_previous_file(tmp_path, monkeypatch, filename, failure):
    target = tmp_path / filename
    target.write_bytes(b"previous")

    def fail_save(payload, path, **kwargs):
        Path(path).write_bytes(b"partial")
        raise OSError("save failed")

    def fail_replace(src, dst):
        assert Path(src).stat().st_size > 0
        assert dst == target
        raise OSError("replace failed")

    if failure == "replace":
        monkeypatch.setattr(os, "replace", fail_replace)
    else:
        monkeypatch.setattr(weights, "save_file", fail_save)
        monkeypatch.setattr(torch, "save", fail_save)

    with pytest.raises(OSError, match=f"{failure} failed"):
        if target.suffix == ".pt":
            atomic_save_preview_latent({"latents": torch.ones(1)}, target)
        else:
            weights.save_anima_model(str(target), {"weight": torch.ones(1)}, {})
    assert target.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [target]


def test_interrupted_writer_preserves_later_preview(tmp_path):
    target = tmp_path / "preview.pt"
    complete = {"latents": torch.ones(1, dtype=torch.bfloat16)}

    def write_then_interrupt(payload, filename):
        pending = Path(filename)
        pending.write_bytes(b"partial")
        assert not list(tmp_path.glob("*.pt"))
        atomic_save_preview_latent(complete, target)
        assert pending.read_bytes() == b"partial"
        raise KeyboardInterrupt("first writer interrupted")

    with pytest.raises(KeyboardInterrupt, match="first writer interrupted"):
        atomic_save_preview_latent({}, target, save_fn=write_then_interrupt)
    assert list(tmp_path.iterdir()) == [target]
    torch.testing.assert_close(torch.load(target, map_location="cpu"), complete)


def test_preview_cleanup_failure_annotates_original_interrupt(tmp_path, monkeypatch):
    target = tmp_path / "preview.pt"
    interrupted = KeyboardInterrupt("save interrupted")

    def interrupt(payload, path):
        raise interrupted

    def fail_unlink(path, *, missing_ok):
        raise PermissionError("cleanup denied")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail_unlink)
        with pytest.raises(KeyboardInterrupt) as caught:
            atomic_save_preview_latent({}, target, save_fn=interrupt)
    assert caught.value is interrupted
    assert not target.exists()
    (leftover,) = tmp_path.glob("*.tmp")
    leftover.unlink()
    assert any(str(leftover) in note and "cleanup denied" in note for note in interrupted.__notes__)


@pytest.mark.parametrize(
    "family", [anima, krea2, z_image, moss, qwen],
    ids=["anima", "krea2_raw", "z_image", "moss_image", "qwen_image_2_1"],
)
def test_preview_writer_publishes_complete_record(tmp_path, monkeypatch, family):
    args = SimpleNamespace(output_dir=str(tmp_path), output_name="run")
    spec = SimpleNamespace(
        prompt="sunrise", enum=2, seed=19, width=128, height=64,
        sample_steps=3, scale=1.5, flow_shift=2.0,
    )
    prompt = {"prompt": spec.prompt, "enum": spec.enum, "seed": spec.seed}
    accelerator = SimpleNamespace(device=torch.device("cpu"), autocast=nullcontext)
    latent = torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2)
    save_dir = tmp_path / "sample"
    target = save_dir / "latents" / "run_000007_02_20260101000000_19.pt"
    save = torch.save
    written = []

    def observe_save(payload, filename):
        path = Path(filename)
        assert path.parent == target.parent
        assert path.name.startswith(f".{target.name}.") and path.suffix == ".tmp"
        save(payload, filename)
        assert not list(target.parent.glob("*.pt"))
        written.append(path)

    monkeypatch.setattr(family.time, "strftime", lambda *_: "20260101000000")
    # Isolate the shared fallback so only an explicit save_fn can reach observe_save.
    monkeypatch.setattr("library.training.sample_preview_common.torch", SimpleNamespace(save=save))
    monkeypatch.setattr(family.torch, "save", observe_save)
    expected = {"prompt": "sunrise", "enum": 2}
    if family is anima:
        monkeypatch.setattr(anima.torch, "manual_seed", lambda seed: None)
        monkeypatch.setattr(anima.torch.cuda, "manual_seed_all", lambda seed: None)
        monkeypatch.setattr(anima, "do_sample", lambda *args: latent)
        dit = SimpleNamespace(dtype=torch.float32, use_llm_adapter=False)
        result = anima._sample_image_inference(
            accelerator, args, dit, None, None, None, None, str(save_dir), prompt, None, 7,
            {"sunrise": (torch.ones(1),) * 4}, None,
        )
    elif family is qwen:
        monkeypatch.setattr(qwen, "prepare_dtype", lambda args: (torch.float32, None))
        monkeypatch.setattr(qwen, "generate_preview", lambda *args, **kwargs: latent)
        result = qwen._sample_local(
            accelerator, args, torch.nn.Linear(1, 1), None, [prompt],
            {qwen.condition_key(prompt): ()}, None, 7,
        )
        expected = {
            "model_family": "qwen_image_2_1",
            "metadata": {
                "width": 512, "height": 512, "sample_steps": 28, "guidance_scale": 1.0,
                "prompt": "sunrise", "enum": 2, "seed": 19, "sample_sampler": "euler", "step": 7,
            },
        }
    elif family is moss:
        result = moss._stage_latent(args, latent, spec, None, 7)
        expected["model_family"] = "moss_image"
        expected["metadata"] = {
            "width": 128, "height": 64, "sample_steps": 3, "guidance_scale": 1.5,
            "flow_shift": 2.0, "sample_sampler": "euler", "seed": 19, "step": 7,
        }
    else:
        result = family._stage_latent(args, str(save_dir), latent, spec, None, 7)
        if family is z_image:
            expected["model_family"] = "z_image"

    if family is qwen:
        assert result is None
    elif family is moss:
        assert isinstance(result, Path) and result == target
    else:
        assert isinstance(result, str) and result == str(target)
    assert len(written) == 1
    assert list(target.parent.iterdir()) == [target]
    saved = torch.load(target, map_location="cpu")
    torch.testing.assert_close(saved.pop("latents"), latent)
    assert saved == expected
