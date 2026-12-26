import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch
from PIL import Image
from safetensors import safe_open

from library.datasets.image_utils import cache_batch_latents
from library.datasets.subsets import ImageInfo
from library.models import dcgen_forge
from library.quantization import qtip_hessian
from library.runtime.convrot.prequant import PrequantLayerPayload, save_prequant_checkpoint


@pytest.fixture(
    params=["qtip.safetensors", "conv.safetensors", "conv.sft", "conv", "conv.pt", "forge.safetensors"]
)
def checkpoint(request, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("nested") / request.param
    if path.stem == "qtip":
        save = partial(
            qtip_hessian.save_qtip_hessian, path, diag_h=torch.tensor([1.0, 2.0]),
            h_rot=torch.diag(torch.tensor([1.0, 2.0])), n_tokens=17,
        )
        return save, path, qtip_hessian, "save_file"
    if path.stem == "forge":
        home = tmp_path / "home"
        monkeypatch.setenv("ANIMA_HOME", str(home))
        model = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
        torch.nn.init.constant_(model.weight, 0.5)
        save = partial(dcgen_forge.save_forged_dit, model, path, dc_ae="test-ae")
        return save, home / path, dcgen_forge, "save_file"

    layers = {"fc": (torch.arange(4, dtype=torch.int8).reshape(1, 4), torch.ones(1))}
    save = partial(save_prequant_checkpoint, path, layers, group_size=4, mode="w8a16")
    if path.suffix == ".pt":
        return save, path, torch, "save"
    target = path if path.suffix else path.with_suffix(".safetensors")
    return save, target, safetensors.torch, "save_file"


def test_save_relative_checkpoint(checkpoint):
    save, target, _, _ = checkpoint
    assert save() == target
    assert list(target.parent.iterdir()) == [target]
    if target.suffix == ".pt":
        payload = torch.load(target, map_location="cpu", weights_only=True)
        state, metadata = payload["state_dict"], payload["metadata"]
    else:
        with safe_open(str(target), framework="pt", device="cpu") as handle:
            state = {key: handle.get_tensor(key) for key in handle.keys()}
            metadata = handle.metadata()
    if target.stem == "qtip":
        assert metadata == {"format": "qtip-hessian-v1", "n_tokens": "17"}
        diag = torch.tensor([1.0, 2.0], dtype=torch.float64)
        torch.testing.assert_close(state["diag_h"], diag)
        torch.testing.assert_close(state["h_rot"], torch.diag(diag))
    elif target.stem == "forge":
        assert metadata == {
            "dcgen_space": "dcgen_f32c32",
            "latent_channels": "32",
            "patch_spatial": "1",
            "vae_spatial_compression": "32",
            "dc_ae": "test-ae",
        }
        torch.testing.assert_close(state["weight"], torch.full((1, 2), 0.5, dtype=torch.bfloat16))
    else:
        assert metadata == {
            "format": "anima_lora_convrot_prequant_v1",
            "group_size": "4",
            "rht": "sylvester",
            "layer_count": "1",
            "mode": "w8a16",
        }
        expected = torch.tensor([[0, 1, 2, 3]], dtype=torch.int8)
        torch.testing.assert_close(state["fc.weight"], expected)
        torch.testing.assert_close(state["fc.scale"], torch.ones(1))


@pytest.mark.parametrize(
    ("filename", "expected"),
    [("conv", "conv.safetensors"), ("conv.sft", "conv.sft"), ("conv.pt", "conv.pt")],
)
def test_prequant_anchors_path_before_iterating_layers(tmp_path, monkeypatch, filename, expected):
    monkeypatch.chdir(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    unrelated = other / expected
    unrelated.write_bytes(b"unrelated")

    def layers():
        monkeypatch.chdir(other)
        yield PrequantLayerPayload("fc", torch.ones(1, 4, dtype=torch.int8), torch.ones(1))

    assert save_prequant_checkpoint(filename, layers(), group_size=4) == Path(expected)
    assert unrelated.read_bytes() == b"unrelated"
    assert (tmp_path / expected).is_file()
    assert not list(tmp_path.rglob("*.tmp"))


def test_checkpoint_cwd_change_during_write(checkpoint, tmp_path, monkeypatch):
    save, path, writer, attribute = checkpoint
    target = path.absolute()
    target.parent.mkdir(parents=True)
    target.write_bytes(b"original")
    other = tmp_path / "other"
    other.mkdir()
    write = getattr(writer, attribute)

    def write_then_chdir(*args, **kwargs):
        write(*args, **kwargs)
        assert target.read_bytes() == b"original"
        monkeypatch.chdir(other)

    monkeypatch.setattr(writer, attribute, write_then_chdir)
    assert save() == path
    assert Path.cwd() == other
    assert target.read_bytes() != b"original"
    assert list(target.parent.iterdir()) == [target]
    assert not list(other.iterdir())


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_failed_checkpoint_preserves_original(checkpoint, monkeypatch, failure):
    save, target, writer, attribute = checkpoint
    target.parent.mkdir(parents=True)
    target.write_bytes(b"original")
    error = OSError(f"{failure} failed")

    def fail_write(state, filename, **kwargs):
        Path(filename).write_bytes(b"partial")
        raise error

    def fail_replace(src, dst):
        assert Path(dst) == target.absolute()
        assert Path(src).parent == Path(dst).parent
        assert Path(src).suffix == ".tmp"
        assert Path(src).stat().st_size > 0
        raise error

    if failure == "write":
        monkeypatch.setattr(writer, attribute, fail_write)
    else:
        monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError) as exc:
        save()
    assert exc.value is error
    assert target.read_bytes() == b"original"
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_pt_cleanup_failure_preserves_interrupt(tmp_path, monkeypatch, failure):
    target = tmp_path / "conv.pt"
    target.write_bytes(b"original")
    interrupt = KeyboardInterrupt(f"{failure} interrupted")

    def interrupt_save(*args):
        raise interrupt

    def fail_cleanup(path, **kwargs):
        raise PermissionError("cleanup denied")

    with monkeypatch.context() as patch:
        if failure == "write":
            patch.setattr(torch, "save", interrupt_save)
        else:
            patch.setattr(os, "replace", interrupt_save)
        patch.setattr(Path, "unlink", fail_cleanup)
        with pytest.raises(KeyboardInterrupt) as exc:
            save_prequant_checkpoint(target, {}, group_size=4)

    (temporary,) = tmp_path.glob(".conv.pt.*.tmp")
    temporary.unlink()
    assert exc.value is interrupt
    assert any("cleanup denied" in note for note in interrupt.__notes__)
    assert target.read_bytes() == b"original"


@pytest.fixture
def image_infos(tmp_path):
    infos = []
    for index, name in enumerate(("first.png", "second.png")):
        info = ImageInfo(name, 1, "", False, str(tmp_path / name))
        info.image = Image.new("RGB", (8, 8))
        info.image.putpixel((index, 0), (255, 255, 255))
        info.bucket_reso = info.resized_size = info.image.size
        infos.append(info)
    return infos


@pytest.mark.parametrize("flipped_nan", [False, True])
def test_cache_batch_latents_reports_second_image(image_infos, flipped_nan):
    calls = 0

    def encode(images):
        nonlocal calls
        latents = images.clone()
        if calls == int(flipped_nan):
            latents[1, 0, 0, 0] = torch.nan
        calls += 1
        return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda: latents))

    vae = SimpleNamespace(device="cpu", dtype=torch.float32, encode=encode)
    with pytest.raises(RuntimeError) as exc:
        cache_batch_latents(
            vae, False, image_infos, flip_aug=flipped_nan, use_alpha_mask=False, random_crop=False
        )
    assert str(exc.value) == f"NaN detected in latents: {image_infos[1].absolute_path}"
    assert torch.isfinite(image_infos[0].latents).all()
    assert image_infos[1].latents is None
    assert image_infos[1].latents_flipped is None


@pytest.mark.parametrize("flip_aug", [False, True])
def test_cache_batch_latents_finite_samples(image_infos, flip_aug):
    def encode(images):
        return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda: images))

    vae = SimpleNamespace(device="cpu", dtype=torch.float32, encode=encode)
    cache_batch_latents(
        vae, False, image_infos, flip_aug=flip_aug, use_alpha_mask=False, random_crop=False
    )
    for index, info in enumerate(image_infos):
        expected = torch.full((3, 8, 8), -1.0)
        expected[:, 0, index] = 1.0
        torch.testing.assert_close(info.latents, expected)
        if flip_aug:
            torch.testing.assert_close(info.latents_flipped, expected.flip(-1))
        else:
            assert info.latents_flipped is None
