"""Regression coverage for fail loud training and preprocessing boundaries."""

from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from library.preprocess.latents import cache_latents
from library.training.adaptive_runtime.precision import resolve_adaptive_precision
from library.training.moss_compat import check_moss_training_contract
from library.training.precision_policy import resolve_vae_dtype
from library.training.vram_planner import detect_local_gpu_budget
from scripts import plan_vram
from scripts.tasks import _common, preprocess


class _MossIssues:
    def __init__(self):
        self.errors = []
        self.warnings = []

    def error(self, code, key, message):
        self.errors.append((code, key, message))

    def warning(self, code, key, message):
        self.warnings.append((code, key, message))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1.5, -1, 2])
def test_moss_step_expert_k_rejects_invalid_explicit_values(value):
    out = _MossIssues()
    check_moss_training_contract(out, {"step_expert_K": value})
    assert any(key == "step_expert_K" for _, key, _ in out.errors)


@pytest.mark.parametrize("value", [None, "", 0, 1, "1"])
def test_moss_step_expert_k_keeps_disabled_and_single_expert_sentinels(value):
    out = _MossIssues()
    check_moss_training_contract(out, {"step_expert_K": value})
    assert not any(key == "step_expert_K" for _, key, _ in out.errors)


def test_vae_capability_probe_failure_returns_float32(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    args = SimpleNamespace(mixed_precision="fp16", no_half_vae=False, half_vae=False)

    def fail():
        raise RuntimeError("probe broken")

    assert resolve_vae_dtype(args, torch.float16, get_capability=fail) is torch.float32


def test_adaptive_capability_probe_failure_is_runtime_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    args = SimpleNamespace(adaptive_precision="auto", model_family="anima", mixed_precision="bf16")

    with pytest.raises(RuntimeError, match="compute capability"):
        resolve_adaptive_precision(args, get_capability=lambda: (_ for _ in ()).throw(ValueError("broken")))


def test_runtime_config_parse_failure_is_not_silently_ignored(tmp_path, monkeypatch):
    config = tmp_path / "runtime.toml"
    config.write_text("this is not = valid toml", encoding="utf-8")
    monkeypatch.setenv("ANIMA_RUNTIME_CONFIG", str(config))
    monkeypatch.setattr(_common, "_PATH_OVERRIDES_CACHE", None)
    monkeypatch.setattr(_common, "_PATH_OVERRIDES_CACHE_KEY", None)

    with pytest.raises(RuntimeError, match="ANIMA_RUNTIME_CONFIG"):
        _common._path_overrides()


def test_explicit_dataset_config_invalid_shapes_raise(tmp_path, monkeypatch):
    monkeypatch.setattr(preprocess, "ROOT", tmp_path)
    for index, contents in enumerate(("", "datasets = {}", "[[datasets]]\nname = 'empty'")):
        config = tmp_path / f"dataset-{index}.toml"
        config.write_text(contents, encoding="utf-8")
        with pytest.raises((TypeError, ValueError), match="dataset_config"):
            preprocess._dataset_rows(config.name)


def test_latent_cache_raises_with_corrupt_image_path(tmp_path):
    Image.new("RGB", (16, 16)).save(tmp_path / "ok.png")
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    vae = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)
    vae.encode_pixels_to_latents = lambda images: images[:, :, ::8, ::8]

    with pytest.raises(RuntimeError, match="broken.png"):
        cache_latents(tmp_path, vae, batch_size=1)


def test_latent_cache_can_explicitly_skip_corrupt_image(tmp_path):
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    vae = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)
    vae.encode_pixels_to_latents = lambda images: images[:, :, ::8, ::8]

    stats = cache_latents(tmp_path, vae, batch_size=1, skip_corrupt=True)
    assert stats.written == 0 and stats.skipped == 1


def test_vram_probe_propagates_unexpected_capability_failure(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: (_ for _ in ()).throw(OSError("driver")))

    with pytest.raises(RuntimeError, match="probe CUDA device"):
        detect_local_gpu_budget()


def test_plan_vram_requires_sm_when_detection_is_unavailable(monkeypatch):
    monkeypatch.setattr(plan_vram, "detect_local_gpu_budget", lambda: None)

    with pytest.raises(SystemExit) as exc_info:
        plan_vram.main(["--vram_gb", "20"])
    assert exc_info.value.code == 2
