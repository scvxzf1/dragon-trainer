"""Regression tests for the R33 generation helper split."""

from types import SimpleNamespace

import pytest
import torch

import library.inference as inference_package
from library.inference import generation, generation_adapters


def test_generation_reexports_moved_helpers_and_logger():
    moved_names = (
        "GenerationSettings",
        "get_generation_settings",
        "resolve_seed",
        "compute_tile_positions",
        "create_tile_blend_weight",
        "_setup_ip_adapter",
        "_setup_easycontrol",
    )
    for name in moved_names:
        assert getattr(generation, name) is getattr(generation_adapters, name)

    for name in moved_names[:5]:
        assert getattr(inference_package, name) is getattr(generation, name)
    assert not hasattr(inference_package, "_setup_ip_adapter")
    assert not hasattr(inference_package, "_setup_easycontrol")

    assert generation.logger is generation_adapters.logger
    assert generation.logger.name == "library.inference.generation"


def test_moved_settings_and_tiling_helpers_keep_behavior(monkeypatch):
    log_calls = []
    monkeypatch.setattr(
        generation.logger,
        "info",
        lambda *args: log_calls.append(args),
    )
    monkeypatch.setattr(
        generation_adapters,
        "resolve_runtime_dtype",
        lambda _args: torch.float32,
    )
    args = SimpleNamespace(device="cpu", runtime_dtype="fp32", seed=17)

    settings = generation.get_generation_settings(args)

    assert isinstance(settings, generation.GenerationSettings)
    assert settings.device == torch.device("cpu")
    assert settings.runtime_dtype is torch.float32
    assert log_calls and log_calls[0][0].startswith("Using device:")
    assert generation.resolve_seed(args) == 17
    assert generation.compute_tile_positions(6, 6, 4, 2) == [
        (0, 0),
        (0, 2),
        (2, 0),
        (2, 2),
    ]

    weight = generation.create_tile_blend_weight(
        4,
        4,
        2,
        0,
        0,
        6,
        6,
        torch.device("cpu"),
        torch.float32,
    )
    assert weight.shape == (1, 1, 1, 4, 4)
    assert weight[..., 0, 0].item() == 1.0
    assert weight[..., 0, -1].item() == 0.0
    assert weight[..., -1, 0].item() == 0.0


def test_generation_dependency_monkeypatches_still_intercept(monkeypatch):
    log_calls = []
    fake_logger = SimpleNamespace(info=lambda *args: log_calls.append(args))
    monkeypatch.setattr(generation, "logger", fake_logger)
    monkeypatch.setattr(
        generation,
        "resolve_runtime_dtype",
        lambda _args: torch.float64,
    )

    settings = generation.get_generation_settings(
        SimpleNamespace(device="cpu", runtime_dtype="bf16")
    )

    assert settings.runtime_dtype is torch.float64
    assert log_calls and log_calls[0][0].startswith("Using device:")


def test_adapter_setup_guards_keep_original_errors_and_noop(monkeypatch):
    with pytest.raises(ValueError, match="passed together"):
        generation._setup_ip_adapter(
            SimpleNamespace(ip_adapter_weight="weights", ip_image=None),
            object(),
            torch.device("cpu"),
        )

    assert generation._setup_ip_adapter(
        SimpleNamespace(ip_adapter_weight=None, ip_image=None),
        object(),
        torch.device("cpu"),
    ) is None
    assert generation._setup_easycontrol(
        SimpleNamespace(easycontrol_weight=None, easycontrol_image=None),
        object(),
        torch.device("cpu"),
        None,
    ) is None


def test_generate_keeps_adapter_monkeypatch_interception(monkeypatch):
    calls = []

    class FakeAnima:
        def reset_mod_guidance(self):
            calls.append("reset_mod_guidance")

    anima = FakeAnima()
    args = SimpleNamespace(seed=9, pooled_text_proj=None, mod_w=0.0)
    settings = SimpleNamespace(device=torch.device("cpu"), runtime_dtype=torch.float32)

    monkeypatch.setattr(
        generation,
        "_setup_ip_adapter",
        lambda _args, _anima, _device: calls.append("ip"),
    )
    monkeypatch.setattr(
        generation,
        "_setup_easycontrol",
        lambda _args, _anima, _device, _shared: calls.append("easycontrol"),
    )
    monkeypatch.setattr(
        generation,
        "generate_body",
        lambda _args, _anima, _context, _context_null, _device, seed: (
            calls.append(seed) or "latent"
        ),
    )

    result = generation.generate(
        args,
        settings,
        shared_models={"model": anima},
        precomputed_text_data={"context": "context", "context_null": "null"},
    )

    assert result == "latent"
    assert calls == ["reset_mod_guidance", "ip", "easycontrol", 9]
