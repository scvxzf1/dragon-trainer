"""Contract tests for registry-driven EnergyEq topology capabilities."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from library.models.family_registry import MODEL_FAMILY_REGISTRY, known_model_families
from networks.lora_anima.energy_eq import EnergyEq
from networks.lora_modules import LoRAModule


def test_all_registered_families_publish_energy_eq_capability() -> None:
    for name in known_model_families():
        topo = MODEL_FAMILY_REGISTRY[name].topology
        assert topo.supports_energy_eq is True
        if name == "anima":
            assert topo.has_vendored_channel_stats is True
            assert topo.energy_eq_requires_target_containers is False
        else:
            assert topo.has_vendored_channel_stats is False
            assert topo.energy_eq_requires_target_containers is True


def test_energy_eq_fails_closed_for_unknown_or_disabled_family(monkeypatch) -> None:
    eq = EnergyEq(safe_channel_scaling=True)
    with pytest.raises(ValueError, match="plain DiT LoRA"):
        eq.validate_options({}, "unknown_family", LoRAModule)

    disabled = replace(
        MODEL_FAMILY_REGISTRY["anima"],
        topology=replace(MODEL_FAMILY_REGISTRY["anima"].topology, supports_energy_eq=False),
    )
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, "anima_no_eq", disabled)
    with pytest.raises(ValueError, match="plain DiT LoRA"):
        eq.validate_options({}, "anima_no_eq", LoRAModule)


def test_energy_eq_reads_synthetic_family_flags_from_registry(monkeypatch) -> None:
    synthetic_vendored = replace(
        MODEL_FAMILY_REGISTRY["anima"],
        name="synth_vendored",
        topology=replace(
            MODEL_FAMILY_REGISTRY["anima"].topology,
            supports_energy_eq=True,
            has_vendored_channel_stats=True,
            energy_eq_requires_target_containers=False,
        ),
    )
    synthetic_strict = replace(
        MODEL_FAMILY_REGISTRY["krea2_raw"],
        name="synth_strict",
        topology=replace(
            MODEL_FAMILY_REGISTRY["krea2_raw"].topology,
            supports_energy_eq=True,
            has_vendored_channel_stats=False,
            energy_eq_requires_target_containers=True,
        ),
    )
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, "synth_vendored", synthetic_vendored)
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, "synth_strict", synthetic_strict)

    eq = EnergyEq(safe_channel_scaling=True)
    # Vendored stats family needs neither channel_stats_path nor target containers.
    eq.validate_options({"channel_scaling_alpha": 0.5}, "synth_vendored", LoRAModule)
    eq.validate(
        SimpleNamespace(
            model_family="synth_vendored",
            module_class=LoRAModule,
            modules_dim=None,
            unet_target_replace_modules=[],
        )
    )

    # Strict family requires both.
    with pytest.raises(ValueError, match="lora_channel_stats_path"):
        eq.validate_options({"channel_scaling_alpha": 0.5}, "synth_strict", LoRAModule)
    with pytest.raises(ValueError, match="DiT target containers"):
        eq.validate(
            SimpleNamespace(
                model_family="synth_strict",
                module_class=LoRAModule,
                modules_dim=None,
                unet_target_replace_modules=[],
            )
        )
