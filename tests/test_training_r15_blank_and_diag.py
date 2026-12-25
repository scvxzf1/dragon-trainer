from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from library.training import anima_block_freeze, compat_matrix, memory_probe
from library.training.adaptive_runtime import contract, native_family, training_config


def test_memory_probe_jsonable_propagates_oom():
    class _OomBox:
        def item(self):
            raise torch.OutOfMemoryError("oom")

    with pytest.raises(torch.OutOfMemoryError):
        memory_probe._jsonable(_OomBox())


def test_native_family_and_training_config_reject_explicit_blank():
    assert native_family._family_spec(None).name == "anima"
    assert training_config._family_spec(None).name == "anima"
    for blank in ("", "   "):
        with pytest.raises(ValueError):
            native_family._family_spec(blank)
        with pytest.raises(ValueError):
            native_family.report_guards(SimpleNamespace(), blank)
        with pytest.raises(ValueError):
            training_config._family_spec(blank)


def test_contract_preserves_explicit_blank_family(monkeypatch):
    monkeypatch.setattr(contract, "resolved_mode", lambda _args: "bf16")
    monkeypatch.setattr(contract, "precision_environment", lambda: {})
    assert contract.precision_request(SimpleNamespace())["model_family"] == "anima"
    assert contract.precision_request(SimpleNamespace(model_family=""))["model_family"] == ""
    assert contract.precision_request(SimpleNamespace(model_family="   "))["model_family"] == "   "


def test_anima_block_freeze_rejects_explicit_blank():
    with pytest.raises(ValueError, match="model_family='anima'"):
        anima_block_freeze._validate_experiment(
            SimpleNamespace(model_family="", network_module="networks.lora_anima"),
            torch.nn.Identity(),
            fused=False,
        )


def test_compat_matrix_rejects_explicit_blank_family():
    missing = compat_matrix.check_training_compat({})
    assert not any(e.code == "invalid_model_family" for e in missing.errors)
    for blank in ("", "   "):
        res = compat_matrix.check_training_compat({"model_family": blank})
        assert any(e.code == "invalid_model_family" for e in res.errors)
