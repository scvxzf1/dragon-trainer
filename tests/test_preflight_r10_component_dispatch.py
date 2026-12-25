"""Verify preflight dispatches component checks exhaustively and rejects blank family."""

from __future__ import annotations

import pytest

from library.models import family_registry
from web.services.config import preflight


def _run(monkeypatch: pytest.MonkeyPatch, cfg: dict) -> dict:
    monkeypatch.setattr(
        preflight, "_load_training_config_for_web_run", lambda *_a, **_kw: dict(cfg)
    )
    return preflight.preflight_training_config("default", "default")


@pytest.mark.parametrize("raw_family", ["", "   "])
def test_blank_model_family_reports_error_without_anima_fallback(
    monkeypatch: pytest.MonkeyPatch, raw_family: str
) -> None:
    result = _run(monkeypatch, {"model_family": raw_family})
    assert result["ok"] is False
    fam_errors = [item for item in result["errors"] if item.get("key") == "model_family"]
    assert fam_errors
    assert any("不能为空" in item["message"] for item in fam_errors)
    # Invalid family must not emit generic Anima component checks.
    assert not any(
        item.get("key") in {"pretrained_model_name_or_path", "qwen3", "vae"}
        for item in result["checks"]
    )


def test_missing_or_none_model_family_defaults_to_anima(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for cfg in ({}, {"model_family": None}):
        result = _run(monkeypatch, cfg)
        assert not [item for item in result["errors"] if item.get("key") == "model_family"]


def test_component_dispatch_fails_closed_for_unwired_sixth_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_specs = dict(family_registry.MODEL_FAMILY_REGISTRY)
    extra = family_registry.ModelFamilySpec(
        **{
            **original_specs["anima"].__dict__,
            "name": "sixth_family_r10",
            "display_name": "Sixth Family",
            "aliases": (),
        }
    )
    monkeypatch.setattr(
        family_registry,
        "MODEL_FAMILY_REGISTRY",
        {**original_specs, "sixth_family_r10": extra},
    )
    with pytest.raises(family_registry.ModelFamilyHandlerError):
        _run(monkeypatch, {"model_family": "anima"})
