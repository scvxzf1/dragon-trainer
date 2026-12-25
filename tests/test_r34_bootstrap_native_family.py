from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from library.models.family_registry import MODEL_FAMILY_REGISTRY
from library.training import bootstrap_helpers
from library.training.adaptive_runtime import native_family


FAMILIES = ("anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image")
NATIVE_FAMILIES = {"anima", "krea2_raw"}


@pytest.mark.parametrize("family", FAMILIES)
def test_native_family_dispatch_is_fail_closed_for_all_five_families(family):
    if family in NATIVE_FAMILIES:
        assert native_family.native_family(family) == family
    else:
        with pytest.raises(ValueError, match="native FP16"):
            native_family.native_family(family)


@pytest.mark.parametrize("family", ("", " ", False, 0, "unknown_family"))
def test_native_family_rejects_explicit_empty_or_falsy_or_unknown_family(family):
    with pytest.raises(ValueError, match="model_family.*got"):
        native_family.native_family(family)


def test_native_family_none_keeps_anima_default_fallback():
    assert native_family.native_family(None) == "anima"


@pytest.mark.parametrize("family", FAMILIES)
def test_bootstrap_native_path_covers_all_five_families(monkeypatch, family):
    args = SimpleNamespace(
        model_family=family,
        mixed_precision="fp16",
        adaptive_precision="native_fp16",
    )
    guards = Mock()
    monkeypatch.setattr(native_family, "execution_guards", guards)

    class DummyAnima:
        def __init__(self):
            self.enabled = False

        def enable_fp32_residual(self):
            self.enabled = True

    unet = DummyAnima()
    if family == "anima":
        assert bootstrap_helpers.maybe_enable_fp32_residual(
            args, unet, anima_cls=DummyAnima
        ) is True
        assert unet.enabled is True
        guards.assert_not_called()
    elif family == "krea2_raw":
        assert bootstrap_helpers.maybe_enable_fp32_residual(
            args, unet, anima_cls=DummyAnima
        ) is True
        guards.assert_called_once_with(unet, "krea2_raw")
    else:
        with pytest.raises(ValueError, match="native FP16"):
            bootstrap_helpers.maybe_enable_fp32_residual(
                args, object(), anima_cls=DummyAnima
            )


def test_bootstrap_native_path_dispatches_a_future_registered_native_family(monkeypatch):
    spec = replace(
        MODEL_FAMILY_REGISTRY["krea2_raw"],
        name="future_native",
        display_name="Future Native",
        aliases=frozenset({"future_native"}),
    )
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, spec.name, spec)
    guards = Mock()
    monkeypatch.setattr(native_family, "execution_guards", guards)
    args = SimpleNamespace(
        model_family="future_native",
        mixed_precision="fp16",
        adaptive_precision="native_fp16",
    )

    class DummyAnima:
        pass

    unet = DummyAnima()
    assert bootstrap_helpers.maybe_enable_fp32_residual(args, unet, anima_cls=DummyAnima) is True
    guards.assert_called_once()
    assert guards.call_args.args[1] == "future_native"


def test_bootstrap_native_guard_failure_does_not_fall_back_to_anima(monkeypatch):
    guards = Mock(side_effect=ValueError("guard contract failed"))
    monkeypatch.setattr(native_family, "execution_guards", guards)
    args = SimpleNamespace(
        model_family="krea2_raw",
        mixed_precision="fp16",
        adaptive_precision="native_fp16",
    )

    class DummyAnima:
        def __init__(self):
            self.enabled = False

        def enable_fp32_residual(self):
            self.enabled = True

    unet = DummyAnima()
    with pytest.raises(ValueError, match="guard contract failed"):
        bootstrap_helpers.maybe_enable_fp32_residual(args, unet, anima_cls=DummyAnima)
    assert unet.enabled is False
    guards.assert_called_once_with(unet, "krea2_raw")


@pytest.mark.parametrize("family", ("", "unknown_family"))
def test_bootstrap_native_path_rejects_explicit_empty_or_unknown_family(family):
    args = SimpleNamespace(
        model_family=family,
        mixed_precision="fp16",
        adaptive_precision="native_fp16",
    )
    with pytest.raises(ValueError, match="model_family.*got"):
        bootstrap_helpers.maybe_enable_fp32_residual(args, object(), anima_cls=object)
