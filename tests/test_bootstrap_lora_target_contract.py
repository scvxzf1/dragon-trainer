import json
from types import SimpleNamespace

import pytest

import library.training.bootstrap as bootstrap
from library.models.family_registry import known_model_families


TARGET_KEY = "unet_target_replace_modules"


@pytest.mark.parametrize("family", known_model_families())
def test_registered_family_lora_targets(family):
    args = SimpleNamespace(model_family=family, network_args=None)
    kwargs = bootstrap.TrainingBootstrap.build_net_kwargs(args)

    if family == "anima":
        assert bootstrap._anima_lora_target_kwargs() == {}
        assert TARGET_KEY not in kwargs
    else:
        assert json.loads(kwargs[TARGET_KEY])


@pytest.mark.parametrize(
    "defaults",
    [
        {},
        None,
        [],
        {"target_replace_modules": ["WrongKey"]},
        {TARGET_KEY: None},
        {TARGET_KEY: []},
        {TARGET_KEY: ()},
        {TARGET_KEY: ""},
        {TARGET_KEY: "  "},
        {TARGET_KEY: "[]"},
        {TARGET_KEY: True},
    ],
)
def test_non_anima_factory_requires_default_dit_targets(monkeypatch, defaults):
    monkeypatch.setattr(bootstrap, "_krea2_lora_target_kwargs", lambda preset: defaults)
    args = SimpleNamespace(model_family="krea2_raw", network_args=None)

    with pytest.raises(ValueError, match=rf"krea2_raw.*{TARGET_KEY}.*Anima"):
        bootstrap.TrainingBootstrap.build_net_kwargs(args)


@pytest.mark.parametrize(
    "targets, expected",
    [
        (("CustomBlock",), '["CustomBlock"]'),
        ("CustomBlock", "CustomBlock"),
        ('["CustomBlock"]', '["CustomBlock"]'),
    ],
)
def test_valid_factory_target_formats(monkeypatch, targets, expected):
    monkeypatch.setattr(bootstrap, "_moss_lora_target_kwargs", lambda preset: {TARGET_KEY: targets})
    args = SimpleNamespace(model_family="moss_image", network_args=None)
    assert bootstrap.TrainingBootstrap.build_net_kwargs(args)[TARGET_KEY] == expected


def test_explicit_target_wins_but_cannot_mask_a_broken_factory(monkeypatch):
    override = '["CustomBlock"]'
    args = SimpleNamespace(model_family="z_image", network_args=[f"{TARGET_KEY}={override}"])
    assert bootstrap.TrainingBootstrap.build_net_kwargs(args)[TARGET_KEY] == override

    monkeypatch.setattr(bootstrap, "_z_image_lora_target_kwargs", lambda preset: {})
    with pytest.raises(ValueError, match=rf"z_image.*{TARGET_KEY}.*Anima"):
        bootstrap.TrainingBootstrap.build_net_kwargs(args)
