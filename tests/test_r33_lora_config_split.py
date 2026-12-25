"""Focused coverage for the R33 LoRA config parser split."""

from __future__ import annotations

import importlib
import logging

import pytest

from networks.lora_anima import config, config_parsers


_PARSER_HELPERS = (
    "_as_bool",
    "_as_moe_style",
    "_as_router_source",
    "_validate_three_axis_routing",
    "_as_str_list",
    "_as_float_list",
    "_validate_sigma_bucket_boundaries",
    "_parse_kv_pairs",
)


@pytest.mark.parametrize("name", _PARSER_HELPERS)
def test_config_reexports_parser_helpers(name: str) -> None:
    assert getattr(config, name) is getattr(config_parsers, name)


def test_dynamic_config_import_keeps_helper_reexports() -> None:
    imported = importlib.import_module("networks.lora_anima.config")
    for name in _PARSER_HELPERS:
        assert getattr(imported, name) is getattr(config_parsers, name)


def test_config_namespace_remains_a_monkeypatch_target(monkeypatch) -> None:
    calls: list[object] = []
    original = config._as_bool

    def spy(value, *, default=False):
        calls.append(value)
        return original(value, default=default)

    monkeypatch.setattr(config, "_as_bool", spy)
    cfg = config.LoRANetworkCfg.from_kwargs(
        {"train_llm_adapter": "true"},
        network_dim=4,
        network_alpha=4.0,
        neuron_dropout=None,
        module_class=object,
    )

    assert cfg.train_llm_adapter is True
    assert calls[0] == "true"


def test_moved_kv_parser_keeps_legacy_logger_name(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger=config.logger.name):
        parsed = config._parse_kv_pairs("broken, rate=nope", is_int=False)

    assert parsed == {}
    assert config.logger.name == "networks.lora_anima.config"
    assert {record.name for record in caplog.records} == {config.logger.name}


@pytest.mark.parametrize("family", ["", "   ", "unknown"])
def test_from_kwargs_rejects_explicit_family_without_anima_fallback(family: str) -> None:
    with pytest.raises(ValueError, match="model_family"):
        config.LoRANetworkCfg.from_kwargs(
            {"model_family": family},
            network_dim=4,
            network_alpha=4.0,
            neuron_dropout=None,
            module_class=object,
        )


def test_parser_scalar_and_list_defaults_match_contract() -> None:
    assert config._as_bool(None) is False
    assert config._as_bool(None, default=True) is True
    assert config._as_bool("TRUE") is True
    assert config._as_bool("anything-else") is False
    assert config._as_moe_style(None) is False
    assert config._as_moe_style("shared_A") == "shared_A"
    assert config._as_router_source("") == "none"
    assert config._as_str_list("['q_proj', 'k_proj']") == ["q_proj", "k_proj"]
    assert config._as_str_list("q_proj") == ["q_proj"]
    assert config._as_float_list("[0, 0.5, 1]") == [0.0, 0.5, 1.0]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {
                "use_moe_style": False,
                "route_per_layer": True,
                "router_source": "none",
            },
            "Routing config requires use_moe_style != False",
        ),
        (
            {
                "use_moe_style": "shared_A",
                "route_per_layer": False,
                "router_source": "input",
            },
            "router_source='input' requires route_per_layer=True",
        ),
        (
            {
                "use_moe_style": "shared_A",
                "route_per_layer": True,
                "router_source": "crossattn_emb",
            },
            "router_source='crossattn_emb' requires route_per_layer=False",
        ),
    ],
)
def test_three_axis_validation_preserves_error_semantics(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        config._validate_three_axis_routing(**kwargs)


@pytest.mark.parametrize(
    ("boundaries", "message"),
    [
        ([0.0, 1.0], r"length num_sigma_buckets \+ 1 = 4"),
        ([0.1, 0.5, 0.75, 1.0], r"\[0\] must be 0.0"),
        ([0.0, 0.5, 0.75, 0.9], r"\[-1\] must be 1.0"),
        ([0.0, 0.5, 0.5, 1.0], "strictly increasing"),
    ],
)
def test_sigma_boundary_validation_preserves_error_semantics(
    boundaries: list[float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        config._validate_sigma_bucket_boundaries(boundaries, 3)


def test_kv_pair_parser_keeps_casting_and_ignores_malformed_pairs() -> None:
    assert config._parse_kv_pairs("block=4, rate=0.25", is_int=True) == {"block": 4}
    assert config._parse_kv_pairs("rate=0.25", is_int=False) == {"rate": 0.25}
