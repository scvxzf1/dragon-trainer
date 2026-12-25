from __future__ import annotations

from types import SimpleNamespace

import pytest

from networks.lora_anima import config as lora_config, factory as lora_factory, persistence
from web.services.config import cache_audit
from web.services.training import history_config_chips


def test_history_config_chips_keeps_none_default_and_handles_blank():
    assert history_config_chips._infer_model_family({}) == "anima"
    assert history_config_chips._infer_model_family({"model_family": None}) == "anima"
    assert history_config_chips._infer_model_family({"model_family": ""}) == ""
    assert history_config_chips._infer_model_family({"model_family": "   "}) == ""


@pytest.mark.parametrize("blank", ["", "   "])
def test_cache_audit_rejects_explicit_blank_model_family(blank: str):
    with pytest.raises(ValueError):
        cache_audit.audit_dataset_row_caches(
            {"model_family": blank},
            {"image_dir": "."},
            [],
            resolve_path=lambda p: __import__("pathlib").Path(p),
        )


@pytest.mark.parametrize("blank", ["", "   "])
def test_lora_config_and_persistence_reject_explicit_blank_family(blank: str):
    with pytest.raises(ValueError):
        lora_config.LoRANetworkCfg.from_kwargs(
            {"model_family": blank},
            network_dim=4,
            network_alpha=4.0,
            neuron_dropout=None,
            module_class=object,
        )
    from dataclasses import replace

    base_cfg = lora_config.LoRANetworkCfg.from_kwargs(
        {},
        network_dim=4,
        network_alpha=4.0,
        neuron_dropout=None,
        module_class=object,
    )
    with pytest.raises(ValueError):
        persistence.stamp_lora_save_metadata(
            {},
            replace(base_cfg, model_family=blank),
            SimpleNamespace(name="lora", is_variant=False, routing_defaults={}, extra_metadata_keys=()),
        )


@pytest.mark.parametrize("blank", ["", "   "])
def test_lora_factory_rejects_explicit_blank_family(blank: str):
    with pytest.raises(ValueError):
        lora_factory.create_network(
            1.0,
            4,
            4,
            None,
            None,
            None,
            model_family=blank,
        )
