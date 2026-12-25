"""Regression coverage for the LoRA factory's checkpoint scan exports."""

import importlib
import logging
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from networks.lora_anima import factory, factory_scan
from tests.test_factory_metadata_flow import _MOE_META, _moe_state_dict, _TinyDiT


def _spy(name):
    """Record calls through the old factory name while running the real implementation."""
    return patch.object(factory, name, wraps=getattr(factory, name))


def test_factory_reexports_scan_objects():
    module = importlib.import_module("networks.lora_anima.factory")
    for name in (
        "_load_channel_scales",
        "_CheckpointKeyScan",
        "_RouterFeatureScan",
        "_scan_lora_checkpoint_keys",
        "_scan_router_feature_metadata_and_names",
    ):
        assert getattr(module, name) is getattr(factory_scan, name)


def test_checkpoint_loading_uses_factory_patch_points():
    package = importlib.import_module("networks.lora_anima")
    assert package.create_network is factory.create_network
    assert package.create_network_from_weights is factory.create_network_from_weights
    with (
        _spy("_scan_lora_checkpoint_keys") as keys,
        _spy("_scan_router_feature_metadata_and_names") as features,
        _spy("_CheckpointKeyScan") as key_result,
        _spy("_RouterFeatureScan") as feature_result,
    ):
        network, _ = package.create_network_from_weights(
            1.0,
            None,
            None,
            [],
            _TinyDiT(),
            weights_sd=_moe_state_dict(),
            metadata=dict(_MOE_META),
            for_inference=True,
        )
    keys.assert_called_once()
    features.assert_called_once()
    key_result.assert_called_once()
    feature_result.assert_called_once()
    cfg = network.cfg
    assert (cfg.use_moe_style, cfg.route_per_layer, cfg.router_source) == (
        "shared_A",
        True,
        "input",
    )


@pytest.mark.parametrize(
    ("stamp", "target", "error"),
    [
        ("krea2_raw", "anima", "cross-family"),
        ("", "anima", "checkpoint ss_model_family"),
        ("   ", None, "checkpoint ss_model_family"),
        ("unknown_family", None, "checkpoint ss_model_family"),
        ("anima", "", "target model_family"),
        ("anima", "unknown_family", "target model_family"),
    ],
)
def test_invalid_or_foreign_family_rejected_before_scanning(stamp, target, error):
    with (
        _spy("_scan_lora_checkpoint_keys") as scan,
        pytest.raises(ValueError, match=error),
    ):
        factory.create_network_from_weights(
            1.0,
            None,
            None,
            [],
            None,
            weights_sd=_moe_state_dict(),
            metadata={**_MOE_META, "ss_model_family": stamp},
            model_family=target,
        )
    scan.assert_not_called()


def test_router_scan_recovers_sigma_names_and_rejects_malformed_fei():
    weights = {"a.router.weight": torch.empty(3, 6), "b.router.weight": torch.empty(3, 2)}
    ranks = {"a": 2, "b": 2}
    scan = factory._scan_router_feature_metadata_and_names(
        weights,
        ranks,
        {"ss_router_source": "sigma"},
        has_hydra_or_ortho_hydra=True,
    )
    assert scan.sigma_feature_dim_detected == 4
    assert scan.sigma_router_names == ["a"]
    with pytest.raises(RuntimeError, match="fei_feature_dim"):
        factory._scan_router_feature_metadata_and_names(
            weights,
            ranks,
            {"ss_router_source": "fei", "ss_fei_feature_dim": "2"},
            has_hydra_or_ortho_hydra=True,
        )


def test_training_uses_factory_channel_loader_and_stats_path(tmp_path, monkeypatch):
    path = tmp_path / "stats.safetensors"
    save_file({"proj": torch.tensor([1.0, 9.0])}, path)
    monkeypatch.setattr(factory, "_CHANNEL_STATS_PATH", path)
    with _spy("_load_channel_scales") as load:
        network = factory.create_network(1.0, 2, 2, None, [], _TinyDiT(), channel_scaling_alpha=0.5)
    load.assert_called_once()
    torch.testing.assert_close(network.cfg.channel_scales_dict["proj"], torch.tensor([0.5, 1.5]))


def test_custom_calibration_uses_factory_family_guard(tmp_path, monkeypatch):
    path = tmp_path / "custom.safetensors"
    save_file({"proj": torch.ones(2)}, path, metadata={"ss_model_family": "moss_image"})
    monkeypatch.setattr(factory, "resolve_under_home", lambda name: tmp_path / name)
    options = {
        "lora_channel_stats_path": path.name,
        "lora_safe_channel_scaling": True,
        "channel_scaling_alpha": 0.5,
    }
    with _spy("require_adapter_family") as guard, pytest.raises(ValueError, match="cross-family"):
        factory._load_channel_scales(options)
    guard.assert_called_once_with({"ss_model_family": "moss_image"}, "anima", checkpoint=str(path))
    with _spy("compute_safe_channel_scales") as compute:
        scales = factory._load_channel_scales({**options, "model_family": "moss_image"})
    compute.assert_called_once()
    torch.testing.assert_close(scales["proj"], torch.ones(2))


@pytest.mark.parametrize("stamp", ["", "   ", "unknown_family"])
def test_invalid_calibration_stamp_rejected_before_scaling(tmp_path, stamp):
    path = tmp_path / "invalid.safetensors"
    save_file({"proj": torch.ones(2)}, path, metadata={"ss_model_family": stamp})
    with (
        _spy("compute_safe_channel_scales") as compute,
        pytest.raises(ValueError, match="checkpoint ss_model_family"),
    ):
        factory._load_channel_scales(
            {
                "lora_channel_stats_path": path,
                "lora_safe_channel_scaling": True,
                "channel_scaling_alpha": 0.5,
            }
        )
    compute.assert_not_called()


def test_unstamped_moss_calibration_preserves_factory_logger(tmp_path, caplog):
    path = tmp_path / "unstamped.safetensors"
    save_file({"proj": torch.ones(2)}, path)
    options = {
        "model_family": "moss_image",
        "lora_channel_stats_path": path,
        "lora_safe_channel_scaling": True,
        "channel_scaling_alpha": 0.5,
    }
    with _spy("logger") as logger, caplog.at_level(logging.INFO):
        scales = factory._load_channel_scales(options)
    torch.testing.assert_close(scales["proj"], torch.ones(2))
    logger.info.assert_called_once()
    records = [r for r in caplog.records if path.name in r.getMessage()]
    assert [r.name for r in records] == ["networks.lora_anima.factory"]


def test_imported_loader_observes_late_path_patch_and_preserves_errors(tmp_path, monkeypatch):
    load = factory._load_channel_scales
    monkeypatch.setattr("networks.lora_anima.factory._CHANNEL_STATS_PATH", tmp_path / "missing")
    assert load({"channel_scaling_alpha": 0}) is None
    with pytest.raises(ValueError, match="channel_scaling_alpha"):
        load({"channel_scaling_alpha": float("nan")})
    with pytest.raises(FileNotFoundError, match="vendored channel stats missing"):
        load({"channel_scaling_alpha": 0.5})
