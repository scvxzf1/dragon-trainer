"""CPU-only contracts for the opt-in QTIP-4b + Block INT8 LoRA methods."""

import tomllib
from pathlib import Path

import pytest

from library.models.moss_image.defaults import infer_moss_compute_profile
from library.quantization.training import qtip_training_errors, resolve_qtip_jetfire_options
from library.training.compat_matrix import check_training_compat
from tests.test_qtip_jetfire_cli_compat import _config as _fake_qtip_config

METHODS = Path(__file__).resolve().parents[1] / "configs" / "methods"
LORA = {
    "krea2_raw": "krea2_lora",
    "z_image": "z_image_lora",
    "qwen_image_2_1": "qwen_image_2_1_lora",
}
PRESETS = {
    "moss_image": "moss_image_qtip4b_jetfire",
    **{family: f"{method}_qtip4b_jetfire" for family, method in LORA.items()},
}


def _load(method: str) -> dict:
    with (METHODS / f"{method}.toml").open("rb") as stream:
        return tomllib.load(stream)


def _with_checkpoint(tmp_path: Path, family: str, checkpoint_family: str) -> dict:
    # Only substitute the file path. The fixture's training flags differ from the presets.
    weights = _fake_qtip_config(tmp_path, family=checkpoint_family, bits=4)
    cfg = _load(PRESETS[family])
    cfg["pretrained_model_name_or_path"] = weights["pretrained_model_name_or_path"]
    return cfg


@pytest.mark.parametrize("family", PRESETS)
def test_qtip4b_jetfire_options(family):
    cfg = _load(PRESETS[family])
    assert cfg["model_family"] == family
    assert cfg["pretrained_model_name_or_path"].endswith(".safetensors")
    assert cfg["base_compute"] == cfg["mixed_precision"] == "bf16"
    assert cfg["torch_compile"] is False
    assert cfg["qtip_jetfire"] is True
    assert cfg["qtip_jetfire_scale"] == "e8m0"
    assert cfg["qtip_jetfire_backward_scale"] == "fp32"
    assert cfg["qtip_jetfire_stochastic_rounding"] is True
    assert cfg["qtip_jetfire_shared_qkv"] is True
    if family == "moss_image":
        assert cfg["selective_checkpoint"] == "retain_attention"
        assert cfg["gradient_checkpointing"] is False
        assert cfg["qtip_jetfire_cache_mib"] == 512
    else:
        assert cfg["selective_checkpoint"] == "off"
        assert cfg["gradient_checkpointing"] is True
        assert cfg["qtip_jetfire_cache_mib"] == 0
    if family == "qwen_image_2_1":
        assert cfg["qwen_fused_projections"] == "off"
        assert cfg.get("qwen_segmented_training", False) is False
        assert cfg["qwen_nf4_compile_experiment"] is False
    assert resolve_qtip_jetfire_options(cfg) == {
        "enabled": True,
        "scale_format": "e8m0",
        "backward_scale_format": "fp32",
        "stochastic_rounding": True,
        "shared_qkv": True,
        "cache_mib": 512 if family == "moss_image" else 0,
    }


@pytest.mark.parametrize("family", LORA)
def test_preserves_family_lora_settings(family):
    default = _load(LORA[family])
    cfg = _load(PRESETS[family])
    assert cfg["pretrained_model_name_or_path"] != default["pretrained_model_name_or_path"]
    assert cfg["output_name"] == PRESETS[family]
    overrides = {
        "pretrained_model_name_or_path", "output_name", "mixed_precision", "base_compute",
        "torch_compile", "qtip_jetfire", "qtip_jetfire_scale", "qtip_jetfire_backward_scale",
        "qtip_jetfire_stochastic_rounding", "qtip_jetfire_shared_qkv", "qtip_jetfire_cache_mib",
    }
    if family == "qwen_image_2_1":
        overrides.update({"qwen_fused_projections", "qwen_nf4_compile_experiment"})
    assert cfg == default | {key: cfg[key] for key in overrides}


@pytest.mark.parametrize("family", PRESETS)
def test_matching_qtip_checkpoint_training_contract(tmp_path, family):
    cfg = _with_checkpoint(tmp_path, family, family)
    assert qtip_training_errors(family, cfg) == []
    if family == "moss_image":
        # Test the profile selector separately from its explicit training settings.
        profile = cfg.pop("moss_compute_profile")
        assert profile == infer_moss_compute_profile(cfg) == "qtip_4b_jetfire"
    result = check_training_compat(cfg, unverified_policy="strict")
    assert result.ok, result.errors


def test_moss_named_qtip_profile_preflight(tmp_path):
    cfg = _with_checkpoint(tmp_path, "moss_image", "moss_image")
    result = check_training_compat(cfg, unverified_policy="strict")
    assert result.ok, result.errors


@pytest.mark.parametrize("family", LORA)
def test_moss_checkpoint_rejected_by_other_presets(tmp_path, family):
    cfg = _with_checkpoint(tmp_path, family, "moss_image")
    result = check_training_compat(cfg, unverified_policy="strict")
    assert [(e.code, e.key) for e in result.errors] == [
        ("qtip_family_mismatch", "pretrained_model_name_or_path")
    ]


def test_default_lora_methods_do_not_opt_in():
    for path in METHODS.glob("*_lora.toml"):
        assert _load(path.stem).get("qtip_jetfire", False) is False, path.name
