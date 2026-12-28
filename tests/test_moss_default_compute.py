"""Contract tests for MOSS-Image Arm C defaults and 3-arm quick-switch profile."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from library.config.io import load_method_preset, read_config_from_file
from library.models.moss_image.defaults import (
    MOSS_COMPUTE_PROFILES,
    MOSS_RECOMMENDED_COMPUTE_DEFAULTS,
    infer_moss_compute_profile,
    resolve_moss_family_defaults,
)
from library.training.cli_args import setup_parser
from library.training.compat_matrix import check_training_compat
from web.services.config import schema_gate
from web.services.config.compat_messages_zh import STATIC_COMPAT_MESSAGES_ZH

METHODS_DIR = Path(__file__).resolve().parents[1] / "configs" / "methods"
MOSS_METHOD_FILES = (
    "moss_image_lora.toml",
    "moss_image_lora_t512.toml",
    "moss_image_lora_t768.toml",
    "moss_image_lora_tecap1024.toml",
    "moss_image_heal_lora.toml",
)


def _parse(argv: list[str]):
    parser = setup_parser()
    return read_config_from_file(parser.parse_args(argv), parser, argv=argv)


@pytest.mark.parametrize("filename", MOSS_METHOD_FILES)
def test_moss_method_tomls_declare_arm_c_defaults(filename: str):
    data = tomllib.loads((METHODS_DIR / filename).read_text(encoding="utf-8"))
    assert data["moss_compute_profile"] == "jetfire_fused_sr"
    for key, expected in MOSS_RECOMMENDED_COMPUTE_DEFAULTS.items():
        assert data[key] == expected, (filename, key, data.get(key))


@pytest.mark.parametrize("profile", ["jetfire_fused_sr", "jetfire_pure", "bf16"])
def test_cli_profile_switches_all_three_arms_over_method_toml(profile: str):
    args = _parse(["--method", "moss_image_lora", "--moss_compute_profile", profile])
    assert args.moss_compute_profile == profile
    for key, expected in MOSS_COMPUTE_PROFILES[profile].items():
        assert getattr(args, key) == expected, (profile, key, getattr(args, key))


def test_cli_individual_flag_overrides_profile():
    args = _parse([
        "--method", "moss_image_lora",
        "--moss_compute_profile", "jetfire_pure",
        "--moss_triton_fusion", "situ",
    ])
    assert args.base_compute == "w8a8_jetfire"
    assert args.jetfire_stochastic_rounding is False
    assert args.jetfire_fused_nonlinear is False
    assert args.moss_triton_fusion == "situ"


def test_bare_moss_cli_applies_arm_c_and_respects_overrides():
    args = _parse(["--model_family", "moss_image"])
    assert args.moss_compute_profile == "jetfire_fused_sr"
    for key, expected in MOSS_RECOMMENDED_COMPUTE_DEFAULTS.items():
        assert getattr(args, key) == expected

    explicit_bf16 = _parse(["--model_family", "moss_image", "--base_compute", "bf16"])
    assert explicit_bf16.base_compute == "bf16"
    assert explicit_bf16.jetfire_stochastic_rounding is False
    assert explicit_bf16.jetfire_fused_nonlinear is False
    assert explicit_bf16.moss_triton_fusion == "all"
    assert explicit_bf16.moss_compute_profile == "custom"

    explicit_off = _parse([
        "--model_family", "moss_image",
        "--no-jetfire_stochastic_rounding",
        "--no-jetfire_fused_nonlinear",
        "--moss_triton_fusion", "off",
    ])
    assert explicit_off.base_compute == "w8a8_jetfire"
    assert explicit_off.moss_compute_profile == "jetfire_pure"


def test_moss_pipeline_parallel_and_other_families_untouched():
    pp_args = _parse(["--model_family", "moss_image", "--pipeline_parallel"])
    assert pp_args.base_compute == "bf16"
    assert pp_args.moss_triton_fusion == "off"

    anima_args = _parse(["--model_family", "anima"])
    assert anima_args.base_compute == "bf16"
    assert anima_args.moss_compute_profile == "custom"
    assert anima_args.moss_triton_fusion == "off"


def test_config_file_without_compute_keys_gets_arm_c(tmp_path: Path):
    cfg = tmp_path / "custom_moss.toml"
    cfg.write_text('model_family = "moss_image"\n', encoding="utf-8")
    args = _parse(["--config_file", str(cfg)])
    assert args.moss_compute_profile == "jetfire_fused_sr"
    for key, expected in MOSS_RECOMMENDED_COMPUTE_DEFAULTS.items():
        assert getattr(args, key) == expected

    cfg_b = tmp_path / "custom_moss_b.toml"
    cfg_b.write_text('model_family = "moss_image"\nmoss_compute_profile = "jetfire_pure"\n', encoding="utf-8")
    args_b = _parse(["--config_file", str(cfg_b)])
    assert args_b.moss_compute_profile == "jetfire_pure"
    for key, expected in MOSS_COMPUTE_PROFILES["jetfire_pure"].items():
        assert getattr(args_b, key) == expected

    cfg_fp8 = tmp_path / "custom_moss_fp8.toml"
    cfg_fp8.write_text('model_family = "moss_image"\nbase_compute = "w8a8_fp8"\n', encoding="utf-8")
    fp8_args = _parse(["--config_file", str(cfg_fp8)])
    assert fp8_args.base_compute == "w8a8_fp8"
    assert fp8_args.moss_triton_fusion == "off"
    assert fp8_args.moss_compute_profile == "custom"


def test_compat_matrix_and_schema_gate_for_moss_compute_profile():
    bad_fam = check_training_compat({"model_family": "anima", "moss_compute_profile": "bf16"})
    assert "moss_compute_profile_family" in {i.code for i in bad_fam.errors}

    bad_val = check_training_compat({"model_family": "moss_image", "moss_compute_profile": "bogus"})
    assert "invalid_moss_compute_profile" in {i.code for i in bad_val.errors}

    assert "invalid_moss_compute_profile" in STATIC_COMPAT_MESSAGES_ZH
    assert "moss_compute_profile_family" in STATIC_COMPAT_MESSAGES_ZH

    norm, errs, _ = schema_gate.normalize_patch_values({"moss_compute_profile": "BF16"})
    assert not errs and norm["moss_compute_profile"] == "bf16"
    _, bad_errs, _ = schema_gate.normalize_patch_values({"moss_compute_profile": "bad_arm"})
    assert bad_errs


def test_load_method_preset_and_helpers():
    merged = load_method_preset("moss_image_lora", preset="default")
    assert merged["moss_compute_profile"] == "jetfire_fused_sr"
    for key, expected in MOSS_RECOMMENDED_COMPUTE_DEFAULTS.items():
        assert merged[key] == expected
    assert infer_moss_compute_profile(MOSS_COMPUTE_PROFILES["jetfire_pure"]) == "jetfire_pure"
    assert infer_moss_compute_profile(MOSS_COMPUTE_PROFILES["bf16"]) == "bf16"
    assert resolve_moss_family_defaults({"model_family": "moss_image", "pipeline_parallel": True}) == {}
