"""CPU-only CLI and preflight coverage for the opt-in QTIP Jetfire path."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from library.config.io import _render_merged_toml
from library.models.moss_image.defaults import apply_moss_default_compute, explicit_cli_dests
from library.quantization import QtipConfig
from library.quantization.qtip_format import QTIP_AQLORA_POLICY, QTIP_MANIFEST_KEY, inspect_qtip_checkpoint
from library.quantization.training import (
    qtip_training_errors,
    resolve_qtip_jetfire_options,
    validate_qtip_training,
)
from library.training.cli_args import setup_parser
from library.training.compat_matrix import check_training_compat


RUNTIME_FAMILIES = ("krea2_raw", "z_image", "qwen_image_2_1", "moss_image")


@pytest.fixture(scope="module")
def parser():
    return setup_parser()


def test_cli_preserves_defaults_and_print_config(parser):
    args = parser.parse_args([])
    assert args.base_compute == "bf16"
    assert args.jetfire_mode == "bidirectional_int8"
    assert args.jetfire_scope == "main_blocks"
    assert args.jetfire_backward_scale == "fp32"
    assert args.jetfire_stochastic_rounding is args.jetfire_fused_nonlinear is False
    assert args.selective_checkpoint == "off"
    assert args.gradient_checkpointing is False
    assert args.qtip_jetfire is False
    assert resolve_qtip_jetfire_options(args) == resolve_qtip_jetfire_options({}) == {
        "enabled": False, "scale_format": "e8m0", "backward_scale_format": "fp32",
        "stochastic_rounding": False, "shared_qkv": True, "cache_mib": 0,
    }
    assert "qtip_jetfire" not in _render_merged_toml(args, parser, {})
    moss = parser.parse_args(["--model_family", "moss_image"])
    apply_moss_default_compute(moss)
    assert moss.base_compute == "w8a8_jetfire"
    assert moss.jetfire_stochastic_rounding is True
    assert moss.qtip_jetfire is False


def test_cli_overrides_and_normalization(parser):
    args = parser.parse_args([
        "--qtip_jetfire", "--qtip_jetfire_scale", "e8m0_k128",
        "--qtip_jetfire_backward_scale", "e8m0", "--qtip_jetfire_cache_mib", "256",
        "--qtip_jetfire_stochastic_rounding", "--no-qtip_jetfire_shared_qkv",
        "--selective_checkpoint", "retain_attention",
    ])
    assert args.selective_checkpoint == "retain_attention"
    assert args.jetfire_stochastic_rounding is False
    assert resolve_qtip_jetfire_options(args) == resolve_qtip_jetfire_options({
        "qtip_jetfire": "true", "qtip_jetfire_scale": " E8M0_K128 ",
        "qtip_jetfire_backward_scale": "E8M0", "qtip_jetfire_cache_mib": "256",
        "qtip_jetfire_stochastic_rounding": "on", "qtip_jetfire_shared_qkv": "false",
    }) == {
        "enabled": True, "scale_format": "e8m0_k128", "backward_scale_format": "e8m0",
        "stochastic_rounding": True, "shared_qkv": False, "cache_mib": 256,
    }
    assert "qtip_jetfire_shared_qkv = false" in _render_merged_toml(args, parser, {})
    toggled = parser.parse_args([
        "--qtip_jetfire", "--no-qtip_jetfire_stochastic_rounding", "--qtip_jetfire_shared_qkv",
    ])
    assert toggled.qtip_jetfire_stochastic_rounding is False
    assert toggled.qtip_jetfire_shared_qkv is True


@pytest.mark.parametrize("key,value", [
    ("qtip_jetfire_scale", "bad"), ("qtip_jetfire_backward_scale", "e8m0_k128"),
    ("qtip_jetfire_cache_mib", "-1"),
])
def test_cli_rejects_invalid_options(parser, key, value):
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--qtip_jetfire", "--" + key, value])
    assert exc.value.code == 2


def _config(tmp_path: Path, family="moss_image", bits=4) -> dict:
    """Write a canonical one-projection header with correctly sized packed tensors."""
    path = tmp_path / "qtip.safetensors"
    module = "blocks.0.mlp.w1"
    manifest = {
        "version": 1, "family": family, "policy": QTIP_AQLORA_POLICY,
        "compute_dtype": "bfloat16", "qtip_config": asdict(QtipConfig(bits=bits)),
        "modules": [module], "source_sha256": "a" * 64,
        "source_tensors": {module + ".weight": {"shape": [64, 64], "dtype": "bfloat16"}},
        "aqlora": {
            "scope": "main-mlp", "metric": "rel_l2", "budget_mode": "param_ratio",
            "keep_bf16_ratio": 0.0, "alpha_attn": 2.0, "score_quant_format": "nf4",
            "candidate_count": 1, "kept_bf16_count": 0, "quantized_count": 1,
            "kept_bf16_modules": [],
        },
    }
    save_file({
        module + ".packed_codes": torch.zeros(64 * 64 * bits // 8, dtype=torch.uint8),
        module + ".scales": torch.ones(64, dtype=torch.float32),
    }, path, metadata={QTIP_MANIFEST_KEY: json.dumps(manifest)})
    return {
        "model_family": family, "pretrained_model_name_or_path": str(path),
        "qtip_jetfire": True, "base_compute": "bf16", "mixed_precision": "bf16",
        "gradient_checkpointing": True, "selective_checkpoint": "off",
        "network_module": "networks.lora_anima", "attn_mode": "torch",
    }


@pytest.mark.parametrize("family", RUNTIME_FAMILIES)
@pytest.mark.parametrize("bits", [3, 4])
def test_supported_runtime_families(tmp_path, family, bits):
    config = _config(tmp_path, family, bits)
    assert inspect_qtip_checkpoint(config["pretrained_model_name_or_path"], family=family)
    assert qtip_training_errors(family, config) == []
    result = check_training_compat(config, unverified_policy="strict")
    assert result.ok, result.errors
    validate_qtip_training(argparse.Namespace(_qtip_family=family), argparse.Namespace(**config))


def test_anima_and_family_mismatch_fail_closed(tmp_path):
    config = _config(tmp_path, "anima")
    assert qtip_training_errors("anima", config)
    assert "qtip_unsupported_family" in {e.code for e in check_training_compat(config).errors}
    config["model_family"] = "krea2_raw"
    assert "qtip_family_mismatch" in {e.code for e in check_training_compat(config).errors}


@pytest.mark.parametrize("kind", ["missing", "dense", "unmarked", "malformed"])
def test_requires_valid_qtip_manifest(tmp_path, kind):
    path = tmp_path / "weights.safetensors"
    if kind != "missing":
        name = "w.packed_codes" if kind == "unmarked" else "w.weight"
        metadata = {QTIP_MANIFEST_KEY: "{}"} if kind == "malformed" else None
        save_file({name: torch.zeros(1)}, path, metadata=metadata)
    config = dict(model_family="moss_image", pretrained_model_name_or_path=str(path),
                  qtip_jetfire=True, gradient_checkpointing=True)
    errors = check_training_compat(config, unverified_policy="allow").errors
    assert ("qtip_jetfire_requires_qtip_checkpoint", "qtip_jetfire") in {(e.code, e.key) for e in errors}
    if kind in {"unmarked", "malformed"}:
        assert "qtip_invalid_checkpoint" in {e.code for e in errors}
    with pytest.raises(ValueError, match="qtip_1mad_v1"):
        validate_qtip_training(object(), config)


@pytest.mark.parametrize("key,value", [
    ("qtip_jetfire_scale", "fp16"), ("qtip_jetfire_backward_scale", "e8m0_k128"),
    ("qtip_jetfire_cache_mib", -1), ("qtip_jetfire_cache_mib", 1.5),
    ("qtip_jetfire_cache_mib", True), ("qtip_jetfire_cache_mib", "bad"),
    ("qtip_jetfire_shared_qkv", "bad"), ("qtip_jetfire_stochastic_rounding", "bad"),
])
def test_invalid_options_rejected_by_resolver_and_preflight(tmp_path, key, value):
    config = _config(tmp_path) | {key: value}
    with pytest.raises(ValueError, match=key):
        resolve_qtip_jetfire_options(config)
    assert any(key in msg for msg in qtip_training_errors("moss_image", config))
    assert any(key in e.message for e in check_training_compat(config, unverified_policy="allow").errors)


@pytest.mark.parametrize("value", ["", "none", "typo", 0.0, 2])
def test_invalid_opt_in_never_silently_disables_jetfire(value):
    config = {"model_family": "moss_image", "gradient_checkpointing": True, "qtip_jetfire": value}
    with pytest.raises(ValueError, match="qtip_jetfire"):
        resolve_qtip_jetfire_options(config)
    with pytest.raises(ValueError, match="qtip_jetfire"):
        validate_qtip_training(object(), config)
    assert any("qtip_jetfire" in msg for msg in qtip_training_errors("moss_image", config))
    assert "invalid_qtip_jetfire" in {e.code for e in check_training_compat(config).errors}


@pytest.mark.parametrize("compute", ["w8a8_jetfire", "nf4"])
def test_no_double_quantization(tmp_path, compute):
    config = dict(_config(tmp_path, "krea2_raw"), base_compute=compute)
    errors = check_training_compat(config, unverified_policy="allow").errors
    assert any(e.key == "base_compute" and "--base_compute bf16 --qtip_jetfire" in e.message for e in errors)


@pytest.mark.parametrize("patch", [
    {"mixed_precision": "fp16"}, {"torch_compile": True}, {"pipeline_parallel": True},
    {"use_lokr": True}, {"network_args": ["use_loha=true"]}, {"down_init": "weight_svd"},
    {"route_per_layer": True}, {"network_args": ["num_registers=4"]}, {"use_dora": True},
    {"network_args": ["down_init=weight_svd"]}, {"cpu_offload_checkpointing": True},
    {"unsloth_offload_checkpointing": True}, {"gradient_checkpointing": False},
    {"block_swap_transfer_dtype": "int8"}, {"selective_checkpoint": "every_other"},
])
def test_contract_remains_hard_even_under_allow(tmp_path, patch):
    config = _config(tmp_path) | patch
    assert qtip_training_errors("moss_image", config)
    errors = check_training_compat(config, unverified_policy="allow").errors
    assert "qtip_training_contract" in {e.code for e in errors}


@pytest.mark.parametrize("family", RUNTIME_FAMILIES)
def test_retain_attention_only_replaces_full_checkpointing_on_moss(tmp_path, family):
    config = dict(_config(tmp_path, family), selective_checkpoint="retain_attention", gradient_checkpointing=False)
    result = check_training_compat(config)
    if family != "moss_image":
        assert "selective_checkpoint=off" in qtip_training_errors(family, config)
        assert "qtip_training_contract" in {e.code for e in result.errors}
        return
    assert qtip_training_errors(family, config) == []
    assert result.ok and not result.warnings, result
    full = dict(config, gradient_checkpointing=True)
    assert "selective_full_gradient_checkpointing" in {e.code for e in check_training_compat(full).errors}
    assert qtip_training_errors(family, full)
    for patch in ({"blocks_to_swap": 1}, {"auto_block_swap": True}, {"selective_checkpoint_blocks": "1"},
                  {"cpu_offload_checkpointing": True}, {"unsloth_offload_checkpointing": True}):
        assert qtip_training_errors(family, config | patch)
        assert not check_training_compat(config | patch).ok


def test_moss_cli_retain_attention_preflight(parser, tmp_path):
    path = _config(tmp_path, bits=3)["pretrained_model_name_or_path"]
    argv = [
        "--model_family", "moss_image", "--pretrained_model_name_or_path", path,
        "--qtip_jetfire", "--base_compute", "bf16", "--mixed_precision", "bf16",
        "--selective_checkpoint", "retain_attention", "--attn_mode", "torch",
        "--network_module", "networks.lora_anima", "--network_train_unet_only",
        "--timestep_sampling", "uniform", "--weighting_scheme", "none",
    ]
    args = parser.parse_args(argv)
    apply_moss_default_compute(args, cli_explicit_keys=explicit_cli_dests(parser, argv))
    result = check_training_compat(args, unverified_policy="strict")
    assert result.ok and not result.warnings, result


def test_disabled_qtip_jetfire_preserves_legacy_contract(tmp_path):
    config = _config(tmp_path)
    del config["qtip_jetfire"]
    disabled = dict(config, qtip_jetfire=False, qtip_jetfire_scale="unused", qtip_jetfire_cache_mib=-1)
    assert qtip_training_errors("moss_image", disabled) == []
    assert check_training_compat(disabled).ok
    for patch in ({"selective_checkpoint": "retain_attention", "gradient_checkpointing": False},
                  {"base_compute": "w8a8_jetfire"}, {"torch_compile": True}):
        errors = qtip_training_errors("moss_image", config | patch)
        assert errors and errors == qtip_training_errors("moss_image", disabled | patch)
        assert check_training_compat(config | patch) == check_training_compat(disabled | patch)
