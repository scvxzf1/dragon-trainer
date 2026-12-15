"""Both FP8 training modes have hard gates independent of unverified policy."""
import argparse
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from library.config.normalize import normalize_base_compute, requires_post_apply_packing
from library.models.family_registry import MODEL_FAMILY_REGISTRY
from library.ops import fusion_config
from library.training.cli_args import add_dit_training_arguments
from library.training.compat_matrix import check_training_compat
from library.training.extra_args import recheck_compat_after_precision_resolve
from library.training.precision_policy import resolve_mixed_precision
from tests.test_mixed_nf4_preflight_risks import header_checkpoint
from tests.test_qtip_inference import _export_tiny_qtip

MODES = ("w8a8_fp8", "w8a8_mxfp8")


@pytest.fixture(autouse=True)
def isolated_fusion(monkeypatch):
    monkeypatch.setattr(fusion_config, "_RUNTIME_FUSION_MODE", None)
    monkeypatch.delenv("DRAGON_DIT_TRITON_FUSION", raising=False)
    monkeypatch.delenv("MOSS_TRITON_FUSION", raising=False)


@pytest.mark.parametrize("mode", MODES)
def test_cli_and_normalization(mode):
    parser = argparse.ArgumentParser()
    add_dit_training_arguments(parser)
    args = parser.parse_args(["--base_compute", mode])
    assert args.base_compute == mode
    assert not {"fp8_recipe", "fp8_mode"}.intersection(vars(args))
    alias = mode.removeprefix("w8a8_")
    assert normalize_base_compute(f" {alias.upper()} ") == mode
    assert requires_post_apply_packing(alias) and requires_post_apply_packing(mode)
    assert requires_post_apply_packing("jetfire") and not requires_post_apply_packing("bf16")
    with pytest.raises(ValueError, match="w8a8_fp8.*w8a8_mxfp8"):
        normalize_base_compute("invalid")


@pytest.mark.parametrize("mode", (*MODES, "fp8", "mxfp8"))
@pytest.mark.parametrize("family", MODEL_FAMILY_REGISTRY)
@pytest.mark.parametrize("swap", [0, 2])
def test_five_family_eager_bf16(family, mode, swap):
    assert set(MODES) <= MODEL_FAMILY_REGISTRY[family].quantization.runtime_base_compute
    config = {
        "model_family": family, "base_compute": mode, "mixed_precision": "bf16", "gradient_checkpointing": True,
        "blocks_to_swap": swap, "block_swap_transfer_dtype": "bf16", "network_args": ["dora=false"],
    }
    result = check_training_compat(config, unverified_policy="strict", cuda_available=False)
    assert result.ok, result.errors


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("policy", ["strict", "warn", "allow"])
@pytest.mark.parametrize("overrides,code", [
    ({"mixed_precision": "no"}, "mixed_precision"),
    ({"mixed_precision": "fp16"}, "mixed_precision"),
    ({"full_fp16": True}, "mixed_precision"),
    ({"torch_compile": True}, "torch_compile"),
    ({"pipeline_parallel": True}, "pipeline_parallel"),
    ({"blocks_to_swap": 2, "block_swap_transfer_dtype": "fp8_e4m3"}, "block_swap_transfer_dtype"),
    ({"blocks_to_swap": 2, "block_swap_transfer_dtype": "int8"}, "block_swap_transfer_dtype"),
    ({"dit_triton_fusion": "auto"}, "dit_triton_fusion"),
    ({"dit_triton_fusion": "norm,act"}, "dit_triton_fusion"),
    ({"model_family": "moss_image", "moss_triton_fusion": "situ"}, "moss_triton_fusion"),
    ({"nf4_prequantized_path": "weights.safetensors"}, "nf4"),
    ({"nf4_dir1": True}, "nf4"),
    ({"convrot_prequant_path": "weights.safetensors"}, "convrot"),
    ({"convrot_weight_source": "prequant_checkpoint"}, "convrot"),
    ({"dora_wd": True}, "dora"),
    ({"use_dora": True}, "dora"),
    ({"network_args": ["dora=true"]}, "dora"),
    ({"network_args": ["dora_wd=1"]}, "dora"),
    ({"network_args": {"use_dora": "yes"}}, "dora"),
    ({"train_base": True}, "train_base"),
    ({"network_args": ["unfrozen=on"]}, "train_base"),
])
def test_fp8_rejections_are_never_relaxed(mode, policy, overrides, code):
    config = dict(base_compute=mode, compat_unverified_policy=policy, **overrides)
    result = check_training_compat(config, cuda_available=False)
    assert f"fp8_{code}" in {issue.code for issue in result.errors}
    assert f"fp8_{code}" not in {issue.code for issue in result.relaxed}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("variable,value,code", [
    ("DRAGON_DIT_TRITON_FUSION", "pack", "fp8_dit_triton_fusion"),
    ("DRAGON_DIT_TRITON_FUSION", "invalid", "fp8_dit_triton_fusion"),
    ("MOSS_TRITON_FUSION", "norm", "fp8_moss_triton_fusion"),
    ("MOSS_TRITON_FUSION", "invalid", "fp8_moss_triton_fusion"),
])
def test_environment_cannot_bypass_fusion_gate(monkeypatch, mode, variable, value, code):
    monkeypatch.setenv(variable, value)
    config = {"model_family": "moss_image", "base_compute": mode, "dit_triton_fusion": "off", "moss_triton_fusion": "off"}
    result = check_training_compat(config, unverified_policy="allow")
    assert [issue.code for issue in result.errors] == [code]


@pytest.mark.parametrize("mode", MODES)
def test_precision_recheck_rejects_rewrite(monkeypatch, mode):
    args = SimpleNamespace(model_family="krea2_raw", base_compute=mode, mixed_precision="bf16",
                           compat_unverified_policy="allow")
    assert check_training_compat(args).ok
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    resolve_mixed_precision(args, get_capability=lambda: (7, 0))
    assert args.mixed_precision == "fp16"
    with pytest.raises(ValueError, match="fp8_mixed_precision"):
        recheck_compat_after_precision_resolve(args)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("family", ["anima", "krea2_raw", "qwen_image_2_1", "z_image"])
def test_mixed_nf4_checkpoint_is_rejected(tmp_path, family, mode):
    path = header_checkpoint(tmp_path / "mixed.safetensors", family=family)
    config = {"model_family": family, "base_compute": mode, "pretrained_model_name_or_path": str(path)}
    result = check_training_compat(config, unverified_policy="allow")
    assert [issue.code for issue in result.errors] == [f"{family}_mixed_nf4_base_compute"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("family,metadata", [
    ("anima", {"anima.mixed_nf4.manifest": "{}"}),
    ("krea2_raw", {"krea2_nf4_format": "krea2_raw_nf4", "krea2_nf4_version": "2"}),
])
def test_family_specific_nf4_headers_are_rejected(tmp_path, family, metadata, mode):
    path = tmp_path / "legacy.safetensors"
    save_file({}, path, metadata=metadata)
    config = {"model_family": family, "base_compute": mode, "pretrained_model_name_or_path": str(path)}
    result = check_training_compat(config, unverified_policy="allow")
    assert [issue.code for issue in result.errors] == [f"{family}_mixed_nf4_base_compute"]


@pytest.mark.parametrize("mode", MODES)
def test_qtip_checkpoint_is_rejected(tmp_path, mode):
    path = _export_tiny_qtip(tmp_path)
    config = {
        "model_family": "krea2_raw", "base_compute": mode, "pretrained_model_name_or_path": str(path),
        "gradient_checkpointing": True,
    }
    result = check_training_compat(config, unverified_policy="allow")
    assert [issue.code for issue in result.errors] == ["qtip_training_contract"]
    assert "base_compute=bf16" in result.errors[0].message
