"""CPU-only end-to-end wiring tests for opt-in base_compute=composable_int8."""
from __future__ import annotations

import argparse
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors import safe_open

from library.config import schema
from library.config.io import read_config_from_file
from library.config.normalize import (
    COMPOSABLE_INT8_ALIASES,
    COMPOSABLE_INT8_DEFAULTS,
    normalize_base_compute,
    requires_post_apply_packing,
    resolve_composable_int8_weight_cache_dir,
)
from library.models.family_registry import MODEL_FAMILY_REGISTRY
from library.models.moss_image.defaults import apply_moss_default_compute, resolve_moss_family_defaults
from library.quantization.composable_int8 import _cublaslt, _precompile
from library.quantization.composable_int8.training_wiring import (
    cleanup_composable_int8_precompile,
    maybe_start_composable_int8_precompile,
)
from library.training.bootstrap import TrainingBootstrap
from library.training.cli_args import add_dit_training_arguments, setup_parser
from library.training.compat_matrix import check_training_compat
from library.training.extra_args import recheck_compat_after_precision_resolve
from library.training.metadata import finalize_metadata
from library.training.model_loading import load_unet_lazily
from library.training.pp.contract import validate_no_quantization
from library.training.pp.errors import PipelineParallelError
from library.training.precision_policy import resolve_mixed_precision
from tests.test_jetfire_m23_wiring import ToyDiT
from tests.test_mixed_nf4_preflight_risks import header_checkpoint
from tests.test_qtip_inference import _export_tiny_qtip
from web.services.config.compat_messages_zh import STATIC_COMPAT_MESSAGES_ZH
from web.services.config.preflight_compat import _check_checkpointing_config


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    add_dit_training_arguments(parser)
    return parser


@pytest.mark.parametrize("alias", sorted(COMPOSABLE_INT8_ALIASES))
def test_cli_schema_toml_and_alias_normalization(tmp_path, monkeypatch, alias):
    parser = _make_parser()
    args = parser.parse_args(["--base_compute", f" {alias.upper()} "])
    assert args.base_compute == "composable_int8"
    assert normalize_base_compute(alias) == "composable_int8"
    assert requires_post_apply_packing(alias) is True
    for key, expected in COMPOSABLE_INT8_DEFAULTS.items():
        assert getattr(args, key) == expected

    full_parser = setup_parser()
    monkeypatch.setattr(schema, "CONFIG_SCHEMA", {})
    monkeypatch.setattr(schema, "ALIAS_MAP", {})
    schema.populate_schema(full_parser)
    assert "composable_int8" in schema.CONFIG_SCHEMA["base_compute"].choices
    for key in COMPOSABLE_INT8_DEFAULTS:
        assert key in schema.CONFIG_SCHEMA

    toml_path = tmp_path / "ci8.toml"
    toml_path.write_text(
        f'base_compute = "{alias}"\n'
        'composable_int8_backend = "cublaslt_int8"\n'
        'composable_int8_wt_mode = "prepacked"\n'
        'composable_int8_hadamard_group = 64\n'
        'composable_int8_group_size = 64\n'
        'composable_int8_stochastic_dy = false\n'
        'composable_int8_sr_mode = "philox"\n'
        'composable_int8_fuse_producers = false\n'
        'composable_int8_fuse_lora = false\n'
        'composable_int8_async_precompile = false\n'
        'composable_int8_weight_cache_dir = "models/ci8_cache"\n',
        encoding="utf-8",
    )
    argv = ["--config_file", str(toml_path), "--config-strict", "--no-config-snapshot"]
    loaded = read_config_from_file(full_parser.parse_args(argv), full_parser, argv=argv)
    assert loaded.base_compute == "composable_int8"
    assert loaded.composable_int8_backend == "cublaslt_int8"
    assert loaded.composable_int8_wt_mode == "prepacked"
    assert loaded.composable_int8_hadamard_group == 64
    assert loaded.composable_int8_group_size == 64
    assert loaded.composable_int8_stochastic_dy is False
    assert loaded.composable_int8_sr_mode == "philox"
    assert loaded.composable_int8_fuse_producers is False
    assert loaded.composable_int8_fuse_lora is False
    assert loaded.composable_int8_async_precompile is False
    assert loaded.composable_int8_weight_cache_dir == "models/ci8_cache"


def test_lazy_import_and_weight_cache_dir_validation():
    probe = (
        "import sys; import library.quantization, library.config.normalize, "
        "library.models.family_registry; "
        "assert 'torch' not in sys.modules and 'triton' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    assert resolve_composable_int8_weight_cache_dir("") is None
    assert resolve_composable_int8_weight_cache_dir("off") is None
    assert resolve_composable_int8_weight_cache_dir("none") is None
    with pytest.raises(ValueError, match="string"):
        resolve_composable_int8_weight_cache_dir(123)
    with pytest.raises(ValueError, match=r"\.\."):
        resolve_composable_int8_weight_cache_dir("../escape")


@pytest.mark.parametrize("family", MODEL_FAMILY_REGISTRY)
def test_five_family_compat_positive_bf16_and_sm75_fp16(family):
    assert "composable_int8" in MODEL_FAMILY_REGISTRY[family].quantization.runtime_base_compute
    base = {
        "model_family": family,
        "base_compute": "composable_int8",
        "mixed_precision": "bf16",
        "gradient_checkpointing": True,
        "blocks_to_swap": 0,
    }
    res_bf16 = check_training_compat(
        base,
        unverified_policy="strict",
        cuda_available=True,
        device_capability=(8, 6),
    )
    assert res_bf16.ok, res_bf16.errors

    fp16_cfg = {**base, "mixed_precision": "fp16", "composable_int8_backend": "auto"}
    if family in {"z_image", "qwen_image_2_1"}:
        fp16_cfg["attn_mode"] = "torch"
    res_sm75 = check_training_compat(
        fp16_cfg,
        unverified_policy="strict",
        cuda_available=True,
        device_capability=(7, 5),
    )
    if family in {"z_image", "qwen_image_2_1"}:
        assert not res_sm75.ok
    else:
        assert res_sm75.ok, res_sm75.errors


@pytest.mark.parametrize("policy", ["strict", "warn", "allow"])
@pytest.mark.parametrize("overrides,expected_code", [
    ({"blocks_to_swap": 2, "block_swap_transfer_dtype": "int8"}, "composable_int8_block_swap_int8_mutex"),
    ({"block_swap_transfer_dtype": "int8"}, "composable_int8_block_swap_int8_mutex"),
    ({"blocks_to_swap": 2, "block_swap_transfer_dtype": "fp8_e4m3"}, "composable_int8_block_swap_fp8_mutex"),
    ({"auto_block_swap": True, "block_swap_transfer_dtype": "fp8_e4m3"}, "composable_int8_block_swap_fp8_mutex"),
    (
        {
            "model_family": "qwen_image_2_1",
            "qwen_sample_swap_mode": "custom",
            "qwen_sample_blocks_to_swap": 4,
            "block_swap_transfer_dtype": "fp8_e4m3",
        },
        "composable_int8_block_swap_fp8_mutex",
    ),
    ({"torch_compile": True}, "composable_int8_torch_compile"),
    ({"pipeline_parallel": True}, "composable_int8_pipeline_parallel"),
    ({"mixed_precision": "no"}, "composable_int8_mixed_precision"),
    ({"dora_wd": True}, "composable_int8_dora"),
    ({"network_args": ["use_dora=true"]}, "composable_int8_dora"),
    ({"train_base": True}, "composable_int8_train_base"),
    ({"network_args": ["unfrozen=on"]}, "composable_int8_train_base"),
    ({"nf4_dir1": True}, "composable_int8_nf4"),
    ({"nf4_prequantized_path": "x.safetensors"}, "composable_int8_nf4"),
    ({"convrot_prequant_path": "x.safetensors"}, "composable_int8_convrot"),
    ({"composable_int8_hadamard_group": 32, "composable_int8_backend": "triton_groupwise"}, "composable_int8_hadamard_backend"),
    ({"composable_int8_hadamard_group": 32, "composable_int8_backend": "tilelang_rowwise"}, "composable_int8_hadamard_backend"),
    ({"composable_int8_backend": "cublaslt_int8", "composable_int8_wt_mode": "none"}, "composable_int8_cublaslt_wt_mode"),
    ({"composable_int8_backend": "bad_backend"}, "invalid_composable_int8_backend"),
    ({"composable_int8_wt_mode": "bad_wt"}, "invalid_composable_int8_wt_mode"),
    ({"composable_int8_hadamard_group": 16}, "invalid_composable_int8_hadamard_group"),
    ({"composable_int8_group_size": 16}, "invalid_composable_int8_group_size"),
    ({"composable_int8_sr_mode": "bad_sr"}, "invalid_composable_int8_sr_mode"),
    ({"composable_int8_stochastic_dy": "yes"}, "invalid_composable_int8_stochastic_dy"),
    ({"composable_int8_fuse_producers": 1}, "invalid_composable_int8_fuse_producers"),
    ({"composable_int8_fuse_lora": "true"}, "invalid_composable_int8_fuse_lora"),
    ({"composable_int8_async_precompile": 0}, "invalid_composable_int8_async_precompile"),
    ({"composable_int8_weight_cache_dir": "cache/../escape"}, "invalid_composable_int8_weight_cache_dir"),
])
def test_hard_rejections_never_relaxed(policy, overrides, expected_code):
    config = {"model_family": "moss_image", "base_compute": "composable_int8", "compat_unverified_policy": policy, **overrides}
    result = check_training_compat(config, cuda_available=True, device_capability=(8, 6))
    error_codes = {issue.code for issue in result.errors}
    relaxed_codes = {issue.code for issue in result.relaxed}
    assert expected_code in error_codes
    assert expected_code not in relaxed_codes
    assert expected_code in STATIC_COMPAT_MESSAGES_ZH


@pytest.mark.parametrize("cap,backend,wt_mode,expected_code", [
    ((7, 0), "auto", "scratch", "composable_int8_requires_sm75"),
    ((7, 5), "triton_rowwise", "scratch", "composable_int8_triton_gemm_requires_sm80"),
    ((7, 5), "triton_groupwise", "scratch", "composable_int8_triton_gemm_requires_sm80"),
    ((7, 5), "auto", "none", "composable_int8_cublaslt_wt_mode"),
])
def test_device_capability_and_hip_gates(monkeypatch, cap, backend, wt_mode, expected_code):
    cfg = {
        "model_family": "moss_image",
        "base_compute": "composable_int8",
        "mixed_precision": "fp16",
        "composable_int8_backend": backend,
        "composable_int8_wt_mode": wt_mode,
    }
    res = check_training_compat(cfg, unverified_policy="allow", cuda_available=True, device_capability=cap)
    assert expected_code in {issue.code for issue in res.errors}

    monkeypatch.setattr("library.runtime.device_backend.is_rocm_backend", lambda: True)
    hip = check_training_compat(
        {"model_family": "moss_image", "base_compute": "composable_int8"},
        unverified_policy="allow",
        cuda_available=True,
        device_capability=(9, 4),
    )
    assert "hip_composable_int8" in {issue.code for issue in hip.errors}
    assert "hip_composable_int8" in STATIC_COMPAT_MESSAGES_ZH


def test_prequantized_checkpoints_and_pp_contract_reject_composable_int8(tmp_path):
    for family in ("anima", "krea2_raw", "qwen_image_2_1", "z_image", "moss_image"):
        path = header_checkpoint(tmp_path / f"{family}_mixed.safetensors", family=family)
        res = check_training_compat(
            {"model_family": family, "base_compute": "composable_int8", "pretrained_model_name_or_path": str(path)},
            unverified_policy="allow",
        )
        assert f"{family}_mixed_nf4_base_compute" in {issue.code for issue in res.errors}

    qtip_path = _export_tiny_qtip(tmp_path / "tiny_qtip.safetensors", family="moss_image")
    res_qtip = check_training_compat(
        {"model_family": "moss_image", "base_compute": "composable_int8", "pretrained_model_name_or_path": str(qtip_path)},
        unverified_policy="allow",
    )
    assert "qtip_training_contract" in {issue.code for issue in res_qtip.errors}

    with pytest.raises(PipelineParallelError) as exc:
        validate_no_quantization({"base_compute": "composable_int8"})
    assert exc.value.code == "pp_quantization_unsupported"


@pytest.mark.parametrize("family,attn_mode,expect_ok", [
    ("anima", "torch", True),
    ("krea2_raw", "torch", True),
    ("moss_image", "torch", True),
    ("z_image", "flash", False),
    ("qwen_image_2_1", "flash", False),
])
def test_sm75_precision_rewrite_recheck(monkeypatch, family, attn_mode, expect_ok):
    args = SimpleNamespace(
        model_family=family,
        base_compute="composable_int8",
        mixed_precision="bf16",
        attn_mode=attn_mode,
        compat_unverified_policy="allow",
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    resolve_mixed_precision(args, get_capability=lambda: (7, 5))
    assert args.mixed_precision == "fp16"
    if expect_ok:
        recheck_compat_after_precision_resolve(args)
    else:
        with pytest.raises(ValueError, match="flash|fp16"):
            recheck_compat_after_precision_resolve(args)


def test_bootstrap_cpu_pack_cache_5steps_and_adapter_reload(tmp_path):
    cache_dir = tmp_path / "ci8_cache"

    def build_args():
        return SimpleNamespace(
            model_family="anima",
            base_compute="composable_int8",
            mixed_precision="bf16",
            network_module="networks.lora_anima",
            network_args=[r"exclude_patterns=blocks\.\d+\.mlp\.fc2"],
            network_dim=8,
            network_alpha=8,
            network_dropout=None,
            network_weights=None,
            base_weights=None,
            dim_from_weights=False,
            scale_weight_norms=False,
            network_train_text_encoder_only=False,
            gradient_checkpointing=False,
            torch_compile=False,
            composable_int8_backend="auto",
            composable_int8_wt_mode="scratch",
            composable_int8_hadamard_group=32,
            composable_int8_group_size=128,
            composable_int8_stochastic_dy=True,
            composable_int8_sr_mode="fast_hash",
            composable_int8_fuse_producers=False,
            composable_int8_fuse_lora=False,
            composable_int8_weight_cache_dir=str(cache_dir),
            composable_int8_async_precompile=False,
        )

    torch.manual_seed(2027)
    trainer = SimpleNamespace(post_process_network=lambda *_: None, is_train_text_encoder=lambda _: False)
    accelerator = SimpleNamespace(device=torch.device("cpu"), print=print)

    model1 = ToyDiT()
    args1 = build_args()
    res1 = TrainingBootstrap().create_and_apply_network(
        trainer, args1, accelerator, None, [], model1, [], torch.bfloat16,
    )
    assert model1.blocks[0].attn.weight.is_meta
    assert all(not p.requires_grad for p in model1.parameters())
    assert args1._composable_int8_metadata["ss_composable_int8_backend"] == "triton_rowwise"
    assert args1._composable_int8_metadata["ss_composable_int8_weight_cache_hit"] == "false"

    opt = torch.optim.SGD(res1.network.parameters(), lr=0.05)
    before = res1.network.unet_loras[0].lora_up.weight.detach().clone()
    for _ in range(5):
        opt.zero_grad()
        x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
        out = model1(x)
        out.float().square().mean().backward()
        opt.step()
    assert not torch.equal(before, res1.network.unet_loras[0].lora_up.weight)

    moss_args = SimpleNamespace(model_family="moss_image", base_compute="composable_int8", moss_triton_fusion="off")
    apply_moss_default_compute(moss_args, explicit_keys=frozenset({"base_compute"}))
    assert moss_args.moss_triton_fusion == "all"
    assert resolve_moss_family_defaults({"model_family": "moss_image", "base_compute": "composable_int8"})[
        "moss_triton_fusion"
    ] == "all"

    meta, _ = finalize_metadata({"ss_base_compute": args1.base_compute, **args1._composable_int8_metadata})
    ckpt = tmp_path / "ci8_adapter.safetensors"
    res1.network.save_weights(str(ckpt), torch.float32, meta)
    with safe_open(ckpt, framework="pt") as sf:
        saved_meta = sf.metadata()
        assert saved_meta["ss_base_compute"] == "composable_int8"
        assert saved_meta["ss_composable_int8_backend"] == "triton_rowwise"
        assert saved_meta["ss_composable_int8_weight_cache_hit"] == "false"
        assert all("_ci8_" not in k for k in sf.keys())

    # Second run with identical weights hits persistent weight cache.
    torch.manual_seed(2027)
    model2 = ToyDiT()
    args2 = build_args()
    TrainingBootstrap().create_and_apply_network(
        trainer, args2, accelerator, None, [], model2, [], torch.bfloat16,
    )
    assert args2._composable_int8_metadata["ss_composable_int8_weight_cache_hit"] == "true"


def test_async_precompile_start_and_cleanup_on_error(monkeypatch):
    handle = Mock()
    handle.wait.return_value = 12.5
    started = []

    def fake_start(tasks, max_workers=2):
        started.append((len(tasks), max_workers))
        return handle

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 6))
    monkeypatch.setattr(_precompile, "moss_sm86_precompile_tasks", lambda **_kw: ["t1", "t2"])
    monkeypatch.setattr(_precompile, "start_precompile_async", fake_start)

    args = SimpleNamespace(
        model_family="moss_image",
        base_compute="composable_int8",
        torch_compile=False,
        composable_int8_backend="auto",
        composable_int8_async_precompile=True,
        composable_int8_fuse_lora=True,
        network_dim=16,
        network_alpha=16,
    )
    accelerator = SimpleNamespace(device=torch.device("cuda", 0))
    got = maybe_start_composable_int8_precompile(args, torch.bfloat16, accelerator, family="moss_image")
    assert got is handle
    assert started == [(2, 2)]
    assert cleanup_composable_int8_precompile(args) == 12.5
    handle.wait.assert_called_once_with(ignore_errors=True)
    assert cleanup_composable_int8_precompile(args) == 0.0

    # Exception inside loader must still clean up precompile handle.
    def boom(*_a, **_kw):
        raise RuntimeError("loader failed")

    monkeypatch.setattr(
        "library.training.model_loading._load_moss_dit",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("loader failed")),
    )
    args_err = SimpleNamespace(
        model_family="moss_image",
        base_compute="composable_int8",
        torch_compile=False,
        pretrained_model_name_or_path="missing.safetensors",
        composable_int8_backend="auto",
        composable_int8_async_precompile=True,
        composable_int8_fuse_lora=True,
        network_dim=16,
        network_alpha=16,
    )
    handle2 = Mock()
    handle2.wait.return_value = 3.0
    monkeypatch.setattr(_precompile, "start_precompile_async", lambda _tasks, max_workers=2: handle2)
    with pytest.raises(RuntimeError, match="loader failed"):
        load_unet_lazily(SimpleNamespace(), args_err, torch.bfloat16, accelerator, [])
    handle2.wait.assert_called_once_with(ignore_errors=True)


def test_block_swap_allowed_with_bf16_transfer_across_families():
    for family in ("anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image"):
        cfg = {
            "model_family": family,
            "base_compute": "composable_int8",
            "mixed_precision": "bf16",
            "gradient_checkpointing": True,
            "blocks_to_swap": 4,
            "block_swap_transfer_dtype": "bf16",
        }
        res = check_training_compat(cfg, unverified_policy="strict", cuda_available=True, device_capability=(8, 6))
        assert res.ok, f"{family}: {res.errors}"
    qwen_preview_cfg = {
        "model_family": "qwen_image_2_1",
        "base_compute": "composable_int8",
        "mixed_precision": "bf16",
        "qwen_sample_swap_mode": "custom",
        "qwen_sample_blocks_to_swap": 4,
        "block_swap_transfer_dtype": "bf16",
    }
    res_qwen = check_training_compat(qwen_preview_cfg, unverified_policy="strict", cuda_available=True, device_capability=(8, 6))
    assert res_qwen.ok, res_qwen.errors


def test_webui_preflight_surfaces_composable_int8_zh_messages():
    entries: list[tuple[str, str, str]] = []
    _check_checkpointing_config(
        {
            "model_family": "moss_image",
            "base_compute": "composable_int8",
            "blocks_to_swap": 2,
            "block_swap_transfer_dtype": "int8",
            "torch_compile": True,
        },
        lambda level, key, message, *_args, **_kw: entries.append((level, key, message)),
    )
    errors = [(key, msg) for level, key, msg in entries if level == "error"]
    keys = {key for key, _ in errors}
    assert "block_swap_transfer_dtype" in keys
    assert "torch_compile" in keys
    for _, msg in errors:
        assert any("\u4e00" <= ch <= "\u9fff" for ch in msg)
    assert _cublaslt is not None
