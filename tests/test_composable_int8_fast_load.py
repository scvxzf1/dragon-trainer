"""Unit tests for zero-full-float-load Composable INT8 fast startup."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from library.models.moss_image.weights import load_moss_transformer
from library.quantization.composable_int8 import apply_composable_int8_to_model
from library.quantization.composable_int8._fast_load import (
    compute_source_files_fingerprint,
    prepare_fast_load_plan,
)
from library.quantization.composable_int8.training_wiring import (
    maybe_prepare_composable_int8_fast_load,
)
from networks.lora_modules.lora import LoRAModule


_TINY_MOSS_CFG = dict(
    dim=64,
    ffn_dim=128,
    num_heads=4,
    num_layers=2,
    text_dim=64,
    freq_dim=32,
    latent_channels=16,
)


def _save_tiny_moss_checkpoint(path: Path, *, seed: int = 123, dtype=torch.bfloat16) -> Path:
    from library.models.moss_image.dit import MOSSImageTransformer

    torch.manual_seed(seed)
    model = MOSSImageTransformer(**_TINY_MOSS_CFG).to(dtype=dtype)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(path))
    return path


def _attach_loras(model: nn.Module, *, rank: int = 4) -> SimpleNamespace:
    torch.manual_seed(7)
    loras = []
    for name, mod in model.named_modules():
        if name.startswith("layers.") and type(mod) is nn.Linear and min(mod.in_features, mod.out_features) >= 32:
            lora = LoRAModule(name.replace(".", "_"), mod, multiplier=1.0, lora_dim=rank, alpha=float(rank))
            lora.apply_to()
            nn.init.normal_(lora.lora_up.weight, std=0.05)
            loras.append(lora)
    return SimpleNamespace(unet_loras=loras, text_encoder_loras=[])


def test_fast_load_roundtrip_parity_and_invalidation(tmp_path):
    ckpt = _save_tiny_moss_checkpoint(tmp_path / "tiny_moss.safetensors", seed=11)
    cache_dir = tmp_path / "wcache"

    # 1. Cold run: full load, pack, save v2 slot + _source_index.
    m_cold = load_moss_transformer(ckpt, dtype=torch.bfloat16, device="cpu", config=_TINY_MOSS_CFG)
    m_cold.requires_grad_(False)
    net_cold = _attach_loras(m_cold)
    rep_cold = apply_composable_int8_to_model(
        m_cold, net_cold, backend="triton_rowwise", wt_mode="scratch",
        hadamard_group=32, fuse_lora=True, pack_device="cpu",
        weight_cache_dir=str(cache_dir), source_path=str(ckpt),
    )
    assert rep_cold.weight_cache_hit is False
    assert rep_cold.fast_load is False
    assert (cache_dir / "_source_index").is_dir()

    # 2. Warm run: prepare_fast_load_plan hits and skips all 12 main-block weights during load.
    plan = prepare_fast_load_plan(
        cache_dir, ckpt, weight_dtype=torch.bfloat16, hadamard_group=32, group=0, square=False,
    )
    assert plan is not None
    assert len(plan.skip_weight_keys) == rep_cold.layer_count

    m_fast = load_moss_transformer(
        ckpt, dtype=torch.bfloat16, device="cpu", config=_TINY_MOSS_CFG,
        composable_int8_fast_load=plan,
    )
    m_fast.requires_grad_(False)
    # Skipped main-block Linear weights must remain meta until apply_composable_int8_to_model.
    assert m_fast.layers[0].proj["q"].weight.is_meta
    # Non-cached weights must be materialized on CPU.
    assert not m_fast.video_embedder.weight.is_meta

    net_fast = _attach_loras(m_fast)
    rep_fast = apply_composable_int8_to_model(
        m_fast, net_fast, backend="triton_rowwise", wt_mode="scratch",
        hadamard_group=32, fuse_lora=True, pack_device="cpu",
        weight_cache_dir=str(cache_dir), source_path=str(ckpt),
    )
    assert rep_fast.weight_cache_hit is True
    assert rep_fast.fast_load is True
    assert rep_fast.layer_count == rep_cold.layer_count
    assert not hasattr(m_fast, "_ci8_fast_load_plan")

    # Bit-exact forward + backward parity on a packed main-block Linear.
    torch.manual_seed(99)
    x1 = torch.randn((1, 8, 64), dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = m_cold.layers[0].proj["q"](x1)
    y2 = m_fast.layers[0].proj["q"](x2)
    torch.testing.assert_close(y1, y2, rtol=0.0, atol=0.0)
    dy = torch.randn_like(y1)
    y1.backward(dy)
    y2.backward(dy)
    torch.testing.assert_close(x1.grad, x2.grad, rtol=0.0, atol=0.0)

    # 3. Source file mutation invalidates _source_index cleanly.
    _save_tiny_moss_checkpoint(ckpt, seed=22)
    assert prepare_fast_load_plan(
        cache_dir, ckpt, weight_dtype=torch.bfloat16, hadamard_group=32, group=0, square=False,
    ) is None


def test_fast_load_corrupt_cache_falls_back_and_heals(tmp_path):
    ckpt = _save_tiny_moss_checkpoint(tmp_path / "tiny_moss.safetensors", seed=33)
    cache_dir = tmp_path / "wcache"

    m1 = load_moss_transformer(ckpt, dtype=torch.bfloat16, device="cpu", config=_TINY_MOSS_CFG)
    m1.requires_grad_(False)
    apply_composable_int8_to_model(
        m1, _attach_loras(m1), backend="triton_rowwise", wt_mode="scratch",
        hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir), source_path=str(ckpt),
    )

    # Corrupt weights_int8.safetensors inside the v2 slot.
    w_files = list(cache_dir.glob("*/*/weights_int8.safetensors"))
    assert len(w_files) == 1
    raw = bytearray(w_files[0].read_bytes())
    raw[-1] ^= 0xFF
    w_files[0].write_bytes(bytes(raw))

    # Fast-load must reject the corrupt cache and return None (triggering safe full-load fallback).
    assert prepare_fast_load_plan(
        cache_dir, ckpt, weight_dtype=torch.bfloat16, hadamard_group=32, group=0, square=False,
    ) is None

    # Full-load fallback repairs the slot and refreshes _source_index.
    m2 = load_moss_transformer(ckpt, dtype=torch.bfloat16, device="cpu", config=_TINY_MOSS_CFG)
    m2.requires_grad_(False)
    rep2 = apply_composable_int8_to_model(
        m2, _attach_loras(m2), backend="triton_rowwise", wt_mode="scratch",
        hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir), source_path=str(ckpt),
    )
    assert rep2.weight_cache_hit is False
    # Next run hits fast-load again!
    plan_healed = prepare_fast_load_plan(
        cache_dir, ckpt, weight_dtype=torch.bfloat16, hadamard_group=32, group=0, square=False,
    )
    assert plan_healed is not None


def test_fast_load_with_block_swap_and_dense_init_exclusions(tmp_path):
    ckpt = _save_tiny_moss_checkpoint(tmp_path / "tiny_moss.safetensors", seed=44)
    cache_dir = tmp_path / "wcache"

    # Build cache first
    m1 = load_moss_transformer(ckpt, dtype=torch.bfloat16, device="cpu", config=_TINY_MOSS_CFG)
    m1.requires_grad_(False)
    apply_composable_int8_to_model(
        m1, _attach_loras(m1), backend="triton_rowwise", wt_mode="scratch",
        hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir), source_path=str(ckpt),
    )

    # Fast-load + block_swap works seamlessly via BlockSwapManagedTensor.
    plan = prepare_fast_load_plan(
        cache_dir, ckpt, weight_dtype=torch.bfloat16, hadamard_group=32, group=0, square=False,
    )
    assert plan is not None
    m_sw = load_moss_transformer(
        ckpt, dtype=torch.bfloat16, device="cpu", config=_TINY_MOSS_CFG,
        composable_int8_fast_load=plan,
    )
    m_sw.requires_grad_(False)
    m_sw.blocks_to_swap = 1
    m_sw.offloader = SimpleNamespace(transfer_dtype="bf16", _cpu_weight_masters=None)
    rep_sw = apply_composable_int8_to_model(
        m_sw, _attach_loras(m_sw), backend="triton_rowwise", wt_mode="scratch",
        hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir), source_path=str(ckpt),
    )
    assert rep_sw.fast_load is True and rep_sw.block_swap is True

    # Eligibility gate rejects dense-weight adapter inits (weight_svd / lokr / energy_eq).
    base_args = SimpleNamespace(
        base_compute="composable_int8",
        pretrained_model_name_or_path=str(ckpt),
        composable_int8_weight_cache_dir=str(cache_dir),
        composable_int8_backend="auto",
        composable_int8_hadamard_group=32,
        composable_int8_group_size=128,
        torch_compile=False,
    )
    acc = SimpleNamespace(device=torch.device("cpu"))
    assert maybe_prepare_composable_int8_fast_load(base_args, torch.bfloat16, acc, family="moss_image") is not None

    for overrides in (
        {"use_lokr": True},
        {"use_loha": True},
        {"energy_eq_enabled": True},
        {"network_args": ["down_init=weight_svd"]},
        {"network_args": ["pissa=true"]},
    ):
        args_dis = SimpleNamespace(**{**vars(base_args), **overrides})
        assert maybe_prepare_composable_int8_fast_load(args_dis, torch.bfloat16, acc, family="moss_image") is None


def test_fast_load_sharded_diffusers_dir(tmp_path):
    from library.models.moss_image.dit import MOSSImageTransformer

    model_dir = tmp_path / "moss_sharded"
    model_dir.mkdir()
    torch.manual_seed(55)
    ref = MOSSImageTransformer(**_TINY_MOSS_CFG).to(dtype=torch.bfloat16)
    (model_dir / "config.json").write_text(json.dumps(dict(ref.config)), encoding="utf-8")
    sd = {k: v.detach().cpu().contiguous() for k, v in ref.state_dict().items()}
    keys = sorted(sd.keys())
    mid = len(keys) // 2
    s1 = "diffusion_pytorch_model-00001-of-00002.safetensors"
    s2 = "diffusion_pytorch_model-00002-of-00002.safetensors"
    save_file({k: sd[k] for k in keys[:mid]}, str(model_dir / s1))
    save_file({k: sd[k] for k in keys[mid:]}, str(model_dir / s2))
    weight_map = {k: (s1 if i < mid else s2) for i, k in enumerate(keys)}
    (model_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8",
    )

    fp = compute_source_files_fingerprint(model_dir)
    assert fp is not None and len(fp.shards) == 2

    cache_dir = tmp_path / "wcache"
    m1 = load_moss_transformer(model_dir, dtype=torch.bfloat16, device="cpu")
    m1.requires_grad_(False)
    apply_composable_int8_to_model(
        m1, _attach_loras(m1), backend="triton_rowwise", wt_mode="scratch",
        hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir), source_path=str(model_dir),
    )

    plan = prepare_fast_load_plan(
        cache_dir, model_dir, weight_dtype=torch.bfloat16, hadamard_group=32, group=0, square=False,
    )
    assert plan is not None
    m2 = load_moss_transformer(model_dir, dtype=torch.bfloat16, device="cpu", composable_int8_fast_load=plan)
    m2.requires_grad_(False)
    assert m2.layers[0].proj["q"].weight.is_meta
    rep2 = apply_composable_int8_to_model(
        m2, _attach_loras(m2), backend="triton_rowwise", wt_mode="scratch",
        hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir), source_path=str(model_dir),
    )
    assert rep2.fast_load is True and rep2.weight_cache_hit is True
