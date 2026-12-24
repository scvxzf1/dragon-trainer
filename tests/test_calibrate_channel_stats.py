"""CPU unit tests for the five-family channel stats calibration CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from bench.energy_equalization import calibrate_channel_stats as calib
from networks.lora_anima.factory import _load_channel_scales


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.qkv_proj = nn.Linear(8, 24, bias=False)
        self.self_attn.output_proj = nn.Linear(8, 8, bias=False)
        self.adaln_modulation_self_attn = nn.Linear(8, 8, bias=False)


class SingleStreamBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.wq = nn.Linear(8, 8, bias=False)
        self.attn.wk = nn.Linear(8, 4, bias=False)
        self.attn.wv = nn.Linear(8, 4, bias=False)
        self.attn.wo = nn.Linear(8, 8, bias=False)
        self.attn.gate = nn.Linear(8, 8, bias=False)
        self.mlp = nn.Module()
        self.mlp.up = nn.Linear(8, 16, bias=False)
        self.mlp.down = nn.Linear(16, 8, bias=False)
        self.mlp.gate = nn.Linear(8, 16, bias=False)


class ZImageTransformerBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention = nn.Module()
        self.attention.to_q = nn.Linear(8, 8, bias=False)
        self.attention.to_k = nn.Linear(8, 8, bias=False)
        self.attention.to_v = nn.Linear(8, 8, bias=False)
        self.attention.to_out = nn.ModuleList([nn.Linear(8, 8, bias=False)])
        self.feed_forward = nn.Module()
        self.feed_forward.w1 = nn.Linear(8, 16, bias=False)
        self.adaLN_modulation = nn.ModuleList([nn.Linear(8, 8, bias=False)])


class QwenImage21TransformerBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.to_q = nn.Linear(8, 8, bias=False)
        self.attn.to_k = nn.Linear(8, 8, bias=False)
        self.attn.to_v = nn.Linear(8, 8, bias=False)
        self.attn.to_out = nn.ModuleList([nn.Linear(8, 8, bias=False)])
        self.img_mlp = nn.Module()
        self.img_mlp.net = nn.Linear(8, 16, bias=False)
        self.img_mod = nn.Module()
        self.img_mod.lin = nn.Linear(8, 8, bias=False)


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Module()
        self.proj.q = nn.Linear(8, 8, bias=False)
        self.proj.k = nn.Linear(8, 8, bias=False)
        self.proj.v = nn.Linear(8, 8, bias=False)
        self.proj.o = nn.Linear(8, 8, bias=False)
        self.ffn_up_gate = nn.Linear(8, 16, bias=False)


def _make_stub_model(family: str) -> tuple[nn.Module, set[str]]:
    root = nn.Module()
    if family == "anima":
        root.blocks = nn.ModuleList([Block()])
        expected = {
            "lora_unet_blocks_0_self_attn_qkv_proj",
            "lora_unet_blocks_0_self_attn_output_proj",
        }
    elif family == "krea2_raw":
        root.blocks = nn.ModuleList([SingleStreamBlock()])
        expected = {
            "lora_unet_blocks_0_attn_wq",
            "lora_unet_blocks_0_attn_wk",
            "lora_unet_blocks_0_attn_wv",
            "lora_unet_blocks_0_attn_wo",
            "lora_unet_blocks_0_mlp_up",
            "lora_unet_blocks_0_mlp_down",
            "lora_unet_blocks_0_mlp_gate",
        }
    elif family == "z_image":
        root.layers = nn.ModuleList([ZImageTransformerBlock()])
        expected = {
            "lora_unet_layers_0_attention_to_q",
            "lora_unet_layers_0_attention_to_k",
            "lora_unet_layers_0_attention_to_v",
            "lora_unet_layers_0_attention_to_out_0",
        }
    elif family == "qwen_image_2_1":
        root.transformer_blocks = nn.ModuleList([QwenImage21TransformerBlock()])
        expected = {
            "lora_unet_transformer_blocks_0_attn_to_q",
            "lora_unet_transformer_blocks_0_attn_to_k",
            "lora_unet_transformer_blocks_0_attn_to_v",
            "lora_unet_transformer_blocks_0_attn_to_out_0",
        }
    elif family == "moss_image":
        root.layers = nn.ModuleList([_Block()])
        expected = {
            "lora_unet_layers_0_proj_q",
            "lora_unet_layers_0_proj_k",
            "lora_unet_layers_0_proj_v",
            "lora_unet_layers_0_proj_o",
        }
    else:
        raise AssertionError(family)
    return root, expected


def _write_cache_pair(cache_dir: Path, family: str, stem: str, *, include_te: bool = True, moss_te: str = "nf4") -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    lat_map = {
        "anima": (f"{stem}_016x016_anima.npz", (16, 2, 2)),
        "krea2_raw": (f"{stem}_016x016_anima.npz", (16, 2, 2)),
        "z_image": (f"{stem}_016x016_z_image.npz", (16, 2, 2)),
        "qwen_image_2_1": (f"{stem}_016x016_qwen_image_2_1.npz", (64, 2, 2)),
        "moss_image": (f"{stem}_016x016_moss_image.npz", (128, 2, 2)),
    }
    lat_name, shape = lat_map[family]
    np.savez(cache_dir / lat_name, latents_2x2=np.ones(shape, dtype=np.float32))
    if not include_te:
        return
    if family == "anima":
        save_file({"crossattn_emb": torch.zeros((4, 8)), "t5_attn_mask": torch.ones((4,), dtype=torch.int32)}, str(cache_dir / f"{stem}_anima_te.safetensors"))
    elif family == "krea2_raw":
        save_file({"hiddens": torch.zeros((4, 2, 8)), "mask": torch.ones((4,), dtype=torch.bool)}, str(cache_dir / f"{stem}_krea2_te.safetensors"))
    elif family == "z_image":
        save_file({"hiddens": torch.zeros((4, 8)), "mask": torch.ones((4,), dtype=torch.bool)}, str(cache_dir / f"{stem}_z_image_te.safetensors"))
    elif family == "qwen_image_2_1":
        save_file({"hiddens": torch.zeros((4, 8)), "mask": torch.ones((4,), dtype=torch.bool)}, str(cache_dir / f"{stem}_qwen_image_2_1_te.safetensors"))
    elif family == "moss_image":
        save_file({"hiddens": torch.zeros((4, 8)), "mask": torch.ones((4,), dtype=torch.bool)}, str(cache_dir / f"{stem}_moss_image_te_{moss_te}.safetensors"))


@pytest.mark.parametrize("family", calib.FAMILIES)
def test_target_matching_and_cache_discovery_all_families(tmp_path: Path, family: str) -> None:
    model, expected = _make_stub_model(family)
    matched = calib.match_target_linears(model, family)
    assert set(matched) == expected

    cache_dir = tmp_path / family
    _write_cache_pair(cache_dir, family, "sample_01")
    samples = calib.discover_cached_samples(family, cache_dir, limit=2)
    assert len(samples) == 1
    assert samples[0].stem == "sample_01"

    missing_dir = tmp_path / f"{family}_missing"
    _write_cache_pair(missing_dir, family, "sample_01", include_te=False)
    with pytest.raises(FileNotFoundError, match="Missing TE cache"):
        calib.discover_cached_samples(family, missing_dir, limit=2)


def test_moss_prefers_bf16_te_over_nf4(tmp_path: Path) -> None:
    cache_dir = tmp_path / "moss"
    _write_cache_pair(cache_dir, "moss_image", "s1", moss_te="nf4")
    _write_cache_pair(cache_dir, "moss_image", "s1", moss_te="bf16")
    samples = calib.discover_cached_samples("moss_image", cache_dir, limit=1)
    assert samples[0].te_path.name == "s1_moss_image_te_bf16.safetensors"


@pytest.mark.parametrize("stat_kind", calib.STAT_KINDS)
def test_streaming_calibration_accuracy_and_factory_roundtrip(tmp_path: Path, stat_kind: str) -> None:
    model, expected = _make_stub_model("moss_image")
    cache_dir = tmp_path / "cache"
    _write_cache_pair(cache_dir, "moss_image", "s1")
    _write_cache_pair(cache_dir, "moss_image", "s2")
    samples = calib.discover_cached_samples("moss_image", cache_dir, limit=2)

    recorded: list[torch.Tensor] = []

    def _stub_forward(_family, mod, noisy_4d, _te_sd, sigma, *, device, dtype):
        x = torch.arange(24, device=device, dtype=torch.float32).reshape(3, 8) * (float(sigma.item()) + 1.0)
        x = x + float(noisy_4d.mean().item()) * 0.01
        recorded.append(x)
        block = mod.layers[0]
        for proj in (block.proj.q, block.proj.k, block.proj.v, block.proj.o):
            _ = proj(x)
        return noisy_4d

    stats = calib.calibrate_model(
        model,
        "moss_image",
        samples,
        sigmas=(0.25, 0.75),
        stat_kind=stat_kind,
        seed=7,
        device=torch.device("cpu"),
        dtype=torch.float32,
        forward_fn=_stub_forward,
    )
    assert set(stats) == expected
    stacked = torch.cat(recorded, dim=0)
    ref = stacked.pow(2).mean(dim=0).sqrt() if stat_kind == "rms" else stacked.abs().mean(dim=0)
    for key in expected:
        torch.testing.assert_close(stats[key], ref, atol=1e-6, rtol=1e-6)

    out_path = tmp_path / "moss_stats.safetensors"
    sha12, meta = calib.save_channel_stats(
        stats, out_path, family="moss_image", stat_kind=stat_kind, samples=2, sigmas=(0.25, 0.75)
    )
    assert len(sha12) == 12
    assert meta["ss_model_family"] == "moss_image"
    assert meta["stat_kind"] == stat_kind

    with pytest.raises(FileExistsError):
        calib.save_channel_stats(
            stats, out_path, family="moss_image", stat_kind=stat_kind, samples=2, sigmas=(0.25, 0.75)
        )

    with safe_open(str(out_path), framework="pt", device="cpu") as f:
        assert f.metadata()["ss_model_family"] == "moss_image"
        assert f.metadata()["stat_kind"] == stat_kind

    scales = _load_channel_scales(
        {
            "model_family": "moss_image",
            "channel_scaling_alpha": 0.5,
            "lora_safe_channel_scaling": True,
            "lora_channel_stats_path": str(out_path),
        }
    )
    assert scales is not None and set(scales) == expected

    with pytest.raises(ValueError, match="moss_image"):
        _load_channel_scales(
            {
                "model_family": "z_image",
                "channel_scaling_alpha": 0.5,
                "lora_safe_channel_scaling": True,
                "lora_channel_stats_path": str(out_path),
            }
        )


def test_cli_dry_run_and_audit_json(tmp_path: Path) -> None:
    cache_dir = tmp_path / "z_cache"
    _write_cache_pair(cache_dir, "z_image", "z1")
    audit_path = tmp_path / "audit.json"
    rc = calib.main(
        [
            "--family", "z_image",
            "--model-path", "unused.safetensors",
            "--cache-dir", str(cache_dir),
            "--out", str(tmp_path / "z_stats.safetensors"),
            "--dry-run",
            "--audit-json", str(audit_path),
        ]
    )
    assert rc == 0
    report = json.loads(audit_path.read_text(encoding="utf-8"))
    assert report["dry_run"] is True
    assert report["family"] == "z_image"
    assert report["samples"] == 1
    assert not (tmp_path / "z_stats.safetensors").exists()


def test_enable_sequential_block_offload_hooks_cleanup() -> None:
    model, _ = _make_stub_model("moss_image")
    handles = calib.enable_sequential_block_offload(model, torch.device("cpu"))
    assert len(handles) == 2
    x = torch.randn(2, 8)
    _ = model.layers[0].proj.q(x)
    for handle in handles:
        handle.remove()

