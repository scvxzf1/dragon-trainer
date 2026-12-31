"""CPU checks for BW rowwise LoRA routing, without HIP or a kernel build."""
from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from library.quantization import _jetfire_hip_ops as hip
from library.quantization import jetfire_wiring as wiring
from library.runtime import device_backend
from networks.lora_anima.routing_state import set_timestep_mask
from networks.lora_modules.lora import LoRAModule


def _attach():
    layer = nn.Linear(16, 16, bias=False).requires_grad_(False)
    lora = LoRAModule("proj", layer, lora_dim=16, alpha=8)
    nn.init.eye_(lora.lora_down.weight)
    nn.init.eye_(lora.lora_up.weight)
    lora.apply_to()
    return layer, lora


@pytest.fixture
def bw(monkeypatch):
    monkeypatch.setenv("DRAGON_BW_INT8_BACKEND", "rocblas")
    monkeypatch.setenv("DRAGON_BW_INT8_FUSE_LORA", "1")
    monkeypatch.delenv("DRAGON_BW_INT8_SKIP", raising=False)
    monkeypatch.setattr(device_backend, "is_rocm_backend", lambda: True)
    monkeypatch.setattr(wiring, "ensure_jetfire_cuda_loaded", lambda: None)
    monkeypatch.setattr(hip, "ensure_bw_hip_loaded", lambda device: object())

    def pack(layer, *, backend, pack_device):
        layer._bw_i8_weight = torch.empty_like(layer.weight, dtype=torch.int8)
        layer._bw_i8_scale_bits = torch.ones(16).view(torch.int32)
        layer._bw_i8_weight_t = None
        return lambda x: 2 * x, layer.weight.nbytes, layer._bw_i8_weight.nbytes

    # Distinct outputs make base-only, fused and ordinary LoRA calls observable.
    fused = Mock(side_effect=lambda x, *args: -x)
    install = Mock(wraps=wiring.install_lora_base_forward)
    monkeypatch.setattr(hip, "make_bw_rowwise_forward", pack)
    monkeypatch.setattr(hip, "_BWRowwiseLoRA16Fn", SimpleNamespace(apply=fused))
    monkeypatch.setattr(wiring, "install_lora_base_forward", install)
    return SimpleNamespace(fused=fused, install=install)


def _apply(layer, network):
    return wiring.apply_jetfire_to_training_model(
        nn.Sequential(layer), network, scope="all", min_features=16, pack_device="cpu",
    )


def test_tlora_keeps_dynamic_gate_after_packing(bw, caplog):
    layer, lora = _attach()
    cfg = SimpleNamespace(use_timestep_mask=True, lora_dim=16, min_rank=4, alpha_rank_scale=1.0)
    network = SimpleNamespace(cfg=cfg, unet_loras=[lora], text_encoder_loras=[])
    assert not hip._is_fusable_lora16(lora, use_timestep_mask=True)
    original = layer.forward
    with caplog.at_level(logging.INFO, logger=hip.__name__):
        summary = _apply(layer, network)
    assert summary.mode == "bw_rocblas_rowwise"
    assert "T-LoRA" in caplog.text and "fused_r16=0" in caplog.text
    bw.install.assert_called_once()
    assert layer.forward is original

    x = torch.ones(1, 16)
    for timestep, rank in ((1.0, 4), (0.0, 16)):
        set_timestep_mask(network, torch.tensor([timestep]))
        expected = 2 * x
        expected[:, :rank] += 0.5
        torch.testing.assert_close(layer.forward(x), expected)
    bw.fused.assert_not_called()


def test_plain_lora_identity_mask_allows_fusion(bw, caplog):
    layer, lora = _attach()
    assert hip._is_fusable_lora16(lora, use_timestep_mask=False)
    with caplog.at_level(logging.INFO, logger=hip.__name__):
        _apply(layer, SimpleNamespace(unet_loras=[lora]))
    assert "fused_r16=1" in caplog.text
    bw.install.assert_not_called()


def test_nonidentity_mask_blocks_fusion(monkeypatch):
    monkeypatch.setenv("DRAGON_BW_INT8_FUSE_LORA", "1")
    _, lora = _attach()
    lora._timestep_mask[0, -1] = 0
    assert not hip._is_fusable_lora16(lora, use_timestep_mask=False)


def test_fused_layer_and_adapter_follow_train_eval_train(bw):
    layer, lora = _attach()
    original = lora.forward
    _apply(layer, SimpleNamespace(unet_loras=[lora]))
    x = torch.ones(1, 16)
    torch.testing.assert_close(layer.forward(x), -x)
    torch.testing.assert_close(lora.forward(x), -x)
    assert bw.fused.call_count == 2

    lora.eval()
    expected = original(x)
    torch.testing.assert_close(expected, 2.5 * x)
    torch.testing.assert_close(layer.forward(x), expected)
    torch.testing.assert_close(lora.forward(x), expected)
    for training in (False, True):
        lora.train(training)
        for enabled, merged in ((False, False), (True, True)):
            lora.enabled, lora._fused = enabled, merged
            torch.testing.assert_close(layer.forward(x), 2 * x)
            torch.testing.assert_close(lora.forward(x), 2 * x)
    assert bw.fused.call_count == 2
    lora.enabled, lora._fused = True, False
    torch.testing.assert_close(layer.forward(x), -x)
    torch.testing.assert_close(lora.forward(x), -x)
    assert bw.fused.call_count == 4


def test_eval_uses_each_layers_own_adapter(bw):
    first, a = _attach()
    second, b = _attach()
    b.multiplier = 3.0
    _apply(nn.Sequential(first, second), SimpleNamespace(unet_loras=[a, b]))
    a.eval()
    b.eval()
    x = torch.ones(1, 16)
    torch.testing.assert_close(first(x), 2.5 * x)
    torch.testing.assert_close(second(x), 3.5 * x)
    bw.fused.assert_not_called()


@pytest.mark.parametrize("network", [
    SimpleNamespace(cfg=SimpleNamespace(use_timestep_mask=True)),
    SimpleNamespace(use_timestep_mask=True),
])
def test_wiring_forwards_timestep_mask(bw, monkeypatch, network):
    apply_bw = Mock(return_value=(0, 0, 0, 0, 0))
    monkeypatch.setattr(hip, "apply_bw_rowwise_to_training_model", apply_bw)
    _apply(nn.Linear(16, 16), network)
    assert apply_bw.call_args.kwargs["use_timestep_mask"] is True


def test_env_disables_lora_fusion(monkeypatch):
    monkeypatch.setenv("DRAGON_BW_INT8_FUSE_LORA", "0")
    _, lora = _attach()
    assert not hip._is_fusable_lora16(lora)


def test_meta_mask_cannot_be_verified(monkeypatch):
    monkeypatch.setenv("DRAGON_BW_INT8_FUSE_LORA", "1")
    _, lora = _attach()
    lora._timestep_mask = torch.ones(1, 16, device="meta")
    assert not hip._is_fusable_lora16(lora)


@pytest.mark.parametrize("training", [True, False])
def test_fp32_adapter_cannot_fuse_on_return_to_training(monkeypatch, training):
    monkeypatch.setenv("DRAGON_BW_INT8_FUSE_LORA", "1")
    _, lora = _attach()
    lora.fp32_compute = True
    lora.train(training)
    assert not hip._is_fusable_lora16(lora)
