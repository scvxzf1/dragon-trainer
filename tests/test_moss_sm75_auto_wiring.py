"""CPU-only checks for MOSS attention selection on a simulated training device."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from library.models.moss_image import block_swap, integration, weights
from library.models.moss_image.dit import MOSSImageTransformer
from library.runtime import device_backend


@pytest.fixture
def load(monkeypatch, caplog):
    caplog.set_level("INFO", logger=integration.__name__)
    monkeypatch.setattr(integration, "configure_moss_triton_fusion", lambda mode: "off")
    monkeypatch.setattr(block_swap, "enable_moss_block_swap", Mock())

    def run(*, cap=(7, 5), device=torch.device("cuda:1"), rocm=False, efficient=True, model=None, **overrides):
        args = SimpleNamespace(
            pretrained_model_name_or_path="unused", base_compute="w8a8_jetfire",
            jetfire_fused_nonlinear=True, gradient_checkpointing=True, selective_checkpoint="off",
        )
        vars(args).update(overrides)
        before = vars(args).copy()
        if model is None:
            model = Mock(layers=[], _qtip_family=None)
        loader = Mock(return_value=model)
        capability = Mock(return_value=cap)
        with monkeypatch.context() as probe:
            probe.setattr(weights, "load_moss_transformer", loader)
            probe.setattr(device_backend, "is_rocm_backend", lambda: rocm)
            probe.setattr(torch.cuda, "is_available", lambda: True)
            probe.setattr(torch.cuda, "get_device_capability", capability)
            probe.setattr(torch.backends.cuda, "mem_efficient_sdp_enabled", lambda: efficient)
            integration.load_dit(SimpleNamespace(), args, torch.float16, SimpleNamespace(device=device), [])
        assert vars(args) == before
        if device.type == "cpu" or rocm:
            capability.assert_not_called()
        elif capability.called:
            capability.assert_called_once_with(device)
        if args.base_compute == "w8a8_jetfire":
            assert loader.call_args.kwargs["device"] == "cpu"
        return model

    return run


@pytest.mark.parametrize("mode", ["torch", "sdpa", None])
def test_sm75_promotes_sdpa_without_changing_checkpoint_policy(load, caplog, mode):
    model = load(attn_mode=mode)
    model.set_attn_mode.assert_called_once_with("mem_efficient")
    model.enable_gradient_checkpointing.assert_called_once_with()
    model.enable_selective_checkpointing.assert_not_called()
    assert f"[moss] SM75 detected: promoting attn_mode={mode or 'torch'} -> mem_efficient" in caplog.text
    assert caplog.text.count('gradient_checkpointing=false, selective_checkpoint="retain_attention"') == 1


@pytest.mark.parametrize("mode", ["flash", "mem_efficient"])
def test_sm75_preserves_explicit_backend(load, caplog, mode):
    model = load(attn_mode=mode)
    model.set_attn_mode.assert_called_once_with(mode)
    assert "SM75" not in caplog.text


@pytest.mark.parametrize("options", [
    {"cap": (7, 0)}, {"cap": (8, 0)}, {"cap": (8, 6)}, {"cap": (8, 9)}, {"cap": (9, 0)},
    {"device": torch.device("cpu")}, {"rocm": True}, {"efficient": False},
    {"pipeline_parallel": True}, {"blocks_to_swap": 2}, {"auto_block_swap": True},
], ids=["sm70", "sm80", "sm86", "sm89", "sm90", "cpu", "rocm", "disabled", "pp", "swap", "auto-swap"])
def test_other_devices_and_execution_paths_keep_torch(load, caplog, options):
    model = load(attn_mode="torch", **options)
    model.set_attn_mode.assert_called_once_with("torch")
    assert "SM75" not in caplog.text


@pytest.mark.parametrize("options", [
    {"base_compute": "bf16"}, {"jetfire_fused_nonlinear": False}, {"qtip_jetfire": True},
    {"selective_checkpoint": "every_other", "gradient_checkpointing": False},
], ids=["bf16", "jetfire-pure", "qtip-jetfire", "every-other"])
def test_sm75_limits_retain_hint_to_fused_jetfire_with_selective_off(load, caplog, options):
    model = load(**options)
    model.set_attn_mode.assert_called_once_with("mem_efficient")
    assert "retain_attention" not in caplog.text


def test_explicit_retain_routes_promoted_mode_to_both_sm75_kernels(load, monkeypatch, caplog):
    from library.models.moss_image import sm75_fa2_bwd, sm75_fa2_fwd
    from library.models.moss_image.retain_attention import run_retained_attention_block

    model = MOSSImageTransformer(dim=128, ffn_dim=64, num_heads=1, num_layers=1, text_dim=16, freq_dim=8)
    load(model=model.half().requires_grad_(False), gradient_checkpointing=False,
         selective_checkpoint="retain_attention")
    block = model.layers[0]
    assert block.gradient_checkpointing and block.retain_attention and block.attn_mode == "mem_efficient"
    assert "retain_attention" not in caplog.text

    # Exercise the retained block with CPU tensors and mock only the CUDA kernel boundary.
    fwd = Mock(side_effect=lambda q, k, v: (v.clone(), torch.zeros(1, 1, 5)))
    bwd = Mock(side_effect=lambda dy, q, k, *rest: (torch.zeros_like(q), torch.zeros_like(k), dy))
    monkeypatch.delenv("DRAGON_SM75_FA2_BWD", raising=False)
    monkeypatch.setattr(sm75_fa2_fwd, "can_use_sm75_fa2_fwd", lambda *args: True)
    monkeypatch.setattr(sm75_fa2_bwd, "can_use_sm75_fa2_bwd", lambda *args: True)
    monkeypatch.setattr(sm75_fa2_fwd, "sm75_fa2_fwd", fwd)
    monkeypatch.setattr(sm75_fa2_bwd, "sm75_fa2_bwd", bwd)
    x = torch.randn(1, 5, 128, dtype=torch.float16, requires_grad=True)
    rope = torch.randn_like(x)
    modulation = torch.randn(1, 6, 128, dtype=x.dtype)
    run_retained_attention_block(block, x, rope, modulation).sum().backward()
    fwd.assert_called_once()
    bwd.assert_called_once()
