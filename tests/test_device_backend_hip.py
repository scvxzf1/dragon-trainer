"""Unit tests for unified CUDA vs ROCm/HIP/DTK device capability helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from library.runtime import device_backend
from networks import attention_dispatch
from library.training import precision_policy


def test_rocm_backend_distinguishes_hip_from_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "6.3.26093", raising=False)

    assert device_backend.is_rocm_backend() is True
    assert device_backend.get_device_backend() == "hip"
    assert device_backend.get_device_backend("cuda:0") == "hip"
    assert device_backend.get_device_backend("cpu") == "cpu"
    assert device_backend.device_is_pre_ampere_cuda() is False
    assert device_backend.device_supports_cudnn_attention() is False
    assert device_backend.device_supports_tf32() is False


def test_rocm_bf16_trusts_including_emulation_flag(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "6.3.26093", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (9, 3))

    # Hygon BW (gfx936) reports True for native BF16.
    monkeypatch.setattr(
        torch.cuda, "is_bf16_supported", lambda including_emulation=True: True
    )
    assert device_backend.device_supports_native_bf16() is True

    # Older GCN/CDNA cards (e.g. gfx906) report (9, 0) but False for native BF16.
    monkeypatch.setattr(
        torch.cuda, "is_bf16_supported", lambda including_emulation=True: False
    )
    assert device_backend.device_supports_native_bf16() is False


def test_cuda_pre_ampere_and_ampere_rules_preserved(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (7, 0))
    assert device_backend.get_device_backend() == "cuda"
    assert device_backend.device_is_pre_ampere_cuda() is True
    assert device_backend.device_supports_native_bf16() is False
    assert device_backend.device_supports_cudnn_attention() is False
    assert device_backend.device_supports_tf32() is False

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (8, 9))
    assert device_backend.device_is_pre_ampere_cuda() is False
    assert device_backend.device_supports_native_bf16() is True
    assert device_backend.device_supports_cudnn_attention() is True
    assert device_backend.device_supports_tf32() is True


def test_flash_attn_device_supported_on_hip(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "6.3.26093", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (9, 3))
    monkeypatch.setattr(attention_dispatch, "flash_attn_v100_provider", False)

    assert attention_dispatch.flash_attn_device_supported() is True

    # V100 fork must never activate on HIP even if capability tuple is (7, 0).
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (7, 0))
    monkeypatch.setattr(attention_dispatch, "flash_attn_v100_provider", True)
    assert attention_dispatch.flash_attn_device_supported() is False


def test_precision_policy_hip_native_and_non_native_bf16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "6.3.26093", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (9, 3))

    args_ok = SimpleNamespace(mixed_precision="bf16", base_compute="bf16")
    monkeypatch.setattr(
        torch.cuda, "is_bf16_supported", lambda including_emulation=True: True
    )
    precision_policy.resolve_mixed_precision(args_ok)
    assert args_ok.mixed_precision == "bf16"

    args_fb = SimpleNamespace(mixed_precision="bf16", base_compute="bf16")
    monkeypatch.setattr(
        torch.cuda, "is_bf16_supported", lambda including_emulation=True: False
    )
    precision_policy.resolve_mixed_precision(args_fb)
    assert args_fb.mixed_precision == "fp16"
    assert "hip/" in getattr(args_fb, "_mixed_precision_source", "")


def test_lokr_triton_disabled_on_hip(monkeypatch):
    from networks.plugins.lokr import autograd as lokr_autograd

    monkeypatch.setattr(torch.version, "hip", "6.3.26093", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (9, 3))
    assert lokr_autograd._device_supports_lokr_triton(torch.device("cuda:0")) is False


def test_sdpa_backend_context_scopes_hip_torch_mode(monkeypatch):
    captured = {}

    def fake_sdpa_kernel(backends):
        captured["backends"] = list(backends)
        return SimpleNamespace(__enter__=lambda s: s, __exit__=lambda s, *a: False)

    monkeypatch.setattr(attention_dispatch, "sdpa_kernel", fake_sdpa_kernel)
    monkeypatch.setattr(torch.version, "hip", "6.3.26093", raising=False)

    attention_dispatch.sdpa_backend_context("torch")
    assert captured["backends"] == [
        attention_dispatch.SDPBackend.EFFICIENT_ATTENTION,
        attention_dispatch.SDPBackend.MATH,
    ]
    assert attention_dispatch.SDPBackend.FLASH_ATTENTION not in captured["backends"]
    assert attention_dispatch.SDPBackend.CUDNN_ATTENTION not in captured["backends"]

