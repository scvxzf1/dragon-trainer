"""Unit tests for unified CUDA vs ROCm/HIP/DTK device capability helpers."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from library.runtime import device_backend
from library.training import bootstrap_helpers, precision_policy
from networks import attention_dispatch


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


def test_hip_wavefront_uses_target_device_warp_size(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.3.26093", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    props = {None: SimpleNamespace(warp_size=64), 1: SimpleNamespace(warp_size=32)}
    monkeypatch.setattr(torch.cuda, "get_device_properties", props.__getitem__)

    assert device_backend.device_warp_size() == 64
    assert device_backend.is_wavefront64() is True
    assert device_backend.device_warp_size(1) == 32
    assert device_backend.is_wavefront64(1) is False
    assert device_backend.is_wavefront64("cpu") is False


def test_cuda_warp_size_and_missing_hip_properties(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace())
    assert device_backend.device_warp_size() == 32
    assert device_backend.is_wavefront64() is False

    monkeypatch.setattr(torch.version, "hip", "6.3.26093", raising=False)
    assert device_backend.device_warp_size("cuda:0") == 32
    assert device_backend.is_wavefront64("cuda:0") is False


def test_hip_warp_size_skips_cpu_and_unavailable_devices(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.3.26093", raising=False)
    available = Mock(return_value=False)
    properties = Mock()
    monkeypatch.setattr(torch.cuda, "is_available", available)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)

    assert device_backend.device_warp_size(torch.device("cpu")) == 32
    assert device_backend.is_wavefront64("cpu") is False
    available.assert_not_called()
    assert device_backend.device_warp_size() == 32
    assert device_backend.is_wavefront64() is False
    properties.assert_not_called()


def test_hip_warp_size_falls_back_on_probe_errors(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.3.26093", raising=False)
    available = Mock(side_effect=RuntimeError("availability probe failed"))
    properties = Mock(side_effect=OSError("device properties unavailable"))
    monkeypatch.setattr(torch.cuda, "is_available", available)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)

    assert device_backend.device_warp_size() == 32
    assert device_backend.is_wavefront64() is False
    properties.assert_not_called()

    available.side_effect = None
    available.return_value = True
    assert device_backend.device_warp_size("cuda:0") == 32
    assert device_backend.is_wavefront64("cuda:0") is False
    properties.assert_called_with("cuda:0")


@pytest.mark.parametrize("name", ["PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"])
@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ("expandable_segments:True", None),
        ("expandable_segments:False", "expandable_segments:False"),
        (
            "max_split_size_mb:128, expandable_segments : true,roundup_power2_divisions:[256:1,>:2]",
            "max_split_size_mb:128,roundup_power2_divisions:[256:1,>:2]",
        ),
    ],
)
def test_hip_allocator_filter_preserves_other_options(monkeypatch, name, config, expected):
    monkeypatch.setattr(torch.version, "hip", "6.3.26093", raising=False)
    environ = {name: config}
    bootstrap_helpers._filter_hip_allocator_config(environ)
    assert environ == ({} if expected is None else {name: expected})


def test_hip_allocator_filters_coexisting_names_independently(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.3.26093", raising=False)
    environ = {
        "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128,expandable_segments:True",
        "PYTORCH_ALLOC_CONF": "  Expandable_Segments : TrUe  ",
    }
    bootstrap_helpers._filter_hip_allocator_config(environ)
    assert environ == {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"}


def test_cuda_allocator_config_is_unchanged(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    environ = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_ALLOC_CONF": "max_split_size_mb:128,expandable_segments:True",
    }
    original = environ.copy()
    bootstrap_helpers._filter_hip_allocator_config(environ)
    assert environ == original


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


@pytest.mark.parametrize("hip", ["6.3.26093", None])
def test_llm_adapter_fallback_scopes_torch_sdpa(monkeypatch, hip):
    from library.anima import models

    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    monkeypatch.setattr(attention_dispatch, "flash_attn_available_for_tensor", lambda tensor: False)
    guard = Mock(wraps=attention_dispatch.sdpa_backend_context)
    monkeypatch.setattr(attention_dispatch, "sdpa_backend_context", guard)
    sdpa = models.F.scaled_dot_product_attention
    observed = []

    def backend_flags():
        return torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.cudnn_sdp_enabled()

    def checked_sdpa(*args, **kwargs):
        observed.append(backend_flags())
        return sdpa(*args, **kwargs)

    monkeypatch.setattr(models.F, "scaled_dot_product_attention", checked_sdpa)
    adapter = models.LLMAdapterAttention(query_dim=8, context_dim=8, n_heads=2, head_dim=4)
    x = torch.randn(1, 3, 8)
    before = backend_flags()
    output = adapter(x, kv_mask=torch.tensor([[True, True, False]]))

    guard.assert_called_once_with("torch")
    assert observed == [(False, False) if hip else before]
    assert backend_flags() == before
    assert output.shape == x.shape

