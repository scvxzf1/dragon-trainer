"""CPU-only checks for runtime fallback diagnostics and OOM propagation."""

import logging
from contextlib import nullcontext
from unittest.mock import DEFAULT, Mock, call

import pytest
import torch
from torch.nn.attention import SDPBackend

from library.models.krea2_raw import attention_backend as krea
from library.models.qwen_image_2_1 import text_encoder_runtime as qwen


@pytest.fixture(autouse=True)
def isolate_warnings(monkeypatch, caplog):
    monkeypatch.setattr(krea, "_WARNED_SDPA_FALLBACKS", set())
    monkeypatch.setattr(qwen, "_MEM_INFO_WARNED", False)
    caplog.set_level(logging.WARNING)


@pytest.fixture(params=[(RuntimeError, "CUDA Out Of Memory"), (torch.OutOfMemoryError, "allocation failed")])
def oom(request):
    error_type, message = request.param
    return error_type(message)


def test_sdpa_warns_once_per_fallback_path(monkeypatch, caplog):
    kernel = Mock(return_value=nullcontext())
    monkeypatch.setattr(krea, "sdpa_kernel", kernel)
    failures = [NotImplementedError("unsupported device"), RuntimeError("no kernel"), DEFAULT]
    sdpa = Mock(wraps=krea.F.scaled_dot_product_attention, side_effect=failures * 2)
    monkeypatch.setattr(krea.F, "scaled_dot_product_attention", sdpa)

    x = torch.ones(1, 1, 2, 4, device="cpu")
    for _ in range(2):
        torch.testing.assert_close(krea.run_krea2_attention(x, x, x), x[:, 0])

    assert kernel.call_args_list == [
        call(SDPBackend.CUDNN_ATTENTION),
        call([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]),
    ] * 2
    assert sdpa.call_count == 6
    first, second = caplog.messages
    assert "cuDNN -> EFFICIENT/MATH" in first and "unsupported device" in first
    assert "EFFICIENT/MATH -> default SDPA" in second and "no kernel" in second
    assert all(record.levelno == logging.WARNING for record in caplog.records)


@pytest.mark.parametrize("stage", ["cudnn", "efficient_math", "strict_fp16"])
def test_sdpa_oom_stops_immediately(monkeypatch, caplog, oom, stage):
    strict = stage == "strict_fp16"
    monkeypatch.setattr(krea, "_ATTN_FP16_ENABLED", strict)
    monkeypatch.setattr(krea, "_ATTN_STRICT", strict)
    monkeypatch.setattr(krea, "sdpa_kernel", Mock(return_value=nullcontext()))
    prior = [RuntimeError("unsupported device")] if stage == "efficient_math" else []
    sdpa = Mock(side_effect=[*prior, oom])
    monkeypatch.setattr(krea.F, "scaled_dot_product_attention", sdpa)
    x = torch.ones(1, 1, 2, 4, dtype=torch.bfloat16, device="cpu")

    with pytest.raises(RuntimeError) as caught:
        krea.run_krea2_attention(x, x, x)
    assert caught.value is oom
    assert sdpa.call_count == len(prior) + 1
    assert len(caplog.records) == len(prior)


def test_mem_get_info_failure_warns_once_and_offloads(monkeypatch, caplog):
    device = torch.device("cuda:0")
    probe = Mock(side_effect=RuntimeError("driver unavailable"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", probe)
    for _ in range(2):
        assert qwen._should_offload(torch.nn.Identity(), device, "auto") is True

    assert probe.call_args_list == [call(device), call(device)]
    (warning,) = caplog.records
    assert warning.levelno == logging.WARNING
    assert "mem_get_info" in warning.message and "driver unavailable" in warning.message
    assert "CPU offload" in warning.message


def test_mem_get_info_oom_propagates(monkeypatch, caplog, oom):
    monkeypatch.setattr(torch.cuda, "mem_get_info", Mock(side_effect=oom))
    with pytest.raises(RuntimeError) as caught:
        qwen._should_offload(torch.nn.Identity(), torch.device("cuda"), "auto")
    assert caught.value is oom
    assert not caplog.records
