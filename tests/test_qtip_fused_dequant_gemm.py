from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from library.quantization._qtip_bitshift import pack_kbit_codes
from library.quantization.qtip_trellis import QtipConfig, QtipTrellisTensor, estimate_qtip_bytes
from library.quantization.qtip_triton import (
    QtipTritonLinear,
    get_qtip_fused_inference_stats,
    reset_qtip_fused_inference_stats,
    triton_qtip_fused_linear,
)


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _payload(bits: int, length: int, seq_len: int, n: int = 37, k: int = 193):
    config = QtipConfig(bits=bits, L=length, seq_len=seq_len, seed=7)
    padded = (k + 63) // 64 * 64
    count = n * padded
    codes = pack_kbit_codes(torch.randint(0, 1 << bits, (count,)), bits)
    scales = torch.rand(n * padded // 64) + 0.1
    return QtipTrellisTensor((n, k), codes.cuda(), scales.cuda(), config)


@requires_cuda
@pytest.mark.parametrize("bits,length,seq_len", [
    (2, 2, 64), (3, 8, 256), (4, 10, 192), (4, 12, 64),
])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 15, 64, 513])
def test_fused_matches_dequant_linear(bits, length, seq_len, dtype, rows):
    from library.quantization.qtip_triton import _apply_hadamard64, triton_dequantize_qtip_1mad_rotated

    qweight = _payload(bits, length, seq_len)
    bias = torch.randn(qweight.shape[0], device="cuda", dtype=dtype)
    x = torch.randn(rows, qweight.shape[1], device="cuda", dtype=dtype)
    actual = triton_qtip_fused_linear(x, qweight, bias)
    padded = ((qweight.shape[1] + 63) // 64) * 64
    rotated = _apply_hadamard64(x, qweight.config, padded, dtype)
    weight = triton_dequantize_qtip_1mad_rotated(qweight, padded, dtype=dtype)
    expected = F.linear(rotated, weight, bias)
    expected_exact = F.linear(rotated.float(), weight.float(), bias.float()).to(dtype)
    assert torch.nn.functional.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0) >= 0.9999
    torch.testing.assert_close(
        actual.float(), expected_exact.float(),
        rtol=1e-2, atol=2e-2 if dtype is torch.bfloat16 else 1e-2,
    )


def test_fused_mode_validation_and_stats(monkeypatch):
    from library.quantization.qtip_triton import qtip_fused_inference_mode

    reset_qtip_fused_inference_stats()
    assert get_qtip_fused_inference_stats() == {"fused_calls": 0, "fallback_calls": 0}
    monkeypatch.setenv("DRAGON_QTIP_FUSED_INFERENCE", "invalid")
    with pytest.raises(ValueError, match="DRAGON_QTIP_FUSED_INFERENCE"):
        qtip_fused_inference_mode()


@pytest.mark.parametrize(
    ("mode", "bits", "rows", "expected"),
    [
        ("off", 4, 1, False),
        ("on", 3, 2048, True),
        ("auto", 4, 1, True),
        ("auto", 4, 128, True),
        ("auto", 4, 129, False),
        ("auto", 4, 2304, False),
        ("auto", 3, 16, False),
        ("auto", 2, 16, False),
    ],
)
def test_fused_mode_selection(mode, bits, rows, expected):
    from library.quantization.qtip_triton import _should_use_fused_qtip_inference

    qweight = SimpleNamespace(config=QtipConfig(bits=bits, L=max(bits, 8)))
    assert _should_use_fused_qtip_inference(torch.empty(rows, 1), qweight, mode) is expected


@requires_cuda
def test_fused_routing_guards_eval_grad_and_autocast(monkeypatch):
    qweight = _payload(4, 8, 64, n=16, k=64)
    module = QtipTritonLinear(qweight).cuda()
    monkeypatch.setenv("DRAGON_QTIP_FUSED_INFERENCE", "on")
    reset_qtip_fused_inference_stats()
    module.train()
    with torch.no_grad():
        module(torch.randn(2, 64, device="cuda", dtype=torch.bfloat16))
    assert get_qtip_fused_inference_stats()["fused_calls"] == 0
    module.eval()
    module(torch.randn(2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True))
    assert get_qtip_fused_inference_stats()["fused_calls"] == 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        module(torch.randn(2, 64, device="cuda", dtype=torch.float32))
    assert get_qtip_fused_inference_stats()["fused_calls"] == 1


@requires_cuda
def test_off_policy_falls_back(monkeypatch):
    qweight = _payload(3, 8, 64, n=24, k=73)
    module = QtipTritonLinear(qweight).cuda().eval()
    x = torch.randn(3, 73, device="cuda", dtype=torch.bfloat16)
    monkeypatch.setenv("DRAGON_QTIP_FUSED_INFERENCE", "off")
    reset_qtip_fused_inference_stats()
    with torch.no_grad():
        actual = module(x)
    assert get_qtip_fused_inference_stats()["fallback_calls"] == 1
    assert actual.shape == (3, 24)


@requires_cuda
@pytest.mark.parametrize("block_swap", [False, True])
def test_preview_lifecycle_enters_eval_and_restores_training(monkeypatch, block_swap):
    from library.training.preview_lifecycle import preview_lifecycle

    qweight = _payload(4, 8, 64, n=16, k=64)
    dit = torch.nn.Sequential(QtipTritonLinear(qweight, block_swap=block_swap)).cuda().train()
    monkeypatch.setenv("DRAGON_QTIP_FUSED_INFERENCE", "on")
    reset_qtip_fused_inference_stats()
    x = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        dit(x)
    assert get_qtip_fused_inference_stats()["fused_calls"] == 0
    assert dit.training
    with preview_lifecycle(dit, None):
        assert not dit.training
        with torch.no_grad():
            dit(x)
        assert get_qtip_fused_inference_stats()["fused_calls"] == 1
    assert dit.training
    with torch.no_grad():
        dit(x)
    assert get_qtip_fused_inference_stats()["fused_calls"] == 1
