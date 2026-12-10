"""Unit and numerical parity tests for opt-in MOSS Triton fusion kernels."""

from __future__ import annotations

import pytest
import torch

from library.models.moss_image.math import _Block, _RMSNorm, _situ
from library.models.moss_image.triton_ops import (
    build_span_sample_ids,
    fast_rms_norm,
    fused_rms_norm_mod,
    fused_situ_glu,
)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    denom = bf.norm().clamp_min(1e-12)
    return float((af - bf).norm() / denom)


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for MOSS Triton op tests")


def test_fused_situ_glu_fp32_and_bf16_fwd_bwd():
    _require_cuda()
    torch.manual_seed(42)
    x_fp32 = torch.randn((2, 512, 16384), device="cuda", dtype=torch.float32, requires_grad=True)
    x_ref = x_fp32.detach().clone().requires_grad_(True)
    dy_fp32 = torch.randn((2, 512, 8192), device="cuda", dtype=torch.float32)

    h_ref, g_ref = x_ref.chunk(2, -1)
    y_ref = _situ(h_ref, g_ref)
    y_ref.backward(dy_fp32)

    y_fused = fused_situ_glu(x_fp32)
    y_fused.backward(dy_fp32)

    assert torch.allclose(y_fused, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_fp32.grad, x_ref.grad, atol=1e-5, rtol=1e-5)

    # BF16 parity against FP32 reference (compare fused vs eager bf16)
    x_bf16 = x_ref.detach().to(torch.bfloat16).requires_grad_(True)
    x_bf16_eager = x_ref.detach().to(torch.bfloat16).requires_grad_(True)
    dy_bf16 = dy_fp32.to(torch.bfloat16)

    y_bf16_fused = fused_situ_glu(x_bf16)
    y_bf16_fused.backward(dy_bf16)

    hb, gb = x_bf16_eager.chunk(2, -1)
    y_bf16_eager = _situ(hb, gb)
    y_bf16_eager.backward(dy_bf16)

    rel_y_fused = _rel_l2(y_bf16_fused, y_ref)
    rel_y_eager = _rel_l2(y_bf16_eager, y_ref)
    rel_dx_fused = _rel_l2(x_bf16.grad, x_ref.grad)
    rel_dx_eager = _rel_l2(x_bf16_eager.grad, x_ref.grad)
    print(
        f"[situ_glu bf16 vs fp32] y_rel_l2: fused={rel_y_fused:.6e} eager={rel_y_eager:.6e} | "
        f"dx_rel_l2: fused={rel_dx_fused:.6e} eager={rel_dx_eager:.6e}"
    )
    assert rel_y_fused < 1e-2
    assert rel_dx_fused < 1e-2


@pytest.mark.parametrize("packed", [False, True])
def test_fused_rms_norm_mod_batched_and_packed_fwd_bwd(packed: bool):
    _require_cuda()
    torch.manual_seed(7)
    batch, seq_len, dim = 2, 512, 3072
    if packed:
        spans = ((0, 480), (480, 1024))
        x_shape = (1, 1024, dim)
        sample_ids = build_span_sample_ids(spans, torch.device("cuda"))
    else:
        spans = None
        x_shape = (batch, seq_len, dim)
        sample_ids = None

    x0 = torch.randn(x_shape, device="cuda", dtype=torch.float32)
    w0 = torch.randn((dim,), device="cuda", dtype=torch.float32)
    sc0 = torch.randn((batch, dim), device="cuda", dtype=torch.float32)
    sh0 = torch.randn((batch, dim), device="cuda", dtype=torch.float32)
    dy0 = torch.randn(x_shape, device="cuda", dtype=torch.float32)

    # Eager FP32 reference
    x_ref = x0.clone().requires_grad_(True)
    norm = _RMSNorm(dim).cuda()
    with torch.no_grad():
        norm.weight.copy_(w0)
    sc_ref = sc0.clone().requires_grad_(True)
    sh_ref = sh0.clone().requires_grad_(True)
    if packed:
        normed = norm(x_ref)
        y_ref = torch.cat(
            [normed[:, s:e] * (1 + sc_ref[i : i + 1, None]) + sh_ref[i : i + 1, None] for i, (s, e) in enumerate(spans)],
            dim=1,
        )
    else:
        y_ref = norm(x_ref) * (1 + sc_ref[:, None]) + sh_ref[:, None]
    y_ref.backward(dy0)

    # Fused FP32
    x_f = x0.clone().requires_grad_(True)
    w_f = w0.clone().requires_grad_(True)
    sc_f = sc0.clone().requires_grad_(True)
    sh_f = sh0.clone().requires_grad_(True)
    y_f = fused_rms_norm_mod(x_f, w_f, sc_f, sh_f, torch.float32, sample_ids=sample_ids)
    y_f.backward(dy0)

    assert torch.allclose(y_f, y_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(x_f.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(w_f.grad, norm.weight.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(sc_f.grad, sc_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(sh_f.grad, sh_ref.grad, atol=1e-4, rtol=1e-4)

    # BF16 parity on dx
    x_bf = x0.to(torch.bfloat16).requires_grad_(True)
    w_bf = w0.to(torch.bfloat16)
    sc_bf = sc0.to(torch.bfloat16)
    sh_bf = sh0.to(torch.bfloat16)
    dy_bf = dy0.to(torch.bfloat16)
    y_bf = fused_rms_norm_mod(x_bf, w_bf, sc_bf, sh_bf, torch.bfloat16, sample_ids=sample_ids)
    y_bf.backward(dy_bf)
    rel_y = _rel_l2(y_bf, y_ref)
    rel_dx = _rel_l2(x_bf.grad, x_ref.grad)
    print(f"[rms_norm_mod packed={packed} bf16 vs fp32] y_rel_l2={rel_y:.6e}, dx_rel_l2={rel_dx:.6e}")
    assert rel_y < 1e-2
    assert rel_dx < 1e-2


def test_fast_rms_norm_bf16_parity():
    _require_cuda()
    torch.manual_seed(11)
    x = torch.randn((2, 64, 24, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    norm = _RMSNorm(128).cuda().to(torch.bfloat16)
    dy = torch.randn_like(x)

    y_ref = norm(x_ref)
    y_ref.backward(dy)
    y_fast = fast_rms_norm(x, norm.weight)
    y_fast.backward(dy)
    assert _rel_l2(y_fast, y_ref) < 1e-2
    assert _rel_l2(x.grad, x_ref.grad) < 1e-2


@pytest.mark.parametrize("packed", [False, True])
def test_moss_block_eager_vs_fused_parity(monkeypatch, packed: bool):
    _require_cuda()
    torch.manual_seed(123)
    block = _Block(dim=3072, ffn_dim=8192, heads=24).cuda().to(torch.bfloat16)
    block.gradient_checkpointing = True
    # Only input requires grad during LoRA-style frozen-block test; check input grad parity
    for p in block.parameters():
        p.requires_grad_(False)

    if packed:
        spans = ((0, 128), (128, 256))
        x0 = torch.randn((1, 256, 3072), device="cuda", dtype=torch.bfloat16)
        rope = torch.randn((1, 256, 128), device="cuda", dtype=torch.bfloat16)
        mod = torch.randn((2, 6, 3072), device="cuda", dtype=torch.bfloat16)
    else:
        spans = None
        x0 = torch.randn((2, 128, 3072), device="cuda", dtype=torch.bfloat16)
        rope = torch.randn((1, 128, 128), device="cuda", dtype=torch.bfloat16)
        mod = torch.randn((2, 6, 3072), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x0)

    monkeypatch.setenv("MOSS_TRITON_FUSION", "0")
    x_eager = x0.clone().requires_grad_(True)
    y_eager = block(x_eager, rope, mod, spans=spans)
    y_eager.backward(dy)

    monkeypatch.setenv("MOSS_TRITON_FUSION", "1")
    x_fused = x0.clone().requires_grad_(True)
    y_fused = block(x_fused, rope, mod, spans=spans)
    y_fused.backward(dy)

    rel_y = _rel_l2(y_fused, y_eager)
    rel_dx = _rel_l2(x_fused.grad, x_eager.grad)
    print(f"[_Block packed={packed} bf16 fused vs eager] y_rel_l2={rel_y:.6e}, dx_rel_l2={rel_dx:.6e}")
    assert rel_y < 1e-2
    assert rel_dx < 1e-2
