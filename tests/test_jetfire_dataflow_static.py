"""Pure-CPU static tests for Jetfire INT8 producer dataflow & Roofline analyzer."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from library.quantization import jetfire_dataflow as jdf
from library.quantization.jetfire_autograd import jetfire_linear
from library.quantization.jetfire_block_int8 import quantize_block_int8_2d

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("scale_format", ["e8m0", "fp32"])
@pytest.mark.parametrize("mode", ["forward_int8_backward_bf16", "bidirectional_int8"])
@pytest.mark.parametrize("keep_raw_for_lora", [True, False])
def test_fused_rms_norm_mod_parity_with_unfused_jetfire(
    scale_format: str, mode: str, keep_raw_for_lora: bool
):
    torch.manual_seed(11)
    B, T, D, N = 2, 16, 64, 96
    x0 = torch.randn(B, T, D, dtype=torch.float32) * 0.8
    nw0 = torch.randn(D, dtype=torch.float32) * 0.5 + 1.0
    sc0 = torch.randn(B, 1, D, dtype=torch.float32) * 0.2
    sh0 = torch.randn(B, 1, D, dtype=torch.float32) * 0.1
    w_base = (torch.randn(N, D, dtype=torch.float32) * 0.25).detach()
    w_packed = quantize_block_int8_2d(w_base, scale_format=scale_format)
    bias = torch.randn(N, dtype=torch.float32) * 0.05

    # Reference unfused path using jetfire_linear on quantized/same weights
    x_ref = x0.clone().requires_grad_(True)
    nw_ref = nw0.clone().requires_grad_(True)
    sc_ref = sc0.clone().requires_grad_(True)
    sh_ref = sh0.clone().requires_grad_(True)
    y_ref_in = jdf.ref_rms_norm_mod(x_ref, nw_ref, sc_ref, sh_ref)
    out_ref = jetfire_linear(
        y_ref_in, w_base, bias, mode=mode, scale_format=scale_format, backward_scale_format="fp32"
    )
    if keep_raw_for_lora:
        la_ref = torch.randn(8, D, requires_grad=True)
        lb_ref = torch.randn(N, 8, requires_grad=True)
        out_ref = out_ref + F.linear(F.linear(y_ref_in, la_ref), lb_ref) * 0.5
    dy = torch.randn_like(out_ref)
    out_ref.backward(dy)

    # Fused producer + PreQuantizedBlockInt8 path
    x_f = x0.clone().requires_grad_(True)
    nw_f = nw0.clone().requires_grad_(True)
    sc_f = sc0.clone().requires_grad_(True)
    sh_f = sh0.clone().requires_grad_(True)
    prequant = jdf.ref_fused_rms_norm_mod_int8(
        x_f, nw_f, sc_f, sh_f, scale_format=scale_format, keep_raw_for_lora=keep_raw_for_lora
    )
    if keep_raw_for_lora:
        la_f = la_ref.detach().clone().requires_grad_(True)
        lb_f = lb_ref.detach().clone().requires_grad_(True)
        out_f = jdf.apply_lora_with_prequantized_base(
            prequant, w_packed, la_f, lb_f, scaling=0.5, bias=bias, mode=mode, backward_scale_format="fp32"
        )
    else:
        assert prequant.raw_fp is None
        out_f = jdf.jetfire_prequantized_linear(
            prequant, w_packed, bias=bias, mode=mode, backward_scale_format="fp32"
        )
    out_f.backward(dy)

    torch.testing.assert_close(out_f, out_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_f.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(nw_f.grad, nw_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sc_f.grad, sc_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sh_f.grad, sh_ref.grad, atol=1e-5, rtol=1e-5)
    if keep_raw_for_lora:
        torch.testing.assert_close(la_f.grad, la_ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(lb_f.grad, lb_ref.grad, atol=1e-5, rtol=1e-5)


def test_fused_situ_glu_and_swiglu_parity():
    torch.manual_seed(22)
    B, T, K = 1, 32, 64
    w_packed = quantize_block_int8_2d(torch.randn(64, K), scale_format="e8m0")

    # SiTU-GLU parity
    ug0 = torch.randn(B, T, 2 * K) * 2.5
    ug_ref = ug0.clone().requires_grad_(True)
    out_ref = jetfire_linear(
        jdf.ref_situ_glu(ug_ref),
        torch.zeros(64, K),  # placeholder overridden below via exact same packed ref
    )
    del out_ref
    # Compare against jetfire_prequantized_linear receiving dense Tensor
    ug_dense = ug0.clone().requires_grad_(True)
    y_dense = jdf.ref_situ_glu(ug_dense)
    out_dense = jdf.jetfire_prequantized_linear(y_dense, w_packed, mode="bidirectional_int8")
    dy = torch.randn_like(out_dense)
    out_dense.backward(dy)

    ug_fused = ug0.clone().requires_grad_(True)
    pre_situ = jdf.ref_fused_situ_glu_int8(ug_fused, scale_format="e8m0", keep_raw_for_lora=True)
    out_situ = jdf.jetfire_prequantized_linear(pre_situ, w_packed, mode="bidirectional_int8")
    out_situ.backward(dy)
    torch.testing.assert_close(out_situ, out_dense, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ug_fused.grad, ug_dense.grad, atol=1e-5, rtol=1e-5)

    # SwiGLU parity
    g0, u0 = torch.randn(B, T, K), torch.randn(B, T, K)
    g_dense, u_dense = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
    y_swi = F.silu(g_dense.float()) * u_dense.float()
    out_swi_ref = jdf.jetfire_prequantized_linear(y_swi, w_packed, mode="bidirectional_int8")
    out_swi_ref.backward(dy)

    g_fused, u_fused = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
    pre_swi = jdf.ref_fused_swiglu_int8(g_fused, u_fused, scale_format="e8m0", keep_raw_for_lora=False)
    out_swi = jdf.jetfire_prequantized_linear(pre_swi, w_packed, mode="bidirectional_int8")
    out_swi.backward(dy)
    torch.testing.assert_close(out_swi, out_swi_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_fused.grad, g_dense.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(u_fused.grad, u_dense.grad, atol=1e-5, rtol=1e-5)


def test_qkv_fanout_quantizes_once_instead_of_three_times(monkeypatch):
    torch.manual_seed(33)
    B, T, D = 2, 16, 64
    x0 = torch.randn(B, T, D)
    nw0 = torch.ones(D)
    sc0 = torch.randn(B, 1, D) * 0.1
    sh0 = torch.randn(B, 1, D) * 0.1

    bases = [torch.randn(D, D) * 0.3 for _ in range(3)]
    packed_bases = [quantize_block_int8_2d(w, scale_format="e8m0") for w in bases]
    loras = [(torch.randn(8, D) * 0.1, torch.randn(D, 8) * 0.1) for _ in range(3)]

    # Unfused baseline with 3 independent quantizations
    x_ref = x0.clone().requires_grad_(True)
    nw_ref = nw0.clone().requires_grad_(True)
    sc_ref = sc0.clone().requires_grad_(True)
    sh_ref = sh0.clone().requires_grad_(True)
    la_refs = [a.clone().requires_grad_(True) for a, _ in loras]
    lb_refs = [b.clone().requires_grad_(True) for _, b in loras]

    y_ref = jdf.ref_rms_norm_mod(x_ref, nw_ref, sc_ref, sh_ref)
    outs_ref = [
        jetfire_linear(y_ref, w, mode="bidirectional_int8", scale_format="e8m0", backward_scale_format="fp32")
        + F.linear(F.linear(y_ref, la), lb)
        for w, (la, lb) in zip(bases, zip(la_refs, lb_refs))
    ]
    loss_ref = sum((o * (idx + 1)).sum() for idx, o in enumerate(outs_ref))
    loss_ref.backward()

    # Count forward quantize_block_int8_2d calls on the fan-out path
    orig_quant = jdf.quantize_block_int8_2d
    fwd_quant_calls = 0

    def counted_quant(tensor, *, scale_format="fp32", block_size=32):
        nonlocal fwd_quant_calls
        fwd_quant_calls += 1
        return orig_quant(tensor, scale_format=scale_format, block_size=block_size)

    monkeypatch.setattr(jdf, "quantize_block_int8_2d", counted_quant)

    x_f = x0.clone().requires_grad_(True)
    nw_f = nw0.clone().requires_grad_(True)
    sc_f = sc0.clone().requires_grad_(True)
    sh_f = sh0.clone().requires_grad_(True)
    la_fs = [a.clone().requires_grad_(True) for a, _ in loras]
    lb_fs = [b.clone().requires_grad_(True) for _, b in loras]

    prequant = jdf.ref_fused_rms_norm_mod_int8(x_f, nw_f, sc_f, sh_f, scale_format="e8m0", keep_raw_for_lora=True)
    assert fwd_quant_calls == 1
    outs_f = [
        jdf.apply_lora_with_prequantized_base(
            prequant, pw, la, lb, mode="bidirectional_int8", backward_scale_format="fp32"
        )
        for pw, la, lb in zip(packed_bases, la_fs, lb_fs)
    ]
    # All 3 projections consumed the single PreQuantizedBlockInt8 without extra forward quant calls.
    assert fwd_quant_calls == 1
    loss_f = sum((o * (idx + 1)).sum() for idx, o in enumerate(outs_f))
    loss_f.backward()

    for o_f, o_r in zip(outs_f, outs_ref):
        torch.testing.assert_close(o_f, o_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_f.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(nw_f.grad, nw_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sc_f.grad, sc_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sh_f.grad, sh_ref.grad, atol=1e-5, rtol=1e-5)
    for la_f, la_r, lb_f, lb_r in zip(la_fs, la_refs, lb_fs, lb_refs):
        torch.testing.assert_close(la_f.grad, la_r.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(lb_f.grad, lb_r.grad, atol=1e-5, rtol=1e-5)


def test_non_multiple_32_tiny_grad_zero_and_outliers():
    torch.manual_seed(44)
    w_packed = quantize_block_int8_2d(torch.randn(64, 96) * 0.2, scale_format="e8m0")

    # 1. Non-multiple-of-32 rows (M=37, K=96) + tiny backward gradient (1e-8) with fp32 scale
    x = torch.randn(37, 96, requires_grad=True)
    pre = jdf.prequantize_shared_activation(x, scale_format="e8m0", keep_raw_for_lora=False)
    out = jdf.jetfire_prequantized_linear(pre, w_packed, mode="bidirectional_int8", backward_scale_format="fp32")
    out.backward(torch.ones_like(out) * 1e-8)
    assert out.shape == (37, 64)
    assert torch.isfinite(out).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert x.grad.abs().max() > 0

    # 2. Zero input tensor
    x_zero = torch.zeros(37, 96, requires_grad=True)
    pre_zero = jdf.prequantize_shared_activation(x_zero, scale_format="fp32", keep_raw_for_lora=True)
    out_zero = jdf.jetfire_prequantized_linear(pre_zero, w_packed, mode="bidirectional_int8", backward_scale_format="fp32")
    assert torch.count_nonzero(out_zero) == 0
    out_zero.sum().backward()
    assert torch.isfinite(x_zero.grad).all()

    # 3. 100x channel outlier does not poison other blocks or produce non-finite outputs
    x_out = torch.randn(32, 96)
    x_out[:, :32] *= 100.0
    x_out.requires_grad_(True)
    pre_out = jdf.prequantize_shared_activation(x_out, scale_format="e8m0", keep_raw_for_lora=False)
    out_outlier = jdf.jetfire_prequantized_linear(pre_out, w_packed, mode="bidirectional_int8", backward_scale_format="fp32")
    out_outlier.sum().backward()
    assert torch.isfinite(out_outlier).all()
    assert torch.isfinite(x_out.grad).all()


def test_static_roofline_analyzer_json_contract():
    script = REPO_ROOT / "scripts/quantization/analyze_jetfire_dataflow_static.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--format", "json"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    families = {item["family"]: item for item in payload["families"]}
    for expected in ("anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image_512", "moss_image_1024"):
        assert expected in families
        item = families[expected]
        m1 = item["regimes"]["M1_linear_dropin"]
        m2 = item["regimes"]["M2_fused_producer_fanout"]
        m3 = item["regimes"]["M3_widek_epilogue"]
        assert m2["extra_quant_hbm_gb"] < m1["extra_quant_hbm_gb"]
        assert m2["quant_launches"] < m1["quant_launches"]
        assert m3["linear_stack_ms"] < m2["linear_stack_ms"] < m1["linear_stack_ms"]
