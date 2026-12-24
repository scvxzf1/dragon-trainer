"""SM80+ CUDA extension regression tests for Jetfire INT8 and fused LoRA paths."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from library.quantization import (
    apply_jetfire_to_training_model,
    fused_gelu_quantize_block_int8_2d as fused_gelu_quant,
    fused_norm_mod_quantize_block_int8_2d as fused_norm_quant,
    jetfire_triton_linear,
    triton_block_int8_matmul as matmul,
    triton_quantize_block_int8_2d as quantize,
)
from library.quantization._jetfire_cuda_ops import (
    ensure_jetfire_cuda_loaded,
    is_jetfire_cuda_loaded,
)
from library.quantization.jetfire_fused_wiring import invoke_jetfire_prequantized
from library.quantization.jetfire_triton import jetfire_triton_linear_lora
from networks.lora_modules.lora import LoRAModule


pytestmark = pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 8,
    reason="Jetfire native CUDA extension requires an assigned SM80+ CUDA device",
)


def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float(
        ((actual.detach().float() - expected.detach().float()).norm()
        / expected.detach().float().norm().clamp_min(1e-12)).item()
    )


def test_cuda_ext_lazy_load_idempotent():
    """Verify native CUDA extension loads once and stays idempotent."""
    ext1 = ensure_jetfire_cuda_loaded()
    ext2 = ensure_jetfire_cuda_loaded()
    assert ext1 is not None
    assert ext2 is ext1
    assert is_jetfire_cuda_loaded() is True
    for attr in (
        "jf_quantize",
        "jf_gemm",
        "jf_lora_up_add",
        "jf_fused_gelu_quant",
        "jf_fused_gelu_bwd",
        "jf_fused_swiglu_quant",
        "jf_fused_swiglu_bwd",
        "jf_fused_situ_glu_quant",
        "jf_fused_situ_glu_bwd",
        "jf_norm_mod_fwd",
        "jf_norm_mod_bwd",
    ):
        assert hasattr(ext1, attr)


def test_disable_cuda_ext_env_keeps_triton_fallback():
    """Disabling the CUDA extension preserves the Triton fallback cleanly."""
    env = dict(os.environ, DRAGON_JETFIRE_DISABLE_CUDA_EXT="1")
    code = """
import torch
from library.quantization import (
    fused_gelu_quantize_block_int8_2d,
    jetfire_triton_linear,
)
from library.quantization._jetfire_cuda_ops import (
    ensure_jetfire_cuda_loaded,
    is_jetfire_cuda_loaded,
)

assert ensure_jetfire_cuda_loaded() is None
assert is_jetfire_cuda_loaded() is False
x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
w = torch.randn(96, 128, device="cuda", dtype=torch.bfloat16)
out, codes, scales = fused_gelu_quantize_block_int8_2d(x, approximate="tanh")
y = jetfire_triton_linear(out, w)
(gx,) = torch.autograd.grad(y.sum(), x)
assert y.shape == (64, 96) and codes.dtype == torch.int8 and gx.isfinite().all()
assert is_jetfire_cuda_loaded() is False
"""
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_rejected_cubin_preserves_triton_dispatch(tmp_path):
    bad_cubin = tmp_path / "incomplete.cubin"
    bad_cubin.write_bytes(b"invalid CUDA binary")
    code = """
import sys
import torch
from library.quantization import _jetfire_cuda_ops as ops
from library.quantization import jetfire_triton_linear, triton_quantize_block_int8_2d

ops._compile_cubin = lambda *args: sys.argv[1]
assert ops.ensure_jetfire_cuda_loaded() is None
assert 'cuModuleLoad' in ops._FAILED_REASON
x = torch.randn(64, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
w = triton_quantize_block_int8_2d(torch.randn_like(x))
y = jetfire_triton_linear(x, None, prequantized_weight=w, mode='bidirectional_int8')
assert torch.autograd.grad(y.sum(), x)[0].isfinite().all()
"""
    subprocess.run([sys.executable, "-c", code, str(bad_cubin)], check=True)


def test_amp_after_layer_norm_preserves_linear_dtype_and_gradients():
    torch.manual_seed(19)
    layer = torch.nn.Linear(128, 256, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    adapter = LoRAModule("amp", layer, 1.0, lora_dim=16, alpha=16).cuda()
    adapter.apply_to()
    net = torch.nn.Module()
    net.unet_loras = torch.nn.ModuleList([adapter])
    apply_jetfire_to_training_model(torch.nn.Sequential(layer), net, scope="all", pack_device="cuda")
    x = torch.randn(1, 129, 128, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        normalized = F.layer_norm(x, (128,))
        actual = layer(normalized)
        expected = layer(normalized.bfloat16())
        assert actual.dtype == adapter.org_forward(normalized).dtype == torch.bfloat16
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    dx, dw = torch.autograd.grad(actual.sum(), (x, adapter.lora_up.weight))
    assert dx.dtype == x.dtype and dx.isfinite().all() and dw.isfinite().all()
    assert adapter.org_forward(x).dtype == torch.float32


@pytest.mark.parametrize("dtype, factor", [(torch.bfloat16, 8.0), (torch.float16, 2048.0)])
def test_fp32_bias_cancels_dot_before_narrowing(dtype, factor):
    a = quantize(torch.ones(96, 32, device="cuda"))
    b = quantize(torch.full((128, 32), -factor, device="cuda"), scale_format="fp32")
    bias = torch.full((128,), 32 * factor + 1, device="cuda")
    actual = matmul(a, b, transpose_right=True, dtype=dtype, bias=bias)
    torch.testing.assert_close(actual, torch.ones_like(actual), rtol=0, atol=0)


@pytest.mark.parametrize("scale_format", ["e8m0", "fp32"])
def test_down_split_matches_full_grid(scale_format):
    torch.manual_seed(731)
    ext = ensure_jetfire_cuda_loaded()
    x = quantize(torch.randn(4200, 8192, device="cuda", dtype=torch.bfloat16), scale_format=scale_format)
    w = quantize(torch.randn(2048, 8192, device="cuda", dtype=torch.bfloat16))
    actual = matmul(x, w, transpose_right=True, dtype=torch.bfloat16)
    # A one-byte offset forces the generic kernel even for the same tile grid.
    scales = F.pad(w.scales.flatten(), (1, 0))[1:].view_as(w.scales)
    assert scales.is_contiguous() and scales.data_ptr() % 2 == 1
    full = ext.jf_gemm(
        x.codes, x.scales, w.codes, scales, None, 4200, 2048, 8192, scale_format == "e8m0", True, True, 0,
    )
    assert torch.equal(actual, full)


@pytest.mark.parametrize("rows,rank,with_bias,k,n", [
    (129, 8, True, 256, 384), (544, 16, False, 256, 384),
    (769, 0, False, 256, 384), (897, 7, True, 256, 384), (940, 0, True, 256, 384),
    (4097, 16, False, 256, 384), (4160, 16, False, 256, 384),
    (4180, 16, False, 256, 384), (4192, 0, False, 256, 384),
    (4180, 16, False, 3072, 3072), (4160, 0, False, 3072, 16384),
    (4160, 0, False, 8192, 3072), (4180, 0, False, 8192, 3072),
])
def test_sm86_partial_m_matches_full_tiles(rows, rank, with_bias, k, n):
    """Exercise 32/64/96-row tails in both odd and even groups, including MOSS lengths."""
    if torch.cuda.get_device_capability() != (8, 6):
        pytest.skip("SM86 tile dispatch")
    assert ensure_jetfire_cuda_loaded() is not None
    torch.manual_seed(731)
    options = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(rows, k, **options)
    weight = quantize(torch.randn(n, k, **options))
    bias = torch.randn(n, **options) if with_bias else None
    hidden = torch.randn(rows, rank, **options)
    up = torch.randn(n, rank, **options)
    dy = torch.randn(rows, n, **options)

    def project(padding):
        def pad(tensor):
            return F.pad(tensor, (0, 0, 0, padding))

        inputs = pad(x).requires_grad_()
        if rank:
            y = jetfire_triton_linear_lora(
                inputs, pad(hidden), up, bias, prequantized_weight=weight, mode="bidirectional_int8",
            )
        else:
            y = jetfire_triton_linear(
                inputs, None, bias, prequantized_weight=weight, mode="bidirectional_int8",
            )
        dx, = torch.autograd.grad(y, inputs, pad(dy))
        return y[:rows], dx[:rows]

    # Extra zero rows are only in the reference. Quantization blocks are 32 rows.
    actual = project(0)
    # Add zero rows so the last CTA no longer has an overlapping read window.
    full = project(4352 - rows if k >= 3072 else -rows % 128)
    torch.testing.assert_close(actual, full, rtol=0, atol=0)


@pytest.mark.parametrize("approximate", ["tanh", "none"])
def test_cuda_fused_gelu_quant_fwd_bwd_parity(approximate):
    """Native CUDA fused GeLU + quantize matches PyTorch forward, codes, and gradients."""
    ensure_jetfire_cuda_loaded()
    torch.manual_seed(11)
    x = torch.randn(3, 65, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()

    out, codes, scales = fused_gelu_quant(x, approximate=approximate)
    ref = F.gelu(x_ref.float(), approximate=approximate).bfloat16()
    packed = quantize(ref)

    assert _rel_err(out, ref) < 0.005
    assert torch.equal(codes, packed.codes) and torch.equal(scales, packed.scales)

    dy = torch.randn_like(out)
    (dx,) = torch.autograd.grad(out, x, dy)
    (dx_ref,) = torch.autograd.grad(ref, x_ref, dy)
    assert _rel_err(dx, dx_ref) < 0.01


@pytest.mark.parametrize("width", [2048, 4096, 4160, 257])
@pytest.mark.parametrize("is_layernorm", [False, True])
def test_cuda_norm_mod_fwd_bwd_and_1pass_parity(width, is_layernorm):
    """Native 1-pass (D<=4096) and fallback norm/mod backward paths match float32 reference."""
    ensure_jetfire_cuda_loaded()
    torch.manual_seed(29)
    bsz, seq = 2, 65
    x = (torch.randn(bsz, seq, width, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_()
    w = torch.randn(width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(width, device="cuda", dtype=torch.bfloat16, requires_grad=True) if is_layernorm else None
    sc = torch.randn(bsz, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sh = torch.randn(bsz, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    targets = (x, w, b, sc, sh) if is_layernorm else (x, w, sc, sh)
    out, codes, scales = fused_norm_quant(x, w, b, sc, sh, is_layernorm=is_layernorm, eps=1e-6)

    xf = x.float()
    if is_layernorm:
        norm_ref = F.layer_norm(xf, (width,), w.float(), b.float(), eps=1e-6)
    else:
        norm_ref = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6) * w.float()
    expected = (norm_ref * (1.0 + sc.float()[:, None, :]) + sh.float()[:, None, :]).bfloat16()
    packed = quantize(expected)

    assert _rel_err(out, expected) < 0.004
    assert torch.equal(codes, packed.codes) and torch.equal(scales, packed.scales)

    dy = torch.randn_like(out)
    grads = torch.autograd.grad(out, targets, dy)
    refs = torch.autograd.grad(expected, targets, dy)
    for g, r in zip(grads, refs, strict=True):
        assert _rel_err(g, r) < 0.015


@pytest.mark.parametrize("rank", [17, 32, 64])
def test_cuda_lora_up_add_any_ranks_and_grads(rank):
    """_lora_up_add_any matches base + F.linear(hidden, weight) and all gradients."""
    ensure_jetfire_cuda_loaded()
    torch.manual_seed(41)
    base = torch.randn(2, 65, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    hidden = torch.randn(2, 65, rank, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(1280, rank, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    actual = torch.ops.dragon_jetfire._lora_up_add_any.default(base, hidden, weight)
    expected = base + F.linear(hidden, weight)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    dy = torch.randn(2, 65, 2560, device="cuda", dtype=torch.bfloat16)[..., ::2]
    grads = torch.autograd.grad(actual, (base, hidden, weight), dy)
    refs = torch.autograd.grad(expected, (base, hidden, weight), dy)
    for g, r in zip(grads, refs, strict=True):
        assert _rel_err(g, r) < 0.005


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_cuda_fused_lora_epilogue_eager_and_compiled(with_bias, compiled):
    """Fused Jetfire+LoRA epilogue matches unpatched Linear+LoRA forward/backward."""
    ensure_jetfire_cuda_loaded()
    torch.manual_seed(73)
    in_dim, out_dim, rank = 256, 384, 32
    ref_linear = torch.nn.Linear(in_dim, out_dim, bias=with_bias, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    ref_lora = LoRAModule("ref_lora", ref_linear, 1.0, lora_dim=rank, alpha=16).cuda()
    ref_lora.apply_to()
    with torch.no_grad():
        ref_lora.lora_down.weight.normal_(std=0.04)
        ref_lora.lora_up.weight.normal_(std=0.04)

    jf_linear = torch.nn.Linear(in_dim, out_dim, bias=with_bias, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    jf_linear.load_state_dict(ref_linear.state_dict())
    jf_lora = LoRAModule("jf_lora", jf_linear, 1.0, lora_dim=rank, alpha=16).cuda()
    jf_lora.apply_to()
    with torch.no_grad():
        jf_lora.lora_down.weight.copy_(ref_lora.lora_down.weight)
        jf_lora.lora_up.weight.copy_(ref_lora.lora_up.weight)

    net = torch.nn.Module()
    net.unet_loras = torch.nn.ModuleList([jf_lora])
    apply_jetfire_to_training_model(torch.nn.Sequential(jf_linear), net, scope="all", pack_device="cuda")

    fn = (
        torch.compile(jf_linear, backend="inductor", fullgraph=False)
        if compiled
        else jf_linear
    )
    x = torch.randn(2, 65, in_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()

    y = fn(x)
    y_ref = ref_linear(x_ref)
    assert _rel_err(y, y_ref) < 0.03

    dy = torch.randn_like(y)
    grads = torch.autograd.grad(y, (x, jf_lora.lora_down.weight, jf_lora.lora_up.weight), dy)
    refs = torch.autograd.grad(y_ref, (x_ref, ref_lora.lora_down.weight, ref_lora.lora_up.weight), dy)
    for g, r in zip(grads, refs, strict=True):
        assert _rel_err(g, r) < 0.05


def test_cuda_prequantized_stacked_lora_parity():
    """Stacked rank-32 LoRAs with prequantized Jetfire producer use fused chain cleanly."""
    ensure_jetfire_cuda_loaded()
    torch.manual_seed(99)
    in_dim, out_dim, rank = 256, 384, 32
    ref_linear = torch.nn.Linear(in_dim, out_dim, bias=True, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    jf_linear = torch.nn.Linear(in_dim, out_dim, bias=True, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    jf_linear.load_state_dict(ref_linear.state_dict())

    ref_loras, jf_loras = [], []
    for idx in range(2):
        r_l = LoRAModule(f"r_{idx}", ref_linear, 1.0, lora_dim=rank, alpha=16).cuda()
        r_l.apply_to()
        j_l = LoRAModule(f"j_{idx}", jf_linear, 1.0, lora_dim=rank, alpha=16).cuda()
        j_l.apply_to()
        with torch.no_grad():
            r_l.lora_down.weight.normal_(std=0.03)
            r_l.lora_up.weight.normal_(std=0.03)
            j_l.lora_down.weight.copy_(r_l.lora_down.weight)
            j_l.lora_up.weight.copy_(r_l.lora_up.weight)
        ref_loras.append(r_l)
        jf_loras.append(j_l)

    net = torch.nn.Module()
    net.unet_loras = torch.nn.ModuleList(jf_loras)
    apply_jetfire_to_training_model(torch.nn.Sequential(jf_linear), net, scope="all", pack_device="cuda")

    x = torch.randn(2, 65, in_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    packed = quantize(x.detach())

    y_ref = ref_linear(x_ref)
    y_actual = invoke_jetfire_prequantized(jf_linear, x, packed.codes, packed.scales, "e8m0")
    assert _rel_err(y_actual, y_ref) < 0.03

    dy = torch.randn_like(y_ref)
    j_params = (x, jf_loras[0].lora_up.weight, jf_loras[1].lora_up.weight)
    r_params = (x_ref, ref_loras[0].lora_up.weight, ref_loras[1].lora_up.weight)
    for g, r in zip(torch.autograd.grad(y_actual, j_params, dy), torch.autograd.grad(y_ref, r_params, dy), strict=True):
        assert _rel_err(g, r) < 0.05
