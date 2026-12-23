"""Unit and numerical parity tests for opt-in MOSS Triton fusion kernels."""

from __future__ import annotations

from ast import literal_eval
from pathlib import Path
import re
from statistics import median

import pytest
import torch

import inference
from library.models.moss_image import math as moss_math
from library.models.moss_image.math import _Block, _RMSNorm, _RoPE, _situ
from library.models.moss_image.triton_ops import (
    MOSS_TRITON_FUSION_CHOICES,
    build_span_sample_ids,
    configure_moss_triton_fusion,
    fast_rms_norm,
    fused_rms_norm_mod,
    fused_situ_glu,
    moss_triton_fusion_mode,
    norm_fusion_enabled,
    normalize_moss_triton_fusion,
    set_moss_triton_fusion_mode,
    situ_fusion_enabled,
)
from library.ops import FrozenPackedLinear, set_dit_triton_fusion_mode
from library.training.cli_args import setup_parser
from library.training.compat_matrix import check_training_compat
from networks.lora_modules.lora import LoRAModule
from web.services.config import metadata, schema_gate
from web.services.config.compat_messages_zh import STATIC_COMPAT_MESSAGES_ZH


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    denom = bf.norm().clamp_min(1e-12)
    return float((af - bf).norm() / denom)


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for MOSS Triton op tests")


@pytest.fixture(autouse=True)
def _isolate_fusion_modes(monkeypatch):
    monkeypatch.delenv("DRAGON_DIT_TRITON_FUSION", raising=False)
    monkeypatch.delenv("MOSS_TRITON_FUSION", raising=False)
    set_dit_triton_fusion_mode(None)
    set_moss_triton_fusion_mode(None)
    yield
    set_dit_triton_fusion_mode(None)
    set_moss_triton_fusion_mode(None)


@pytest.mark.parametrize("global_mode,local_mode,expected", [
    ("act,rope", "off", (True, False)),
    ("norm,pack", "off", (False, True)),
    ("auto", "off", (True, True)),
    ("rope,pack", "off", (False, False)),
    ("all", "situ", (True, False)),
    ("act", "norm", (False, True)),
    ("pack", "all", (True, True)),
])
def test_moss_inherits_only_when_off(monkeypatch, global_mode, local_mode, expected):
    monkeypatch.setenv("DRAGON_DIT_TRITON_FUSION", global_mode)
    assert configure_moss_triton_fusion(local_mode) == local_mode
    assert (situ_fusion_enabled(), norm_fusion_enabled()) == expected


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("packed", [False, True])
def test_moss_attention_rope_and_residual_gradients(device, packed, monkeypatch):
    if device == "cuda":
        _require_cuda()
    torch.manual_seed(21)
    spans = ((0, 5), (5, 13)) if packed else None
    shape = (1, 13, 64) if packed else (2, 8, 64)
    rope = _RoPE(16, 10000).to(device)(2, 2, shape[1] - 4, device)
    inputs = tuple(torch.randn(shape, device=device, requires_grad=True) for _ in range(4))
    query, key, value, residual = inputs
    gate = torch.randn(2, 64, device=device, requires_grad=True)
    upstream = torch.randn_like(residual)
    ids = build_span_sample_ids(spans, residual.device) if packed else None
    if packed:
        expected = torch.cat([
            moss_math._attention(query[:, start:end], key[:, start:end], value[:, start:end],
                                 rope[:, start:end], 4) * gate[index]
            for index, (start, end) in enumerate(spans)
        ], dim=1) + residual
    else:
        expected = residual + moss_math._attention(query, key, value, rope, 4) * gate[:, None]
    expected_grads = torch.autograd.grad(expected, (*inputs, gate), upstream)

    def unexpected_eager(*args):
        pytest.fail("fused attention called eager _rotate")

    monkeypatch.setattr(moss_math, "_rotate", unexpected_eager)
    set_dit_triton_fusion_mode("rope,norm")
    if packed:
        out = moss_math._attention_packed(query, key, value, rope, 4, spans)
    else:
        out = moss_math._attention(query, key, value, rope, 4)
    actual = moss_math._residual(residual, out, gate, norm_fusion_enabled(), spans, ids)
    actual_grads = torch.autograd.grad(actual, (*inputs, gate), upstream)
    for result, reference in zip((actual, *actual_grads), (expected, *expected_grads)):
        torch.testing.assert_close(result, reference, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_moss_frozen_qkv_lora_gradients_and_keys(device):
    if device == "cuda":
        _require_cuda()
    torch.manual_seed(75)
    block = _Block(64, 128, 4).to(device).requires_grad_(False)
    source = torch.randn(2, 13, 64, device=device, requires_grad=True)
    set_dit_triton_fusion_mode("pack")
    block._qkv(source)
    adapters = torch.nn.ModuleList()
    for name in ("q", "k", "v"):
        adapter = LoRAModule(f"proj_{name}", block.proj[name], lora_dim=4, alpha=4)
        adapter.apply_to()
        torch.nn.init.normal_(adapter.lora_up.weight, std=0.1)
        adapters.append(adapter.to(device))
    original = tuple(adapters.parameters())
    keys = tuple(block.state_dict()), tuple(adapters.state_dict())
    upstream = tuple(torch.randn_like(source) for _ in range(3))
    set_dit_triton_fusion_mode("off")
    expected = block._qkv(source)
    expected_grads = torch.autograd.grad(expected, (source, *original), upstream)
    set_dit_triton_fusion_mode("pack")
    actual = block._qkv(source)
    actual_grads = torch.autograd.grad(actual, (source, *original), upstream)
    packed = block._packed_qkv()
    assert isinstance(packed, FrozenPackedLinear)
    assert packed is block._packed_qkv()
    assert tuple(chain[0] for chain in packed._lora_chains) == tuple(adapters)
    assert all(block.proj[name].weight.data_ptr() == part.data_ptr()
               for name, part in zip(("q", "k", "v"), packed.weight.chunk(3)))
    assert keys == (tuple(block.state_dict()), tuple(adapters.state_dict()))
    assert all(current is initial for current, initial in zip(adapters.parameters(), original))
    assert all(grad.isfinite().all() and grad.count_nonzero() for grad in actual_grads)
    for result, reference in zip((*actual, *actual_grads), (*expected, *expected_grads)):
        torch.testing.assert_close(result, reference, atol=2e-5, rtol=2e-5)


def test_moss_pack_respects_trainable_and_hooked_linears():
    block = _Block(32, 64, 2)
    set_dit_triton_fusion_mode("all")
    source = torch.randn(2, 5, 32)
    block._qkv(source)[2].sum().backward()
    assert block.proj["v"].weight.grad is not None
    block.requires_grad_(False)
    block._qkv(source)
    block.proj["v"].register_forward_hook(lambda module, args, out: torch.zeros_like(out))
    assert block._qkv(source)[2].count_nonzero() == 0


@pytest.mark.parametrize("mode", ["auto", "all"])
def test_moss_quantized_qkv_and_jetfire_norm_fallback(mode, monkeypatch):
    class QuantizedProjection(torch.nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.base = linear

        def forward(self, value):
            return self.base(value)

    block = _Block(32, 64, 2).requires_grad_(False)
    for name in ("q", "k", "v"):
        block.proj[name] = QuantizedProjection(block.proj[name])
    block._allow_qkv_pack = False
    set_dit_triton_fusion_mode(mode)
    configure_moss_triton_fusion("off")
    source = torch.randn(2, 5, 32)
    qkv = block._qkv(source)
    assert all(value.shape == source.shape for value in qkv)
    assert situ_fusion_enabled() and norm_fusion_enabled()

    residual = torch.randn_like(source)
    branch = torch.randn_like(source)
    gate = torch.randn(2, 32)
    scale, shift = torch.randn(2, 32), torch.randn(2, 32)
    calls = 0
    real_fused_norm = moss_math.fused_residual_gate_norm_mod

    def spy_fused_norm(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_fused_norm(*args, **kwargs)

    monkeypatch.setattr(moss_math, "fused_residual_gate_norm_mod", spy_fused_norm)

    def assert_ffn_input(target_block, expected_calls):
        actual_residual, actual_norm = target_block._ffn_input(
            residual, branch, gate, scale, shift, torch.float32,
            norm_fusion_enabled(), None, None,
        )
        assert calls == expected_calls
        expected_residual = residual + branch * gate[:, None]
        torch.testing.assert_close(actual_residual, expected_residual)
        torch.testing.assert_close(
            actual_norm, target_block.norm2(expected_residual) * (1 + scale[:, None]) + shift[:, None]
        )

    # Quantized projections and non-fused Jetfire still use fused_residual_gate_norm_mod.
    assert_ffn_input(block, 1)

    non_fused_jetfire = _Block(32, 64, 2).requires_grad_(False)
    non_fused_jetfire.proj["q"]._jetfire_base_forward = lambda value: value
    assert_ffn_input(non_fused_jetfire, 2)

    fused_jetfire = _Block(32, 64, 2).requires_grad_(False)
    fused_jetfire._jetfire_fused_enabled = True
    assert_ffn_input(fused_jetfire, 2)

    fused_qkv_only = _Block(32, 64, 2).requires_grad_(False)
    fused_qkv_only._jetfire_fused_enabled = True
    fused_qkv_only._jetfire_mlp_ok = False
    assert_ffn_input(fused_qkv_only, 3)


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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("layout", ["batched", "packed", "tuple"])
def test_moss_block_all_fusions_bf16(device, layout, monkeypatch):
    if device == "cuda":
        _require_cuda()
    torch.manual_seed(234)
    block = _Block(128, 256, 4).to(device, torch.bfloat16).requires_grad_(False)
    block.gradient_checkpointing = True
    block.q_norm.weight.uniform_(0.75, 1.25)
    block.k_norm.weight.uniform_(0.75, 1.25)
    block.norm2.weight.uniform_(0.75, 1.25).requires_grad_()
    rotary = _RoPE(32, 10000).to(device)
    ropes = tuple(rotary(3, 4, length, device).bfloat16() for length in (3, 7))
    spans = None if layout == "batched" else ((0, 15), (15, 34))
    rope = ropes[0] if spans is None else (ropes if layout == "tuple" else torch.cat(ropes, 1))
    shape = (2, 15, 128) if spans is None else (1, 34, 128)
    source = torch.randn(shape, device=device, dtype=torch.bfloat16, requires_grad=True)
    if layout == "batched":
        source = source.transpose(0, 1).contiguous().transpose(0, 1)
        block.proj["o"].register_forward_hook(
            lambda module, args, out: out.transpose(0, 1).contiguous().transpose(0, 1)
        )
    modulation = torch.randn(2, 6, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn_like(source)

    def run(mode):
        set_dit_triton_fusion_mode(mode)
        output = block(source, rope, modulation, spans=spans)
        return output, *torch.autograd.grad(output, (source, modulation, block.norm2.weight), upstream)

    expected = run("off")
    calls = []
    residual_modulate = moss_math.fused_residual_gate_norm_mod

    def record_gate(*args, sample_ids=None, **kwargs):
        calls.append(sample_ids)
        return residual_modulate(*args, sample_ids=sample_ids, **kwargs)

    monkeypatch.setattr(moss_math, "fused_residual_gate_norm_mod", record_gate)
    actual = run("all")
    assert len(calls) == (4 if layout == "tuple" else 2)
    assert all((ids is not None) == (layout == "packed") for ids in calls)
    errors = [_rel_l2(result, reference) for result, reference in zip(actual, expected)]
    print(f"[MOSS all {device} {layout}] relative L2 (output, input grad, modulation grad, norm2 grad)={errors}")
    assert all(result.dtype == torch.bfloat16 for result in actual)
    assert errors[0] < 0.01 and max(errors[1:]) < 0.02


@pytest.mark.parametrize("packed", [False, True])
def test_moss_norm_hooks_preserve_module_calls(packed):
    block = _Block(32, 64, 2)
    source = torch.randn(1 if packed else 2, 9, 32)
    rope = _RoPE(16, 10000)(2, 2, 5, "cpu")
    modulation = torch.randn(2, 6, 32)
    spans = ((0, 4), (4, 9)) if packed else None
    hooked = []
    for norm in (block.norm1, block.norm2):
        norm.register_forward_pre_hook(lambda module, args: hooked.append(module))
    set_moss_triton_fusion_mode("norm")
    block(source, rope, modulation, spans=spans)
    assert hooked == [block.norm1, block.norm2]


def test_moss_block_bf16_cuda_step_time():
    _require_cuda()
    torch.manual_seed(123)
    block = _Block(3072, 8192, 24).to("cuda", torch.bfloat16).requires_grad_(False)
    block.gradient_checkpointing = True
    source = torch.randn(2, 1024, 3072, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    rope = _RoPE(128, 10000).cuda()(30, 32, 64, "cuda").bfloat16()
    modulation = torch.randn(2, 6, 3072, device="cuda", dtype=torch.bfloat16)
    upstream = torch.randn_like(source)

    def step():
        source.grad = None
        block(source, rope, modulation).backward(upstream)

    modes = ("off", "all")
    for mode in modes:
        set_dit_triton_fusion_mode(mode)
        for _ in range(5):
            step()
        assert source.grad.isfinite().all()
    torch.cuda.synchronize()
    timings = {mode: [] for mode in modes}
    for mode in modes * 3:
        set_dit_triton_fusion_mode(mode)
        torch.cuda.reset_peak_memory_stats()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            step()
        end.record()
        end.synchronize()
        timings[mode].append(start.elapsed_time(end) / 10)
        print(f"[MOSS {mode}] peak allocated/reserved MiB: "
              f"{torch.cuda.max_memory_allocated() / 2**20:.1f}/{torch.cuda.max_memory_reserved() / 2**20:.1f}")
    for mode, samples in timings.items():
        print(f"[MOSS {mode}] ms/step={samples}, median={median(samples):.4f}")
        assert min(samples) > 0


def test_moss_triton_fusion_mode_resolution(monkeypatch):
    try:
        set_moss_triton_fusion_mode(None)
        monkeypatch.delenv("MOSS_TRITON_FUSION", raising=False)
        assert moss_triton_fusion_mode() == "off"
        assert not situ_fusion_enabled()
        assert not norm_fusion_enabled()

        assert normalize_moss_triton_fusion(True) == "all"
        assert normalize_moss_triton_fusion("1") == "all"
        assert normalize_moss_triton_fusion("on") == "all"
        assert normalize_moss_triton_fusion(False) == "off"
        assert normalize_moss_triton_fusion("0") == "off"
        assert normalize_moss_triton_fusion(None) == "off"

        monkeypatch.setenv("MOSS_TRITON_FUSION", "1")
        assert configure_moss_triton_fusion("off") == "all"
        assert moss_triton_fusion_mode() == "all"
        assert situ_fusion_enabled() and norm_fusion_enabled()

        monkeypatch.setenv("MOSS_TRITON_FUSION", "0")
        assert configure_moss_triton_fusion("situ") == "situ"
        assert moss_triton_fusion_mode() == "situ"
        assert situ_fusion_enabled() and not norm_fusion_enabled()

        assert configure_moss_triton_fusion("norm") == "norm"
        assert not situ_fusion_enabled() and norm_fusion_enabled()

        monkeypatch.setenv("MOSS_TRITON_FUSION", "bogus")
        set_moss_triton_fusion_mode(None)
        with pytest.raises(ValueError, match="MOSS_TRITON_FUSION"):
            moss_triton_fusion_mode()

        with pytest.raises(ValueError, match="moss_triton_fusion"):
            normalize_moss_triton_fusion("bogus")
    finally:
        set_moss_triton_fusion_mode(None)


def test_moss_triton_fusion_cli_and_compat_matrix():
    train_parser = setup_parser()
    assert train_parser.parse_args([]).moss_triton_fusion == "off"
    assert train_parser.parse_args(["--moss_triton_fusion", "all"]).moss_triton_fusion == "all"
    infer_base = ["--text_encoder", "te.safetensors", "--save_path", "out.png", "--prompt", "a cat"]
    assert inference.parse_args(infer_base).moss_triton_fusion == "off"
    assert inference.parse_args([*infer_base, "--moss_triton_fusion", "situ"]).moss_triton_fusion == "situ"

    base_moss = {
        "model_family": "moss_image",
        "mixed_precision": "bf16",
        "base_compute": "bf16",
        "network_module": "networks.lora_anima",
        "network_train_unet_only": True,
        "use_vae_cache": True,
        "use_text_cache": True,
        "gradient_checkpointing": True,
    }
    for mode in MOSS_TRITON_FUSION_CHOICES:
        res = check_training_compat({**base_moss, "moss_triton_fusion": mode})
        assert all(i.code not in {"invalid_moss_triton_fusion", "moss_triton_fusion_family"} for i in res.errors)

    res_jetfire = check_training_compat({**base_moss, "base_compute": "w8a8_jetfire", "moss_triton_fusion": "all"})
    assert all(i.code not in {"invalid_moss_triton_fusion", "moss_triton_fusion_family"} for i in res_jetfire.errors)

    for policy in ("strict", "warn", "allow"):
        bad_family = check_training_compat(
            {"model_family": "anima", "moss_triton_fusion": "all"},
            unverified_policy=policy,
        )
        assert "moss_triton_fusion_family" in {i.code for i in bad_family.errors}
        bad_value = check_training_compat(
            {**base_moss, "moss_triton_fusion": "bogus"},
            unverified_policy=policy,
        )
        assert "invalid_moss_triton_fusion" in {i.code for i in bad_value.errors}

    assert "invalid_moss_triton_fusion" in STATIC_COMPAT_MESSAGES_ZH
    assert "moss_triton_fusion_family" in STATIC_COMPAT_MESSAGES_ZH


def test_moss_triton_fusion_schema_and_webui_parity():
    schema = schema_gate.ensure_schema_populated()
    assert schema["moss_triton_fusion"].default == "off"
    assert tuple(schema["moss_triton_fusion"].choices) == MOSS_TRITON_FUSION_CHOICES

    for raw, expected in (("1", "all"), ("on", "all"), (True, "all"), ("0", "off"), ("false", "off"), (False, "off"), ("situ", "situ"), ("norm", "norm")):
        normalized, errors, _warnings = schema_gate.normalize_patch_values({"moss_triton_fusion": raw})
        assert not errors
        assert normalized["moss_triton_fusion"] == expected

    _normalized, bad_errors, _ = schema_gate.normalize_patch_values({"moss_triton_fusion": "invalid_mode"})
    assert bad_errors

    key = "moss_triton_fusion"
    assert key in metadata.FORM_GROUPS["Performance"]
    assert key in metadata.get_groups()["groups"]["Performance"]
    assert metadata.FIELD_HELP[key]["en"].strip()
    assert metadata.FIELD_HELP[key]["ko"].strip()

    domain = Path(__file__).resolve().parents[1] / "web/frontend-next/src/features/training-config/domain"
    catalog = (domain / "config-field-catalog.js").read_text(encoding="utf-8")
    labels = (domain / "labels-options.js").read_text(encoding="utf-8")
    summaries = (domain / "field-help-summary.js").read_text(encoding="utf-8")
    help_resources = (domain / "help/resources.js").read_text(encoding="utf-8")

    assert re.search(rf"^\s*'{key}',", catalog, re.MULTILINE)
    assert re.search(rf"^\s*{key}: '[^']+'", labels, re.MULTILINE)
    assert re.search(rf'^\s*"{key}": ".+"', summaries, re.MULTILINE)
    choices_match = re.search(rf"^\s*{key}: (\[[^\n]+\]),", labels, re.MULTILINE)
    assert choices_match is not None
    assert tuple(literal_eval(choices_match[1])) == MOSS_TRITON_FUSION_CHOICES
    help_entry = re.search(rf"^  {key}: \{{\n(.*?)^  \}},", help_resources, re.MULTILINE | re.DOTALL)
    assert help_entry is not None
    assert tuple(re.findall(r"\{\s*value: '([^']+)'", help_entry[1])) == MOSS_TRITON_FUSION_CHOICES
