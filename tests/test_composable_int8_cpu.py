"""CPU oracles and real LoRA call chains. No CUDA discovery, compilation or launches."""
from __future__ import annotations

import math
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import triton.language as tl
from torch import nn

from library.quantization.composable_int8 import BACKENDS, apply_composable_int8_to_model, apply_composable_int8_to_moss
from library.quantization.composable_int8 import _reference as ref
from library.quantization.composable_int8 import _linear, _producers, _tuning, quant, tilelang_gemm, triton_gemm
from library.quantization.composable_int8._linear import Options
from library.quantization.composable_int8._producers import _consume, norm, situ
from library.quantization.composable_int8._transpose import TransposeScratch, _transpose_kernel, transpose_int8
from library.quantization.composable_int8.quant import (
    fused_gelu_quant_rows,
    fused_layernorm_mod_quant_rows,
    fused_rmsnorm_quant_rows,
    fused_swiglu_quant_rows,
    quant_block32,
    quant_groupwise,
    quant_rows,
    quant_weight_groupwise,
    quant_weight_per_channel,
)
from library.quantization.composable_int8.triton_gemm import rowwise_tuner_candidates
from library.quantization.composable_int8.vendor_gemm import cublaslt_probe_and_bench
from networks.lora_modules.base import batch_cast_lora_weights
from networks.lora_modules.lora import LoRAModule


@pytest.fixture
def rng():
    return torch.Generator(device="cpu").manual_seed(7042)


def _assert_relative(actual, expected, limit=0.025):
    error = torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)
    assert error.item() < limit


def test_rowwise_forward_and_absorbed_dgrad(rng):
    x = torch.randn(17, 96, generator=rng)
    w = torch.randn(64, 96, generator=rng) * torch.linspace(0.03, 7, 64)[:, None]
    bias = torch.randn(64, generator=rng)
    dy = torch.randn(17, 64, generator=rng)
    a, sx = quant_rows(x)
    b, sw = quant_weight_per_channel(w)
    assert a.dtype == b.dtype == torch.int8 and sx.dtype == sw.dtype == torch.float32
    assert sx.shape == (17,) and sw.shape == (64,)
    y = (a.int() @ b.int().T).float() * sx[:, None] * sw + bias
    torch.testing.assert_close(y, (a * sx[:, None]) @ (b * sw[:, None]).T + bias, rtol=2e-5, atol=5e-5)
    _assert_relative(y, x @ w.T + bias)
    q, scales = quant_rows(dy, col_scale=sw)
    torch.testing.assert_close(scales, (dy * sw).abs().amax(1) / 127)
    dx = (q.int() @ b.int()).float() * scales[:, None]
    torch.testing.assert_close(dx, (q.float() * scales[:, None]) @ b.float(), rtol=2e-5, atol=5e-5)
    _assert_relative(dx, dy @ w)


@pytest.mark.parametrize("g", [32, 64, 128, 256])
def test_groupwise_reduction_axes(rng, g):
    x = torch.randn(7, 512, generator=rng)
    dy = torch.randn(7, 73, generator=rng)
    w = torch.randn(73, 512, generator=rng)
    w[:, :g] *= 0.0625
    a, sx = quant_groupwise(x, group_size=g)
    b, sw = quant_weight_groupwise(w, g)
    assert sx.shape == (7, 512 // g) and sw.shape == (73, 512 // g)
    parts, grads = [], []
    for i, (aa, bb) in enumerate(zip(a.split(g, 1), b.split(g, 1))):
        parts.append((aa.int() @ bb.int().T) * sx[:, i, None] * sw[:, i])
        grads.append((dy * sw[:, i]) @ bb.float())
    y, dx = sum(parts), torch.cat(grads, 1)
    xf, wf = a * sx.repeat_interleave(g, 1), b * sw.repeat_interleave(g, 1)
    torch.testing.assert_close(y, xf @ wf.T, rtol=3e-5, atol=4e-5)
    torch.testing.assert_close(dx, dy @ wf, rtol=3e-5, atol=1e-5)
    _assert_relative(y, x @ w.T)
    _assert_relative(dx, dy @ w)
    _assert_relative(ref.grouped_dx(dy, b, sw, g, False, 0), dx)


@pytest.mark.parametrize("group", [32, 64])
def test_sylvester_rotation_is_orthogonal_and_self_inverse(group, rng):
    x = torch.randn(5, 128, generator=rng)
    w = torch.randn(9, 128, generator=rng)
    h = torch.ones(1, 1)
    for _ in range(int(math.log2(group))):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    rotated = ref.hadamard(x, group)
    torch.testing.assert_close(rotated, (x.reshape(-1, group) @ (h / math.sqrt(group))).reshape_as(x))
    torch.testing.assert_close(ref.hadamard(rotated, group), x)
    torch.testing.assert_close(rotated @ ref.hadamard(w, group).T, x @ w.T, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(quant_rows(x, hadamard_group=group), quant_rows(rotated))


def _fwht_on_host(X, Y, Old, H: tl.constexpr):
    idx = tl.arange(0, 4)[:, None] * 128 + tl.arange(0, 128)[None, :]
    x = tl.load(X + idx)
    tl.store(Y + idx, triton_gemm._fwht_rows.fn(x, 4, 128, H))
    tl.store(Old + idx, quant._fwht.fn(x, 4 * 128, H))


@pytest.mark.parametrize("group", [0, 32, 64])
def test_fwht_rows_triton_cpu_interpreter(group, rng):
    from triton.runtime.interpreter import InterpretedFunction

    x = torch.randn(4, 128, generator=rng)
    x[0].zero_()
    x[0, 31::32] = torch.tensor([1., -2., 4., -8.])
    y, old = torch.empty_like(x), torch.empty_like(x)
    InterpretedFunction(_fwht_on_host)[(1,)](x, y, old, group)
    assert torch.equal(y, old)
    # Reference divides by sqrt(H), while both kernels multiply by its reciprocal.
    expected = ref.hadamard(x, group)
    assert torch.equal(y[0], expected[0])
    assert torch.equal(y.bfloat16(), expected.bfloat16())
    torch.testing.assert_close(y, expected, rtol=torch.finfo(torch.float32).eps if group == 32 else 0, atol=0)


@pytest.mark.parametrize("n,k", [(128, 64), (71, 133), (1, 17)])
def test_transpose_int8_cpu_and_triton_interpreter(n, k, rng):
    from triton.runtime.interpreter import InterpretedFunction

    w = torch.randint(-128, 128, (n, k), dtype=torch.int8, generator=rng)
    expected = w.t().contiguous()
    actual = transpose_int8(w)
    assert actual.data_ptr() != w.data_ptr() and torch.equal(actual, expected)
    out = torch.empty_like(expected)
    assert transpose_int8(w, out=out) is out and torch.equal(out, expected)
    out.zero_()
    InterpretedFunction(_transpose_kernel.fn)[((n + 63) // 64, (k + 63) // 64)](w, out, n, k, 64, 64)
    assert torch.equal(out, expected)
    out.zero_()
    InterpretedFunction(_transpose_kernel.fn)[((n + 31) // 32, (k + 255) // 256)](w, out, n, k, 32, 256)
    assert torch.equal(out, expected)
    with pytest.raises(ValueError, match="separate"):
        transpose_int8(w, out=w.view(k, n))


def test_transpose_scratch_reuse_and_exclusive_checkout(rng):
    pool = TransposeScratch()
    w = torch.randint(-128, 128, (71, 133), dtype=torch.int8, generator=rng)
    with pool.transpose(w[:1]) as first:
        assert torch.equal(first, w[:1].T)
    with pool.transpose(w) as wt:
        assert torch.equal(wt, w.T)
        ptr = wt.data_ptr()
    with pool.transpose(w[:32]) as small:
        assert small.data_ptr() == ptr and torch.equal(small, w[:32].T)
        with pool.transpose(-w) as other:
            assert other.data_ptr() != ptr and torch.equal(other, (-w).T)
        assert torch.equal(small, w[:32].T)


@pytest.mark.parametrize("pow2", [True, False])
def test_square_k32_has_shared_row_ranges_and_transposed_dgrad(rng, pow2):
    x = torch.randn(35, 96, generator=rng)
    w = torch.randn(64, 96, generator=rng)
    w[:32, :32] = 0
    dy = torch.randn(35, 64, generator=rng)
    a, sx = quant_block32(x, pow2=pow2)
    b, sw = quant_block32(w, pow2=pow2)
    d, sd = quant_block32(dy)
    assert sx.shape == sw.shape == (2, 3) and sw[0, 0] == 0
    if pow2:
        assert torch.equal(sx.log2(), sx.log2().round())
    wf = ref.dequantize(b, sw, True)
    y = ref.dequantize(a, sx, True) @ wf.T
    dx = ref.dequantize(d, sd, True) @ wf
    _assert_relative(y, x @ w.T, 0.04)
    _assert_relative(dx, dy @ w, 0.04)
    for i in range(3):
        dx_group = sum((d[:, j:j+32].int() @ b[j:j+32, i*32:i*32+32].int())
                       * sd[:, j//32].repeat_interleave(32)[:35, None] * sw[j//32, i] for j in (0, 32))
        torch.testing.assert_close(dx_group, dx[:, i*32:i*32+32], rtol=2e-5, atol=1e-5)


def test_single_launch_producer_formulas_and_strides(rng):
    up, gate = torch.randn(19, 256, generator=rng).mul_(12).chunk(2, 1)
    w = torch.randn(128, generator=rng)
    expected = 4 * (gate / 4).tanh() * gate.sigmoid() * (25 * (up / 25).tanh())
    torch.testing.assert_close(fused_swiglu_quant_rows(gate, up), quant_rows(expected))
    y = up * (up.square().mean(1, keepdim=True) + 1e-6).rsqrt() * w
    torch.testing.assert_close(fused_rmsnorm_quant_rows(up, w, 1e-6), quant_rows(y))


@pytest.mark.parametrize("h", [0, 32, 64])
def test_anima_adaln_and_exact_gelu_gradients(h, rng):
    from library.anima.models import GPT2FeedForward

    opt = Options("triton_rowwise", "scratch", True, 128, h, None)
    x = torch.randn(2, 3, 64, generator=rng, requires_grad=True)
    shift, scale, _ = torch.randn(2, 192, generator=rng, requires_grad=True).chunk(3, -1)
    dy = torch.randn(x.shape, generator=rng)
    ln = nn.LayerNorm(64, eps=1e-6, elementwise_affine=False)
    y, q, s = _producers._Norm.apply(x, None, scale, shift, None, torch.float32, opt, ln.eps)
    expected = ln(x) * (1 + scale[:, None]) + shift[:, None]
    torch.testing.assert_close(y, expected)
    assert not q.requires_grad and not s.requires_grad
    torch.testing.assert_close((q, s), quant_rows(expected.flatten(0, 1), hadamard_group=h))
    variables = (x, scale, shift)
    torch.testing.assert_close(torch.autograd.grad(y, variables, dy), torch.autograd.grad(expected, variables, dy))

    act = GPT2FeedForward(32, 64).activation
    assert act.approximate == "none"
    y, q, s = _producers._GELU.apply(x, opt)
    expected = act(x)
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close((q, s), quant_rows(expected.flatten(0, 1), hadamard_group=h))
    torch.testing.assert_close(torch.autograd.grad(y, x, dy), torch.autograd.grad(expected, x, dy))

    rows = x.detach().view(-1, 64)
    out = torch.empty_like(rows, dtype=torch.bfloat16)
    stats = torch.empty(6, 2)
    kwargs = dict(carrier=out, hadamard_group=h, stochastic=True, seed=-73)
    codes = fused_layernorm_mod_quant_rows(rows, scale.detach(), shift.detach(), ln.eps, stats=stats, **kwargs)
    torch.testing.assert_close(out, (ln(x) * (1 + scale[:, None]) + shift[:, None]).view_as(out).bfloat16())
    torch.testing.assert_close(stats[:, 0], (rows.var(1, unbiased=False) + ln.eps).rsqrt())
    torch.testing.assert_close(stats[:, 1], rows.mean(1))
    torch.testing.assert_close(codes, quant_rows(out, hadamard_group=h, stochastic=True, seed=-73))
    codes = fused_gelu_quant_rows(rows, **kwargs)
    torch.testing.assert_close(out, expected.view_as(out).bfloat16())
    torch.testing.assert_close(codes, quant_rows(out, hadamard_group=h, stochastic=True, seed=-73))


@pytest.mark.parametrize("gelu,h,k", [(False, 32, 96), (True, 64, 192)])
def test_anima_producer_triton_cpu_interpreter(gelu, h, k, rng, monkeypatch):
    from triton.runtime.interpreter import InterpretedFunction
    from library.ops import norm_mod

    # Run the actual row kernel, including masked lanes, strided AdaLN chunks and fast_hash.
    for module, names in ((quant, ("_fwht", "_round")), (tl, ("sum", "max")),
                          (norm_mod, ("_sample", "_norm_grad"))):
        for name in names:
            monkeypatch.setattr(module, name, InterpretedFunction(getattr(module, name).fn))
    x = torch.randn(6, k, generator=rng, requires_grad=True)
    dy = torch.randn(6, k, generator=rng)
    y, dx = torch.empty_like(x), torch.empty_like(x)
    q, s = torch.empty_like(x, dtype=torch.int8), torch.empty(6)
    shift, scale, _ = torch.randn(2, 3 * k, generator=rng).chunk(3, -1)
    stats = torch.empty(6, 2)
    block = 1 << (k - 1).bit_length()
    InterpretedFunction(quant._rows.fn)[(6,)](
        x.detach(), None, None, None, None if gelu else scale, None if gelu else shift,
        None, None if gelu else stats, y, q, s, -37, 1e-6, k, block, k, 0, 3, h, 0, 1, gelu, k * 3, k * 3,
    )
    if gelu:
        expected = nn.GELU()(x)
        InterpretedFunction(_producers._gelu_bwd.fn)[((x.numel() + 255) // 256,)](x.detach(), dy, dx, x.numel(), 256)
        torch.testing.assert_close(dx, torch.autograd.grad(expected, x, dy)[0])
    else:
        scale.requires_grad_()
        shift.requires_grad_()
        z = nn.LayerNorm(k, eps=1e-6, elementwise_affine=False)(x)
        expected = (z.view(2, 3, k) * (1 + scale[:, None]) + shift[:, None]).view_as(x)
        torch.testing.assert_close(stats[:, 0], (x.var(1, unbiased=False) + 1e-6).rsqrt())
        torch.testing.assert_close(stats[:, 1], x.mean(1))
        ds = torch.empty_like(x)
        InterpretedFunction(norm_mod._norm_mod_bwd_dx.fn)[(6,)](
            x.detach(), None, None, scale.detach().contiguous(), None, stats, dy, dx, None, None, ds,
            None, None, None, None, None, k, block, 3, False, 0., 1., False, False,
        )
        grads = dx, ds.view(2, 3, k).sum(1), dy.view(2, 3, k).sum(1)
        torch.testing.assert_close(grads, torch.autograd.grad(expected, (x, scale, shift), dy))
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close((q, s), quant_rows(y, hadamard_group=h, stochastic=True, seed=-37))


def test_rounding_floor_validation_and_empty_rows():
    zeros = torch.zeros(2, 64)
    q, s = quant_rows(zeros)
    assert not q.any() and torch.all(s == 1e-12 / 127)
    assert quant_groupwise(zeros[:0], group_size=64)[1].shape == (0, 1)
    v = torch.tensor([[127., -1.5, -.5, .5, 1.5]]).repeat(4096, 1)
    assert quant_rows(v)[0][0].tolist() == [127, -2, 0, 0, 2]
    a = quant_rows(v, stochastic=True, seed=9)[0]
    assert torch.equal(a, quant_rows(v, stochastic=True, seed=9)[0])
    assert not torch.equal(a, quant_rows(v, stochastic=True, seed=10)[0])
    torch.testing.assert_close(a.float().mean(0), v[0], rtol=0, atol=.035)
    with pytest.raises(ValueError, match="hadamard_group"):
        quant_rows(v, hadamard_group=32)
    with pytest.raises(ValueError, match="col_scale"):
        quant_rows(v, col_scale=s)
    with pytest.raises(ValueError, match="group_size"):
        quant_groupwise(v, group_size=128)


def _round_on_host(X, Y, seed, SR: tl.constexpr):
    offsets = tl.arange(0, 2048)
    tl.store(Y + offsets, quant._round.fn(tl.load(X + offsets), offsets, seed, SR))


def test_hash_sr_distribution_and_triton_cpu_interpreter():
    from triton.runtime.interpreter import InterpretedFunction

    values = torch.tensor([127., -126.75, -2.125, -.375, 0., .625, 1.25, 93.])
    rows = values.repeat(65536, 1)
    codes, _ = quant_rows(rows, stochastic=True, seed=-37)
    torch.testing.assert_close(codes.float().mean(0), values, atol=.008, rtol=0)
    assert torch.all((codes == values.floor()) | (codes == values.ceil()))
    assert torch.equal(codes, quant_rows(rows, stochastic=True, seed=2**32 - 37, sr_mode="fast_hash")[0])
    legacy = quant_rows(rows, stochastic=True, seed=9, sr_mode="philox")[0]
    torch.testing.assert_close(legacy.float().mean(0), values, atol=.008, rtol=0)
    assert not torch.equal(legacy, quant_rows(rows, stochastic=True, seed=9)[0])

    # Exercise the actual Triton integer operations on host arrays, without JIT or a device driver.
    out = torch.empty_like(codes[:256])
    InterpretedFunction(_round_on_host)[(1,)](rows[:256], out, -37, quant._sr_code(True, "fast_hash"))
    assert torch.equal(out, codes[:256])


class _Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.ModuleDict({name: nn.Linear(32, 32, bias=False)
                                   for name in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")})
        self._qkv_cache = object()
        self._allow_qkv_pack = True
        self.gradient_checkpointing = True
        self.retain_attention = True


def _model(layers):
    model = nn.Module()
    model.layers = nn.ModuleList(layers)
    model.text_embedder = nn.Module()
    model.text_embedder.blocks = nn.ModuleList([nn.Linear(32, 32)])
    model.final_linear_video = nn.Linear(32, 32)
    return model.requires_grad_(False)


def _attach(module, rank=4):
    adapter = LoRAModule("test", module, lora_dim=rank, alpha=rank)
    adapter.apply_to()
    return adapter


def test_all_252_loras_and_scope():
    model = _model(_Joint() for _ in range(42))
    layers = tuple(model.layers)
    adapters = [_attach(proj) for block in layers for proj in block.proj.values()]
    network = SimpleNamespace(unet_loras=adapters)
    result = apply_composable_int8_to_moss(model, network, pack_device="cpu", fuse_producers=True)
    assert result.layer_count == 252 and tuple(model.layers) == layers
    assert result.weight_bytes == result.wt_bytes == 252 * 32**2
    assert result.scale_bytes == 252 * 32 * 4 and result.pack_ms >= 0
    assert result.producers_fused == 0 and result.producers_skipped == len(result.producer_skip_reasons) == 126
    assert all("not a native MOSS joint block" in why for why in result.producer_skip_reasons)
    assert all(m.retain_attention and m.gradient_checkpointing and m._qkv_cache is None for m in layers)
    assert all(a.org_module_ref[0].forward.__self__ is a and a.org_module_ref[0].weight.is_meta for a in adapters)
    assert not model.text_embedder.blocks[0].weight.is_meta and not model.final_linear_video.weight.is_meta
    assert not any("_ci8" in key for key in model.state_dict())
    with pytest.raises(ValueError, match="already packed"):
        apply_composable_int8_to_moss(model, network, pack_device="cpu")


def _anima(context_dim=64):
    from library.anima.models import Anima

    return Anima(
        max_img_h=4, max_img_w=4, max_frames=1, in_channels=4, out_channels=4,
        patch_spatial=2, patch_temporal=1, concat_padding_mask=False, model_channels=32,
        num_heads=2, crossattn_emb_channels=context_dim, adaln_lora_dim=32, use_llm_adapter=False,
    ).requires_grad_(False)


def test_anima_28_blocks_without_moss_producers(rng):
    from networks.attention_dispatch import AttentionParams

    model = _anima()
    block = model.blocks[0]
    adapters = [_attach(layer) for layer in (block.self_attn.qkv_proj, block.cross_attn.kv_proj, block.mlp.layer2)]
    report = apply_composable_int8_to_model(
        model, SimpleNamespace(unet_loras=adapters), pack_device="cpu", wt_mode="scratch",
        fuse_producers=False, fuse_lora=True, hadamard_group=32,
    )
    assert apply_composable_int8_to_model is apply_composable_int8_to_moss
    assert report.layer_count == 28 * 7 and report.scratch_bytes == 32 * 128
    assert report.wt_bytes == report.producers_fused == report.producers_skipped == 0
    assert not block.adaln_up_mlp.weight.is_meta and not model.final_layer.linear.weight.is_meta
    x = torch.randn(1, 1, 3, 1, 32, generator=rng, requires_grad=True)
    text = torch.randn(1, 5, 64, generator=rng, requires_grad=True)
    emb = torch.randn(1, 1, 32, generator=rng)
    modulation = torch.randn(1, 1, 96, generator=rng)
    y = block(x, emb, text, AttentionParams("torch"), None, modulation)
    y.sum().backward()
    assert y.shape == x.shape and torch.isfinite(x.grad).all() and torch.isfinite(text.grad).all()
    assert all(a.lora_up.weight.grad is not None for a in adapters)


@torch.random.fork_rng(devices=[])
def test_anima_all_producers_checkpoint_replay_and_text_identity(monkeypatch, rng):
    from torch.utils.checkpoint import DefaultDeviceType
    from networks.attention_dispatch import AttentionParams
    from networks.lora_modules import base

    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")
    monkeypatch.delenv("DRAGON_ANIMA_BATCH_CAST", raising=False)
    torch.random.default_generator.manual_seed(42)
    # Give text and image the same channel count. Q and KV must still use different codes.
    model = _anima(context_dim=32).bfloat16()
    model.enable_gradient_checkpointing()
    model.enable_fp32_residual()
    consumers, adapters = {}, []
    for b in model.blocks:
        sites = (b.self_attn.qkv_proj, b.self_attn.output_proj, b.cross_attn.q_proj, b.cross_attn.kv_proj,
                 b.cross_attn.output_proj, b.mlp.layer1, b.mlp.layer2)
        for layer, name in zip(sites, ("qkv", "self_out", "q", "kv", "cross_out", "mlp_norm", "gelu")):
            consumers[layer] = name
            adapter = _attach(layer, rank=32)
            adapter._timestep_mask_active = False
            adapter.lora_up.weight.detach().normal_(std=.02, generator=rng)
            adapters.append(adapter)
    report = apply_composable_int8_to_model(
        model, SimpleNamespace(unet_loras=adapters), pack_device="cpu", wt_mode="scratch",
        fuse_producers=True, fuse_lora=True, hadamard_group=32, stochastic_dy=True,
    )
    assert report.layer_count == len(adapters) == 196
    assert report.producers_fused == 112 and report.producers_skipped == 0
    x = torch.randn(1, 1, 2, 2, 32, generator=rng, requires_grad=True)
    text = torch.randn(1, 512, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    emb = torch.randn(1, 1, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    mod = (torch.randn(1, 1, 96, generator=rng, dtype=torch.bfloat16) * .1).requires_grad_()
    inputs, refs, read = [], [], _linear._input

    def observe(layer, tensor, dtype=None):
        value, packed = read(layer, tensor, dtype)
        name = consumers[layer]
        inputs.append(name)
        assert value is tensor and value.dtype == dtype == torch.bfloat16
        assert (packed is not None) == (name in {"qkv", "q", "mlp_norm", "gelu"})
        assert base._LORA_BATCH_CAST.get() is not None
        if name == "kv":
            assert tensor is text and tensor.size(1) == 512
            assert _linear._prequant.get()[0] is not tensor
        if packed is not None:
            assert _linear._prequant.get()[0] is tensor
            refs.extend(map(weakref.ref, (tensor, *packed)))
        return value, packed

    monkeypatch.setattr(_linear, "_input", observe)
    y = x
    for block in model.blocks:
        y = block(y, emb, text, AttentionParams("torch"), None, mod)
        assert y.dtype == torch.float32 and _linear._prequant.get() is None
    order = ["qkv", "self_out", "q", "kv", "cross_out", "mlp_norm", "gelu"]
    assert inputs == order * 28
    loss = y.square().mean()
    loss.backward()
    assert inputs == order * 56
    assert _linear._prequant.get() is None and base._LORA_BATCH_CAST.get() is None
    assert all(ref() is None for ref in refs)
    for param in (x, text, emb, mod, *(p for a in adapters for p in a.parameters())):
        assert param.grad is not None and torch.isfinite(param.grad).all()
    assert text.grad[:, -1].abs().sum() > 0 and mod.grad.abs().sum() > 0


@pytest.mark.parametrize("use_adaln_lora", [True, False])
@torch.random.fork_rng(devices=[])
def test_anima_wrapped_block_matches_native_autograd(use_adaln_lora, rng):
    from library.anima.models import Block
    from networks.attention_dispatch import AttentionParams

    model = nn.Module()
    model.net = nn.Module()
    torch.random.default_generator.manual_seed(42)
    block = Block(32, 64, 2, use_adaln_lora=use_adaln_lora, adaln_lora_dim=32).requires_grad_(False)
    model.net.blocks = nn.ModuleList([block])
    adapter = _attach(block.mlp.layer2)
    adapter.lora_up.weight.detach().normal_(std=.02, generator=rng)
    report = apply_composable_int8_to_model(model, SimpleNamespace(unet_loras=[adapter]), pack_device="cpu",
                                            fuse_producers=True, fuse_lora=True, hadamard_group=32)
    assert report.producers_fused == 4
    x = torch.randn(2, 2, 2, 1, 32, generator=rng, requires_grad=True)
    emb = torch.randn(2, 2, 32, generator=rng, requires_grad=True)
    text = torch.randn(2, 5, 64, generator=rng, requires_grad=True)
    mod = torch.randn(2, 2, 96, generator=rng, requires_grad=True) if use_adaln_lora else None
    args = (x, emb, text, AttentionParams("torch"), None, mod)
    actual = block(*args)
    expected = Block._forward(block, *args)
    torch.testing.assert_close(actual, expected)
    dy = torch.randn(x.shape, generator=rng)
    variables = (x, emb, text, *adapter.parameters()) + ((mod,) if mod is not None else ())
    torch.testing.assert_close(torch.autograd.grad(actual, variables, dy), torch.autograd.grad(expected, variables, dy),
                               rtol=2e-5, atol=2e-5)


def test_anima_unsupported_producers_and_nested_swap_guards():
    from library.anima.models import Block

    model = nn.Module()
    model.net = nn.Module()
    model.net.blocks = nn.ModuleList([Block(32, 32, 2) for _ in range(3)]).requires_grad_(False)
    model.net.blocks_to_swap = 1
    model.net.offloader = SimpleNamespace(transfer_dtype="int8", _cpu_weight_masters=None)
    with pytest.raises(ValueError, match="block_swap_transfer_dtype=bf16"):
        apply_composable_int8_to_model(model, nn.Module(), pack_device="cpu", fuse_producers=True)
    assert not model.net.blocks[0].mlp.layer1.weight.is_meta
    model.net.offloader = SimpleNamespace(transfer_dtype="bf16", _cpu_weight_masters={"prepared": True})
    with pytest.raises(RuntimeError, match="before block swap prepares"):
        apply_composable_int8_to_model(model, nn.Module(), pack_device="cpu", fuse_producers=True)
    assert not model.net.blocks[0].mlp.layer1.weight.is_meta
    model.net.offloader = None
    model.net.blocks_to_swap = 0
    model.net.blocks[0].mlp.activation = nn.GELU(approximate="tanh")
    model.net.blocks[1].enable_mlp_layer1_checkpointing()
    model.net.blocks[2].layer_norm_mlp.register_forward_hook(lambda *args: None)
    report = apply_composable_int8_to_model(model, nn.Module(), pack_device="cpu", fuse_producers=True)
    assert report.producers_fused == 0 and report.producers_skipped == 12
    assert all("_forward" not in vars(b) for b in model.net.blocks)


def test_block_swap_managed_carriers_bias_and_weight_cache_parity(tmp_path, rng):
    from library.runtime.block_swap_payload import BlockSwapManagedTensor, block_swap_payload_residency

    layer_res = nn.Linear(64, 32, bias=True).requires_grad_(False)
    layer_sw = nn.Linear(64, 32, bias=True).requires_grad_(False)
    layer_sw.load_state_dict(layer_res.state_dict())

    model_res = _model([layer_res])
    model_sw = _model([layer_sw])
    model_sw.blocks_to_swap = 1
    model_sw.offloader = SimpleNamespace(transfer_dtype="bf16", _cpu_weight_masters=None)

    lora_res = _attach(layer_res)
    lora_sw = _attach(layer_sw)
    lora_res.lora_up.weight.detach().normal_(generator=rng)
    lora_sw.load_state_dict(lora_res.state_dict())

    cache_dir = tmp_path / "wcache"
    rep_res = apply_composable_int8_to_model(
        model_res, SimpleNamespace(unet_loras=[lora_res]),
        backend="triton_rowwise", wt_mode="scratch", hadamard_group=32,
        fuse_lora=True, pack_device="cpu", weight_cache_dir=str(cache_dir),
    )
    rep_sw = apply_composable_int8_to_model(
        model_sw, SimpleNamespace(unet_loras=[lora_sw]),
        backend="triton_rowwise", wt_mode="scratch", hadamard_group=32,
        fuse_lora=True, pack_device="cpu", weight_cache_dir=str(cache_dir),
    )
    assert rep_res.block_swap is False and rep_res.weight_cache_hit is False
    assert rep_sw.block_swap is True and rep_sw.weight_cache_hit is True
    assert hasattr(layer_sw, "_ci8_w") and layer_sw._ci8_w is None
    assert layer_sw.bias is None
    assert isinstance(layer_sw._modules["_ci8_w_payload"], BlockSwapManagedTensor)
    assert isinstance(layer_sw._modules["_ci8_scale_bits_payload"], BlockSwapManagedTensor)
    assert isinstance(layer_sw._modules["_ci8_bias_payload"], BlockSwapManagedTensor)
    # Managed payloads must not leak into state_dict().
    assert not any("_ci8_" in k for k in model_sw.state_dict().keys())
    residency = block_swap_payload_residency(model_sw)
    assert residency["total_tensors"] == 3
    assert residency["total_bytes"] == rep_sw.weight_bytes + rep_sw.scale_bytes + 32 * 4

    x1 = torch.randn((2, 8, 64), generator=rng, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = layer_res(x1)
    y2 = layer_sw(x2)
    torch.testing.assert_close(y1, y2, rtol=0.0, atol=0.0)
    dy = torch.randn(y1.shape, generator=rng)
    y1.backward(dy)
    y2.backward(dy)
    torch.testing.assert_close(x1.grad, x2.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(lora_res.lora_down.weight.grad, lora_sw.lora_down.weight.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(lora_res.lora_up.weight.grad, lora_sw.lora_up.weight.grad, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mode", ["none", "prepacked", "scratch"])
def test_backend_dispatch_lora_and_dx(backend, mode, rng):
    layer = nn.Linear(128, 64, bias=True)
    model = _model([layer])
    adapter = _attach(layer)
    adapter.lora_up.weight.detach().normal_(generator=rng)
    orig = layer.weight.detach().clone()
    report = apply_composable_int8_to_moss(model, SimpleNamespace(unet_loras=[adapter]), backend=backend,
                                           wt_mode=mode, group_size=64, pack_device="cpu")
    assert (report.backend, report.wt_mode) == (backend, mode)
    assert report.wt_bytes == (orig.numel() if mode == "prepacked" else 0)
    assert report.scratch_bytes == (orig.numel() if mode == "scratch" else 0)
    if mode == "prepacked":
        assert layer._ci8_wt.is_contiguous() and torch.equal(layer._ci8_wt, layer._ci8_w.T)
    else:
        assert layer._ci8_wt is None
    x = torch.randn(2, 7, 128, generator=rng, requires_grad=True)
    dy = torch.randn(2, 7, 64, generator=rng)
    y = layer(x)
    y.backward(dy)
    a, b = adapter.lora_down.weight, adapter.lora_up.weight
    delta = (x.detach() @ a.detach().T) @ b.detach().T
    _assert_relative(y.detach() - delta, x.detach() @ orig.T + layer.bias, 0.04)
    _assert_relative(x.grad - dy @ b.detach() @ a.detach(), dy @ orig, 0.04)
    torch.testing.assert_close(b.grad, dy.flatten(0, 1).T @ (x.detach() @ a.detach().T).flatten(0, 1))
    torch.testing.assert_close(a.grad, (dy @ b.detach()).flatten(0, 1).T @ x.detach().flatten(0, 1))
    bits = layer._ci8_scale_bits.clone()
    model.to(dtype=torch.bfloat16)
    assert torch.equal(bits, layer._ci8_scale_bits) and layer.weight.is_meta
    assert layer(x.detach().bfloat16()).dtype == torch.bfloat16


@pytest.mark.parametrize("rank,mode,rotation", [(1, "none", 0), (7, "prepacked", 32),
                                                (37, "none", 64), (64, "prepacked", 0),
                                                (7, "scratch", 32), (37, "scratch", 64)])
def test_fused_lora_matches_eager_lora_and_base(rank, mode, rotation, rng):
    layer = nn.Linear(64, 45)
    model = _model([layer])
    adapter = LoRAModule("test", layer, lora_dim=rank, alpha=rank / 2)
    adapter.apply_to()
    apply_composable_int8_to_moss(model, SimpleNamespace(unet_loras=[adapter]), wt_mode=mode,
                                  pack_device="cpu", hadamard_group=rotation, fuse_lora=True)
    assert layer.forward.__self__ is adapter and layer.forward == adapter.forward
    adapter.multiplier = -.75
    d, u = adapter.lora_down.weight, adapter.lora_up.weight
    u.detach().normal_(std=.2, generator=rng)
    x = torch.randn(3, 2, 64, generator=rng).transpose(0, 1).requires_grad_()
    dy = torch.randn(2, 3, 45, generator=rng)
    if rank == 7:
        adapter._timestep_mask = torch.randint(2, (2, 1, rank), generator=rng).float()
    actual = layer(x)
    assert type(actual.grad_fn).__name__ == "_FrozenLinearLoRABackward"
    h = adapter.lora_down(x) * adapter._timestep_mask
    eager = adapter.org_forward(x) + adapter.lora_up(h) * (adapter.multiplier * adapter.scale)
    torch.testing.assert_close(actual, eager, rtol=2e-6, atol=2e-6)
    grads = torch.autograd.grad(actual, (x, d, u), dy)
    expected = torch.autograd.grad(eager, (x, d, u), dy)
    torch.testing.assert_close(grads, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("master,need_x", [(torch.float32, True), (torch.bfloat16, True), (torch.float32, False)])
def test_fused_bf16_batch_cast_and_optional_dx(master, need_x, monkeypatch, rng):
    from library.quantization.composable_int8 import _linear

    layer = nn.Linear(32, 48, bias=False)
    model = _model([layer])
    adapter = _attach(layer).to(master)
    adapter._timestep_mask_active = False
    adapter.multiplier = .5
    d, u = adapter.lora_down.weight, adapter.lora_up.weight
    u.detach().normal_(generator=rng)
    apply_composable_int8_to_moss(model, SimpleNamespace(unet_loras=[adapter]), pack_device="cpu", fuse_lora=True)
    x = torch.randn(5, 32, dtype=torch.bfloat16, generator=rng, requires_grad=need_x)
    dy = torch.randn(5, 48, dtype=torch.bfloat16, generator=rng)
    with batch_cast_lora_weights([layer], torch.bfloat16):
        y = layer(x)
    assert type(y.grad_fn).__name__ == "_FrozenLinearLoRABackward"
    if not need_x:
        monkeypatch.setattr(_linear, "_backward", lambda *args: pytest.fail("unexpected base dX"))
    y.backward(dy)
    with torch.no_grad():
        db, ub = d.bfloat16(), u.bfloat16()
        h, dh = x @ db.T, (dy @ ub) * .5
        base = adapter.org_forward(x.float())
        expected = base + (h.float() @ ub.float().T) * .5
        torch.testing.assert_close(y, expected.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(d.grad, (dh.T @ x).to(master), rtol=0, atol=0)
        torch.testing.assert_close(u.grad, ((dy.T @ h) * .5).to(master), rtol=0, atol=0)
        if need_x:
            q, s = quant_rows(dy, col_scale=layer._ci8_scale_bits.view(torch.float32))
            base_dx = (q.float() @ layer._ci8_w.float()) * s[:, None]
            torch.testing.assert_close(x.grad, (base_dx + dh.float() @ db.float()).bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("skip", ["dropout", "rank_dropout", "module_dropout", "disabled", "rank", "backend"])
def test_fused_lora_fallback(skip, rng):
    layer = nn.Linear(32, 32)
    model = _model([layer])
    adapter = LoRAModule("test", layer, lora_dim=65 if skip == "rank" else 4)
    adapter.apply_to()
    backend = "triton_groupwise" if skip == "backend" else "triton_rowwise"
    apply_composable_int8_to_moss(model, SimpleNamespace(unet_loras=[adapter]), backend=backend,
                                  group_size=32 if skip == "backend" else 128,
                                  pack_device="cpu", fuse_lora=True)
    if "dropout" in skip:
        setattr(adapter, skip, .5)
    if skip == "disabled":
        adapter.enabled = False
    x = torch.randn(3, 32, generator=rng, requires_grad=True)
    assert type(layer(x).grad_fn).__name__ != "_FrozenLinearLoRABackward"


def test_shared_input_stacked_adapter_and_situ_grad(rng):
    layer = nn.Linear(64, 64, bias=False)
    model = _model([layer])
    inner, outer = _attach(layer), _attach(layer)
    apply_composable_int8_to_moss(model, SimpleNamespace(unet_loras=[outer]), pack_device="cpu", fuse_lora=True)
    assert outer.org_forward.__self__ is inner
    x = torch.randn(1, 3, 128, generator=rng, requires_grad=True)
    opt = Options("triton_rowwise", "prepacked", False, 128, 0, None)
    with _consume(*situ(x, opt)) as y:
        torch.testing.assert_close(layer(y), layer(y.clone()))
        layer(y).sum().backward()
    assert x.grad.abs().sum() > 0
    assert inner.lora_up.weight.grad.abs().sum() > 0 and outer.lora_up.weight.grad.abs().sum() > 0
    z = x.detach()[..., :64]
    mod = torch.randn(2, 6, 64, generator=rng)
    shift, scale = mod[:, 0], mod[:, 1]
    ids = torch.tensor([0, 1, 1], dtype=torch.int32)
    rms = nn.RMSNorm(64, eps=1e-6)
    y, q, s = norm(z, rms, scale, shift, ids, torch.float32, opt)
    torch.testing.assert_close(y, rms(z) * (1 + scale[ids]) + shift[ids])
    torch.testing.assert_close((q, s), quant_rows(y[0]))


def test_layout_and_packing_errors_precede_weight_release():
    model = _model([nn.Linear(128, 64), nn.Linear(96, 64)])
    for options, reason in (({"backend": "bad"}, "Unsupported backend"), ({"wt_mode": "bad"}, "wt_mode"),
                            ({"backend": "triton_groupwise"}, "grouping"), ({"hadamard_group": 64}, "grouping"),
                            ({"backend": "tilelang_k32", "hadamard_group": 32}, "Hadamard rotation"),
                            ({"sr_mode": "bad"}, "sr_mode")):
        with pytest.raises(ValueError, match=reason):
            apply_composable_int8_to_moss(model, nn.Module(), pack_device="cpu", **options)
        assert all(not layer.weight.is_meta for layer in model.layers)


def test_candidate_coverage_and_cpu_probe():
    pool = rowwise_tuner_candidates()
    assert len(set(pool)) >= 20 and len(tilelang_gemm._candidates(True)) >= 8
    for i, required in enumerate(({64, 128, 256}, {64, 128, 256}, {64, 128}, {4, 8}, {2, 3, 4, 5}, {4, 8})):
        assert {cfg[i] for cfg in pool} == required
    q, s = quant_rows(torch.ones(32, 64))
    result = cublaslt_probe_and_bench(q, q, s, s)
    assert not result["supported"] and "requires CUDA" in result["reason"]


def test_tuner_buckets_and_exact_override(monkeypatch):
    monkeypatch.delenv("SM86_COMP_TUNE_EXACT", raising=False)
    assert list(map(_tuning.bucket_m, (0, 1, 64, 65, 513, 1024, 1025, 4608, 4609))) == [
        64, 64, 64, 128, 1024, 1024, 1536, 4608, 5120,
    ]
    shapes = [(4200, 0), (4539, 32), (4547, 64), (4600, 32)]
    assert len({_tuning.tuning_shape(*s) for s in shapes}) == 1
    monkeypatch.setenv("SM86_COMP_TUNE_EXACT", "1")
    assert [_tuning.tuning_shape(*s) for s in shapes] == shapes


def test_sm86_candidate_filter_respects_backend_layout():
    key = ("triton_rowwise", "dx")
    assert _tuning._fits_sm86(key, (128, 192, 64, 8, 5, 4, 0))
    assert not _tuning._fits_sm86(key, (128, 256, 64, 8, 5, 4, 0))
    assert _tuning._fits_sm86(("triton_groupwise", "dx"), (128, 128, 128, 8, 4, 4))
    assert all(_tuning._fits_sm86(("tilelang",), cfg) for cfg in tilelang_gemm._candidates(False))


def test_sm86_rowwise_prior_and_tune_modes(monkeypatch, tmp_path):
    full = triton_gemm.rowwise_tuner_candidates()
    fast = triton_gemm.rowwise_fast_candidates()
    assert set(fast).issubset(set(full))
    for direction, m, n, k, mode in (
        ("fwd", 128, 3072, 3072, "none"),
        ("fwd", 4608, 3072, 3072, "none"),
        ("fwd", 4608, 16384, 3072, "none"),
        ("fwd", 4608, 3072, 8192, "none"),
        ("fwd", 4608, 4096, 12288, "none"),
        ("dx", 4608, 3072, 3072, "prepacked"),
        ("dx", 4608, 3072, 16384, "prepacked"),
        ("dx", 4608, 4096, 12288, "prepacked"),
        ("dx", 4608, 8192, 3072, "prepacked"),
        ("dx", 4608, 3072, 16384, "none"),
    ):
        cfg = _tuning.sm86_rowwise_prior(direction, m, n, k, mode)
        assert cfg in fast and _tuning._fits_sm86(("triton_rowwise", direction), cfg)

    monkeypatch.setenv("SM86_COMP_TUNE_MODE", "bad_mode")
    with pytest.raises(ValueError, match="SM86_COMP_TUNE_MODE"):
        _tuning.tune_mode()

    monkeypatch.setattr(_tuning, "_hardware", lambda _dev: ("RTX 3080 Ti", 86, 82))
    monkeypatch.setattr(_tuning, "_WINNERS", {})
    key = ("triton_rowwise", "dx", 4608, 3072, 16384, "prepacked", None, "torch.float32", None)
    x = torch.zeros((4, 4), dtype=torch.int8)
    launched: list[tuple[int, ...]] = []

    monkeypatch.setenv("SM86_COMP_TUNE_MODE", "prior")
    monkeypatch.setattr(_tuning, "_time", lambda _fn: pytest.fail("prior mode must not benchmark"))
    _tuning.tune(x, key, full, launched.append, str(tmp_path), fast_candidates=fast)
    assert launched == [(128, 128, 128, 8, 3, 4, 0)]
    assert not list(tmp_path.glob("composable-*.json"))

    # Fast mode searches only the curated shortlist and persists the winner, which prior then honors.
    monkeypatch.setenv("SM86_COMP_TUNE_MODE", "fast")
    timed: list[tuple[int, ...]] = []
    preferred = (128, 128, 64, 4, 3, 8, 0)

    def fake_time(fn):
        before = len(launched)
        fn()
        cfg = launched[before]
        timed.append(cfg)
        return 0.5 if cfg == preferred else 1.5

    monkeypatch.setattr(_tuning, "_time", fake_time)
    _tuning.tune(x, key, full, launched.append, str(tmp_path), fast_candidates=fast)
    assert set(timed) == set(fast) and launched[-1] == preferred
    assert len(list(tmp_path.glob("composable-*.json"))) == 1

    # Fresh process in prior mode picks up the persisted disk winner without benchmarking.
    monkeypatch.setattr(_tuning, "_WINNERS", {})
    monkeypatch.setenv("SM86_COMP_TUNE_MODE", "prior")
    monkeypatch.setattr(_tuning, "_time", lambda _fn: pytest.fail("cached disk winner must not benchmark"))
    launched.clear()
    _tuning.tune(x, key, full, launched.append, str(tmp_path), fast_candidates=fast)
    assert launched == [preferred]

    # Non-SM86 hardware has no SM86 prior and falls back to fast_candidates cleanly.
    monkeypatch.setattr(_tuning, "_WINNERS", {})
    monkeypatch.setattr(_tuning, "_hardware", lambda _dev: ("RTX 4090", 89, 128))
    timed.clear()
    monkeypatch.setattr(_tuning, "_time", fake_time)
    _tuning.tune(x, key, full, launched.append, str(tmp_path), fast_candidates=fast)
    assert set(timed) == set(fast) and launched[-1] == preferred

    # SM75 filters out tiles exceeding its 64 KiB opt-in shared memory budget.
    monkeypatch.setattr(_tuning, "_WINNERS", {})
    monkeypatch.setattr(_tuning, "_hardware", lambda _dev: ("Tesla T10", 75, 56))
    timed.clear()
    _tuning.tune(x, key, full, launched.append, str(tmp_path), fast_candidates=fast)
    expected_sm75 = {c for c in fast if _tuning._fits_sm(75, key, c)}
    assert set(timed) == expected_sm75 and len(expected_sm75) < len(fast) and launched[-1] == preferred


def test_retained_cache_lifetime_and_producer_sharing_on_replay(monkeypatch, rng):
    from torch.utils.checkpoint import DefaultDeviceType, checkpoint
    from library.models.moss_image import retain_attention
    from library.models.moss_image.math import _Block
    from library.quantization.composable_int8._moss_block import _ReplayPythonRng, _run

    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")
    block = _Block(32, 64, 4).bfloat16()
    model = _model([block])
    adapters = [_attach(layer) for layer in block.proj.values()]
    report = apply_composable_int8_to_moss(model, SimpleNamespace(unet_loras=adapters), pack_device="cpu",
                                          fuse_lora=True, fuse_producers=True)
    assert report.producers_fused == 3
    opt = Options("triton_rowwise", "prepacked", False, 128, 0, None, fuse_lora=True)
    pack, packs, cached, projections = Options.pack, [], [], []

    def count_pack(self, rows):
        packs.append(rows.size(1))
        return pack(self, rows)

    def cpu_fwd(q, k, v, *, mode):
        projections.extend(map(weakref.ref, (q, k, v)))
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return out.transpose(1, 2), lse, None, mode

    def cpu_bwd(grad, q, k, v, out, lse, extra, mode):
        grads = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
            *(t.transpose(1, 2) for t in (grad, q, k, v, out)), lse, 0., False)
        return tuple(g.transpose(1, 2) for g in grads)

    monkeypatch.setattr(Options, "pack", count_pack)
    monkeypatch.setattr(retain_attention, "_attn_fwd_with_lse", cpu_fwd)
    monkeypatch.setattr(retain_attention, "_attn_bwd_with_lse", cpu_bwd)

    def step(x):
        cache = []
        rope = torch.randn(1, 5, 8, generator=rng)
        mod = torch.randn(1, 6, 32, generator=rng, dtype=x.dtype)

        def run(t, positions, modulation):
            return _run(block, opt, t, positions, modulation, None, None, None, cache)

        loss = checkpoint(run, x, rope, mod, use_reentrant=False,
                          context_fn=lambda: (nullcontext(), _ReplayPythonRng())).sum()
        cached.extend(map(weakref.ref, cache[0][:2]))
        return loss

    x = torch.randn(1, 5, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    loss = step(x)
    # Exactly norm1, unshared attention output, norm2, SiTU. No repacking at any of five consumers.
    assert packs == [32, 32, 32, 64]
    assert all(t() is None for t in projections)
    loss.backward(retain_graph=True)
    assert all(t() is not None for t in cached)
    grad = x.grad.clone()
    x.grad = None
    loss.backward()
    torch.testing.assert_close(x.grad, grad)
    assert len(projections) == 3  # one attention forward across both replays
    assert packs == [32, 32, 32, 64] * 3
    assert all(a.lora_up.weight.grad is not None for a in adapters)
    # The caller still owns loss when starting the next forward.
    assert all(t() is None for t in cached)


def test_resolve_backend_auto(monkeypatch):
    from library.quantization.composable_int8 import _cublaslt, resolve_backend

    assert resolve_backend("auto", "cpu") == "triton_rowwise"
    assert resolve_backend("int_mm", "cpu") == "int_mm"
    with pytest.raises(ValueError, match="Unsupported backend"):
        resolve_backend("nonexistent", "cpu")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 6))
    assert resolve_backend("auto", "cuda:0") == "triton_rowwise"

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (7, 5))
    monkeypatch.setattr(_cublaslt, "_load", lambda: object())
    assert resolve_backend("auto", "cuda:0") == "cublaslt_int8"
    monkeypatch.setattr(_cublaslt, "_load", lambda: (_ for _ in ()).throw(OSError("missing")))
    assert resolve_backend("auto", "cuda:0") == "int_mm"

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (7, 0))
    with pytest.raises(ValueError, match="SM75\\+"):
        resolve_backend("auto", "cuda:0")


def test_persistent_weight_cache_hit_miss_and_invalidation(monkeypatch, tmp_path, rng):
    def make_pair(seed_offset=0, dtype=torch.bfloat16):
        g = torch.Generator(device="cpu").manual_seed(1234 + seed_offset)
        l1 = nn.Linear(64, 32, bias=False).to(dtype)
        l2 = nn.Linear(32, 64, bias=False).to(dtype)
        with torch.no_grad():
            l1.weight.copy_(torch.randn(32, 64, generator=g).to(dtype))
            l2.weight.copy_(torch.randn(64, 32, generator=g).to(dtype))
        m = _model([l1, l2])
        ads = [_attach(l1), _attach(l2)]
        return m, ads, (l1, l2)

    cache_dir = tmp_path / "wcache"
    m1, ads1, (l1a, l2a) = make_pair(0, dtype=torch.bfloat16)
    s1 = apply_composable_int8_to_model(
        m1, SimpleNamespace(unet_loras=ads1), backend="auto", wt_mode="scratch",
        hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir),
    )
    assert s1.backend == "triton_rowwise" and not s1.weight_cache_hit
    bf16_slots = list(cache_dir.glob("*/rowwise-h32-bf16-v2"))
    assert len(bf16_slots) == 1
    slot = bf16_slots[0]
    assert (slot / "manifest.json").is_file()
    assert (slot / "weights_int8.safetensors").is_file()
    assert (slot / "scales_fp32.safetensors").is_file()

    # Exact hit: must not invoke Options.pack and must produce bit-identical buffers.
    m2, ads2, (l1b, l2b) = make_pair(0, dtype=torch.bfloat16)
    orig_pack = Options.pack
    monkeypatch.setattr(Options, "pack", lambda *_a, **_kw: pytest.fail("cache hit must skip pack"))
    s2 = apply_composable_int8_to_model(
        m2, SimpleNamespace(unet_loras=ads2), backend="auto", wt_mode="scratch",
        hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir),
    )
    assert s2.weight_cache_hit
    assert torch.equal(l1a._ci8_w, l1b._ci8_w) and torch.equal(l1a._ci8_scale_bits, l1b._ci8_scale_bits)
    assert torch.equal(l2a._ci8_w, l2b._ci8_w) and torch.equal(l2a._ci8_scale_bits, l2b._ci8_scale_bits)

    # Weight mutation invalidates cache cleanly.
    monkeypatch.setattr(Options, "pack", orig_pack)
    m3, ads3, _ = make_pair(99, dtype=torch.bfloat16)
    s3 = apply_composable_int8_to_model(
        m3, SimpleNamespace(unet_loras=ads3), backend="auto", wt_mode="scratch",
        hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir),
    )
    assert not s3.weight_cache_hit

    # Quant contract change (H=0 vs H=32) invalidates cache cleanly.
    m4, ads4, _ = make_pair(99, dtype=torch.bfloat16)
    s4 = apply_composable_int8_to_model(
        m4, SimpleNamespace(unet_loras=ads4), backend="auto", wt_mode="scratch",
        hadamard_group=0, pack_device="cpu", weight_cache_dir=str(cache_dir),
    )
    assert not s4.weight_cache_hit

    # Corrupt manifest degrades cleanly to miss and self-heals.
    h0_slot = next(cache_dir.glob("*/rowwise-h0-bf16-v2"))
    (h0_slot / "manifest.json").write_text("{corrupt")
    m5, ads5, _ = make_pair(99, dtype=torch.bfloat16)
    s5 = apply_composable_int8_to_model(
        m5, SimpleNamespace(unet_loras=ads5), backend="auto", wt_mode="scratch",
        hadamard_group=0, pack_device="cpu", weight_cache_dir=str(cache_dir),
    )
    assert not s5.weight_cache_hit
    # Self-healed slot hits on the subsequent load.
    m6, ads6, _ = make_pair(99, dtype=torch.bfloat16)
    s6 = apply_composable_int8_to_model(
        m6, SimpleNamespace(unet_loras=ads6), backend="auto", wt_mode="scratch",
        hadamard_group=0, pack_device="cpu", weight_cache_dir=str(cache_dir),
    )
    assert s6.weight_cache_hit


def test_weight_cache_v2_full_byte_fingerprint_and_interior_mutation(tmp_path):
    from library.quantization.composable_int8._weight_cache import compute_weight_fingerprint

    g = torch.Generator(device="cpu").manual_seed(9001)
    layer = nn.Linear(3072, 3072, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(3072, 3072, generator=g).to(torch.bfloat16))
    key_base = compute_weight_fingerprint([("blocks.0.attn.q", layer)], hadamard_group=32, group=0, square=False)

    # Exact reviewer reproduction: mutate only element flat[100] (outside head-64/mid-64/tail-64).
    with torch.no_grad():
        layer.weight.view(-1)[100] += 1.0
    key_mut = compute_weight_fingerprint([("blocks.0.attn.q", layer)], hadamard_group=32, group=0, square=False)
    assert key_mut.model_id != key_base.model_id
    assert key_mut.full_digest != key_base.full_digest

    # End-to-end cache miss on interior mutation.
    cache_dir = tmp_path / "interior"
    l1 = nn.Linear(3072, 64, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        l1.weight.copy_(torch.randn(64, 3072, generator=torch.Generator().manual_seed(77)).to(torch.bfloat16))
    snap = l1.weight.detach().clone()
    m1 = _model([l1])
    s1 = apply_composable_int8_to_model(
        m1, SimpleNamespace(unet_loras=[_attach(l1)]), backend="auto", wt_mode="scratch",
        hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir),
    )
    assert not s1.weight_cache_hit

    l2 = nn.Linear(3072, 64, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        l2.weight.copy_(snap)
        l2.weight.view(-1)[100] += 2.0
    m2 = _model([l2])
    s2 = apply_composable_int8_to_model(
        m2, SimpleNamespace(unet_loras=[_attach(l2)]), backend="auto", wt_mode="scratch",
        hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir),
    )
    assert not s2.weight_cache_hit


def test_weight_cache_v2_bf16_fp16_auto_isolation(tmp_path):
    cache_dir = tmp_path / "shared_root"

    def make_linear(dtype):
        g = torch.Generator(device="cpu").manual_seed(555)
        l = nn.Linear(64, 32, bias=False).to(dtype)
        with torch.no_grad():
            l.weight.copy_(torch.randn(32, 64, generator=g).to(dtype))
        return l

    for dtype in (torch.bfloat16, torch.float16):
        l = make_linear(dtype)
        s = apply_composable_int8_to_model(
            _model([l]), SimpleNamespace(unet_loras=[_attach(l)]), backend="auto", wt_mode="scratch",
            hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir),
        )
        assert not s.weight_cache_hit

    assert len(list(cache_dir.glob("*/rowwise-h32-bf16-v2"))) == 1
    assert len(list(cache_dir.glob("*/rowwise-h32-fp16-v2"))) == 1

    # Both dtypes independently hit inside the same shared root.
    for dtype in (torch.bfloat16, torch.float16):
        l = make_linear(dtype)
        s = apply_composable_int8_to_model(
            _model([l]), SimpleNamespace(unet_loras=[_attach(l)]), backend="auto", wt_mode="scratch",
            hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir),
        )
        assert s.weight_cache_hit


def test_weight_cache_v2_scale_validation_and_concurrent_publish(tmp_path):
    import json
    from concurrent.futures import ThreadPoolExecutor
    from safetensors.torch import load_file, save_file
    from library.quantization.composable_int8._weight_cache import (
        compute_weight_fingerprint,
        load_cached_weights,
        save_cached_weights,
    )

    cache_dir = tmp_path / "tamper"
    l = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        l.weight.copy_(torch.randn(32, 64, generator=torch.Generator().manual_seed(321)).to(torch.bfloat16))
    targets = [("blocks.0.attn.q", l)]
    key = compute_weight_fingerprint(targets, hadamard_group=32, group=0, square=False)
    w_i8 = torch.ones((32, 64), dtype=torch.int8)
    s_f32 = torch.full((32,), 0.01, dtype=torch.float32)

    slot = save_cached_weights(
        cache_dir, targets, {"blocks.0.attn.q": (w_i8, s_f32)}, key,
        hadamard_group=32, group=0, square=False,
    )
    assert load_cached_weights(cache_dir, targets, key, hadamard_group=32, group=0, square=False) is not None

    def tamper_scales(new_scales):
        sp = slot / "scales_fp32.safetensors"
        save_file({"blocks.0.attn.q": new_scales}, str(sp))
        mp = slot / "manifest.json"
        m = json.loads(mp.read_text())
        m["scales_bytes"] = sp.stat().st_size
        mp.write_text(json.dumps(m))

    for bad_scale in (
        torch.full((16,), 0.01, dtype=torch.float32),       # wrong shape
        torch.full((32,), float("nan"), dtype=torch.float32),  # NaN
        torch.full((32,), float("inf"), dtype=torch.float32),  # Inf
        torch.zeros((32,), dtype=torch.float32),            # non-positive rowwise
        torch.full((32,), -0.5, dtype=torch.float32),       # negative
        torch.full((32,), 0.02, dtype=torch.float32),       # valid range but digest mismatch
    ):
        tamper_scales(bad_scale)
        assert load_cached_weights(cache_dir, targets, key, hadamard_group=32, group=0, square=False) is None

    # Concurrent publish onto a fresh slot succeeds with zero leftover staging dirs.
    race_dir = tmp_path / "race"

    def publish(_idx):
        return save_cached_weights(
            race_dir, targets, {"blocks.0.attn.q": (w_i8, s_f32)}, key,
            hadamard_group=32, group=0, square=False,
        )

    with ThreadPoolExecutor(max_workers=4) as ex:
        slots = list(ex.map(publish, range(6)))
    assert len(set(slots)) == 1
    assert not list(race_dir.rglob(".staging-*"))
    assert not list(race_dir.rglob(".corrupt-*"))
    got = load_cached_weights(race_dir, targets, key, hadamard_group=32, group=0, square=False)
    assert got is not None and torch.equal(got["blocks.0.attn.q"][0], w_i8)


def test_precompile_wait_reports_exposed_blocking_time():
    from concurrent.futures import ThreadPoolExecutor
    import time
    from library.quantization.composable_int8._precompile import PrecompileHandle

    ex = ThreadPoolExecutor(max_workers=1)
    fut = ex.submit(lambda: None)
    fut.result()
    # Pretend precompile started 5 seconds ago; exposed wait should be ~0 ms.
    handle = PrecompileHandle(executor=ex, futures=(fut,), started=time.perf_counter() - 5.0)
    wait_ms = handle.wait()
    assert 0.0 <= wait_ms < 500.0


def test_weight_cache_v2_non_dict_manifest_and_concurrent_corrupt_repair(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import os
    import threading
    from library.quantization.composable_int8._weight_cache import (
        compute_weight_fingerprint,
        load_cached_weights,
        save_cached_weights,
    )

    def make_model():
        g = torch.Generator(device="cpu").manual_seed(4242)
        layer = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            layer.weight.copy_(torch.randn(32, 64, generator=g).to(torch.bfloat16))
        return _model([layer]), layer

    cache_dir = tmp_path / "non_dict"
    m0, l0 = make_model()
    s0 = apply_composable_int8_to_model(
        m0, SimpleNamespace(unet_loras=[_attach(l0)]), backend="auto", wt_mode="scratch",
        hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir),
    )
    assert not s0.weight_cache_hit
    slot = next(cache_dir.glob("*/rowwise-h32-bf16-v2"))

    # Confirm the direct cache API matches _model([layer])'s registered path ("layers.0").
    _, l_pre = make_model()
    pre_key = compute_weight_fingerprint([("layers.0", l_pre)], hadamard_group=32, group=0, square=False)
    assert pre_key.model_id == slot.parent.name
    assert load_cached_weights(
        cache_dir, [("layers.0", l_pre)], pre_key, hadamard_group=32, group=0, square=False
    ) is not None

    for payload in ("[]", "null", "123", '"string"', "true"):
        (slot / "manifest.json").write_text(payload, encoding="utf-8")
        m_chk, l_chk = make_model()
        key = compute_weight_fingerprint([("layers.0", l_chk)], hadamard_group=32, group=0, square=False)
        assert key.model_id == slot.parent.name
        assert load_cached_weights(
            cache_dir, [("layers.0", l_chk)], key, hadamard_group=32, group=0, square=False
        ) is None
        s_miss = apply_composable_int8_to_model(
            m_chk, SimpleNamespace(unet_loras=[_attach(l_chk)]), backend="auto", wt_mode="scratch",
            hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir),
        )
        assert not s_miss.weight_cache_hit
        m_hit, l_hit = make_model()
        s_hit = apply_composable_int8_to_model(
            m_hit, SimpleNamespace(unet_loras=[_attach(l_hit)]), backend="auto", wt_mode="scratch",
            hadamard_group=32, pack_device="cpu", weight_cache_dir=str(cache_dir),
        )
        assert s_hit.weight_cache_hit

    # Concurrent repair of a corrupt slot: barrier-synchronize 8 writers and ensure
    # the first healer's published slot is never clobbered by latecomers.
    race_dir = tmp_path / "corrupt_race"
    _, l_ref = make_model()
    targets = [("blocks.0.attn.q", l_ref)]
    key = compute_weight_fingerprint(targets, hadamard_group=32, group=0, square=False)
    w_i8 = torch.ones((32, 64), dtype=torch.int8)
    s_f32 = torch.full((32,), 0.01, dtype=torch.float32)
    race_slot = save_cached_weights(
        race_dir, targets, {"blocks.0.attn.q": (w_i8, s_f32)}, key,
        hadamard_group=32, group=0, square=False,
    )
    (race_slot / "manifest.json").write_text("[]", encoding="utf-8")
    (race_slot / "scales_fp32.safetensors").write_bytes(b"")

    barrier = threading.Barrier(8)

    def repair(_idx):
        barrier.wait()
        out_slot = save_cached_weights(
            race_dir, targets, {"blocks.0.attn.q": (w_i8, s_f32)}, key,
            hadamard_group=32, group=0, square=False,
        )
        return os.stat(out_slot / "manifest.json").st_ino

    with ThreadPoolExecutor(max_workers=8) as ex:
        inodes = list(ex.map(repair, range(8)))
    assert len(set(inodes)) == 1
    assert not list(race_dir.rglob(".staging-*"))
    assert not list(race_dir.rglob(".corrupt-*"))
    got = load_cached_weights(race_dir, targets, key, hadamard_group=32, group=0, square=False)
    assert got is not None and torch.equal(got["blocks.0.attn.q"][0], w_i8)


def test_weight_cache_v2_repair_lock_msvcrt_fallback(monkeypatch, tmp_path):
    from library.quantization.composable_int8 import _weight_cache

    calls: list[tuple[int, int]] = []

    class _FakeMsvcrt:
        LK_UNLCK = 0
        LK_NBLCK = 2

        @staticmethod
        def locking(_fd, mode, nbytes):
            calls.append((mode, nbytes))
            if len(calls) == 1:
                raise OSError("busy")

    monkeypatch.setattr(_weight_cache, "fcntl", None)
    monkeypatch.setattr(_weight_cache, "msvcrt", _FakeMsvcrt)
    with _weight_cache._repair_lock(tmp_path, "rowwise-h32-bf16-v2"):
        pass
    assert calls == [(2, 1), (2, 1), (0, 1)]
    assert (tmp_path / ".repair-rowwise-h32-bf16-v2.lock").stat().st_size >= 1


def test_anima_fp16_fp32_residual_keeps_fused_producers():
    from library.anima.models import Anima, Block
    from networks.attention_dispatch import AttentionParams

    model = Anima.__new__(Anima)
    nn.Module.__init__(model)
    block = Block(32, 32, 2, mlp_ratio=2.0).half()
    # Keep AdaLN modulation weights in FP32 on CPU (CUDA uses autocast(float32) in _modulations).
    for mod_name in ("adaln_modulation_self_attn", "adaln_modulation_cross_attn", "adaln_modulation_mlp"):
        getattr(block, mod_name).float()
    block.fp32_residual = True
    block._peak_probe = None
    model.blocks = nn.ModuleList([block])
    model.blocks_to_swap = 0
    model.register_buffer("_mod_guidance_schedule", torch.zeros(1))
    model.register_buffer("_mod_guidance_delta", torch.zeros(1, 32))
    model._peak_probe = None
    model.requires_grad_(False)

    # Pack all 7 projections so bind_anima_producers succeeds.
    s = apply_composable_int8_to_model(
        model, nn.Module(), backend="cublaslt_int8", wt_mode="scratch",
        hadamard_group=32, fuse_producers=True, pack_device="cpu",
    )
    assert s.producers_fused == 4
    assert getattr(block, "_composable_int8_fused_enabled", False) is True

    captured = {}
    orig_forward = block._forward

    def spy_forward(*args, **kwargs):
        captured["use_fp32"] = args[6] if len(args) > 6 else kwargs.get("use_fp32")
        captured["x_dtype"] = args[0].dtype
        captured["emb_dtype"] = args[1].dtype
        return orig_forward(*args, **kwargs)

    block._forward = spy_forward
    x = torch.randn(1, 1, 2, 2, 32, dtype=torch.float16)
    emb = torch.randn(1, 1, 32, dtype=torch.float16)
    ctx = torch.randn(1, 4, 32, dtype=torch.float32)
    out = model._run_blocks(x, emb, ctx, AttentionParams("torch"), use_fp32=True, fp16_patch=True)
    assert captured["use_fp32"] is False
    assert captured["x_dtype"] == torch.float32 and captured["emb_dtype"] == torch.float32
    assert out.isfinite().all()
