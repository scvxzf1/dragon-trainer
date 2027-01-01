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
from library.quantization.composable_int8 import _tuning, quant, tilelang_gemm, triton_gemm
from library.quantization.composable_int8._linear import Options
from library.quantization.composable_int8._producers import _consume, norm, situ
from library.quantization.composable_int8._transpose import TransposeScratch, _transpose_kernel, transpose_int8
from library.quantization.composable_int8.quant import (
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
    InterpretedFunction(_transpose_kernel.fn)[((n + 63) // 64, (k + 63) // 64)](w, out, n, k, 64)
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


def _attach(module):
    adapter = LoRAModule("test", module, lora_dim=4, alpha=4)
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


def test_anima_28_blocks_without_moss_producers(rng):
    from library.anima.models import Anima
    from networks.attention_dispatch import AttentionParams

    model = Anima(
        max_img_h=4, max_img_w=4, max_frames=1, in_channels=4, out_channels=4,
        patch_spatial=2, patch_temporal=1, concat_padding_mask=False, model_channels=32,
        num_heads=2, crossattn_emb_channels=64, adaln_lora_dim=32, use_llm_adapter=False,
    ).requires_grad_(False)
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
    backend = "int_mm" if skip == "backend" else "triton_rowwise"
    apply_composable_int8_to_moss(model, SimpleNamespace(unet_loras=[adapter]), backend=backend,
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
