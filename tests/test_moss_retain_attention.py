"""CPU policy checks and CUDA numerical/VRAM parity tests for MOSS retain_attention."""
from __future__ import annotations

import random

import pytest
import torch

from library.models.moss_image import math as moss
from library.models.moss_image import retain_attention as retain
from library.models.moss_image import sm75_fa2_bwd
from library.models.moss_image.dit import MOSSImageTransformer


def test_moss_selective_checkpoint_accepts_retain_attention_and_clears():
    model = MOSSImageTransformer(
        dim=64, ffn_dim=128, num_heads=4, num_layers=2, text_dim=32, freq_dim=16, latent_channels=8
    )
    model.enable_selective_checkpointing("retain_attention")
    assert model.selective_checkpoint == "retain_attention"
    assert model.gradient_checkpointing is True
    assert model.retain_attention is True
    assert all(b.gradient_checkpointing and b.retain_attention for b in model.layers)
    assert all(not b.gradient_checkpointing for b in model.text_embedder.blocks)

    model.enable_selective_checkpointing("off")
    assert model.selective_checkpoint == "off"
    assert model.retain_attention is False
    assert all(not b.gradient_checkpointing and not b.retain_attention for b in model.layers)


def test_flash_backend_compat_for_fa261(monkeypatch):
    """FA 2.6.1 exposes _flash_attn_* (8-tuple fwd + tuple window_size) without _wrapped_*."""
    import sys
    import types

    calls: dict[str, tuple] = {}
    out_t = torch.randn(1, 4, 2, 8)
    lse_t = torch.randn(1, 2, 4)
    rng_t = torch.zeros(2, dtype=torch.int64)

    def raw_fwd(q, k, v, dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes, return_softmax):
        calls["fwd"] = (dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes, return_softmax)
        return out_t, q, k, v, out_t, lse_t, None, rng_t

    def raw_bwd(dout, q, k, v, out, softmax_lse, dq, dk, dv, dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes, deterministic, rng_state=None):
        calls["bwd"] = (dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes, deterministic, rng_state)
        dq.zero_()
        dk.zero_()
        dv.zero_()
        return dq, dk, dv, None

    fake_fai = types.SimpleNamespace(_flash_attn_forward=raw_fwd, _flash_attn_backward=raw_bwd)
    fake_pkg = types.ModuleType("flash_attn")
    fake_pkg.flash_attn_interface = fake_fai
    monkeypatch.setitem(sys.modules, "flash_attn", fake_pkg)
    monkeypatch.setitem(sys.modules, "flash_attn.flash_attn_interface", fake_fai)

    fwd, bwd = retain._flash_backend()
    q = torch.randn(1, 4, 2, 8)
    o, lse, s_dmask, rng = fwd(
        q, q, q, 0.0, 0.5,
        causal=False, window_size_left=-1, window_size_right=-1,
        softcap=0.0, alibi_slopes=None, return_softmax=False,
    )
    assert o is out_t and lse is lse_t and s_dmask is None and rng is rng_t
    assert calls["fwd"] == (0.0, 0.5, False, (-1, -1), 0.0, None, False)

    dq, dk, dv = torch.empty_like(q), torch.empty_like(q), torch.empty_like(q)
    bwd(o, q, q, q, o, lse, dq, dk, dv, 0.0, 0.5, False, -1, -1, 0.0, None, False, rng_state=rng)
    assert calls["bwd"] == (0.0, 0.5, False, (-1, -1), 0.0, None, False, rng)


@pytest.fixture
def cpu_attention(monkeypatch):
    """Use real ATen CPU Flash forward, LSE and backward under the retained block."""
    def forward(q, k, v, *, mode):
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
            *(t.transpose(1, 2) for t in (q, k, v)),
        )
        return out.transpose(1, 2), lse, (), "cpu"

    def backward(dout, q, k, v, out, lse, extra, mode):
        assert mode == "cpu" and extra == ()
        grads = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
            *(t.transpose(1, 2) for t in (dout, q, k, v, out)), lse, 0., False,
        )
        return tuple(t.transpose(1, 2) for t in grads)

    monkeypatch.setattr(retain, "_attn_fwd_with_lse", forward)
    monkeypatch.setattr(retain, "_attn_bwd_with_lse", backward)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a: pytest.fail("CPU input accessed CUDA RNG"))


@pytest.mark.parametrize("enabled", [True, False])
def test_replay_autocast_rng_and_retain_graph(cpu_attention, enabled):
    torch.manual_seed(147)
    block = moss._Block(16, 32, 2)
    x = torch.randn(1, 7, 16, requires_grad=True)
    mod = torch.randn(1, 6, 16, requires_grad=True)
    rope = moss._RoPE(8, 10000)(2, 2, 3, "cpu").requires_grad_()
    upstream = torch.randn_like(x)
    inputs = (x, mod, rope, *block.parameters())
    traces = []

    def stochastic(module, args, output):
        draw = random.random()
        mask = torch.rand_like(output) > 0.25
        traces.append((module, torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu"),
                       output.dtype, draw, mask))
        return output * mask * draw

    for name in ("q", "o"):
        block.proj[name].register_forward_hook(stochastic)
    start = torch.get_rng_state(), random.getstate()
    with torch.autocast("cpu", enabled=enabled, dtype=torch.bfloat16):
        qkv = retain._pre_attn(block, x, rope, mod, None, use_flash=False)
        out = retain._attn_fwd_with_lse(*qkv, mode="sdpa")[0]
        expected = retain._post_attn(block, x, out.flatten(2), mod)
    reference = torch.autograd.grad(expected, inputs, upstream)
    torch.set_rng_state(start[0])
    random.setstate(start[1])
    with torch.autocast("cpu", enabled=enabled, dtype=torch.bfloat16):
        actual = retain.run_retained_attention_block(block, x, rope, mod)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    ctx = actual.grad_fn
    torch.rand(19)
    random.random()
    outer = torch.get_rng_state(), random.getstate()
    for keep in (True, False):
        with torch.autocast("cpu", enabled=not enabled, dtype=torch.float16):
            grads = torch.autograd.grad(actual, inputs, upstream, retain_graph=keep)
            assert torch.is_autocast_enabled("cpu") is not enabled
            assert torch.get_autocast_dtype("cpu") == torch.float16
        torch.testing.assert_close(grads, reference, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), outer[0]) and random.getstate() == outer[1]
        if keep:
            assert ctx.block is block and ctx.extra == () and len(ctx.saved_tensors) == 5
    assert ctx.block is ctx.extra is ctx.param_ids is ctx.pre_rng is ctx.post_rng is None
    assert len(traces) == 8
    for i, ref in enumerate((0, 1, 1, 0, 1, 0), start=2):
        assert traces[i][:-1] == traces[ref][:-1]
        assert torch.equal(traces[i][-1], traces[ref][-1])


def test_deterministic_replay_does_not_fork_rng(cpu_attention, monkeypatch):
    block = moss._Block(16, 32, 2)
    x = torch.randn(1, 7, 16, requires_grad=True)
    rope = moss._RoPE(8, 10000)(2, 2, 3, "cpu")
    output = retain.run_retained_attention_block(block, x, rope, torch.randn(1, 6, 16))
    assert output.grad_fn.pre_rng == output.grad_fn.post_rng == (None, None, None)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kw: pytest.fail("unused RNG fork"))
    output.sum().backward(retain_graph=True)
    first = x.grad.clone()
    output.sum().backward()
    torch.testing.assert_close(x.grad, 2 * first, rtol=0, atol=0)


@pytest.mark.parametrize("shared", [False, True])
def test_equal_length_batch_uses_sample_positions(shared):
    # Enter the CUDA batching branch with CPU storage and run real RoPE arithmetic.
    class BatchSample(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda")

    x = torch.randn(1, 7, 8)
    samples = [x.as_subclass(BatchSample), x.clone().as_subclass(BatchSample)]
    positions = moss._RoPE(8, 10000)
    first = positions(2, 2, 3, "cpu").requires_grad_()
    second = first if shared else positions(1, 4, 3, "cpu").requires_grad_()
    ropes = [first, second]

    def layer(batch, rope, modulation, *, tables):
        assert (rope is first) is shared
        return moss._rotate(batch.as_subclass(torch.Tensor).unsqueeze(2), rope, tables).squeeze(2)

    actual = moss.run_moss_block_sequence([layer], samples, ropes, torch.zeros(2, 6, 8))
    expected = [moss._rotate(x.unsqueeze(2), rope).squeeze(2) for rope in ropes]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    leaves = [first] if shared else ropes
    grad = torch.autograd.grad(sum(t.sum() for t in actual), leaves)
    ref = torch.autograd.grad(sum(t.sum() for t in expected), leaves)
    torch.testing.assert_close(grad, ref, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("attn_mode", ("torch", "flash", "mem_efficient"))
def test_cuda_retain_attention_matches_full_checkpoint(attn_mode):
    if attn_mode != "mem_efficient" and torch.cuda.get_device_capability(0)[0] < 8:
        pytest.skip("Retained FlashAttention requires SM80+")
    if attn_mode == "flash":
        pytest.importorskip("flash_attn")
    torch.manual_seed(123)
    device = torch.device("cuda:0")
    dim, ffn_dim = 256, 512
    # Exercise FP16 head_dim=128 and a non-aligned sequence on SM75.
    dtype, heads, seq = (torch.float16, 2, 129) if attn_mode == "mem_efficient" else (torch.bfloat16, 4, 128)

    def build(mode: str):
        m = MOSSImageTransformer(
            dim=dim, ffn_dim=ffn_dim, num_heads=heads, num_layers=2,
            text_dim=64, freq_dim=32, latent_channels=8,
        ).to(device=device, dtype=dtype)
        m.set_attn_mode(attn_mode)
        m.requires_grad_(False)
        for p in m.layers[0].proj["q"].parameters():
            pass
        # Attach tiny trainable LoRA modules to verify parameter gradient accumulation.
        from networks.lora_modules.lora import LoRAModule

        loras = []
        for idx, layer in enumerate(m.layers):
            for name in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
                mod = LoRAModule(f"lora_{idx}_{name}", layer.proj[name], lora_dim=8, alpha=8)
                mod.apply_to()
                mod.to(device=device)
                with torch.no_grad():
                    torch.nn.init.normal_(mod.lora_up.weight, std=0.02)
                loras.append((f"{idx}.{name}", mod))
        m.enable_selective_checkpointing(mode)
        if mode == "off":
            m.enable_gradient_checkpointing()
        return m, loras

    m_ref, l_ref = build("off")
    m_ret, l_ret = build("retain_attention")
    m_ret.load_state_dict(m_ref.state_dict(), strict=True)
    for (_, a), (_, b) in zip(l_ref, l_ret):
        with torch.no_grad():
            b.lora_down.weight.copy_(a.lora_down.weight)
            b.lora_up.weight.copy_(a.lora_up.weight)

    x_base = torch.randn(1, seq, dim, device=device, dtype=dtype)
    mod_base = torch.randn(1, 6, dim, device=device, dtype=dtype)
    rope = m_ref.rope(8, 12, seq - 96, device).detach()

    outputs = []
    grads = []
    for model, loras in ((m_ref, l_ref), (m_ret, l_ret)):
        x = x_base.clone().requires_grad_(True)
        mod_t = mod_base.clone().requires_grad_(True)
        h = x
        for layer in model.layers:
            h = layer(h, rope, mod_t)
        loss = h.float().square().mean()
        loss.backward()
        outputs.append(h.detach().float())
        grads.append({
            "x": x.grad.float(),
            "mod": mod_t.grad.float(),
            **{f"{k}.down": m.lora_down.weight.grad.float() for k, m in loras},
            **{f"{k}.up": m.lora_up.weight.grad.float() for k, m in loras},
        })

    out_rel = (outputs[0] - outputs[1]).norm() / outputs[0].norm()
    assert out_rel < 1e-3, f"output rel diff {out_rel}"
    for key in grads[0]:
        ref_g, ret_g = grads[0][key], grads[1][key]
        rel = (ref_g - ret_g).norm() / ref_g.norm().clamp_min(1e-6)
        assert rel < 5e-2, f"{key} grad rel diff {rel}"


sm75_avail = torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (7, 5)


@pytest.mark.skipif(not sm75_avail, reason="requires a real SM75 device")
@pytest.mark.parametrize("seq", [1, 31, 63, 64, 65, 129])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("heads", [1, 24])
def test_sm75_efficient_backward_dispatch_and_gradients(monkeypatch, seq, batch, heads):
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(321)
    shape = (batch, seq, heads, 128)
    q, k, v, dout = (torch.randn(shape, device=device, dtype=torch.float16, generator=generator) for _ in range(4))
    if batch == 2 and heads == 24 and seq in (64, 129):
        # Exercise both a uniformly small dO and a mid-stream dK gain change.
        dout[:, :64].mul_(1e-4)
    monkeypatch.setenv("DRAGON_SM75_FA2_FWD", "0")
    out, lse, extra, mode = retain._attn_fwd_with_lse(q, k, v, mode="efficient")
    assert mode == "efficient" and lse.size(2) >= seq
    # Poison the padding, even when CUTLASS happens to return the exact length.
    width = (seq // 32 + 1) * 32
    padded = torch.full((batch, heads, width), torch.nan, device=device, dtype=torch.float32)
    padded[..., :seq].copy_(lse[..., :seq])
    if heads == 1:
        padded = padded.as_strided(padded.shape, (width, 2 * width, 1))
    assert padded.is_contiguous() and padded.size(2) > seq

    # Reference independent of CUTLASS and of the retained LSE.
    qh, kh, vh = (t.float().transpose(1, 2).requires_grad_() for t in (q, k, v))
    prob = ((qh @ kh.transpose(-2, -1)) * (128 ** -0.5)).softmax(-1)
    ref_grads = torch.autograd.grad(prob @ vh, (qh, kh, vh), dout.float().transpose(1, 2))
    real_launch = sm75_fa2_bwd.sm75_fa2_bwd
    hits = []

    def record_launch(*args):
        grads = real_launch(*args)
        hits.append(args[-1])
        return grads

    monkeypatch.setattr(sm75_fa2_bwd, "sm75_fa2_bwd", record_launch)
    for flag, count in (("1", 1), ("0", 1), ("1", 2)):
        monkeypatch.setenv("DRAGON_SM75_FA2_BWD", flag)
        stats = padded if flag == "1" else lse
        actual = retain._attn_bwd_with_lse(dout, q, k, v, out, stats, extra, mode)
        assert len(hits) == count and hits[-1] is padded
        for grad, ref in zip(actual, ref_grads, strict=True):
            assert grad.dtype == torch.float16 and grad.shape == shape and grad.isfinite().all()
            error = grad.transpose(1, 2).float() - ref
            if seq == 1:
                # dQ and dK vanish identically for single-token attention.
                assert error.abs().max() < 1e-4
            elif flag == "1":
                assert error.norm() < 5e-3 * ref.norm()
            else:
                # PyTorch 2.12 SM75 CUTLASS fallback reaches ~0.0075 rel L2 on the 1e-4 dO slice,
                # while our ds_gain=32 kernel stays at ~0.00098. Keep the strict 5e-3 bar on flag="1".
                assert error.norm() < 1e-2 * ref.norm()
