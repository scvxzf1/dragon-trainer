"""Exercise the MOSS retained backward on CPU with real quantized projections and LoRA."""

from __future__ import annotations

import sys
import weakref
from types import ModuleType
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from library.models.moss_image import math as moss
from library.models.moss_image import retain_attention as retain
from library.quantization.jetfire_fused_wiring import (
    JetfireTritonLinear,
    _bind_group,
    _producer_groups,
    bind_jetfire_consumers,
)
from networks.lora_modules.lora import LoRAModule

if TYPE_CHECKING:
    from library.quantization.qtip_jetfire import QtipJetfireLinear

_SHARED = "library.quantization.qtip_jetfire_shared"
_MIXED = {"q", "v", "ffn_up_gate", "ffn_down"}


@pytest.fixture(autouse=True)
def _isolate_rng():
    with torch.random.fork_rng(devices=[]):
        yield


@pytest.fixture(scope="module", autouse=True)
def _small_matrices():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _scores(q, k):
    return (q.transpose(1, 2).float() @ k.transpose(1, 2).float().transpose(-1, -2)) * (q.size(-1) ** -0.5)


def _cpu_forward(q, k, v, *, mode):
    assert mode == "sdpa" and q.device.type == "cpu"
    scores = _scores(q, k)
    lse = scores.logsumexp(-1)
    probs = (scores - lse.unsqueeze(-1)).exp()
    out = (probs @ v.transpose(1, 2).float()).transpose(1, 2).to(v.dtype)
    return out.contiguous(), lse, torch.tensor(0), "cpu"


def _cpu_backward(dout, q, k, v, out, lse, extra, mode):
    assert mode == "cpu" and extra.item() == 0
    assert out.dtype == dout.dtype == q.dtype and lse.dtype == torch.float32
    p = (_scores(q, k) - lse.unsqueeze(-1)).exp()
    qh, kh, vh, dh = (t.transpose(1, 2).float() for t in (q, k, v, dout))
    assert torch.equal((p @ vh).to(out.dtype), out.transpose(1, 2))
    # FP32 softmax Jacobian, before rounding the attention output to BF16.
    dp = p * (dh @ vh.transpose(-1, -2))
    ds = (dp - p * dp.sum(-1, keepdim=True)) * (q.size(-1) ** -0.5)
    dq, dk, dv = ds @ kh, ds.transpose(-1, -2) @ qh, p.transpose(-1, -2) @ dh
    return tuple(t.transpose(1, 2) for t in (dq, dk, dv))


@pytest.fixture
def cpu_attention(monkeypatch):
    def dispatch(q, k, v):
        # Ordinary _Block autograd differentiates the full softmax expression.
        return _cpu_forward(q, k, v, mode="sdpa")[0].flatten(2)

    monkeypatch.setitem(sys.modules, _SHARED, None)
    monkeypatch.setattr(moss.attention_dispatch, "dispatch_attention", dispatch)
    monkeypatch.setattr(retain, "_attn_fwd_with_lse", _cpu_forward)
    monkeypatch.setattr(retain, "_attn_bwd_with_lse", _cpu_backward)


def _qtip(linear: nn.Linear, bits: int) -> QtipJetfireLinear:
    from library.quantization.qtip_jetfire import QtipConfig, QtipJetfireLinear, QtipTrellisTensor, estimate_qtip_bytes

    shape = (linear.out_features, linear.in_features)
    config = QtipConfig(bits=bits)
    size = estimate_qtip_bytes(shape, config)
    codes = torch.randint(256, (int(size["code_bytes"]),), dtype=torch.uint8)
    scales = torch.rand(int(size["scale_bytes"]) // 4) * 0.08 + 0.02
    return QtipJetfireLinear(QtipTrellisTensor(shape, codes, scales, config))


def _attach(name: str, layer: nn.Module, patch: str, device: str) -> LoRAModule:
    adapter = LoRAModule(name, layer, lora_dim=4, alpha=4)
    adapter.apply_to()
    adapter.to(device=device)
    nn.init.normal_(adapter.lora_up.weight, std=0.03)
    if patch == "closure":
        layer.forward = lambda x: adapter(x)
    elif patch == "bound":
        layer._qtip_base_forward = adapter.forward
        layer.forward = lambda x: layer._qtip_base_forward(x)
    return adapter


def _stack(kind="plain", *, bits=4, patch="default", depth=1, device="cpu", mode="torch"):
    torch.random.default_generator.manual_seed(123)
    if device == "cuda":
        torch.cuda.manual_seed(123)
    dim = 256 if device == "cuda" else 64
    blocks, adapters = [], {}
    for index in range(depth):
        block = moss._Block(dim, dim * 2, 4).to(dtype=torch.bfloat16).requires_grad_(False)
        block.attn_mode = mode
        for name, linear in block.proj.items():
            if kind == "qtip" or (kind == "mixed" and name in _MIXED) or (kind == "single" and name == "q"):
                block.proj[name] = _qtip(linear, bits)
            elif kind == "jetfire":
                block.proj[name] = JetfireTritonLinear(linear.weight.detach())
            key = f"{index}.{name}"
            adapters[key] = _attach(key, block.proj[name], patch, device)
        if kind == "jetfire":
            assert bind_jetfire_consumers(block) == 6
        blocks.append(block.to(device=device))
    return blocks, adapters


def _inputs(block, requires=(True, True, True), *, device="cpu"):
    dim = block.proj["q"].in_features
    seq = 128 if device == "cuda" else 8
    x = torch.randn(1, seq, dim, dtype=torch.bfloat16, device=device)
    rope = moss._RoPE(dim // block.heads, 10000).to(device)(2, 3, seq - 6, device)
    mod = torch.randn(1, 6, dim, dtype=x.dtype, device=device)
    return tuple(t.requires_grad_(flag) for t, flag in zip((x, rope, mod), requires, strict=True))


def _run(blocks, adapters, inputs, *, retained, steps=1):
    x, rope, mod = inputs
    tracked = {"x": x, "rope": rope, "modulation": mod}
    for key, adapter in adapters.items():
        tracked[f"{key}.down"] = adapter.lora_down.weight
        tracked[f"{key}.up"] = adapter.lora_up.weight
    for index, block in enumerate(blocks):
        for name, p in block.named_parameters():
            if p.requires_grad:
                tracked[f"{index}.{name}"] = p
    for t in tracked.values():
        t.grad = None
    for _ in range(steps):
        h = x
        for block in blocks:
            tables = moss._rope_tables(rope)
            if retained:
                h = retain.run_retained_attention_block(block, h, rope, mod, tables)
            else:
                h = block(h, rope, mod, tables=tables)
        h.float().square().mean().backward()
    results = {"out": h.detach()}
    for name, t in tracked.items():
        if t.requires_grad:
            assert t.grad is not None, name
            results[name] = t.grad.detach().clone()
        else:
            assert t.grad is None, name
    return results


def _parity(blocks, adapters, inputs, steps=1):
    ref = _run(blocks, adapters, inputs, retained=False, steps=steps)
    actual = _run(blocks, adapters, inputs, retained=True, steps=steps)
    assert actual.keys() == ref.keys()
    for name, t in ref.items():
        if t.is_cuda:
            relative = (actual[name].float() - t.float()).norm() / t.float().norm().clamp_min(1e-8)
            assert relative < (1e-3 if name == "out" else 5e-2), (name, relative)
        else:
            torch.testing.assert_close(
                actual[name], t, rtol=0, atol=0, msg=lambda msg, key=name: f"{key}: {msg}"
            )


@pytest.mark.parametrize(
    "kind,bits,patch,depth",
    [
        ("plain", 4, "default", 2),
        ("qtip", 4, "closure", 1),
        ("qtip", 3, "closure", 1),
        ("qtip", 4, "bound", 1),
        ("qtip", 3, "bound", 1),
        ("mixed", 4, "default", 1),
        ("jetfire", 4, "default", 1),
    ],
)
def test_block_parity(cpu_attention, kind, bits, patch, depth):
    blocks, adapters = _stack(kind, bits=bits, patch=patch, depth=depth)
    _parity(blocks, adapters, _inputs(blocks[0]))


def test_jetfire_fused_producers(cpu_attention):
    blocks, adapters = _stack("jetfire")
    block = blocks[0]
    # Bind just the MOSS producer groups without loading the CUDA extension.
    for name, consumers in _producer_groups(block, block):
        assert _bind_group(block, name, consumers, "e8m0") == (True, True)
    block._jetfire_scale_format = "e8m0"
    block._jetfire_fused_enabled = True
    _parity(blocks, adapters, _inputs(block))


@pytest.mark.parametrize(
    "requires",
    [(False, False, False), (False, True, False), (True, False, False), (False, False, True), (True, True, True)],
)
def test_mixed_accumulates_twice_with_frozen_inputs(cpu_attention, requires):
    blocks, adapters = _stack("mixed")
    _parity(blocks, adapters, _inputs(blocks[0], requires), steps=2)


@pytest.mark.parametrize("trainable", ["rope", "x", "modulation", "q", "v", "o", "norms", "tied"])
def test_partial_and_empty_parameter_groups(cpu_attention, trainable):
    torch.random.default_generator.manual_seed(32)
    block = moss._Block(64, 128, 4).bfloat16().requires_grad_(False)
    if trainable == "norms":
        for norm in (block.norm1, block.norm2, block.q_norm, block.k_norm):
            norm.requires_grad_(True)
    elif trainable == "tied":
        block.proj["o"].weight = block.proj["q"].weight.requires_grad_()
        pre, post = retain._split_params(block)
        assert len(pre) == 1 and not post
    elif trainable in block.proj:
        block.proj[trainable].requires_grad_(True)
    flags = tuple(name == trainable for name in ("x", "rope", "modulation"))
    _parity([block], {}, _inputs(block, flags))


@pytest.mark.parametrize("no_grad", [False, True])
def test_no_backward_saves_nothing(cpu_attention, monkeypatch, no_grad):
    blocks, adapters = _stack("qtip")
    block = blocks[0]
    block.gradient_checkpointing = block.retain_attention = True
    if not no_grad:
        for adapter in adapters.values():
            adapter.requires_grad_(False)
    inputs = _inputs(block, (no_grad,) * 3)
    monkeypatch.setattr(retain, "_attn_fwd_with_lse", lambda *a, **kw: pytest.fail("unexpected retain"))
    saved = []
    with (
        torch.set_grad_enabled(not no_grad),
        torch.autograd.graph.saved_tensors_hooks(saved.append, lambda t: t),
    ):
        out = retain.run_retained_attention_block(block, *inputs)
    assert not saved and not out.requires_grad and out.grad_fn is None
    with torch.no_grad():
        assert torch.equal(out, block(*inputs))


@pytest.mark.parametrize("fail_backward", [False, True])
def test_efficient_retains_padded_lse_and_philox(monkeypatch, fail_backward):
    # Keep the SM75 sequence and head count, with narrow heads and no quadratic CPU attention.
    seq, heads, dim = 4925, 24, 8
    block = moss._Block(heads * dim, 64, heads).requires_grad_(False)
    block.attn_mode = "mem_efficient"
    x = torch.randn(1, seq, 3 * heads * dim, dtype=torch.float16, requires_grad=True)
    out_h = torch.randn(1, seq, heads, dim, dtype=x.dtype).transpose(1, 2)
    lse = torch.randn(1, heads, 4928, dtype=torch.float32)
    seed, offset = torch.tensor(31), torch.tensor(47)
    grads = tuple(torch.randn_like(out_h) for _ in range(3))
    fwd = Mock(return_value=(out_h, lse, seed, offset))
    bwd = Mock(return_value=(*grads, None))
    monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_efficient_attention", fwd)
    monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_efficient_attention_backward", bwd)

    def pre(block, x, *args, use_flash):
        assert not use_flash
        return x.unflatten(-1, (3, heads, dim)).unbind(2)

    def post(block, x, attn, mod, *, replay_grad=None):
        if torch.is_grad_enabled():
            assert torch.equal(replay_grad, dy)
        else:
            assert replay_grad is None
        return attn

    monkeypatch.setattr(retain, "_pre_attn", pre)
    monkeypatch.setattr(retain, "_post_attn", post)
    y = retain.run_retained_attention_block(block, x, torch.empty(0), torch.empty(0))
    ctx = y.grad_fn
    assert ctx.attn_mode == "efficient" and len(ctx.saved_tensors) == 5
    assert ctx.extra[0] is seed and ctx.extra[1] is offset
    assert ctx.saved_tensors[-1] is lse
    assert y.is_contiguous() and torch.equal(y, out_h.transpose(1, 2).flatten(2))
    dy = torch.randn_like(y)
    if fail_backward:
        bwd.side_effect = RuntimeError("efficient backward failed")
        with pytest.raises(RuntimeError, match="efficient backward failed"):
            y.backward(dy)
        assert ctx.extra is None
        return
    y.backward(dy)
    assert ctx.extra is None

    fwd.assert_called_once()
    bwd.assert_called_once()
    assert not fwd.call_args.kwargs and not bwd.call_args.kwargs
    forward, backward = fwd.call_args.args, bwd.call_args.args
    assert forward[3:] == (None, True, 0.0, False)
    assert backward[4] is None and backward[6] is lse
    assert backward[7] is seed and backward[8] is offset
    assert backward[9:] == (0.0, [True, True, True, False], False)
    assert torch.equal(backward[0], dy.unflatten(-1, (heads, dim)).transpose(1, 2))
    assert torch.equal(backward[5], out_h)
    assert backward[5].data_ptr() == out_h.data_ptr()
    assert all(t.stride() == out_h.stride() for t in (*forward[:3], *backward[:4], backward[5]))
    for i, part in enumerate(x.unflatten(-1, (3, heads, dim)).unbind(2)):
        assert torch.equal(forward[i], part.transpose(1, 2))
        assert torch.equal(backward[i + 1], forward[i])
    assert torch.equal(x.grad, torch.stack(grads, dim=2).transpose(1, 3).flatten(2))


@pytest.mark.parametrize("strided", [False, True])
def test_efficient_bshd_views(monkeypatch, strided):
    # Full T10 shape for the zero-copy path, small slices for the copy fallback.
    seq, heads, dim = (9, 4, 8) if strided else (4925, 24, 128)
    shape = (1, seq, heads, dim)

    def tensor():
        if strided:
            return torch.randn(*shape, 2, dtype=torch.float16)[..., 0]
        return torch.empty(shape, dtype=torch.float16)

    q, k, v, out, dout = (tensor() for _ in range(5))
    out_h = out.contiguous().transpose(1, 2)
    padded_lse = torch.empty(1, heads, (seq + 31) // 32 * 32)
    fwd = Mock(return_value=(out_h, padded_lse, torch.tensor(1), torch.tensor(2)))
    bwd = Mock(return_value=(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), None))
    monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_efficient_attention", fwd)
    monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_efficient_attention_backward", bwd)

    retained, lse, extra, mode = retain._attn_fwd_with_lse(q, k, v, mode="efficient")
    assert retained.is_contiguous()
    retain._attn_bwd_with_lse(dout, q, k, v, out if strided else retained, lse, extra, mode)
    backward = bwd.call_args.args
    views = (*fwd.call_args.args[:3], *backward[:4], backward[5])
    for view, source in zip(views, (q, k, v, dout, q, k, v, out), strict=True):
        assert view.shape == (1, heads, seq, dim)
        assert view.stride() == (seq * heads * dim, dim, heads * dim, 1)
        if strided:
            assert not source.is_contiguous() and torch.equal(view.transpose(1, 2), source)
        else:
            assert view.data_ptr() == source.data_ptr()


@pytest.mark.parametrize("attn_mode", ["flash", "torch", "sdpa"])
def test_retained_flash_backends(monkeypatch, attn_mode):
    def flash_backward(*args, **kwargs):
        for grad in args[6:9]:
            grad.zero_()

    blocks, _ = _stack(mode=attn_mode)
    block = blocks[0]
    out = torch.randn(1, 8, 4, 16, dtype=torch.bfloat16)
    lse, rng = torch.randn(1, 4, 8), torch.tensor(123)
    if attn_mode == "flash":
        monkeypatch.setattr(moss, "_check_flash", lambda *args: None)
        fwd = Mock(return_value=(out, lse, None, rng))
        bwd = Mock(side_effect=flash_backward)
        monkeypatch.setattr(retain, "_flash_backend", lambda: (fwd, bwd))
    else:
        out_h = out.transpose(1, 2).contiguous()
        fwd = Mock(return_value=(out_h, lse, None, None, 8, 8, rng, None, None))
        bwd = Mock(return_value=(out_h, out_h, out_h))
        monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_flash_attention", fwd)
        monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_flash_attention_backward", bwd)

    y = retain.run_retained_attention_block(block, *_inputs(block))
    ctx = y.grad_fn
    assert ctx.attn_mode == ("flash" if attn_mode == "flash" else "sdpa")
    y.sum().backward()
    fwd.assert_called_once()
    bwd.assert_called_once()
    assert bwd.call_args.args[5] is lse
    if attn_mode == "flash":
        assert bwd.call_args.kwargs["rng_state"] is rng
    else:
        assert bwd.call_args.args[12] is rng
    assert ctx.extra is None


@pytest.mark.parametrize("failure", [None, "kernel", "count", "identity"])
def test_saved_tensors_and_cleanup(cpu_attention, monkeypatch, failure):
    blocks, adapters = _stack("qtip")
    block = blocks[0]
    x, rope, mod = _inputs(block, (True, False, True))
    tables = moss._rope_tables(rope)
    retained = []

    def record_forward(*args, **kwargs):
        out, lse, extra, mode = _cpu_forward(*args, **kwargs)
        retained.extend((out, lse))
        return out, lse, extra, mode

    def fail_backward(*args):
        raise RuntimeError("attention backward failed")

    monkeypatch.setattr(retain, "_attn_fwd_with_lse", record_forward)
    y = retain.run_retained_attention_block(block, x, rope, mod, tables)
    ctx = y.grad_fn
    assert ctx.block is block and ctx.tables is tables and ctx.extra is not None
    assert len(ctx.param_ids) == ctx.num_params == 12
    assert [t.shape for t in ctx.saved_tensors] == [x.shape, rope.shape, mod.shape, (1, 8, 4, 16), (1, 4, 8)]
    assert [t.data_ptr() for t in ctx.saved_tensors] == [t.data_ptr() for t in (x, rope, mod, *retained)]
    assert not any(isinstance(t, torch.Tensor) for key, t in vars(ctx).items() if key != "extra")

    if failure is None:
        y.sum().backward()
    else:
        match = "trainable parameter mismatch"
        if failure == "kernel":
            monkeypatch.setattr(retain, "_attn_bwd_with_lse", fail_backward)
            match = "attention backward failed"
        elif failure == "count":
            adapters["0.q"].lora_down.requires_grad_(False)
            match += r".*count 12 -> 11"
        else:
            up = adapters["0.v"].lora_up
            up.weight = nn.Parameter(up.weight.detach().clone())
            match += r".*count 12 -> 12"
        with pytest.raises(RuntimeError, match=match):
            y.sum().backward()
    assert ctx.block is None and ctx.tables is None and ctx.extra is None and ctx.param_ids is None


@pytest.mark.parametrize("bad", ["out", "lse"])
def test_reject_bad_retained_dtype(cpu_attention, monkeypatch, bad):
    def invalid(*args, **kwargs):
        out, lse, extra, mode = _cpu_forward(*args, **kwargs)
        if bad == "out":
            out = out.float()
        else:
            lse = lse.bfloat16()
        return out, lse, extra, mode

    monkeypatch.setattr(retain, "_attn_fwd_with_lse", invalid)
    blocks, _ = _stack()
    with pytest.raises(RuntimeError, match="expected output.*LSE"):
        retain.run_retained_attention_block(blocks[0], *_inputs(blocks[0]))


@pytest.mark.parametrize("use_x", [True, False])
def test_disconnected_attention(cpu_attention, monkeypatch, use_x):
    blocks, adapters = _stack()
    x, rope, mod = _inputs(blocks[0])

    def post(block, x, attn, modulation, *, replay_grad=None):
        assert (replay_grad is not None) == torch.is_grad_enabled()
        return x * 2 if use_x else torch.zeros_like(x)

    monkeypatch.setattr(retain, "_post_attn", post)
    monkeypatch.setattr(retain, "_attn_bwd_with_lse", lambda *a: pytest.fail("unused attention"))
    retain.run_retained_attention_block(blocks[0], x, rope, mod).sum().backward()
    if use_x:
        assert torch.equal(x.grad, torch.full_like(x, 2))
    else:
        assert x.grad is None
    assert mod.grad is None and rope.grad is None
    assert all(p.grad is None for adapter in adapters.values() for p in adapter.parameters())


def test_strided_qkv_and_attention_grad(cpu_attention, monkeypatch):
    original_pre, original_post = retain._pre_attn, retain._post_attn
    strided_grads = []

    def strided(t):
        view = t.transpose(-1, -2).contiguous().transpose(-1, -2)
        assert not view.is_contiguous()
        return view

    def pre(*args, **kwargs):
        return tuple(strided(t) for t in original_pre(*args, **kwargs))

    def post(block, x, attn, modulation, *, replay_grad=None):
        if attn.requires_grad:

            def grad_hook(grad):
                strided_grads.append(True)
                return strided(grad)

            attn.register_hook(grad_hook)
        return original_post(block, x, attn, modulation, replay_grad=replay_grad)

    monkeypatch.setattr(retain, "_pre_attn", pre)
    monkeypatch.setattr(retain, "_post_attn", post)
    blocks, adapters = _stack("qtip")
    _parity(blocks, adapters, _inputs(blocks[0]))
    assert strided_grads == [True]


@pytest.mark.parametrize(
    "link", ["_jetfire_base_forward", "_jetfire_fused_lora_forward", "_qtip_base_forward"]
)
def test_nested_projection_links_and_cycles(link):
    layer = _qtip(nn.Linear(64, 64, bias=False), 4)
    inner = _attach("inner", layer, "default", "cpu")
    outer = _attach("outer", layer, "default", "cpu")
    setattr(layer, link, outer.forward)
    del layer.forward
    wrapper = nn.Sequential(layer)
    wrapper.loop = wrapper
    wrapper._jetfire_base_forward = wrapper.forward
    expected = [*outer.parameters(), *inner.parameters()]
    for _ in range(2):
        found = list(retain._iter_attached_trainable_params(wrapper))
        assert list(map(id, found)) == list(map(id, expected))


def test_weak_and_empty_closure_cells():
    layer = nn.Linear(64, 64, bias=False).requires_grad_(False)
    live = nn.Linear(64, 64, bias=False)
    ref = weakref.ref(live)
    dead = nn.Linear(64, 64)
    proxy, expired = weakref.proxy(dead), weakref.ref(dead)
    del dead
    empty = object()
    cycle = [layer]
    cycle.append(cycle)

    def forward(x):
        return ref()(x), empty, proxy, expired, cycle

    del forward.__closure__[forward.__code__.co_freevars.index("empty")].cell_contents
    layer.forward = forward
    assert expired() is None
    assert list(retain._iter_attached_trainable_params(layer)) == [live.weight]


def test_jetfire_adapter_cache_deduplicates_by_identity():
    blocks, adapters = _stack("jetfire")
    layer = blocks[0].proj["q"]
    adapter = adapters["0.q"]
    del layer.forward
    layer._jetfire_adapters = (adapter, adapter)
    layer._jetfire_fused_lora_forward = layer.forward
    assert list(map(id, retain._iter_attached_trainable_params(layer))) == list(map(id, adapter.parameters()))


@pytest.mark.parametrize("kind,wrap_v", [("qtip", False), ("mixed", False), ("mixed", True)])
def test_qtip_shared_preserves_qk_norm_and_lora(cpu_attention, monkeypatch, kind, wrap_v):
    blocks, adapters = _stack(kind, bits=3)
    block = blocks[0]
    if kind == "mixed":
        from library.quantization.qtip_jetfire import QtipJetfireLinear

        assert isinstance(block.proj["q"], QtipJetfireLinear)
        assert isinstance(block.proj["k"], nn.Linear) and block.proj["k"].weight.dtype == torch.bfloat16
        assert isinstance(block.proj["v"], QtipJetfireLinear)
    if wrap_v:
        block.proj["v"] = adapters["0.v"]
    for norm in (block.q_norm, block.k_norm):
        norm.requires_grad_(True)
        nn.init.uniform_(norm.weight, 0.5, 1.5)
    calls = []

    def project(projections, y):
        assert projections == tuple(block.proj[name] for name in ("q", "k", "v"))
        assert isinstance(y, torch.Tensor)
        calls.append(torch.is_grad_enabled())
        return tuple(layer(y) for layer in projections)

    shared = ModuleType(_SHARED)
    shared.project_qtip_shared_input = project
    monkeypatch.setitem(sys.modules, _SHARED, shared)
    _parity(blocks, adapters, _inputs(block))
    assert calls == [False, True]


def test_shared_qtip_wrapped_query_uses_base_dtype(cpu_attention, monkeypatch):
    blocks, adapters = _stack("mixed")
    block = blocks[0]
    inputs = _inputs(block)
    ref = _run(blocks, adapters, inputs, retained=False)
    block.proj["q"] = adapters["0.q"]
    shared = ModuleType(_SHARED)

    def project(projections, y):
        assert projections[0] is adapters["0.q"] and y.dtype == torch.bfloat16
        return tuple(layer(y) for layer in projections)

    shared.project_qtip_shared_input = project
    monkeypatch.setitem(sys.modules, _SHARED, shared)
    monkeypatch.setattr(block, "_qkv", lambda y, *, normalize: pytest.fail("wrapped QTIP must share"))
    actual = _run(blocks, adapters, inputs, retained=True)
    for name, expected in ref.items():
        torch.testing.assert_close(actual[name], expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("qtip", "absent"),
        ("qtip", "disabled"),
        ("qtip", "fused"),
        ("mixed", "disabled"),
        ("single", "partial"),
        ("plain", "plain"),
        ("jetfire", "jetfire"),
    ],
)
def test_qkv_fallback(cpu_attention, monkeypatch, kind, reason):
    blocks, adapters = _stack(kind)
    block = blocks[0]
    if kind == "single":
        from library.quantization.qtip_jetfire import QtipJetfireLinear

        assert isinstance(block.proj["q"], QtipJetfireLinear)
        assert all(isinstance(block.proj[name], nn.Linear) for name in ("k", "v"))
    block._qtip_shared_disabled = reason == "disabled"
    block._jetfire_fused_enabled = reason == "fused"
    if reason != "absent":
        shared = ModuleType(_SHARED)
        shared.project_qtip_shared_input = lambda *args: pytest.fail("unexpected shared QTIP")
        monkeypatch.setitem(sys.modules, _SHARED, shared)
    original = block._qkv
    calls = []

    def project(y, *, normalize):
        assert normalize is False
        calls.append(torch.is_grad_enabled())
        return original(y, normalize=normalize)

    monkeypatch.setattr(block, "_qkv", project)
    _parity(blocks, adapters, _inputs(block))
    assert calls == [True, False, True]


def test_prequantized_jetfire_tuple_is_forwarded_unchanged(cpu_attention, monkeypatch):
    blocks, _ = _stack("qtip")
    block = blocks[0]
    x, rope, mod = _inputs(block)
    payload = (x, torch.empty(0, dtype=torch.int8), torch.empty(0))
    shared = ModuleType(_SHARED)
    shared.project_qtip_shared_input = lambda *args: pytest.fail("QTIP received a Jetfire tuple")
    monkeypatch.setitem(sys.modules, _SHARED, shared)
    monkeypatch.setattr(retain, "_modulate", lambda *args: payload)

    def project(y, *, normalize):
        assert normalize is False
        assert y is payload
        return x, x, x

    monkeypatch.setattr(block, "_qkv", project)
    q, k, v = retain._pre_attn(block, x, rope, mod, None, use_flash=False)
    assert q.shape == k.shape == v.shape == (1, 8, 4, 16)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="QTIP Block INT8 kernels require SM80+",
)
@pytest.mark.parametrize("mode", ["flash", "torch"])
def test_cuda_qtip_lora_parity(mode):
    if mode == "flash":
        pytest.importorskip("flash_attn")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        blocks, adapters = _stack("qtip", device="cuda", mode=mode)
        _parity(blocks, adapters, _inputs(blocks[0], device="cuda"))
