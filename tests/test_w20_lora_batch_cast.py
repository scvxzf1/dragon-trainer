"""CPU checks for block-local FP32 LoRA master casts and MOSS replay."""

import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from library.models.moss_image import math as moss
from library.models.moss_image import retain_attention as retain
from networks.lora_modules import LoRAModule, base
from networks.lora_modules.base import batch_cast_lora_weights
from tests.test_moss_retain_attention import cpu_attention as cpu_attention


class _CastTrace(TorchDispatchMode):
    """Observe real ATen operations without replacing the casts or autograd."""

    def __init__(self, weights):
        super().__init__()
        self.ids = {id(w) for w in weights}
        self.singles = []
        self.batches = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._to_copy.default and id(args[0]) in self.ids:
            self.singles.append(id(args[0]))
        if func is torch.ops.aten._foreach_copy_.default:
            dst, src = args[:2]
            self.batches.append((src[0].dtype, dst[0].dtype, len(src)))
        return func(*args, **(kwargs or {}))


def _assert_bits(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def _block(dtype):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2061)
        block = moss._Block(64, 128, 4).to(dtype).requires_grad_(False)
        adapters = []
        for name, layer in block.proj.items():
            adapter = LoRAModule(name, layer, lora_dim=32, alpha=16)
            nn.init.normal_(adapter.lora_up.weight, std=0.05)
            adapter._timestep_mask_active = False
            adapter.apply_to()
            adapters.append(adapter)
        x = torch.randn(1, 7, 64, dtype=dtype, requires_grad=True)
        mod = torch.randn(1, 6, 64, dtype=dtype, requires_grad=True)
        rope = moss._RoPE(16, 10000)(2, 2, 3, "cpu")
        return block, adapters, (x, rope, mod), torch.randn_like(x)


def _eager(block, x, rope, mod):
    qkv = retain._pre_attn(block, x, rope, mod, None, use_flash=False)
    out = F.scaled_dot_product_attention(*(t.transpose(1, 2) for t in qkv))
    return retain._post_attn(block, x, out.transpose(1, 2).flatten(2), mod)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("replay", [False, True])
def test_six_adapters_one_cast_each_way(dtype, replay):
    block, adapters, inputs, dy = _block(dtype)
    weights = tuple(p for a in adapters for p in a.parameters())
    assert len(weights) == 12
    optimizer = torch.optim.SGD(weights, lr=0.1)
    before = tuple(w.detach().clone() for w in weights)
    targets = (*weights, inputs[0], inputs[2])
    with _CastTrace(weights) as reference:
        if replay:
            with torch.no_grad():
                _eager(block, *inputs)
        expected = _eager(block, *inputs)
        expected.backward(dy)
    assert sorted(reference.singles) == sorted(list(map(id, weights)) * (1 + replay))
    gradients = tuple(t.grad for t in targets)
    assert all(g.isfinite().all() and g.count_nonzero() for g in gradients)
    for t in targets:
        t.grad = None

    with _CastTrace(weights) as trace:
        with torch.set_grad_enabled(not replay), batch_cast_lora_weights(adapters, dtype):
            if replay:
                first = _eager(block, *inputs)
                assert not first.requires_grad
                _assert_bits(first, expected)
            with torch.enable_grad():
                actual = _eager(block, *inputs)
        _assert_bits(actual, expected)
        actual.backward(dy, retain_graph=True)
        for t, g in zip(targets, gradients, strict=True):
            _assert_bits(t.grad, g)
        assert not trace.singles
        assert trace.batches == [(torch.float32, dtype, 12), (dtype, torch.float32, 12)]
    actual.backward(dy)
    for t, g in zip(targets, gradients, strict=True):
        _assert_bits(t.grad, g + g)
    live = (p for a in adapters for p in a.parameters())
    for p, original, saved in zip(live, optimizer.param_groups[0]["params"], before, strict=True):
        assert p is original and p.is_leaf and p.dtype == torch.float32
        _assert_bits(p, saved)


@pytest.mark.parametrize("shared", [True, False])
def test_retained_attention_split_vjps(cpu_attention, monkeypatch, shared):
    block, adapters, inputs, dy = _block(torch.float16)
    weights = tuple(p for a in adapters for p in a.parameters())
    targets = (*weights, inputs[0], inputs[2])
    expected = retain.run_retained_attention_block(block, *inputs)
    reference = torch.autograd.grad(expected, targets, dy)

    def scope():
        return batch_cast_lora_weights(block.proj.values(), retain._projection_dtype(block))

    # Test both a shared scope and the two insertion points in the real Function.
    if not shared:
        fn = retain._RetainAttentionBlockFn
        forward, backward = fn.forward, fn._backward

        def scoped_forward(ctx, *args):
            with scope():
                return forward(ctx, *args)

        def scoped_backward(ctx, grad):
            with scope():
                return backward(ctx, grad)

        monkeypatch.setattr(fn, "forward", staticmethod(scoped_forward))
        monkeypatch.setattr(fn, "_backward", staticmethod(scoped_backward))

    with _CastTrace(weights) as trace, scope() if shared else nullcontext():
        actual = retain.run_retained_attention_block(block, *inputs)
        _assert_bits(actual, expected)
        for keep in (True, False):
            grads = torch.autograd.grad(actual, targets, dy, retain_graph=keep)
            for g, ref in zip(grads, reference, strict=True):
                _assert_bits(g, ref)
    assert all(t.grad is None for t in targets)
    assert not trace.singles
    forward_batch = [(torch.float32, dy.dtype, 12)]
    replay_batches = ([] if shared else forward_batch) + [(dy.dtype, torch.float32, 6)] * 2
    assert trace.batches == forward_batch + replay_batches * 2


@pytest.mark.parametrize("mode", ["epilogue", "up_add", "delta"])
def test_projection_paths(mode):
    _, adapters, (x, _, _), dy = _block(torch.float16)
    adapter = adapters[0]
    weights = tuple(adapter.parameters())
    expected = adapter.compute_delta(x)
    ref = torch.autograd.grad(expected, (x, *weights), dy)
    with _CastTrace(weights) as trace, batch_cast_lora_weights([adapter], x.dtype):
        if mode == "epilogue":
            hidden, up = adapter._prepare_fused_epilogue_inputs(x)
            actual = F.linear(hidden, up)
        elif mode == "up_add":
            actual = adapter._forward_with_base(
                x, torch.zeros_like(x), up_add=lambda out, h, w: out + F.linear(h, w),
            )
        else:
            actual = adapter.compute_delta(x)
        grads = torch.autograd.grad(actual, (x, *weights), dy)
    _assert_bits(actual, expected)
    for g, expected_grad in zip(grads, ref, strict=True):
        _assert_bits(g, expected_grad)
    assert not trace.singles
    assert trace.batches == [(torch.float32, x.dtype, 2), (x.dtype, torch.float32, 2)]


def test_repeated_weight_widens_before_accumulation_and_unused_stays_none():
    adapter = LoRAModule("shared", nn.Linear(4, 4))
    weight = adapter.lora_down.weight
    with batch_cast_lora_weights([adapter], torch.float16):
        first = base._lora_weight(weight, torch.float16)
        second = base._lora_weight(weight, torch.float16)
        assert first.data_ptr() == second.data_ptr()
    # 1 + 2**-12 rounds to 1 in FP16.
    (first.sum() + second.sum() * 2**-12).backward()
    _assert_bits(weight.grad, torch.full_like(weight, 1 + 2**-12))
    assert adapter.lora_up.weight.grad is None


def test_replay_reconnects_weight_frozen_during_another_read():
    adapter = LoRAModule("replay", nn.Linear(4, 4))
    down, up = adapter.lora_down.weight, adapter.lora_up.weight
    with torch.no_grad(), batch_cast_lora_weights([adapter], torch.float16), torch.enable_grad():
        up.requires_grad_(False)
        first = base._lora_weight(down, torch.float16)
        up.requires_grad_(True)
        second = base._lora_weight(up, torch.float16)
    (first.sum() + second.sum()).backward()
    for w in (down, up):
        _assert_bits(w.grad, torch.ones_like(w))


def test_create_graph_preserves_second_derivative():
    adapter = LoRAModule("higher", nn.Linear(4, 4))
    weight = adapter.lora_down.weight
    with batch_cast_lora_weights([adapter], torch.float16):
        value = base._lora_weight(weight, torch.float16)
    grad, = torch.autograd.grad(value.square().sum(), weight, create_graph=True)
    grad2, = torch.autograd.grad(grad.sum(), weight)
    _assert_bits(grad2, torch.full_like(weight, 2))


def test_fallback_per_weight_and_version_change():
    _, adapters, (x, _, _), _ = _block(torch.float16)
    down = [a.lora_down for a in adapters]
    down[0].weight.requires_grad_(False)
    down[1].half()
    down[2].weight = nn.Parameter(down[2].weight.detach().t().contiguous().t())
    down[3].weight.register_hook(lambda g: g * 2)
    down[4].register_forward_pre_hook(lambda *args: None)
    down[5].to("meta")
    weights = [layer.weight for layer in down]
    up = adapters[0].lora_up.weight
    with _CastTrace((*weights, up)) as trace, batch_cast_lora_weights(adapters, x.dtype):
        fallback = [base._lora_weight(w, x.dtype) for w in weights]
        assert trace.batches == [(torch.float32, x.dtype, 6)]
        assert trace.singles == [id(w) for w in weights if w.dtype != x.dtype]
        assert not fallback[0].requires_grad and fallback[1] is weights[1]
        fallback[3].sum().backward()
        _assert_bits(weights[3].grad, torch.full_like(weights[3], 2))
        assert base._lora_weight(up, torch.float32) is up
        up.requires_grad_(False)
        assert not base._lora_weight(up, x.dtype).requires_grad
        up.requires_grad_(True)
        with torch.no_grad():
            up.fill_(3)
        _assert_bits(base._lora_weight(up, x.dtype), torch.full_like(up, 3, dtype=x.dtype))


def test_scope_cleanup_nesting_and_thread_isolation():
    adapter = LoRAModule("scope", nn.Linear(8, 8))
    weight = adapter.lora_down.weight
    assert base._LORA_BATCH_CAST.get() is None
    with batch_cast_lora_weights([adapter], torch.float16):
        outer = weakref.ref(base._LORA_BATCH_CAST.get())
        cached = weakref.ref(base._lora_weight(weight, torch.float16))
        copied = copy_context()
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(base._LORA_BATCH_CAST.get).result() is None
        with pytest.raises(RuntimeError, match="aborted"):
            with batch_cast_lora_weights([adapter], torch.bfloat16):
                inner = weakref.ref(base._LORA_BATCH_CAST.get())
                assert inner() is not outer()
                raise RuntimeError("aborted")
        assert inner() is None and base._LORA_BATCH_CAST.get() is outer()
        assert cached() is not None
    assert base._LORA_BATCH_CAST.get() is None
    assert cached() is None
    with _CastTrace([weight]) as trace:
        copied.run(base._lora_weight, weight, torch.float16)
    assert trace.singles == [id(weight)]
    del copied
    assert outer() is None
