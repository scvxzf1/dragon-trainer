"""CPU coverage of the live QTIP Jetfire unpack cache and microbatch lifetime."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from library.quantization import qtip_jetfire as single
from library.quantization import qtip_jetfire_cache as caching
from library.quantization.qtip_jetfire_shared import project_qtip_shared_input, qtip_jetfire_shared_linear
from library.quantization.qtip_trellis import QtipConfig, quantize_qtip_trellis
from library.runtime.block_swap_payload import set_block_swap_payload_placement
from library.training import loop
from tests.window_replay_harness import RealAcceleratorHarness


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _rand(*shape, seed=13):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _weight(rows=7, columns=64, bits=3):
    return quantize_qtip_trellis(_rand(rows, columns, seed=rows), QtipConfig(bits=bits, L=8, seq_len=8))


@pytest.fixture
def decodes(monkeypatch):
    # Count the decoder itself on both paths, independently of the cache counters.
    records = []
    decode = single.dequantize_qtip_to_block_int8

    def record(*args, **kwargs):
        packed = decode(*args, **kwargs)
        records.append((packed.codes.clone(), packed.scales.clone()))
        return packed

    for module in (single, caching):
        monkeypatch.setattr(module, "dequantize_qtip_to_block_int8", record)
    return records


def _assert_empty(cache):
    assert cache.stats()["entries"] == cache.stats()["current_bytes"] == 0
    assert caching.get_active_unpack_cache() is None


@pytest.mark.parametrize("ways", (1, 3), ids=("linear", "qkv"))
@pytest.mark.parametrize("scale_format", ("e8m0", "fp32", "e8m0_k128"))
@pytest.mark.parametrize("bits", (3, 4))
def test_cached_forward_backward_exact(ways, scale_format, bits, decodes):
    layers = [
        single.QtipJetfireLinear(_weight(rows, bits=bits), scale_format=scale_format)
        for rows in (7, 9, 11)[:ways]
    ]
    weights = [layer.qweight for layer in layers]
    payload = [t for w in weights for t in (w.packed_codes, w.scales)]

    def run():
        x = _rand(2, 3, 64).bfloat16().requires_grad_()
        if ways == 1:
            outputs = (layers[0](x),)
        else:
            outputs = qtip_jetfire_shared_linear(x, weights, scale_format=scale_format)
        saved = outputs[0].grad_fn.saved_tensors
        assert len(saved) == 2 * ways
        assert all(a is b for a, b in zip(saved, payload, strict=True))
        torch.autograd.backward(outputs, [_rand(*y.shape).to(y) for y in outputs])
        return (*outputs, x.grad)

    expected = run()
    assert len(decodes) == 2 * ways
    baseline = decodes[:ways]
    decodes.clear()
    with caching.QtipJetfireUnpackCache(1 << 20) as cache:
        actual = run()
        assert len(decodes) == cache.dequantize_counts() == ways
        stats = cache.stats()
        assert stats["misses"] == stats["hits"] == stats["entries"] == ways
        assert stats["current_bytes"] > 0
    _assert_empty(cache)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(decodes, baseline, rtol=0, atol=0)


@pytest.mark.parametrize("shared", (False, True))
def test_provider_resolves_once_per_pass_and_bypasses_cache(shared, decodes):
    weight = _weight()
    calls = []

    def provider():
        calls.append(1)
        return weight

    x = _rand(3, 64).requires_grad_()
    with caching.QtipJetfireUnpackCache(1 << 20) as cache:
        if shared:
            y, other = qtip_jetfire_shared_linear(x, [provider, _weight(9)])
            assert len(y.grad_fn.saved_tensors) == 2
            loss = y.sum() + other.sum()
        else:
            y = single.qtip_jetfire_linear(x, provider)
            assert y.grad_fn.saved_tensors == ()
            loss = y.sum()
        assert len(calls) == 1
        loss.backward()
        assert len(calls) == 2
        assert len(decodes) == 2 + int(shared)
        assert cache.stats()["hits"] == cache.stats()["misses"] == int(shared)
    _assert_empty(cache)


@pytest.mark.parametrize("shared", (False, True))
@pytest.mark.parametrize("placed", (False, True))
def test_managed_payload_never_reuses_borrowed_slot(shared, placed, decodes):
    layer = single.QtipJetfireLinear(_weight(), block_swap=True)
    set_block_swap_payload_placement(layer, active=placed)
    x = _rand(3, 64).requires_grad_()
    with caching.QtipJetfireUnpackCache(1 << 20) as cache:
        y = project_qtip_shared_input([layer], x)[0] if shared else layer(x)
        assert y.grad_fn.saved_tensors == ()
        assert y.count_nonzero() > 0
        layer.scales.zero_()
        y.sum().backward()
        assert x.grad.count_nonzero() == 0
        assert len(decodes) == 2
        assert cache.stats()["hits"] == cache.stats()["misses"] == 0
        assert cache.stats()["peak_bytes"] == 0
    _assert_empty(cache)


@pytest.mark.parametrize("budget", (None, 0))
def test_disabled_unpack_uses_direct_decode(budget, decodes, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("disabled path entered cached decoder")

    monkeypatch.setattr(caching, "cached_dequantize_qtip_to_block_int8", unexpected)
    context = nullcontext() if budget is None else caching.QtipJetfireUnpackCache(budget)
    with context as cache:
        single.QtipJetfireLinear(_weight())(_rand(3, 64).requires_grad_()).sum().backward()
        assert len(decodes) == 2
        if cache is not None:
            assert cache.stats()["hits"] == cache.stats()["misses"] == cache.dequantize_counts() == 0


@pytest.mark.parametrize("reentrant", (False, True))
def test_checkpoint_recomputation_and_reuse_keep_entry_until_exit(reentrant):
    layer = single.QtipJetfireLinear(_weight())
    x = _rand(3, 64).requires_grad_()
    with caching.QtipJetfireUnpackCache(1 << 20) as cache:
        checkpoint(layer, x, use_reentrant=reentrant).sum().backward()
        assert cache.stats()["hits"] == 2
        layer(x).sum().backward()
        assert cache.stats()["hits"] == 4
        assert cache.dequantize_counts() == 1
    _assert_empty(cache)


@pytest.mark.parametrize("enabled, budget", ((False, 256), (True, 0), (True, None)))
def test_loop_skips_disabled_cache(enabled, budget, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("disabled path resolved options or allocated a cache")

    monkeypatch.setattr(loop, "resolve_qtip_jetfire_options", unexpected)
    monkeypatch.setattr(caching, "QtipJetfireUnpackCache", unexpected)
    args = SimpleNamespace(qtip_jetfire=enabled, qtip_jetfire_cache_mib=budget)
    assert isinstance(loop._qtip_unpack_cache_context(args), nullcontext)


def test_loop_cache_budget_and_exception_exit():
    args = SimpleNamespace(qtip_jetfire=True, qtip_jetfire_cache_mib=256)
    context = loop._qtip_unpack_cache_context(args)
    assert isinstance(context, caching.QtipJetfireUnpackCache)
    assert context.max_bytes == 256 * 1024 * 1024
    with pytest.raises(RuntimeError, match="interrupted"), context as cache:
        single.QtipJetfireLinear(_weight())(_rand(3, 64))
        assert cache.stats()["entries"] == 1
        raise RuntimeError("interrupted")
    _assert_empty(cache)


@pytest.fixture
def training(monkeypatch):
    harness = RealAcceleratorHarness(monkeypatch, num_steps=2, total_batches=2)
    multithreaded = torch.autograd.is_multithreading_enabled()
    try:
        harness.state.args.qtip_jetfire = True
        harness.state.args.qtip_jetfire_cache_mib = 1
        yield harness
    finally:
        harness.close()
        assert torch.autograd.is_multithreading_enabled() == multithreaded


def test_microbatch_cache_cleared_before_optimizer_and_nan_replay(training, monkeypatch):
    layer = single.QtipJetfireLinear(_weight(columns=2))
    caches = []
    step = training.optimizer.step
    multithreaded = torch.autograd.is_multithreading_enabled()

    def process_batch(ctx, batch, is_train):
        cache = caching.get_active_unpack_cache()
        assert cache is not None and cache not in caches
        assert not torch.autograd.is_multithreading_enabled()
        caches.append(cache)
        loss = layer(training.model(batch)).square().mean()
        # Nonfinite loss with finite dY exercises the loop's window replay.
        return loss + float("nan") if len(caches) == 1 else loss

    def check_step(*args, **kwargs):
        _assert_empty(caches[-1])
        assert torch.autograd.is_multithreading_enabled() == multithreaded
        return step(*args, **kwargs)

    training.trainer.process_batch = process_batch
    monkeypatch.setattr(training.optimizer, "step", check_step)
    loop._run_epoch_steps(training.trainer, training.state, 0)
    assert training.state.window_replays == training.applied == 1
    assert len(caches) == 4
    for cache in caches:
        assert cache.stats()["hits"] == cache.stats()["misses"] == 1
        _assert_empty(cache)


@pytest.mark.parametrize("error", (torch.OutOfMemoryError, ValueError))
def test_microbatch_releases_cache_on_forward_oom_or_nonfinite_backward(training, error):
    layer = single.QtipJetfireLinear(_weight(columns=2))
    caches = []

    def process_batch(ctx, batch, is_train):
        loss = layer(training.model(batch)).square().mean()
        caches.append(caching.get_active_unpack_cache())
        if error is torch.OutOfMemoryError:
            raise torch.OutOfMemoryError("injected forward OOM")
        return loss * float("nan")

    training.trainer.process_batch = process_batch
    with pytest.raises(error, match="injected forward OOM|Tensor must be finite"):
        loop._run_microbatch(training.trainer, training.state, training.data[0])
    assert caches[0].stats()["peak_bytes"] > 0
    _assert_empty(caches[0])
