"""CPU contracts for the opt-in QTIP Jetfire unpack cache."""

from __future__ import annotations

import gc

import pytest
import torch

from library.quantization import qtip_jetfire_cache as cache_module
from library.quantization.qtip_jetfire import dequantize_qtip_to_block_int8
from library.quantization.qtip_trellis import QtipConfig, QtipTrellisTensor, quantize_qtip_trellis


def _qweight(*, rows: int = 8, columns: int = 128, bits: int = 4, seed: int = 0) -> QtipTrellisTensor:
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn((rows, columns), generator=generator, dtype=torch.float32)
    config = QtipConfig(bits=bits, L=8, seq_len=16, seed=seed)
    return quantize_qtip_trellis(weight, config)


def _packed_signature(packed):
    return packed.shape, packed.scale_format, packed.codes.clone(), packed.scales.clone()


@pytest.mark.parametrize("scale_format", ("e8m0", "fp32", "e8m0_k128"))
@pytest.mark.parametrize("bits", (3, 4))
def test_cached_decode_is_numerically_equal_to_uncached(scale_format: str, bits: int) -> None:
    qweight = _qweight(bits=bits, seed=bits + len(scale_format))
    expected = dequantize_qtip_to_block_int8(qweight, scale_format=scale_format)
    with cache_module.QtipJetfireUnpackCache(max_bytes=1 << 20) as cache:
        actual = cache_module.cached_dequantize_qtip_to_block_int8(
            qweight, scale_format=scale_format, cache=cache,
        )
    actual_signature = _packed_signature(actual)
    expected_signature = _packed_signature(expected)
    assert actual_signature[:2] == expected_signature[:2]
    assert torch.equal(actual_signature[2], expected_signature[2])
    assert torch.equal(actual_signature[3], expected_signature[3])


def test_hit_miss_and_backward_release_accounting() -> None:
    qweight = _qweight(seed=11)
    with cache_module.QtipJetfireUnpackCache(max_bytes=1 << 20) as cache:
        first = cache_module.cached_dequantize_qtip_to_block_int8(qweight, cache=cache)
        second = cache_module.cached_dequantize_qtip_to_block_int8(qweight, cache=cache)
        assert first is second
        assert cache.stats()["hits"] == 1
        assert cache.stats()["misses"] == 1
        assert cache.mark_backward_consumed(qweight, "e8m0") is True
        assert cache.stats()["current_bytes"] == 0
        assert cache.stats()["entries"] == 0


def test_lru_evicts_oldest_and_never_exceeds_budget() -> None:
    first, second, third = (_qweight(rows=32, columns=128, seed=i) for i in (1, 2, 3))
    one_entry = cache_module.estimate_layer_unpack_bytes((32, 128))
    with cache_module.QtipJetfireUnpackCache(max_bytes=one_entry * 2) as cache:
        cache_module.cached_dequantize_qtip_to_block_int8(first, cache=cache)
        cache_module.cached_dequantize_qtip_to_block_int8(second, cache=cache)
        cache_module.cached_dequantize_qtip_to_block_int8(third, cache=cache)
        assert cache.stats()["current_bytes"] == one_entry * 2
        assert cache.stats()["current_bytes"] <= cache.max_bytes
        assert cache.stats()["evictions"] == 1
        cache_module.cached_dequantize_qtip_to_block_int8(first, cache=cache)
        assert cache.stats()["misses"] == 4


def test_oversize_bypass_preserves_smaller_entry() -> None:
    small = _qweight(rows=32, columns=128, seed=21)
    large = _qweight(rows=64, columns=256, seed=22)
    budget = cache_module.estimate_layer_unpack_bytes((32, 128))
    assert cache_module.estimate_layer_unpack_bytes((64, 256)) > budget
    with cache_module.QtipJetfireUnpackCache(max_bytes=budget) as cache:
        cache_module.cached_dequantize_qtip_to_block_int8(small, cache=cache)
        cache_module.cached_dequantize_qtip_to_block_int8(large, cache=cache)
        assert cache.stats()["skipped_oversize"] == 1
        assert cache.stats()["entries"] == 1
        assert cache.stats()["current_bytes"] == budget
        cache_module.cached_dequantize_qtip_to_block_int8(small, cache=cache)
        assert cache.stats()["hits"] == 1


def test_zero_budget_is_a_disabled_fast_path() -> None:
    qweight = _qweight(seed=31)
    with cache_module.QtipJetfireUnpackCache(max_bytes=0) as cache:
        first = cache_module.cached_dequantize_qtip_to_block_int8(qweight, cache=cache)
        second = cache_module.cached_dequantize_qtip_to_block_int8(qweight, cache=cache)
        assert first is not second
        assert cache.stats()["entries"] == 0
        assert cache.stats()["current_bytes"] == 0
        assert cache.stats()["hits"] == cache.stats()["misses"] == 0


def test_nested_contexts_restore_active_cache_and_clear_on_exception() -> None:
    qweight = _qweight(seed=41)
    outer = cache_module.QtipJetfireUnpackCache(max_bytes=1 << 20)
    inner = cache_module.QtipJetfireUnpackCache(max_bytes=1 << 20)
    with outer:
        cache_module.cached_dequantize_qtip_to_block_int8(qweight)
        assert cache_module.get_active_unpack_cache() is outer
        with pytest.raises(RuntimeError, match="scope failure"):
            with inner:
                cache_module.cached_dequantize_qtip_to_block_int8(qweight)
                assert cache_module.get_active_unpack_cache() is inner
                raise RuntimeError("scope failure")
        assert inner.stats()["entries"] == 0
        assert cache_module.get_active_unpack_cache() is outer
        assert outer.stats()["entries"] == 1
    assert outer.stats()["entries"] == 0
    assert cache_module.get_active_unpack_cache() is None


def test_version_bump_and_garbage_collection_cannot_serve_stale_entry() -> None:
    qweight = _qweight(seed=51)
    with cache_module.QtipJetfireUnpackCache(max_bytes=1 << 20) as cache:
        first = cache_module.cached_dequantize_qtip_to_block_int8(qweight, cache=cache)
        qweight.packed_codes[0].add_(1)
        second = cache_module.cached_dequantize_qtip_to_block_int8(qweight, cache=cache)
        assert first is not second
        assert cache.stats()["misses"] == 2

        old_codes = qweight.packed_codes
        old_scales = qweight.scales
        del qweight
        del old_codes, old_scales
        gc.collect()
        assert cache.stats()["entries"] == 1


def test_dynamic_provider_and_block_swap_sources_skip_retention(monkeypatch) -> None:
    qweight = _qweight(seed=61)
    def provider() -> QtipTrellisTensor:
        return qweight
    with cache_module.QtipJetfireUnpackCache(max_bytes=1 << 20) as cache:
        cache_module.cached_dequantize_qtip_to_block_int8(provider, cache=cache)
        assert cache.stats()["skipped_unsafe"] == 1
        assert cache.stats()["entries"] == 0

        block_swap_qtip = type(
            "BlockSwapQtip",
            (),
            {"is_block_swap_enabled": True, "qweight": qweight},
        )()

        cache_module.cached_dequantize_qtip_to_block_int8(block_swap_qtip, cache=cache)
        assert cache.stats()["skipped_unsafe"] == 2
        assert cache.stats()["entries"] == 0

    with cache_module.QtipJetfireUnpackCache(max_bytes=1 << 20) as cache:
        cache_module.cached_dequantize_qtip_to_block_int8(
            provider, cache=cache, allow_dynamic_provider=True,
        )
        assert cache.stats()["entries"] == 1


def test_allow_cache_false_does_not_retain_tensor() -> None:
    qweight = _qweight(seed=71)
    with cache_module.QtipJetfireUnpackCache(max_bytes=1 << 20) as cache:
        first = cache_module.cached_dequantize_qtip_to_block_int8(
            qweight, cache=cache, allow_cache=False,
        )
        second = cache_module.cached_dequantize_qtip_to_block_int8(
            qweight, cache=cache, allow_cache=False,
        )
        assert first is not second
        assert cache.stats()["entries"] == 0


def test_step_scope_marks_forward_and_releases_final_backward_use() -> None:
    qweight = _qweight(seed=81)
    with cache_module.QtipJetfireUnpackCache(max_bytes=1 << 20) as cache:
        with cache.step_scope() as step:
            cache_module.cached_dequantize_qtip_to_block_int8(qweight, cache=step)
            assert cache.stats()["entries"] == 1
            assert cache.mark_backward_consumed(qweight, "e8m0") is True
            assert cache.stats()["current_bytes"] == 0


def test_memory_planning_for_moss_and_krea_shapes() -> None:
    moss_shapes = [(3072, 3072), (16384, 3072), (3072, 8192)] * 42
    moss = cache_module.recommend_unpack_cache_bytes(
        moss_shapes, vram_budget_bytes=512 * 1024**2, scale_format="e8m0",
    )
    assert moss["layer_count"] == 126
    assert moss["total_bytes"] == sum(
        cache_module.estimate_layer_unpack_bytes(shape) for shape in moss_shapes
    )
    assert moss["fits_all"] is False
    assert moss["layers_fit"] < 126

    krea_shapes = [(3072, 3072), (3072, 12288), (12288, 3072)] * 12
    krea = cache_module.recommend_unpack_cache_bytes(
        krea_shapes, vram_budget_bytes=512 * 1024**2, scale_format="fp32",
    )
    assert krea["layer_count"] == 36
    assert krea["layers_fit"] <= krea["layer_count"]
    assert krea["fit_bytes"] <= 512 * 1024**2


def test_two_pass_decode_count_is_n_with_bounded_memory(monkeypatch) -> None:
    qweights = [_qweight(rows=32, columns=128, seed=91 + index) for index in range(4)]
    original = cache_module.dequantize_qtip_to_block_int8
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(cache_module, "dequantize_qtip_to_block_int8", counted)
    one_entry = cache_module.estimate_layer_unpack_bytes((32, 128))
    with cache_module.QtipJetfireUnpackCache(max_bytes=one_entry * len(qweights)) as cache:
        for qweight in qweights:
            cache_module.cached_dequantize_qtip_to_block_int8(qweight, cache=cache)
        for qweight in reversed(qweights):
            cache_module.cached_dequantize_qtip_to_block_int8(qweight, cache=cache)
        assert calls == len(qweights)
        assert cache.dequantize_counts() == len(qweights)
        assert cache.stats()["current_bytes"] <= cache.max_bytes
