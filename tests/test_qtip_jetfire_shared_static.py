from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from weakref import ref

import pytest
import torch
from torch import nn

from library.quantization import qtip_jetfire as single
from library.quantization import qtip_jetfire_shared as shared
from library.quantization.jetfire_triton import (
    JetfireTritonLinear,
    _linear_product,
    _linear_quantize,
)
from library.quantization.qtip_jetfire import QtipJetfireLinear, qtip_jetfire_linear
from library.quantization.qtip_jetfire_shared import (
    project_qtip_shared_input,
    qtip_jetfire_shared_linear,
)
from library.quantization.qtip_trellis import (
    QtipConfig,
    QtipTrellisTensor,
    quantize_qtip_trellis,
)
from library.runtime.block_swap_payload import set_block_swap_payload_placement
from networks.lora_modules.lora import LoRAModule


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    _weight.cache_clear()
    torch.set_num_threads(previous)


def _rand(*shape: int, seed: int = 17) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


@lru_cache(maxsize=64)
def _weight(n: int, k: int = 64, bits: int = 3, seed: int = 5) -> QtipTrellisTensor:
    config = QtipConfig(bits=bits, L=8, seq_len=7, seed=seed)
    return quantize_qtip_trellis(_rand(n, k, seed=n) / 8, config)


@pytest.fixture
def calls(monkeypatch):
    # Instrument both paths so a fallback to N separate projections cannot pass.
    forward, inverse = [], []
    rotate = single.rotate_and_quantize_activation
    hadamard = single._apply_hadamard64

    def count_forward(x, config, padded_cols, **kwargs):
        forward.append((padded_cols, kwargs["scale_format"], kwargs["stochastic_rounding"]))
        return rotate(x, config, padded_cols, **kwargs)

    def count_hadamard(x, *args, **kwargs):
        if kwargs.get("inverse"):
            inverse.append(x.dtype)
        return hadamard(x, *args, **kwargs)

    for module in (shared, single):
        monkeypatch.setattr(module, "rotate_and_quantize_activation", count_forward)
        monkeypatch.setattr(module, "_apply_hadamard64", count_hadamard)
    return forward, inverse


def _check_parity(
    ways: int,
    bits: int,
    scale_format: str,
    with_bias: bool,
    device: str,
    dtype: torch.dtype,
) -> None:
    k = 64 if scale_format == "e8m0_k128" else 70
    widths = (37, 19, 11, 1)[:ways]
    weights = []
    for n in widths:
        w = _weight(n, k, bits)
        weights.append(replace(w, packed_codes=w.packed_codes.to(device), scales=w.scales.to(device)))
    x = _rand(2, 5, k * 2).to(device, dtype)[..., ::2].requires_grad_()
    assert not x.is_contiguous()
    biases = [_rand(n).to(device, dtype).requires_grad_() for n in widths] if with_bias else []
    options = {
        "scale_format": scale_format,
        "backward_scale_format": "e8m0" if ways == 4 else "fp32",
        "stochastic_rounding": False,
    }
    expected = tuple(
        qtip_jetfire_linear(x, w, biases[i] if with_bias else None, **options) for i, w in enumerate(weights)
    )
    actual = qtip_jetfire_shared_linear(x, weights, biases or None, **options)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = tuple(_rand(n, 2, 5, seed=n + 1).to(device, dtype).movedim(0, -1) for n in widths)
    ref_dx, *ref_db = torch.autograd.grad(expected, (x, *biases), upstream)
    dx, *db = torch.autograd.grad(actual, (x, *biases), upstream)
    torch.testing.assert_close(db, ref_db, rtol=0, atol=0)
    # One FP32 sum before H64 changes the final rounding relative to independent inverses.
    if dtype == torch.float32:
        torch.testing.assert_close(dx, ref_dx, rtol=1e-5, atol=2e-6)
    else:
        assert (dx.float() - ref_dx.float()).norm() < 0.01 * ref_dx.float().norm()


@pytest.mark.parametrize("ways", (3, 4))
@pytest.mark.parametrize("bits", (2, 3, 4))
@pytest.mark.parametrize("scale_format", ("e8m0", "fp32", "e8m0_k128"))
@pytest.mark.parametrize("with_bias", (False, True))
def test_shared_matches_individual(ways, bits, scale_format, with_bias):
    _check_parity(ways, bits, scale_format, with_bias, "cpu", torch.float32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("ways,bits,scale_format", [(3, 3, "e8m0"), (4, 4, "fp32"), (3, 2, "e8m0_k128")])
def test_shared_matches_individual_cuda(ways, bits, scale_format):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QTIP Block INT8 requires SM80+")
    _check_parity(ways, bits, scale_format, True, "cuda", torch.bfloat16)


@pytest.mark.parametrize("ways", (3, 4))
@pytest.mark.parametrize("sr", (False, True))
def test_one_rotation_and_inverse_for_compatible_mixed_bits(calls, ways, sr):
    scale_format = "e8m0" if sr else "e8m0_k128"
    modules = [
        QtipJetfireLinear(_weight(n, bits=bits), scale_format=scale_format, stochastic_rounding=sr)
        for n, bits in [(37, 4), (9, 2), (15, 3), (1, 4)][:ways]
    ]
    x = _rand(7, 64).bfloat16().requires_grad_()
    outputs = project_qtip_shared_input(modules, x)
    assert len(outputs) == ways
    assert calls == ([(64 if sr else 128, scale_format, False)], [])
    sum(y.float().square().sum() for y in outputs).backward()
    assert x.grad is not None and x.grad.isfinite().all()
    assert len(calls[0]) == 1 and calls[1] == [x.dtype]


def test_bf16_sum_matches_individual_dx_dtype_for_low_bandwidth():
    w = _weight(37)
    small = replace(w, scales=w.scales / 1024)
    x = _rand(7, 64).bfloat16().requires_grad_()
    dy = _rand(7, 37).bfloat16()
    outputs = qtip_jetfire_shared_linear(x, [w, small, w])
    (dx,) = torch.autograd.grad(outputs, x, (dy, dy, -dy))
    packed_dy = _linear_quantize(dy, scale_format="fp32")
    p_w = _linear_product(packed_dy, single.dequantize_qtip_to_block_int8(w), dtype=x.dtype)
    p_s = _linear_product(packed_dy, single.dequantize_qtip_to_block_int8(small), dtype=x.dtype)
    rotated = (p_w + p_s) - p_w
    expected = single._apply_hadamard64(rotated, w.config, 64, x.dtype, inverse=True)
    assert dx.dtype == x.dtype and dx.isfinite().all()
    torch.testing.assert_close(dx, expected, rtol=0, atol=0)


@pytest.mark.parametrize("k,padded", [(64, 128), (129, 256)])
def test_k128_heterogeneous_branches_reach_inverse_as_x_dtype_sum(monkeypatch, k, padded):
    weights = [_weight(37, k, 4), _weight(19, k, 2), _weight(7, k, 3)]
    x = _rand(2, 5, k).bfloat16().requires_grad_()
    upstream = tuple(_rand(2, 5, w.shape[0], seed=i).bfloat16() for i, w in enumerate(weights))
    parts = [
        _linear_product(
            _linear_quantize(dy.flatten(0, 1), scale_format="fp32"),
            single.dequantize_qtip_to_block_int8(w, scale_format="e8m0_k128"),
            dtype=x.dtype,
        )
        for dy, w in zip(upstream, weights, strict=True)
    ]
    expected_rot = sum(parts)
    seen = []

    def check_inverse(matrix, config, out_cols, dtype, *, inverse):
        seen.append((matrix.shape, out_cols, dtype, inverse))
        torch.testing.assert_close(matrix, expected_rot, rtol=0, atol=0)
        return single._apply_hadamard64(matrix, config, out_cols, dtype, inverse=inverse)

    monkeypatch.setattr(shared, "_apply_hadamard64", check_inverse)
    outputs = qtip_jetfire_shared_linear(x, weights, scale_format="e8m0_k128")
    (dx,) = torch.autograd.grad(outputs, x, upstream)
    assert seen == [((10, padded), k, x.dtype, True)]
    expected = single._apply_hadamard64(expected_rot, weights[0].config, k, x.dtype, inverse=True)
    torch.testing.assert_close(dx, expected.reshape_as(x), rtol=0, atol=0)


@pytest.mark.parametrize("backward_format", ["fp32", "e8m0"])
def test_shared_sr_reuses_one_activation_and_quantizes_each_active_dy(monkeypatch, calls, backward_format):
    w = _weight(37, bits=4)
    x = _rand(2, 5, 64).bfloat16().requires_grad_()
    upstream = tuple(_rand(37, 2, 5, seed=i).bfloat16().movedim(0, -1) for i in (13, 29))
    originals = tuple(dy.clone() for dy in upstream)
    activations, quantized, used = [], [], []

    def record_product(left, right, **kwargs):
        (activations if kwargs.get("transpose_right") else used).append(left)
        return _linear_product(left, right, **kwargs)

    def record_dy(dy, *, scale_format, stochastic_rounding):
        assert scale_format == backward_format and stochastic_rounding is True
        torch.testing.assert_close(dy, originals[len(quantized)].reshape(-1, 37), rtol=0, atol=0)
        packed = _linear_quantize(dy, scale_format=scale_format, stochastic_rounding=stochastic_rounding)
        quantized.append(packed)
        return packed

    monkeypatch.setattr(shared, "_linear_product", record_product)
    monkeypatch.setattr(shared, "_linear_quantize", record_dy)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        q, _, v = qtip_jetfire_shared_linear(
            x, [w, _weight(9), w], backward_scale_format=backward_format, stochastic_rounding=True
        )
        assert len(activations) == 3 and all(a is activations[0] for a in activations)
        torch.testing.assert_close(q, v, rtol=0, atol=0)
        (dx,) = torch.autograd.grad((q, v), x, upstream)
    assert calls == ([(64, "e8m0", False)], [torch.bfloat16])
    assert len(quantized) == len(used) == 2 and used[0] is not used[1]
    assert all(a is b for a, b in zip(quantized, used, strict=True))
    torch.testing.assert_close(upstream, originals, rtol=0, atol=0)
    assert dx.isfinite().all()


@pytest.mark.parametrize("providers", [(), (0, 2), (0, 1, 2)])
@pytest.mark.parametrize("needs_x,grad_enabled", [(True, True), (False, True), (True, False)])
def test_only_resident_codes_and_scales_saved(providers, needs_x, grad_enabled):
    weights = [_weight(11, bits=3), _weight(7, bits=4), _weight(9, bits=3)]
    sources = [(lambda w=w: w) if i in providers else w for i, w in enumerate(weights)]
    x = _rand(2, 64).bfloat16().requires_grad_(needs_x)
    bias = _rand(7).bfloat16().requires_grad_()
    saved = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    with torch.set_grad_enabled(grad_enabled), torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        outputs = qtip_jetfire_shared_linear(x, sources, [None, bias, None])
    expected = [
        t
        for i, w in enumerate(weights)
        if needs_x and grad_enabled and i not in providers
        for t in (w.packed_codes, w.scales)
    ]
    assert [t.data_ptr() for t in saved] == [t.data_ptr() for t in expected]
    assert [t.dtype for t in saved] == [torch.uint8, torch.float32] * (len(expected) // 2)
    if not grad_enabled:
        assert all(y.grad_fn is None for y in outputs)
        return
    assert [y.requires_grad for y in outputs] == [needs_x, True, needs_x]
    assert [t.data_ptr() for t in outputs[1].grad_fn.saved_tensors] == [t.data_ptr() for t in expected]
    sum(y.sum() for y in outputs).backward()
    assert (x.grad is not None) == needs_x
    torch.testing.assert_close(bias.grad, torch.full_like(bias, 2))


def test_unused_grad_skips_provider_quantization_and_bias(monkeypatch, calls):
    x = _rand(4, 64).requires_grad_()
    weights = [_weight(n) for n in (11, 7, 9, 13)]
    biases = [_rand(w.shape[0]).requires_grad_(i != 2) for i, w in enumerate(weights)]
    loads, quantized = [], []

    def load(index):
        loads.append(index)
        return weights[index]

    def record(dy, **kwargs):
        quantized.append(dy.shape[1])
        return _linear_quantize(dy, **kwargs)

    monkeypatch.setattr(shared, "_linear_quantize", record)
    outputs = qtip_jetfire_shared_linear(
        x, [weights[0], lambda: load(1), weights[2], lambda: load(3)], biases
    )
    (outputs[2].sum() + outputs[3].sum()).backward()
    assert loads == [1, 3, 3] and quantized == [9, 13]
    assert all(b.grad is None for b in biases[:3])
    torch.testing.assert_close(biases[3].grad, torch.full_like(biases[3], 4))
    assert len(calls[0]) == len(calls[1]) == 1
    expected = sum(qtip_jetfire_linear(x, w).sum() for w in weights[2:])
    torch.testing.assert_close(x.grad, torch.autograd.grad(expected, x)[0], rtol=1e-5, atol=2e-6)


def test_empty_rows_skip_all_transforms(calls):
    x = torch.empty(2, 0, 64, requires_grad=True)
    bias = _rand(7).requires_grad_()
    outputs = qtip_jetfire_shared_linear(x, [_weight(11), _weight(7)], [None, bias])
    assert [y.shape for y in outputs] == [(2, 0, 11), (2, 0, 7)]
    assert outputs[0].grad_fn.saved_tensors == ()
    outputs[1].sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape
    torch.testing.assert_close(bias.grad, torch.zeros_like(bias))
    assert calls == ([], [])


def test_active_swap_reloads_payload_without_saving_slot_views():
    modules = [QtipJetfireLinear(_weight(n), _rand(n), block_swap=True) for n in (7, 11)]
    for module in modules:
        set_block_swap_payload_placement(module, active=True)
    x = _rand(64).requires_grad_()
    outputs = project_qtip_shared_input(modules, x)
    assert outputs[0].grad_fn.saved_tensors == ()
    sum(y.sum() for y in outputs).backward()
    assert x.grad.shape == (64,) and x.grad.isfinite().all()


def test_frozen_outputs_and_bias_only_backward_never_reload_providers(calls):
    x = _rand(4, 64).half()
    bias = _rand(11).half().requires_grad_()
    weights = [_weight(7), _weight(11)]
    frozen = qtip_jetfire_shared_linear(x, weights)
    assert all(y.grad_fn is None for y in frozen)
    providers = [iter([w]).__next__ for w in weights]
    outputs = qtip_jetfire_shared_linear(x, providers, [None, bias])
    assert outputs[1].grad_fn.saved_tensors == ()
    outputs[1].sum().backward()
    torch.testing.assert_close(bias.grad, torch.full_like(bias, 4))
    assert len(calls[0]) == 2 and not calls[1]


def test_provider_reloads_without_pinning_tensors_across_retained_backward():
    w = _weight(11)
    refs = []

    def provider():
        codes, scales = w.packed_codes.clone(), w.scales.clone()
        refs.extend((ref(codes), ref(scales)))
        return replace(w, packed_codes=codes, scales=scales)

    x = _rand(4, 64).requires_grad_()
    (y,) = qtip_jetfire_shared_linear(x, [provider])
    assert y.grad_fn.saved_tensors == () and all(r() is None for r in refs)
    for count in (2, 3):
        (dx,) = torch.autograd.grad(y.sum(), x, retain_graph=True)
        assert dx.isfinite().all() and len(refs) == 2 * count
        assert y.grad_fn.saved_tensors == () and all(r() is None for r in refs)


@pytest.mark.parametrize("mismatch", ["shape", "sign_mask", "config", "device"])
def test_provider_rejects_changed_payload_before_backward_quantization(mismatch, calls):
    w = _weight(11)
    changed = {
        "shape": _weight(9),
        "sign_mask": _weight(11, seed=6),
        "config": _weight(11, bits=4),
        "device": replace(w, packed_codes=w.packed_codes.to("meta")),
    }[mismatch]
    weights = iter([w, changed])
    x = _rand(4, 64).requires_grad_()
    (y,) = qtip_jetfire_shared_linear(x, [weights.__next__], stochastic_rounding=True)
    assert y.grad_fn.saved_tensors == ()
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match=f"provider.*{mismatch}"):
        y.sum().backward()
    assert torch.equal(torch.get_rng_state(), rng)
    assert not calls[1] and x.grad is None


def test_incompatible_groups_split_without_reordering(calls):
    modules = [
        QtipJetfireLinear(_weight(7)),
        QtipJetfireLinear(_weight(11, seed=6)),
        QtipJetfireLinear(_weight(15), scale_format="fp32"),
        QtipJetfireLinear(_weight(3), backward_scale_format="e8m0"),
        QtipJetfireLinear(_weight(19, bits=2)),
        QtipJetfireLinear(_weight(13, seed=6, bits=4)),
    ]
    x = _rand(4, 64).requires_grad_()
    actual = project_qtip_shared_input(modules, x)
    sum(y.sum() for y in actual).backward()
    assert len(calls[0]) == len(calls[1]) == 4
    expected = tuple(module(x) for module in modules)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    (dx,) = torch.autograd.grad(sum(y.sum() for y in expected), x)
    torch.testing.assert_close(x.grad, dx, rtol=1e-5, atol=2e-6)


def _adapter(module: nn.Module, seed: int, *, dropout: float | None = None) -> LoRAModule:
    adapter = LoRAModule(f"lora_{seed}", module, multiplier=0.75, lora_dim=4, alpha=3, dropout=dropout)
    with torch.no_grad():
        adapter.lora_down.weight.copy_(_rand(4, module.in_features, seed=seed) / 8)
        adapter.lora_up.weight.copy_(_rand(module.out_features, 4, seed=seed + 1) / 2)
    return adapter


@pytest.mark.parametrize("middle", ["bf16", "jetfire"])
@pytest.mark.parametrize("dropout", [None, 0.25])
def test_mixed_aqlora_exact_outputs_and_adapter_gradients(calls, middle, dropout):
    q = QtipJetfireLinear(_weight(11, bits=4))
    k = (
        nn.Linear(64, 9, dtype=torch.bfloat16).requires_grad_(False)
        if middle == "bf16"
        else JetfireTritonLinear(_rand(9, 64).bfloat16() / 8, mode="bidirectional_int8")
    )
    v = QtipJetfireLinear(_weight(7))
    modules = [q, k, v]
    adapters = [_adapter(layer, i + 10, dropout=dropout) for i, layer in enumerate([q, q, k, v])]
    for adapter in adapters:
        adapter.apply_to()
    v._qtip_lora_modules = [adapters[-1]]  # Registration and monkey-patch must not double count.
    params = tuple(p for a in adapters for p in (a.lora_down.weight, a.lora_up.weight))
    x = _rand(2, 5, 64).bfloat16().requires_grad_()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(23)
        before_forward = torch.get_rng_state()
        actual = project_qtip_shared_input(modules, x)
        after_forward = torch.get_rng_state()
        assert torch.equal(before_forward, after_forward) == (dropout is None)
        upstream = tuple(_rand(*y.shape, seed=i).bfloat16() for i, y in enumerate(actual))
        dx, *grads = torch.autograd.grad(actual, (x, *params), upstream)
        assert calls == ([(64, "e8m0", False)], [torch.bfloat16])
        torch.default_generator.manual_seed(23)
        expected = tuple(module(x) for module in modules)
        assert torch.equal(torch.get_rng_state(), after_forward)
    ref_dx, *ref_grads = torch.autograd.grad(expected, (x, *params), upstream)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert all(g.count_nonzero() for g in grads)
    torch.testing.assert_close(grads, ref_grads, rtol=0, atol=0)
    assert (dx.float() - ref_dx.float()).norm() < 0.012 * ref_dx.float().norm()


@pytest.mark.parametrize("needs_x", [False, True])
def test_mixed_aqlora_only_kv_active(monkeypatch, calls, needs_x):
    q = QtipJetfireLinear(_weight(11, bits=4))
    k = nn.Linear(64, 9, dtype=torch.bfloat16)
    v = QtipJetfireLinear(_weight(7, bits=3))
    q_lora, v_lora = _adapter(q, 13), _adapter(v, 19)
    q_lora.apply_to()
    v_lora.apply_to()
    x = _rand(2, 5, 64).bfloat16().requires_grad_(needs_x)
    params = (*q_lora.parameters(), *k.parameters(), *v_lora.parameters())
    inputs = (*params, x) if needs_x else params
    quantized = []

    def record(dy, **kwargs):
        quantized.append(dy.shape)
        return _linear_quantize(dy, **kwargs)

    monkeypatch.setattr(shared, "_linear_quantize", record)
    actual = project_qtip_shared_input([q, k, v], x)
    upstream = tuple(_rand(*y.shape, seed=i).bfloat16() for i, y in enumerate(actual[1:]))
    grads = torch.autograd.grad(actual[1:], inputs, upstream, allow_unused=True)
    assert calls == ([(64, "e8m0", False)], [torch.bfloat16] if needs_x else [])
    assert quantized == ([(10, 7)] if needs_x else [])
    assert grads[:2] == (None, None)
    assert all(g is not None and g.isfinite().all() for g in grads[2:])
    expected = q(x), k(x), v(x)
    ref = torch.autograd.grad(expected[1:], inputs, upstream, allow_unused=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(grads[: len(params)], ref[: len(params)], rtol=0, atol=0)
    if needs_x:
        assert (grads[-1].float() - ref[-1].float()).norm() < 0.012 * ref[-1].float().norm()


def test_explicit_registration_and_opaque_closure_keep_deltas(calls):
    q, k, v = [QtipJetfireLinear(_weight(n)) for n in (11, 9, 7)]
    registered, wrapped = _adapter(q, 23), _adapter(k, 29)
    q._qtip_lora_modules = [registered]
    wrapped.apply_to()
    original = k.forward
    k.forward = lambda x: original(x) + 0.5
    x = _rand(4, 64).bfloat16()
    actual = project_qtip_shared_input([q, k, v], x)
    assert len(calls[0]) == 2
    expected = registered.forward_with_base(x, q(x)), k(x), v(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    params = tuple(p for a in (registered, wrapped) for p in (a.lora_down.weight, a.lora_up.weight))
    grads = torch.autograd.grad(sum(y.sum() for y in actual), params)
    ref_grads = torch.autograd.grad(sum(y.sum() for y in expected), params)
    torch.testing.assert_close(grads, ref_grads, rtol=0, atol=0)
    k._qtip_lora_modules = [wrapped]
    with pytest.raises(ValueError, match="custom forward"):
        project_qtip_shared_input([q, k, v], x)


def test_module_hooks_are_preserved_and_ambiguous_registration_fails_closed():
    module = QtipJetfireLinear(_weight(7))
    x = _rand(4, 64)
    expected = module(x) + 2
    module.register_forward_hook(lambda _module, _inputs, y: y + 2)
    (actual,) = project_qtip_shared_input([module], x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    module._qtip_lora_modules = [_adapter(module, 31)]
    with pytest.raises(ValueError, match="hooks"):
        project_qtip_shared_input([module], x)


def test_chunked_fp32_lora_retains_original_tile_boundaries():
    module = QtipJetfireLinear(_weight(7))
    adapter = _adapter(module, 31)
    adapter.fp32_compute = True
    adapter.apply_to()
    # Eight 257-token pieces have distinct 32-row quantization boundaries.
    x = _rand(1, 2056, 64)
    (actual,) = project_qtip_shared_input([module], x)
    torch.testing.assert_close(actual, module(x), rtol=0, atol=0)


def test_invalid_shared_inputs_fail_closed(calls):
    x = _rand(2, 64)
    w = _weight(7)
    other_device = replace(w, packed_codes=w.packed_codes.to("meta"), scales=w.scales.to("meta"))
    with pytest.raises(ValueError, match="non-empty"):
        project_qtip_shared_input([], x)
    with pytest.raises(ValueError, match="non-empty"):
        qtip_jetfire_shared_linear(x, [])
    with pytest.raises(ValueError, match="biases"):
        qtip_jetfire_shared_linear(x, [w, w], [None])
    with pytest.raises(ValueError, match="sign_mask"):
        qtip_jetfire_shared_linear(x, [w, _weight(9, seed=6)])
    with pytest.raises(ValueError, match="one-sided"):
        qtip_jetfire_shared_linear(x, [w, replace(w, config=replace(w.config, two_sided=True))])
    with pytest.raises(ValueError, match="in_features"):
        qtip_jetfire_shared_linear(x, [w, _weight(9, k=63)])
    with pytest.raises(ValueError, match="device"):
        qtip_jetfire_shared_linear(x, [w, other_device])
    with pytest.raises(ValueError, match="dense"):
        qtip_jetfire_shared_linear(x.double(), [w])
    with pytest.raises(ValueError, match="dtype"):
        qtip_jetfire_shared_linear(x, [w], [_rand(7).half()])
    with pytest.raises(ValueError, match="FP32 scales"):
        qtip_jetfire_shared_linear(x, [w, replace(w, scales=w.scales.half())])
    with pytest.raises(TypeError, match="provider"):
        qtip_jetfire_shared_linear(x, [lambda: None])
    with pytest.raises(ValueError, match="backward_scale_format"):
        qtip_jetfire_shared_linear(x, [w], backward_scale_format="e8m0_k128")
    with pytest.raises(ValueError, match="stochastic_rounding"):
        qtip_jetfire_shared_linear(x, [w], stochastic_rounding=1)
    assert calls == ([], [])
