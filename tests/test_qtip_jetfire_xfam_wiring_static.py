"""CPU checks for split DiT projections and the real QTIP/Jetfire/LoRA implementations."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from functools import lru_cache

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from library.models.family_registry import ModelFamilyHandlerError
from library.quantization import qtip_jetfire_shared as shared
from library.quantization.qtip_jetfire import QtipJetfireLinear
from library.quantization.qtip_jetfire_wiring import (
    QtipJetfireWiringSummary,
    apply_qtip_jetfire_to_training_model as wire,
    install_shared_input_wrappers,
    project_family_qtip_group,
    resolve_qtip_jetfire_groups,
)
from library.quantization.qtip_linear import enable_qtip_block_swap
from library.quantization.qtip_trellis import QtipConfig, quantize_qtip_trellis
from library.quantization.qtip_triton import QtipTritonLinear
from library.runtime.block_swap_payload import BlockSwapManagedTensor, set_block_swap_payload_placement
from networks.lora_modules.lora import LoRAModule

_QKV = ("to_q", "to_k", "to_v")
_ADD = ("add_q_proj", "add_k_proj", "add_v_proj")
_GROUPS = {
    "moss_image": [("layers.0.proj", ("q", "k", "v"))],
    "krea2_raw": [("blocks.0.attn", ("wq", "wk", "wv", "gate")), ("blocks.0.mlp", ("gate", "up"))],
    "z_image": [("layers.0.attention", _QKV), ("layers.0.feed_forward", ("w1", "w3"))],
    "qwen_image_2_1": [("transformer_blocks.0.attn", _QKV)],
}
_CONVERTED = {"moss_image": 5, "krea2_raw": 7, "z_image": 6, "qwen_image_2_1": 6}


@pytest.fixture(scope="module", autouse=True)
def _cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    _weight.cache_clear()
    torch.set_num_threads(threads)


def _rand(*shape, seed=1):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


@lru_cache(maxsize=16)
def _weight(bits, seed):
    config = QtipConfig(bits=bits, L=8, seq_len=16, decoder_mode="1mad", hadamard_block_size=64)
    return quantize_qtip_trellis(_rand(8, 64, seed=seed) / 8, config)


def _qtip(bits=4, seed=1, *, swap=False, bias=False):
    w = _weight(bits, seed)
    weight = replace(w, packed_codes=w.packed_codes.clone(), scales=w.scales.clone())
    return QtipTritonLinear(weight, _rand(8).bfloat16() if bias else None, block_swap=swap)


def _kept():
    layer = nn.Linear(64, 8, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    layer.weight.copy_(_rand(8, 64, seed=7) / 8)
    return layer


class _Split(nn.Module):
    def __init__(self, names, *, kept=True, swap=False):
        super().__init__()
        self.names = names
        for i, name in enumerate(names):
            layer = _kept() if kept and i == 1 else _qtip(4 if i == 0 else 3, i, swap=swap)
            setattr(self, name, layer)

    def forward(self, x):
        return tuple(getattr(self, name)(x) for name in self.names)


class _Moss(nn.Module):
    def __init__(self, swap=False):
        super().__init__()
        self.proj = nn.ModuleDict({
            "q": _qtip(4, swap=swap, bias=swap), "k": _kept(), "v": _qtip(3, swap=swap),
            "o": _qtip(swap=swap), "ffn_up_gate": _qtip(swap=swap), "ffn_down": _qtip(swap=swap),
        })

    def _qkv(self, y):
        return self.proj["q"](y), self.proj["k"](y), self.proj["v"](y)

    def forward(self, x):
        return self._qkv(x)


class _KreaMLP(_Split):
    def _mlp_chunk(self, x):
        return super().forward(x)

    def forward(self, x):
        return self._mlp_chunk(x)


class _QwenAttention(_Split):
    def forward(self, x):
        result = super().forward(x)
        if hasattr(self, "add_q_proj"):
            text = x.flip(1)
            result += (self.add_q_proj(text), self.add_k_proj(text), self.add_v_proj(text))
        return result


def _model(family, *, swap=False, added=False):
    model = nn.Module()
    model._qtip_family = family
    block = nn.Module()
    if family == "moss_image":
        model.layers = nn.ModuleList([_Moss(swap)])
    elif family == "krea2_raw":
        block.attn = _Split(("wq", "wk", "wv", "gate"))
        block.attn.wo = _qtip()
        block.mlp = _KreaMLP(("gate", "up"), kept=False)
        block.mlp.down = _qtip()
        model.blocks = nn.ModuleList([block])
    elif family == "z_image":
        block.attention = _Split(_QKV)
        block.attention.to_out = nn.ModuleList([_qtip(), nn.Dropout(0)])
        block.feed_forward = _Split(("w1", "w3"), kept=False)
        block.feed_forward.w2 = _qtip()
        model.layers = nn.ModuleList([block])
    else:
        block.attn = _QwenAttention(_QKV)
        block.attn.to_out = nn.ModuleList([_qtip(), nn.Dropout(0)])
        if added:
            for i, name in enumerate(_ADD):
                setattr(block.attn, name, _qtip(3, i))
        block.img_mlp = _Split(("gate_layer", "proj"), kept=False)
        block.img_mlp.out = _qtip()
        model.transformer_blocks = nn.ModuleList([block])
    return model


def _run(model, family, x):
    if family == "moss_image":
        return model.layers[0](x)
    if family == "krea2_raw":
        return model.blocks[0].attn(x) + model.blocks[0].mlp(x)
    if family == "z_image":
        return model.layers[0].attention(x) + model.layers[0].feed_forward(x)
    return model.transformer_blocks[0].attn(x)


@pytest.fixture
def rotations(monkeypatch):
    calls = []
    rotate = shared.rotate_and_quantize_activation

    def record(x, *args, **kwargs):
        calls.append(x.shape)
        return rotate(x, *args, **kwargs)

    monkeypatch.setattr(shared, "rotate_and_quantize_activation", record)
    return calls


@pytest.mark.parametrize("family", _GROUPS)
def test_paths_summary_storage_state_and_real_routing(family, rotations):
    model = _model(family).eval()
    expected = _GROUPS[family]
    assert resolve_qtip_jetfire_groups(model, family) == expected
    before = model.state_dict()
    original = dict(model.named_modules())
    summary = wire(model, family=family)
    assert summary == QtipJetfireWiringSummary(
        family, _CONVERTED[family], 1, len(expected), len(expected), "e8m0", "fp32", True, True,
    )
    with pytest.raises(FrozenInstanceError, match="converted_layers"):
        summary.converted_layers = 0
    assert model._qtip_jetfire_enabled and model._qtip_shared_qkv_enabled
    assert model._qtip_jetfire_config == dict(
        family=family, scale_format="e8m0", backward_scale_format="fp32",
        stochastic_rounding=True, shared_qkv=True,
    )
    if family == "moss_image":
        assert model.layers[0]._qtip_shared_disabled is False
    assert resolve_qtip_jetfire_groups(model, family) == expected
    assert install_shared_input_wrappers(model, family) == 0
    for path, old in original.items():
        new = model.get_submodule(path)
        if not isinstance(old, QtipTritonLinear):
            assert new is old
            continue
        assert type(new) is QtipJetfireLinear and not new.training
        assert new.packed_codes.data_ptr() == old.packed_codes.data_ptr()
        assert new.scales.data_ptr() == old.scales.data_ptr()
        assert new.compute_dtype == old.compute_dtype
    assert tuple(model.state_dict()) == tuple(before)
    model.load_state_dict(before, strict=True)
    _model(family).load_state_dict(model.state_dict(), strict=True)
    outputs = _run(model, family, _rand(2, 3, 64).bfloat16())
    assert len(rotations) == len(expected)
    assert all(y.dtype == torch.bfloat16 and y.isfinite().all() for y in outputs)
    with pytest.raises(RuntimeError, match="already"):
        wire(model, family=family)


def _attach(model, family, *, dropout=None):
    adapters = []
    for path, names in _GROUPS[family]:
        # Stack two plain adapters on the first projection, and adapt the kept BF16 key too.
        for name in (names[0], *names):
            layer = model.get_submodule(f"{path}.{name}")
            index = len(adapters)
            adapter = LoRAModule(f"a{index}", layer, lora_dim=4, alpha=4, dropout=dropout)
            with torch.no_grad():
                adapter.lora_down.weight.copy_(_rand(4, 64, seed=20 + index).round() / 8)
                adapter.lora_up.weight.copy_(_rand(8, 4, seed=40 + index).round() / 4)
            adapter.apply_to()
            adapters.append(adapter)
    return adapters


def _evaluate(family, *, shared_qkv, lora_first, dtype=torch.bfloat16, individual=False, disjoint=False):
    model = _model(family)
    if dtype == torch.float32:
        # Power-of-two scales and dyadic inputs allow an exact multi-output VJP.
        path, names = _GROUPS[family][0]
        setattr(model.get_submodule(path), names[1], _qtip(3, 6))
    if lora_first:
        adapters = _attach(model, family)
    summary = wire(
        model, family=family, shared_qkv=shared_qkv, stochastic_rounding=False,
        backward_scale_format="e8m0" if dtype == torch.float32 else "fp32",
    )
    if not lora_first:
        adapters = _attach(model, family)
    assert summary.shared_groups_eligible == len(_GROUPS[family])
    assert summary.shared_groups_wrapped == (len(_GROUPS[family]) if shared_qkv else 0)
    assert model._qtip_shared_qkv_enabled is shared_qkv
    if family == "moss_image":
        assert model.layers[0]._qtip_shared_disabled is not shared_qkv
    first = model.get_submodule(".".join((_GROUPS[family][0][0], _GROUPS[family][0][1][0])))
    assert adapters[0].org_module_ref == adapters[1].org_module_ref == [first]
    assert adapters[0].org_forward == QtipJetfireLinear.forward.__get__(first)
    assert adapters[1].org_forward == adapters[0].forward
    assert first.forward == adapters[1].forward
    params = tuple(p for a in adapters for p in (a.lora_down.weight, a.lora_up.weight))
    x = _rand(2, 3, 64).to(dtype).requires_grad_()
    ys = _run(model, family, x)
    dy = tuple(_rand(*out.shape, seed=i + 55).to(dtype) for i, out in enumerate(ys))
    if dtype == torch.float32:
        dy = tuple(d.round() / 4 for d in dy)
    if disjoint:
        # Every branch is active in this joint BF16 backward, with one branch
        # per token so the inverse H64 has no cross-branch rounding difference.
        branch = torch.arange(6).view(2, 3, 1) % len(ys)
        dy = tuple(d * (branch == i) for i, d in enumerate(dy))
    # Each output's VJP has one inverse H64 in both paths, even in BF16.
    per_output = tuple(
        torch.autograd.grad(y, x, d, retain_graph=True)[0] for y, d in zip(ys, dy)
    ) if individual else ()
    dx, *grads = torch.autograd.grad(ys, (x, *params), dy)
    assert dx.isfinite().all() and dx.count_nonzero()
    assert all(g.isfinite().all() and g.count_nonzero() for g in grads)
    return ys, per_output, grads, dx


@pytest.mark.parametrize("family", _GROUPS)
def test_bf16_lora_both_install_orders_and_each_output_vjp(family, rotations):
    reference = _evaluate(family, shared_qkv=False, lora_first=False, individual=True)
    assert not rotations
    after = _evaluate(family, shared_qkv=True, lora_first=True, individual=True)
    before = _evaluate(family, shared_qkv=True, lora_first=False, individual=True)
    assert len(rotations) == 2 * len(_GROUPS[family])
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    torch.testing.assert_close(after[:3], reference[:3], rtol=0, atol=0)
    # Shared BF16 sums before the inverse H64, independent branches sum after it.
    assert (after[-1].float() - reference[-1].float()).norm() < 0.015 * reference[-1].float().norm()


@pytest.mark.parametrize("family", _GROUPS)
def test_exact_joint_dx_and_lora_gradients_with_dyadic_scales(family):
    reference = _evaluate(family, shared_qkv=False, lora_first=True, dtype=torch.float32)
    actual = _evaluate(family, shared_qkv=True, lora_first=False, dtype=torch.float32)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("family", _GROUPS)
def test_exact_joint_bf16_dx_and_lora_with_disjoint_token_gradients(family):
    reference = _evaluate(family, shared_qkv=False, lora_first=False, disjoint=True)
    actual = _evaluate(family, shared_qkv=True, lora_first=True, disjoint=True)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_qwen_optional_text_group_keeps_inputs_separate(rotations):
    family = "qwen_image_2_1"
    model = _model(family, added=True)
    attn = model.transformer_blocks[0].attn
    assert resolve_qtip_jetfire_groups(model, family) == [
        ("transformer_blocks.0.attn", _QKV), ("transformer_blocks.0.attn", _ADD),
    ]
    summary = wire(model, family=family, stochastic_rounding=False)
    assert (summary.converted_layers, summary.shared_groups_eligible, summary.shared_groups_wrapped) == (9, 2, 2)
    x = _rand(1, 4, 64).bfloat16()
    expected = tuple(getattr(attn, name)(x if name in _QKV else x.flip(1)) for name in (*_QKV, *_ADD))
    torch.testing.assert_close(attn(x), expected, rtol=0, atol=0)
    assert len(rotations) == 2


def test_mixed_dropout_order_hooks_and_checkpoint_replay(rotations):
    model = _model("moss_image")
    proj = model.layers[0].proj
    adapters = _attach(model, "moss_image", dropout=0.25)
    events = []
    proj["k"].register_forward_hook(lambda *args: events.append("k"))
    wire(model, family="moss_image", stochastic_rounding=False)
    block = model.layers[0]
    x = _rand(2, 5, 64).bfloat16().requires_grad_()
    torch.default_generator.manual_seed(3)
    expected = tuple(proj[key](x) for key in ("q", "k", "v"))
    rng = torch.get_rng_state()
    torch.default_generator.manual_seed(3)
    actual = checkpoint(block, x, use_reentrant=False)
    assert torch.equal(torch.get_rng_state(), rng)
    assert len(rotations) == 1 and events == ["k", "k"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    sum(y.float().square().mean() for y in actual).backward()
    assert len(rotations) == 2
    assert all(a.lora_up.weight.grad.count_nonzero() for a in adapters)
    # A hook added after installation must still execute and change the actual output.
    events.clear()
    proj["q"].register_forward_hook(lambda *args: events.append("q"))
    proj["v"].register_forward_hook(lambda m, args, y: y * 0)
    result = block(x)
    assert events == ["q", "k"] and not result[2].count_nonzero()


@pytest.mark.parametrize("family", _GROUPS)
def test_block_swap_preserves_carriers_and_uses_live_providers(monkeypatch, family):
    model = _model(family, swap=True)
    model.blocks_to_swap = 1
    enable_qtip_block_swap(model)
    path, names = _GROUPS[family][0]
    old = model.get_submodule(f"{path}.{names[0]}")
    state = model.state_dict()
    set_block_swap_payload_placement(model, active=True)
    carriers = {n: m for n, m in model.named_modules() if isinstance(m, BlockSwapManagedTensor)}
    assert carriers
    import library.quantization.qtip_linear as reference

    monkeypatch.setattr(reference, "dequantize_qtip_trellis", lambda *_: pytest.fail("dense decode"))
    wire(model, family=family, stochastic_rounding=False)
    q = model.get_submodule(f"{path}.{names[0]}")
    assert tuple(state) == tuple(model.state_dict())
    assert model.blocks_to_swap == 1 and q.is_block_swap_enabled
    if old.bias is not None:
        assert old.bias.data_ptr() == q.bias.data_ptr()
    for name, payload in carriers.items():
        assert payload is model.get_submodule(name) and payload._block_swap_placement_active
    x = _rand(2, 3, 64).bfloat16().requires_grad_()
    outputs = _run(model, family, x)
    assert outputs[0].grad_fn.saved_tensors == ()
    assert all(callable(ref.source) for ref in outputs[0].grad_fn.refs)
    sum(y.float().sum() for y in outputs).backward()
    assert x.grad.isfinite().all() and x.grad.count_nonzero()


@pytest.mark.parametrize("fallback", ["standalone", "disabled", "hook", "direct", "bias_dtype"])
@pytest.mark.parametrize("lora_first", [True, False])
def test_standalone_swapped_linear_reloads_on_backward(monkeypatch, fallback, lora_first):
    model = _model("moss_image", swap=True)
    proj = model.layers[0].proj
    name = "o" if fallback == "standalone" else "q"
    if fallback == "bias_dtype":
        proj["q"] = QtipTritonLinear(proj["q"].qweight, _rand(8), block_swap=True)
    if lora_first:
        adapter = LoRAModule(name, proj[name])
        adapter.apply_to()
    wire(model, family="moss_image", shared_qkv=fallback != "disabled", stochastic_rounding=False)
    layer = proj[name]
    if not lora_first:
        adapter = LoRAModule(name, layer)
        adapter.apply_to()
    assert adapter.org_module_ref == [layer]
    set_block_swap_payload_placement(model, active=True)
    reads = []
    pack = layer._pack

    def read():
        reads.append(layer.packed_codes.data_ptr())
        return pack()

    monkeypatch.setattr(layer, "_pack", read)
    x = _rand(2, 3, 64).bfloat16().requires_grad_()
    if fallback == "hook":
        layer.register_forward_hook(lambda m, args, y: y + 1)
    y = layer(x) if fallback in ("standalone", "direct") else model.layers[0](x)[0]
    assert reads == [layer.packed_codes.data_ptr()]
    # Simulate another offload slot with the same frozen data.
    for payload in layer.children():
        payload.weight = payload.weight.clone()
    y.float().sum().backward()
    assert len(reads) == 2 and reads[0] != reads[1] == layer.packed_codes.data_ptr()
    assert x.grad.count_nonzero() and adapter.lora_up.weight.grad.count_nonzero()


@pytest.mark.parametrize("lora_first", [True, False])
def test_swapped_stacked_lora_still_shares_one_rotation(lora_first, rotations):
    model = _model("moss_image", swap=True)
    if lora_first:
        adapters = _attach(model, "moss_image")
    wire(model, family="moss_image", stochastic_rounding=False)
    if not lora_first:
        adapters = _attach(model, "moss_image")
    set_block_swap_payload_placement(model, active=True)
    x = _rand(2, 3, 64).bfloat16().requires_grad_()
    block = model.layers[0]
    ys = block(x)
    assert len(rotations) == 1
    params = [p for a in adapters for p in (a.lora_down.weight, a.lora_up.weight)]
    expected = tuple(block.proj[n](x) for n in "qkv")
    torch.testing.assert_close(ys, expected, atol=0, rtol=0)
    assert len(rotations) == 1
    dy = tuple(_rand(*y.shape, seed=i).bfloat16() for i, y in enumerate(ys))
    grads = torch.autograd.grad(ys, params, dy)
    torch.testing.assert_close(grads, torch.autograd.grad(expected, params, dy), atol=0, rtol=0)


def test_aborted_group_does_not_reuse_outputs_or_change_module_hooks(rotations):
    class Interrupted(_Moss):
        def _qkv(self, x):
            q = self.proj["q"](x)
            if self.abort:
                raise RuntimeError("interrupted after q")
            return q, self.proj["k"](x), self.proj["v"](x)

    model = _model("moss_image")
    block = model.layers[0] = Interrupted()
    wire(model, family="moss_image", stochastic_rounding=False)
    calls = []
    block.register_forward_hook(lambda m, args, out: calls.append(m))
    block.abort = True
    with pytest.raises(RuntimeError, match="interrupted after q"):
        block(_rand(1, 2, 64).bfloat16())
    block.abort = False
    x = _rand(2, 3, 64).bfloat16()
    expected = tuple(block.proj[n](x) for n in "qkv")
    torch.testing.assert_close(block(x), expected, atol=0, rtol=0)
    assert len(rotations) == 2 and calls == [block]


def test_aliases_and_two_layers_are_counted_once_per_unique_linear():
    model = _model("moss_image")
    model.layers.append(_Moss())
    model.extra = model.layers[0].proj["q"]
    assert resolve_qtip_jetfire_groups(model, "moss_image") == [
        ("layers.0.proj", ("q", "k", "v")), ("layers.1.proj", ("q", "k", "v")),
    ]
    summary = wire(model, family="moss_image")
    assert (summary.converted_layers, summary.skipped_non_qtip_layers) == (10, 2)
    assert (summary.shared_groups_eligible, summary.shared_groups_wrapped) == (2, 2)
    assert model.extra is model.layers[0].proj["q"]
    assert all(not block._qtip_shared_disabled for block in model.layers)


@pytest.mark.parametrize("reason", ["different_seed", "kept_value"])
def test_no_compatible_pair_uses_individual_projections(reason, rotations):
    model = _model("moss_image")
    proj = model.layers[0].proj
    if reason == "different_seed":
        proj["v"].config = replace(proj["v"].config, seed=9)
    else:
        proj["v"] = _kept()
    summary = wire(model, family="moss_image", stochastic_rounding=False)
    assert summary.shared_groups_eligible == summary.shared_groups_wrapped == 0
    x = _rand(3, 64).bfloat16()
    torch.testing.assert_close(
        project_family_qtip_group(tuple(proj[n] for n in "qkv"), x), model.layers[0](x), rtol=0, atol=0,
    )
    assert not rotations


def test_different_storage_devices_are_not_eligible():
    model = _model("moss_image")
    model.layers[0].proj["v"].to("meta")
    summary = wire(model, family="moss_image")
    assert summary.shared_groups_eligible == summary.shared_groups_wrapped == 0


@pytest.mark.parametrize("field,value", [
    ("scale_format", "fp32"), ("backward_scale_format", "e8m0"), ("stochastic_rounding", True),
])
def test_recheck_runtime_compatibility(field, value, rotations):
    model = _model("moss_image")
    wire(model, family="moss_image", stochastic_rounding=False)
    setattr(model.layers[0].proj["v"], field, value)
    model.layers[0](_rand(3, 64).bfloat16())
    assert not rotations


@pytest.mark.parametrize("family", ["anima", "unregistered"])
def test_reject_family(family):
    model = _model("z_image")
    for entry in (resolve_qtip_jetfire_groups, wire, install_shared_input_wrappers):
        with pytest.raises((ModelFamilyHandlerError, ValueError), match=family):
            entry(model, family=family)
    assert type(model.layers[0].attention.to_q) is QtipTritonLinear


def test_reject_mismatched_checkpoint_and_strict_empty():
    with pytest.raises(ValueError, match="checkpoint family"):
        wire(_model("moss_image"), family="z_image")
    model = nn.Sequential(_kept())
    with pytest.raises(ValueError, match="No QtipTritonLinear"):
        wire(model, family="moss_image", strict_empty=True)
    summary = wire(model, family="moss_image", strict_empty=False)
    assert summary.converted_layers == 0 and summary.skipped_non_qtip_layers == 1
    assert not hasattr(model, "_qtip_jetfire_enabled")


@pytest.mark.parametrize("field,value", [
    ("scale_format", "int4"), ("backward_scale_format", "e8m0_k128"),
    ("stochastic_rounding", 1), ("shared_qkv", "off"), ("strict_empty", None),
])
def test_reject_options_before_mutation(field, value):
    model = _model("moss_image")
    with pytest.raises(ValueError, match=field):
        wire(model, family="moss_image", **{field: value})
    assert type(model.layers[0].proj["q"]) is QtipTritonLinear


@pytest.mark.parametrize("field,value", [
    ("two_sided", True), ("V", 2), ("decoder_mode", "3inst"), ("hadamard_block_size", 32),
    ("bits", 5), ("L", 13),
])
def test_bad_late_payload_does_not_partially_rebind(field, value):
    model = _model("moss_image")
    proj = model.layers[0].proj
    old = proj["q"]
    adapters = _attach(model, "moss_image")
    # Simulate a corrupt loaded config, including values rejected by __post_init__.
    bad = replace(proj["ffn_down"].config)
    object.__setattr__(bad, field, value)
    proj["ffn_down"].config = bad
    with pytest.raises(ValueError, match="1mad"):
        wire(model, family="moss_image")
    assert proj["q"] is old and adapters[0].org_module_ref == [old]
    assert adapters[0].org_forward == QtipTritonLinear.forward.__get__(old)
    assert not hasattr(model, "_qtip_jetfire_enabled")


@pytest.mark.parametrize("bad", ["hook", "wrapped", "cyclic", "wrong_ref", "registered"])
def test_reject_unknown_hooks_and_damaged_lora_chains(bad):
    model = _model("moss_image")
    proj = model.layers[0].proj
    q = proj["q"]
    adapter = LoRAModule("v", proj["v"])
    adapter.apply_to()
    if bad == "hook":
        proj["v"].register_forward_pre_hook(lambda *_: None)
    elif bad == "wrapped":
        adapter.org_forward = lambda x: x
    elif bad == "cyclic":
        adapter.org_forward = adapter.forward
    elif bad == "wrong_ref":
        adapter.org_module_ref = [q]
    else:
        proj["v"]._qtip_lora_modules = [object()]
    with pytest.raises(RuntimeError, match=r"(hook|wrapper|chain).*layers\.0\.proj\.v"):
        wire(model, family="moss_image")
    assert proj["q"] is q
    assert not hasattr(model, "_qtip_jetfire_enabled")
