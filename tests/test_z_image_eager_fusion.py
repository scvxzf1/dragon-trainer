from __future__ import annotations

from copy import deepcopy
from itertools import pairwise
from statistics import median

import pytest
import torch
from diffusers.models.transformers.transformer_z_image import (
    ZImageTransformer2DModel,
    ZImageTransformerBlock,
)
from torch import nn
from torch.utils.checkpoint import checkpoint

from library import ops
from library.models.z_image.attention_backend import prepare_z_image_attention
from library.models.z_image.block_swap import enable_z_image_block_swap
from library.models.z_image.eager_fusion import install_z_image_eager_fusion
from networks.lora_modules.lora import LoRAModule

_CUDA = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
_DEVICE = "cuda" if _CUDA else "cpu"


@pytest.fixture(autouse=True)
def _reset_mode(monkeypatch):
    monkeypatch.delenv("DRAGON_DIT_TRITON_FUSION", raising=False)
    ops.set_dit_triton_fusion_mode(None)
    torch.manual_seed(319)
    yield
    ops.set_dit_triton_fusion_mode(None)


def _block(dim=128, heads=2, *, device="cpu", dtype=torch.float32, **options):
    with torch.device(device):
        block = ZImageTransformerBlock(0, dim, heads, heads, 1e-6, **options)
    block.requires_grad_(False)
    for name, parameter in block.named_parameters():
        if "norm" in name:
            parameter.uniform_(0.7, 1.3)
    return block.to(dtype=dtype)


def _inputs(block, batch=2, length=13):
    weight = block.attention.to_q.weight
    hidden = weight.new_empty(batch, length, block.dim).normal_().requires_grad_()
    mask = torch.ones(batch, length, device=weight.device, dtype=torch.bool)
    mask[0, -1] = False
    phase = torch.randn(batch, length, block.head_dim // 2, device=weight.device)
    freqs = torch.polar(torch.ones_like(phase), phase)
    condition = weight.new_empty(batch, min(256, block.dim)).normal_().requires_grad_()
    return hidden, mask, freqs, condition


def _attach(block):
    adapters = nn.ModuleDict()
    for name in ("attention.to_q", "attention.to_k", "attention.to_v", "feed_forward.w1", "feed_forward.w3"):
        layer = block.get_submodule(name)
        adapter = LoRAModule(name, layer, lora_dim=4, alpha=4)
        adapter.apply_to()
        nn.init.normal_(adapter.lora_up.weight, std=0.03)
        adapters[name.split(".")[-1]] = adapter.to(layer.weight)
    return adapters


def _run(block, inputs, upstream, adapters, *, recompute=False):
    output = checkpoint(block, *inputs, use_reentrant=False) if recompute else block(*inputs)
    targets = {"hidden": inputs[0], "condition": inputs[3], **dict(adapters.named_parameters())}
    gradients = torch.autograd.grad(output, tuple(targets.values()), upstream)
    return {"output": output.detach(), **dict(zip(targets, gradients))}


def _compare(actual, expected):
    assert actual.keys() == expected.keys()
    errors = {}
    for name, reference in expected.items():
        result = actual[name]
        assert result.dtype == reference.dtype
        assert torch.isfinite(result).all() and result.count_nonzero(), name
        error = (result.float() - reference.float()).norm() / reference.float().norm()
        limit = 0.015 if name == "output" else 0.05
        assert error < limit, (name, error.item(), limit)
        errors[name] = error.item()
    print(f"relative L2: output={errors.pop('output'):.5f}, worst gradient={max(errors.values()):.5f}")


def test_off_keeps_diffusers_methods_and_outputs():
    block = _block(qk_norm=True)
    inputs = _inputs(block)
    original = block.forward, block.feed_forward.forward, block.attention.processor
    expected = block(*inputs)
    prepare_z_image_attention(block, "torch", dtype=torch.float32)
    assert install_z_image_eager_fusion(block) == 0
    assert original == (block.forward, block.feed_forward.forward, block.attention.processor)
    torch.testing.assert_close(block(*inputs), expected, atol=0, rtol=0)


@pytest.fixture(scope="module")
def full_block():
    torch.manual_seed(120)
    return _block(3840, 30, device=_DEVICE, dtype=torch.bfloat16, qk_norm=True)


@pytest.mark.parametrize("mode", ["norm", "act", "rope", "auto", "pack", "all"])
@pytest.mark.parametrize("full", [False, True], ids=["small", "3840"])
def test_bf16_forward_backward(mode, full, request):
    if full:
        block = deepcopy(request.getfixturevalue("full_block"))
        inputs = _inputs(block, batch=1, length=32 if _CUDA else 4)
    else:
        block = _block(device=_DEVICE, dtype=torch.bfloat16, qk_norm=True)
        inputs = _inputs(block)
    adapters = _attach(block)
    upstream = torch.randn_like(inputs[0])
    expected = _run(block, inputs, upstream, adapters)
    keys = tuple(block.state_dict()), tuple(adapters.state_dict())
    parameters = tuple(map(id, adapters.parameters()))
    ops.set_dit_triton_fusion_mode(mode)
    assert install_z_image_eager_fusion(block) == 1
    assert install_z_image_eager_fusion(block) == 0
    actual = _run(block, inputs, upstream, adapters, recompute=not full)
    _compare(actual, expected)
    assert keys == (tuple(block.state_dict()), tuple(adapters.state_dict()))
    assert parameters == tuple(map(id, adapters.parameters()))
    for projections in [(block.attention.to_q, block.attention.to_k, block.attention.to_v),
                        (block.feed_forward.w1, block.feed_forward.w3)]:
        storages = {layer.weight.untyped_storage().data_ptr() for layer in projections}
        assert len(storages) == (1 if mode in {"pack", "all"} else len(projections))


def test_prepare_then_attach_lora_and_reuse_after_relocation(monkeypatch):
    block = _block(qk_norm=True)
    reference = deepcopy(block)
    inputs = _inputs(block)
    monkeypatch.setenv("DRAGON_DIT_TRITON_FUSION", "all")
    prepare_z_image_attention(block, "torch", dtype=torch.float32)
    processor = block.attention.processor
    prepare_z_image_attention(block, "torch", dtype=torch.float32)
    assert block.attention.processor is processor
    inputs = _inputs(block)
    with torch.no_grad():
        torch.testing.assert_close(block(*inputs), reference(*inputs), atol=2e-6, rtol=2e-5)
    adapters = _attach(block)
    reference_adapters = _attach(reference)
    reference_adapters.load_state_dict(adapters.state_dict())
    upstream = torch.randn_like(inputs[0])
    expected = _run(reference, inputs, upstream, reference_adapters)
    for relocated in (False, True):
        if relocated:
            block.double().float()
        actual = _run(block, inputs, upstream, adapters, recompute=True)
        for name, result in actual.items():
            torch.testing.assert_close(result, expected[name], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("modulated", [False, True])
def test_per_token_and_unmodulated_refiners(modulated):
    block = _block(qk_norm=False, modulation=modulated)
    hidden, mask, freqs, condition = _inputs(block)
    noise_mask = torch.randint(0, 2, mask.shape)
    ops.set_dit_triton_fusion_mode("all")
    reference = deepcopy(block)
    install_z_image_eager_fusion(block)
    for table in (freqs, None):
        inputs = (hidden, mask, table, None, noise_mask, condition, -condition)
        torch.testing.assert_close(block(*inputs), reference(*inputs), atol=2e-6, rtol=2e-5)


def test_pack_respects_hooks_and_trainable_projections():
    block = _block(qk_norm=True)
    block.attention.to_q.weight.requires_grad_()
    seen = []
    block.feed_forward.w3.register_forward_hook(lambda *args: seen.append(True))
    install_z_image_eager_fusion(block, pack_linears=True)
    block(*_inputs(block)).sum().backward()
    assert seen == [True]
    assert block.attention.to_q.weight.grad.count_nonzero()


@pytest.mark.parametrize("mode", ["auto", "all"])
def test_quantized_projection_fusions_skip_packing(mode, monkeypatch):
    class QuantizedProjection(nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.base = linear

        def forward(self, value):
            return self.base(value)

    block = _block(qk_norm=True)
    reference = deepcopy(block)
    inputs = _inputs(block)
    for path in (
        "attention.to_q", "attention.to_k", "attention.to_v",
        "feed_forward.w1", "feed_forward.w3",
    ):
        block.set_submodule(path, QuantizedProjection(block.get_submodule(path)))
    calls = {"act": 0, "rope": 0}
    fused_act = ops.fused_swiglu
    fused_rope = ops.fused_qknorm_rope_cos_sin

    def record_act(*args, **kwargs):
        calls["act"] += 1
        return fused_act(*args, **kwargs)

    def record_rope(*args, **kwargs):
        calls["rope"] += 1
        return fused_rope(*args, **kwargs)

    monkeypatch.setattr(ops, "fused_swiglu", record_act)
    monkeypatch.setattr(ops, "fused_qknorm_rope_cos_sin", record_rope)
    expected = reference(*inputs)
    ops.set_dit_triton_fusion_mode(mode)
    assert install_z_image_eager_fusion(block) == 1
    actual = block(*inputs)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert calls == {"act": 1, "rope": 1}


def test_jetfire_marked_projections_skip_packing_and_keep_eager_fusions(monkeypatch):
    block = _block(qk_norm=True)
    reference = deepcopy(block)
    inputs = _inputs(block)
    block.attention.to_q._jetfire_base_forward = lambda value: value
    block.feed_forward.w1._jetfire_fused_enabled = True
    calls = {"act": 0, "rope": 0}
    fused_act = ops.fused_swiglu
    fused_rope = ops.fused_qknorm_rope_cos_sin

    def record_act(*args, **kwargs):
        calls["act"] += 1
        return fused_act(*args, **kwargs)

    def record_rope(*args, **kwargs):
        calls["rope"] += 1
        return fused_rope(*args, **kwargs)

    monkeypatch.setattr(ops, "fused_swiglu", record_act)
    monkeypatch.setattr(ops, "fused_qknorm_rope_cos_sin", record_rope)
    expected = reference(*inputs)
    ops.set_dit_triton_fusion_mode("all")
    assert install_z_image_eager_fusion(block) == 1
    actual = block(*inputs)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert calls == {"act": 1, "rope": 1}
    for projections in (
        (block.attention.to_q, block.attention.to_k, block.attention.to_v),
        (block.feed_forward.w1, block.feed_forward.w3),
    ):
        storages = {layer.weight.untyped_storage().data_ptr() for layer in projections}
        assert len(storages) == len(projections)


@pytest.mark.parametrize("mode", ["auto", "all"])
def test_block_swap_disables_lazy_pack_after_master_capture(mode):
    model = ZImageTransformer2DModel(
        dim=128, n_layers=3, n_refiner_layers=1, n_heads=1, n_kv_heads=1,
        cap_feat_dim=32, axes_dims=[32, 48, 48], axes_lens=[64, 64, 64],
    ).requires_grad_(False)
    ops.set_dit_triton_fusion_mode(mode)
    install_z_image_eager_fusion(model)
    adapter = enable_z_image_block_swap(model, 1, torch.device("cpu"))
    adapter.offloader.prepare_block_devices_before_forward(adapter.blocks)
    assert adapter.offloader._cpu_weight_masters is not None

    block = model.layers[0]
    projections = (block.feed_forward.w1, block.feed_forward.w3)
    pointers = tuple(layer.weight.data_ptr() for layer in projections)
    masters = adapter.offloader._cpu_weight_masters[0]
    master_values = tuple(masters[name].clone() for name in ("feed_forward.w1", "feed_forward.w3"))
    output = block.feed_forward(torch.randn(2, 3, model.dim))

    assert output.shape == (2, 3, model.layers[0].feed_forward.w2.out_features)
    assert tuple(layer.weight.data_ptr() for layer in projections) == pointers
    for name, expected in zip(("feed_forward.w1", "feed_forward.w3"), master_values):
        assert torch.equal(masters[name], expected)


@pytest.mark.parametrize("swap_first", [False, True])
def test_swap_dispatch_survives_install(swap_first):
    model = ZImageTransformer2DModel(
        dim=128, n_layers=3, n_refiner_layers=1, n_heads=1, n_kv_heads=1,
        cap_feat_dim=32, axes_dims=[32, 48, 48], axes_lens=[64, 64, 64],
    ).requires_grad_(False)
    model.enable_gradient_checkpointing()
    ops.set_dit_triton_fusion_mode("all")
    if not swap_first:
        prepare_z_image_attention(model, "torch", dtype=torch.float32)
    device = torch.device(_DEVICE)
    adapter = enable_z_image_block_swap(model, 1, device)
    wrappers = [layer.forward for layer in model.layers]
    prepare_z_image_attention(model, "torch", dtype=torch.float32)
    assert wrappers == [layer.forward for layer in model.layers]
    assert all(forward.__func__ is not ZImageTransformerBlock.forward for forward in adapter.inner_forwards)
    assert install_z_image_eager_fusion(model) == 0
    if _CUDA:
        model.move_to_device_except_swap_blocks(device)
        model.prepare_block_swap_before_forward()
        latent = torch.randn(16, 1, 4, 4, device=device, requires_grad=True)
        prompt = torch.randn(3, 32, device=device)
        output = model(x=[latent], t=torch.tensor([0.5], device=device), cap_feats=[prompt]).sample[0]
        output.square().mean().backward()
        assert torch.isfinite(latent.grad).all() and latent.grad.count_nonzero()
        assert model.layers[0].attention.to_q.weight.is_cuda
        assert not model.layers[-1].attention.to_q.weight.is_cuda


def _measure(block, inputs, upstream):
    def step():
        output = block(*inputs)
        torch.autograd.grad(output, (inputs[0], inputs[3]), upstream)

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(11)]
    events[0].record()
    for event in events[1:]:
        step()
        event.record()
    torch.cuda.synchronize()
    times = [start.elapsed_time(end) for start, end in pairwise(events)]
    peak = (torch.cuda.max_memory_allocated() - baseline) / 2**20
    print(f"step_ms={[round(time, 3) for time in times]} median_ms={median(times):.3f} "
          f"extra_peak_allocated_mib={peak:.2f} reserved_mib={torch.cuda.max_memory_reserved() / 2**20:.2f}")
    assert min(times) > 0 and peak > 0


@pytest.mark.benchmark
@pytest.mark.skipif(not _CUDA, reason="requires CUDA BF16")
def test_cuda_bf16_block_benchmark(full_block):
    inputs = _inputs(full_block, batch=1, length=1024)
    upstream = torch.randn_like(inputs[0])
    fused = deepcopy(full_block)
    ops.set_dit_triton_fusion_mode("all")
    install_z_image_eager_fusion(fused)
    print(torch.cuda.get_device_properties(0))
    for label, block in [("off", full_block), ("all", fused), ("all", fused), ("off", full_block)]:
        print(label, end=" ")
        _measure(block, inputs, upstream)
