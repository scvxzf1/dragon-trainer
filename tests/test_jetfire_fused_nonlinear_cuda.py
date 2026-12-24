"""CUDA regression cases for the Jetfire nonlinear producers and rank-16 projection."""
import os

import pytest
import torch
from torch.nn import functional as F

from library.quantization import (
    JetfireTritonLinear,
    apply_jetfire_to_training_model,
    fused_norm_mod_quantize_block_int8_2d as norm,
    fused_situ_glu_quantize_block_int8_2d as situ,
    fused_swiglu_quantize_block_int8_2d as swiglu,
    triton_quantize_block_int8_2d as quantize,
)
from library.quantization._jetfire_cuda_ops import is_jetfire_cuda_loaded
from library.quantization.jetfire_fused_wiring import invoke_jetfire_prequantized
from networks.lora_modules.lora import LoRAModule


pytestmark = pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 8,
    reason="Jetfire BF16 kernels require an assigned Ampere or newer CUDA device",
)


def _relative_error(actual, expected):
    return (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)


def _anima_down_blocks(monkeypatch, *, mixed=False):
    from library.anima.models import Block
    from library.ops import fusion_config
    from library.quantization.jetfire_wiring import _k128_down_names
    from networks.attention_dispatch import AttentionParams

    monkeypatch.setattr(fusion_config, "_RUNTIME_FUSION_MODE", "auto")
    torch.manual_seed(731)
    root = torch.nn.Module()
    root.blocks = torch.nn.ModuleList()
    network = torch.nn.Module()
    network.unet_loras = torch.nn.ModuleList()
    for index in range(2 if mixed else 1):
        block = Block(128, 128, 2, mlp_ratio=2.0).cuda().bfloat16().requires_grad_(False)
        block.enable_gradient_checkpointing()
        root.blocks.append(block)
        for name in ("layer1", "layer2"):
            adapter = LoRAModule(f"{index}_{name}", getattr(block.mlp, name), lora_dim=16, alpha=8, dropout=0.15)
            adapter.apply_to()
            with torch.no_grad():
                adapter.lora_up.weight.normal_(std=0.02)
            network.unet_loras.append(adapter.cuda().float())
    apply_jetfire_to_training_model(
        root, network, pack_device="cuda", fused_nonlinear=True,
        _k128_names=_k128_down_names("anima", "0" if mixed else ""),
    )
    if not is_jetfire_cuda_loaded():
        pytest.skip("Down checkpoint split requires native CUDA")
    x, emb, ctx = (torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
                   for shape in ((2, 1, 5, 7, 128), (2, 1, 128), (2, 17, 128)))
    return root.blocks, network, (x.requires_grad_(), emb, ctx, AttentionParams("torch"))


@pytest.mark.parametrize("mixed", [False, True], ids=["k32", "k128-k32"])
def test_anima_down_checkpoint_replay_and_gradients(monkeypatch, mixed):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    blocks, network, inputs = _anima_down_blocks(monkeypatch, mixed=mixed)
    calls = [[] for _ in blocks]
    for index, block in enumerate(blocks):
        for name in ("layer1", "layer2"):
            layer = getattr(block.mlp, name)
            original = layer._jetfire_prequant_fused_lora_forward

            def count(*args, index=index, name=name, original=original):
                calls[index].append(name)
                return original(*args)

            layer._jetfire_prequant_fused_lora_forward = count

    def run():
        for trace in calls:
            trace.clear()
        torch.cuda.manual_seed(8)
        with sdpa_kernel(SDPBackend.MATH):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = inputs[0]
                for block in blocks:
                    output = block(output, *inputs[1:])
            grads = torch.autograd.grad(output.float().square().mean(), (inputs[0], *network.parameters()))
        assert all(g.isfinite().all() and g.count_nonzero() for g in grads)
        return output, *grads, torch.cuda.get_rng_state()

    actual = run()
    full = ["layer1", "layer2", "layer1", "layer2"]
    assert calls[-1] == full[:-1]
    if mixed:
        assert blocks[0].mlp._jetfire_layer2_format == "e8m0_k128"
        assert calls[0] == full
    for block in blocks:
        block._jetfire_down_checkpoint = False
    reference = run()
    assert all(trace == full for trace in calls)
    for value, target in zip(actual, reference, strict=True):
        assert torch.equal(value, target)


@pytest.mark.parametrize("case", ["gate", "hook", "inner", "disabled", "prepare_none", "finite"])
def test_anima_down_checkpoint_fallback(monkeypatch, case):
    blocks, network, inputs = _anima_down_blocks(monkeypatch)
    block = blocks[0]
    adapter = network.unet_loras[-1]
    observed = []
    if case == "gate":
        inputs[1].requires_grad_()
    elif case == "hook":
        block.mlp.register_forward_pre_hook(lambda *_: observed.append("hook"))
    elif case == "inner":
        original = block._forward

        def wrapped(*args):
            observed.append("inner")
            return original(*args)

        block._forward = wrapped
    elif case == "disabled":
        adapter.enabled = False
    elif case == "prepare_none":
        def reject(x):
            observed.append("prepare_none")
            return None

        adapter._prepare_fused_epilogue_inputs = reject
    elif case == "finite":
        inputs[3].debug_finite_checks = True
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = block(*inputs)
    output.float().square().mean().backward()
    assert not getattr(block, "_jetfire_down_logged", False)
    assert torch.isfinite(inputs[0].grad).all()
    if case in ("hook", "inner", "prepare_none"):
        assert observed == [case, case]
    if case == "gate":
        assert inputs[1].grad.count_nonzero()
    if case == "disabled":
        assert adapter.lora_up.weight.grad is None


@pytest.mark.parametrize("fused", [False, True])
def test_krea_attention_closure_fullgraph(fused):
    from library.models.krea2_raw.dit import SingleStreamBlock

    torch.manual_seed(941)
    block = SingleStreamBlock(64, 2, 2).cuda().bfloat16().requires_grad_(False)
    apply_jetfire_to_training_model(block, torch.nn.Module(), scope="all", fused_nonlinear=fused)
    x = torch.randn(2, 37, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    vec = torch.randn(2, 1, 384, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    compiled = torch.compile(block._forward, backend="eager", fullgraph=True, dynamic=True)
    expected = block(x, vec, None)
    actual = compiled(x, vec, None)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    dy = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, (x, vec), dy), torch.autograd.grad(expected, (x, vec), dy))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [67, 2048, 3072, 3840, 4096, 6144])
def test_centered_norm_and_all_gradients(dtype, width):
    torch.manual_seed(2026)
    values = torch.randn(2, 65, width, device="cuda") + torch.linspace(0, 10, 65, device="cuda")[:, None]
    values[0, 0] = 10
    if width % 2 == 0:
        values[0, 1, 0::2] = 10 + 2**-10
        values[0, 1, 1::2] = 10 - 2**-10
    values[1, -1, -1] *= 100
    source = values.to(dtype).requires_grad_()
    weight, bias, scale, shift = (
        torch.randn(*shape, device="cuda", requires_grad=True) for shape in ((width,), (width,), (2, width), (2, width))
    )
    targets = (source, weight, bias, scale, shift)
    actual, codes, scales = norm(*targets, is_layernorm=True)
    reference = F.layer_norm(source.float(), (width,), weight, bias, eps=1e-6)
    expected = (reference * (1 + scale[:, None]) + shift[:, None]).to(dtype)
    tolerance = 0.003 if dtype == torch.bfloat16 else 0.0002
    assert _relative_error(actual, expected) < tolerance
    packed = quantize(actual)
    assert torch.equal(codes, packed.codes) and torch.equal(scales, packed.scales)
    dy = torch.randn_like(source)
    gradients = torch.autograd.grad(actual, targets, dy)
    for grad, ref in zip(gradients, torch.autograd.grad(expected, targets, dy), strict=True):
        assert _relative_error(grad, ref) < tolerance


def test_packed_bf16_product_rounds_before_shift():
    torch.manual_seed(8)
    options = dict(device="cuda", dtype=torch.bfloat16)
    source = torch.randn(1, 74, 256, **options)
    weight = torch.randn(256, **options)
    scale, shift = (torch.randn(2, 256, **options) for _ in range(2))
    ids = (torch.arange(74, device="cuda") >= 30).int()
    values = source.float()
    normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
    expected = normalized.bfloat16() * weight * (1 + scale[ids]) + shift[ids]
    packed = quantize(expected)
    for write in (False, True):
        result, codes, scales = norm(source, weight, scale=scale, shift=shift, sample_ids=ids,
                                     rounding="input", write_fp=write)
        if write:
            torch.testing.assert_close(result, expected, atol=0, rtol=0)
        assert torch.equal(scales, packed.scales) and torch.equal(codes, packed.codes)


@pytest.mark.parametrize("compiled", [False, True])
def test_modulated_layer_norm_constant_row(compiled):
    options = dict(device="cuda", dtype=torch.bfloat16)
    source = torch.full((37, 2048), 10.0, requires_grad=True, **options)
    scale = torch.tensor([0.0625, 0.0], **options).repeat(1, 1024)
    shift = torch.zeros_like(scale)
    dy = torch.tensor([1.0625, 1.125], **options).repeat(37, 1024)

    def forward(value):
        return norm(value, scale=scale, shift=shift, is_layernorm=True, rounding="affine")[0]

    run = torch.compile(forward, fullgraph=True) if compiled else forward
    (dx,) = torch.autograd.grad(run(source), source, dy)
    assert dx.count_nonzero() == 0


@pytest.mark.parametrize("rows", [0, 67])
def test_shift_only_gradient(rows):
    source = torch.randn(2, rows, 65, device="cuda", dtype=torch.bfloat16)
    shift = torch.randn(2, 1, 65, device="cuda", requires_grad=True)
    scale = torch.zeros_like(shift)
    result, _, _ = norm(source, scale=scale, shift=shift, write_fp=False)
    dy = torch.randn_like(source)
    (dshift,) = torch.autograd.grad(result, shift, dy)
    torch.testing.assert_close(dshift, dy.float().sum(1, keepdim=True))


@pytest.mark.parametrize("mode,dense", [("bidirectional_int8", False), ("forward_int8_backward_bf16", False),
                                         ("forward_int8_backward_bf16", True)])
def test_resident_prequantized_carrier(mode, dense, monkeypatch):
    from library.quantization import jetfire_triton

    options = dict(device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(96, 128, **options)
    layer = JetfireTritonLinear(weight, mode=mode, weight_bf16_for_backward=weight if dense else None)
    source = torch.randn(2, 37, 128, requires_grad=True, **options)
    packed = quantize(source)
    expected = layer(source)
    dy = torch.randn(2, 37, 192, **options)[..., ::2]
    (expected_grad,) = torch.autograd.grad(expected, source, dy)
    carrier = torch.full_like(source, float("nan"), requires_grad=True)
    with monkeypatch.context() as patch:
        def unexpected_quantization(*args, **kwargs):
            pytest.fail("Prequantized input was quantized again")

        patch.setattr(jetfire_triton, "triton_quantize_block_int8_2d", unexpected_quantization)
        actual = layer.forward_prequantized(carrier, packed.codes, packed.scales, "e8m0")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    (grad,) = torch.autograd.grad(actual, carrier, dy)
    torch.testing.assert_close(grad, expected_grad, rtol=0, atol=0)


@pytest.mark.parametrize("width", [17, 64, 1025])
def test_situ_column_tail(width):
    from library.models.moss_image.triton_ops import fused_situ_glu

    source = torch.randn(37, width * 2, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    output, codes, scales = situ(source)
    expected = fused_situ_glu(source)
    dy = torch.randn_like(output)
    assert torch.equal(output, expected)
    assert torch.equal(torch.autograd.grad(output, source, dy)[0], torch.autograd.grad(expected, source, dy)[0])
    packed = quantize(expected)
    assert torch.equal(codes, packed.codes) and torch.equal(scales, packed.scales)


@pytest.mark.parametrize("leading", [(2, 37), (1, 1, 65, 1)])
def test_bf16_rank16_up_and_noncontiguous_gradient(leading):
    torch.manual_seed(2026)
    base = torch.randn(*leading, 67, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    hidden = torch.randn(*leading, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    master = torch.randn(67, 16, device="cuda", requires_grad=True)
    targets = (base, hidden, master)
    dy = torch.randn(*leading, 134, device="cuda", dtype=torch.bfloat16)[..., ::2]
    for _ in range(2):
        actual = torch.ops.dragon_jetfire._lora_up_add.default(base, hidden, master.bfloat16())
        expected = base + F.linear(hidden, master.bfloat16())
        assert torch.equal(actual, expected)
        gradients = torch.autograd.grad(actual, targets, dy)
        for grad, ref in zip(gradients, torch.autograd.grad(expected, targets, dy), strict=True):
            torch.testing.assert_close(grad, ref, atol=0, rtol=0)
        with torch.no_grad():
            master.add_(gradients[-1], alpha=-0.01)


def test_autocast_stacked_lora_and_timestep_mask(monkeypatch):
    torch.manual_seed(17)
    layer = torch.nn.Linear(128, 96, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    adapters = []
    for index in range(2):
        adapter = LoRAModule(f"adapter_{index}", layer, 0.75, lora_dim=16, alpha=8).cuda()
        adapter.apply_to()
        with torch.no_grad():
            adapter.lora_up.weight.normal_(std=0.02)
            adapter._timestep_mask[..., ::2] = 0
        adapters.append(adapter)
    network = torch.nn.Module()
    network.unet_loras = torch.nn.ModuleList(adapters)
    apply_jetfire_to_training_model(torch.nn.Sequential(layer), network, scope="all", pack_device="cuda")
    source = torch.randn(2, 37, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    packed = quantize(source)
    calls = []
    operation = torch.ops.dragon_jetfire._lora_up_add
    original = operation.default

    def record(*args):
        calls.append(args[0].shape)
        return original(*args)

    monkeypatch.setattr(operation, "default", record)
    any_calls = []
    any_op = torch.ops.dragon_jetfire._lora_up_add_any
    orig_any = any_op.default

    def record_any(*args):
        any_calls.append(args[0].shape)
        return orig_any(*args)

    monkeypatch.setattr(any_op, "default", record_any)
    fused_calls = []
    fused_op = torch.ops.dragon_jetfire.prequantized_lora_forward
    orig_fused = fused_op.default

    def record_fused(*args):
        fused_calls.append(args[0].shape)
        return orig_fused(*args)

    monkeypatch.setattr(fused_op, "default", record_fused)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = layer(source)
        actual = invoke_jetfire_prequantized(layer, source, packed.codes, packed.scales, "e8m0")
    if is_jetfire_cuda_loaded():
        assert len(fused_calls) == 1 and len(any_calls) == 1 and len(calls) == 0
    else:
        assert len(fused_calls) == 0 and len(calls) == 2 and len(any_calls) == 0
    assert torch.equal(actual, expected)
    dy = torch.randn_like(actual)
    targets = (source, *network.parameters())
    gradients = torch.autograd.grad(actual, targets, dy)
    for grad, ref in zip(gradients, torch.autograd.grad(expected, targets, dy), strict=True):
        torch.testing.assert_close(grad, ref, atol=0, rtol=0)


@pytest.mark.parametrize("width", [65, 1024])
def test_swiglu_quantization_and_backward(width):
    torch.manual_seed(19)
    gate, up = torch.randn(37, 2 * width, device="cuda", dtype=torch.bfloat16, requires_grad=True).chunk(2, -1)
    output, codes, scales = swiglu(gate, up)
    expected = (F.silu(gate.float()) * up.float()).bfloat16()
    assert _relative_error(output, expected) < 0.001
    packed = quantize(output)
    assert torch.equal(codes, packed.codes) and torch.equal(scales, packed.scales)
    dy = torch.randn_like(output)
    grads = torch.autograd.grad(output, (gate, up), dy)
    refs = torch.autograd.grad(expected, (gate, up), dy)
    for actual, reference in zip(grads, refs, strict=True):
        assert _relative_error(actual, reference) < 0.001


@pytest.mark.parametrize("layernorm", [False, True])
@pytest.mark.parametrize("indexed", [False, True])
def test_scale_only_token_modulation_with_gradients(layernorm, indexed):
    torch.manual_seed(73)
    options = dict(device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x = torch.randn(2 if indexed else 1, 37, 128, **options)
    scale = torch.randn(3 if indexed else 1, 128, **options)
    ids = torch.arange(74, device="cuda") % 3 if indexed else None
    weight = None if layernorm else torch.randn(128, **options)
    output, codes, scales = norm(
        x, weight, scale=scale, sample_ids=ids, is_layernorm=layernorm,
        rounding="affine" if layernorm else "input",
    )
    if layernorm:
        normalized = F.layer_norm(x.float(), (128,), eps=1e-6).bfloat16()
    else:
        normalized = F.rms_norm(x.float(), (128,), eps=1e-6).bfloat16() * weight
    expected = normalized * (1 + (scale[ids].view_as(x) if indexed else scale))
    assert _relative_error(output, expected) < 0.002
    packed = quantize(output)
    assert torch.equal(codes, packed.codes) and torch.equal(scales, packed.scales)
    dy = torch.randn_like(output)
    grads = torch.autograd.grad(output, (x, scale), dy)
    refs = torch.autograd.grad(expected, (x, scale), dy)
    for actual, reference in zip(grads, refs, strict=True):
        assert _relative_error(actual, reference) < 0.015
