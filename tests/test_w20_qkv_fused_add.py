"""Ordered QKV input gradients on CPU, in Triton, and in MOSS attention replay."""

import pytest
import torch
from torch import nn
from triton.runtime.interpreter import InterpretedFunction

from library.models.moss_image import math as moss
from library.models.moss_image import retain_attention
from library.ops import fused_grad_add as add
from library.quantization import apply_jetfire_to_training_model
from library.quantization import jetfire_fused_wiring as wiring
from library.quantization.jetfire_adaptive_policy import DeviceProfile
from networks.lora_modules.lora import LoRAModule
from tests.test_moss_retain_attention import cpu_attention as cpu_attention


def _assert_bits(actual, expected):
    assert actual.dtype == expected.dtype
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def _gradients(n, dtype, device="cpu"):
    rng = torch.Generator(device=device).manual_seed(2041)
    grads = tuple(torch.randn(n, device=device, generator=rng).to(dtype) for _ in range(6))
    # FP32 accumulation followed by a single cast gives 2 instead of 0.
    for g, value in zip(grads, (4096, 1, -4096, 4096, 1, -4096), strict=True):
        g[-1] = value
    return grads


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n", [1, 17, 1025, 4925 * 3072])
def test_cpu_ordered_chain(n, dtype):
    grads = _gradients(n, dtype)
    a, b, c, d, e, f = grads
    expected = ((((a + b) + c) + d) + e) + f
    assert expected[-1] == 0
    _assert_bits(add.fused_add_chain_cuda(grads), expected)
    # Triton 3.7's CPU interpreter truncates FP32 -> BF16. Model the CUDA
    # round-to-nearest conversion explicitly for both types at production size.
    acc = a
    for g in grads[1:]:
        acc = (acc.float() + g.float()).to(dtype)
    _assert_bits(acc, expected)


def _interpret(grads):
    n = grads[0].numel()
    out = torch.empty_like(grads[0])
    kernel = InterpretedFunction(add.fused_add_chain_fp16.fn)
    kernel[((n + 1023) // 1024,)](grads, out, n, 1024)
    return out


@pytest.mark.parametrize("n", [1, 17, 1025])
@pytest.mark.parametrize("count", [3, 4, 5, 6])
def test_triton_fp16_cpu_interpreter(n, count):
    grads = _gradients(n, torch.float16)[:count]
    _assert_bits(_interpret(grads), add.fused_add_chain_cuda(grads))


def test_eager_fallback_preserves_broadcast_promotion_and_errors():
    a = torch.randn(5, 3, dtype=torch.float16).t()
    b = torch.randn(1, 5, dtype=torch.bfloat16)
    c = torch.randn(3, 1)
    assert torch.equal(add.fused_add_chain_cuda([a, b, c]), (a + b) + c)
    with pytest.raises(RuntimeError, match="size of tensor"):
        add.fused_add_chain_cuda((a, b, torch.ones(2)))


@pytest.fixture
def chains(monkeypatch):
    calls = []
    real_add = add.fused_add_chain_cuda

    def record(grads):
        calls.append(grads)
        return real_add(grads)

    monkeypatch.setattr(add, "fused_add_chain_cuda", record)
    return calls


@pytest.mark.parametrize("indices", [(2,), (1, 4), (0, 2, 5), (0, 1, 3, 5), tuple(range(6))])
def test_zero_copy_fanout_and_unused_edges(indices, chains):
    x = torch.randn(17, dtype=torch.float16, requires_grad=True)
    views = add._SharedInputFanoutFn.apply(x, 6)
    assert all(v.data_ptr() == x.data_ptr() for v in views)
    assert [v.output_nr for v in views] == list(range(6))
    grads = _gradients(17, x.dtype)[:len(indices)]
    dx, = torch.autograd.grad(tuple(views[i] for i in indices), x, grads)
    expected = grads[0]
    for g in grads[1:]:
        expected = expected + g
    _assert_bits(dx, expected)
    assert [len(call) for call in chains] == ([len(indices)] if len(indices) >= 3 else [])


def _block(*, fused, device="cpu", width=64, adapters="qkv", dtype=torch.float16):
    torch.manual_seed(1920)
    block = moss._Block(width, 2 * width, 2).to(device, dtype).requires_grad_(False)
    model = nn.Module()
    model.layers = nn.ModuleList([block])
    network = nn.Module()
    network.unet_loras = nn.ModuleList(
        LoRAModule(name, block.proj[name], lora_dim=16, alpha=16).to(device, dtype) for name in adapters
    )
    for adapter in network.unet_loras:
        adapter.apply_to()
        with torch.no_grad():
            adapter.lora_up.weight.normal_(std=0.05)
    apply_jetfire_to_training_model(model, network, scope="main_blocks", fused_nonlinear=fused)
    return block, network


def _record_edges(outputs, source):
    """Observe actual arrival order at the original shared activation."""
    target = torch.autograd.graph.get_gradient_edge(source).node
    pending = [out.grad_fn for out in outputs]
    seen = set()
    arrivals = []
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        for index, (parent, _) in enumerate(node.next_functions):
            if parent is target:
                node.register_hook(lambda inputs, outputs, i=index: arrivals.append(inputs[i].clone()))
            elif parent is not None:
                pending.append(parent)
    return arrivals


@pytest.mark.parametrize("path,adapters,dtype", [
    ("tensor", "", torch.float16),
    ("tensor", "qk", torch.bfloat16),
    ("tensor", "qkv", torch.float16),
    ("tuple", "qkv", torch.float16),
    ("epilogue", "qkv", torch.float16),
])
def test_project_shared_input_preserves_edge_order(monkeypatch, chains, path, adapters, dtype):
    block, network = _block(fused=path != "tensor", width=128, adapters=adapters, dtype=dtype)
    modules = tuple(block.proj[name] for name in "qkv")
    source = torch.randn(1, 128, 128, dtype=dtype, requires_grad=True)
    value = source
    if path != "tensor":
        shift, scale = torch.randn(2, 1, 128, dtype=dtype)
        source, codes, scales = wiring.moss_norm(block, source, block.norm1, scale, shift, dtype, None, "qkv")
        if path == "epilogue":
            # Select SM75 routing only. Run the real registered prequantized
            # LoRA op and its autograd formula on CPU tensors.
            class Carrier(torch.Tensor):
                is_cuda = True

            profile = DeviceProfile((7, 5), native_loaded=True)
            monkeypatch.setattr(wiring, "is_jetfire_cuda_loaded", lambda device: True)
            monkeypatch.setattr(wiring, "_dispatch_profile", lambda device, native_loaded: (profile, False))
            monkeypatch.setenv("JETFIRE_SM75_FUSED_LORA", "1")
            monkeypatch.delenv("JETFIRE_SM75_FUSED_LORA_MAX_K", raising=False)
            source = source.as_subclass(Carrier)
        value = source, codes, scales

    dy = tuple(torch.randn(1, 128, 128, dtype=dtype) for _ in modules)
    targets = (source, *network.parameters())
    monkeypatch.setenv("DRAGON_FUSED_GRAD_ADD", "0")
    baseline = wiring.project_shared_input(modules, value)
    if path == "epilogue":
        assert all("prequantized_lora_forward" in t.grad_fn.next_functions[0][0].name() for t in baseline)
    arrivals = _record_edges(baseline, source)
    expected = torch.autograd.grad(baseline, targets, dy)
    assert not chains and len(arrivals) == 3 + len(adapters)

    monkeypatch.setenv("DRAGON_FUSED_GRAD_ADD", "1")
    outputs = wiring.project_shared_input(modules, value)
    actual = torch.autograd.grad(outputs, targets, dy)
    for got, ref in zip(outputs + actual, baseline + expected, strict=True):
        _assert_bits(got, ref)
    captured, = chains
    for got, ref in zip(captured, arrivals, strict=True):
        _assert_bits(got, ref)
    if dtype == torch.float16:
        _assert_bits(_interpret(captured), expected[0])


@pytest.mark.parametrize("prequantized", [False, True])
def test_bypass_no_grad_and_compile(monkeypatch, prequantized):
    block, _ = _block(fused=prequantized, adapters="")
    layers = tuple(block.proj[name] for name in "qkv")
    x = torch.randn(1, 17, 64, dtype=torch.float16)
    packed = wiring._linear_quantize(x, scale_format="e8m0")
    value = (x, packed.codes, packed.scales) if prequantized else x
    monkeypatch.setenv("DRAGON_FUSED_GRAD_ADD", "1")

    def forbidden(*args):
        pytest.fail("fanout was active without gradients or during graph capture")

    monkeypatch.setattr(add._SharedInputFanoutFn, "apply", forbidden)
    wiring.project_shared_input(layers, value)
    x.requires_grad_()
    with torch.no_grad():
        wiring.project_shared_input(layers, value)
    dy = tuple(torch.randn_like(x) for _ in layers)
    monkeypatch.setenv("DRAGON_FUSED_GRAD_ADD", "0")
    expected = wiring.project_shared_input(layers, value)
    ref_dx, = torch.autograd.grad(expected, x, dy)
    monkeypatch.setenv("DRAGON_FUSED_GRAD_ADD", "1")
    compiled = torch.compile(wiring.project_shared_input, backend="eager", fullgraph=True)
    outputs = compiled(layers, value)
    for got, ref in zip(outputs, expected, strict=True):
        _assert_bits(got, ref)
    dx, = torch.autograd.grad(outputs, x, dy)
    _assert_bits(dx, ref_dx)


def _check_replay(monkeypatch, chains, device):
    width, length = (256, 129) if device == "cuda" else (64, 17)
    block, network = _block(fused=True, device=device, width=width)
    block.attn_mode = "mem_efficient"
    x = torch.randn(1, length, width, device=device, dtype=torch.float16, requires_grad=True)
    mod = torch.randn(1, 6, width, device=device, dtype=x.dtype)
    rope = moss._RoPE(width // 2, 10000).to(device)(4, 4, length - 16, device)
    dy = torch.randn_like(x)

    def step():
        y = retain_attention.run_retained_attention_block(block, x, rope, mod)
        return torch.autograd.grad(y, (x, *network.parameters()), dy)

    monkeypatch.setenv("DRAGON_FUSED_GRAD_ADD", "0")
    expected = step()
    assert not chains
    monkeypatch.delenv("DRAGON_FUSED_GRAD_ADD")
    actual = step()
    assert [len(call) for call in chains] == [6]
    for got, ref in zip(actual, expected, strict=True):
        assert got.isfinite().all()
        _assert_bits(got, ref)


def test_cpu_moss_retained_block(cpu_attention, monkeypatch, chains):
    _check_replay(monkeypatch, chains, "cpu")


@pytest.fixture
def launches(monkeypatch):
    calls = []
    launch = add.fused_add_chain_fp16.run

    def record(grads, *args, **kwargs):
        calls.append(len(grads))
        return launch(grads, *args, **kwargs)

    monkeypatch.setattr(add.fused_add_chain_fp16, "run", record)
    return calls


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_six_way_bitwise(dtype, launches):
    for n in (1, 17, 1025, 4925 * 3072):
        grads = _gradients(n, dtype, "cuda")
        a, b, c, d, e, f = grads
        _assert_bits(add.fused_add_chain_cuda(grads), ((((a + b) + c) + d) + e) + f)
    assert launches == [6] * 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_partial_chains_and_fallbacks(launches):
    grads = _gradients(1025, torch.float16, "cuda")
    a, b, c = grads[:3]
    expected = a + b
    for count in (3, 4, 5):
        expected = expected + grads[count - 1]
        _assert_bits(add.fused_add_chain_cuda(grads[:count]), expected)
    strided = torch.randn(1025, 2, device="cuda", dtype=a.dtype)[:, 0]
    _assert_bits(add.fused_add_chain_cuda((a, b, strided)), (a + b) + strided)
    _assert_bits(add.fused_add_chain_cuda((a, b, c[:1])), (a + b) + c[:1])
    assert torch.equal(add.fused_add_chain_cuda((a, b, c.float())), (a + b) + c.float())
    assert launches == [3, 4, 5]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_moss_retained_block_fp16(monkeypatch, chains, launches):
    _check_replay(monkeypatch, chains, "cuda")
    assert launches == [6]
