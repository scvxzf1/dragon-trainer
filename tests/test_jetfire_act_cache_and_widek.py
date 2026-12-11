import gc
import os
import re
import subprocess
import sys
import weakref
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import product
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from library.quantization import (
    JetfireTritonLinear,
    apply_jetfire_to_training_model,
    block_int8_matmul,
    clear_prequantized_activation_cache,
    is_prequantized_activation_cache_enabled,
    jetfire_activation_cache,
    jetfire_triton,
    lookup_prequantized_activation,
    pack_reference_to_triton,
    quantize_block_int8_2d,
    register_prequantized_activation,
    unpack_triton_to_reference,
)
from library.quantization._hybrid_spec import ceil_div


requires_cuda = pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available(),
    reason="CUDA required",
)
_SCALE_FORMATS = tuple(product(("e8m0", "fp32"), repeat=2))
_TRANSPOSES = tuple(product((False, True), repeat=2))
_FLAG_NAMES = ("LEFT_IS_E8M0", "RIGHT_IS_E8M0", "TRANS_A", "TRANS_B", "HAS_BIAS")
_OFFLINE_VARIANTS = (
    (True, True, False, True, True),
    (False, False, False, False, False),
    (True, False, True, False, True),
    (False, True, True, True, False),
    (True, False, False, False, True),
    (False, True, False, True, False),
    (False, False, True, False, False),
    (True, True, True, True, True),
)


@pytest.fixture
def activation_cache(monkeypatch):
    monkeypatch.delenv("JETFIRE_DISABLE_ACT_CACHE", raising=False)
    clear_prequantized_activation_cache()
    yield
    clear_prequantized_activation_cache()


def _pack(tensor, *, scale_format="e8m0"):
    return pack_reference_to_triton(quantize_block_int8_2d(tensor, scale_format=scale_format))


@pytest.fixture
def cpu_jetfire_kernels(monkeypatch, activation_cache):
    quantizations = Counter()

    def quantize(tensor, *, scale_format, check_finite=False):
        assert tensor.device.type == "cpu"
        quantizations[id(tensor)] += 1
        return _pack(tensor, scale_format=scale_format)

    def matmul(left, right, *, bias=None, dtype=torch.float32, **transpose):
        output = block_int8_matmul(
            unpack_triton_to_reference(left), unpack_triton_to_reference(right), **transpose,
        )
        return (output if bias is None else output + bias.float()).to(dtype)

    monkeypatch.setattr(jetfire_triton, "triton_quantize_block_int8_2d", quantize)
    monkeypatch.setattr(jetfire_triton, "triton_block_int8_matmul", matmul)
    return quantizations


def _fanout(kind, mode):
    projections = nn.ModuleDict({
        name: nn.Linear(32, 32, bias=False, dtype=torch.bfloat16).requires_grad_(False)
        for name in ("q", "k", "v")
    })
    if kind == "linear":
        return tuple(JetfireTritonLinear(_pack(layer.weight), mode=mode) for layer in projections.values()), ()

    from networks.lora_modules.lora import LoRAModule

    network = nn.Module()
    network.unet_loras = nn.ModuleList([
        LoRAModule(name, layer, lora_dim=4, alpha=4) for name, layer in projections.items()
    ])
    generator = torch.Generator().manual_seed(52)
    for adapter in network.unet_loras:
        adapter.apply_to()
        adapter.lora_up.weight.detach().normal_(std=0.1, generator=generator)
    summary = apply_jetfire_to_training_model(projections, network, mode=mode, scope="all", pack_device="cpu")
    assert summary.lora_patched == 3
    return tuple(projections.values()), tuple(network.parameters())


@pytest.mark.parametrize("kind", ["linear", "lora"])
@pytest.mark.parametrize("mode", ["forward_int8_backward_bf16", "bidirectional_int8"])
def test_qkv_fanout_cache_matches_uncached_outputs_and_gradients(cpu_jetfire_kernels, kind, mode):
    projections, params = _fanout(kind, mode)
    inputs = torch.randn(1, 5, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(19))

    def run(enabled):
        cpu_jetfire_kernels.clear()
        for parameter in params:
            parameter.grad = None
        hidden = inputs.clone().requires_grad_()
        with jetfire_activation_cache(enabled):
            output = torch.stack([projection(hidden) for projection in projections])
            assert cpu_jetfire_kernels == {id(hidden): 1 if enabled else 3}
            output.float().square().mean().backward()
        gradients = (hidden.grad, *(parameter.grad for parameter in params))
        assert all(gradient is not None and gradient.count_nonzero() for gradient in gradients)
        return output.detach(), gradients

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


def _remember(hidden, scale_format="e8m0"):
    packed = _pack(hidden, scale_format=scale_format)
    register_prequantized_activation(hidden, packed)
    return weakref.ref(packed)


def test_single_slot_overwrites_and_old_gc_cannot_clear_successor(activation_cache):
    from library.quantization._jetfire_cache import _STATE

    first, second = torch.ones(2, 32), torch.full((2, 32), 2.0)
    old_payload = _remember(first)
    delayed_ref = _STATE.slot.entry.ref
    new_payload = _remember(second)
    assert lookup_prequantized_activation(first, scale_format="e8m0") is None
    assert old_payload() is None
    del first
    gc.collect()
    assert delayed_ref() is None
    assert lookup_prequantized_activation(second, scale_format="e8m0") is new_payload() is not None


@pytest.mark.parametrize("mutation", ["direct", "view", "metadata", "data_swap"])
def test_mutation_invalidates_cached_payload(activation_cache, mutation):
    hidden = torch.ones(3, 32)
    payload = _remember(hidden)
    version = hidden._version
    if mutation == "direct":
        hidden.add_(1)
    elif mutation == "view":
        hidden[0].mul_(2)
    elif mutation == "data_swap":
        hidden.data = torch.zeros_like(hidden)
    else:
        hidden.data = hidden[:, 1:]
    assert (hidden._version != version) == (mutation in ("direct", "view"))
    assert lookup_prequantized_activation(hidden, scale_format="e8m0") is None
    assert payload() is None


def test_inference_tensor_without_version_bypasses_cache(activation_cache):
    with torch.inference_mode():
        hidden = torch.ones(2, 32)
        payload = _remember(hidden)
        assert lookup_prequantized_activation(hidden, scale_format="e8m0") is None
        assert payload() is None


def test_inference_payload_is_not_reused_for_training(cpu_jetfire_kernels):
    layer = JetfireTritonLinear(torch.randn(32, 32), trainable=True, mode="bidirectional_int8")
    hidden = torch.ones(2, 32, requires_grad=True)
    with torch.inference_mode():
        layer(hidden)
    assert lookup_prequantized_activation(hidden, scale_format="e8m0") is None
    layer(hidden).sum().backward()
    assert cpu_jetfire_kernels[id(hidden)] == 2
    assert layer.weight.grad is not None


def test_sidecar_only_reuses_on_same_eager_cuda_stream(activation_cache, monkeypatch):
    stream, capturing = 4, False
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda tensor: True))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=stream))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    hidden = torch.ones(2, 32)
    payload = _remember(hidden)
    stream = 5
    assert lookup_prequantized_activation(hidden, scale_format="e8m0") is None
    stream, capturing = 4, True
    assert lookup_prequantized_activation(hidden, scale_format="e8m0") is None
    assert _remember(hidden)() is None
    capturing = False
    assert lookup_prequantized_activation(hidden, scale_format="e8m0") is payload() is not None


def test_scale_format_mismatch_and_explicit_clear(activation_cache):
    hidden = torch.ones(2, 32)
    e8m0_payload = _remember(hidden)
    assert lookup_prequantized_activation(hidden, scale_format="fp32") is None
    fp32_payload = _remember(hidden, "fp32")
    assert e8m0_payload() is None
    assert lookup_prequantized_activation(hidden, scale_format="fp32") is fp32_payload() is not None
    clear_prequantized_activation_cache()
    assert lookup_prequantized_activation(hidden, scale_format="fp32") is None
    assert fp32_payload() is None


def test_cache_gc_on_non_owning_thread_preserves_that_threads_slot(activation_cache):
    handoff = [torch.ones(2, 32)]
    main_payload = _remember(handoff[0])

    def delete_activation():
        other = torch.ones(2, 32)
        thread_payload = _remember(other)
        assert main_payload() is not None
        assert lookup_prequantized_activation(handoff[0], scale_format="e8m0") is None
        handoff.clear()
        gc.collect()
        assert lookup_prequantized_activation(other, scale_format="e8m0") is thread_payload() is not None

    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(delete_activation).result(timeout=10)
    assert main_payload() is None


@pytest.mark.parametrize("different_thread", [False, True])
def test_backward_releases_forward_slot(cpu_jetfire_kernels, different_thread):
    layer = JetfireTritonLinear(_pack(torch.randn(32, 32)))
    hidden = torch.ones(2, 32, requires_grad=True)
    loss = layer(hidden).sum()
    payload = weakref.ref(lookup_prequantized_activation(hidden, scale_format="e8m0"))
    if different_thread:
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(loss.backward).result(timeout=10)
    else:
        loss.backward()
    assert lookup_prequantized_activation(hidden, scale_format="e8m0") is None
    assert payload() is None


def test_online_weight_and_backward_gradient_stay_out_of_cache(cpu_jetfire_kernels, monkeypatch):
    registrations = []

    def register(tensor, packed):
        registrations.append(id(tensor))
        register_prequantized_activation(tensor, packed)

    monkeypatch.setattr(jetfire_triton, "register_prequantized_activation", register)
    layer = JetfireTritonLinear(torch.randn(32, 32), trainable=True, mode="bidirectional_int8")
    hidden = torch.ones(2, 32, requires_grad=True)
    output = layer(hidden) + layer(hidden)
    assert cpu_jetfire_kernels == {id(hidden): 1, id(layer.weight): 2}
    output.sum().backward()
    assert sum(cpu_jetfire_kernels.values()) == 5
    assert registrations == [id(hidden)]
    assert lookup_prequantized_activation(hidden, scale_format="e8m0") is None


@pytest.mark.parametrize("disabled_by", ["compiler", "context", "1", "TrUe", "YeS", "ON"])
def test_disable_switches_bypass_fanout_cache(cpu_jetfire_kernels, monkeypatch, disabled_by):
    projections, _ = _fanout("linear", "bidirectional_int8")
    hidden = torch.ones(2, 32)
    if disabled_by == "compiler":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif disabled_by != "context":
        monkeypatch.setenv("JETFIRE_DISABLE_ACT_CACHE", disabled_by)
    with jetfire_activation_cache(enabled=disabled_by != "context"):
        assert not is_prequantized_activation_cache_enabled()
        for projection in projections:
            projection(hidden)
    assert cpu_jetfire_kernels == {id(hidden): 3}
    if disabled_by == "context":
        assert is_prequantized_activation_cache_enabled()


def test_nested_context_discards_payload_when_disabling(activation_cache):
    hidden = torch.ones(2, 32)
    payload = _remember(hidden)
    with jetfire_activation_cache(False):
        assert payload() is None
        assert not is_prequantized_activation_cache_enabled()
        with jetfire_activation_cache():
            nested_payload = _remember(hidden)
            assert nested_payload() is not None
        assert nested_payload() is None
        assert not is_prequantized_activation_cache_enabled()
    assert is_prequantized_activation_cache_enabled()


def test_cache_exports_are_lazy():
    check = """
import sys
import library.quantization as quant
names = {
    'clear_prequantized_activation_cache', 'is_prequantized_activation_cache_enabled',
    'jetfire_activation_cache', 'lookup_prequantized_activation', 'register_prequantized_activation',
}
assert names <= set(quant.__all__)
assert not {'torch', 'triton', 'library.quantization._jetfire_cache'} & sys.modules.keys()
assert all(callable(getattr(quant, name)) for name in names)
assert not {'triton', 'library.quantization.jetfire_triton'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", check], check=True)


def _compile_sm86(config, flags):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from library.quantization._jetfire_triton_kernels import _jetfire_block_int8_gemm_kernel

    left_e8m0, right_e8m0, transpose_left, transpose_right, has_bias = flags
    unit_strides = (("AM", "SAM") if transpose_left else ("AK", "SAK")) + (
        ("BK", "SBK") if transpose_right else ("BN", "SBN")
    )
    if has_bias:
        unit_strides += ("BIAS_STRIDE",)
    kernel = _jetfire_block_int8_gemm_kernel.fn
    constants = {**config.kwargs, **dict(zip(_FLAG_NAMES, flags)), **dict.fromkeys(unit_strides, 1)}
    if not has_bias:
        constants["BIAS"] = None
    signature = dict.fromkeys(kernel.arg_names, "i32")
    signature.update(A="*i8", B="*i8", SA="*u8" if left_e8m0 else "*fp32",
                     SB="*u8" if right_e8m0 else "*fp32", BIAS="*fp32", Y="*fp32")
    signature.update(dict.fromkeys(constants, "constexpr"))
    aligned = {"A", "B", "SA", "SB", "BIAS", "Y", "AM", "AK", "BN", "BK"} - constants.keys()
    attrs = {(kernel.arg_names.index(name),): [["tt.divisibility", 16]] for name in sorted(aligned)}
    return triton.compile(
        ASTSource(kernel, signature, constexprs=constants, attrs=attrs),
        target=GPUTarget("cuda", 86, 32),
        options={"num_warps": config.num_warps, "num_stages": config.num_stages,
                 "ptx_options": "--warn-on-spills --warn-on-local-memory-usage --warning-as-error"},
    )


def _ptx_has_local_memory(ptx):
    return re.search(r"\b(?:ld|st|cvta|isspacep)\.local\b|^\s*\.local\b", ptx, re.MULTILINE) is not None


def _count_async_copies(ptx):
    return len(re.findall(r"\bcp\.async\.(?:ca|cg)\.shared\.global\b", ptx))


def _assert_sm86_config(config, flags):
    compiled = _compile_sm86(config, flags)
    ptx = compiled.asm["ptx"]
    description = f"{config}; flags={flags}"
    assert compiled.metadata.shared <= 101376, description
    assert "mma.sync" in ptx and _count_async_copies(ptx), description
    assert not _ptx_has_local_memory(ptx), description
    assert "mul.rn.f32" in ptx and ".ftz" not in ptx, description


def test_every_gemm_config_compiles_for_sm86():
    from library.quantization._jetfire_triton_kernels import _CONFIGS

    assert {config.kwargs["BLOCK_K"] for config in _CONFIGS} == {32, 64, 128}
    for config in _CONFIGS:
        _assert_sm86_config(config, _OFFLINE_VARIANTS[0])


@pytest.mark.parametrize("flags", _OFFLINE_VARIANTS[1:])
def test_widek_layout_and_scale_variants_compile_for_sm86(flags):
    from library.quantization._jetfire_triton_kernels import _CONFIGS

    for config in _CONFIGS:
        if config.kwargs["BLOCK_K"] in (64, 128):
            _assert_sm86_config(config, flags)


def _launch_gemm(left, right, block_k, transpose_left=False, transpose_right=False, bias=None):
    from library.quantization._jetfire_triton_kernels import _CONFIGS, _jetfire_block_int8_gemm_kernel

    left_codes, left_scales = left.codes.cuda(), left.scales.cuda()
    right_codes, right_scales = right.codes.cuda(), right.scales.cuda()
    rows, inner = left.shape[::-1] if transpose_left else left.shape
    columns = right.shape[0] if transpose_right else right.shape[1]
    if transpose_left:
        left_codes, left_scales = left_codes.T, left_scales.T
    if transpose_right:
        right_codes, right_scales = right_codes.T, right_scales.T
    output = torch.empty((rows, columns), dtype=torch.float32, device=left_codes.device)
    config = next(
        config for config in _CONFIGS
        if (config.kwargs["BLOCK_M"], config.kwargs["BLOCK_N"], config.kwargs["BLOCK_K"]) == (64, 64, block_k)
    )
    grid = (ceil_div(rows, 64) * ceil_div(columns, 64),)
    _jetfire_block_int8_gemm_kernel.fn[grid](
        left_codes, right_codes, left_scales, right_scales, bias, output, rows, columns, inner,
        *left_codes.stride(), *right_codes.stride(), *left_scales.stride(), *right_scales.stride(),
        bias.stride(0) if bias is not None else 0,
        LEFT_IS_E8M0=left.scale_format == "e8m0", RIGHT_IS_E8M0=right.scale_format == "e8m0",
        TRANS_A=transpose_left, TRANS_B=transpose_right, HAS_BIAS=bias is not None,
        **config.kwargs, num_warps=config.num_warps, num_stages=config.num_stages,
    )
    return output.cpu()


@requires_cuda
@pytest.mark.parametrize("block_k", [32, 64, 128])
@pytest.mark.parametrize("inner", [32, 33, 65, 96, 97, 129, 256])
@pytest.mark.parametrize("transpose_left,transpose_right", _TRANSPOSES)
@pytest.mark.parametrize("left_format,right_format", _SCALE_FORMATS)
def test_cuda_each_block_k_matches_reference(block_k, inner, transpose_left, transpose_right, left_format, right_format):
    rows, columns = 65, 97
    generator = torch.Generator().manual_seed(42)
    gains = 2.0 ** (torch.arange(inner) // 32 % 3 - 1)
    left = torch.randn(rows, inner, generator=generator) * gains
    right = torch.randn(inner, columns, generator=generator)
    ref_left = quantize_block_int8_2d(left.T if transpose_left else left, scale_format=left_format)
    ref_right = quantize_block_int8_2d(right.T if transpose_right else right, scale_format=right_format)
    reference = block_int8_matmul(ref_left, ref_right, transpose_left=transpose_left, transpose_right=transpose_right)
    bias = None
    if inner % 2:
        bias_values = torch.randn(2 * columns, generator=generator)
        reference += bias_values[::2]
        bias = bias_values.cuda()[::2]
    output = _launch_gemm(
        pack_reference_to_triton(ref_left), pack_reference_to_triton(ref_right),
        block_k, transpose_left, transpose_right, bias,
    )
    torch.testing.assert_close(output, reference, atol=5e-5, rtol=2e-5)


@requires_cuda
@pytest.mark.parametrize("block_k", [32, 64, 128])
@pytest.mark.parametrize("left_scale,right_scale,value,expected", [
    (51, 51, 1, 2.0 ** -147), (197, 197, 0, 0.0), (255, 127, 1, torch.nan),
])
def test_cuda_each_block_k_preserves_extreme_scales(block_k, left_scale, right_scale, value, expected):
    from library.quantization import PackedBlockInt8Matrix

    left_codes = torch.zeros(32, 96, dtype=torch.int8)
    right_codes = torch.zeros(96, 32, dtype=torch.int8)
    left_codes[:, 64:] = value
    right_codes[64:, :] = value
    left = PackedBlockInt8Matrix((32, 96), left_codes, torch.tensor([[0, 0, left_scale]], dtype=torch.uint8), "e8m0")
    right = PackedBlockInt8Matrix((96, 32), right_codes, torch.tensor([[0], [0], [right_scale]], dtype=torch.uint8), "e8m0")
    output = _launch_gemm(left, right, block_k)
    torch.testing.assert_close(output, torch.full_like(output, expected), rtol=0, atol=0, equal_nan=True)
    reference = block_int8_matmul(unpack_triton_to_reference(left), unpack_triton_to_reference(right))
    torch.testing.assert_close(output, reference, rtol=0, atol=0, equal_nan=True)
