"""CPU, offline PTX, and CUDA coverage for Jetfire backward stochastic rounding."""

from __future__ import annotations

import os
import re
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from library.quantization import jetfire_triton
from library.quantization.jetfire_block_int8 import (
    block_int8_matmul,
    dequantize_block_int8_2d,
    quantize_block_int8_2d,
)
from library.training.bootstrap import TrainingBootstrap
from library.training.cli_args import setup_parser
from library.training.compat_matrix import check_training_compat
from networks.lora_modules.lora import LoRAModule
from web.services.config.schema_gate import normalize_patch_values


requires_cuda = pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available(),
    reason="CUDA required",
)
_SCALE_FORMATS = ("e8m0", "fp32")
_LAYOUTS = ("row_major", "column_major")
_INT8_BACKWARD = "bidirectional_int8"
_DENSE_BACKWARD = "forward_int8_backward_bf16"
_SR_KEY = "jetfire_stochastic_rounding"


def _fractional_tiles(device="cpu"):
    levels = torch.tensor([0.3, -0.7, 0.49, -0.49, 1e-7, 0.0], device=device)
    anchors = levels.new_tensor([127.0, 127.0, 127.0, 127.0, 127.0 * 2.0**-22, 0.0])
    matrix = levels.repeat_interleave(32).expand(137, -1).clone()
    matrix[::32, ::32] = anchors
    return matrix[:, :-7].contiguous(), levels


def _fractional_means(matrix):
    return torch.stack([
        matrix[:, start + 1:start + 32].mean() for start in range(0, matrix.shape[1], 32)
    ])


@pytest.mark.parametrize("scale_format", _SCALE_FORMATS)
def test_reference_sr_unbiased_and_rtn_unchanged(scale_format):
    matrix, levels = _fractional_tiles()
    generator = torch.Generator().manual_seed(463)
    default = quantize_block_int8_2d(matrix, scale_format=scale_format)
    before = generator.get_state()
    explicit_rtn = quantize_block_int8_2d(
        matrix, scale_format=scale_format, stochastic_rounding=False, generator=generator,
    )
    assert torch.equal(default.codes, explicit_rtn.codes)
    assert torch.equal(default.scales, explicit_rtn.scales)
    assert torch.equal(before, generator.get_state())
    torch.testing.assert_close(
        _fractional_means(dequantize_block_int8_2d(default)),
        levels.new_tensor([0.0, -1.0, 0.0, 0.0, 0.0, 0.0]),
        atol=0, rtol=0,
    )

    def sample(rng):
        return quantize_block_int8_2d(
            matrix, scale_format=scale_format, stochastic_rounding=True, generator=rng,
        )

    first = sample(generator)
    replay = sample(torch.Generator().manual_seed(463))
    different = sample(torch.Generator().manual_seed(464))
    assert torch.equal(first.codes, replay.codes)
    assert not torch.equal(first.codes, different.codes)
    assert torch.equal(first.scales, default.scales)
    assert not first.codes[:, -1].any()
    total = torch.zeros_like(matrix)
    for _ in range(192):
        total += dequantize_block_int8_2d(sample(generator))
    torch.testing.assert_close(_fractional_means(total / 192), levels, atol=0, rtol=0.01)


@pytest.mark.parametrize("scale_format", _SCALE_FORMATS)
@pytest.mark.parametrize("layout", _LAYOUTS)
def test_sm86_sr_quantizer_has_no_spills(scale_format, layout, tmp_path, monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    quantize, _ = jetfire_triton._triton_kernels()
    transposed = layout == "column_major"
    tiles = jetfire_triton._QUANT_TILES_PER_CTA
    constants = {
        "ROW_TILES": tiles if transposed else 1,
        "COL_TILES": 1 if transposed else tiles,
        "IS_E8M0": scale_format == "e8m0",
        "CHECK_FINITE": False,
        "STRIDE_M" if transposed else "STRIDE_K": 1,
    }
    argument_types = {"X": "*bf16", "Q": "*i8", "S": "*u8" if scale_format == "e8m0" else "*fp32", "SEED": "u64"}
    attrs = {
        (quantize.arg_names.index(name),): [["tt.divisibility", 16]]
        for name in ("X", "Q", "S", *(("STRIDE_K", "M") if transposed else ("STRIDE_M", "K")))
    }
    for stochastic in (True, False):
        constexprs = dict(constants, STOCHASTIC=stochastic, K128=False)
        signature = {
            name: argument_types.get(name, "constexpr" if name in constexprs else "i32")
            for name in quantize.arg_names
        }
        compiled = triton_compile(
            ASTSource(quantize, signature, constexprs=constexprs, attrs=attrs),
            target=GPUTarget("cuda", 86, 32),
            options={
                "num_warps": jetfire_triton._QUANT_WARPS,
                "ptx_options": "--warn-on-spills --warning-as-error",
            },
        )
        assert compiled.metadata.shared <= 101376
        ptx = compiled.asm["ptx"]
        assert ".target sm_86" in ptx and not re.search(r"\.local\b", ptx)
        assert compiled.asm["cubin"].startswith(b"\x7fELF")
        assert bool(re.search(r"\bcvt\.rmi\.\w+\.f32\b", ptx)) is stochastic
        assert bool(re.search(r"\b(?:mul|mad)\.hi\.u32\b", ptx)) is stochastic


def test_cli_default_and_web_schema_accept_stochastic_rounding():
    parser = setup_parser()
    assert getattr(parser.parse_args([]), _SR_KEY) is False
    assert getattr(parser.parse_args([f"--{_SR_KEY}"]), _SR_KEY) is True
    assert getattr(parser.parse_args([f"--{_SR_KEY}", f"--no-{_SR_KEY}"]), _SR_KEY) is False
    config = {"base_compute": "w8a8_jetfire", _SR_KEY: True}
    assert normalize_patch_values(config) == (config, [], [])
    result = check_training_compat(config, cuda_available=False)
    assert result.ok and not result.warnings


@pytest.mark.parametrize("bad_value", ["false", 1, None])
@pytest.mark.parametrize("policy", ["strict", "warn", "allow"])
def test_preflight_rejects_nonbool_stochastic_rounding(bad_value, policy):
    result = check_training_compat(
        {"base_compute": "w8a8_jetfire", _SR_KEY: bad_value}, unverified_policy=policy, cuda_available=False,
    )
    assert [(issue.code, issue.key) for issue in result.errors] == [(f"invalid_{_SR_KEY}", _SR_KEY)]


@pytest.fixture
def cpu_quantization_calls(monkeypatch):
    calls = []
    generator = torch.Generator().manual_seed(31)

    def quantize(tensor, *, scale_format, stochastic_rounding=False):
        calls.append((tuple(tensor.shape), scale_format, stochastic_rounding))
        return jetfire_triton.pack_reference_to_triton(quantize_block_int8_2d(
            tensor, scale_format=scale_format, stochastic_rounding=stochastic_rounding, generator=generator,
        ))

    def matmul(left, right, *, bias=None, dtype=torch.float32, **transpose):
        output = block_int8_matmul(
            jetfire_triton.unpack_triton_to_reference(left), jetfire_triton.unpack_triton_to_reference(right),
            **transpose,
        )
        return (output if bias is None else output + bias).to(dtype)

    monkeypatch.setattr(jetfire_triton, "triton_quantize_block_int8_2d", quantize)
    monkeypatch.setattr(jetfire_triton, "triton_block_int8_matmul", matmul)
    return calls


@pytest.mark.parametrize("mode", [_INT8_BACKWARD, _DENSE_BACKWARD])
@pytest.mark.parametrize("enabled", [False, True])
def test_bootstrap_routes_sr_only_to_packed_dy(cpu_quantization_calls, mode, enabled):
    model = nn.ModuleDict({
        "plain": nn.Linear(32, 64, bias=False),
        "adapted": nn.Linear(32, 64, bias=False),
    }).requires_grad_(False)
    expected_codes = {
        name: jetfire_triton.pack_reference_to_triton(
            quantize_block_int8_2d(layer.weight, scale_format="e8m0"),
        ).codes
        for name, layer in model.items()
    }
    lora = LoRAModule("adapted", model["adapted"], lora_dim=4, alpha=4)
    lora.apply_to()
    network = nn.Module()
    network.unet_loras = nn.ModuleList([lora])
    args = SimpleNamespace(
        base_compute="w8a8_jetfire", jetfire_scope="all", jetfire_mode=mode, jetfire_stochastic_rounding=enabled,
    )
    assert TrainingBootstrap.maybe_apply_jetfire_base(args, network, unet=model)
    assert isinstance(model["plain"], jetfire_triton.JetfireTritonLinear)
    assert torch.equal(model["plain"].codes, expected_codes["plain"])
    assert torch.equal(model["adapted"]._jetfire_codes, expected_codes["adapted"])
    assert not cpu_quantization_calls
    generator = torch.Generator().manual_seed(41)
    inputs = torch.randn(7, 32, generator=generator, requires_grad=True)
    dy = torch.randn(7, 64, generator=generator)
    forward_calls = [((7, 32), "e8m0", False)] * 2
    backward_calls = [((7, 64), "fp32", enabled)] if mode == _INT8_BACKWARD else []
    for layer in model.values():
        cpu_quantization_calls.clear()
        output = layer(inputs)
        assert torch.equal(output, layer(inputs))
        assert cpu_quantization_calls == forward_calls
        torch.autograd.grad(output, inputs, dy)
        assert cpu_quantization_calls == forward_calls + backward_calls


def test_legacy_autograd_apply_keeps_rtn(cpu_quantization_calls):
    inputs = torch.ones(7, 32, requires_grad=True)
    weight = torch.eye(32)
    apply = jetfire_triton.JetfireTritonLinearFunction.apply
    for extra_args in ((), (_INT8_BACKWARD, "fp32")):
        cpu_quantization_calls.clear()
        output = apply(inputs, weight, None, "e8m0", None, None, *extra_args)
        torch.autograd.grad(output, inputs, torch.ones_like(output))
        calls = [((7, 32), "e8m0", False), ((32, 32), "e8m0", False)]
        if extra_args:
            calls.append(((7, 32), "fp32", False))
        assert cpu_quantization_calls == calls


@requires_cuda
@pytest.mark.parametrize("scale_format", _SCALE_FORMATS)
@pytest.mark.parametrize("layout", _LAYOUTS)
def test_cuda_sr_quantizer_seed_and_unbiasedness(scale_format, layout):
    matrix, levels = _fractional_tiles("cuda")
    if layout == "column_major":
        matrix = matrix.T.contiguous().T

    def quantize(seed=None):
        return jetfire_triton.triton_quantize_block_int8_2d(
            matrix, scale_format=scale_format, stochastic_rounding=True, seed=seed,
        )

    seed = (1 << 63) | 463
    packed = quantize(seed)
    assert torch.equal(packed.codes, quantize(seed).codes)
    assert not torch.equal(packed.codes, quantize(463).codes)
    assert not torch.equal(quantize().codes, quantize().codes)
    rtn = jetfire_triton.triton_quantize_block_int8_2d(matrix, scale_format=scale_format)
    assert torch.equal(rtn.scales, packed.scales)
    assert not packed.codes[matrix.shape[0]:, :].any()
    assert not packed.codes[:, matrix.shape[1]:].any()

    total = torch.zeros_like(matrix)
    for draw in range(192):
        total += dequantize_block_int8_2d(jetfire_triton.unpack_triton_to_reference(quantize(seed + draw)))
    torch.testing.assert_close(_fractional_means(total / 192), levels, atol=0, rtol=0.01)


@requires_cuda
@pytest.mark.parametrize("backward_scale_format", _SCALE_FORMATS)
def test_cuda_bidirectional_forward_rtn_and_backward_sr_mean(backward_scale_format):
    inputs = torch.randn(512, 32, device="cuda", requires_grad=True)
    weight = torch.eye(32, device="cuda")
    dy = torch.full_like(inputs, 0.3)
    dy[:, 16:] = -0.7
    dy[::32, 0] = 127.0
    layer = jetfire_triton.JetfireTritonLinear(
        weight, mode=_INT8_BACKWARD, backward_scale_format=backward_scale_format, stochastic_rounding=True,
    )
    rtn = jetfire_triton.jetfire_triton_linear(
        inputs, None, prequantized_weight=layer.packed_weight,
        mode=_INT8_BACKWARD, backward_scale_format=backward_scale_format,
    )
    output = layer(inputs)
    assert torch.equal(output, layer(inputs))
    assert torch.equal(output, rtn)
    (rtn_dx,) = torch.autograd.grad(rtn, inputs, dy)
    assert (rtn_dx[:, 1:16] == 0).all()
    assert (rtn_dx[:, 16:] == -1).all()

    (first,) = torch.autograd.grad(output, inputs, dy, retain_graph=True)
    (second,) = torch.autograd.grad(output, inputs, dy, retain_graph=True)
    assert not torch.equal(first, second)
    total = first + second
    for _ in range(126):
        (dx,) = torch.autograd.grad(output, inputs, dy, retain_graph=True)
        total += dx
    means = torch.stack([total[:, 1:16].mean(), total[:, 16:].mean()]) / 128
    torch.testing.assert_close(means, dy.new_tensor([0.3, -0.7]), atol=0, rtol=0.01)
