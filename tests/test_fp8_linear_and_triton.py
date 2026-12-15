"""Frozen linear contract tests and real CUDA byte/probe checks."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from library.quantization import fp8_linear as fp8
from library.quantization import fp8_reference as ref
from library.runtime.block_swap_payload import BlockSwapManagedTensor, set_block_swap_payload_placement

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _decode_blocks(codes, scales):
    rows, width = codes.shape
    assert scales.dtype == torch.float8_e8m0fnu and scales.data_ptr() % 16 == 0
    logical = ref.unswizzle_mxfp8_scales_32_4_4(scales.view(torch.uint8), rows, width // 32)
    return codes.float() * ref.decode_e8m0(logical).repeat_interleave(32, dim=1)


def _mock_mm(recipe, calls):
    scaling = {
        "tensorwise": F.ScalingType.TensorWise,
        "rowwise": F.ScalingType.RowWise,
        "mxfp8_2d": F.ScalingType.BlockWise1x32,
    }[recipe]

    def scaled_mm(left, right, *, scale_a, scale_recipe_a, scale_b, scale_recipe_b, swizzle_a, swizzle_b,
                  output_dtype, use_fast_accum, bias=None):
        assert left.is_contiguous() and right.T.is_contiguous()
        assert left.dtype == right.dtype == torch.float8_e4m3fn
        assert left.shape[1] == right.shape[0] and right.size(1) % 16 == 0
        assert scale_recipe_a == scale_recipe_b == scaling
        assert output_dtype == torch.bfloat16 and use_fast_accum is False and bias is None
        calls.append((left.shape, right.shape))
        if recipe == "mxfp8_2d":
            assert swizzle_a == swizzle_b == F.SwizzleType.SWIZZLE_32_4_4
            assert left.size(1) % 128 == right.size(1) % 128 == 0
            result = _decode_blocks(left, scale_a) @ _decode_blocks(right.T, scale_b).T
        else:
            assert swizzle_a is swizzle_b is None
            assert scale_a.dtype == scale_b.dtype == torch.float32
            if recipe == "rowwise":
                assert scale_a.shape == (left.size(0), 1) and scale_b.shape == (1, right.size(1))
                if len(calls) == 2:
                    assert (scale_b == 1).all()
            else:
                assert scale_a.numel() == scale_b.numel() == 1
            result = (left.float() * scale_a) @ (right.float() * scale_b)
        return result.bfloat16()

    return scaled_mm


@pytest.mark.parametrize("recipe", fp8.RECIPES)
@pytest.mark.parametrize("block_swap", [False, True])
def test_frozen_linear_reload_and_autograd(monkeypatch, recipe, block_swap):
    calls = []
    monkeypatch.setattr(fp8, "require_fp8_hardware_support", lambda recipe, device: None)
    monkeypatch.setattr(F, "scaled_mm", _mock_mm(recipe, calls))
    source = nn.Linear(129, 51, dtype=torch.bfloat16)
    layer = fp8.Fp8Linear.from_linear(source, recipe=recipe, pack_device="cpu", block_swap=block_swap)
    assert not list(layer.parameters())
    packed = layer.packed_weight.to("cpu")
    before = {name: value.clone() for name, value in fp8._payloads(packed)}
    assert packed.q_u8.dtype == torch.uint8 and packed.bias.dtype == torch.bfloat16
    if recipe == "mxfp8_2d":
        assert packed.fwd_scales_u8.dtype == packed.bwd_scales_u8.dtype == torch.uint8
    else:
        assert packed.scale_bits.dtype == torch.int32
    layer.to(torch.float16)
    for name, value in fp8._payloads(layer.packed_weight):
        assert value.dtype == before[name].dtype and torch.equal(value, before[name])
    inputs = torch.randn(2, 7, 129, dtype=torch.bfloat16, requires_grad=True)
    gradients = torch.randn(2, 7, 51, dtype=torch.bfloat16)
    original = gradients.clone()
    expected, expected_dx = ref.reference_fp8_forward_backward(
        inputs.detach(), source.weight.detach(), gradients, recipe=recipe,
    )
    set_block_swap_payload_placement(layer, active=block_swap)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(saved.append, lambda tensor: tensor):
        output = layer(inputs)
    assert not saved and not output.grad_fn.saved_tensors
    assert not any(isinstance(value, torch.Tensor) for value in vars(output.grad_fn).values())
    if block_swap:
        carriers = [child for child in layer.modules() if isinstance(child, BlockSwapManagedTensor)]
        assert len(carriers) == len(before) and callable(output.grad_fn.source)
        for carrier in carriers:
            old_slot = carrier.weight
            carrier.weight = old_slot.clone()
            old_slot.zero_()
    output.backward(gradients)
    assert torch.equal(original, gradients) and len(calls) == 2
    assert source.weight.grad is source.bias.grad is None
    torch.testing.assert_close(output, expected.bfloat16() + source.bias.detach(), atol=0.008, rtol=0.01)
    torch.testing.assert_close(inputs.grad, expected_dx.bfloat16(), atol=0.004, rtol=0.01)
    for name, value in fp8._payloads(layer.packed_weight):
        assert torch.equal(value, before[name])


@pytest.mark.parametrize("recipe", fp8.RECIPES)
def test_noncontiguous_aligned_inference(monkeypatch, recipe):
    calls = []
    monkeypatch.setattr(fp8, "require_fp8_hardware_support", lambda recipe, device: None)
    monkeypatch.setattr(F, "scaled_mm", _mock_mm(recipe, calls))
    layer = fp8.Fp8Linear.from_linear(nn.Linear(128, 64, bias=False), recipe=recipe)
    output = layer(torch.randn(128, 32).T)
    assert len(calls) == 1 and output.grad_fn is None and output.shape == (32, 64)


def test_no_silent_fallback_on_cpu():
    with pytest.raises(ValueError, match="Unsupported FP8 recipe"):
        fp8.pack_fp8_weight(torch.ones(8, 8), recipe="unknown")
    layer = fp8.Fp8Linear.from_linear(nn.Linear(8, 8))
    with pytest.raises(RuntimeError, match="FP8 rowwise unsupported.*CUDA required"):
        layer(torch.ones(8, 8))


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("premultiply", [True, False])
def test_triton_rowwise_bitwise(dtype, premultiply):
    from library.quantization.fp8_triton import triton_quantize_rowwise_fp8

    values = torch.randn(2, 4033, 9, device="cuda").transpose(1, 2)
    values[0, 0] = 0
    values[0, 1] *= 1e-39
    values[0, 2] *= 1e-12
    values[1, 0, 0] = 1e29
    scales = torch.randn(4033, 1, device="cuda") if premultiply else None
    before = values.clone()
    codes, factors = triton_quantize_rowwise_fp8(values, scales, dtype=dtype)
    expected, decoded, _ = ref.quantize_rowwise_fp8(values, col_scales=scales, dtype=dtype)
    assert torch.equal(before, values) and torch.equal(decoded, factors)
    assert torch.equal(codes.view(torch.uint8), expected.view(torch.uint8))


@requires_cuda
@pytest.mark.parametrize("width,rows,pad_k", [(4032, 4200, 128), (129, 133, 32), (61, 11, 128)])
def test_triton_swizzle_bitwise(width, rows, pad_k):
    from library.quantization.fp8_triton import triton_quantize_mxfp8_1x32_swizzled

    values = torch.randn(width, rows, device="cuda").T
    values[0] = -0.0
    values[1] *= 1e-39
    values[2, 0] = 1e30
    values[3, 0] = 448.0
    values[4, 0] = 448.00003
    before = values.clone()
    codes, scales = triton_quantize_mxfp8_1x32_swizzled(values, pad_k)
    expected, logical, _ = ref.quantize_mxfp8_1x32(values, pad_k=pad_k)
    assert torch.equal(values, before) and torch.equal(scales, ref.swizzle_mxfp8_scales_32_4_4(logical))
    assert torch.equal(codes.view(torch.uint8), expected.view(torch.uint8))


@requires_cuda
def test_triton_nonfinite_values():
    from library.quantization.fp8_triton import triton_quantize_mxfp8_1x32_swizzled, triton_quantize_rowwise_fp8

    values = torch.tensor([[torch.nan, 1.0], [torch.inf, 2.0], [-torch.inf, -1.0]], device="cuda")
    codes, factors = triton_quantize_rowwise_fp8(values)
    expected, scales, _ = ref.quantize_rowwise_fp8(values)
    torch.testing.assert_close(factors, scales, equal_nan=True)
    assert torch.equal(codes.view(torch.uint8), expected.view(torch.uint8))
    codes, factors = triton_quantize_mxfp8_1x32_swizzled(values)
    expected, scales, _ = ref.quantize_mxfp8_1x32(values)
    assert torch.equal(factors, ref.swizzle_mxfp8_scales_32_4_4(scales))
    assert torch.equal(codes.view(torch.uint8), expected.view(torch.uint8))


@requires_cuda
@pytest.mark.parametrize("recipe", fp8.RECIPES)
def test_real_hardware_probe(monkeypatch, recipe):
    fp8.clear_fp8_hardware_probe_cache()
    original = F.scaled_mm
    calls = []

    def observe(*args, **kwargs):
        calls.append(tuple(arg.shape for arg in args))
        return original(*args, **kwargs)

    monkeypatch.setattr(F, "scaled_mm", observe)
    supported, reason = fp8.probe_fp8_hardware_support(recipe, "cuda")
    assert fp8.probe_fp8_hardware_support(recipe, torch.cuda.current_device()) == (supported, reason)
    assert len(calls) == 2
    if torch.cuda.get_device_capability() == (8, 6):
        assert not supported and "forward" in reason and "backward" in reason and "scaled_mm" in reason
    if not supported:
        with pytest.raises(RuntimeError, match=f"FP8 {recipe} unsupported"):
            fp8.require_fp8_hardware_support(recipe)
    else:
        fp8.require_fp8_hardware_support(recipe)
    assert len(calls) == 2
    fp8.clear_fp8_hardware_probe_cache()


def test_capability_cli(tmp_path):
    output = tmp_path / "fp8.json"
    script = Path(__file__).resolve().parents[1] / "scripts/quantization/probe_fp8.py"
    result = subprocess.run(
        [sys.executable, str(script), "--suite", "capability", "--json-out", str(output)],
        cwd=tmp_path, capture_output=True, text=True, timeout=60, check=True,
    )
    report = json.loads(output.read_text())
    assert report == json.loads(result.stdout) and "Traceback" not in result.stderr
    assert set(report["recipes"]) == set(fp8.RECIPES)
    for record in report["recipes"].values():
        assert set(record) == {"capability"} and record["capability"]["reason"]
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() == (8, 6):
            assert not record["capability"]["supported"]
