from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch.nn.functional import linear

from library.quantization import (
    BlockInt8Tensor,
    JetfireLinearFunction,
    block_int8_matmul,
    dequantize_block_int8_2d,
    estimate_block_int8_bytes,
    jetfire_linear,
    quantize_block_int8_2d,
)


FORMATS = {"fp16": torch.float16, "e8m0": torch.uint8, "fp32": torch.float32}
MODES = ("forward_int8_backward_bf16", "bidirectional_int8")


def _rand(*shape: int, seed: int = 17) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), device="cpu")


def _restore(tensor: torch.Tensor, scale_format: str, block_size: int = 32) -> torch.Tensor:
    return dequantize_block_int8_2d(quantize_block_int8_2d(tensor, scale_format=scale_format, block_size=block_size))


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).double().norm() / expected.double().norm()).item()


@pytest.mark.parametrize("scale_format", FORMATS)
@pytest.mark.parametrize("shape", [(32, 32), (37, 53), (1, 17), (65, 33)])
def test_roundtrip_padding_and_storage(shape, scale_format):
    tensor = _rand(*shape)
    packed = quantize_block_int8_2d(tensor, scale_format=scale_format)
    restored = dequantize_block_int8_2d(packed)
    rows, cols = ((axis + 31) // 32 for axis in shape)
    assert packed.shape == restored.shape == shape
    assert packed.codes.shape == (rows, cols, 32, 32)
    assert packed.scales.shape == (rows, cols)
    assert packed.codes.dtype == torch.int8 and packed.scales.dtype == FORMATS[scale_format]
    assert packed.codes.min() >= -127 and packed.codes.max() <= 127
    matrix_codes = packed.codes.transpose(1, 2).reshape(rows * 32, cols * 32)
    assert torch.count_nonzero(matrix_codes[shape[0]:]) == 0
    assert torch.count_nonzero(matrix_codes[:, shape[1]:]) == 0
    assert _relative_l2(restored, tensor) < 0.02
    estimate = estimate_block_int8_bytes(shape, scale_format=scale_format)
    assert estimate.code_bytes == packed.codes.untyped_storage().nbytes() == rows * cols * 1024
    assert estimate.scale_bytes == packed.scales.untyped_storage().nbytes() == rows * cols * FORMATS[scale_format].itemsize
    assert estimate.packed_bytes == estimate.code_bytes + estimate.scale_bytes
    assert estimate.bf16_bytes == tensor.numel() * 2
    assert estimate.compression_ratio == estimate.bf16_bytes / estimate.packed_bytes
    if shape == (1, 17):
        assert estimate.compression_ratio < 1


@pytest.mark.parametrize("scale_format", FORMATS)
def test_zero_blocks_and_outlier_isolation(scale_format):
    tensor = _rand(65, 67)
    tensor[32:64, 32:64] = 0
    before = quantize_block_int8_2d(tensor, scale_format=scale_format)
    assert before.scales[1, 1] == 0
    assert torch.count_nonzero(before.codes[1, 1]) == 0
    changed = tensor.clone()
    changed[0, 0] = 100 * tensor[:32, :32].abs().max()
    after = quantize_block_int8_2d(changed, scale_format=scale_format)
    unaffected = torch.ones_like(before.scales, dtype=torch.bool)
    unaffected[0, 0] = False
    assert not torch.equal(after.scales[0, 0], before.scales[0, 0])
    assert torch.equal(before.scales[unaffected], after.scales[unaffected])
    assert torch.equal(before.codes[unaffected], after.codes[unaffected])
    delta = dequantize_block_int8_2d(after) - dequantize_block_int8_2d(before)
    assert torch.count_nonzero(delta[32:]) == torch.count_nonzero(delta[:32, 32:]) == 0


def test_scale_encoding_boundaries():
    raw = torch.tensor([2.0**-25, 2.0**-24, 2.0**-14])
    packed_half = quantize_block_int8_2d((raw * 127).reshape(1, 3), scale_format="fp16", block_size=1)
    torch.testing.assert_close(packed_half.scales[0].float(), torch.tensor([0.0, 2.0**-24, 2.0**-14]), rtol=0, atol=0)
    assert packed_half.codes.flatten().tolist() == [0, 127, 127]

    exact = torch.tensor(127 * 2.0**-30)
    above = torch.nextafter(exact, torch.tensor(torch.inf))
    values = torch.stack((torch.zeros_like(exact), exact, above, torch.tensor(127 * 2.0**-126)))
    packed_exp = quantize_block_int8_2d(values, scale_format="e8m0", block_size=1)
    assert packed_exp.scales.flatten().tolist() == [0, 97, 98, 1]
    assert packed_exp.codes.flatten().tolist() == [0, 127, 64, 127]

    encoded_endpoints = BlockInt8Tensor(
        (1, 2), torch.ones(1, 2, 1, 1, dtype=torch.int8), torch.tensor([[254, 255]], dtype=torch.uint8),
    )
    endpoints = dequantize_block_int8_2d(encoded_endpoints)
    assert endpoints[0, 0] == 2.0**127 and torch.isnan(endpoints[0, 1])

    tiny = torch.tensor([2.0**-149])
    packed_single = quantize_block_int8_2d(tiny, scale_format="fp32")
    assert packed_single.scales[0, 0] == tiny[0]
    assert torch.equal(dequantize_block_int8_2d(packed_single), tiny)


@pytest.mark.parametrize("peak", [1e-9, 1e-8, 1e-7])
def test_tiny_gradients_require_wider_scale(peak):
    gradient = _rand(66, 37)
    gradient = (gradient / gradient.abs().max()) * peak
    half = _restore(gradient, "fp16")
    exponent = _restore(gradient, "e8m0")
    single = _restore(gradient, "fp32")
    assert torch.count_nonzero(half) == 0
    assert _relative_l2(half, gradient) == 1
    for restored in (exponent, single):
        assert torch.isfinite(restored).all()
        cosine = torch.nn.functional.cosine_similarity(restored.flatten().double(), gradient.flatten().double(), dim=0)
        assert cosine > 0.9998
    assert 0 < _relative_l2(single, gradient) < _relative_l2(exponent, gradient) < 0.02


@pytest.mark.parametrize("transpose_left", [False, True])
@pytest.mark.parametrize("transpose_right", [False, True])
def test_packed_product_applies_distinct_scale_products(transpose_left, transpose_right):
    left = _rand(37, 97)
    right = _rand(97, 65, seed=31)
    left[:, 32:64] *= 16
    left[32:] *= 0.125
    right[:32] *= 64
    right[64:] *= 0.03125
    left_packed = quantize_block_int8_2d(left.T if transpose_left else left, scale_format="e8m0")
    right_packed = quantize_block_int8_2d(right.T if transpose_right else right, scale_format="fp32")
    left_dense = dequantize_block_int8_2d(left_packed, dtype=torch.float64)
    right_dense = dequantize_block_int8_2d(right_packed, dtype=torch.float64)
    expected = (left_dense.T if transpose_left else left_dense) @ (right_dense.T if transpose_right else right_dense)
    actual = block_int8_matmul(left_packed, right_packed, transpose_left=transpose_left, transpose_right=transpose_right)
    torch.testing.assert_close(actual, expected.float(), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("scale_format", FORMATS)
def test_linear_forward_backward_noncontiguous_3d(mode, scale_format):
    activation = _rand(3, 53, 22).transpose(1, 2).requires_grad_()
    weight = _rand(37, 53, seed=18).requires_grad_()
    bias = _rand(37, seed=19).requires_grad_()
    grad = _rand(3, 37, 22, seed=20).transpose(1, 2)
    assert not activation.is_contiguous() and not grad.is_contiguous()
    output = jetfire_linear(activation, weight, bias, mode=mode, scale_format=scale_format)
    without_bias = jetfire_linear(activation, weight, mode=mode, scale_format=scale_format)
    torch.testing.assert_close(output - without_bias, bias.expand_as(output), rtol=0, atol=2e-6)
    assert output.shape == (3, 22, 37)
    restored_x = _restore(activation, scale_format)
    restored_w = _restore(weight, scale_format)
    torch.testing.assert_close(without_bias, linear(restored_x, restored_w), rtol=1e-5, atol=8e-6)
    actual_x, actual_w, actual_bias = torch.autograd.grad(output, (activation, weight, bias), grad)
    used_grad = _restore(grad, scale_format) if mode == MODES[1] else grad
    torch.testing.assert_close(actual_x, used_grad @ restored_w, rtol=1e-5, atol=8e-6)
    expected_w = used_grad.reshape(-1, 37).T @ restored_x.reshape(-1, 53)
    torch.testing.assert_close(actual_w, expected_w, rtol=1e-5, atol=8e-6)
    flat_grad = grad.reshape(-1, 37)
    torch.testing.assert_close(actual_bias, flat_grad.sum(0), rtol=0, atol=0)
    assert _relative_l2(actual_x, grad @ weight.detach()) < 0.025
    assert _relative_l2(actual_w, flat_grad.T @ activation.detach().reshape(-1, 53)) < 0.025


@pytest.mark.parametrize("mode", MODES)
def test_bf16_and_independent_backward_scale(mode):
    activation = _rand(42, 33).bfloat16().requires_grad_()
    weight = _rand(37, 33, seed=32).bfloat16().requires_grad_()
    bias = torch.zeros(37, dtype=torch.bfloat16, requires_grad=True)
    grad = (_rand(42, 37, seed=33) * 1e-9).bfloat16()
    half = jetfire_linear(activation, weight, bias, mode=mode, scale_format="fp32", backward_scale_format="fp16")
    extended = jetfire_linear(activation, weight, bias, mode=mode, scale_format="fp32", backward_scale_format="e8m0")
    assert torch.equal(half, extended) and half.dtype == torch.bfloat16
    half_grads = torch.autograd.grad(half, (activation, weight, bias), grad)
    extended_grads = torch.autograd.grad(extended, (activation, weight, bias), grad)
    torch.testing.assert_close(half_grads[-1], grad.float().sum(0).bfloat16(), rtol=0, atol=0)
    assert torch.equal(half_grads[-1], extended_grads[-1])
    if mode == MODES[1]:
        assert all(torch.count_nonzero(item) == 0 for item in half_grads[:2])
    else:
        assert all(torch.equal(first, second) for first, second in zip(half_grads, extended_grads, strict=True))
    assert all(item.dtype == torch.bfloat16 and torch.isfinite(item).all() for item in extended_grads)
    assert _relative_l2(extended_grads[0].float(), grad.float() @ weight.detach().float()) < 0.025
    assert _relative_l2(extended_grads[1].float(), grad.float().T @ activation.detach().float()) < 0.025


@pytest.mark.parametrize("scale_format", ["fp32", "e8m0"])
@pytest.mark.parametrize("upstream", [0.0, 0.25])
def test_dense_backward_handles_rounding_past_fp32_max(scale_format, upstream):
    largest = torch.finfo(torch.float32).max
    activation = torch.tensor([[largest, 0.0]], requires_grad=True)
    weight = torch.tensor([[0.0, largest]], requires_grad=True)
    output = jetfire_linear(activation, weight, scale_format=scale_format)
    assert output[0, 0] == 0
    grad = torch.full_like(output, upstream)
    grad_x, grad_weight = torch.autograd.grad(output, (activation, weight), grad)
    options = {"scale_format": scale_format}
    activation_hat = dequantize_block_int8_2d(quantize_block_int8_2d(activation, **options), dtype=torch.float64)
    weight_hat = dequantize_block_int8_2d(quantize_block_int8_2d(weight, **options), dtype=torch.float64)
    assert torch.isfinite(grad_x).all() and torch.isfinite(grad_weight).all()
    torch.testing.assert_close(grad_x, (grad.double() @ weight_hat).float(), rtol=0, atol=0)
    torch.testing.assert_close(grad_weight, (grad.double().T @ activation_hat).float(), rtol=0, atol=0)


@pytest.mark.parametrize("mode", MODES)
def test_float64_output_does_not_round_through_float32(mode):
    activation = torch.tensor([2.0**100], dtype=torch.float64, requires_grad=True)
    weight = torch.tensor([[2.0**40]], dtype=torch.float64, requires_grad=True)
    output = JetfireLinearFunction.apply(activation, weight, None, mode, "e8m0", None, 32)
    grad = torch.full_like(output, 2.0**40)
    grad_x, grad_weight = torch.autograd.grad(output, (activation, weight), grad)
    assert output.dtype == grad_x.dtype == grad_weight.dtype == torch.float64
    assert output.item() == grad_weight.item() == 2.0**140
    assert grad_x.item() == 2.0**80


@pytest.mark.parametrize("mode", MODES)
def test_frozen_base_lora_step_and_saved_tensors(mode):
    activation = _rand(64, 96).requires_grad_()
    base = torch.nn.Parameter(_rand(64, 96, seed=26), requires_grad=False)
    lora_down = torch.nn.Parameter(_rand(4, 96, seed=27) * 0.01)
    lora_up = torch.nn.Parameter(torch.zeros(64, 4))
    original_base = base.view(torch.uint8).clone()
    optimizer = torch.optim.SGD((lora_down, lora_up), lr=0.1)
    saved = []

    def record(tensor):
        saved.append((tensor.dtype, tensor.untyped_storage().nbytes()))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        result = jetfire_linear(activation, base, mode=mode, scale_format="e8m0")
    weight_ledger = estimate_block_int8_bytes(tuple(base.shape), scale_format="e8m0")
    assert saved == [(torch.int8, weight_ledger.code_bytes), (torch.uint8, weight_ledger.scale_bytes)]
    combined = result + linear(linear(activation, lora_down), lora_up)
    grad = _rand(*combined.shape, seed=28)
    combined.backward(grad)
    assert base.grad is None and activation.grad is not None and lora_up.grad.norm() > 0
    assert _relative_l2(activation.grad, grad @ base) < 0.025
    optimizer.step()
    assert torch.equal(base.view(torch.uint8), original_base)
    assert torch.count_nonzero(lora_up) > 0


@pytest.mark.parametrize("mode", MODES)
def test_actual_saved_activation_storage_is_smaller_than_bf16(mode):
    activation = _rand(2, 32, 128).bfloat16().requires_grad_()
    weight = _rand(96, 128, seed=29).bfloat16().requires_grad_()
    saved = []

    def record(tensor):
        saved.append((tensor.dtype, tensor.untyped_storage().nbytes()))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        output = jetfire_linear(activation, weight, mode=mode, scale_format="fp32")
    activation_ledger = estimate_block_int8_bytes(tuple(activation.shape))
    weight_ledger = estimate_block_int8_bytes(tuple(weight.shape))
    assert output.requires_grad
    assert saved == [
        (torch.int8, activation_ledger.code_bytes), (torch.float32, activation_ledger.scale_bytes),
        (torch.int8, weight_ledger.code_bytes), (torch.float32, weight_ledger.scale_bytes),
    ]
    assert activation_ledger.packed_bytes < 0.51 * activation_ledger.bf16_bytes


@pytest.mark.parametrize("mode", MODES)
def test_empty_inner_dimension_and_bias_only_gradient(mode):
    activation = torch.empty(2, 3, 0, requires_grad=True)
    weight = torch.empty(5, 0, requires_grad=True)
    bias = _rand(5).requires_grad_()
    output = jetfire_linear(activation, weight, bias, mode=mode, block_size=4)
    assert torch.equal(output, bias.expand(2, 3, 5))
    output.sum().backward()
    assert activation.grad.shape == activation.shape and weight.grad.shape == weight.shape
    torch.testing.assert_close(bias.grad, torch.full_like(bias, 6))
    bias.grad = None
    output = jetfire_linear(activation.detach(), weight.detach(), bias, mode=mode)
    assert not output.grad_fn.saved_tensors or all(item is None for item in output.grad_fn.saved_tensors)
    output.sum().backward()
    torch.testing.assert_close(bias.grad, torch.full_like(bias, 6))


def test_invalid_parameters():
    tensor = torch.ones(2, 3)
    with pytest.raises(ValueError, match="block_size"):
        quantize_block_int8_2d(tensor, block_size=0)
    with pytest.raises(ValueError, match="scale_format"):
        quantize_block_int8_2d(tensor, scale_format="unknown")
    with pytest.raises(ValueError, match="finite"):
        quantize_block_int8_2d(tensor * torch.inf)
    with pytest.raises(ValueError, match="FP16"):
        quantize_block_int8_2d(tensor * 1e9, scale_format="fp16")
    with pytest.raises(ValueError, match="inner dimensions"):
        block_int8_matmul(quantize_block_int8_2d(tensor), quantize_block_int8_2d(tensor))
    with pytest.raises(ValueError, match="mode"):
        jetfire_linear(tensor, tensor, mode="unknown")
    with pytest.raises(ValueError, match="bias"):
        jetfire_linear(tensor, tensor, torch.zeros(3))


def test_cli_markdown_and_json(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    output = tmp_path / "report.json"
    completed = subprocess.run(
        [sys.executable, str(repo / "scripts/quantization/compare_jetfire_scales.py"), "--output-json", str(output)],
        cwd=tmp_path, capture_output=True, text=True, timeout=30, check=True,
    )
    assert "## CPU block reconstruction" in completed.stdout
    assert "## CPU linear autograd" in completed.stdout
    assert "| outlier_100x |" in completed.stdout
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["device"] == "cpu" and report["block_size"] == 32
    assert report["activation_shape"] == [93, 125] and report["weight_shape"] == [61, 125]
    reconstruction = {(row["case"], row["scale_format"]): row for row in report["reconstruction"]}
    autograd = {(row["case"], row["mode"], row["scale_format"]): row for row in report["autograd"]}
    assert len(reconstruction) == 15 and len(autograd) == 24
    for scale_format in FORMATS:
        assert reconstruction["outlier_100x", scale_format]["max_unaffected_block_delta"] == 0
    for case in ("dy_1e-09", "dy_1e-08", "dy_1e-07"):
        half = reconstruction[case, "fp16"]
        assert half["rel_l2"] == 1 and half["cosine"] is None
        assert half["zero_scale_blocks"] == half["total_blocks"]
        assert reconstruction[case, "fp32"]["rel_l2"] < reconstruction[case, "e8m0"]["rel_l2"] < 0.02
        bidirectional = autograd[case, MODES[1], "fp16"]
        assert bidirectional["dx"]["rel_l2"] == bidirectional["dw"]["rel_l2"] == 1
        assert autograd[case, MODES[0], "fp16"]["dx"]["rel_l2"] < 0.025
    for row in autograd.values():
        estimate = estimate_block_int8_bytes(tuple(report["activation_shape"]), scale_format=row["scale_format"])
        assert row["saved_activation_bytes"] == estimate.packed_bytes < 0.54 * row["bf16_activation_bytes"]
        weight_estimate = estimate_block_int8_bytes(tuple(report["weight_shape"]), scale_format=row["scale_format"])
        assert row["saved_weight_bytes"] == weight_estimate.packed_bytes
