"""Bit contracts for E8M0, FP8 reference products and MX scale tiling."""

import pytest
import torch

from library.quantization import fp8_reference as ref


def test_e8m0_native_cast_and_all_decoded_values():
    codes = torch.arange(256, dtype=torch.uint8)
    decoded = ref.decode_e8m0(codes)
    torch.testing.assert_close(decoded, codes.view(torch.float8_e8m0fnu).float(), rtol=0, atol=0, equal_nan=True)
    assert decoded[0] == 2.0**-127 and decoded[127] == 1 and torch.isnan(decoded[255])
    assert torch.equal(ref.encode_e8m0(decoded), codes)
    values = torch.tensor([0.0, 1.49, 1.5, 1.51, -2.0, 2.0**127, float("inf"), float("nan")])
    assert torch.equal(ref.encode_e8m0(values), values.to(torch.float8_e8m0fnu).view(torch.uint8))


def test_ceil_scale_at_exact_thresholds_and_extremes():
    thresholds = 448 * torch.exp2(torch.arange(-127, 120, dtype=torch.float32))
    higher = torch.nextafter(thresholds, torch.full_like(thresholds, torch.inf))
    assert torch.equal(ref.e8m0_scale_for_absmax(thresholds), torch.arange(247, dtype=torch.uint8))
    assert torch.equal(ref.e8m0_scale_for_absmax(higher), torch.arange(1, 248, dtype=torch.uint8))
    values = torch.tensor([0, 2.0**-149, 2.0**-127, 448.0, torch.finfo(torch.float32).max])
    assert ref.e8m0_scale_for_absmax(values).tolist() == [127, 0, 0, 127, 247]


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_tensor_and_row_scales(dtype):
    values = torch.tensor([[0, 0, 0], [1e-29, -1e-29, 0], [4, 0, -2]], dtype=torch.float32)
    codes, scales, width = ref.quantize_rowwise_fp8(values, dtype=dtype)
    assert codes.shape == (3, 16) and codes.dtype == dtype and width == 3
    assert scales.shape == (3, 1) and scales.dtype == torch.float32
    assert not codes.view(torch.uint8)[:, width:].any() and scales[0] == 1
    torch.testing.assert_close(codes.float()[:, :width] * scales, values, rtol=2e-6, atol=0)
    codes, scale = ref.quantize_tensorwise_fp8(values, dtype=dtype)
    assert scale.numel() == 1 and codes.float().abs().max() == torch.finfo(dtype).max


def test_mx_zero_blocks_and_padding():
    values = torch.full((33, 129), -0.0)
    values[0, 0] = 2.0**-127
    codes, scales, width = ref.quantize_mxfp8_1x32(values)
    assert width == 129 and codes.shape == (33, 256) and scales.shape == (33, 8)
    assert scales[0, 0] == 0 and codes.float()[0, 0] == 1
    assert (scales[1:] == 127).all() and not codes.view(torch.uint8)[1:].any()
    packed, grid, logical, rows, width = ref.quantize_mxfp8_2d_32x32(values)
    assert (rows, width) == values.shape and packed.shape == (128, 256)
    assert grid.shape == (4, 8) and logical.shape == (128, 8)
    assert (grid[1:] == 127).all() and (grid[:, 1:] == 127).all()
    assert not packed.view(torch.uint8)[rows:].any() and not packed.view(torch.uint8)[:, width:].any()


@pytest.mark.parametrize("outer,inner", [(4200, 4032 // 32), (133, 9), (128, 4), (1, 1)])
def test_swizzle_physical_address_and_padding(outer, inner):
    logical = torch.randint(256, (inner, outer), dtype=torch.uint8).T
    physical = ref.swizzle_mxfp8_scales_32_4_4(logical)
    height, width = (outer + 127) // 128 * 128, (inner + 3) // 4 * 4
    assert physical.shape == (height * width,) and physical.is_contiguous() and physical.data_ptr() % 16 == 0
    if outer == 4200:
        assert physical.numel() == 4224 * 128
    rows, cols = torch.arange(outer)[:, None], torch.arange(inner)[None, :]
    tile = rows // 128 * (width // 4) + cols // 4
    offsets = tile * 512 + (rows % 32) * 16 + (rows % 128 // 32) * 4 + cols % 4
    expected = torch.full_like(physical, 127)
    expected[offsets] = logical
    assert torch.equal(expected, physical)
    restored = ref.unswizzle_mxfp8_scales_32_4_4(physical, outer, inner)
    assert restored.is_contiguous() and torch.equal(restored, logical)


def test_shared_mx_transpose_is_exact():
    weight = torch.randn(143, 321)
    weight[0, 0] = 1e6
    codes, grid, scales, *_ = ref.quantize_mxfp8_2d_32x32(weight)
    transposed, other, reverse, *_ = ref.quantize_mxfp8_2d_32x32(weight.T)
    assert torch.equal(codes.view(torch.uint8).T, transposed.view(torch.uint8))
    assert torch.equal(other, grid.T) and torch.equal(reverse, ref.backward_scales(grid))
    forward = codes.float() * ref.decode_e8m0(scales).repeat_interleave(32, dim=1)
    backward = transposed.float() * ref.decode_e8m0(reverse).repeat_interleave(32, dim=1)
    assert torch.equal(forward.T, backward)
    errors = ref.mxfp8_weight_errors(weight)
    assert len(errors) == 3 and all(0 <= error < 1 for error in errors.values())


def test_rowwise_backward_premultiplies_before_quantization():
    inputs, weight, gradients = torch.randn(2, 5, 21), torch.randn(35, 21), torch.randn(2, 5, 35)
    original = gradients.clone()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output, dx = ref.reference_fp8_forward_backward(inputs, weight, gradients, recipe="rowwise")
    assert output.dtype == dx.dtype == torch.float32
    weight_codes, weight_scales, width = ref.quantize_rowwise_fp8(weight)
    dy_codes, dy_scales, rows = ref.quantize_rowwise_fp8(gradients * weight_scales.flatten())
    expected = (dy_codes[:, :rows].float() * dy_scales) @ weight_codes[:, :width].float()
    assert torch.equal(dx, expected.reshape_as(inputs)) and torch.equal(original, gradients)


@pytest.mark.parametrize("recipe", ["tensorwise", "rowwise", "mxfp8_2d", "mxfp8_1x32"])
def test_reference_shapes_and_finite_gradients(recipe):
    inputs, weight, dy = torch.randn(7, 65), torch.randn(33, 65), torch.randn(7, 33) * 1e-16
    output, dx = ref.reference_fp8_forward_backward(inputs, weight, dy, recipe=recipe)
    assert output.shape == dy.shape and dx.shape == inputs.shape
    assert torch.isfinite(output).all() and torch.isfinite(dx).all() and dx.abs().max() > 0
