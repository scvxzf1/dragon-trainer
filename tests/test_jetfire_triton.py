import os
import subprocess
import sys

import pytest
import torch

from library.quantization import (
    JetfireTritonLinear,
    PackedBlockInt8Matrix,
    block_int8_matmul,
    decode_e8m0_scales_u8,
    dequantize_block_int8_2d,
    jetfire_linear,
    jetfire_triton_linear,
    pack_reference_to_triton,
    quantize_block_int8_2d,
    triton_block_int8_matmul,
    triton_quantize_block_int8_2d,
    unpack_triton_to_reference,
)
from library.quantization.jetfire_block_int8 import _decode_scales, _encode_scales


requires_cuda = pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available(),
    reason="CUDA required",
)


def test_quantization_package_import_is_lightweight():
    check = """
import sys
import library.quantization
assert 'torch' not in sys.modules
assert 'triton' not in sys.modules
assert 'library.quantization.jetfire_triton' not in sys.modules
from library.quantization import PackedBlockInt8Matrix
assert 'triton' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", check], check=True)


@pytest.mark.parametrize("scale_format", ["e8m0", "fp32"])
@pytest.mark.parametrize("shape", [(3, 13, 65), (32, 32), (65,), (0, 65), (3, 0)])
def test_pack_roundtrip_preserves_codes_scales_shape_and_padding(scale_format, shape):
    tensor = torch.randn(shape)
    reference = quantize_block_int8_2d(tensor, scale_format=scale_format)
    packed = pack_reference_to_triton(reference)
    restored = unpack_triton_to_reference(packed)
    rows, cols = tensor.numel() // shape[-1] if shape[-1] else shape[0], shape[-1]
    assert packed.shape == restored.shape == shape
    assert packed.codes.is_contiguous() and packed.scales.is_contiguous()
    assert torch.equal(reference.codes, restored.codes)
    assert torch.equal(reference.scales, restored.scales)
    assert torch.count_nonzero(packed.codes[rows:]) == 0
    assert torch.count_nonzero(packed.codes[:, cols:]) == 0


def _e8m0_boundaries():
    min_subnormal = 2.0 ** -149
    zero, small, round_to_zero, positive_raw = 0.0, min_subnormal, 63 * min_subnormal, 64 * min_subnormal
    exponents = (-126, -125, -40, -1, 0, 5, 32, 120, 121)
    exact = [127.0 * 2.0 ** exponent for exponent in exponents]
    bumped = [value * 1.01 for value in exact[:-1]]
    just_above = torch.nextafter(torch.tensor(127.0), torch.tensor(torch.inf)).item()
    absmax = torch.tensor([zero, small, round_to_zero, positive_raw, *exact, *bumped,
                           just_above, torch.finfo(torch.float32).max])
    codes = torch.tensor([0, 127, 127, 1, *(exponent + 127 for exponent in exponents),
                          *(exponent + 128 for exponent in exponents[:-1]), 128, 249], dtype=torch.uint8)
    return absmax, codes


def test_e8m0_boundary_table_and_all_decoded_bytes():
    absmax, expected = _e8m0_boundaries()
    encoded = _encode_scales(absmax, torch.uint8)
    assert torch.equal(encoded, expected)
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    decoded = decode_e8m0_scales_u8(codes)
    reference = _decode_scales(codes)
    assert torch.equal(decoded.view(torch.int32), reference.view(torch.int32))
    assert decoded[0] == 0
    assert decoded[254] == 2.0 ** 127
    assert decoded[255].isnan()


def test_pack_and_cpu_api_contracts():
    reference = quantize_block_int8_2d(torch.zeros(33, 31), scale_format="e8m0")
    packed = pack_reference_to_triton(reference)
    with pytest.raises(ValueError, match="block size"):
        PackedBlockInt8Matrix(packed.shape, packed.codes, packed.scales, "e8m0", 16)
    with pytest.raises(ValueError, match="int8 codes"):
        PackedBlockInt8Matrix(packed.shape, packed.codes.float(), packed.scales, "e8m0")
    with pytest.raises(ValueError, match="int8 codes"):
        PackedBlockInt8Matrix((31, 33), packed.codes.T, packed.scales.T.contiguous(), "e8m0")
    with pytest.raises(ValueError, match="scales"):
        PackedBlockInt8Matrix(packed.shape, packed.codes, packed.scales.float(), "e8m0")
    with pytest.raises(ValueError, match="uint8"):
        decode_e8m0_scales_u8(packed.codes)
    with pytest.raises(ValueError, match="scale_format"):
        triton_quantize_block_int8_2d(torch.zeros(1, 2), scale_format="fp16")
    with pytest.raises(ValueError, match="dense BF16"):
        triton_quantize_block_int8_2d(torch.ones(1, dtype=torch.int8))
    with pytest.raises(ValueError, match="requires CUDA"):
        triton_quantize_block_int8_2d(torch.ones(1, 2).T)
    with pytest.raises(ValueError, match="inner dimensions"):
        triton_block_int8_matmul(packed, packed)
    with pytest.raises(ValueError, match="Output dtype"):
        triton_block_int8_matmul(packed, packed, transpose_right=True, dtype=torch.float64)
    with pytest.raises(ValueError, match="bias must"):
        triton_block_int8_matmul(packed, packed, transpose_right=True, bias=torch.zeros(1))
    with pytest.raises(ValueError, match="requires CUDA"):
        triton_block_int8_matmul(packed, packed, transpose_right=True)
    with pytest.raises(ValueError, match="same device"):
        jetfire_triton_linear(torch.zeros(1, 31), torch.zeros(33, 31, device="meta"))
    with pytest.raises(ValueError, match="requires a frozen"):
        jetfire_triton_linear(torch.zeros(1, 31), torch.zeros(33, 31, requires_grad=True),
                              prequantized_weight=packed)


def test_frozen_wrapper_preserves_scale_bits_on_dtype_conversion():
    weight = torch.randn(35, 63)
    packed = pack_reference_to_triton(quantize_block_int8_2d(weight, scale_format="fp32"))
    layer = JetfireTritonLinear(packed, torch.zeros(35), weight_bf16_for_backward=weight.bfloat16())
    layer.to(dtype=torch.float16)
    assert layer.in_features == 63 and layer.out_features == 35
    assert list(layer.parameters()) == []
    assert layer.bias.dtype == torch.float16
    assert torch.equal(layer.packed_weight.scales.view(torch.int32), packed.scales.view(torch.int32))
    assert torch.equal(layer.packed_weight.codes, packed.codes)


def test_probe_cli(tmp_path):
    from scripts.quantization.bench_jetfire_triton_m21 import DEFAULT_SOURCE, OP_SHAPES, parse_args

    args = parse_args(["--run-dir", str(tmp_path)])
    assert args.benchmarks == "all" and args.source == DEFAULT_SOURCE
    assert DEFAULT_SOURCE.name == "krea2_raw_bf16.safetensors"
    assert (4200, 6144, 16384) in OP_SHAPES
    for benchmark in ("op", "edge", "krea2"):
        args = parse_args(["--benchmarks", benchmark, "--run-dir", str(tmp_path), "--iters", "3"])
        assert args.run_dir == tmp_path and args.benchmarks == benchmark and args.iters == 3
    for wrong_args in (["--device", "cpu"], ["--benchmarks", "other"], ["--iters", "0"],
                       ["--max-latent-side", "15"]):
        with pytest.raises(SystemExit, match="2"):
            parse_args(["--run-dir", str(tmp_path), *wrong_args])


def test_probe_loads_real_cache_schema(tmp_path):
    import numpy as np
    from safetensors.torch import save_file
    from scripts.quantization.bench_jetfire_triton_m21 import _cached_krea_inputs, parse_args

    np.savez(tmp_path / "example_0096x0080_anima.npz", latents_10x12=np.ones((16, 10, 12), np.float32))
    save_file({
        "hiddens": torch.zeros((3, 12, 2560), dtype=torch.bfloat16), "mask": torch.ones(3, dtype=torch.bool),
    }, str(tmp_path / "example_krea2_te.safetensors"))
    args = parse_args(["--run-dir", str(tmp_path), "--dataset", str(tmp_path), "--max-latent-side", "8"])
    (x, (hidden, mask), target), sources = _cached_krea_inputs(args, torch.Generator().manual_seed(3))
    assert x.shape == target.shape == (1, 16, 1, 8, 8)
    assert hidden.shape == (1, 3, 12, 2560) and mask.shape == (1, 3)
    assert sources["input_shape"] == list(x.shape)


@requires_cuda
@pytest.mark.parametrize("scale_format", ["e8m0", "fp32"])
@pytest.mark.parametrize("shape", [(341, 1024), (128, 96), (37, 65)])
def test_cuda_quantization_matches_reference(scale_format, shape):
    tensor = torch.randn(shape[::-1], generator=torch.Generator().manual_seed(15)).T
    tensor[:32, :32] = 0
    reference = quantize_block_int8_2d(tensor, scale_format=scale_format)
    triton = triton_quantize_block_int8_2d(tensor.cuda(), scale_format=scale_format)
    unpacked = unpack_triton_to_reference(triton)
    torch.testing.assert_close(unpacked.scales.cpu(), reference.scales, atol=0, rtol=0)
    difference = (unpacked.codes.cpu().short() - reference.codes.short()).abs()
    assert difference.max() <= (0 if scale_format == "e8m0" else 1)
    assert difference.count_nonzero() <= difference.numel() // 1000
    assert triton.codes[shape[0]:].count_nonzero() == 0
    assert triton.codes[:, shape[1]:].count_nonzero() == 0


@requires_cuda
@pytest.mark.parametrize("scale_format", ["e8m0", "fp32"])
def test_cuda_quantization_scale_edge_bits(scale_format):
    peaks, expected = _e8m0_boundaries()
    tensor = torch.zeros(peaks.numel() * 32, 1)
    tensor[::32, 0] = peaks
    packed = triton_quantize_block_int8_2d(tensor.cuda(), scale_format=scale_format)
    reference = quantize_block_int8_2d(tensor, scale_format=scale_format)
    if scale_format == "e8m0":
        torch.testing.assert_close(packed.scales.cpu().flatten(), expected, atol=0, rtol=0)
    else:
        assert torch.equal(packed.scales.cpu().view(torch.int32), reference.scales.view(torch.int32))
    assert torch.equal(unpack_triton_to_reference(packed).codes.cpu(), reference.codes)


@requires_cuda
@pytest.mark.parametrize("left_format,right_format", [("e8m0", "e8m0"), ("fp32", "fp32"), ("fp32", "e8m0")])
@pytest.mark.parametrize("transpose_left,transpose_right", [(False, False), (False, True), (True, True)])
def test_cuda_gemm_layout_and_bias(left_format, right_format, transpose_left, transpose_right):
    rng = torch.Generator().manual_seed(31)
    left = torch.randn(97, 33, generator=rng)
    right = torch.randn(33, 65, generator=rng)
    left[:32, :32] = 0
    left[32:64] *= 2
    left[64:96] *= 0.25
    right[:, 32:64] *= 0.125
    right[:, 64:] *= 4
    bias = torch.randn(130, generator=rng)[::2]
    ref_left = quantize_block_int8_2d(left.T if transpose_left else left.reshape(1, 97, 33), scale_format=left_format)
    ref_right = quantize_block_int8_2d(right.T if transpose_right else right, scale_format=right_format)
    reference = block_int8_matmul(
        ref_left, ref_right, transpose_left=transpose_left, transpose_right=transpose_right,
    ) + bias
    packed = [pack_reference_to_triton(ref) for ref in (ref_left, ref_right)]
    actual = triton_block_int8_matmul(
        *(PackedBlockInt8Matrix(p.shape, p.codes.cuda(), p.scales.cuda(), p.scale_format) for p in packed),
        transpose_left=transpose_left, transpose_right=transpose_right,
        bias=bias.contiguous().cuda().repeat_interleave(2)[::2], dtype=torch.float32,
    )
    torch.testing.assert_close(actual.cpu(), reference, atol=2e-5, rtol=2e-5)


@requires_cuda
def test_cuda_gemm_preserves_subnormal_product_and_e8m0_nan():
    for code_a, code_b, value, expected in (
        (51, 51, 1, 2.0 ** -147), (197, 197, 0, 0.0), (255, 127, 1, torch.nan),
    ):
        codes = torch.full((32, 32), value, dtype=torch.int8, device="cuda")
        left = PackedBlockInt8Matrix((32, 32), codes, torch.full((1, 1), code_a, dtype=torch.uint8, device="cuda"), "e8m0")
        right = PackedBlockInt8Matrix((32, 32), codes, torch.full((1, 1), code_b, dtype=torch.uint8, device="cuda"), "e8m0")
        result = triton_block_int8_matmul(left, right)
        torch.testing.assert_close(result, torch.full_like(result, expected), atol=0, rtol=0, equal_nan=True)


@requires_cuda
def test_cuda_dense_backward_preserves_tiny_dy_and_bias():
    rng = torch.Generator().manual_seed(12)
    x = torch.randn(2, 17, 65, generator=rng, dtype=torch.bfloat16).cuda().requires_grad_()
    w = torch.randn(63, 65, generator=rng, dtype=torch.bfloat16).cuda().requires_grad_()
    bias = torch.randn(63, generator=rng, dtype=torch.bfloat16).cuda().requires_grad_()
    dy = torch.full((2, 17, 63), 1e-9, dtype=torch.bfloat16, device="cuda")
    actual = jetfire_triton_linear(x, w, bias)
    dx, dw, db = torch.autograd.grad(actual, (x, w, bias), dy)
    torch.testing.assert_close(dx, dy @ w)
    torch.testing.assert_close(dw, dy.flatten(0, 1).T @ x.flatten(0, 1))
    torch.testing.assert_close(db, dy.flatten(0, 1).sum(0, dtype=torch.float32).bfloat16())
    assert dx.count_nonzero() and dw.count_nonzero()
    packed = triton_quantize_block_int8_2d(w.detach())
    decoded = dequantize_block_int8_2d(unpack_triton_to_reference(packed), dtype=torch.bfloat16)
    for cached_weight in (None, decoded.half()):
        actual = jetfire_triton_linear(x, None, prequantized_weight=packed,
                                      weight_bf16_for_backward=cached_weight)
        (dx,) = torch.autograd.grad(actual, (x,), dy)
        torch.testing.assert_close(dx, dy @ decoded)
        assert dx.count_nonzero()


@requires_cuda
def test_cuda_lora_five_steps_preserve_frozen_payload():
    from networks.lora_modules.lora import LoRAModule

    rng = torch.Generator().manual_seed(11)
    weight = torch.randn(65, 67, generator=rng, dtype=torch.bfloat16) / 8
    x = torch.randn(39, 67, generator=rng, dtype=torch.bfloat16)
    target = torch.randn(39, 65, generator=rng)
    base = JetfireTritonLinear(weight.cuda())
    frozen = {name: buffer.clone() for name, buffer in base.named_buffers()}
    x, target = x.cuda(), target.cuda()

    dense = torch.nn.Linear(67, 65, bias=False)
    dense.weight = torch.nn.Parameter(weight, requires_grad=False)
    dense = dense.cuda()
    ref = LoRAModule("ref", dense, lora_dim=16, alpha=16)
    candidate = LoRAModule("m21", base, lora_dim=16, alpha=16)
    ref.apply_to()
    candidate.apply_to()
    candidate.load_state_dict(ref.state_dict())
    ref = ref.cuda()
    candidate = candidate.cuda()
    initial_up = candidate.lora_up.weight.detach().clone()
    optimizers = [torch.optim.SGD(adapter.parameters(), lr=0.05) for adapter in (ref, candidate)]
    losses, gradient_cos = [], []
    for _ in range(5):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        expected, actual = dense(x), base(x)
        ref_loss = torch.nn.functional.mse_loss(expected.float(), target)
        loss = torch.nn.functional.mse_loss(actual.float(), target)
        ref_loss.backward()
        loss.backward()
        gradient_cos.append(torch.nn.functional.cosine_similarity(
            ref.lora_up.weight.grad.flatten(), candidate.lora_up.weight.grad.flatten(), dim=0,
        ))
        losses.append(loss.detach())
        for optimizer in optimizers:
            optimizer.step()
    assert torch.stack(gradient_cos).min() > 0.99
    assert torch.isfinite(torch.stack(losses)).all() and losses[-1] < losses[0]
    assert not torch.equal(candidate.lora_up.weight, initial_up)
    assert list(base.parameters()) == []
    for name, buffer in base.named_buffers():
        assert buffer.grad is None and torch.equal(buffer.view(torch.uint8), frozen[name].view(torch.uint8))
    reference_result = jetfire_linear(x.cpu(), weight, scale_format="e8m0").cuda()
    torch.testing.assert_close(candidate.org_forward(x).float(), reference_result.float(), atol=0.04, rtol=0.01)
