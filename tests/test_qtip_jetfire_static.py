from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

import library.quantization.qtip_jetfire as qtip_jetfire
from library.quantization.jetfire_block_int8 import dequantize_block_int8_2d
from library.quantization.jetfire_triton import (
    _linear_product,
    _linear_quantize,
    unpack_triton_to_reference,
)
from library.quantization.qtip_jetfire import (
    QtipJetfireLinear,
    dequantize_qtip_to_block_int8,
    estimate_qtip_jetfire_transient_bytes,
    qtip_jetfire_linear,
    rotate_and_quantize_activation,
)
from library.quantization.qtip_triton import QtipTritonLinear, _apply_hadamard64
from library.quantization.qtip_trellis import (
    QtipConfig,
    QtipTrellisTensor,
    decode_qtip_states,
    dequantize_qtip_trellis,
    quantize_qtip_trellis,
)
from library.quantization._qtip_bitshift import states_from_packed


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _rand(*shape: int, seed: int = 17, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def _qweight(bits: int, shape: tuple[int, int] = (37, 70), *, seed: int = 11) -> QtipTrellisTensor:
    config = QtipConfig(bits=bits, L=8, seq_len=7, seed=5)
    return quantize_qtip_trellis(_rand(*shape, seed=seed), config)


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    denominator = expected.double().norm().clamp_min(torch.finfo(torch.float64).tiny)
    return ((actual.double() - expected.double()).norm() / denominator).item()


def _cosine(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return F.cosine_similarity(actual.double().reshape(1, -1), expected.double().reshape(1, -1)).item()


def _rotated_qtip_reference(qweight: QtipTrellisTensor) -> torch.Tensor:
    rows, columns = qweight.shape
    padded = ((columns + 63) // 64) * 64
    states = states_from_packed(
        qweight.packed_codes, qweight.config.K, qweight.config.L, qweight.config.seq_len, 0, rows * padded,
    )
    values = decode_qtip_states(states, qweight.config).reshape(rows, padded // 64, 64)
    return (values * qweight.scales.reshape(rows, padded // 64, 1)).reshape(rows, padded)


@pytest.mark.parametrize("bits", (2, 3, 4))
@pytest.mark.parametrize("scale_format", ("e8m0", "fp32"))
def test_dequantize_rotated_domain_and_linear_forward_backward(bits, scale_format):
    qweight = _qweight(bits)
    packed_weight = dequantize_qtip_to_block_int8(qweight, scale_format=scale_format)
    rotated_reference = _rotated_qtip_reference(qweight)
    restored_rotated = dequantize_block_int8_2d(unpack_triton_to_reference(packed_weight))
    torch.testing.assert_close(restored_rotated, rotated_reference, rtol=0.02, atol=0.03)
    assert packed_weight.shape == (37, 128)
    assert packed_weight.codes.shape == (64, 128)
    assert packed_weight.scales.shape == (2, 4)

    x = _rand(2, 5, 70, seed=23).requires_grad_()
    bias = _rand(37, seed=29).requires_grad_()
    actual = qtip_jetfire_linear(
        x, qweight, bias, scale_format=scale_format, backward_scale_format=scale_format,
    )
    rotated_x = rotate_and_quantize_activation(
        x.detach().reshape(-1, 70), qweight.config, 128, scale_format=scale_format,
    )
    expected = _linear_product(
        rotated_x, packed_weight, transpose_right=True, bias=bias, dtype=x.dtype,
    ).reshape_as(actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    upstream = _rand(*actual.shape, seed=31)
    dx, db = torch.autograd.grad(actual, (x, bias), upstream)
    packed_dy = _linear_quantize(upstream.reshape(-1, 37), scale_format=scale_format)
    expected_dx_rot = _linear_product(packed_dy, packed_weight, dtype=x.dtype)
    expected_dx = _apply_hadamard64(expected_dx_rot, qweight.config, 70, x.dtype, inverse=True)
    torch.testing.assert_close(dx, expected_dx.reshape_as(x), rtol=0, atol=0)
    torch.testing.assert_close(db, upstream.reshape(-1, 37).sum(0), rtol=0, atol=0)


@pytest.mark.parametrize("shape", ((37, 70), (1, 64), (33, 128)))
def test_shape_edges_bias_modes_and_empty_batch(shape):
    qweight = _qweight(3, shape)
    for bias in (None, _rand(shape[0], seed=41).requires_grad_()):
        x = _rand(2, 5, shape[1], seed=43).requires_grad_()
        output = qtip_jetfire_linear(x, qweight, bias, scale_format="fp32")
        assert output.shape == (2, 5, shape[0])
        assert output.isfinite().all()
        if bias is not None:
            output.sum().backward()
            torch.testing.assert_close(bias.grad, torch.full_like(bias, 10))

    empty = torch.empty(0, shape[1], requires_grad=True)
    empty_bias = _rand(shape[0], seed=47).requires_grad_()
    empty_output = qtip_jetfire_linear(empty, qweight, empty_bias)
    assert empty_output.shape == (0, shape[0]) and empty_output.numel() == 0
    empty_output.sum().backward()
    assert empty.grad is not None and empty.grad.shape == empty.shape
    torch.testing.assert_close(empty_bias.grad, torch.zeros_like(empty_bias))


def test_three_dimensional_input_matches_flattened_reference():
    qweight = _qweight(4)
    x = _rand(2, 5, 70, seed=53).requires_grad_()
    output = qtip_jetfire_linear(x, qweight, scale_format="e8m0")
    dense = dequantize_qtip_trellis(qweight)
    reference = F.linear(x, dense.to(x.dtype))
    assert output.shape == reference.shape
    assert _rel_l2(output, reference) < 0.04
    assert _cosine(output, reference) > 0.999


def test_k128_requires_aligned_padded_width_and_supports_aligned_shape():
    aligned = _qweight(3, (33, 128))
    packed = dequantize_qtip_to_block_int8(aligned, scale_format="e8m0_k128")
    assert packed.scale_format == "e8m0_k128"
    assert packed.scales.shape == (2, 4)
    x = _rand(4, 128, seed=59).requires_grad_()
    output = qtip_jetfire_linear(x, aligned, scale_format="e8m0_k128")
    assert output.shape == (4, 33)
    output.square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()
    unaligned = _qweight(3, (37, 64))
    packed_unaligned = dequantize_qtip_to_block_int8(unaligned, scale_format="e8m0_k128")
    assert packed_unaligned.shape == (37, 128)
    assert packed_unaligned.scales.shape == (2, 4)
    x_u = _rand(2, 64, seed=60).requires_grad_()
    out_u = qtip_jetfire_linear(x_u, unaligned, scale_format="e8m0_k128")
    assert out_u.shape == (2, 37)
    out_u.square().mean().backward()
    assert x_u.grad is not None and x_u.grad.isfinite().all()


def test_saved_tensors_are_only_qtip_payload_and_activation_is_not_saved():
    qweight = _qweight(4)
    x = _rand(3, 70, seed=61).requires_grad_()
    output = qtip_jetfire_linear(x, qweight)
    saved = output.grad_fn.saved_tensors
    assert [tensor.data_ptr() for tensor in saved] == [
        qweight.packed_codes.data_ptr(), qweight.scales.data_ptr(),
    ]
    assert [tensor.dtype for tensor in saved] == [torch.uint8, torch.float32]
    assert sum(tensor.untyped_storage().nbytes() for tensor in saved) == (
        qweight.packed_codes.untyped_storage().nbytes() + qweight.scales.untyped_storage().nbytes()
    )
    assert all(tensor.dtype not in (torch.bfloat16, torch.int8) for tensor in saved)

    bias = _rand(37, seed=67).requires_grad_()
    no_x_grad = qtip_jetfire_linear(_rand(2, 70, seed=71), qweight, bias)
    assert no_x_grad.grad_fn is not None
    assert not no_x_grad.grad_fn.saved_tensors


@pytest.mark.parametrize("provider_mode", (False, True))
@pytest.mark.parametrize("x_requires_grad", (False, True))
@pytest.mark.parametrize("with_bias", (False, True))
@pytest.mark.parametrize("bias_requires_grad", (False, True))
def test_saved_tensor_matrix_and_bias_vjp_without_expanded_weight(
    provider_mode, x_requires_grad, with_bias, bias_requires_grad,
):
    qweight = _qweight(2)
    provider = (lambda: qweight) if provider_mode else qweight
    x = _rand(2, 70, seed=68).requires_grad_(x_requires_grad)
    bias = _rand(37, seed=69).requires_grad_(bias_requires_grad) if with_bias else None
    output = qtip_jetfire_linear(x, provider, bias)
    saved = () if output.grad_fn is None else output.grad_fn.saved_tensors
    if x_requires_grad and not provider_mode:
        assert [tensor.data_ptr() for tensor in saved] == [
            qweight.packed_codes.data_ptr(), qweight.scales.data_ptr(),
        ]
        assert [tensor.dtype for tensor in saved] == [torch.uint8, torch.float32]
    else:
        assert saved == ()
    assert all(tensor.dtype not in (torch.bfloat16, torch.int8) for tensor in saved)
    if output.requires_grad:
        output.sum().backward()
    if with_bias and bias_requires_grad:
        torch.testing.assert_close(bias.grad, torch.full_like(bias, 2))
    if x_requires_grad:
        assert x.grad is not None and x.grad.isfinite().all()

    with torch.no_grad():
        disabled = qtip_jetfire_linear(
            _rand(2, 70, seed=70).requires_grad_(),
            provider,
            _rand(37, seed=71).requires_grad_(),
        )
    assert not disabled.requires_grad and disabled.grad_fn is None


def test_unverified_cuda_dispatch_is_explicitly_cpu_only():
    fake_cuda_tensor = SimpleNamespace(device=SimpleNamespace(type="cuda"))
    with pytest.raises(ValueError, match="_qtip_jetfire_kernels.launch_"):
        qtip_jetfire._check_cpu_reference_device(fake_cuda_tensor, "test")


def test_provider_is_called_for_forward_and_backward_without_saving_weight():
    qweight = _qweight(3)
    calls = []

    def provider():
        calls.append("get")
        return qweight

    x = _rand(4, 70, seed=73).requires_grad_()
    output = qtip_jetfire_linear(x, provider, backward_scale_format="e8m0")
    assert output.grad_fn.saved_tensors == ()
    output.sum().backward()
    assert len(calls) >= 2
    assert x.grad is not None and x.grad.isfinite().all()


def test_stochastic_rounding_bidirectional_backward_is_finite():
    qweight = _qweight(2)
    x = _rand(8, 70, seed=79).requires_grad_()
    bias = _rand(37, seed=83).requires_grad_()
    output = qtip_jetfire_linear(
        x, qweight, bias, backward_scale_format="e8m0", stochastic_rounding=True,
    )
    output.sum().backward()
    assert x.grad is not None and x.grad.isfinite().all()
    assert bias.grad is not None and bias.grad.isfinite().all()


def test_backward_scale_format_only_changes_dy_quantization():
    qweight = _qweight(3)
    x = _rand(6, 70, seed=85).requires_grad_()
    output = qtip_jetfire_linear(
        x, qweight, scale_format="e8m0", backward_scale_format="fp32",
    )
    upstream = _rand(*output.shape, seed=87)
    (actual_dx,) = torch.autograd.grad(output, x, upstream)
    packed_dy = _linear_quantize(upstream, scale_format="fp32")
    packed_weight = dequantize_qtip_to_block_int8(qweight, scale_format="e8m0")
    expected_rot = _linear_product(packed_dy, packed_weight, dtype=x.dtype)
    expected_dx = _apply_hadamard64(expected_rot, qweight.config, 70, x.dtype, inverse=True)
    torch.testing.assert_close(actual_dx, expected_dx, rtol=0, atol=0)


@pytest.mark.parametrize("with_bias", (False, True))
@pytest.mark.parametrize("block_swap", (False, True))
def test_from_qtip_triton_linear_shares_payload_and_state_dict_contract(with_bias, block_swap):
    qweight = _qweight(4)
    bias = _rand(37, seed=89) if with_bias else None
    source = QtipTritonLinear(qweight, bias, block_swap=block_swap)
    target = QtipJetfireLinear.from_qtip_triton_linear(source, scale_format="fp32")
    assert target.packed_codes.data_ptr() == source.packed_codes.data_ptr()
    assert target.scales.data_ptr() == source.scales.data_ptr()
    if with_bias:
        assert target.bias.data_ptr() == source.bias.data_ptr()
    else:
        assert target.bias is None
    assert set(target.state_dict()) == set(source.state_dict())
    target.load_state_dict(source.state_dict())
    assert target.scale_format == "fp32"
    assert target.backward_scale_format == "fp32"
    x = _rand(3, 70, seed=97)
    assert target(x).shape == (3, 37)


def test_transient_byte_estimate_accounts_for_qtip_and_block_padding():
    estimate = estimate_qtip_jetfire_transient_bytes(
        (37, 70), qtip_config=QtipConfig(bits=3, L=8), batch_rows=33, scale_format="e8m0",
    )
    assert estimate["qtip_resident_bytes"] == estimate["qtip_code_bytes"] + estimate["qtip_scale_bytes"]
    assert estimate["qtip_to_bf16_transient_bytes"] == 37 * 128 * 2
    assert estimate["qtip_to_block_int8_transient_bytes"] == 64 * 128 + 2 * 4
    assert estimate["activation_block_int8_transient_bytes"] == 64 * 128 + 2 * 4
    est_k128 = estimate_qtip_jetfire_transient_bytes(
        (37, 64), qtip_config=QtipConfig(bits=3), batch_rows=1, scale_format="e8m0_k128",
    )
    assert est_k128["qtip_to_block_int8_transient_bytes"] == 64 * 128 + 2 * 4
    assert est_k128["activation_block_int8_transient_bytes"] == 32 * 128 + 1 * 4


@pytest.mark.parametrize("bad_format", ("fp16", "bad", ""))
def test_invalid_scale_formats_fail_closed(bad_format):
    qweight = _qweight(2)
    with pytest.raises(ValueError, match="scale_format"):
        dequantize_qtip_to_block_int8(qweight, scale_format=bad_format)
    with pytest.raises(ValueError, match="scale_format"):
        qtip_jetfire_linear(_rand(2, 70), qweight, scale_format=bad_format)
    with pytest.raises(ValueError, match="backward_scale_format"):
        qtip_jetfire_linear(_rand(2, 70), qweight, backward_scale_format=bad_format)


@pytest.mark.parametrize("changes", (
    {"V": 2}, {"decoder_mode": "3inst"}, {"two_sided": True}, {"hadamard_block_size": 32},
))
def test_invalid_qtip_modes_fail_closed(changes):
    config = QtipConfig(**changes)
    qweight = quantize_qtip_trellis(_rand(37, 70, seed=101), config)
    with pytest.raises(ValueError, match="one-sided 1mad"):
        dequantize_qtip_to_block_int8(qweight)
    with pytest.raises(ValueError, match="one-sided 1mad"):
        qtip_jetfire_linear(_rand(2, 70), qweight)


def test_invalid_shapes_dtypes_and_block_size_fail_closed():
    qweight = _qweight(3)
    with pytest.raises(ValueError, match="block_size"):
        dequantize_qtip_to_block_int8(qweight, block_size=16)
    with pytest.raises(ValueError, match="in_features"):
        qtip_jetfire_linear(_rand(2, 69), qweight)
    with pytest.raises(ValueError, match="dense"):
        qtip_jetfire_linear(torch.ones(2, 70, dtype=torch.int32), qweight)
    bad_bias = torch.zeros(36)
    with pytest.raises(ValueError, match="bias"):
        qtip_jetfire_linear(_rand(2, 70), qweight, bad_bias)


def test_double_quantization_cpu_report():
    x = _rand(9, 70, seed=107)
    dense_weight = _rand(37, 70, seed=109)
    print("bits scale_format qtip_bf16_rel_l2 double_quant_rel_l2_increment cosine")
    rows = []
    for bits in (2, 3, 4):
        qweight = quantize_qtip_trellis(dense_weight, QtipConfig(bits=bits, L=8, seq_len=7, seed=5))
        qtip_bf16 = F.linear(x, dequantize_qtip_trellis(qweight))
        for scale_format in ("e8m0", "fp32"):
            actual = qtip_jetfire_linear(x, qweight, scale_format=scale_format)
            qtip_error = _rel_l2(qtip_bf16, F.linear(x, dense_weight))
            increment = _rel_l2(actual, qtip_bf16)
            cosine = _cosine(actual, qtip_bf16)
            rows.append((bits, scale_format, qtip_error, increment, cosine))
            print(f"{bits:>4} {scale_format:>10} {qtip_error:.6f} {increment:.6f} {cosine:.6f}")
            assert increment < 0.08
            assert cosine > 0.995
    assert len(rows) == 6
