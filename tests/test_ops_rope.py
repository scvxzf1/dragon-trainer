import pytest
import torch
from torch.utils.checkpoint import checkpoint

from library.anima.models import RMSNorm, apply_rotary_pos_emb_qk
from library.models.krea2_raw.dit import QKNorm, rope, ropeapply
from library.models.moss_image.math import _rotate
from library.ops.rope import fused_qknorm_rope_2x2, fused_qknorm_rope_cos_sin


@pytest.fixture(params=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def device(request):
    torch.manual_seed(231)
    return request.param


def _compare(actual, expected, inputs):
    upstream = tuple(torch.randn_like(value) for value in expected)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    expected_grads = torch.autograd.grad(expected, inputs, upstream)
    for result, reference in zip((*actual, *actual_grads), (*expected, *expected_grads), strict=True):
        torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-5)


def _krea_inputs(device, dtype, length):
    query = torch.randn(1, 48, length, 128, device=device, dtype=dtype, requires_grad=True)
    key = torch.randn(1, 12, length, 128, device=device, dtype=dtype, requires_grad=True)
    norm = QKNorm(128).to(device)
    with torch.no_grad():
        norm.qnorm.scale.normal_(std=0.2)
        norm.knorm.scale.normal_(std=0.2)
    pos = torch.arange(length, device=device)[None]
    freqs = torch.cat((rope(pos, 96), rope(pos // 32, 16), rope(pos % 32, 16)), dim=-3)
    return query, key, norm, freqs


def _krea_reference(query, key, norm, freqs):
    normalized_query, normalized_key, _ = norm(query, key, key)
    return ropeapply(normalized_query, normalized_key, freqs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_krea_gqa_forward_backward(device, dtype):
    query, key, norm, freqs = _krea_inputs(device, dtype, 1024)
    inputs = query, key, norm.qnorm.scale, norm.knorm.scale
    actual = fused_qknorm_rope_2x2(query, key, freqs, *inputs[2:], eps=norm.qnorm.eps, weight_offset=1.0)
    upstream = tuple(torch.randn_like(value) for value in actual)
    grads = torch.autograd.grad(actual, inputs, upstream)
    for keep_fp32 in ([False, True] if dtype == torch.bfloat16 else [False]):
        expected = _krea_reference(query.float(), key.float(), norm, freqs) if keep_fp32 else (
            _krea_reference(query, key, norm, freqs)
        )
        expected = tuple(value.to(dtype) for value in expected)
        expected_grads = torch.autograd.grad(expected, inputs, upstream)
        tolerance = 1e-5 if dtype == torch.float32 or keep_fp32 else 0.005
        for result, reference in zip((*actual, *grads), (*expected, *expected_grads), strict=True):
            assert result.dtype == reference.dtype
            if result.ndim == 1:
                error = (result - reference).norm() / reference.norm()
                assert error < tolerance, (error, keep_fp32)
            elif dtype == torch.float32:
                torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-5)
            else:
                error = (result.float() - reference.float()).norm() / reference.float().norm()
                assert error < (5e-4 if keep_fp32 else 0.005), (error, keep_fp32)
                torch.testing.assert_close(result, reference, atol=0.02, rtol=0.01)


@pytest.mark.parametrize("layout", ["sbhd", "bshd"])
@pytest.mark.parametrize("rot_dim", [6, 8, 12])
def test_anima_whole_head_norm_and_split_half(device, layout, rot_dim):
    shape = (7, 2, 3, 12) if layout == "sbhd" else (2, 7, 3, 12)
    query = torch.randn(shape, device=device, requires_grad=True)
    key = torch.randn_like(query, requires_grad=True)
    query_norm, key_norm = RMSNorm(12).to(device), RMSNorm(12).to(device)
    with torch.no_grad():
        query_norm.weight.uniform_(0.5, 1.5)
        key_norm.weight.uniform_(0.5, 1.5)
    tables = torch.randn(7, 1, 1, rot_dim, device=device), torch.randn(7, 1, 1, rot_dim, device=device)
    expected = apply_rotary_pos_emb_qk(query_norm(query), key_norm(key), tables, tensor_format=layout)
    weights = query_norm.weight, key_norm.weight
    actual = fused_qknorm_rope_cos_sin(query, key, *tables, *weights, eps=query_norm.eps, layout=layout)
    _compare(actual, expected, (query, key, *weights))


@pytest.mark.parametrize("layout", ["bshd", "bhsd"])
def test_moss_rotation_only(device, layout):
    query = torch.randn(2, 7, 5, 10, device=device, requires_grad=True)
    key = torch.randn(2, 7, 2, 10, device=device, requires_grad=True)
    packed = torch.randn(2, 7, 10, device=device)
    sin, cos = packed.chunk(2, -1)
    tables = tuple(torch.cat((table, table), -1).unsqueeze(2) for table in (cos, sin))
    expected = _rotate(query, packed), _rotate(key, packed)
    axes = (0, 1, 2, 3) if layout == "bshd" else (0, 2, 1, 3)
    actual = fused_qknorm_rope_cos_sin(query.permute(axes), key.permute(axes), *tables, layout=layout)
    _compare(tuple(value.permute(axes) for value in actual), expected, (query, key))


@pytest.mark.parametrize("width", [5, 10, 6])
def test_interleaved_complex_and_partial(device, width):
    query = torch.randn(2, 7, 3, 10, device=device, requires_grad=True)
    key = torch.randn(2, 7, 1, 10, device=device, requires_grad=True)
    rot_dim = 10 if width == 5 else width
    phase = torch.randn(2, 7, rot_dim // 2, device=device)
    freqs = torch.polar(torch.ones_like(phase), phase)
    expected = []
    for values in (query, key):
        pairs = torch.view_as_complex(values[..., :rot_dim].unflatten(-1, (-1, 2)))
        rotated = torch.view_as_real(pairs * freqs[:, :, None]).flatten(-2)
        expected.append(torch.cat((rotated, values[..., rot_dim:]), -1))
    tables = freqs.real, freqs.imag
    if width == rot_dim:
        tables = tuple(table.repeat_interleave(2, -1) for table in tables)
    actual = fused_qknorm_rope_cos_sin(query, key, *tables, interleaved=True, layout="bshd")
    _compare(actual, expected, (query, key))


def test_transposed_matrices_mixed_norm_and_checkpoint(device):
    query = torch.randn(2, 7, 3, 12, device=device).transpose(1, 2).requires_grad_()
    key = torch.randn(2, 1, 7, 12, device=device, requires_grad=True)
    weight = torch.randn(24, device=device)[::2].requires_grad_()
    freqs = torch.randn(2, 7, 6, 2, 2, device=device).transpose(-2, -1).requires_grad_()
    expected = ropeapply(torch.nn.functional.rms_norm(query, (12,), weight, 1e-6), key, freqs.detach())
    actual = checkpoint(fused_qknorm_rope_2x2, query, key, freqs, weight, use_reentrant=False)
    assert torch.autograd.grad(actual[0].sum(), freqs, allow_unused=True, retain_graph=True)[0] is None
    _compare(actual, expected, (query, key, weight))


def test_cos_sin_weight_only_gradient_with_tail_rows(device):
    query = torch.randn(2, 3, 7, 12, device=device)
    key = torch.randn_like(query)
    weight = torch.randn(12, device=device, requires_grad=True)
    cos = torch.randn(7, 8, device=device)
    sin = torch.randn(1, 7, 1, 8, device=device)
    normalized = torch.nn.functional.rms_norm(key, (12,), weight, 0.0)
    first, second = normalized[..., :8].chunk(2, -1)
    rotated = normalized[..., :8] * cos + torch.cat((-second, first), -1) * sin[:, None, :, 0]
    expected = torch.cat((rotated, normalized[..., 8:]), -1)
    _, actual = checkpoint(
        fused_qknorm_rope_cos_sin, query, key, cos, sin, None, weight, eps=0.0, use_reentrant=False
    )
    _compare((actual,), (expected,), (weight,))


@pytest.mark.parametrize("layout", ["bhsd", "bshd", "sbhd"])
def test_cos_sin_strided_gqa(device, layout):
    axes = {"bhsd": (0, 2, 1, 3), "bshd": (0, 1, 2, 3), "sbhd": (1, 0, 2, 3)}[layout]
    query = torch.randn(2, 9, 5, 24, device=device)[..., ::2].requires_grad_()
    key = torch.randn(2, 9, 2, 12, device=device, requires_grad=True)
    weight = torch.randn(12, device=device)
    cos, sin = torch.randn(2, 2, 9, 12, device=device).unbind(0)
    expected = []
    for values in (query, key):
        normalized = torch.nn.functional.rms_norm(values, (12,), weight, 1e-6)
        first, second = normalized.chunk(2, -1)
        rotated = normalized * cos[:, :, None] + torch.cat((-second, first), -1) * sin[:, :, None]
        expected.append(rotated.permute(axes))
    actual = fused_qknorm_rope_cos_sin(
        query.permute(axes), key.permute(axes), cos, sin, weight, weight, layout=layout
    )
    if query.is_cuda:
        assert all(value.is_contiguous() for value in actual)
    _compare(actual, expected, (query, key))


def _peak_bytes(operation):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    outputs = operation()
    torch.cuda.synchronize()
    assert all(value.dtype == torch.bfloat16 for value in outputs)
    return torch.cuda.max_memory_allocated() - baseline


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA memory counters")
@pytest.mark.parametrize("layout", ["bshd", "sbhd"])
def test_cuda_packed_qkv_frozen_norm_memory(layout):
    outer = (2, 1024) if layout == "bshd" else (1024, 2)
    packed = torch.randn(*outer, 3, 16, 128, device="cuda", dtype=torch.bfloat16)
    query, key, upstream = packed.unbind(2)
    query.requires_grad_()
    key.requires_grad_()
    weight = torch.ones(128, device="cuda")
    cos, sin = torch.randn(2, 1024, 128, device="cuda").unbind(0)

    def forward():
        return fused_qknorm_rope_cos_sin(query, key, cos, sin, weight, weight, layout=layout)

    def backward():
        return torch.autograd.grad(outputs, (query, key), (upstream, upstream))

    outputs = forward()
    backward()
    assert all(value.is_contiguous() for value in outputs)
    assert _peak_bytes(forward) <= query.nbytes + key.nbytes + 65536
    outputs = forward()
    assert _peak_bytes(backward) <= query.nbytes + key.nbytes + 65536


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA memory counters")
def test_krea_cuda_activation_memory():
    query, key, norm, freqs = _krea_inputs("cuda:0", torch.bfloat16, 2048)

    def fused():
        return fused_qknorm_rope_2x2(
            query, key, freqs, norm.qnorm.scale, norm.knorm.scale, eps=norm.qnorm.eps, weight_offset=1.0
        )

    def reference():
        return _krea_reference(query, key, norm, freqs)

    fused()
    reference()
    peaks = [(_peak_bytes(fused), _peak_bytes(reference)) for _ in range(3)]
    print("Krea-2 forward extra allocated bytes (fused, reference)", peaks)
    output_bytes = (query.numel() + key.numel()) * query.element_size()
    for fused_peak, reference_peak in peaks:
        assert output_bytes <= fused_peak <= output_bytes + 1024**2
        assert fused_peak < reference_peak / 2
