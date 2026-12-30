"""CPU-only launch policy and reference checks for shared norm kernels."""

from inspect import Parameter, signature
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from library.anima import eager_fusion
from library.models.moss_image.triton_ops import fused_rms_norm_mod
from library.ops import norm_mod


def _input(dim):
    # Only tensor metadata is needed to select a launch, even on a CPU-only host.
    shape = torch.Size((2, 3, dim))
    return SimpleNamespace(shape=shape, ndim=len(shape), numel=shape.numel, device=torch.device("cuda:1"))


@pytest.fixture
def wave64(monkeypatch):
    monkeypatch.delenv("DRAGON_HIP_WARP_TUNE", raising=False)
    monkeypatch.setattr(norm_mod, "is_rocm_backend", lambda: True)
    props = Mock(return_value=SimpleNamespace(warp_size=64))
    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    return props


@pytest.mark.parametrize("dim,block,forward,backward,tuned", [
    (128, 128, 4, 4, 1),
    (1024, 1024, 4, 4, 1),
    (1536, 2048, 8, 4, 1),
    (2048, 2048, 8, 8, 1),
    (2049, 4096, 8, 8, 4),
    (3072, 4096, 8, 8, 4),
    (3840, 4096, 8, 8, 4),
    (4096, 4096, 8, 8, 4),
    (6144, 8192, 8, 8, 4),
    (8192, 8192, 8, 8, 4),
])
@pytest.mark.parametrize("backend", ["cuda", "hip32", "hip64"])
@pytest.mark.parametrize("tune", ["0", "1"])
def test_launch_matrix(monkeypatch, wave64, dim, block, forward, backward, tuned, backend, tune):
    monkeypatch.setenv("DRAGON_HIP_WARP_TUNE", tune)
    if backend == "cuda":
        monkeypatch.setattr(norm_mod, "is_rocm_backend", lambda: False)
    elif backend == "hip32":
        wave64.return_value.warp_size = 32
    elif tune == "1":
        forward = backward = tuned
    x = _input(dim)
    assert norm_mod._launch_args(x) == (6, dict(D=dim, BLOCK_D=block, TOKENS=3, num_warps=forward))
    assert norm_mod._num_warps(x.device, dim) == backward
    if backend == "cuda" or tune == "0":
        wave64.assert_not_called()


@pytest.mark.parametrize("dim,warps", [(1, 1), (127, 1), (1025, 1), (2047, 1), (2048, 1), (2049, 4), (6144, 4)])
def test_wave64_default(wave64, dim, warps):
    x = _input(dim)
    rows, args = norm_mod._launch_args(x)
    assert rows == 6 and args["num_warps"] == warps
    wave64.assert_called_once_with(x.device)
    assert norm_mod._num_warps(x.device, dim) == warps


def test_wave64_leaves_oversized_rows_and_pointwise_gates_alone(wave64):
    assert norm_mod._launch_args(_input(8193))[1]["num_warps"] == 8
    x = _input(1536)
    assert norm_mod._num_warps(x.device, 8193) == 8
    assert norm_mod._launch_args(x, reduction=False)[1]["num_warps"] == 8
    assert norm_mod._num_warps(x.device, 1536, reduction=False) == 4
    assert norm_mod._num_warps(torch.device("cpu"), 128) == 4
    wave64.assert_not_called()


def test_wave64_switch_and_unknown_properties(monkeypatch, wave64):
    device = _input(2048).device
    monkeypatch.setenv("DRAGON_HIP_WARP_TUNE", "0")
    assert norm_mod._num_warps(device, 2048) == 8
    monkeypatch.setenv("DRAGON_HIP_WARP_TUNE", "1")
    assert norm_mod._num_warps(device, 2048) == 1
    wave64.return_value = SimpleNamespace()
    assert norm_mod._num_warps(device, 2048) == 8
    wave64.side_effect = RuntimeError("device unavailable")
    assert norm_mod._num_warps(device, 128) == 4


def test_rmsnorm_mod_signature():
    params = signature(norm_mod.fused_rmsnorm_mod).parameters
    assert tuple(params) == (
        "x", "weight", "scale", "shift", "eps", "out_dtype", "sample_ids", "scale_offset", "weight_offset",
    )
    assert all(p.kind == Parameter.POSITIONAL_OR_KEYWORD for p in params.values())
    assert tuple(p.default for p in params.values()) == (Parameter.empty,) * 3 + (None, 1e-6, None, None, 1.0, 0.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cpu_rmsnorm_fp32_statistics(dtype):
    # Squaring 512 in FP16 overflows. The zero row also needs epsilon.
    x = torch.tensor([[0, 0, 0], [512, -512, 1], [1, 3, 4]], dtype=dtype, requires_grad=True)
    y = norm_mod.fused_rmsnorm(x)
    expected = F.rms_norm(x.float(), (3,), eps=1e-6).to(dtype)
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    grad = torch.autograd.grad(y.sum(), x)[0]
    assert torch.isfinite(grad).all()
    torch.testing.assert_close(grad, torch.autograd.grad(expected.sum(), x)[0])


@pytest.mark.parametrize("dim", [127, 2048, 3072])
def test_cpu_moss_packed_modulation_and_gradients(dim):
    ids = torch.tensor([1, 0, 1, 1, 0], dtype=torch.int32)
    x = torch.linspace(-2, 2, 5 * dim).reshape(1, 5, dim).requires_grad_()
    weight = torch.linspace(0.5, 1.5, dim, requires_grad=True)
    scale = torch.linspace(-1, 1, 2 * dim).reshape(2, 1, dim).requires_grad_()
    shift = torch.linspace(0, 1, 2 * dim).reshape(2, dim).requires_grad_()
    # The CPU fallback skips the launch-time shape check.
    norm_mod._mod_shape(x, scale, ids)
    with pytest.raises(ValueError, match="one entry per flattened token"):
        norm_mod._mod_shape(x, scale, ids[:-1])
    actual = fused_rms_norm_mod(x, weight, scale, shift, torch.bfloat16, sample_ids=ids, eps=1e-5)
    normalized = F.rms_norm(x, (dim,), weight, eps=1e-5)
    expected = (normalized * (1 + scale[ids, 0]) + shift[ids]).bfloat16()
    torch.testing.assert_close(actual, expected)
    inputs = (x, weight, scale, shift)
    grads = torch.autograd.grad(actual.sum(), inputs)
    refs = torch.autograd.grad(expected.sum(), inputs)
    for grad, ref in zip(grads, refs):
        torch.testing.assert_close(grad, ref)


@pytest.mark.parametrize("dim", [1536, 2048, 2049])
def test_cpu_anima_layernorm_and_gated_residual(monkeypatch, dim):
    monkeypatch.setattr(eager_fusion, "norm_fusion_enabled", lambda: True)
    block = torch.nn.Module()
    norm = torch.nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
    rng = torch.Generator().manual_seed(42)
    x, branch = torch.randn(2, 2, 1, 2, 3, dim, generator=rng).unbind()
    gate, scale, shift = torch.randn(3, 2, 1, 1, 1, dim, generator=rng).unbind()
    plain = eager_fusion.layernorm_mod(block, x, norm, scale, shift, flatten=True)
    torch.testing.assert_close(plain, (norm(x) * (1 + scale) + shift).flatten(1, 3))

    residual, modulated = eager_fusion.residual_gate_norm_mod(
        block, x, gate, branch, norm, scale[:, :, 0, 0], shift[:, :, 0, 0], group="cross", bypass=False,
    )
    expected = x + gate * branch
    torch.testing.assert_close(residual, expected)
    torch.testing.assert_close(modulated, (norm(expected) * (1 + scale) + shift).flatten(1, 3))
