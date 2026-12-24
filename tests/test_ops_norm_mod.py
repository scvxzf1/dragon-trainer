from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from library.ops.norm_mod import (
    fused_layernorm_mod,
    fused_residual_gate,
    fused_residual_gate_norm_mod,
    fused_residual_gate_rmsnorm,
    fused_rmsnorm,
    fused_rmsnorm_mod,
)


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float(((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)).detach())


def _torch_rms(x, weight=None, eps=1e-6, weight_offset=0.0):
    z = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        z = z * (weight.float() + weight_offset)
    return z.to(x.dtype)


def _mods(x, mod, ids=None):
    if ids is not None:
        return mod.reshape(mod.shape[0], -1).index_select(0, ids.long()).reshape_as(x)
    return mod.reshape(x.shape[0], *([1] * (x.ndim - 2)), x.shape[-1])


def _assert_close(actual, expected, threshold):
    assert _rel_l2(actual, expected) < threshold


def test_cpu_eager_fallback_shapes_and_optional_inputs():
    torch.manual_seed(4)
    x = torch.randn(2, 3, 5, requires_grad=True)
    assert torch.allclose(fused_rmsnorm(x), _torch_rms(x))
    w = torch.randn(5, requires_grad=True)
    y = fused_rmsnorm(x, w, weight_offset=1.0)
    assert torch.allclose(y, _torch_rms(x, w, weight_offset=1.0))

    scale = torch.randn(2, 1, 5, requires_grad=True)
    mod = fused_rmsnorm_mod(x, None, scale, shift=None, scale_offset=1.0)
    expected = _torch_rms(x) * (1 + _mods(x, scale))
    assert torch.allclose(mod, expected)
    mod.sum().backward()
    assert x.grad is not None and scale.grad is not None


def test_cpu_layernorm_5d_and_gate_modes():
    torch.manual_seed(5)
    x = torch.randn(2, 1, 2, 3, 7, requires_grad=True)
    scale, shift = torch.randn(2, 7, requires_grad=True), torch.randn(2, 7, requires_grad=True)
    weight, bias = torch.randn(7, requires_grad=True), torch.randn(7, requires_grad=True)
    y = fused_layernorm_mod(x, scale, shift, weight, bias)
    ref = F.layer_norm(x, (7,), weight, bias) * (1 + _mods(x, scale)) + _mods(x, shift)
    assert torch.allclose(y, ref, atol=2e-5, rtol=2e-5)
    y.sum().backward()
    assert all(t.grad is not None for t in (x, scale, shift, weight, bias))

    residual, branch = torch.randn_like(x, requires_grad=True), torch.randn_like(x, requires_grad=True)
    gate = torch.randn(2, 7, requires_grad=True)
    out = fused_residual_gate(residual, branch, gate, tanh_gate=True)
    assert torch.allclose(out, residual + gate.tanh().reshape(2, 1, 1, 1, 7) * branch)
    out2 = fused_residual_gate_rmsnorm(residual, branch, None, gate, tanh_gate=False)
    assert torch.allclose(out2, residual + gate.reshape(2, 1, 1, 1, 7) * _torch_rms(branch))


def test_cpu_packed_sample_ids_and_checkpoint_recompute():
    torch.manual_seed(6)
    x = torch.randn(1, 5, 9, requires_grad=True)
    ids = torch.tensor([0, 0, 1, 1, 1])
    scale = torch.randn(2, 9, requires_grad=True)
    shift = torch.randn(2, 9, requires_grad=True)
    fn = lambda value, factor, offset: fused_rmsnorm_mod(value, None, factor, offset, sample_ids=ids)
    direct = fn(x, scale, shift)
    checked = checkpoint(fn, x, scale, shift, use_reentrant=False)
    assert torch.equal(direct, checked)
    grad_direct = torch.autograd.grad(direct.sum(), (x, scale, shift), retain_graph=True)
    grad_checked = torch.autograd.grad(checked.sum(), (x, scale, shift))
    for left, right in zip(grad_direct, grad_checked):
        assert torch.equal(left, right)


def _cuda_required():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for Triton kernel coverage")


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-4), (torch.bfloat16, 1e-2)])
def test_cuda_rmsnorm_and_mod_forward_backward(dtype, tolerance):
    _cuda_required()
    torch.manual_seed(10)
    x0 = torch.randn(2, 3, 32, device="cuda", dtype=dtype)
    w0 = torch.randn(32, device="cuda", dtype=dtype)
    s0 = torch.randn(2, 32, device="cuda", dtype=dtype)
    h0 = torch.randn(2, 32, device="cuda", dtype=dtype)
    dy = torch.randn_like(x0)
    plain_x = x0.clone().requires_grad_()
    plain_w = w0.clone().requires_grad_()
    plain = fused_rmsnorm(plain_x, plain_w, weight_offset=1.0)
    plain_ref_x = x0.clone().requires_grad_()
    plain_ref_w = w0.clone().requires_grad_()
    plain_ref = _torch_rms(plain_ref_x, plain_ref_w, weight_offset=1.0)
    plain.backward(dy)
    plain_ref.backward(dy)
    _assert_close(plain, plain_ref, tolerance)
    _assert_close(plain_x.grad, plain_ref_x.grad, tolerance)
    _assert_close(plain_w.grad, plain_ref_w.grad, tolerance)

    actual_inputs = [v.detach().clone().requires_grad_() for v in (x0, w0, s0, h0)]
    actual = fused_rmsnorm_mod(actual_inputs[0], actual_inputs[1], actual_inputs[2], actual_inputs[3])
    actual.backward(dy)
    ref_inputs = [v.detach().clone().requires_grad_() for v in (x0, w0, s0, h0)]
    norm = _torch_rms(ref_inputs[0], ref_inputs[1])
    expected = (norm * (1 + _mods(ref_inputs[0], ref_inputs[2])) + _mods(ref_inputs[0], ref_inputs[3])).to(dtype)
    expected.backward(dy)
    _assert_close(actual, expected, tolerance)
    for got, want in zip(actual_inputs, ref_inputs):
        _assert_close(got.grad, want.grad, tolerance)


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-4), (torch.bfloat16, 1e-2)])
def test_cuda_layernorm_mod_and_frozen_parameters(dtype, tolerance):
    _cuda_required()
    torch.manual_seed(11)
    x0 = torch.randn(2, 1, 2, 3, 32, device="cuda", dtype=dtype)
    scale0 = torch.randn(2, 32, device="cuda", dtype=dtype)
    shift0 = torch.randn_like(scale0)
    weight0, bias0 = torch.randn_like(scale0[0]), torch.randn_like(scale0[0])
    dy = torch.randn_like(x0)
    x, scale = (v.clone().requires_grad_() for v in (x0, scale0))
    shift = shift0.clone()
    weight, bias = weight0.clone().requires_grad_(), bias0.clone().requires_grad_()
    actual = fused_layernorm_mod(x, scale, shift, weight, bias)
    actual.backward(dy)
    xr, sr = (v.clone().requires_grad_() for v in (x0, scale0))
    wr, br = weight0.clone().requires_grad_(), bias0.clone().requires_grad_()
    normalized = F.layer_norm(xr, (32,), wr, br)
    expected = normalized * (1 + _mods(xr, sr)) + _mods(xr, shift0)
    expected.backward(dy)
    _assert_close(actual, expected, tolerance)
    _assert_close(x.grad, xr.grad, tolerance)
    _assert_close(scale.grad, sr.grad, tolerance)
    _assert_close(weight.grad, wr.grad, tolerance)
    _assert_close(bias.grad, br.grad, tolerance)
    assert shift.grad is None


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-4), (torch.bfloat16, 1e-2)])
def test_cuda_residual_gate_and_rmsnorm(dtype, tolerance):
    _cuda_required()
    torch.manual_seed(12)
    x0 = torch.randn(2, 3, 32, device="cuda", dtype=dtype)
    out0 = torch.randn_like(x0)
    gate0 = torch.randn(2, 32, device="cuda", dtype=dtype)
    weight0 = torch.randn(32, device="cuda", dtype=dtype)
    dy = torch.randn_like(x0)
    for tanh_gate in (False, True):
        vals = [v.clone().requires_grad_() for v in (x0, out0, gate0)]
        actual = fused_residual_gate(vals[0], vals[1], vals[2], tanh_gate=tanh_gate)
        actual.backward(dy)
        refs = [v.clone().requires_grad_() for v in (x0, out0, gate0)]
        activated = refs[2].tanh() if tanh_gate else refs[2]
        expected = refs[0] + _mods(refs[0], activated) * refs[1]
        expected.backward(dy)
        _assert_close(actual, expected, tolerance)
        for got, want in zip(vals, refs):
            _assert_close(got.grad, want.grad, tolerance)

    vals = [v.clone().requires_grad_() for v in (x0, out0, weight0, gate0)]
    actual = fused_residual_gate_rmsnorm(vals[0], vals[1], vals[2], vals[3], tanh_gate=True)
    actual.backward(dy)
    refs = [v.clone().requires_grad_() for v in (x0, out0, weight0, gate0)]
    expected = refs[0] + _mods(refs[0], refs[3].tanh()) * _torch_rms(refs[1], refs[2])
    expected.backward(dy)
    _assert_close(actual, expected, tolerance)
    for got, want in zip(vals, refs):
        _assert_close(got.grad, want.grad, tolerance)


@pytest.mark.parametrize("packed", [False, True])
def test_cuda_frozen_residual_gate_releases_branch(packed):
    _cuda_required()
    x = torch.randn(2, 3, 32, device="cuda", requires_grad=True)
    branch = torch.randn_like(x, dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn(2, 32, device="cuda")
    ids = torch.tensor([0, 1, 1, 0, 0, 1], device="cuda", dtype=torch.int32) if packed else None
    out = fused_residual_gate(x, branch, gate, sample_ids=ids)
    assert all(t is None or t.data_ptr() != branch.data_ptr() for t in out.grad_fn.saved_tensors)
    dy = torch.randn_like(x)
    dx, dbranch = torch.autograd.grad(out, (x, branch), dy)
    assert torch.equal(dx, dy)
    assert torch.equal(dbranch, (dy * _mods(x, gate, ids)).to(branch.dtype))


def test_cuda_packed_ids_and_checkpoint_recompute():
    _cuda_required()
    torch.manual_seed(13)
    x = torch.randn(1, 5, 32, device="cuda", requires_grad=True)
    ids = torch.tensor([0, 0, 1, 1, 1], device="cuda", dtype=torch.int32)
    scale = torch.randn(2, 32, device="cuda", requires_grad=True)
    fn = lambda value, factor: fused_rmsnorm_mod(value, None, factor, sample_ids=ids)
    direct = fn(x, scale)
    checked = checkpoint(fn, x, scale, use_reentrant=False)
    assert torch.equal(direct, checked)
    grads_direct = torch.autograd.grad(direct.sum(), (x, scale), retain_graph=True)
    grads_checked = torch.autograd.grad(checked.sum(), (x, scale))
    for left, right in zip(grads_direct, grads_checked):
        _assert_close(left, right, 1e-6)

    branch = torch.randn_like(x, requires_grad=True)
    gate = torch.randn(2, 32, device="cuda", requires_grad=True)
    packed = fused_residual_gate(x, branch, gate, sample_ids=ids, tanh_gate=True)
    packed_ref = x + _mods(x, gate.tanh(), ids) * branch
    assert torch.allclose(packed, packed_ref, atol=1e-6, rtol=1e-6)
    grads = torch.autograd.grad(packed.sum(), (x, branch, gate))
    ref_grads = torch.autograd.grad(packed_ref.sum(), (x, branch, gate))
    for got, want in zip(grads, ref_grads):
        _assert_close(got, want, 1e-6)


@pytest.mark.parametrize("dim", [3072, 3840, 6144])
@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 2e-4), (torch.bfloat16, 1e-2)])
@pytest.mark.parametrize("is_rms", [False, True])
def test_cuda_non_power_of_two_norm_forward_backward(dim, dtype, tolerance, is_rms):
    _cuda_required()
    torch.manual_seed(dim)
    x0 = torch.randn(2, 3, dim, device="cuda", dtype=dtype)
    weight0, bias0 = torch.randn(dim, device="cuda", dtype=dtype), torch.randn(dim, device="cuda", dtype=dtype)
    scale0, shift0 = (torch.randn(2, dim, device="cuda", dtype=dtype) for _ in range(2))
    dy = torch.randn_like(x0)
    inputs = [value.detach().clone().requires_grad_() for value in (x0, weight0, bias0, scale0, shift0)]
    if is_rms:
        actual = fused_rmsnorm_mod(inputs[0], inputs[1], inputs[3], inputs[4], weight_offset=1.0)
    else:
        actual = fused_layernorm_mod(inputs[0], inputs[3], inputs[4], inputs[1], inputs[2])
    actual.backward(dy)
    refs = [value.detach().clone().requires_grad_() for value in (x0, weight0, bias0, scale0, shift0)]
    if is_rms:
        normalized = _torch_rms(refs[0], refs[1], weight_offset=1.0)
    else:
        normalized = F.layer_norm(refs[0], (dim,), refs[1], refs[2])
    expected = normalized * (1 + _mods(refs[0], refs[3])) + _mods(refs[0], refs[4])
    expected.backward(dy)
    _assert_close(actual, expected, tolerance)
    for got, want in zip(inputs, refs):
        if want.grad is not None:
            _assert_close(got.grad, want.grad, tolerance)
        else:
            assert got.grad is None


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 2e-4), (torch.bfloat16, 1e-2)])
def test_cuda_residual_gate_norm_mod_checkpoint(dtype, tolerance):
    _cuda_required()
    torch.manual_seed(27)
    dim = 96
    x0, out0 = (torch.randn(2, 3, dim, device="cuda", dtype=dtype) for _ in range(2))
    gate0, scale0, shift0 = (torch.randn(2, dim, device="cuda", dtype=dtype) for _ in range(3))
    weight0 = torch.randn(dim, device="cuda", dtype=dtype)
    values = (x0, out0, gate0, weight0, scale0, shift0)

    def fused(*args):
        return fused_residual_gate_norm_mod(*args[:5], args[5], eps=1e-5, is_rms=False,
            norm_bias=None, tanh_gate=True)

    direct_inputs = [value.detach().clone().requires_grad_() for value in values]
    direct = fused(*direct_inputs)
    checked_inputs = [value.detach().clone().requires_grad_() for value in values]
    checked = checkpoint(fused, *checked_inputs, use_reentrant=False)
    torch.testing.assert_close(direct[0], checked[0], rtol=0, atol=0)
    torch.testing.assert_close(direct[1], checked[1], rtol=0, atol=0)
    grads = torch.autograd.grad((direct[0].float().square().sum() + direct[1].float().square().sum()), direct_inputs)
    checked_grads = torch.autograd.grad((checked[0].float().square().sum() + checked[1].float().square().sum()), checked_inputs)
    for got, want in zip(grads, checked_grads):
        _assert_close(got, want, tolerance)
    refs = [value.detach().clone().requires_grad_() for value in values]
    x_next = refs[0] + _mods(refs[0], refs[2].tanh()) * refs[1]
    y_next = F.layer_norm(x_next, (dim,), refs[3], None, 1e-5) * (1 + _mods(refs[0], refs[4])) + _mods(refs[0], refs[5])
    loss = x_next.float().square().sum() + y_next.float().square().sum()
    ref_grads = torch.autograd.grad(loss, refs)
    for got, want in zip(direct, (x_next, y_next)):
        _assert_close(got, want, tolerance)
    for got, want in zip(grads, ref_grads):
        _assert_close(got, want, tolerance)


def test_cuda_residual_gate_rmsnorm_frozen_gate_and_weight():
    _cuda_required()
    torch.manual_seed(31)
    x0, out0 = (torch.randn(2, 4, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    weight = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x0)

    x, out = x0.clone().requires_grad_(), out0.clone().requires_grad_()
    actual = fused_residual_gate_rmsnorm(x, out, weight, gate, tanh_gate=True)
    actual.backward(dy)

    rx, ro = x0.clone().requires_grad_(), out0.clone().requires_grad_()
    expected = rx + gate.unsqueeze(1).tanh() * _torch_rms(ro, weight)
    expected.backward(dy)
    _assert_close(actual, expected, 1e-2)
    _assert_close(x.grad, rx.grad, 1e-2)
    _assert_close(out.grad, ro.grad, 1e-2)
