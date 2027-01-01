"""CPU math and ctypes dispatch contracts. No GPU kernels are executed here."""
from __future__ import annotations

import ctypes
import re
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from torch.nn import functional as F

from library.ops import bw_hip_layernorm_quant as bw, norm_mod

BF = torch.bfloat16
EPS = 1e-6


def _inputs(dim=16):
    rng = torch.Generator().manual_seed(321)

    def rand(shape):
        return torch.randn(shape, generator=rng).bfloat16()

    x, branch, dy, upstream = [rand((2, 3, dim)) for _ in range(4)]
    gate, scale, shift = [rand((2, 1, dim)) for _ in range(3)]
    return x, branch, gate, scale, shift, dy, upstream


def _quant(y):
    rows = y.float().flatten(0, -2)
    peak = rows.abs().amax(1)
    multiplier = torch.where(peak > 0, 127.0 / peak, 0.0)
    q = (rows * multiplier[:, None]).round().clamp(-127, 127).to(torch.int8)
    return q, peak / 127.0


def _forward(x, scale, shift, eps):
    mean = x.float().mean(-1, keepdim=True)
    centered = x.float() - mean
    rstd = (centered.square().mean(-1, keepdim=True) + eps).rsqrt()
    y = centered * rstd * (1 + scale.float())
    if shift is not None:
        y = y + shift.float()
    y = y.bfloat16()
    return (*_quant(y), mean.flatten(), rstd.flatten(), y)


def _backward(x, dy, scale, mean, rstd, upstream, gate, branch):
    rstd = rstd.view(*x.shape[:-1], 1)
    xhat = (x.float() - mean.view_as(rstd)) * rstd
    g = dy.float() * (1 + scale.float())
    dx = rstd * (g - g.mean(-1, keepdim=True) - xhat * (g * xhat).mean(-1, keepdim=True))
    if upstream is not None:
        dx += upstream.float()
    dbranch = dx * gate.float() if gate is not None else None
    dgate = (dx * branch.float()).sum(1, keepdim=True) if branch is not None else None
    return dx, dbranch, (dy.float() * xhat).sum(1, keepdim=True), dy.float().sum(1, keepdim=True), dgate


def _reference(x, branch, gate, scale, shift, dy, upstream):
    # Model BF16 store/load as a straight-through rounding boundary. Gradient
    # accumulation in the fused residual stays FP32 until dx and dbranch stores.
    params = [t.float().requires_grad_() if t is not None else None for t in (x, branch, scale, shift, gate)]
    value, out, gain, bias, factor = params
    if factor is not None:
        raw = value + factor * out
        value = raw + (raw.bfloat16().float() - raw).detach()
    y = F.layer_norm(value, (x.shape[-1],), eps=EPS) * (1 + gain)
    if bias is not None:
        y = y + bias
    loss = (y * dy.float()).sum()
    if upstream is not None:
        loss = loss + (value * upstream.float()).sum()
    loss.backward()
    return value.detach().bfloat16(), y.detach().bfloat16(), [p.grad if p is not None else None for p in params]


@pytest.mark.parametrize("dim,offset,with_shift", [(2048, 0, True), (13, 0, False), (16, 100, True), (1, 0, False)])
def test_centered_forward(lib, dim, offset, with_shift):
    x, _, _, scale, shift, *_ = _inputs(dim)
    x = (x.float() + offset).bfloat16()
    shift = shift if with_shift else None
    q, s, mean, rstd, y = bw.bw_ln_mod_quant_rw_bf16(x, scale, shift)
    expected = F.layer_norm(x.float(), (dim,), eps=EPS) * (1 + scale.float())
    if shift is not None:
        expected += shift.float()
    expected = expected.bfloat16()
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    eq, es = _quant(expected)
    assert torch.equal(eq, q) and torch.equal(es, s)
    assert mean.dtype == rstd.dtype == s.dtype == torch.float32
    assert mean.shape == rstd.shape == s.shape == (6,)
    assert q.shape == (6, dim) and q.dtype == torch.int8
    if offset:
        assert mean.min() > 95
        assert (y.float() - x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + EPS)).abs().max() > 1


def test_zero_and_tiny_rows_and_rne_ties():
    x = torch.zeros(1, 2, 5, dtype=BF)
    scale = torch.zeros(1, 1, 5, dtype=BF)
    q, s, _, rstd, y = _forward(x, scale, None, EPS)
    assert not q.any() and not s.any() and not y.any()
    torch.testing.assert_close(rstd, torch.full_like(rstd, 1000))
    shift = torch.tensor([127, 2.5, -2.5, 3.5, -3.5], dtype=BF).view_as(scale)
    for factor in (1, 2.0**-60):
        q, s, *_ = _forward(x, scale, shift * factor, EPS)
        assert q.tolist() == [[127, 2, -2, 4, -4]] * 2
        assert (s == factor).all()


@pytest.mark.parametrize("residual,train", [(False, True), (False, False), (True, True), (True, False)])
def test_centered_backward_against_autograd(lib, residual, train):
    x, branch, gate, scale, shift, dy, upstream = _inputs(13)
    if not residual:
        branch = gate = upstream = None
    value, _, expected = _reference(x, branch, gate, scale, shift, dy, upstream)
    result = bw.bw_ln_mod_quant_rw_bf16(value, scale, shift)
    actual = bw.bw_ln_mod_bwd_bf16(
        value, dy, scale, result.mean, result.rstd, shift, dx_next=upstream, gate=gate,
        branch=branch if train else None, need_scale_grad=train, need_shift_grad=train,
        need_gate_grad=train and residual,
    )
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        if i < 2 and b is not None:
            b = b.bfloat16()
        if i >= 2 and not train:
            b = None
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)


class _FakeCDLL:
    """Receive raw ABI arguments, resolving only known addresses (no unsafe dereference)."""

    def __init__(self):
        self.calls = []
        self.tensors = {}
        self.rc = 0

    def _unpack(self, name, args):
        self.calls.append((name, args))
        n, floats = bw._SIGNATURES[name]
        assert len(args) == n + 5 + floats and args[-1] == 1234
        rows, dim, tokens, batch = args[n:n + 4]
        assert rows == tokens * batch
        tensors = [self.tensors[p] if p is not None else None for p in args[:n]]
        return tensors, (batch, tokens, dim)

    def bw_ln_mod_quant_rw_bf16(self, *args):
        tensors, shape = self._unpack("bw_ln_mod_quant_rw_bf16", args)
        x, scale, shift, *outputs = tensors
        return self._emit(x, scale, shift, outputs, shape, args[-2])

    def bw_res_gate_ln_mod_quant_rw_bf16(self, *args):
        tensors, shape = self._unpack("bw_res_gate_ln_mod_quant_rw_bf16", args)
        x, branch, gate, scale, shift, x_next, *outputs = tensors
        residual = x.view(shape).float() + gate.view(shape[0], 1, -1).float() * branch.view(shape).float()
        x_next.copy_(residual.view_as(x))
        return self._emit(x_next, scale, shift, outputs, shape, args[-2])

    def _emit(self, x, scale, shift, outputs, shape, eps):
        mod = (shape[0], 1, shape[-1])
        ref = _forward(x.view(shape), scale.view(mod), shift.view(mod) if shift is not None else None, eps)
        for target, value in zip(outputs, ref, strict=True):
            if target is not None:
                target.copy_(value.view_as(target))
        return self.rc

    def bw_ln_mod_bwd_bf16(self, *args):
        tensors, shape = self._unpack("bw_ln_mod_bwd_bf16", args)
        x, dy, scale, mean, rstd, upstream, gate, branch, *outputs = tensors
        mod = (shape[0], 1, shape[-1])
        ref = _backward(
            x.view(shape), dy.view(shape), scale.view(mod), mean, rstd,
            upstream.view(shape) if upstream is not None else None,
            gate.view(mod) if gate is not None else None, branch.view(shape) if branch is not None else None,
        )
        for idx, (target, value) in enumerate(zip(outputs, ref, strict=True)):
            if target is not None:
                if idx >= 2:
                    assert target.dtype == torch.float32 and not target.any()
                target.copy_(value.view_as(target))
        return self.rc


@pytest.fixture
def lib(monkeypatch):
    fake = _FakeCDLL()
    launch = bw._launch

    @torch.no_grad()
    def capture(name, layout, tensors, *floats):
        fake.tensors.update({t.data_ptr(): t for t in tensors if t is not None})
        return launch(name, layout, tensors, *floats)

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t.device.type == "cpu"))
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: SimpleNamespace(cuda_stream=1234))
    monkeypatch.setattr(bw, "ensure_bw_ln_quant_loaded", lambda dev: fake)
    monkeypatch.setattr(bw, "_launch", capture)
    return fake


@pytest.fixture
def triton_bwd(lib, monkeypatch):
    """Replace only the JIT launch. Exercise the actual packing and FP32 reductions."""
    kernel = MagicMock()

    def launch(x, weight, bias, scale, ids, stats, dy, dx, dw, db, ds,
               branch, gate, upstream, dbranch, dg, **meta):
        fw = lib.calls[0][1]
        rows, dim, tokens, batch = fw[-6:-2]
        kernel.__getitem__.assert_called_once_with((rows,))
        assert weight is bias is ids is dw is db is None
        assert meta == dict(D=dim, BLOCK_D=1 << (dim - 1).bit_length(), TOKENS=tokens, RMS=False,
                            WEIGHT_OFFSET=0.0, SCALE_OFFSET=1.0, TOKEN_GATE=False, TANH_GATE=False,
                            num_warps=norm_mod._num_warps(x.device, dim))
        mean, rstd = (lib.tensors[p] for p in fw[-9:-7])
        assert stats.shape == (rows, 2) and stats.dtype == torch.float32 and stats.is_contiguous()
        assert torch.equal(stats[:, 0], rstd) and torch.equal(stats[:, 1], mean)
        assert x.data_ptr() == (fw[5] if gate is not None else fw[0])
        assert dy.dtype == dx.dtype == x.dtype == BF and dy.is_contiguous()
        shape, mod = (batch, tokens, dim), (batch, 1, dim)
        local_dx, local_db, *_ = _backward(
            x.view(shape), dy.view(shape), scale.view(mod), mean, rstd,
            upstream.view(shape) if upstream is not None else None,
            gate.view(mod) if gate is not None else None, None,
        )
        dx.copy_(local_dx.view_as(dx))
        if dbranch is not None:
            assert dbranch.dtype == BF
            dbranch.copy_(local_db.view_as(dbranch))
        if ds is not None:
            assert ds.dtype == torch.float32
            z = (x.float().view(rows, dim) - mean[:, None]) * rstd[:, None]
            ds.copy_(dy.float() * z.view_as(dy))
        if dg is not None:
            assert dg.dtype == torch.float32 and branch.data_ptr() == fw[1]
            dg.copy_(local_dx.view_as(branch) * branch.float())
        else:
            assert branch is None

    kernel.__getitem__.return_value.side_effect = launch
    monkeypatch.setattr(norm_mod, "_norm_mod_bwd_dx", kernel)
    return kernel.__getitem__.return_value


@pytest.mark.parametrize("shape", [(6, 16), (2, 3, 16), (2, 1, 1, 3, 16)])
@pytest.mark.parametrize("mod", [(2, 16), (2, 1, 16), (2, 1, 1, 1, 16)])
def test_layout_and_optional_stores(lib, shape, mod):
    x, branch, gate, scale, shift, *_ = _inputs()
    args = x.view(shape), branch.view(shape), gate.view(mod), scale.view(mod), shift.view(mod)
    out = bw.bw_res_gate_ln_mod_quant_rw_bf16(*args, eps=2e-5)
    assert out.x_next.shape == out.y_bf16.shape == shape
    assert out.q_y.shape == (6, 16) and out.s_y.shape == (6,)
    assert out.mean.shape == out.rstd.shape == (6,)
    assert lib.calls[0][1] == (*(t.data_ptr() for t in (*args, *out)), 6, 16, 3, 2, 2e-5, 1234)
    compact = bw.bw_ln_mod_quant_rw_bf16(out.x_next, args[3], args[4], eps=2e-5, emit_y=False, save_stats=False)
    assert compact.mean is compact.rstd is compact.y_bf16 is None
    assert torch.equal(compact.q_y, out.q_y) and torch.equal(compact.s_y, out.s_y)
    assert lib.calls[1][1][5:8] == (None, None, None)


@pytest.mark.parametrize("residual,train,loss", [
    (False, True, "y"), (False, False, "y"), (True, True, "both"), (True, False, "both"),
    (True, True, "x_next"), (True, False, "x_next"), (True, False, "y"), (True, True, "y"),
])
def test_functions_and_exact_abi(lib, triton_bwd, residual, train, loss):
    x, branch, gate, scale, shift, dy, upstream = _inputs(13)
    if not residual:
        gate = branch = None
    if loss == "y":
        upstream = None
    value, expected_y, expected_grads = _reference(
        x, branch, gate, scale, shift, torch.zeros_like(dy) if loss == "x_next" else dy, upstream,
    )
    shape = (2, 1, 1, 3, 13)
    x = x.view(shape).requires_grad_()
    scale = scale.view(2, 13).requires_grad_(train)
    shift = shift.view(2, 1, 1, 1, 13).requires_grad_(train)
    if residual:
        gate.requires_grad_(train)
        branch = branch.view(shape).requires_grad_()
        x_next, y, q, s = bw.bw_fused_res_gate_ln_mod_quant(x, branch, gate, scale, shift)
        assert x_next.requires_grad and torch.equal(x_next, value.view(shape))
        saved = x_next
    else:
        y, q, s = bw.bw_fused_ln_mod_quant(x, scale, shift)
        saved = x
    assert y.requires_grad and not q.requires_grad and not s.requires_grad
    assert q.grad_fn is s.grad_fn is None
    assert torch.equal(y, expected_y.view(shape))
    eq, es = _quant(expected_y)
    assert torch.equal(eq, q) and torch.equal(es, s)
    if loss == "both":
        torch.autograd.backward((x_next, y), (upstream.view(shape), dy.view(shape)))
    elif loss == "x_next":
        x_next.backward(upstream.view(shape))
    else:
        y.backward(dy.view(shape))
    fname, fw = lib.calls[0]
    assert fname == ("bw_res_gate_ln_mod_quant_rw_bf16" if residual else "bw_ln_mod_quant_rw_bf16")
    assert fw[-6:] == (6, 13, 3, 2, EPS, 1234)
    assert fw[-11:-9] == (q.data_ptr(), s.data_ptr())
    if train:
        assert len(lib.calls) == 1
        triton_bwd.assert_called_once()
        args = triton_bwd.call_args.args
        actual_dy = args[6]
        assert (args[13] is None) == (upstream is None)
        assert (args[15] is not None) == residual
    else:
        triton_bwd.assert_not_called()
        assert len(lib.calls) == 2
        bname, bw_args = lib.calls[1]
        assert bname == "bw_ln_mod_bwd_bf16" and bw_args[-5:] == (6, 13, 3, 2, 1234)
        assert bw_args[0] == saved.data_ptr() and bw_args[2] == scale.data_ptr()
        assert bw_args[3:5] == fw[-9:-7]  # separate mean, rstd
        assert bw_args[5] == (upstream.data_ptr() if upstream is not None else None)
        assert bw_args[6] == (gate.data_ptr() if residual else None)
        assert bw_args[7] is None and bw_args[10:13] == (None, None, None)
        assert (bw_args[9] is not None) == residual
        actual_dy = lib.tensors[bw_args[1]]
    if loss == "x_next":
        assert not actual_dy.any()
    else:
        assert actual_dy.data_ptr() == dy.data_ptr()
    for t, ref in zip((x, branch, scale, shift, gate), expected_grads, strict=True):
        if t is None or not t.requires_grad:
            if t is not None:
                assert t.grad is None
        else:
            assert t.grad.shape == t.shape and t.grad.dtype == BF
            torch.testing.assert_close(t.grad, ref.view_as(t).bfloat16(), rtol=0, atol=0)


def test_shift_none_and_gate_only(lib, triton_bwd):
    x, branch, gate, scale, _, _, _ = _inputs()
    gate.requires_grad_()
    nxt, y, _, _ = bw.bw_fused_res_gate_ln_mod_quant(x, branch, gate, scale)
    y.sum().backward()  # expanded/zero-stride dy
    assert gate.grad is not None and nxt.shape == x.shape
    assert lib.calls[0][1][4] is None
    assert len(lib.calls) == 1
    triton_bwd.assert_called_once()
    args = triton_bwd.call_args.args
    assert args[10] is args[13] is args[14] is None and args[15] is not None


@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("rows", [4200, 4224, 4225, 8400])
def test_frozen_backward_threshold(lib, triton_bwd, monkeypatch, residual, rows):
    stack = Mock(wraps=torch.stack)
    monkeypatch.setattr(torch, "stack", stack)
    # Flat inputs distinguish the total row cutoff from per-sample TOKENS.
    x = torch.randn(rows, 4, dtype=BF, requires_grad=True)
    scale = torch.randn(5 if rows == 4225 else 2, 4, dtype=BF)
    if residual:
        branch = torch.randn_like(x, requires_grad=True)
        _, y, *_ = bw.bw_fused_res_gate_ln_mod_quant(x, branch, torch.ones_like(scale), scale)
    else:
        y, *_ = bw.bw_fused_ln_mod_quant(x, scale)
    stack.assert_not_called()
    y.sum().backward()
    assert x.grad.isfinite().all()
    if residual:
        assert torch.equal(branch.grad, x.grad)
    if rows <= 4224:
        stack.assert_not_called()
        triton_bwd.assert_not_called()
        assert lib.calls[1][0] == "bw_ln_mod_bwd_bf16"
    else:
        stack.assert_called_once()
        triton_bwd.assert_called_once()
        assert len(lib.calls) == 1


@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("trainable", ["scale", "shift"])
def test_single_trainable_modulation_uses_triton(lib, triton_bwd, residual, trainable):
    x, branch, gate, scale, shift, dy, _ = _inputs(13)
    if not residual:
        gate = branch = None
    if trainable == "scale":
        shift = None
    _, _, expected = _reference(x, branch, gate, scale, shift, dy, None)
    param = scale if trainable == "scale" else shift
    param.requires_grad_()
    if residual:
        _, y, *_ = bw.bw_fused_res_gate_ln_mod_quant(x, branch, gate, scale, shift)
    else:
        y, *_ = bw.bw_fused_ln_mod_quant(x, scale, shift)
    y.backward(dy)
    assert len(lib.calls) == 1
    triton_bwd.assert_called_once()
    assert (triton_bwd.call_args.args[10] is not None) == (trainable == "scale")
    assert torch.equal(param.grad, expected[2 if trainable == "scale" else 3].bfloat16())


def test_plain_missing_dy_does_not_launch(lib, triton_bwd):
    ctx = SimpleNamespace(saved_tensors=(None,) * 5)
    assert bw._LayerNormQuant.backward(ctx, None, None, None) == (None,) * 4
    assert not lib.calls
    triton_bwd.assert_not_called()


def test_cpu_rejected_without_compile(monkeypatch):
    monkeypatch.setattr(bw.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected hipcc"))
    monkeypatch.setattr(torch.version, "hip", None)
    assert not bw.bw_ln_quant_enabled()
    with pytest.raises(RuntimeError, match="ROCm"):
        bw.ensure_bw_ln_quant_loaded()
    x, _, _, scale, *_ = _inputs()
    with pytest.raises(ValueError, match="GPU"):
        bw.bw_ln_mod_quant_rw_bf16(x, scale)


def test_device_gate(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    props = SimpleNamespace(gcnArchName="gfx936:sramecc+", warp_size=64)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: props)
    assert bw.bw_ln_quant_enabled() and bw.bw_ln_quant_enabled(0)
    assert not bw.bw_ln_quant_enabled("cpu")
    props.warp_size = 32
    assert not bw.bw_ln_quant_enabled("cuda:1")
    props.warp_size, props.gcnArchName = 64, "gfx942"
    assert not bw.bw_ln_quant_enabled()
    with pytest.raises(RuntimeError, match="gfx936"):
        bw.ensure_bw_ln_quant_loaded()


@pytest.mark.parametrize("shape", [(0, 8), (2, 0), (8,), (2, 1, 3, 8), (2, 2, 1, 1, 8), (2, 8193)])
def test_bad_activation_shapes(lib, shape):
    with pytest.raises(ValueError, match="nonempty"):
        bw.bw_ln_mod_quant_rw_bf16(torch.empty(shape, dtype=BF), torch.empty(2, 8, dtype=BF))


@pytest.mark.parametrize("shape", [(0, 16), (3, 16), (2, 2, 16), (2, 1, 2, 1, 16), (2, 1, 1, 16), (2, 15)])
def test_bad_modulation_shapes(lib, shape):
    x, *_ = _inputs()
    with pytest.raises(ValueError, match="scale|batch"):
        bw.bw_ln_mod_quant_rw_bf16(x, torch.empty(shape, dtype=BF))


def test_batch_and_int32_bounds(lib):
    x, _, _, scale, *_ = _inputs()
    with pytest.raises(ValueError, match="batch"):
        bw.bw_ln_mod_quant_rw_bf16(x.view(6, 16)[:-1], scale)
    for a, b in ((x[:1, :1].expand(2**31, 1, 16), scale), (x, scale[:1].expand(2**31, 1, 16))):
        with pytest.raises(ValueError, match="int32"):
            bw.bw_ln_mod_quant_rw_bf16(a, b)


@pytest.mark.parametrize("eps", [0, -1, float("nan"), float("inf"), 1e40, 1e-60, True, "1e-6"])
def test_bad_eps(lib, eps):
    x, _, _, scale, *_ = _inputs()
    with pytest.raises(ValueError, match="eps"):
        bw.bw_ln_mod_quant_rw_bf16(x, scale, eps=eps)


def _unaligned(t):
    return torch.zeros(t.numel() + 1, dtype=t.dtype)[1:].view_as(t)


@pytest.mark.parametrize("arg", ["x", "branch", "gate", "scale", "shift", "dy", "dx_next", "mean", "rstd"])
def test_bad_tensor_contracts(lib, arg):
    x, branch, gate, scale, shift, dy, upstream = _inputs()
    kwargs = dict(x=x, branch=branch, gate=gate, scale=scale, shift=shift, dy=dy,
                  dx_next=upstream, mean=torch.zeros(6), rstd=torch.ones(6))
    t = kwargs[arg]
    invalid = [t.double(), t._neg_view(), t.to("meta"), torch.empty((*t.shape, 2), dtype=t.dtype)[..., 0]]
    if t.dtype == BF:
        invalid.append(_unaligned(t))
    if arg not in ("x", "scale"):
        invalid.append(t[:1])
    for bad in invalid:
        with pytest.raises(ValueError, match=arg):
            bw.bw_ln_mod_bwd_bf16(**{**kwargs, arg: bad})
    assert not lib.calls


def test_quant_buffer_alignment(lib, monkeypatch):
    x, _, _, scale, *_ = _inputs()
    q = _unaligned(torch.empty(6, 16, dtype=torch.int8))
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: q)
    with pytest.raises(ValueError, match="q_y must be 8-byte aligned"):
        bw.bw_ln_mod_quant_rw_bf16(x, scale)
    assert not lib.calls


def test_spatial_tokens_and_dense_upstream(lib):
    x, _, _, scale, _, dy, _ = _inputs()
    x = x.repeat(1, 2, 1).view(2, 1, 2, 3, 16).requires_grad_()
    y, q, s = bw.bw_fused_ln_mod_quant(x, scale)
    assert y.shape == x.shape and q.shape == (12, 16) and s.shape == (12,)
    assert lib.calls[0][1][-6:-2] == (12, 16, 6, 2)
    upstream = _unaligned(x)
    upstream.copy_(dy.repeat(1, 2, 1).view_as(x))
    y.backward(upstream._neg_view())
    dy_ptr = lib.calls[1][1][1]
    assert dy_ptr % 16 == 0 and torch.equal(lib.tensors[dy_ptr], -upstream)
    assert x.grad.shape == x.shape


def test_scalar_alignment_flags_and_error_propagation(lib):
    x, branch, gate, scale, shift, dy, _ = _inputs(13)
    out = bw.bw_ln_mod_quant_rw_bf16(_unaligned(x), _unaligned(scale))
    assert out.q_y.shape == (6, 13)
    with pytest.raises(ValueError, match="bool"):
        bw.bw_ln_mod_quant_rw_bf16(x, scale, save_stats=1)
    with pytest.raises(ValueError, match="branch"):
        bw.bw_res_gate_ln_mod_quant_rw_bf16(x, branch.float(), gate, scale)
    with pytest.raises(ValueError, match="gate"):
        bw.bw_res_gate_ln_mod_quant_rw_bf16(x, branch, gate._neg_view(), scale)
    args = x, dy, scale, out.mean, out.rstd
    for kwargs in (dict(need_shift_grad=True), dict(need_branch_grad=True), dict(branch=branch),
                   dict(need_gate_grad=True), dict(gate=gate, need_gate_grad=True), dict(need_scale_grad=1)):
        with pytest.raises(ValueError, match="shift|branch|gate|scale"):
            bw.bw_ln_mod_bwd_bf16(*args, **kwargs)
    lib.rc = 77
    with pytest.raises(RuntimeError, match="HIP error 77"):
        bw.bw_ln_mod_quant_rw_bf16(x, scale, shift)


def test_hip_abi_and_centered_math():
    src = bw._SRC.read_text()
    symbols = re.findall(r'extern "C" int (bw_\w+)\(([^)]*)\)', src)
    assert len(symbols) == 3 and dict(symbols).keys() == bw._SIGNATURES.keys()
    for name, args in symbols:
        ptrs, floats = bw._SIGNATURES[name]
        assert args.count("*") == ptrs
        assert len(args.split(",")) == ptrs + 4 + floats + 1
        assert "int rows, int dim, int tokens, int batch" in args and args.endswith("hipStream_t stream")
    assert "RMS" not in src and "float(x.v[j]) - mean" in src
    assert "centered[j] * centered[j]" in src and "g[j] - sum_g - xhat[j] * sum_gx" in src
    assert "reduce<false, true>" in src and src.count("__syncthreads()") == 1
    assert "if constexpr (Train)" in src and src.count("atomicAdd(") == 3
    assert "y.v[j] = rne(" in src and "rintf(float(y.v[j]) * multiplier)" in src
    assert "127.0f / amax : 0.0f" in src and "amax / 127.0f : 0.0f" in src
    assert "uint4" in src and "uint2" in src and ctypes.sizeof(ctypes.c_int) == 4
