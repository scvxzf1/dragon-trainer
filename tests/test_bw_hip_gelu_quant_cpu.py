"""CPU contract checks only. The HIP arithmetic is validated by the BW benchmark."""
from __future__ import annotations

import ctypes
import re
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from library.ops import bw_hip_gelu_quant as bw

BF = torch.bfloat16


def _reference(x):
    xf = x.float()
    y = (0.5 * xf * (1.0 + torch.erf(xf * 0.70710678118654752440))).to(BF)
    values = y.float().view(-1, x.shape[-1])
    peak = values.abs().amax(dim=1)
    scale = torch.where(peak > 0, peak / 127.0, 0.0)
    inv_s = torch.where(peak > 0, torch.full_like(peak, 127.0) / peak, 0.0)
    q = (values * inv_s[:, None]).round().clamp(-127, 127).to(torch.int8)
    return q, scale, y


def _reference_dx(x, dy):
    xf = x.float()
    cdf = 0.5 * (1.0 + torch.erf(xf * 0.70710678118654752440))
    pdf = 0.39894228040143267794 * torch.exp(-0.5 * xf * xf)
    derivative = torch.where(xf.abs() > 15, (xf > 0).float(), cdf + xf * pdf)
    return (dy.float() * derivative).to(BF)


def test_exact_reference_rounds_before_peak_and_quantization():
    x = torch.tensor([
        [0] * 7,
        [-2, -1, -0.75, -0.5, -0.125, -20, -0.25],
        [1, 2, -1, -2, 0.25, 0.5, 0.75],
        [127, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5],
        [1e30, -1e30, -16, -42, 0, 16, 33],
        [1e-20, -1e-20, 0, 0, 0, 0, 0],
    ], dtype=BF)
    q, s, y = _reference(x)
    assert torch.equal(y, F.gelu(x, approximate="none"))
    assert q.dtype == torch.int8 and s.dtype == torch.float32
    assert s[0] == 0 and not q[0].any()
    assert s[1] == torch.tensor(0.169921875) / 127
    # Without the BF16 round trip the second entry would be -119.
    assert q[1].tolist() == [-34, -118, -127, -115, -42, 0, -75]
    assert q[2].tolist() == [55, 127, -10, -3, 10, 22, 38]
    assert s[2] == torch.tensor(1.953125) / 127
    assert q[3].tolist() == [127, 4, 6, 6, 8, 8, 10]
    assert q[4].tolist() == [127, 0, 0, 0, 0, 0, 0]
    assert 0 < s[5] < 1e-20 and q[5, :2].tolist() == [127, -127]


def test_exact_backward_reference_and_tails():
    x = torch.tensor([[-20, -2, -1, 0, 1, 2, 20]], dtype=BF, requires_grad=True)
    dy = torch.tensor([[2, -1, 1, 4, -1, 3, 0.5]], dtype=BF)
    (dx,) = torch.autograd.grad(F.gelu(x, approximate="none"), x, dy)
    assert torch.equal(dx, _reference_dx(x.detach(), dy))
    tails = torch.tensor([[-torch.inf, -1e30, 0, 1e30, torch.inf]], dtype=BF)
    assert _reference_dx(tails, torch.full_like(tails, 2)).tolist() == [[0, 0, 1, 2, 2]]


def test_source_and_toolchain_contract():
    src = bw._SRC.read_text(encoding="utf-8")
    for name in ("bw_gelu_quant_rw_bf16", "bw_gelu_bwd_bf16"):
        assert f'extern "C" int {name}(' in src
    assert "erff(" in src and "expf(" in src and "tanh" not in src
    assert "__shfl_xor" in src and src.count("__syncthreads()") == 1
    assert "0x7fffu" in src and "rintf(" in src
    assert "--offload-arch=gfx936" in bw._FLAGS
    for forbidden in ("hcu-mmop4-insts", "moss", "situ"):
        assert forbidden not in (src + " ".join(bw._FLAGS)).lower()


def test_probe_and_cached_library_recheck_device(monkeypatch):
    props = SimpleNamespace(gcnArchName="gfx936:sramecc+:xnack-", warp_size=64)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    monkeypatch.setattr(bw.sys, "platform", "linux")
    load = Mock()
    monkeypatch.setattr(bw, "_load_library", load)
    monkeypatch.setattr(bw, "_LIB", None)
    assert not bw.bw_gelu_quant_enabled(torch.device("cpu"))
    assert bw.bw_gelu_quant_enabled()
    load.assert_not_called()
    assert bw.ensure_bw_gelu_quant_loaded(0) is bw.ensure_bw_gelu_quant_loaded(torch.device("cuda:0"))
    load.assert_called_once_with()
    props.warp_size = 32
    with pytest.raises(RuntimeError, match="Wave64"):
        bw.ensure_bw_gelu_quant_loaded(0)
    props.warp_size = 64
    props.gcnArchName = "gfx9360"
    assert not bw.bw_gelu_quant_enabled(0)
    props.gcnArchName = "gfx936"
    monkeypatch.setattr(bw.sys, "platform", "win32")
    assert not bw.bw_gelu_quant_enabled(0)
    monkeypatch.setattr(bw.sys, "platform", "linux")
    monkeypatch.setattr(torch.version, "hip", None)
    assert not bw.bw_gelu_quant_enabled(0)


def test_lazy_cache_key_and_abi(monkeypatch, tmp_path):
    from library.quantization import _jetfire_hip_ops as jetfire

    monkeypatch.setattr(jetfire, "_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(jetfire, "_find_hipcc", lambda: bw.sys.executable)
    commands = []

    def fake_compile(cmd, **kwargs):
        commands.append(cmd)
        output = Path(cmd[-1])
        assert output.parent.parent == tmp_path and not (tmp_path / output.name).exists()
        output.write_bytes(b"cpu-test")

    monkeypatch.setattr(bw.subprocess, "run", fake_compile)
    library = Mock()
    monkeypatch.setattr(ctypes, "CDLL", lambda path: library)
    assert bw._load_library() is bw._load_library() is library
    assert len(commands) == 1
    (binary,) = tmp_path.iterdir()
    assert re.fullmatch(r"bw_gelu_quant_gfx936_[0-9a-f]{20}\.so", binary.name)
    assert binary.read_bytes() == b"cpu-test"
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    assert library.bw_gelu_quant_rw_bf16.argtypes == [ptr] * 4 + [integer] * 3 + [ptr]
    assert library.bw_gelu_bwd_bf16.argtypes == [ptr] * 3 + [integer] * 2 + [ptr]
    assert library.bw_gelu_quant_rw_bf16.restype is library.bw_gelu_bwd_bf16.restype is integer


def _backward(x):
    return bw.bw_gelu_bwd_bf16(x, x)


@pytest.mark.parametrize("call", [bw.bw_gelu_quant_rw_bf16, bw.bw_fused_gelu_quant, _backward])
def test_reject_invalid_inputs_before_launch(call):
    x = torch.ones((2, 3), dtype=BF)
    with pytest.raises(TypeError, match="bfloat16"):
        call(x.float())
    for shape in [(), (3,), (3, 0)]:
        with pytest.raises(ValueError, match="ndim"):
            call(torch.empty(shape, dtype=BF))
    with pytest.raises(ValueError, match="contiguous"):
        call(x.T)
    with pytest.raises(ValueError, match="negative"):
        call(torch._neg_view(x))
    for shape in [(2, 2**30, 1), (0, 2**31)]:
        with pytest.raises(ValueError, match="int32"):
            call(torch.empty(shape, dtype=BF, device="meta"))
    with pytest.raises(RuntimeError, match="ROCm/DTK"):
        call(x)


def test_reject_bad_options_and_raw_grad():
    x = torch.ones((2, 3), dtype=BF)
    for threads in (0, 128, 1024, 256.0, True):
        with pytest.raises(ValueError, match="threads"):
            bw.bw_gelu_quant_rw_bf16(x, threads=threads)
    with pytest.raises(ValueError, match="emit_y"):
        bw.bw_gelu_quant_rw_bf16(x, emit_y=1)
    with pytest.raises(RuntimeError, match="forward-only"):
        bw.bw_gelu_quant_rw_bf16(x.requires_grad_())


def test_backward_rejects_invalid_cotangent():
    x = torch.ones((2, 3), dtype=BF)
    with pytest.raises(TypeError, match="bfloat16"):
        bw.bw_gelu_bwd_bf16(x, x.float())
    with pytest.raises(ValueError, match="shape"):
        bw.bw_gelu_bwd_bf16(x, x.view(3, 2))
    with pytest.raises(ValueError, match="device"):
        bw.bw_gelu_bwd_bf16(x, x.to("meta"))
    with pytest.raises(ValueError, match="contiguous"):
        bw.bw_gelu_bwd_bf16(x, x.T.contiguous().T)
    with pytest.raises(ValueError, match="negative"):
        bw.bw_gelu_bwd_bf16(x, torch._neg_view(x))


@pytest.fixture
def fake_lib(monkeypatch):
    # Keep the tensors alive and route their actual CPU addresses to a fake ABI.
    # Never dereference a raw pointer if the wrapper swaps two arguments.
    buffers = {}
    data_ptr = torch.Tensor.data_ptr

    def register(t):
        ptr = data_ptr(t)
        buffers[ptr] = t
        return ptr

    def forward(x, q, s, y, rows, k, threads, stream):
        codes, scales, rounded = _reference(buffers[x])
        buffers[q].copy_(codes)
        buffers[s].copy_(scales)
        if y is not None:
            buffers[y].copy_(rounded)
        return 0

    def backward(x, dy, dx, rows, k, stream):
        assert buffers[dy].is_contiguous() and not buffers[dy].is_neg()
        buffers[dx].copy_(_reference_dx(buffers[x], buffers[dy]))
        return 0

    lib = SimpleNamespace(bw_gelu_quant_rw_bf16=Mock(side_effect=forward), bw_gelu_bwd_bf16=Mock(side_effect=backward))
    monkeypatch.setattr(torch.Tensor, "data_ptr", register)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=1234))
    monkeypatch.setattr(bw, "ensure_bw_gelu_quant_loaded", lambda device: lib)
    return lib


def test_autograd_5d_and_abi(fake_lib, monkeypatch):
    x = torch.linspace(-3, 3, 2 * 1 * 3 * 4 * 7, dtype=BF).view(2, 1, 3, 4, 7).requires_grad_()
    y, q, s = bw.bw_fused_gelu_quant(x)
    assert y.shape == x.shape and y.dtype == BF and y.requires_grad
    assert q.shape == (24, 7) and q.dtype == torch.int8 and not q.requires_grad
    assert s.shape == (24,) and s.dtype == torch.float32 and not s.requires_grad
    assert q.grad_fn is s.grad_fn is None
    fake_lib.bw_gelu_quant_rw_bf16.assert_called_once_with(
        x.data_ptr(), q.data_ptr(), s.data_ptr(), y.data_ptr(), 24, 7, 256, 1234,
    )
    for actual, expected in zip((q, s, y), _reference(x.detach()), strict=True):
        assert torch.equal(actual, expected)

    dy = torch._neg_view(torch.arange(7, dtype=BF).expand_as(y))
    (expected_dx,) = torch.autograd.grad(F.gelu(x, approximate="none"), x, dy)
    backward = Mock(wraps=torch.ops.aten.gelu_backward.default)
    monkeypatch.setattr(torch.ops.aten.gelu_backward, "default", backward)
    (dx,) = torch.autograd.grad(y, x, dy)
    assert dx.shape == x.shape and dx.dtype == BF
    assert torch.equal(dx, expected_dx)
    backward.assert_called_once_with(dy, x, approximate="none")
    fake_lib.bw_gelu_bwd_bf16.assert_not_called()


def test_raw_hip_backward_abi_for_benchmark(fake_lib):
    x = torch.linspace(-3, 3, 24 * 7, dtype=BF).view(24, 7)
    dy = torch.ones_like(x)
    dx = bw.bw_gelu_bwd_bf16(x, dy)
    assert torch.equal(dx, _reference_dx(x, dy))
    fake_lib.bw_gelu_bwd_bf16.assert_called_once_with(x.data_ptr(), dy.data_ptr(), dx.data_ptr(), 24, 7, 1234)


def test_no_grad_quant_only_and_missing_dy(fake_lib):
    x = torch.tensor([[0, -0.5, 1], [0, 0, 0]], dtype=BF, requires_grad=True)
    with torch.no_grad():
        q, s, y = bw.bw_gelu_quant_rw_bf16(x, emit_y=False, threads=512)
    assert y is None
    fake_lib.bw_gelu_quant_rw_bf16.assert_called_once_with(
        x.data_ptr(), q.data_ptr(), s.data_ptr(), None, 2, 3, 512, 1234,
    )
    q_ref, s_ref, _ = _reference(x.detach())
    assert torch.equal(q, q_ref) and torch.equal(s, s_ref)
    assert bw._BWGeluQuantFn.backward(None, None, None, None) is None
    fake_lib.bw_gelu_bwd_bf16.assert_not_called()


def test_empty_rows_skip_both_launches(fake_lib):
    x = torch.empty((2, 0, 7), dtype=BF, requires_grad=True)
    y, q, s = bw.bw_fused_gelu_quant(x)
    assert y.shape == x.shape and q.shape == (0, 7) and s.shape == (0,)
    y.sum().backward()
    assert x.grad.shape == x.shape
    fake_lib.bw_gelu_quant_rw_bf16.assert_not_called()
    fake_lib.bw_gelu_bwd_bf16.assert_not_called()


def test_propagates_hip_errors(fake_lib):
    x = torch.ones((2, 3), dtype=BF)
    fake_lib.bw_gelu_quant_rw_bf16.side_effect = lambda *args: 17
    fake_lib.bw_gelu_bwd_bf16.side_effect = lambda *args: 23
    with pytest.raises(RuntimeError, match="HIP error 17"):
        bw.bw_gelu_quant_rw_bf16(x)
    with pytest.raises(RuntimeError, match="HIP error 23"):
        bw.bw_gelu_bwd_bf16(x, x)
