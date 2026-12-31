"""Offline contract checks for production SM75 FA2 backward integration."""
from __future__ import annotations

import logging
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from library.models.moss_image import sm75_fa2_bwd

REPO = Path(__file__).resolve().parent.parent
CU_SOURCE = REPO / "library/models/moss_image/csrc/sm75_fa2_bwd.cu"


def test_source_invariants():
    text = CU_SOURCE.read_text(encoding="utf-8")
    assert "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32" in text
    assert "ldmatrix.sync.aligned.m8n8.x4" in text
    assert "ex2.approx.ftz.f32" in text
    assert "atomicAdd" not in text
    assert "extern \"C\" int sm75_fa2_bwd_launch(" in text
    assert "lse_stride_h < S" in text
    assert "uint64_t(lse_stride_h) > INT64_MAX / sizeof(float)" in text
    assert "int64_t(bh) * lse_stride_h" in text
    assert "Group16" not in text and "struct V2" not in text
    assert "2 * MATRIX + (KV ? 2 : 1) * WEIGHTS" in text
    pack = text.split("void pack16(")[1].split("void update64(")[0]
    before_pack = pack.split("__floats2half2_rn")[0]
    assert "boosted ? sm_scale * ds_gain : sm_scale" in before_pack
    assert " - d) * scale;" in before_pack and "constexpr float ds_gain = 32.f;" in text
    assert "if (boosted) undo_gain(dg);" in text and "undo_gain(dval)" not in text
    assert "sm_scale" not in text.split("void store_stripe(")[1]


@pytest.mark.parametrize("magnitude", [1024.0, 1e-4])
def test_pack_ds_before_half_rounding(magnitude):
    # Equal logits, opposite V rows and delta=0 give |unscaled dS|=65536 for dO=1024.
    q = torch.ones(2, 128)
    k = torch.tensor([[1., -1.], [-1., 1.]]).repeat(1, 64)
    v = torch.stack((q[0], -q[0]))
    do = torch.full_like(q, magnitude).half().float()
    scale = 128 ** -0.5
    prob = (q @ k.T * scale).softmax(-1)
    delta = ((prob @ v).half().float() * do).sum(-1, keepdim=True)
    ds = prob * (do @ v.T - delta)
    if magnitude == 1024:
        assert ds.half().isinf().all()
    gain = 32 if do.abs().max() < 2**-10 else 1
    packed = (ds * scale * gain).half().float() / gain
    assert packed.isfinite().all() and packed.ne(0).all()
    actual = (packed @ k, packed.T @ q, prob.half().float().T @ do)
    ref = (ds @ k * scale, ds.T @ q * scale, prob.T @ do)
    for grad, expected in zip(actual, ref, strict=True):
        torch.testing.assert_close(grad.half().float(), expected, rtol=1e-3, atol=0)


def test_long_row_small_gradient_pack_precision():
    # dK is rounded to FP16 only after accumulating all 4200 query rows.
    rng = torch.Generator().manual_seed(47)
    q, k, v = (torch.randn(4200, 128, generator=rng).half().float() for _ in range(3))
    do = (torch.randn(4200, 128, generator=rng) * 1e-4).half().float()
    assert do.abs().max() < 2**-10
    scale = 128 ** -0.5
    dk, ref_dk = torch.zeros_like(k), torch.zeros_like(k)
    dq, ref_dq = [], []
    for qt, dt in zip(q.split(64), do.split(64), strict=True):
        p = (qt @ k.T * scale).softmax(-1)
        delta = ((p @ v).half().float() * dt).sum(-1, keepdim=True)
        ds = p * (dt @ v.T - delta) * scale
        packed = (ds * 32).half().float() / 32
        dq.append(packed @ k)
        ref_dq.append(ds @ k)
        dk.add_(packed.T @ qt)
        ref_dk.add_(ds.T @ qt)
        for grad, ref in ((packed, ds), (dq[-1], ref_dq[-1]), (dk, ref_dk)):
            assert (grad - ref).norm() < 0.015 * ref.norm()
    for grad, ref in ((torch.cat(dq), torch.cat(ref_dq)), (dk, ref_dk)):
        assert (grad.half().float() - ref).norm() < 0.02 * ref.norm()


def test_packed_dout_threshold_and_gain_transition():
    # Exhaust both lanes, including both signs, subnormals, infinities and NaNs.
    bits = torch.arange(65536)
    for shift in (0, 16):
        flags = ((bits << shift) & 0x7fff7fff) + 0x6c006c00
        large = (flags & 0x80008000) != 0
        assert torch.equal(large, ~bits.short().view(torch.float16).abs().lt(2**-10))
    # Streaming dK switches once, preserving earlier small contributions in FP32.
    acc = torch.zeros(2)
    gain = 32
    for magnitude, ds in ((1e-4, [1e-7, 0.]), (1024., [0., 4096.]), (1e-4, [1e-4, 0.])):
        if gain != 1 and magnitude >= 2**-10:
            acc /= gain
            gain = 1
        acc += (torch.tensor(ds) * gain).half().float()
    torch.testing.assert_close(acc, torch.tensor([1.001e-4, 4096.]), rtol=3e-4, atol=0)


def test_can_use_rejects_cpu_and_kill_switch(monkeypatch):
    q = torch.zeros(1, 64, 24, 128, dtype=torch.float16)
    lse = torch.zeros(1, 24, 64, dtype=torch.float32)
    assert sm75_fa2_bwd.can_use_sm75_fa2_bwd(q, q, q, q, lse, q) is False
    with pytest.raises(ValueError, match="CUDA"):
        sm75_fa2_bwd.sm75_fa2_bwd(q, q, q, q, q, lse)
    monkeypatch.setenv("DRAGON_SM75_FA2_BWD", "0")
    assert sm75_fa2_bwd.can_use_sm75_fa2_bwd(q, q, q, q, lse, q) is False


class _CudaMetadata(torch.Tensor):
    """Keep real CPU storage, alignment and strides while exercising the ctypes boundary."""

    @property
    def device(self):
        return torch.device("cuda:1")

    @property
    def is_cuda(self):
        return True


@pytest.fixture
def sm75_inputs(monkeypatch):
    monkeypatch.setenv("DRAGON_SM75_FA2_BWD", "1")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    lib = SimpleNamespace(sm75_fa2_bwd_launch=Mock(return_value=0))
    monkeypatch.setattr(sm75_fa2_bwd, "_build_or_load_lib", Mock(return_value=lib))
    q = torch.empty(2, 31, 1, 128, dtype=torch.float16).as_subclass(_CudaMetadata)
    lse = torch.empty_strided((2, 1, 32), (32, 64, 1)).as_subclass(_CudaMetadata)
    return [q, q, q, q, lse, q]


def test_sm75_switch_and_capability(monkeypatch, sm75_inputs):
    for flag, expected in (("1", True), ("0", False), ("1", True)):
        monkeypatch.setenv("DRAGON_SM75_FA2_BWD", flag)
        assert sm75_fa2_bwd.can_use_sm75_fa2_bwd(*sm75_inputs) is expected
    assert sm75_fa2_bwd._build_or_load_lib.call_count == 2
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    assert not sm75_fa2_bwd.can_use_sm75_fa2_bwd(*sm75_inputs)
    with pytest.raises(ValueError, match="capability"):
        sm75_fa2_bwd.sm75_fa2_bwd(sm75_inputs[-1], *sm75_inputs[:-1])


def _offset_like(tensor, elements):
    return torch.empty(tensor.numel() + elements, dtype=tensor.dtype)[elements:].view(
        tensor.shape
    ).as_subclass(_CudaMetadata)


def test_singleton_lse_and_device_guard(monkeypatch, sm75_inputs):
    q, k, v, out, lse, dout = sm75_inputs
    assert lse.is_contiguous() and lse.stride() == (32, 64, 1)
    out = _offset_like(out, 2)
    assert out.data_ptr() % 16 == 4
    assert sm75_fa2_bwd.can_use_sm75_fa2_bwd(q, k, v, out, lse, dout)
    events = []

    @contextmanager
    def guard(device):
        assert device == q.device
        events.append("enter")
        yield
        events.append("exit")

    def current_stream(device):
        assert device == q.device
        events.append("stream")
        return SimpleNamespace(cuda_stream=123)

    def launch(*args):
        events.append("launch")
        assert args[3] == out.data_ptr() and args[5] == lse.data_ptr()
        assert args[-5:] == (2, 31, 1, 32, 123)
        return 0

    monkeypatch.setattr(torch.cuda, "device", guard)
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda shape, device, dtype: empty(shape, dtype=dtype))
    sm75_fa2_bwd._build_or_load_lib.return_value.sm75_fa2_bwd_launch.side_effect = launch
    grads = sm75_fa2_bwd.sm75_fa2_bwd(dout, q, k, v, out, lse)
    assert len(grads) == 3 and all(g.shape == q.shape for g in grads)
    assert events == ["enter", "stream", "launch", "exit"]


@pytest.mark.parametrize("index,invalid", [
    (0, lambda x: x.flatten(2)), (0, lambda x: x[..., :64]), (0, lambda x: x[:, :0]),
    (0, lambda x: x[:1].expand(65536, -1, -1, -1)),
    (0, lambda x: x[:, :1].expand(-1, 2**31 - 64, -1, -1)),
    (1, lambda x: x[:1]), (2, lambda x: x.float()), (3, lambda x: x.as_subclass(torch.Tensor)),
    (5, lambda x: x.transpose(0, 1).contiguous().transpose(0, 1)),
    (4, lambda x: x.half()), (4, lambda x: x.squeeze(1)), (4, lambda x: x[:1]),
    (4, lambda x: x[:, :, :30].contiguous()), (4, lambda x: x[:, :, :31]),
    (4, lambda x: x.as_subclass(torch.Tensor)), (3, lambda x: _offset_like(x, 1)),
    *((index, lambda x: _offset_like(x, 2)) for index in (0, 1, 2, 5)),
])
def test_shared_contract_prevents_launch(sm75_inputs, index, invalid):
    sm75_inputs[index] = invalid(sm75_inputs[index])
    assert sm75_fa2_bwd.can_use_sm75_fa2_bwd(*sm75_inputs) is False
    with pytest.raises(ValueError, match="BSHD|contiguous FP16|contiguous FP32"):
        sm75_fa2_bwd.sm75_fa2_bwd(sm75_inputs[-1], *sm75_inputs[:-1])
    sm75_fa2_bwd._build_or_load_lib.assert_not_called()


@pytest.fixture
def toolchain(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(sm75_fa2_bwd, "_CONDA_CUDA128", tmp_path)
    nvcc = tmp_path / "nvcc"
    nvcc.write_text("compiler")
    nvcc.chmod(0o700)
    return nvcc


def test_build_key_and_cached_source(toolchain, monkeypatch):
    ccbin = toolchain.with_name("x86_64-conda-linux-gnu-g++")
    ccbin.touch()
    assert sm75_fa2_bwd._find_nvcc_and_ccbin() == (str(toolchain), None)
    ccbin.chmod(0o700)
    assert sm75_fa2_bwd._find_nvcc_and_ccbin() == (str(toolchain), str(ccbin))
    source = toolchain.with_suffix(".cu")
    source.write_text("first")
    monkeypatch.setattr(sm75_fa2_bwd, "_SOURCE", source)
    read = Mock(wraps=source.read_bytes)
    monkeypatch.setattr(Path, "read_bytes", lambda self: read())
    version = Mock(return_value=SimpleNamespace(stdout="v1"))
    monkeypatch.setattr(subprocess, "run", version)
    key = sm75_fa2_bwd._build_key
    args = (str(toolchain), str(ccbin))
    original = key(*args)
    assert key(*args) == original
    read.assert_called_once()
    version.assert_called_once()
    assert key(args[0], None) != original
    other = toolchain.with_name("nvcc2")
    other.touch()
    assert key(str(other), args[1]) != original
    version.return_value.stdout = "v2"
    toolchain.write_text("new compiler")
    changed = key(*args)
    assert changed != original
    source.write_text("second")
    edited = key(*args)
    assert edited != changed and read.call_count == 2
    monkeypatch.setattr(sm75_fa2_bwd, "_FLAGS", ("-O2",))
    assert key(*args) != edited


def test_concurrent_compile_and_retry(toolchain, monkeypatch, caplog):
    attempts = []
    start = threading.Barrier(6)
    lib = object()

    def run(cmd, **kwargs):
        if "--version" in cmd:
            return SimpleNamespace(stdout="v1")
        tmp = Path(cmd[-1])
        attempts.append(tmp)
        assert tmp.is_file() and tmp.name.endswith(".tmp.so")
        tmp.write_bytes(b"partial")
        if len(attempts) == 1:
            raise subprocess.CalledProcessError(1, cmd, stderr="transient compiler diagnostic")
        tmp.write_bytes(b"complete")
        return SimpleNamespace(stderr="")

    def load(path):
        assert path.read_bytes() == b"complete" and not path.name.endswith(".tmp.so")
        return lib

    def worker():
        start.wait(timeout=5)
        return sm75_fa2_bwd._build_or_load_lib()

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(sm75_fa2_bwd, "_load_lib", load)
    assert sm75_fa2_bwd._build_or_load_lib() is None
    assert "transient compiler diagnostic" in caplog.text
    assert not attempts[0].exists()
    with ThreadPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(lambda _: worker(), range(6))) == [lib] * 6
    assert len(attempts) == 2 and attempts[0] != attempts[1]
    assert not attempts[1].exists()
    assert sm75_fa2_bwd._build_or_load_lib() is lib


def test_repeated_build_failure_expires(toolchain, monkeypatch):
    clock = Mock(return_value=100.0)
    monkeypatch.setattr(sm75_fa2_bwd, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(sm75_fa2_bwd, "_nvcc_version", lambda *args: "v1")
    compile_lib = Mock(side_effect=[OSError("busy"), OSError("busy"), None])
    monkeypatch.setattr(sm75_fa2_bwd, "_compile", compile_lib)
    lib = object()
    monkeypatch.setattr(sm75_fa2_bwd, "_load_lib", lambda path: lib)
    for _ in range(5):
        assert sm75_fa2_bwd._build_or_load_lib() is None
    assert compile_lib.call_count == 2
    clock.return_value += 31
    assert sm75_fa2_bwd._build_or_load_lib() is lib


@pytest.mark.skipif(sm75_fa2_bwd._find_nvcc_and_ccbin() is None, reason="nvcc unavailable")
def test_nvcc_compiles_cleanly_for_sm75(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    caplog.set_level(logging.WARNING)
    lib = sm75_fa2_bwd._build_or_load_lib()
    assert lib is not None
    assert hasattr(lib, "sm75_fa2_bwd_launch")
    assert Path(lib._name).parent == tmp_path / "dragon_trainer"
    assert "#177-D" not in caplog.text
