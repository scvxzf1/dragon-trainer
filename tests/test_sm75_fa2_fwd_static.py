"""Offline SM75 FA2 forward contracts and numerical coverage on real SM75."""
from __future__ import annotations

import math
import os
import random
import re
import struct
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from library.models.moss_image import sm75_fa2_bwd
from library.models.moss_image import sm75_fa2_fwd as fwd

VARIANTS = range(4)
SEQUENCES = (1, 7, 31, 63, 64, 65, 127, 129, 513)
SCALE = 128 ** -0.5


def test_source_invariants():
    source = fwd._SOURCE.read_text(encoding="utf-8")
    for op in (
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32",
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16",
        "ex2.approx.ftz.f32", "__floats2half2_rn", "0.08838834764831844f",
        "sm_scale * log2e", "0.6931471805599453f", "log2f(l)", "-CUDART_INF_F",
        'extern "C" int sm75_fa2_fwd_launch(', "int64_t(bh) * S", "INT_MAX - 64",
        "uint4", "keys.fetch(", "values.publish(", "col ^ ((row & 7) * 8)",
        "mma(out[d+n], p[j].a[0], p[j].a[1], b.x[n])",
    ):
        assert op in source
    assert "atomic" not in source.lower()
    assert not re.search(r"#include.*(?:torch|ATen|c10)", source)
    for variant, threads in enumerate((128, 256, 256, 128)):
        assert f"case {variant}: fa2_fwd<{variant}><<<grid, {threads}, 0, stream>>>" in source


# Scalar Python model. Load the register pairs from actual swizzled addresses
# before independently applying the m16n8k8 operand rules. No tensor matmuls.
def _half(x):
    return struct.unpack("e", struct.pack("e", x))[0]


def _swizzle(r, d):
    return 128 * r + (d ^ ((r & 7) * 8))


def _stage(matrix, rows, threads):
    smem = [None] * (rows * 128)
    for tid in range(threads):
        for i in range(rows * 16 // threads):
            r, d = tid // 16 + i * (threads // 16), (tid % 16) * 8
            addr = _swizzle(r, d)
            smem[addr:addr+8] = matrix[r][d:d+8] if r < len(matrix) else [0.] * 8
    assert None not in smem
    return smem


def _load4(smem, row, col, trans=False):
    # Every group of eight address-supplying lanes selects one 8x8 matrix.
    addresses = [
        _swizzle(row + lane % 8, col + (lane // 8) * 8) if trans else
        _swizzle(row + lane % 16, col + (lane // 16) * 8)
        for lane in range(32)
    ]
    regs = []
    for reg in range(4):
        base = addresses[8*reg:8*reg+8]
        assert sorted(addr // 8 % 8 for addr in base) == list(range(8))
        pairs = []
        for lane in range(32):
            g, t = divmod(lane, 4)
            if trans:
                pairs.append((smem[base[2*t] + g], smem[base[2*t+1] + g]))
            else:
                pairs.append((smem[base[g] + 2*t], smem[base[g] + 2*t+1]))
        regs.append(pairs)
    return regs


def _mma(c, a0, a1, b):
    # Lane 4*g+t owns C[g or g+8, 2*t or 2*t+1]. A's lane group
    # supplies a row, B's lane group a column, each lane two k elements.
    for lane in range(32):
        g, t = divmod(lane, 4)
        for i in range(4):
            a = a0 if i < 2 else a1
            col = 2*t + i % 2
            c[lane][i] += sum(
                a[4*g + k//2][k%2] * b[4*col + k//2][k%2] for k in range(8)
            )


def _acc(count):
    return [[[0.] * 4 for _ in range(32)] for _ in range(count)]


def _qk(resident, keys, stripes):
    scores = _acc(8)
    for stripe in range(stripes):
        for block, a in enumerate(resident):
            for j in range(0, 8 // stripes, 2):
                start = stripe * 4 + j
                b = _load4(keys, start * 8, block * 16)
                for h in (0, 1):
                    _mma(scores[start+h], a[0], a[1], b[h])
                    _mma(scores[start+h], a[2], a[3], b[2+h])
    return scores


def _normalize(scores, remaining, stripes, maxima, sums, out):
    packed = [[[None] * 32 for _ in range(2)] for _ in range(8)]
    alphas = []
    for row in range(16):
        h, g = divmod(row, 8)
        parts = []
        for stripe in range(stripes):
            pairs = []
            for j in range(8 // stripes):
                tile = stripe * 4 + j
                for t in range(4):
                    lane = 4*g + t
                    pair = [
                        scores[tile][lane][2*h+i] * SCALE * math.log2(math.e)
                        if tile*8 + 2*t + i < remaining else -math.inf
                        for i in (0, 1)
                    ]
                    pairs.append((tile, lane, pair))
            parts.append(pairs)
        local = [max(max(pair) for _, _, pair in part) for part in parts]
        new = max(maxima[row], *local)
        origin = new if new != -math.inf else 0.
        alpha = math.exp2(maxima[row] - origin)
        alphas.append(alpha)
        maxima[row] = new
        sums[row] *= alpha
        for tile in out:
            for lane in range(g*4, g*4+4):
                for i in (0, 1):
                    tile[lane][2*h+i] *= alpha
        for part in parts:
            partial = 0.
            for tile, lane, pair in part:
                a, b = (math.exp2(x - origin) for x in pair)
                partial += a + b
                packed[tile][h][lane] = (_half(a), _half(b))
            sums[row] += partial
    return packed, alphas


def _pv(out, packed, values, stripes):
    for stripe in range(stripes):
        for j, (a0, a1) in enumerate(packed):
            for d in range(0, 16 // stripes, 4):
                start = stripe * 8 + d
                b = _load4(values, j * 8, start * 8, trans=True)
                for n in range(4):
                    _mma(out[start+n], a0, a1, b[n])


def test_all_masked_first_tile():
    maxima, sums, out = [-math.inf] * 16, [0.] * 16, _acc(16)
    packed, alpha = _normalize(_acc(8), 0, 2, maxima, sums, out)
    assert all(a == total == 0 for a, total in zip(alpha, sums, strict=True))
    assert all(x == -math.inf for x in maxima)
    assert all(pair == (0., 0.) for tile in packed for reg in tile for pair in reg)


@pytest.mark.parametrize("variant", VARIANTS)
def test_lane_mapping_and_online_softmax(variant):
    threads = (128, 256, 256, 128)[variant]
    bm = 128 if variant == 2 else 64
    stripes = 2 if variant == 1 else 1
    rng = random.Random(75128)

    def matrix(rows):
        return [[rng.randint(-16, 16) / 16 for _ in range(128)] for _ in range(rows)]

    q, k, v = matrix(bm), matrix(129), matrix(129)
    for query in q:
        query[0] = 8.
    # New maxima in a peer warp and in the single-key tail force both rescales.
    k[111][0], k[128][0] = 5., 9.
    smem = _stage(q, bm, threads)
    row = bm - 16
    resident = [_load4(smem, row, d) for d in range(0, 128, 16)]
    maxima, sums, out = [-math.inf] * 16, [0.] * 16, _acc(16)
    for base in (0, 64, 128):
        scores = _qk(resident, _stage(k[base:base+64], 64, threads), stripes)
        p, alphas = _normalize(scores, len(k)-base, stripes, maxima, sums, out)
        if base:
            assert all(0 < a < 1 for a in alphas)
        _pv(out, p, _stage(v[base:base+64], 64, threads), stripes)

    for r, query in enumerate(q[row:]):
        logits = [math.sumprod(query, key) * SCALE for key in k]
        lse = math.log(sum(math.exp(x) for x in logits))
        assert (maxima[r] + math.log2(sums[r])) * math.log(2) == pytest.approx(lse, abs=1e-11)
        prob = [math.exp(x - lse) for x in logits]
        assert sum(prob) == pytest.approx(1.)
        ref = [math.sumprod(prob, col) for col in zip(*v, strict=True)]
        h, g = divmod(r, 8)
        actual = [
            _half(tile[4*g+t][2*h+i] / sums[r])
            for tile in out for t in range(4) for i in (0, 1)
        ]
        assert math.dist(actual, ref) < 2e-3 * math.hypot(*ref)


@pytest.mark.parametrize("variant", VARIANTS)
def test_one_writer_per_output_pair_and_lse(variant):
    # Cross a CTA boundary in both tilings and flatten multiple batches and heads.
    batch, seq, heads = 2, 129, 3
    bm = 128 if variant == 2 else 64
    warps = (4, 8, 8, 4)[variant]
    split = variant == 1
    out = bytearray(batch * seq * heads * 64)
    lse = bytearray(batch * heads * seq)
    for bh, start, warp in product(range(batch * heads), range(0, seq, bm), range(warps)):
        offset = (bh // heads * seq * heads + bh % heads) * 128
        row = (warp // 2 if split else warp) * 16
        stripe = (warp & 1) * 64 if split else 0
        for lane, h in product(range(32), (0, 1)):
            r = start + row + lane // 4 + 8*h
            if r >= seq:
                continue
            if not stripe and lane % 4 == 0:
                lse[bh * seq + r] += 1
            for j in range(8 if split else 16):
                d = stripe + j*8 + (lane % 4)*2
                out[(offset + r * heads * 128 + d) // 2] += 1
    assert out.count(1) == len(out) and lse.count(1) == len(lse)


class _CudaMetadata(torch.Tensor):
    """Use CPU storage and real pointers and strides at the mocked CUDA boundary."""

    @property
    def device(self):
        return torch.device("cuda:1")

    @property
    def is_cuda(self):
        return True


@pytest.fixture
def sm75_inputs(monkeypatch):
    monkeypatch.setenv("DRAGON_SM75_FA2_FWD", "1")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    lib = SimpleNamespace(sm75_fa2_fwd_launch=Mock(return_value=0))
    monkeypatch.setattr(fwd, "_build_or_load_lib", Mock(return_value=lib))
    return [torch.empty(2, 31, 1, 128, dtype=torch.float16).as_subclass(_CudaMetadata) for _ in range(3)]


def test_cpu_rejected_before_build(monkeypatch):
    monkeypatch.setenv("DRAGON_SM75_FA2_FWD", "1")
    monkeypatch.setattr(fwd, "_build_or_load_lib", Mock())
    q = torch.empty(1, 7, 24, 128, dtype=torch.float16)
    assert not fwd.can_use_sm75_fa2_fwd(q, q, q)
    with pytest.raises(ValueError, match="CUDA"):
        fwd.sm75_fa2_fwd(q, q, q)
    fwd._build_or_load_lib.assert_not_called()


def test_switch_and_capability(monkeypatch, sm75_inputs):
    for flag, expected in (("1", True), ("0", False), ("1", True)):
        monkeypatch.setenv("DRAGON_SM75_FA2_FWD", flag)
        assert fwd.can_use_sm75_fa2_fwd(*sm75_inputs) is expected
        if not expected:
            with pytest.raises(RuntimeError, match="disabled"):
                fwd.sm75_fa2_fwd(*sm75_inputs)
    assert fwd._build_or_load_lib.call_count == 2
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    assert not fwd.can_use_sm75_fa2_fwd(*sm75_inputs)
    with pytest.raises(ValueError, match="capability"):
        fwd.sm75_fa2_fwd(*sm75_inputs)
    assert fwd._build_or_load_lib.call_count == 2


def _misaligned(x):
    buf = torch.empty(x.numel() + 2, dtype=x.dtype)[2:].view(x.shape)
    assert buf.data_ptr() % 16 == 4 and buf.is_contiguous()
    return buf.as_subclass(_CudaMetadata)


@pytest.mark.parametrize("index,invalid", [
    (0, lambda x: x.flatten(2)), (0, lambda x: x[..., :64]),
    (0, lambda x: x[:0]), (0, lambda x: x[:, :0]), (0, lambda x: x[:, :, :0]),
    (0, lambda x: x.expand(-1, -1, 32768, -1)),
    (0, lambda x: x[:, :1].expand(-1, 2**31 - 64, -1, -1)),
    (1, lambda x: x[:1]), (1, lambda x: x.as_subclass(torch.Tensor)),
    (2, lambda x: x.transpose(0, 1).contiguous().transpose(0, 1)),
    (2, lambda x: x._neg_view()),
    *((i, lambda x: x.float()) for i in range(3)),
    *((i, _misaligned) for i in range(3)),
])
def test_invalid_inputs_cannot_launch(sm75_inputs, index, invalid):
    sm75_inputs[index] = invalid(sm75_inputs[index])
    assert not fwd.can_use_sm75_fa2_fwd(*sm75_inputs)
    with pytest.raises(ValueError, match="BSHD|contiguous FP16"):
        fwd.sm75_fa2_fwd(*sm75_inputs)
    fwd._build_or_load_lib.assert_not_called()


@pytest.mark.parametrize("variant", [-1, 4, 2**32, True, 1.0, None])
def test_invalid_variant(sm75_inputs, variant):
    assert not fwd.can_use_sm75_fa2_fwd(*sm75_inputs, variant)
    with pytest.raises(ValueError, match="variant"):
        fwd.sm75_fa2_fwd(*sm75_inputs, variant)
    fwd._build_or_load_lib.assert_not_called()


def test_device_guard_abi_and_backward_contract(monkeypatch, sm75_inputs):
    q, k, v = sm75_inputs
    events = []

    @contextmanager
    def guard(device):
        assert device == q.device
        events.append("enter")
        yield
        events.append("exit")

    def stream(device):
        assert device == q.device
        events.append("stream")
        return SimpleNamespace(cuda_stream=123)

    def launch(*args):
        events.append("launch")
        return 0

    empty = torch.empty

    def allocate(shape, device, dtype):
        assert device == q.device
        return empty(shape, dtype=dtype).as_subclass(_CudaMetadata)

    monkeypatch.setattr(torch.cuda, "device", guard)
    monkeypatch.setattr(torch.cuda, "current_stream", stream)
    monkeypatch.setattr(torch, "empty", allocate)
    fn = fwd._build_or_load_lib.return_value.sm75_fa2_fwd_launch
    fn.side_effect = launch
    for args in ((), (0,), (1,), (2,), (3,)):
        events.clear()
        out, lse = fwd.sm75_fa2_fwd(q, k, v, *args)
        assert events == ["enter", "stream", "launch", "exit"]
        assert out.shape == q.shape and out.dtype == torch.float16 and out.is_contiguous()
        assert lse.shape == (2, 1, 31) and lse.stride() == (31, 31, 1) and lse.dtype == torch.float32
        sm75_fa2_bwd._validate_sm75_fa2_bwd_inputs(q, k, v, out, lse, q)
        fn.assert_called_with(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), lse.data_ptr(),
            2, 31, 1, args[0] if args else 3, 123,
        )
    fn.side_effect = None
    fn.return_value = 9
    with pytest.raises(RuntimeError, match="CUDA error 9"):
        fwd.sm75_fa2_fwd(q, k, v)
    fwd._build_or_load_lib.return_value = None
    assert not fwd.can_use_sm75_fa2_fwd(q, k, v)
    with pytest.raises(RuntimeError, match="unavailable"):
        fwd.sm75_fa2_fwd(q, k, v)


def test_atomic_build_retry_and_thread_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(fwd, "_find_nvcc_and_ccbin", lambda: ("nvcc", "g++"))
    monkeypatch.setattr(fwd, "_build_key", lambda *args: "test")
    attempts = []
    lib = object()
    start = threading.Barrier(4)

    def run(cmd, **kwargs):
        tmp = Path(cmd[-1])
        attempts.append(tmp)
        assert tmp.name.endswith(".tmp.so") and tmp.is_file()
        tmp.write_bytes(b"partial")
        if len(attempts) == 1:
            raise subprocess.CalledProcessError(1, cmd)
        tmp.write_bytes(b"complete")
        return SimpleNamespace(stderr="")

    def load(path):
        assert path.read_bytes() == b"complete" and path.name == "sm75_fa2_fwd_test.so"
        return lib

    def worker(_):
        start.wait(timeout=5)
        return fwd._build_or_load_lib()

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(fwd, "_load_lib", load)
    assert fwd._build_or_load_lib() is None
    assert not list(tmp_path.rglob("*.so"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(worker, range(4))) == [lib] * 4
    assert fwd._build_or_load_lib() is lib
    assert len(attempts) == 2 and all(not path.exists() for path in attempts)


@pytest.mark.skipif(fwd._find_nvcc_and_ccbin() is None, reason="nvcc unavailable")
def test_nvcc_cold_build_sm75(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(fwd, "_FLAGS", (*fwd._FLAGS, "-Xptxas", "-v"))
    lib = fwd._build_or_load_lib()
    assert lib is not None, caplog.text
    binary = Path(lib._name)
    assert binary.parent == tmp_path / "dragon_trainer"
    report = "\n".join(caplog.messages)
    assert not re.search(r"warning|#177-D", report, re.I), report
    entries = re.split(r"Compiling entry function ", report)[1:]
    assert len(entries) == 4, report
    for variant in VARIANTS:
        entry, = (e for e in entries if f"fa2_fwdILi{variant}E" in e)
        assert re.search(r"\b0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads", entry), entry
        resources = re.search(r"Used (\d+) registers, used (\d+) barriers?, (\d+) bytes smem", entry)
        assert resources, entry
        registers, barriers, smem = map(int, resources.groups())
        assert registers <= (128 if variant == 1 else 255)
        assert barriers == 1 and smem <= 49152
        print(f"variant {variant}: {resources[0]}")

    # All these calls must be rejected on the host, before any CUDA API call.
    launch = lib.sm75_fa2_fwd_launch
    valid = [16, 32, 48, 64, 80, 1, 1, 1, 2, None]
    for index, value in (
        (0, None), (1, 36), (2, 50), (3, 65), (4, 82), (5, 0), (5, 65536),
        (6, 0), (6, 2**31 - 64), (7, 0), (7, 65536), (8, -1), (8, 4),
    ):
        args = valid.copy()
        args[index] = value
        assert launch(*args) == 1  # cudaErrorInvalidValue

    cuobjdump = Path(fwd._find_nvcc_and_ccbin()[0]).with_name("cuobjdump")
    if cuobjdump.is_file():
        sass = subprocess.check_output([str(cuobjdump), "-sass", str(binary)], text=True, timeout=30)
        kernels = sass.split("Function : ")[1:]
        assert len(kernels) == 4
        for kernel in kernels:
            for op in ("HMMA.1688.F32", "LDSM.16.M88.4", "LDSM.16.MT88.4", "MUFU.EX2", "LDG.E.128"):
                assert op in kernel
            assert not re.search(r"\b(?:ATOM\w*|RED\w*|LDL|STL)\b", kernel)


_HAS_SM75 = (
    os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (7, 5)
)


@pytest.mark.hardware
@pytest.mark.skipif(not _HAS_SM75, reason="requires SM75")
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("seq", SEQUENCES)
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("heads", [1, 24])
def test_sm75_against_fp32(variant, seq, batch, heads, monkeypatch):
    monkeypatch.setenv("DRAGON_SM75_FA2_FWD", "1")
    rng = torch.Generator(device="cuda").manual_seed(75 + seq)
    shape = (batch, seq, heads, 128)
    q, k, v = (torch.randn(shape, device="cuda", dtype=torch.float16, generator=rng) for _ in range(3))
    out, lse = fwd.sm75_fa2_fwd(q, k, v, variant)
    assert out.shape == shape and out.dtype == torch.float16 and out.is_contiguous()
    assert lse.shape == (batch, heads, seq) and lse.dtype == torch.float32 and lse.is_contiguous()
    sm75_fa2_bwd._validate_sm75_fa2_bwd_inputs(q, k, v, out, lse, q)
    qf, kf, vf = (tensor.transpose(1, 2).float() for tensor in (q, k, v))
    logits = (qf @ kf.transpose(-1, -2)) * SCALE
    ref = (logits.softmax(dim=-1) @ vf).transpose(1, 2)
    rel_l2 = (out.float() - ref).norm() / ref.norm()
    max_abs = (lse - logits.logsumexp(dim=-1)).abs().max()
    assert rel_l2.item() < 2e-3, rel_l2
    assert max_abs.item() < 5e-3, max_abs


@pytest.mark.hardware
@pytest.mark.skipif(not _HAS_SM75, reason="requires SM75")
@pytest.mark.parametrize("variant", VARIANTS)
def test_sm75_large_logits(variant, monkeypatch):
    monkeypatch.setenv("DRAGON_SM75_FA2_FWD", "1")
    rng = torch.Generator(device="cuda").manual_seed(75128)
    shape = (2, 129, 24, 128)
    q, k, v = (torch.randn(shape, device="cuda", dtype=torch.float16, generator=rng) for _ in range(3))
    q.mul_(1024)
    k.mul_(1024)
    # Also check a huge, exactly tied maximum. Its shifted logit must be zero.
    q[:, :, 0, :] = 65504
    k[:, :, 0, :] = 65504
    out, lse = fwd.sm75_fa2_fwd(q, k, v, variant)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    mean = v[:, :, 0].float().mean(1, keepdim=True)
    torch.testing.assert_close(out[:, :, 0].float(), mean.expand(-1, 129, -1), rtol=2e-3, atol=1e-4)
