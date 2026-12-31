"""Offline dX cache tests. The optional Krea-2 GPU timing helper is never collected by pytest."""

from __future__ import annotations

import re
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

from scripts.quantization import audit_sm75_cubin as audit

_CSRC = Path(__file__).resolve().parents[1] / "library" / "quantization" / "csrc"
_HOST = _CSRC / "jetfire_cuda_host.cpp"
_CXX = audit.HOST if audit.HOST.is_file() else shutil.which("g++")
_NVCC = audit.BIN / "nvcc"


def _run(*args):
    result = subprocess.run(args, text=True, capture_output=True, timeout=60, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def _torch_flags():
    torch = pytest.importorskip("torch")
    root = Path(torch.__file__).resolve().parent
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    return root / "lib", [
        "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        "-I", _CSRC, "-isystem", root / "include", "-isystem", root / "include/torch/csrc/api/include",
    ]


# Link only ATen's CPU implementation. The inputs, views, storage lifetimes and
# version bumps are real. A null stream ID models a failed probe or capture.
_CPU_TEST = r"""
#include "jetfire_transpose_cache.cuh"
#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <c10/core/InferenceMode.h>
#include <cassert>
#include <functional>
#include <future>

using namespace jetfire::dx;
constexpr auto toggle = "JETFIRE_DX_TRANSPOSE_CACHE";
constexpr auto budget = "JETFIRE_DX_TRANSPOSE_CACHE_MAX_BYTES";

struct Weight {
    at::Tensor codes, scales;

    Weight(int64_t k = 64, int64_t n = 96, bool e8 = true)
        : codes(at::empty({k, n}, at::kChar)),
          scales(at::empty({k / 32, n / 32}, e8 ? at::kByte : at::kFloat)) {}

    uint64_t bytes() const { return codes.nbytes() + scales.nbytes(); }
};

struct Harness {
    Cache<2> cache;
    int launches = 0, device = 0, layout = 32;
    const void* stream = nullptr;
    std::optional<unsigned long long> stream_id = 0;
    int64_t crop = 0;

    Transpose run(const Weight& w, std::function<void()> during_launch = {}) {
        auto snapshot = [&] {
            return make_key(device, stream, stream_id, w.codes, w.scales,
                            w.codes.size(1) - crop, w.codes.size(0), w.scales.scalar_type() == at::kByte, layout);
        };
        return cache.get_or_create(device, snapshot, [&] {
            ++launches;
            if (during_launch) during_launch();
            // Reserve the actual Krea output sizes without faulting in hundreds
            // of MiB. For small cases materialize both CPU transposes.
            if (w.bytes() > (1ULL << 20)) {
                return Transpose{at::empty(w.codes.t().sizes(), w.codes.options()),
                                 at::empty(w.scales.t().sizes(), w.scales.options())};
            }
            return Transpose{w.codes.t().contiguous(), w.scales.t().contiguous()};
        });
    }
};

void chunks_and_invalidation(bool e8) {
    Harness h;
    Weight w(64, 96, e8);
    w.codes.zero_();
    w.scales.zero_();
    const auto first = h.run(w);
    for (int i = 1; i < 8; ++i) {
        const auto hit = h.run(w);
        assert(hit.first.is_same(first.first) && hit.second.is_same(first.second));
    }
    const auto s = h.cache.stats(0);
    assert(h.launches == 1 && s.hits == 7 && s.misses == 1 && s.bypasses == 0);
    const uint64_t expected = 64 * 96 + 2 * 3 * (e8 ? 1 : 4);
    assert(s.bytes_live == expected && s.bytes_saved_est == 7 * expected);
    w.codes.fill_(5);
    auto changed = h.run(w);
    assert(changed.first.data_ptr<int8_t>()[0] == 5 && h.launches == 2);
    w.scales.fill_(4);
    auto changed_again = h.run(w);
    assert(changed_again.second[0][0].item<int>() == 4 && h.launches == 3);
    assert(h.cache.stats().bytes_live == w.bytes());
    h.crop = 1;
    h.run(w);
    h.layout = 128;
    h.run(w);
    assert(h.launches == 5);
    h.cache.clear();
    assert(h.cache.stats().as_dict() == Stats{}.as_dict());
    assert(first.first.data_ptr<int8_t>()[0] == 0);  // still held by the GEMM caller
}

void streams_capture_and_devices() {
    Harness h;
    Weight w;
    h.run(w);
    h.stream = &h;
    h.stream_id = 1;
    h.run(w);
    h.stream = nullptr;  // same handle, different unique ID
    h.run(w);
    h.stream_id.reset();
    h.run(w);
    h.stream_id = 0;
    h.run(w);
    assert(h.launches == 4 && h.cache.stats().hits == 1 && h.cache.stats().bypasses == 3);
    h.device = 1;
    h.run(w);
    assert(h.cache.stats(1).misses == 1 && h.cache.stats().bytes_live == 2 * w.bytes());
    h.cache.clear(0);
    assert(h.cache.stats(0).as_dict() == Stats{}.as_dict());
    assert(h.cache.stats().bytes_live == w.bytes());
    h.cache.clear();
    h.run(w, [&] { h.stream_id.reset(); });
    assert(h.cache.stats().bytes_live == 0);  // capture began before publication
    h.stream_id = 0;
    h.run(w, [&] { w.scales.zero_(); });
    assert(h.cache.stats().bytes_live == 0);
    h.run(w, [&] { w.codes.zero_(); });
    assert(h.cache.stats().bytes_live == 0);
    h.run(w, [&] { h.cache.clear(); });
    assert(h.cache.stats().as_dict() == Stats{}.as_dict());
    Transpose newer;
    h.run(w, [&] { newer = h.run(w); });  // competing fill while the lock is released
    assert(h.run(w).first.is_same(newer.first) && h.cache.stats().bytes_live == w.bytes());
    h.cache.clear();
    c10::InferenceMode inference;
    Weight unversioned;
    h.run(unversioned);
    assert(h.cache.stats().bypasses == 1 && h.cache.stats().bytes_live == 0);
}

void parallel_access() {
    Harness h;
    Weight w;
    w.codes.fill_(7);
    std::promise<void> started, resume;
    auto earlier = std::async(std::launch::async, [&] {
        return h.run(w, [&] {
            started.set_value();
            resume.get_future().wait();
        });
    });
    started.get_future().wait();
    h.cache.clear(0);
    auto winner = h.run(w);
    resume.set_value();
    assert(!earlier.get().first.is_same(winner.first));
    assert(h.cache.stats().misses == 1 && h.cache.stats().bytes_live == w.bytes());

    auto other_stream = std::async(std::launch::async, [&] {
        auto probe = [&] { return make_key(0, &h, 42, w.codes, w.scales, 96, 64, true, 32); };
        for (int i = 0; i < 64; ++i) {
            auto result = h.cache.get_or_create(0, probe, [&] {
                return Transpose{w.codes.t().contiguous(), w.scales.t().contiguous()};
            });
            assert(!result.first.is_same(winner.first));
        }
    });
    for (int i = 0; i < 64; ++i) assert(h.run(w).first.is_same(winner.first));
    other_stream.get();
    auto s = h.cache.stats();
    assert(s.hits == 64 && s.bypasses == 64 && s.bytes_saved_est == 64 * w.bytes());
    h.cache.clear();
    assert(winner.first.data_ptr<int8_t>()[0] == 7);
}

void reentrant_release() {
    // A probe or allocator deleter calling stats() must never wait on its own lock.
    Weight w;
    std::array<int8_t, 64*96> backing{};
    int released = 0;
    Cache<1> cache;
    auto probe = [&] {
        (void)cache.stats();
        return make_key(0, nullptr, 0, w.codes, w.scales, 96, 64, true, 32);
    };
    auto launch = [&] {
        auto release = [&](void*) {
            assert(cache.stats().bytes_live == 0);
            ++released;
        };
        return Transpose{at::from_blob(backing.data(), {96, 64}, release, at::kChar),
                         w.scales.t().contiguous()};
    };
    cache.get_or_create(0, probe, launch);
    w.codes.zero_();
    cache.get_or_create(0, probe, launch);
    assert(released == 1);
    cache.clear();
    assert(released == 2);
}

void lifetimes() {
    std::array<int8_t, 64*96 + 16> backing{};
    Harness h;
    Weight w;
    auto wrap = [&] { return at::from_blob(backing.data(), {64, 96}, at::kChar); };
    w.codes = wrap();
    auto weak = w.codes.storage().getWeakStorageImpl();
    h.run(w);
    // Drop the old owner on another thread while looking up the same data
    // address and version with a new StorageImpl. Neither owner writes.
    auto previous = std::move(w.codes);
    w.codes = wrap();
    auto drop = std::async(std::launch::async, [old = std::move(previous)]() mutable { old.reset(); });
    h.run(w);
    drop.get();
    assert(weak.expired());
    auto owner = w.codes;
    w.codes = owner.detach();  // same storage but distinct TensorImpl
    h.run(w);
    w.codes = at::from_blob(backing.data(), {64*96 + 16}, at::kChar).narrow(0, 16, 64*96).view({64, 96});
    h.run(w);
    auto scales = w.scales.storage().getWeakStorageImpl();
    w.scales = at::empty({2, 3}, at::kByte);
    assert(scales.expired());
    h.run(w);
    assert(h.launches == 5 && h.cache.stats().hits == 0);
}

void limits_and_lru() {
    Harness h;
    Weight a(6144, 16384), b(6144, 16384), c(6144, 16384), d(6144, 16384);
    assert(a.bytes() == 96 * 1024 * 1024 + 98304);
    assert(byte_limit() == (384ULL << 20) && 4 * a.bytes() > byte_limit());
    for (const Weight* w : {&a, &b, &c, &a, &d, &a, &c}) {
        h.run(*w);
        assert(h.cache.stats().bytes_live <= byte_limit());
    }
    assert(h.launches == 4 && h.cache.stats().evictions == 1);
    assert(h.cache.stats().bytes_live == 3 * a.bytes());
    h.run(b);  // promotion of A made B the least recently used
    assert(h.launches == 5 && h.cache.stats().evictions == 2);
    h.cache.clear();
    Weight small, other;
    const auto exact = std::to_string(small.bytes());
    setenv(budget, exact.c_str(), 1);
    h.run(small);
    h.run(other);
    assert(h.cache.stats().evictions == 1 && h.cache.stats().bytes_live == small.bytes());
    h.run(a);
    assert(h.cache.stats().bypasses == 1 && h.cache.stats().bytes_live == small.bytes());
    unsetenv(budget);
    setenv(toggle, "0", 1);
    h.run(other);
    assert(h.cache.stats().bytes_live == 0 && h.cache.stats().bypasses == 2);
    setenv(toggle, "1", 1);
    h.run(other);
    h.run(other);
    assert(h.cache.stats().hits == 1 && h.cache.stats().misses == 3);
}

void invalid_limits() {
    Harness h;
    Weight w;
    for (auto raw : {"0", "", "-1", "+1", " 123", "123 ", "123MiB", "18446744073709551616"}) {
        h.cache.clear();
        h.run(w);
        setenv(budget, raw, 1);
        h.run(w);
        h.run(w);
        const auto s = h.cache.stats();
        assert(byte_limit() == 0 && s.bytes_live == 0 && s.evictions == 1);
        assert(s.bypasses == 2 && s.hits == 0 && s.bytes_saved_est == 0);
        unsetenv(budget);
    }
    // Disable and restore the budget between lookup and publication.
    h.run(w, [&] {
        setenv(budget, "0", 1);
        h.run(w);
        unsetenv(budget);
    });
    assert(h.cache.stats().bytes_live == 0);
}

void krea_chunks(bool e8) {
    Harness h;
    Weight gate(16384, 6144, e8), up(16384, 6144, e8), down(6144, 16384, e8);
    for (int i = 0; i < 8; ++i) {
        h.run(down);
        h.run(up);
        h.run(gate);
    }
    const auto s = h.cache.stats(0);
    const uint64_t bytes = 6144 * 16384 + 192 * 512 * (e8 ? 1 : 4);
    assert(h.launches == 3 && s.hits == 21 && s.misses == 3 && !s.evictions && !s.bypasses);
    assert(s.bytes_live == 3 * bytes && s.bytes_saved_est == 21 * bytes);
}

int main() {
    unsetenv(toggle);
    unsetenv(budget);
    chunks_and_invalidation(true);
    chunks_and_invalidation(false);
    streams_capture_and_devices();
    parallel_access();
    reentrant_release();
    lifetimes();
    limits_and_lru();
    invalid_limits();
    krea_chunks(true);
    krea_chunks(false);
}
"""


def test_dx_cache_cpu(tmp_path):
    if not _CXX:
        pytest.skip("CPU cache test requires g++")
    lib, flags = _torch_flags()
    source = tmp_path / "cache.cpp"
    exe = tmp_path / "cache"
    source.write_text(_CPU_TEST, encoding="utf-8")
    _run(_CXX, *flags, "-pthread", source, "-o", exe, "-L", lib, f"-Wl,-rpath,{lib}", "-ltorch_cpu", "-lc10")
    _run(exe)


def test_dx_cache_host_wiring():
    host = _HOST.read_text(encoding="utf-8")
    assert 'm.def("jf_dx_transpose_cache_stats"' in host
    assert 'm.def("jf_dx_transpose_cache_clear"' in host
    assert "cuStreamIsCapturing(stream, &capture) != CUDA_SUCCESS" in host
    assert "capture != CU_STREAM_CAPTURE_STATUS_NONE" in host
    assert "cuStreamGetId(stream, &id) != CUDA_SUCCESS" in host
    gemm = host.split("static torch::Tensor jf_gemm_internal(", 1)[1].split("auto lc_c =", 1)[0]
    assert host.count("g_dx_cache.get_or_create(") == 1
    dx = gemm.split("} else if (transpose_right) {", 1)[1].split("} else {", 1)[1]
    assert "dx_stream_id(stream), right_codes, right_scales" in dx
    assert dx.index("g_dx_cache.get_or_create(") < dx.index("aligned_codes()") < dx.index("torch::empty(")
    assert dx.index("torch::empty(") < dx.index("cuLaunchKernel(")
    assert "right_e8m0 ? FN_TR_U8 : FN_TR_F32" in dx
    assert "dy_e8, w_e8, false, grad_output.scalar_type()" in host


@pytest.mark.skipif(not _CXX or not (audit.CUDA_INCLUDE / "cuda.h").is_file(), reason="CUDA headers or g++ missing")
def test_dx_host_syntax():
    _, flags = _torch_flags()
    _run(
        _CXX, *flags, "-fPIC", "-fsyntax-only", "-DTORCH_EXTENSION_NAME=jetfire_dx_syntax",
        "-isystem", sysconfig.get_path("include"),
        "-isystem", audit.CUDA_INCLUDE, _HOST,
    )


@pytest.mark.skipif(not (_CXX and _NVCC.is_file()), reason="CUDA toolchain missing")
@pytest.mark.parametrize(("arch", "count"), [("75", 39), ("86", 74)])
def test_dx_ptx_symbols(tmp_path, arch, count):
    ptx = tmp_path / f"sm{arch}.ptx"
    _run(
        _NVCC, "-ccbin", _CXX, "-std=c++17", "-O3", "-Ofc=max",
        f"-arch=compute_{arch}", f"-code=compute_{arch}", "-ptx",
        "-I", _CSRC, _CSRC / "jetfire_cuda_kernels.cu", "-o", ptx,
    )
    entries = re.findall(r"\.entry\s+(\w+)\s*\(", ptx.read_text(encoding="utf-8"))
    host = _HOST.read_text(encoding="utf-8")

    def manifest(name):
        table = re.search(rf"\b{name}\[\w*\]\s*=\s*\{{([^}}]+)\}}", host)
        assert table
        return re.findall(r'"(jf_\w+)"', table[1])

    expected = manifest("kFnNames")
    if arch == "75":
        # Eight GEMMs, FN_TR_U8 through FN_Q_FP32_K128 and the separate U3 and BM64 tables.
        expected = manifest("kSm75GemmNames") + expected[24:41] + list(audit.LORA_U3)
        expected.extend(manifest("kSm75Bm64Names"))
    assert len(entries) == len(set(entries)) == count
    assert sorted(entries) == sorted(expected)


def run_krea2_dx_ab():
    """Manual single-GPU A/B in a fresh process. Time only one eight-chunk FFN backward."""
    import os
    import statistics

    import torch

    from library.models.krea2_raw.dit import SwiGLU
    from library.quantization._jetfire_cuda_ops import ensure_jetfire_cuda_loaded
    from library.quantization.jetfire_triton import JetfireTritonLinear

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one idle GPU with CUDA_VISIBLE_DEVICES")
    ext = ensure_jetfire_cuda_loaded()
    if ext is None:
        raise RuntimeError("Native Jetfire CUDA extension required")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    print(torch.cuda.get_device_properties(0), torch.__version__, torch.version.cuda, dtype)
    torch.manual_seed(7)
    with torch.device("meta"):
        mlp = SwiGLU(6144, 4)
    for name in ("gate", "up", "down"):
        w = torch.empty_like(getattr(mlp, name).weight, device="cuda", dtype=dtype).normal_(std=0.01)
        setattr(mlp, name, JetfireTritonLinear(w, scale_format="e8m0", mode="bidirectional_int8"))
    del w
    x = torch.randn(1, 4352, 6144, device="cuda", dtype=dtype, requires_grad=True)
    dy = torch.randn_like(x)
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = {"0": [], "1": []}
    reference = None
    toggle = "JETFIRE_DX_TRANSPOSE_CACHE"
    previous = os.environ.get(toggle)
    try:
        # Two warm-ups per arm, then five ABBA groups. Clear outside each
        # window so the initial three compulsory misses are always measured.
        for i, arm in enumerate("0110" * 6):
            os.environ[toggle] = arm
            ext.jf_dx_transpose_cache_clear(0)
            y = mlp(x)
            start.record()
            dx, = torch.autograd.grad(y, x, dy)
            stop.record()
            stop.synchronize()
            s = ext.jf_dx_transpose_cache_stats(0)
            counts = (s["hits"], s["misses"], s["bypasses"], s["evictions"])
            assert counts == ((21, 3, 0, 0) if arm == "1" else (0, 0, 24, 0)), (arm, s)
            assert s["bytes_saved_est"] == s["hits"] * 100_761_600
            assert s["bytes_live"] == s["misses"] * 100_761_600
            if i < 2:
                print("cache", arm, s)
                if reference is None:
                    reference = dx
                    assert torch.isfinite(reference).all()
                else:
                    assert torch.equal(reference, dx)
            if i >= 4:
                times[arm].append(start.elapsed_time(stop))
    finally:
        ext.jf_dx_transpose_cache_clear(0)
        if previous is None:
            os.environ.pop(toggle, None)
        else:
            os.environ[toggle] = previous
    for arm, samples in times.items():
        print("cache", arm, "backward_ms", samples, "median_ms", statistics.median(samples))
