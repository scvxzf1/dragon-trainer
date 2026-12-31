"""CPU and CUDA-toolchain checks for the standalone SM75 small-M header."""

import re
import shutil
import subprocess
from itertools import product

import numpy as np
import pytest

from scripts.quantization import audit_sm75_small_m as audit


def test_full_shape_matrix():
    assert audit.cpu_parity() == 240


@pytest.mark.parametrize("bn", [64, 128])
def test_bias_crop_nan_and_partial_k(bn):
    for m, n, k in (
        (1, 1, 1),
        (33, 63, 31),
        (65, 127, 32),
        (96, 129, 33),
        (97, 193, 97),
    ):
        bare = audit.cpu_case(m, n, k, bn, nonfinite=False, with_bias=False)
        biased = audit.cpu_case(m, n, k, bn, nonfinite=False)
        assert np.isfinite(bare).all() and np.isfinite(biased).all()
        if n > 1:
            assert np.any(bare != biased)
        for bias in (True, False):
            bad = audit.cpu_case(m, n, k, bn, with_bias=bias)
            mask = np.zeros((m, n), dtype=bool)
            mask[:32] = True
            mask[:, :32] = True
            if bias:
                mask[:, -1] = True
            np.testing.assert_array_equal(np.isnan(bad), mask)


def test_magic_and_fp32_before_final_rounding():
    dot = np.tile(np.array([-520192, -1, 0, 1, 524288], np.int32), (64, 1))
    np.testing.assert_array_equal(audit.convert(dot), dot)
    codes = np.zeros((64, 32), np.int8)
    codes[:, 0] = 1
    scales = np.full((2, 1), 135, np.uint8)
    bias = np.full(63, -65535.5, np.float32)
    bare, out = audit.tiled(codes, codes, scales, scales, 63, 64, bias)
    np.testing.assert_array_equal(bare, 65536)
    np.testing.assert_array_equal(out[:, :63], 0.5)
    np.testing.assert_array_equal(out[:, 63], 65536)


@pytest.mark.parametrize("repeat", [0, 2])
def test_cpu_audit_rejects_missing_or_duplicate_writes(monkeypatch, repeat):
    monkeypatch.setattr(audit, "tiles", lambda *_: [(0, 0, 0)] * repeat)
    with pytest.raises(AssertionError, match="write"):
        audit.cpu_case(64, 64, 32, 64)


# Exercise the exact host/device schedule and the warp's pair-to-vector
# permutation. Each uint4 must recover consecutive columns of the same row.
HOST_SOURCE = r"""
#include "jetfire_sm75_small_m.cuh"
#include <cassert>
#include <cstdio>
namespace sm = jf_sm75_small_m;

template<int WN, bool FP32> void check_slab() {
    using S = sm::Slab<WN, FP32>;
    int slab[S::vectors * S::pairs] = {};
    for (int lane = 0; lane < 32; ++lane)
        for (int r = 0; r < S::rows; r += 8)
            for (int n = 0; n < WN / 8; ++n) {
                int row = r + lane / 4;
                int i = S::pair_index(row, n, lane % 4);
                assert(i >= 0 && i < S::vectors * S::pairs && slab[i] == 0);
                slab[i] = row * WN / 2 + n * 4 + lane % 4 + 1;
            }
    for (int v = 0; v < S::vectors; ++v) {
        int i = S::vector_index(v / S::cols, v % S::cols);
        assert(i >= 0 && i < S::vectors);
        for (int p = 0; p < S::pairs; ++p)
            assert(slab[i * S::pairs + p] == v * S::pairs + p + 1);
    }
}

template<int BN> void grid(int mp, int np) {
    for (int pid = 0; pid < sm::grid_size<BN>(mp, np); ++pid) {
        auto t = sm::schedule<BN>(pid, mp, np);
        printf("%d %d %d\n", t.m, t.n, t.overlap);
    }
}

int main() {
    static_assert(sm::BM == 64 && sm::BK == 32 && sm::GROUP_M == 8 && sm::STAGES == 2);
    static_assert(sm::valid_shape<128>(96, 192, 33, 96, 256, 64));
    static_assert(sm::valid_shape<64>(97, 192, 1, 128, 192, 32));
    static_assert(!sm::valid_shape<64>(1, 1, 1, 32, 64, 32));
    static_assert(!sm::valid_shape<64>(65, 1, 1, 65, 64, 32));
    static_assert(!sm::valid_shape<128>(1, 64, 1, 64, 64, 32));
    static_assert(!sm::valid_shape<64>(97, 64, 1, 96, 64, 32));
    static_assert(!sm::valid_shape<64>(96, 65, 1, 96, 64, 32));
    static_assert(!sm::valid_shape<64>(96, 64, 33, 96, 64, 32));
    static_assert(!sm::valid_shape<64>(96, 64, 32, 96, 64, 33));
    static_assert(!sm::valid_shape<64>(0, 64, 32, 64, 64, 32));
    static_assert(!sm::valid_shape<64>(64, 64, 32, 64, 64, 1 << 25));
    static_assert(!sm::valid_shape<64>(65536, 65536, 32, 65536, 65536, 32));
    // A and B share the same K32 swizzle. An ldmatrix.x4 panel uses
    // lane 8*q+r for row r of fragment q and adds 512 B per panel.
    int seen[256] = {};
    for (int panel = 0; panel < 8; ++panel)
        for (int lane = 0; lane < 32; ++lane) {
            int r = panel * 16 + lane % 16;
            int addr = sm::sector(lane % 16, lane & 16) + panel * 512;
            assert(addr == sm::sector(r, lane & 16));
            assert(addr % 16 == 0 && addr >= 0 && addr < 4096 && !seen[addr / 16]++);
        }
    check_slab<32, false>();
    check_slab<32, true>();
    check_slab<64, false>();
    check_slab<64, true>();
    int mp, np, bn;
    while (scanf("%d%d%d", &mp, &np, &bn) == 3) {
        if (bn == 128) grid<128>(mp, np);
        else grid<64>(mp, np);
    }
}
"""


def test_cpp_schedule_swizzle_and_vector_stores(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("needs C++17")
    binary = tmp_path / "check"
    subprocess.run(
        [compiler, "-std=c++17", "-I", audit.base.CSRC, "-x", "c++", "-", "-o", binary],
        input=HOST_SOURCE,
        text=True,
        check=True,
        timeout=20,
    )
    shapes = list(product((*audit.M_VALUES, 513, 1056), audit.N_VALUES, (64, 128)))
    padded = [
        (max(64, (m + 31) // 32 * 32), (n + bn - 1) // bn * bn, bn)
        for m, n, bn in shapes
    ]
    result = subprocess.run(
        [binary],
        input="".join(f"{mp} {npad} {bn}\n" for mp, npad, bn in padded),
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    lines = iter(result.stdout.splitlines())
    for mp, npad, bn in padded:
        writes = np.zeros((mp, npad // bn), np.uint8)
        for expected in audit.tiles(mp, npad, bn):
            row, col, overlap = map(int, next(lines).split())
            assert (row, col, overlap) == expected
            assert 0 <= row <= mp - 64 and row % 32 == 0 and overlap in (0, 32)
            assert 0 <= col <= npad - bn and col % bn == 0
            writes[row + overlap : row + 64, col // bn] += 1
        np.testing.assert_array_equal(writes, 1)
    assert not list(lines)


@pytest.mark.parametrize(
    "m,n,ctas",
    [
        (512, 1024, 64),
        (576, 6144, 432),
        (608, 6144, 480),
        (1152, 1536, 216),
        (1216, 1536, 228),
    ],
)
def test_t10_full_grids(m, n, ctas):
    assert len(list(audit.tiles(m, n, 128))) == ctas
    assert len(list(audit.tiles(m, n, 64))) == 2 * ctas


@pytest.fixture(scope="module")
def cuda_tools():
    for tool in ("nvcc", "ptxas", "nvdisasm"):
        if not (audit.base.BIN / tool).is_file():
            pytest.skip(f"missing offline CUDA 12.8 tool: {tool}")


@pytest.fixture(scope="module")
def artifacts(cuda_tools, tmp_path_factory):
    return audit.compile_header(tmp_path_factory.mktemp("small_m"))


def test_sass_abi_and_cta_limits(artifacts):
    report = audit.audit(*artifacts)
    for bits in (16, 32):
        wide = report[f"jf_sm75_bm64_n128_fp{bits}"]
        narrow = report[f"jf_sm75_bm64_n64_fp{bits}"]
        control = report[f"jf_sm75_bm64_n128_fp{bits}_t256"]
        assert wide["smem"] == control["smem"] == 12288 and narrow["smem"] == 8192
        assert wide["cta_per_sm"] == 4 > control["cta_per_sm"] == 3
        assert narrow["cta_per_sm"] >= 6 and narrow["cta_32k"] == 4
        for row, width in ((wide, 64), (narrow, 32), (control, 32)):
            assert row["stack_frame"] == row["spill_stores"] == row["spill_loads"] == 0
            loop = row["k32"]
            assert loop["I2F"] == loop["FADD"] == width // 2
            assert loop["IMMA.8816"] == loop["FFMA"] == width
            assert loop["last_ldg_pc"] < loop["first_imma_pc"]
            assert row["stg128"] == width * bits // 128


def test_audit_rejects_bad_abi_arch_or_resources(artifacts):
    ptx, log, sass = artifacts
    with pytest.raises(ValueError, match="18-argument"):
        audit.check_ptx(ptx.replace(".param .u64", ".param .u32", 1))
    with pytest.raises(ValueError, match="launch bounds"):
        audit.check_ptx(ptx.replace(".maxntid 128", ".maxntid 256", 1))
    for op in ("cp.async", "mbarrier", "m16n8k32", "cvt.rn.bf16", "L2::256B"):
        with pytest.raises(ValueError, match="Forbidden"):
            audit.check_ptx(ptx + op)
    for key in ("stack frame", "spill stores", "spill loads"):
        with pytest.raises(ValueError, match="spill or stack"):
            audit.audit(ptx, log.replace("0 bytes " + key, "8 bytes " + key, 1), sass)
    with pytest.raises(ValueError, match="SMEM"):
        audit.audit(
            ptx, log.replace("registers,", "registers, 16384 bytes smem,", 1), sass
        )
    with pytest.raises(ValueError, match="CTA/SM"):
        audit.audit(ptx, log.replace("Used 128 registers", "Used 129 registers"), sass)


def test_audit_rejects_bad_sass_and_suppressed_nan(artifacts):
    _, _, sass = artifacts
    name, section = re.split(r"(?m)^\s*\.section\s+\.text\.([^,\s]+)", sass)[1:3]
    for op in ("LDG.E.128.STRONG.CTA", "LDGSTS", "IMMA.16832", "STL", "LDL"):
        with pytest.raises(ValueError, match="forbidden"):
            audit.check_sass(name, section + op)
    with pytest.raises(ValueError, match="conditional accumulation"):
        audit.check_sass(name, section.replace("FFMA ", "@P0 FFMA ", 1))
    with pytest.raises(ValueError, match="K32 LDG"):
        audit.check_sass(
            name, section.replace("LDG.E.128.CONSTANT.SYS", "LDG.E.128.SYS")
        )
    with pytest.raises(ValueError, match="null bias guard"):
        audit.check_sass(name, section.replace("[0x184]", "[0x188]"))
    with pytest.raises(ValueError, match="vector store"):
        audit.check_sass(name, section.replace("STG.E.128", "STG.E.64", 1))


@pytest.mark.parametrize("arch", ["70", "80"])
def test_only_sm75_emits_kernels(cuda_tools, tmp_path, arch):
    src = tmp_path / "guard.cu"
    src.write_text(
        '#define JF_SM75_SMALL_M_COMPARE 1\n#include "jetfire_sm75_small_m.cuh"\n'
    )
    audit.base.run_tool(
        tmp_path,
        "nvcc",
        *audit.base.CCBIN,
        "-std=c++17",
        "-ptx",
        f"-arch=compute_{arch}",
        "-I",
        audit.base.CSRC,
        src,
        "-o",
        "guard.ptx",
    )
    assert ".entry " not in (tmp_path / "guard.ptx").read_text()


def test_default_header_with_production_unit(cuda_tools, tmp_path):
    src = tmp_path / "integrated.cu"
    src.write_text(
        '#include "jetfire_cuda_kernels.cu"\n'
    )
    log, sass = audit.base.compile_unit(tmp_path, src, "integrated")
    expected = audit.base.PRODUCTION_ENTRIES
    n128_entries = {"jf_sm75_bm64_n128_fp16", "jf_sm75_bm64_n128_fp32"}
    ptx = (tmp_path / "integrated.ptx").read_text()
    assert sorted(re.findall(r"\.entry\s+(\w+)", ptx)) == sorted(expected)
    resources = audit.base.parse_ptxas(log, expected)
    parts = re.split(r"(?m)^\s*\.section\s+\.text\.([^,\s]+)", sass)
    assert sorted(parts[1::2]) == sorted(expected)
    for name, section in zip(parts[1::2], parts[2::2], strict=True):
        if name in n128_entries:
            audit.check_sass(name, section)
            row = resources[name]
            assert row["stack_frame"] == row["spill_stores"] == row["spill_loads"] == 0
            assert row["static_smem"] == 0
