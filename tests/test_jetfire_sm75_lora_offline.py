"""Offline SM75 LoRA checks. Never query the driver or launch a GPU kernel."""

import re
import shutil
import subprocess

import numpy as np
import pytest

from scripts.quantization import audit_sm75_lora as audit


@pytest.mark.parametrize("rank", audit.RANKS)
@pytest.mark.parametrize("left_e8", [False, True])
def test_crop_slide_rank_tail_and_bias(rank, left_e8):
    for promote in (False, True):
        bare = audit.cpu_case(rank, left_e8, promote, False)
        biased = audit.cpu_case(rank, left_e8, promote, True)
        assert biased.shape == (137, 131)
        assert np.any(bare != biased)
        bad = audit.cpu_case(rank, left_e8, promote, True, nonfinite=True)
        mask = np.zeros_like(bad, dtype=bool)
        mask[32:64] = True  # left NaN scale, zero codes
        mask[:, :32] = True  # right NaN scale, zero codes
        mask[-1] = True  # hidden
        mask[:, -2:] = True  # up and bias
        np.testing.assert_array_equal(np.isnan(bad), mask)
    if rank <= 32:
        audit.cpu_case(rank, left_e8, False, True, magic=6)


def test_all_ranks_and_k32_boundaries():
    for rank in range(1, 65):
        shape = (1 + rank, 1 + rank % 9, (1, 31, 32, 33, 64, 96)[rank % 6])
        audit.cpu_case(rank, bool(rank & 1), False, True, shape=shape)
    for shape in ((1, 1, 1), (128, 128, 32), (161, 127, 63), (218, 129, 97)):
        audit.cpu_case(32, True, True, False, shape=shape)


def test_magic_bias_full_s8_dot_range_and_scale_sentinels():
    dots = np.array([-520192, -1, 0, 1, 524288], np.int32)
    tile = np.tile(dots, (128, 1))
    for magic in (4, 6):
        np.testing.assert_array_equal(audit._convert(tile, magic), tile)
    scales = audit._decode(np.array([0, 1, 127, 254, 255], np.uint8))
    np.testing.assert_array_equal(scales, [0, 2.0**-126, 1, 2.0**127, np.nan])


def test_promoted_output_avoids_intermediate_half_rounding():
    # 65536 overflows half, and the FP32 bias cancels all but 0.5.
    codes = np.zeros((128, 32), np.int8)
    codes[0, 0] = 1
    scales = np.full((4, 1), 135, np.uint8)
    h = np.ones((1, 1), np.float16)
    w = np.zeros((1, 1), np.float16)
    bias = np.array([-65535.5], np.float32)
    result = audit.tiled(codes, codes, scales, scales, h, w, bias)
    np.testing.assert_array_equal(result, [[0.5]])


# Exercise the real host-only header, including the address calculations
# shared with the CUDA store path. A slab contains exactly 128 uint4s.
HOST_SOURCE = r"""
#include "jetfire_sm75_lora.cuh"
#include <cassert>
#include <cstdio>
namespace lora = jf_sm75_lora;

template<bool Promote> void check_slab() {
    using S = lora::Slab<Promote>;
    static_assert(S::rows * S::cols == 128 && S::cols * S::pairs == 32);
    int slab[128 * S::pairs] = {};
    for (int lane = 0; lane < 32; ++lane)
        for (int i = 0; i < S::rows; i += 8)
            for (int n = 0; n < 8; ++n) {
                int row = i + lane / 4;
                int addr = S::pair_index(row, n, lane % 4);
                assert(addr >= 0 && addr < 128 * S::pairs && !slab[addr]);
                slab[addr] = row * 32 + n * 4 + lane % 4 + 1;
            }
    for (int q = 0; q < 4; ++q)
        for (int lane = 0; lane < 32; ++lane) {
            int v = q * 32 + lane;
            int addr = S::vector_index(v / S::cols, v % S::cols);
            assert(addr >= 0 && addr < 128);
            for (int p = 0; p < S::pairs; ++p)
                assert(slab[addr * S::pairs + p] == v * S::pairs + p + 1);
        }
}

int main() {
    static_assert(lora::threads == 256 && lora::smem_bytes == 32768);
    static_assert(lora::index(0, true, true, false) < 0);
    static_assert(lora::index(65, false, true, false) < 0);
    static_assert(lora::index(32, true, false, true) < 0);
    static_assert(lora::index(0x100000001LL, true, true, true) < 0);
    check_slab<true>();
    check_slab<false>();
    for (int rank = 1; rank <= 64; ++rank)
        for (int mode = 0; mode < 4; ++mode) {
            int id = lora::index(rank, !(mode & 1), true, mode & 2);
            assert(id >= 0 && id < 12);
            puts(lora::names[id]);
        }
    int mp, np;
    while (scanf("%d%d", &mp, &np) == 2)
        for (int pid = 0; pid < lora::grid_size(mp, np); ++pid) {
            auto t = lora::schedule(pid, mp, np);
            printf("%d %d %d\n", t.m, t.n, t.overlap);
        }
}
"""


def test_cpp_host_dispatch_g8_ownership_and_store_layout(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("needs a C++17 compiler")
    binary = tmp_path / "host"
    subprocess.run(
        [compiler, "-std=c++17", "-I", audit.base.CSRC, "-x", "c++", "-", "-o", binary],
        input=HOST_SOURCE,
        text=True,
        check=True,
        timeout=20,
    )
    shapes = [
        (mp, npad)
        for mp in (128, 160, 192, 224, 1024, 1120, 2048, 4224)
        for npad in (128, 384)
    ]
    result = subprocess.run(
        [binary],
        input="".join(f"{m} {n}\n" for m, n in shapes),
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    lines = iter(result.stdout.splitlines())
    for rank in range(1, 65):
        tier = next(r for r in (16, 32, 64) if r >= rank)
        for mode in range(4):
            name = next(lines)
            assert (
                name == audit.U3[(0 if tier == 16 else 4 if tier == 32 else 8) + mode]
            )
    for mp, npad in shapes:
        coverage = np.zeros((mp, npad // 128), dtype=np.int32)
        for expected in audit.tiles(mp, npad):
            m, n, overlap = map(int, next(lines).split())
            assert (m, n, overlap) == expected
            assert 0 <= m <= mp - 128 and m % 32 == 0
            assert 0 <= n <= npad - 128 and n % 128 == 0
            assert overlap in (0, 32, 64, 96)
            coverage[m + overlap : m + 128, n // 128] += 1
        np.testing.assert_array_equal(coverage, 1)
    assert not list(lines)


@pytest.fixture(scope="module")
def cuda_tools():
    for tool in ("nvcc", "ptxas", "nvdisasm", "cuobjdump"):
        if not (audit.base.BIN / tool).is_file():
            pytest.skip(f"missing offline CUDA 12.8 tool: {tool}")


@pytest.fixture(scope="module")
def artifacts(cuda_tools, tmp_path_factory):
    directory = tmp_path_factory.mktemp("lora")
    files = audit.compile_header(directory)
    symbols = audit.base.run_tool(
        directory, "cuobjdump", "--dump-elf-symbols", "lora.cubin"
    )
    assert sorted(re.findall(r"STO_ENTRY\s+(\S+)", symbols)) == sorted(audit.ENTRIES)
    return files


def test_compiled_abi_resources_and_instruction_mix(artifacts):
    report = audit.audit(*artifacts)
    assert len(report) == 16
    for name, row in report.items():
        assert (row["smem"], row["cta_per_sm"]) == (32768, 2)
        assert row["regs"] <= 128
        assert row["k32"]["FADD"] == (48 if name in audit.U2 else 32)
        assert row["k32"]["last_ldg_pc"] < row["k32"]["first_imma_pc"]
        assert row["hmma"] == 32 and row["stg128"] == (16 if "_fp32_" in name else 8)


def test_abi_and_instruction_audit_rejects_regressions(artifacts):
    ptx, log, sass = artifacts
    with pytest.raises(ValueError, match="18-argument"):
        audit.check_ptx(ptx.replace(".param .u64", ".param .u32", 1))
    body = ptx.split(".entry jf_sm75_lora_u3_e8_e8_fp16_r32(", 1)[1].split("\n}", 1)[0]
    with pytest.raises(ValueError, match="rank bound"):
        audit.check_rank_loop("jf_sm75_lora_u3_e8_e8_fp16_r64", body)
    for op in ("cp.async", "m16n8k32", "cvt.rn.bf16", "L2::256B"):
        with pytest.raises(ValueError, match="Forbidden"):
            audit.check_ptx(ptx + op)
    with pytest.raises(ValueError, match="spill or stack"):
        audit.audit(
            ptx, log.replace("0 bytes spill stores", "4 bytes spill stores"), sass
        )
    name, section = re.split(r"(?m)^\s*\.section\s+\.text\.([^,\s]+)", sass)[1:3]
    for op in ("LDG.E.128.STRONG.CTA", "LDGSTS", "HMMA.16816", "LDL", "STL"):
        with pytest.raises(ValueError, match="forbidden"):
            audit.check_sass(name, section + op)
    with pytest.raises(ValueError, match="conditional accumulation"):
        audit.check_sass(name, section.replace("FFMA ", "@P0 FFMA ", 1))
    with pytest.raises(ValueError, match="K32 LDG"):
        audit.check_sass(
            name, section.replace("LDG.E.128.CONSTANT.SYS", "LDG.E.128.SYS")
        )


def test_default_header_with_production_cu(cuda_tools, tmp_path):
    # Simulate Wave 7 wiring without editing the production TU or its ABI.
    src = tmp_path / "integrated.cu"
    src.write_text(
        '#include "jetfire_cuda_kernels.cu"\n#include "jetfire_sm75_lora.cuh"\n'
    )
    log, sass = audit.base.compile_unit(tmp_path, src, "integrated")
    ptx = (tmp_path / "integrated.ptx").read_text()
    expected = audit.base.PRODUCTION_ENTRIES.union(audit.U3)
    assert sorted(re.findall(r"\.entry\s+(\w+)", ptx)) == sorted(expected)
    resources = audit.base.parse_ptxas(log, expected)
    sections = re.split(r"(?m)^\s*\.section\s+\.text\.([^,\s]+)", sass)
    assert sorted(sections[1::2]) == sorted(expected)
    for name, section in zip(sections[1::2], sections[2::2], strict=True):
        if name in audit.U3:
            audit.check_sass(name, section)
            row = resources[name]
            assert row["regs"] <= 128 and row["static_smem"] == 0
            assert row["stack_frame"] == row["spill_stores"] == row["spill_loads"] == 0
