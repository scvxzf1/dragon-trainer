"""Driver-free checks for the two production SM86 narrow-wave kernels."""

import re
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

from scripts.quantization import audit_sm75_cubin as audit
from scripts.quantization import audit_sm75_lora as lora
from scripts.quantization import audit_sm86_tail as tail
from scripts.quantization import gen_jetfire_kernel as gen
from scripts.quantization import run_jetfire_accept as runner

HOST = audit.CSRC / "jetfire_cuda_host.cpp"
KERNELS = audit.CSRC / "jetfire_cuda_kernels.cu"
BM64 = "jf_sm86_bm64_n128_2stage"
BN64 = "jf_sm86_lora_tail_bn64"
FLAGS = ("-std=c++20", "-Wall", "-Wextra", "-Werror")


@pytest.mark.parametrize(("compute", "sm", "count"), [(75, 75, 39), (80, 86, 75)])
def test_production_cubin(tmp_path, compute, sm, count):
    for tool in ("nvcc", "ptxas", "cuobjdump"):
        if not (audit.BIN / tool).is_file():
            pytest.skip(f"missing offline CUDA tool: {tool}")
    audit.run_tool(
        tmp_path, "nvcc", *audit.CCBIN, "-std=c++17", "-O3", f"-arch=compute_{compute}",
        f"-code=compute_{compute}", "-ptx", "-I", audit.CSRC, KERNELS, "-o", "production.ptx",
    )
    log = audit.run_tool(
        tmp_path, "ptxas", f"-arch=sm_{sm}", "-O3", "-v", "production.ptx", "-o", "production.cubin",
    )
    elf = audit.run_tool(tmp_path, "cuobjdump", "--dump-elf-symbols", "production.cubin")
    ptx = (tmp_path / "production.ptx").read_text(encoding="utf-8")
    expected = runner.host_manifest(f"sm{sm}")
    assert len(expected) == len(set(expected)) == count
    assert f".target sm_{compute}\n" in ptx
    assert sorted(re.findall(r"\.entry\s+([\w.$]+)\s*\(", ptx)) == expected
    assert sorted(re.findall(r"STO_ENTRY\s+(\S+)", elf)) == expected
    stats = audit.parse_ptxas(log, frozenset(expected))
    promoted = {name for name in expected if name.startswith("jf_sm86_")}
    if sm == 75:
        assert not promoted and expected == sorted(audit.PRODUCTION_ENTRIES)
        assert not lora.FORBIDDEN_PTX.search(ptx)
        return

    assert promoted == {BM64, BN64}
    assert not any(name.startswith("jf_sm75_") for name in expected)
    for name, ctas in ((BM64, 3), (BN64, 2)):
        entry = re.search(rf"\.entry\s+{name}\s*\(([^)]*)\)([^{{]*)", ptx)
        assert entry and re.findall(r"\.param\s+\.[ubs](\d+)", entry[1]) == lora.ABI
        assert ".maxntid 256, 1, 1" in entry[2] and f".minnctapersm {ctas}" in entry[2]
        assert stats[name]["static_smem"] == 0


def test_codegen_still_owns_all_experimental_entries(tmp_path):
    """The generator includes the production TU from a copy of the standalone header."""
    if not (audit.BIN / "nvcc").is_file():
        pytest.skip("requires nvcc")
    _, template = gen.sm86_tail_template()
    gen.write_source(tmp_path, template, gen.sm86_tail_wrapper(None, None))
    source = audit.run_tool(
        tmp_path, "nvcc", *audit.CCBIN, "-std=c++17", "-arch=compute_80", "-I", audit.CSRC, "-E", "kernel.cu",
    )
    assert source.count("namespace jf_sm86_tail {") == 1
    names = re.findall(r"\bvoid\s+(jf_sm86_\w+)\s*\(", source)
    assert sorted(names) == sorted(name for name in tail.KERNELS if name.startswith("jf_sm86_"))


@pytest.fixture(scope="module")
def host_toolchain():
    compiler = audit.HOST if audit.HOST.is_file() else shutil.which("g++")
    if not compiler:
        pytest.skip("requires g++")
    torch = pytest.importorskip("torch")
    root = Path(torch.__file__).resolve().parent
    return root / "lib", [
        compiler, *FLAGS, f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        "-isystem", root / "include", "-isystem", root / "include/torch/csrc/api/include", "-I", audit.CSRC,
    ]


def test_host_syntax(host_toolchain):
    if not (audit.CUDA_INCLUDE / "cuda.h").is_file():
        pytest.skip("requires CUDA headers")
    _, flags = host_toolchain
    subprocess.run(
        [
            *flags, "-fsyntax-only", "-fPIC", "-DTORCH_EXTENSION_NAME=jetfire_w11",
            "-isystem", sysconfig.get_path("include"), "-isystem", audit.CUDA_INCLUDE, HOST,
        ],
        check=True, timeout=60,
    )


def test_loader_and_launch_contract():
    host = re.sub(r"\s+", "", HOST.read_text(encoding="utf-8"))
    load = host.split("voidload_device(", 1)[1].split("DeviceState&ensure_device_loaded(", 1)[0]
    guard = "if(!ds.is_sm86&&(i==FN_SM86_BM64_N128_2STAGE||i==FN_SM86_LORA_TAIL_BN64))continue;"
    assert load.index(guard) < load.index("cuModuleGetFunction(&ds.fns[i],ds.mod,name)")
    assert load.index("res==CUDA_SUCCESS&&ds.fns[i]!=nullptr") < load.index("cuFuncSetAttribute(")
    attr = "res=cuFuncSetAttribute(ds.fns[i],CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,"
    assert "if(i==FN_SM86_BM64_N128_2STAGE){" + attr + "kSmemSm86Bm64)" in load
    assert "i==FN_SM86_LORA_TAIL_BN64){" + attr + "kSmem64)" in load
    assert "ds.fns.fill(nullptr);" in load.split("catch(...)", 1)[1]
    assert "cuLaunchKernel(checked_fn(ds,fn_id),grids-tail_tiles,1,1,(unsignedint)threads,1,1," in host
    assert "cuLaunchKernel(checked_fn(ds,tail_fn),2*tail_tiles,1,1,256,1,1,kSmem64,stream,params,nullptr)" in host


def test_slide_and_split_coverage():
    for m in (97, 127, 128, 129, 159, 160, 161, 191, 192, 513, 1152, 1216):
        tail.check_schedule((m, 1536, 6144), BM64)
    for shape, tiles in (((4712, 4096, 12288), 36), ((4544, 4096, 12288), 4)):
        assert tail.tail_tiles(shape) == tiles
        tail.check_schedule(shape, BN64, split=tiles)


# Run the host's actual rank, alignment, FnId and launch geometry decisions on
# CPU tensor metadata. No CUDA headers, driver calls or device allocations.
_REQUEST = r"""
struct Plan {
    FnId fn;
    unsigned prefix;
    int threads, smem;
    FnId tail;
    unsigned suffix;
};
struct Request {
    int64_t M = 512, N = 1024, K = 4096;
    int64_t R = -1;  // -1 means no LoRA supplied. Zero is a supplied empty rank.
    bool bias = false, left_e8m0 = true, right_e8m0 = true;
    bool transpose_right = true, k128 = false, sm86 = true;
    int sms = 82;
    torch::ScalarType out_dtype = torch::kBFloat16;

    Plan run() const {
        const struct { bool is_sm75, is_sm86; int sm_count; } ds{false, sm86, sms};
        const bool has_lora = R >= 0;
        const void* sm75_lora_fn = nullptr;
        const void* bias_ptr = bias ? &bias : nullptr;
        const int64_t M_pad = (M + 31) & ~31, N_pad = (N + 31) & ~31, K_pad = (K + 31) & ~31;
        auto right_codes = at::empty({transpose_right ? N_pad : K_pad, transpose_right ? K_pad : N_pad}, torch::kInt8);
        auto ls_c = at::empty({M_pad / 32, K_pad / 32}, left_e8m0 ? torch::kUInt8 : torch::kFloat32);
        auto right_scales = at::empty({N_pad / 32, K_pad / 32}, right_e8m0 ? torch::kUInt8 : torch::kFloat32);
        alignas(16) int8_t a_ptr[16], y_ptr[16];
        auto rc_ptr = right_codes.data_ptr(), sa_ptr = ls_c.data_ptr(), rs_ptr = right_scales.data_ptr();
"""


def test_dispatch_cpu(tmp_path, host_toolchain):
    lib, flags = host_toolchain
    host = HOST.read_text(encoding="utf-8")

    def section(start, end):
        pos = host.index(start)
        return host[pos:host.index(end, pos)]

    source = "\n".join((
        "#include <torch/types.h>\n#include <cassert>\n#include <cstdlib>\n#include <string_view>",
        '#include "jetfire_sm75_lora.cuh"',
        section("enum FnId {", "static const char* kFnNames"),
        section("static inline bool sm86_tail_enabled()", "struct DeviceState"),
        _REQUEST,
        section("const bool fuse_lora_in_kernel =", "const uint16_t* lh_ptr"),
        section("const bool aligned_eligible =", "int m = (int)M, n ="),
        section("const int64_t grid_rows =", "const unsigned int grid_bm64 ="),
        "return {fn_id, grids - tail_tiles, threads, smem, tail_fn, 2 * tail_tiles};\n}};",
        _CASES,
    ))
    exe = tmp_path / "dispatch"
    subprocess.run(
        [*flags, "-x", "c++", "-", "-o", exe, "-L", lib, f"-Wl,-rpath,{lib}", "-ltorch_cpu", "-lc10"],
        input=source, text=True, check=True, timeout=45,
    )
    subprocess.run([exe], check=True, timeout=10, cwd=tmp_path)


_CASES = r"""
void check(Request req, FnId fn, unsigned prefix, int smem, FnId tail = FN_COUNT, unsigned suffix = 0) {
    auto p = req.run();
    assert(p.fn == fn && p.prefix == prefix && p.threads == 256 && p.smem == smem);
    assert(p.suffix == suffix && (!suffix || p.tail == tail));
}

void fallback(Request req) {
    auto p = req.run();
    assert(p.fn != FN_SM86_BM64_N128_2STAGE && p.fn != FN_SM86_LORA_TAIL_BN64);
    assert(!p.suffix || p.tail != FN_SM86_LORA_TAIL_BN64);
}

int main() {
    constexpr auto key = "JETFIRE_SM86_TAIL";
    constexpr auto bm = FN_SM86_BM64_N128_2STAGE, bn = FN_SM86_LORA_TAIL_BN64;
    static_assert(bm == 72 && bn == 73 && FN_COUNT == 75);
    unsetenv(key);
    check({}, bm, 64, 24576);
    check({.R=1}, bn, 64, 36864);
    check({.M=97}, bm, 16, 24576);
    check({.M=129}, bm, 24, 24576);  // Mp=160, last CTA skips its first 32 rows.
    check({.M=129, .R=3}, bn, 32, 36864);
    check({.M=1152, .N=1536, .K=6144}, bm, 216, 24576);
    check({.M=1216, .N=1536, .K=6144}, bm, 228, 24576);
    check({.M=1216, .N=1536, .K=6144, .R=64, .bias=true}, bn, 240, 36864);
    check({.bias=true}, FN_ALIGNED_BIAS_S12, 32, 49152);
    check({.left_e8m0=false}, FN_ALIGNED_FP_S12, 32, 49152);
    check({.k128=true}, FN_ALIGNED_K128, 32, 65536);
    check({.R=16, .k128=true}, FN_ALIGNED_K128_LORA, 32, 65536);
    for (int rank : {-1, 16}) {
        fallback({.M=96, .R=rank});
        fallback({.N=992, .R=rank});
        fallback({.K=4064, .R=rank});
        fallback({.K=64, .R=rank});
        fallback({.R=rank, .left_e8m0=false});
        fallback({.R=rank, .right_e8m0=false});
        fallback({.R=rank, .sm86=false});
        fallback({.R=rank, .sms=0});
        fallback({.R=rank, .out_dtype=torch::kHalf});
        fallback({.R=rank, .sms=16});  // 32 == 2 * 16
        fallback({.M=128, .N=164*128, .R=rank});
        fallback({.M=128, .N=165*128, .K=4032, .R=rank});
        fallback({.M=128, .N=206*128, .R=rank});
        fallback({.M=128, .N=328*128, .R=rank});
    }
    fallback({.R=0});
    fallback({.R=65});
    fallback({.R=16, .transpose_right=false});
    check({.M=128, .N=163*128}, bm, 326, 24576);
    check({.M=128, .N=163*128, .K=128, .R=16}, bn, 326, 36864);
    for (bool bias : {false, true}) {
        auto s12 = bias ? FN_ALIGNED_LORA_BIAS_S12 : FN_ALIGNED_LORA_S12;
        check({.M=128, .N=165*128, .R=16, .bias=bias}, s12, 164, 49152, bn, 2);
        check({.M=128, .N=205*128, .R=16, .bias=bias}, s12, 164, 49152, bn, 82);
        check({.M=4712, .N=4096, .K=12288, .R=16, .bias=bias}, s12, 1148, 49152, bn, 72);
        check({.M=4544, .N=4096, .K=12288, .R=16, .bias=bias}, s12, 1148, 49152, bn, 8);
    }
    setenv(key, "0", 1);
    check({}, FN_ALIGNED_E8_S12, 32, 49152);
    check({.R=16}, FN_ALIGNED_LORA_S12, 32, 49152);
    check({.M=4712, .N=4096, .K=12288, .R=16, .bias=true}, FN_ALIGNED_LORA_BIAS_S12, 1184, 49152);
    // The switch must leave both pre-existing plain S12 splits enabled.
    check({.M=128, .N=165*128}, FN_ALIGNED_E8_S12, 164, 49152, FN_ALIGNED_E8_S12_TAIL, 2);
    check({.M=128, .N=165*128, .left_e8m0=false}, FN_ALIGNED_FP_S12, 164, 49152, FN_ALIGNED_FP_S12_TAIL, 2);
    setenv(key, "1", 1);
    check({}, bm, 64, 24576);
    check({.R=64, .bias=true}, bn, 64, 36864);
    check({.M=4544, .N=4096, .K=12288, .R=16}, FN_ALIGNED_LORA_S12, 1148, 49152, bn, 8);
}
"""
