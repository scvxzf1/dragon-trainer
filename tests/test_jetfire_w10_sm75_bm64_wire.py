"""Offline checks for the T10 BM64 crossover and the production CUDA ABI."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from library.quantization import _jetfire_cuda_ops as ops
from scripts.quantization import audit_sm75_cubin as audit
from scripts.quantization import audit_sm75_lora as lora
from scripts.quantization import audit_sm75_small_m as small
from scripts.quantization import run_jetfire_accept as runner

BM64 = ("jf_sm75_bm64_n128_fp16", "jf_sm75_bm64_n128_fp32")


def test_small_m_header_invalidates_cache(monkeypatch):
    header = ops._CSRC_DIR / "jetfire_sm75_small_m.cuh"
    assert header in ops._source_files()
    digest = ops._source_digest()
    read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: read(path) + (b"\n" if path == header else b""))
    assert ops._source_digest() != digest


def test_host_manifest_and_bias_abi():
    assert audit.BM64 == BM64
    assert len(audit.PRODUCTION_ENTRIES) == 39
    assert runner.host_manifest("sm75") == sorted(audit.PRODUCTION_ENTRIES)
    sm86 = runner.host_manifest("sm86")
    assert len(sm86) == len(set(sm86)) == 72
    assert not any(name.startswith("jf_sm75_") for name in sm86)

    source = ops._HOST_CPP.read_text(encoding="utf-8")
    host = re.sub(r"\s+", "", re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL))
    assert 'kSm75Bm64Names[]={"jf_sm75_bm64_n128_fp16","jf_sm75_bm64_n128_fp32",};' in host
    assert "kSm75Bm64Threads=128;" in host and "kSm75Bm64Smem=12288;" in host
    load = host.split("voidload_device(", 1)[1].split("DeviceState&ensure_device_loaded(", 1)[0]
    assert "name=kSm75Bm64Names[i];auto&fn=ds.sm75_bm64_fns[i];" in load
    assert "cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,kSm75Bm64Smem)" in load
    assert "ds.sm75_bm64_fns.fill(nullptr);" in load.split("catch(...)", 1)[1]

    # Neither a promoted BF16 request nor a mixed bias may index the FP16 entry.
    gemm = host.split("Tensorjf_gemm_internal(", 1)[1].split("Tensorcuda_linear_forward(", 1)[0]
    ordered = (
        "ds.is_sm75&&out_dtype==torch::kBFloat16",
        "bias_opt->scalar_type()!=out_dtype)){out_dtype=torch::kFloat32;}",
        "bias_opt->to(out_dtype).contiguous()",
        "bias_ptr=bias_c.data_ptr();",
        "(out_dtype==torch::kHalf||out_dtype==torch::kFloat32)&&(!bias_ptr||bias_c.scalar_type()==out_dtype)",
        "&bias_ptr,&y_ptr,",
        "grid_bm64=ds.is_sm75&&!has_lora&&left_e8m0&&right_e8m0?"
        "sm75_bm64_grid(M_pad,logical_N,logical_K,ds.sm_count):0;",
        "if(grid_bm64){CUfunctionfn=ds.sm75_bm64_fns[out_dtype==torch::kFloat32];",
        "cuLaunchKernel(fn,grid_bm64,1,1,kSm75Bm64Threads,1,1,kSm75Bm64Smem,stream,params,nullptr)",
        "elseif(sm75_lora_fn)",
        "else{res=cuLaunchKernel(checked_fn(ds,fn_id),",
        "if(out_dtype!=requested_dtype)Y=Y.to(requested_dtype);",
    )
    cursor = 0
    for fragment in ordered:
        cursor = gemm.index(fragment, cursor) + len(fragment)


def test_host_crossover_and_live_switch(tmp_path):
    """Compile the production selector and the kernel's own padded-row schedule."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires g++")
    host = ops._HOST_CPP.read_text(encoding="utf-8")
    selector = re.search(r"static inline unsigned int sm75_bm64_grid\(.*?^\}", host, re.MULTILINE | re.DOTALL)
    assert selector
    source = r"""
    #include <cassert>
    #include <cstdlib>
    #include <string_view>
    #include "jetfire_sm75_small_m.cuh"
    """ + selector[0] + r"""
    int main() {
        constexpr auto key = "JETFIRE_SM75_BM64";
        unsetenv(key);
        assert(sm75_bm64_grid(512, 1024, 4096, 56) == 64);  // 32 < 56
        assert(sm75_bm64_grid(512, 1024, 4096, 32) == 0);
        assert(sm75_bm64_grid(544, 1024, 4096, 56) == 72);  // 9 BM64 rows, last overlaps
        assert(sm75_bm64_grid(640, 1408, 64, 56) == 110);   // 55 < 56
        assert(sm75_bm64_grid(896, 1024, 4096, 56) == 0);   // 56 == 56
        assert(sm75_bm64_grid(800, 1024, 4096, 56) == 0);   // round up to 56
        assert(sm75_bm64_grid(1152, 1536, 4096, 56) == 0);  // 108 > 56
        assert(sm75_bm64_grid(512, 992, 4096, 56) == 0);
        assert(sm75_bm64_grid(512, 1024, 4064, 56) == 0);
        setenv(key, "0", 1);
        assert(sm75_bm64_grid(512, 1024, 4096, 56) == 0);
        setenv(key, "1", 1);
        assert(sm75_bm64_grid(512, 1024, 4096, 56) == 64);
        assert(sm75_bm64_grid(896, 1024, 4096, 56) == 0);
    }
    """
    binary = tmp_path / "crossover"
    subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", audit.CSRC, "-x", "c++", "-", "-o", binary],
        input=source, text=True, check=True, timeout=20,
    )
    subprocess.run([binary], check=True, timeout=5)


def test_sm75_production_cubin(tmp_path):
    for tool in ("nvcc", "ptxas", "cuobjdump", "nvdisasm"):
        if not (audit.BIN / tool).is_file():
            pytest.skip(f"missing offline CUDA tool: {tool}")
    log, sass = audit.compile_unit(tmp_path, ops._KERNEL_CU, "sm75")
    ptx = (tmp_path / "sm75.ptx").read_text(encoding="utf-8")
    assert runner.audit_ptx("sm75", ptx, log)["symbols"] == 39
    elf = audit.run_tool(tmp_path, "cuobjdump", "--dump-elf-symbols", "sm75.cubin")
    assert sorted(re.findall(r"STO_ENTRY\s+(\S+)", elf)) == sorted(audit.PRODUCTION_ENTRIES)
    assert not lora.FORBIDDEN_PTX.search(ptx)
    assert not lora.FORBIDDEN_SASS.search(sass)
    stats = audit.parse_ptxas(log, audit.PRODUCTION_ENTRIES)
    for name, row in stats.items():
        assert row["stack_frame"] == row["spill_stores"] == row["spill_loads"] == 0, name
    parts = re.split(r"(?m)^\s*\.section\s+\.text\.([^,\s]+)", sass)
    sections = dict(zip(parts[1::2], parts[2::2], strict=True))
    for name in BM64:
        entry = re.search(rf"\.entry\s+{name}\s*\(([^)]*)\)([^{{]*)", ptx)
        assert entry and re.findall(r"\.param\s+\.[ubs](\d+)", entry[1]) == lora.ABI
        assert ".maxntid 128, 1, 1" in entry[2] and ".minnctapersm 4" in entry[2]
        assert stats[name]["regs"] <= 128 and stats[name]["static_smem"] == 0
        small.check_sass(name, sections[name])  # Includes masked U16 vs FP32 bias loads and NaN propagation.


def test_sm86_production_cubin(tmp_path):
    if not (ops._find_nvcc() and ops._find_ptxas() and (audit.BIN / "cuobjdump").is_file()):
        pytest.skip("requires nvcc, ptxas and cuobjdump")
    digest = ops._source_digest()
    cubin = ops._compile_cubin(tmp_path, digest, 8, 6)
    ptx = (tmp_path / f"jetfire_kernels_{digest}_compute80.ptx").read_text(encoding="utf-8")
    elf = audit.run_tool(tmp_path, "cuobjdump", "--dump-elf-symbols", cubin)
    expected = runner.host_manifest("sm86")
    assert len(expected) == 72 and ".target sm_80\n" in ptx
    assert sorted(re.findall(r"\.entry\s+(\w+)\s*\(", ptx)) == expected
    assert sorted(re.findall(r"STO_ENTRY\s+(\S+)", elf)) == expected
