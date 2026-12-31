"""Offline checks for the production SM75 U3 and compute_80 translation units."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from library.quantization import _jetfire_cuda_ops as ops
from scripts.quantization import audit_sm75_cubin as base
from scripts.quantization import audit_sm75_lora as lora


def test_cuda_toolkit_precedence(tmp_path, monkeypatch):
    home, alternate, path = (tmp_path / name for name in ("home", "alternate", "path"))
    for root in (home, alternate, path):
        nvcc = root / "bin" / "nvcc"
        nvcc.parent.mkdir(parents=True)
        nvcc.touch(mode=0o755)
    monkeypatch.setenv("PATH", str(path / "bin"))
    monkeypatch.setenv("CUDA_HOME", str(home))
    monkeypatch.setenv("CUDA_PATH", str(alternate))
    assert base.cuda_bin() == home / "bin"
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "missing"))
    assert base.cuda_bin() == alternate / "bin"
    monkeypatch.delenv("CUDA_PATH")
    assert base.cuda_bin() == path / "bin"


@pytest.mark.parametrize("header", ["jetfire_sm75_lora.cuh", "jetfire_sm86_tail_exp.cuh"])
def test_header_invalidates_build_cache(header, monkeypatch):
    path = ops._CSRC_DIR / header
    assert path in ops._source_files()
    if header == "jetfire_sm86_tail_exp.cuh":
        cu = ops._KERNEL_CU.read_text(encoding="utf-8")
        assert "JF_SM86_BENCH_ONLY" in cu and "jf_sm86_s12_g8" in cu
    digest = ops._source_digest()
    read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b"\n" if p == path else b""))
    assert ops._source_digest() != digest


def test_sm75_host_dispatch_and_bias_abi():
    source = ops._HOST_CPP.read_text(encoding="utf-8")
    host = re.sub(r"\s+", "", re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL))
    assert "std::array<CUfunction,std::size(jf_sm75_lora::names)>sm75_lora_fns{};" in host
    load = host.split("voidload_device(", 1)[1].split("DeviceState&ensure_device_loaded(", 1)[0]
    assert "if(ds.is_sm75){for(size_ti=0;i<ds.sm75_lora_fns.size();++i)" in load
    assert "name=jf_sm75_lora::names[i];auto&fn=ds.sm75_lora_fns[i];" in load
    assert "cuModuleGetFunction(&fn,ds.mod,name)" in load
    assert "cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,jf_sm75_lora::smem_bytes)" in load
    assert "ds.sm75_lora_fns.fill(nullptr);" in load.split("catch(...)", 1)[1]

    gemm = host.split("Tensorjf_gemm_internal(", 1)[1].split("Tensorcuda_linear_forward(", 1)[0]
    # Select by the physical output type, including BF16 and mixed-bias promotion.
    promotion = gemm.index("bias_opt->scalar_type()!=out_dtype)){out_dtype=torch::kFloat32;}")
    conversion = gemm.index("bias_opt->to(out_dtype).contiguous()")
    guard = gemm.index("(!bias_ptr||bias_c.scalar_type()==out_dtype)")
    select = gemm.index("jf_sm75_lora::index(R,left_e8m0,right_e8m0,out_dtype==torch::kFloat32)")
    assert promotion < conversion < guard < select
    assert "if(ds.is_sm75&&has_lora&&sm75_fused_lora_enabled()){" in gemm[:select]
    assert "if(idx>=0)sm75_lora_fn=ds.sm75_lora_fns[idx];" in gemm
    assert "fuse_lora_in_kernel=sm75_lora_fn!=nullptr||(!ds.is_sm75&&" in gemm
    assert "if(fuse_lora_in_kernel){constautolora_dtype=ds.is_sm75?torch::kHalf:torch::kBFloat16;" in gemm
    for arg in ("h", "w"):
        assert f"lora_{arg}_opt->to(lora_dtype)" in gemm
    # Padded Np is the store stride. Using it for N would read past the last row of up.
    assert "n=(int)(sm75_lora_fn?logical_N:N)" in gemm
    assert "k=(int)(sm75_lora_fn?logical_K:K)" in gemm
    assert (
        "if(sm75_lora_fn){res=cuLaunchKernel(sm75_lora_fn,jf_sm75_lora::grid_size(mp,np),1,1,"
        "jf_sm75_lora::threads,1,1,jf_sm75_lora::smem_bytes,stream,params,nullptr);}"
        "else{res=cuLaunchKernel(checked_fn(ds,fn_id),"
    ) in gemm
    assert "if(has_lora&&!fuse_lora_in_kernel){returnjf_lora_up_add_internal(Y," in gemm


def test_sm75_switch_and_rank_table(tmp_path):
    """Exercise the host switch repeatedly in one process without a CUDA context."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires g++")
    host = ops._HOST_CPP.read_text(encoding="utf-8")
    switch = re.search(r"static inline bool sm75_fused_lora_enabled\(\) \{.*?^\}", host, re.MULTILINE | re.DOTALL)
    assert switch
    source = r"""
    #include <cassert>
    #include <cstdio>
    #include <cstdlib>
    #include <string_view>
    #include "jetfire_sm75_lora.cuh"
    """ + switch[0] + r"""
    int main() {
        constexpr auto key = "JETFIRE_SM75_FUSED_LORA";
        unsetenv(key);
        assert(sm75_fused_lora_enabled());
        setenv(key, "0", 1);
        assert(!sm75_fused_lora_enabled());
        setenv(key, "invalid", 1);
        assert(!sm75_fused_lora_enabled());
        setenv(key, "1", 1);
        assert(sm75_fused_lora_enabled());
        namespace u3 = jf_sm75_lora;
        static_assert(u3::threads == 256 && u3::smem_bytes == 32768);
        static_assert(u3::index(0, true, true, false) < 0 && u3::index(65, true, true, false) < 0);
        for (int r = 1; r <= 64; ++r) {
            for (int mode = 0; mode < 4; ++mode) {
                assert(u3::index(r, !(mode & 1), false, mode & 2) < 0);
                int id = u3::index(r, !(mode & 1), true, mode & 2);
                assert(id >= 0 && id < 12);
                puts(u3::names[id]);
            }
        }
    }
    """
    binary = tmp_path / "switch"
    subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", base.CSRC, "-x", "c++", "-", "-o", binary],
        input=source, text=True, check=True, timeout=20,
    )
    names = subprocess.check_output([binary], text=True, timeout=5).splitlines()
    assert names == list(lora.U3[:4] * 16 + lora.U3[4:8] * 16 + lora.U3[8:] * 32)


@pytest.mark.parametrize(("compute", "sm", "count"), [(75, 75, 39), (80, 86, 75)])
def test_production_symbols_and_resources(tmp_path, compute, sm, count):
    for tool in ("nvcc", "ptxas", "cuobjdump", "nvdisasm"):
        if not (base.BIN / tool).is_file():
            pytest.skip(f"missing offline CUDA 12.8 tool: {tool}")
    if sm == 75:
        assert base.LORA_U3 == lora.U3
        expected = base.PRODUCTION_ENTRIES
        log, sass = base.compile_unit(tmp_path, ops._KERNEL_CU, "sm75")
    else:
        host = ops._HOST_CPP.read_text(encoding="utf-8")
        table = re.search(r"\bkFnNames\[\w*\]\s*=\s*\{([^}]+)\}", host)
        assert table
        expected = frozenset(re.findall(r'"(jf_\w+)"', table[1]))
        base.run_tool(
            tmp_path, "nvcc", *base.CCBIN, "-std=c++17", "-O3",
            "-arch=compute_80", "-code=compute_80", "-ptx", "-I", base.CSRC, ops._KERNEL_CU, "-o", "sm86.ptx",
        )
        log = base.run_tool(tmp_path, "ptxas", "-arch=sm_86", "-O3", "-v", "sm86.ptx", "-o", "sm86.cubin")

    ptx = (tmp_path / f"sm{sm}.ptx").read_text(encoding="utf-8")
    assert f".target sm_{compute}\n" in ptx
    entries = re.findall(r"\.entry\s+([\w.$]+)\s*\(([^)]*)\)", ptx)
    elf = base.run_tool(tmp_path, "cuobjdump", "--dump-elf-symbols", f"sm{sm}.cubin")
    assert len(expected) == count
    assert sorted(name for name, _ in entries) == sorted(expected)
    assert sorted(re.findall(r"STO_ENTRY\s+(\S+)", elf)) == sorted(expected)
    stats = base.parse_ptxas(log, expected)
    if sm == 75:
        assert not lora.FORBIDDEN_PTX.search(ptx)
        assert not lora.FORBIDDEN_SASS.search(sass)
        lora.check_ptx(ptx, expected=expected)
        report = base.audit(log, sass, 56, production=True)
        assert not report["failures"]
        assert report["kernels"].keys() == set(base.PRODUCTION) | set(lora.U3)
        for name, args in entries:
            row = stats[name]
            assert row["spill_loads"] == row["spill_stores"] == row["stack_frame"] == 0, name
            if name in lora.U3:
                assert re.findall(r"\.param\s+\.[ubs](\d+)", args) == lora.ABI, name
                assert row["regs"] <= 128 and row["static_smem"] == 0, name
                kernel = report["kernels"][name]
                assert kernel["regs"] == row["regs"] and kernel["threads"] == 256
                assert kernel["smem"] == kernel["dynamic_smem"] == 32768
                assert (kernel["cta_per_sm"], kernel["warps_per_sm"]) == (2, 16)
                mix = kernel["sass"]
                assert (mix["IMMA.8816"], mix["HMMA.1688"], mix["BAR.SYNC"]) == (256, 32, 5)
                assert mix["LDG.E.128"] == 10 and mix["k32"]["LDG.E.128"] == 8
                assert (mix["STG.E.128"], mix["STG.E.64"]) == ((0, 32) if "_fp32_" in name else (8, 0))
        _reject_bad_u3(log, sass)


def _reject_bad_u3(log, sass):
    name = lora.U3[-1]
    prefix, marker, body = log.partition(f"Function properties for {name}")
    assert marker
    bad = prefix + marker + body.replace("bytes cmem[0]", "bytes smem", 1)
    report = base.audit(bad, sass, 56, production=True)
    assert any(name in error and "SMEM" in error for error in report["failures"])
    prefix, marker, body = sass.partition(f".text.{name},")
    assert marker
    with pytest.raises(ValueError, match=rf"{name}.*vector loads/stores"):
        base.audit(log, prefix + marker + body.replace("STG.E.64", "STG.E.128", 1), 56, production=True)
