"""Offline SM75 contracts and physical T10 U3 and GradScaler regressions."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from library.quantization import _jetfire_cuda_ops as ops
from library.training import precision_policy
from library.training.compat.policy import _CompatBuilder
from library.training.compat.quant_checks import _check_jetfire_compat
from scripts.quantization import audit_sm75_cubin as audit

_CSRC = Path(__file__).resolve().parents[1] / "library/quantization/csrc"
_CUDA_BIN = audit.BIN
_KERNELS = _CSRC / "jetfire_cuda_kernels.cu"
_GEMM = _CSRC / "jetfire_sm75_gemm.cuh"
_HOST = _CSRC / "jetfire_cuda_host.cpp"
_FORMATS = ("fp32", "e8m0")
_GEMMS = tuple(
    f"jf_sm75_{left}_{right}_{out}"
    for out in ("fp16", "fp32")
    for right in ("e8", "fp")
    for left in ("e8", "fp")
)
_AUX = (
    "jf_tr_64x64_u8", "jf_tr_64x64_f32",
    *(f"jf_q_{dtype}_{suffix}" for dtype in ("bf16", "fp16", "fp32") for suffix in ("e8", "e8_sr", "fp", "sr")),
    *(f"jf_q_{dtype}_k128" for dtype in ("bf16", "fp16", "fp32")),
)


def test_sm75_compat_fp16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))
    args = SimpleNamespace(
        base_compute="w8a8_jetfire", mixed_precision="bf16",
        jetfire_mode="bidirectional_int8", jetfire_backward_scale="fp32",
    )
    precision_policy.resolve_mixed_precision(args)
    assert args.mixed_precision == "fp16"
    assert "sm_75" in args._mixed_precision_source

    def check(transfer="bf16", **overrides):
        result = _CompatBuilder()
        _check_jetfire_compat(
            result, vars(args) | overrides, active=True, block_swap_enabled=True,
            transfer_dtype=transfer, torch_compile=False,
        )
        assert not result.warnings
        return [issue.code for issue in result.errors]

    assert check() == []
    assert check(jetfire_backward_scale="e8m0") == []
    assert check(jetfire_mode="unknown") == ["invalid_jetfire_mode"]
    assert check(jetfire_backward_scale="fp16") == ["invalid_jetfire_backward_scale"]
    assert check(transfer="int8") == ["jetfire_block_swap_int8_mutex"]


def test_sm75_target_cache_isolation(monkeypatch):
    targets = {
        (7, 5): "75", (8, 0): "80", (8, 6): "80", (8, 9): "80",
        (9, 0): "80", (7, 0): None, (6, 1): None,
    }
    for capability, target in targets.items():
        assert ops._ptx_target_for_capability(*capability) == target

    digest = ops._source_digest()
    read_bytes = Path.read_bytes
    for header in (_GEMM, _CSRC / "jetfire_arch_traits.cuh"):
        with monkeypatch.context() as patch:
            def modified(path, name=header.name):
                return read_bytes(path) + (b"\n" if path.name == name else b"")

            patch.setattr(Path, "read_bytes", modified)
            assert ops._source_digest() != digest, header.name
        assert ops._source_digest() == digest

    # Record actual compiler arguments and cache hits, without loading a driver.
    outputs = {}

    def capture(cmd, destination):
        assert destination.name not in outputs
        outputs[destination.name] = list(map(str, cmd))
        destination.touch()

    monkeypatch.setattr(ops, "_find_nvcc", lambda: str(_CUDA_BIN / "nvcc"))
    monkeypatch.setattr(ops, "_find_ptxas", lambda: str(_CUDA_BIN / "ptxas"))
    monkeypatch.setattr(ops, "_compile_to", capture)
    with tempfile.TemporaryDirectory() as tmp:
        for major, minor in ((7, 5), (8, 0), (8, 6), (7, 5)):
            cap = f"{major}{minor}"
            target = targets[major, minor]
            cubin = ops._compile_cubin(Path(tmp), digest, major, minor)
            assert cubin.name.endswith(f"_sm{cap}.cubin")
            assembler = outputs[cubin.name]
            assert f"-arch=sm_{cap}" in assembler
            ptx, = (Path(arg) for arg in assembler if arg.endswith(".ptx"))
            assert ptx.name.endswith(f"_compute{target}.ptx")
            assert f"-arch=compute_{target}" in outputs[ptx.name]
            assert f"-code=compute_{target}" in outputs[ptx.name]
    assert len(outputs) == 5  # two PTX targets, three device binaries


def _decode_e8m0(code):
    return np.uint32((int(code) << 23) | (0x400000 if code == 255 else 0)).view(np.float32)


def _reference_tile(tile, scale_format, stochastic_rounding, *, propagate):
    """Model CUDA fmaxf/fminf NaN selection and the K32 scale bit patterns."""
    tile_bad = not np.isfinite(tile).all()
    peak = np.fmax.reduce(np.abs(tile), axis=None, initial=np.float32(0))
    raw = peak / np.float32(127)
    if scale_format == "e8m0":
        bits = int(raw.view(np.uint32))
        exponent = (bits >> 23) + bool(bits & 0x7FFFFF)
        stored = min(254, max(1, exponent)) if peak else 0
        if propagate and tile_bad:
            stored = 255
        scale = _decode_e8m0(stored)
    else:
        stored = np.float32(np.nan) if propagate and tile_bad else raw
        scale = stored

    if propagate and tile_bad:
        return stored, scale, np.zeros_like(tile, dtype=np.int8)

    # Reuse one deterministic jitter sequence in both arms. Only the scale
    # carries the exception through the integer dot, independent of rounding.
    with np.errstate(invalid="ignore"):
        scaled = tile / scale if scale else np.zeros_like(tile)
        if stochastic_rounding:
            scaled += np.random.default_rng(75).random(tile.shape, dtype=np.float32) - 0.5
        codes = np.rint(np.fmin(np.fmax(scaled, -127), 127)).astype(np.int8)
    return stored, scale, codes


@pytest.mark.parametrize("scale_format", _FORMATS)
@pytest.mark.parametrize("stochastic_rounding", [False, True], ids=["rn", "sr"])
@pytest.mark.parametrize("pattern", ["nan127", "posinf", "neginf", "cancel", "zero", "finite"])
def test_sm75_nonfinite_reference_oracle(scale_format, stochastic_rounding, pattern):
    values = {
        "nan127": [np.nan, 127], "posinf": [np.inf], "neginf": [-np.inf],
        "cancel": [np.inf, -np.inf], "zero": [], "finite": [96, -3.375, 0.625],
    }[pattern]
    tile = np.zeros((32, 32), dtype=np.float32)
    tile[0, :len(values)] = values
    old, old_scale, old_codes = _reference_tile(tile, scale_format, stochastic_rounding, propagate=False)
    stored, scale, codes = _reference_tile(tile, scale_format, stochastic_rounding, propagate=True)
    if pattern in ("zero", "finite"):
        assert stored == old
        np.testing.assert_array_equal(codes, old_codes)
        if pattern == "zero":
            assert scale == 0 and not codes.any()
        elif scale_format == "e8m0":
            assert stored == 127 and scale == 1
            assert codes[0, :3].tolist() == ([96, -4, 0] if stochastic_rounding else [96, -3, 1])
        else:
            assert scale == np.float32(96 / 127)
            assert codes[0, :3].tolist() == ([127, -5, 1] if stochastic_rounding else [127, -4, 1])
        return

    if pattern == "nan127":
        assert old_scale == 1
        assert old_codes[0, :2].tolist() == [-127, 127]
    elif scale_format == "e8m0":
        assert old == 254 and np.isfinite(old_scale)
        if pattern == "cancel":
            assert old_codes[0, :2].tolist() == [127, -127]
    else:
        # Legacy FP32 kept Inf as a scale. Only E8M0 capped its exponent.
        assert np.isposinf(old_scale)

    if pattern == "nan127" or (pattern == "cancel" and scale_format == "e8m0"):
        # Dot against all ones cancels *before* multiplying by the large scale.
        dot = int(old_codes[0].sum())
        assert dot == 0 and math.fma(dot, float(old_scale), 0.0) == 0.0

    if scale_format == "e8m0":
        assert stored == 255
    else:
        assert np.isnan(stored)
    assert np.isnan(scale) and scale.view(np.uint32) & 0x400000
    # A zero dot times a quiet NaN must still poison the FP32 accumulator.
    assert not codes.any()
    dot = float(codes[0].sum())
    assert math.isnan(math.fma(dot, float(scale), 0.0))
    zero = torch.zeros((), dtype=torch.float32, device="cpu")
    assert torch.isnan(torch.addcmul(zero, zero, zero.new_tensor(scale)))


def _source(path):
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)


def _body(source, name):
    """Top-level C++ definitions in these sources close at column zero."""
    match = re.search(rf"\b{name}\s*\([^;{{]*\)\s*\{{(.*?)^\}}", source, re.MULTILINE | re.DOTALL)
    assert match, f"missing definition of {name}"
    return re.sub(r"\s+", "", match[1])


def test_sm75_quant_nonfinite_source_guard():
    source = _source(_KERNELS)
    assert re.search(r"__CUDA_ARCH__\s*==\s*750\b", source)
    assert all(f'#include "{header}"' in source for header in (_GEMM.name, "jetfire_sm75_lora.cuh"))
    quant = _body(source, "jf_quant_warp_impl")

    check = quant.index("lane_bad|=!isfinite(v)")
    assert quant.index("v=vals[p][e]") < check < quant.index("fmaxf(")
    vote = re.search(r"tile_bad=\(?__any_sync\(0xffffffffu?,lane_bad\)", quant, re.IGNORECASE)
    assert vote and check < vote.start() < quant.index("__shfl_xor_sync")
    # K128 must publish all four warp flags before any of them reads a peer.
    group = quant[quant.index("ifconstexpr(K128)"):quant.index("if(tile_bad)")]
    assert "__shared__boolbad[4]" in group
    assert group.index("bad[wid]=tile_bad") < group.index("quant_group_max(local_max)") < group.index(
        "tile_bad=bad[0]|bad[1]|bad[2]|bad[3]"
    )
    assert "__syncthreads()" in _body(source, "quant_group_max")
    assert "!K128&&nt>=N_tiles" in quant[:check]

    poison = quant[quant.index("if(tile_bad)"):quant.index("floatinv_scale")]
    assert "ifconstexpr(IS_E8M0)((uint8_t*)S)[idx]=255u;" in poison
    assert "else((float*)S)[idx]=__uint_as_float(0x7fc00000u);" in poison
    assert "make_uint2(0u,0u)" in poison and "return;" in poison


def _assert_sm75_manifest(source):
    ids = re.search(r"enum\s+FnId\s*\{([^}]+)\}", source)[1].split(",")
    ids = [item.strip() for item in ids]
    assert ids[0].replace(" ", "").endswith("=0") and not any("=" in item for item in ids[1:])
    assert ids[8:16] == [name.replace("jf_sm75", "FN_128").upper() for name in _GEMMS]
    assert ids[24:26] == ["FN_TR_U8", "FN_TR_F32"]
    assert ids[40] == "FN_Q_FP32_K128"

    def names(table):
        array = re.search(rf"\b{table}\s*\[\w*\]\s*=\s*\{{([^}}]+)\}}", source)
        assert array, table
        return tuple(re.findall(r'"(\w+)"', array[1]))

    entries = re.findall(
        r"^JF_SM75_WAVE2\((\w+),\s*(\w+),\s*(\w+),\s*(\d+)\)", _source(_GEMM), re.MULTILINE,
    )
    assert names("kSm75GemmNames") == tuple(entry[0] for entry in entries) == _GEMMS
    for idx, (name, left, right, mode) in enumerate(entries):
        assert left == ("false" if idx & 1 else "true"), name
        assert right == ("false" if idx & 2 else "true"), name
        assert mode == ("2" if idx & 4 else "1"), name
    assert names("kFnNames")[24:41] == _AUX
    assert _body(source, "sm75_fn_name") == (
        "if(id>=FN_128_E8_E8_FP16&&id<=FN_128_FP_FP_FP32){"
        "returnkSm75GemmNames[id-FN_128_E8_E8_FP16];}"
        "if(id>=FN_TR_U8&&id<=FN_Q_FP32_K128)returnkFnNames[id];"
        "returnnullptr;"
    )


def test_sm75_host_wiring_guard():
    source = _source(_HOST)
    _assert_sm75_manifest(source)
    load = _body(source, "load_device")
    assert "ds.is_sm75=major==7&&minor==5;" in load
    assert "ds.is_sm86=major==8&&minor==6;" in load
    assert "ds.is_sm75?sm75_fn_name(i):kFnNames[i]" in load
    assert load.index("if(!name)continue;") < load.index("cuModuleGetFunction(&ds.fns[i],ds.mod,name)")
    assert re.search(r"\bkSmemSm75\s*=\s*32768\s*;", source)
    assert (
        "if(ds.is_sm75){if(i<FN_128_E8_E8_FP16||i>FN_128_FP_FP_FP32)continue;"
        "res=cuFuncSetAttribute(ds.fns[i],CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,kSmemSm75);"
    ) in load

    checked = _body(source, "checked_fn")
    assert checked.index("TORCH_CHECK(ds.fns[fn_id]!=nullptr,") < checked.index("returnds.fns[fn_id]")
    gemm = _body(source, "jf_gemm_internal")
    launch = gemm.index("cuLaunchKernel(checked_fn(ds,fn_id),grids-tail_tiles,")
    # The full G8 grid counts padded rows. Its fast divide relies on these element limits.
    assert "grid_rows=ds.is_sm75?M_pad:M;" in gemm[:launch]
    assert "grids=(unsignedint)(((grid_rows+BM-1)/BM)*((N+127)/128));" in gemm[:launch]
    for limits in ("left_codes.numel(),right_codes.numel(),M*N", "eff_Mp*eff_Kp,eff_Np*eff_Kp,M*eff_Np"):
        assert f"std::max({{{limits}}})<=std::numeric_limits<int>::max()" in gemm[:launch]

    # SM75 has no BF16 GEMM. Allocate FP32 before dispatch, then narrow the result.
    allocation = gemm.index("autoY=torch::empty({M,N},left_codes.options().dtype(out_dtype));")
    promotion = gemm[gemm.index("requested_dtype=out_dtype;"):allocation]
    assert "if((ds.is_sm75&&out_dtype==torch::kBFloat16)||" in promotion
    assert promotion.endswith("{out_dtype=torch::kFloat32;}")
    allowed = "if(ds.is_sm75){TORCH_CHECK((out_dtype==torch::kHalf||out_dtype==torch::kFloat32)"
    assert allowed in gemm[allocation:launch]
    assert "if(out_dtype!=requested_dtype)Y=Y.to(requested_dtype);" in gemm[launch:]

    assert "cuLaunchKernel(ds.fns[" not in gemm
    assert "cuLaunchKernel(checked_fn(ds,fn_id)," in _body(source, "jf_quantize_internal")
    assert "cuLaunchKernel(checked_fn(ds,right_e8m0?FN_TR_U8:FN_TR_F32)," in gemm
    assert "smem=ds.is_sm75?kSmemSm75:kSmem128;" in gemm
    assert "FN_128_E8_E8_FP16+scale_idx" in gemm and "FN_128_E8_E8_FP32+scale_idx" in gemm
    params = re.search(r"void\*params\[\]=\{([^}]+)\}", gemm)[1]
    assert params.split(",") == [
        "&a_ptr", "&rc_ptr", "&sa_ptr", "&rs_ptr", "&bias_ptr", "&y_ptr",
        "&m", "&n", "&k", "&mp", "&np", "&kp", "&mt", "&nt", "&kt", "&lh_ptr", "&lw_ptr", "&r_arg",
    ]
    assert "use_small_m=!ds.is_sm75&&" in gemm
    assert "aligned_eligible=ds.is_sm86&&" in gemm
    # SM75 can consume repeated K128 scales as four K32 tiles only for this layout.
    sm75 = re.search(r"if\(ds\.is_sm75\)\{([^{}]*)\}", gemm[:gemm.index("cuLaunchKernel(")])
    assert sm75, "missing SM75 validation before the first launch"
    guard = "TORCH_CHECK(!k128||(transpose_right&&left_e8m0&&right_e8m0&&K%128==0),"
    assert guard in sm75[1]
    assert "TORCH_CHECK(!k128," not in gemm

    # Only SM86 can select the aligned K128 GEMMs.
    assert "use_k128=ds.is_sm86&&aligned_eligible&&k128&&transpose_right&&left_e8m0&&K%128==0;" in gemm
    k128 = re.search(r"if\(use_k128\)\{(.*?)\}elseif\(aligned_eligible\)\{", gemm)
    assert k128 and "smem=kSmemK128;" in k128[1]
    assert k128[1].count("FN_ALIGNED_K128") == gemm.count("FN_ALIGNED_K128") == 4
    assert "if(ds.is_sm86&&(fn_id==FN_ALIGNED_" in gemm
    assert "if(ds.is_sm86&&tail_tiles)" in gemm

    mode = _body(source, "check_linear_mode")
    assert 'mode=="forward_int8_backward_bf16"||mode=="bidirectional_int8"' in mode
    backward = _body(source, "cuda_linear_backward")
    assert backward.index("check_linear_mode(") < backward.index('if(mode=="forward_int8_backward_bf16")')
    dense = backward.split('if(mode=="forward_int8_backward_bf16")', 1)[1]
    assert dense.index("TORCH_CHECK(!ds.is_sm75,") < dense.index("at::matmul(")
    assert "jf_quantize_internal(grad_output," in backward and "jf_gemm_internal(" in backward


def test_sm75_burst_coordinates():
    """Exercise the actual grid and batch address arithmetic on the CPU."""
    compiler = shutil.which("g++")
    if not compiler or not (audit.CUDA_INCLUDE / "vector_functions.h").is_file():
        pytest.skip("requires g++ and CUDA vector headers")
    header = _source(_GEMM)
    sector = re.search(
        r"template<int BK>\s+__device__ __forceinline__ int sector\(.*?^}", header, re.MULTILINE | re.DOTALL,
    )
    assert sector
    batch = header[header.index("__device__ __forceinline__ unsigned grid_div"):header.index("struct Warp :")]
    # Exercise both extremes of the fast divide error, using CPU bit casts
    # and aligned vector reads. No driver or device code is linked.
    code = r"""
    #include <vector_functions.h>
    #include <algorithm>
    #include <cassert>
    #include <cmath>
    #include <cstdint>
    #include <cstring>
    using std::min;
    constexpr int stage_bytes = 8192;
    uint3 threadIdx;
    float direction;
    float __uint_as_float(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
    float __fdividef(float x, float y) {
        return std::nextafter(std::nextafter(x / y, direction), direction);
    }
    unsigned __float2uint_rn(float x) { return std::nearbyint(x); }
    uint4 __ldg(const uint4* p) { return *p; }
    """ + sector[0] + batch + r"""
    void grid(int mp, int n) {
        unsigned pid = 0;
        for (int top = 0; top < mp; top += 1024) {
            for (int c = 0; c < n; c += 128) {
                for (int r = top; r < min(top + 1024, mp); r += 128) {
                    int2 t = origin(pid++, mp, n);
                    assert(t.x == r && t.y == (top / 1024 % 2 ? n - c - 128 : c));
                }
            }
        }
    }
    void tail(int mp, int kp) {
        // Label each 16-byte input vector by its offset, A followed by B.
        uint4 src[512 * 16], dst[4 * stage_bytes / 16];
        for (unsigned i = 0; i < 512 * 16; ++i) src[i] = make_uint4(i, 0, 0, 0);
        auto a = reinterpret_cast<const int8_t*>(src);
        for (int k = 0; k < kp; k += 128) {
            for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
                load_batch(reinterpret_cast<int8_t*>(dst), a, a + mp * kp, make_int2(128, 128), mp, kp, k);
            for (int r = 0; r < 256; ++r) {
                int row = r < 128 ? min(128 + r, mp - 1) : mp + r;
                for (int c = 0; c < 128; c += 16) {
                    int sub = c / 32 * 32;
                    int offset = sub / 32 * stage_bytes + (sector<32>(r, c % 32) ^ sub);
                    assert(dst[offset / 16].x == (row * kp + min(k + c, kp - 16)) / 16);
                }
            }
        }
    }
    int main() {
        for (float limit : {-INFINITY, INFINITY}) {
            direction = limit;
            for (int mp = 128; mp <= 3072; mp += 32) grid(mp, 17 * 128);
            grid(128, (INT32_MAX / 32 / 128) * 128);  // M=1, Kp=32
            grid((INT32_MAX / 128 / 32) * 32, 128);
            grid(1056, (INT32_MAX / 1056 / 128) * 128);
        }
        for (int mp = 160; mp <= 256; mp += 32)
            for (int kp = 32; kp <= 256; kp += 32) tail(mp, kp);
    }
    """
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "coordinates"
        subprocess.run(
            [compiler, "-std=c++17", "-O2", "-I", audit.CUDA_INCLUDE, "-x", "c++", "-", "-o", binary],
            input=code, text=True, check=True, timeout=20,
        )
        subprocess.run([binary], check=True, timeout=5)


def _compile(directory, source, arch, *, audit_spills):
    """Build PTX for the whole unit, then assemble the eight GEMMs once."""
    ptx = directory / "kernels.ptx"

    def run(tool, *args):
        proc = subprocess.run(
            [_CUDA_BIN / tool, *args], cwd=directory, capture_output=True, text=True, timeout=30, check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return proc.stdout + proc.stderr

    # Keep production optimization for the spill check. Symbol-only builds can compile fast.
    fast = () if audit_spills else ("-Ofc=max",)
    run(
        "nvcc", *audit.CCBIN, "-std=c++17", "-O3", *fast, f"-arch=compute_{arch}", f"-code=compute_{arch}",
        "-ptx", "-I", _CSRC, source, "-o", ptx,
    )
    log = None
    if audit_spills:
        log = run(
            "ptxas", "-arch=sm_75", "-O3", "-v", "-e", ",".join(_GEMMS),
            ptx, "-o", directory / "kernels.cubin",
        )
    return ptx.read_text(encoding="utf-8"), log


def _assert_sm75_ptx(ptx, log, entries):
    forbidden = ("cp.async", "L2::256B", "m16n8k32", "cvt.rn.bf16", "m16n8k16")
    assert not [op for op in forbidden if op in ptx]
    assert "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32" in ptx
    for name in _GEMMS:
        # Six pointers, nine extents, two LoRA pointers and rank.
        widths = re.findall(r"\.param\s+\.[ubs](\d+)", entries[name])
        assert widths == ["64"] * 6 + ["32"] * 9 + ["64", "64", "32"], name
        launch = re.search(rf"\.entry\s+{name}\s*\([^)]*\)([^{{]*)", ptx)
        assert launch and ".maxntid 256, 1, 1" in launch[1] and ".minnctapersm 2" in launch[1], name
    if log is not None:
        for name, stats in audit.parse_ptxas(log, frozenset(_GEMMS)).items():
            assert stats["stack_frame"] == stats["spill_stores"] == stats["spill_loads"] == 0, (name, stats)
            assert stats["regs"] <= 128 and stats["static_smem"] == 0, (name, stats)


@pytest.mark.parametrize("unit", ["header", "compute_75", "compute_80"])
def test_sm75_ptx_allowlist_and_symbols(unit):
    audit_spills = unit == "compute_75"
    for tool in (("nvcc", "ptxas") if audit_spills else ("nvcc",)):
        if not (_CUDA_BIN / tool).is_file():
            pytest.skip(f"offline CUDA 12.8 tool missing: {_CUDA_BIN / tool}")

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        source = _KERNELS
        if unit == "header":
            source = directory / "standalone.cu"
            checks = [f"static_assert({name}_smem_bytes == 32768 && {name}_threads == 256);" for name in _GEMMS]
            source.write_text('#include "jetfire_sm75_gemm.cuh"\n' + "\n".join(checks) + "\n", encoding="utf-8")
        arch = "80" if unit == "compute_80" else "75"
        ptx, log = _compile(directory, source, arch, audit_spills=audit_spills)

    symbols = re.findall(r"\.entry\s+(\w+)\s*\(([^)]*)\)", ptx)
    entries = dict(symbols)
    assert len(entries) == len(symbols)
    if unit == "compute_80":
        assert len(entries) == 75
        assert not any(name.startswith("jf_sm75_") for name in entries)
        assert "jf_aligned_k128" in entries
        assert "jf_tr_128x64_u8" in entries
    else:
        _assert_sm75_ptx(ptx, log, entries)
        if unit == "compute_75":
            expected = set(_GEMMS + _AUX + audit.LORA_U3 + audit.BM64) | {"jf_lora_up_add_fp16"}
            assert len(entries) == 40 and entries.keys() == expected, (
                entries.keys() - expected, expected - entries.keys(),
            )


@pytest.fixture
def sm75_device():
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.random.fork_rng(devices=[device.index]):
        torch.cuda.manual_seed(7517)
        yield device


_HAS_SM75 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 5)


def _u3_operand(rows, k, fmt, device):
    # The FP32 scale 3/256 cannot be represented by E8M0. For K128 only
    # the first K32 tile sees the peak. The next tile must still round
    # half-integers to even using the shared scale, unlike K32 quantization.
    data = torch.randint(-3, 4, (rows, k), device=device, dtype=torch.int8).half()
    stride = 128 if fmt == "e8m0_k128" else 32
    data[::32, ::stride] = 127
    if fmt == "e8m0_k128":
        data[:, 32::128] += 0.5
    scale = 3 / 256 if fmt == "fp32" else 1 / 128
    return data * scale, data.float().round_().mul_(scale)


@pytest.mark.hardware
@pytest.mark.skipif(not _HAS_SM75, reason="requires physical T10/SM75 GPU")
@pytest.mark.parametrize("m", [129, 4608])
@pytest.mark.parametrize("scale_format,rank,bias_dtype", [
    ("e8m0", 16, torch.float16),
    ("fp32", 32, torch.float32),  # mixed bias selects the promoted U3 store
    ("e8m0_k128", 64, torch.float16),
])
def test_t10_sm75_u3_forward_backward(sm75_device, monkeypatch, m, scale_format, rank, bias_dtype):
    device = sm75_device
    n, k = 3072, 8192
    monkeypatch.setenv("JETFIRE_SM75_FUSED_LORA", "1")
    ext = ops.ensure_jetfire_cuda_loaded(device=device)
    assert ext is not None, ops._FAILED_REASON
    weight_format = "e8m0_k128" if scale_format == "e8m0_k128" else "e8m0"
    x, x_ref = _u3_operand(m, k, scale_format, device)
    weight, w_ref = _u3_operand(n, k, weight_format, device)
    if weight_format == "e8m0_k128":
        codes, scales = ext.jf_quantize_k128(weight)
    else:
        codes, scales = ext.jf_quantize(weight, True, False, 0)
    assert torch.all(scales == 120)  # E8M0 exponent -7, repeated in all four K32 slots
    torch.testing.assert_close(codes.float() / 128, w_ref, rtol=0, atol=0)

    def small(*shape):
        return torch.randint(-1, 2, shape, device=device, dtype=torch.int8).half() / 128

    x.requires_grad_()
    hidden = small(m, rank).requires_grad_()
    up = small(n, rank).requires_grad_()
    bias = small(n).to(bias_dtype)
    dy = small(m, n)
    before = ops.get_native_dispatch_stats(device.index)
    assert before is not None
    y = torch.ops.dragon_jetfire.linear_lora_forward.default(
        x, codes, scales, bias, None, hidden, up, n, k, scale_format, weight_format,
        "bidirectional_int8", "e8m0", False,
    )
    after = ops.get_native_dispatch_stats(device.index)
    assert after is not None and after["sm75_u3"] == before["sm75_u3"] + 1
    dx, dh, dw = torch.autograd.grad(y, (x, hidden, up), dy)
    # All products are multiples of 2^-15. Integer partial sums fit in
    # FP32, including the long K=8192 dot. dY is E8M0-exact as well.
    with torch.no_grad():
        expected = x_ref @ w_ref.T + hidden.float() @ up.float().T + bias.float()
        torch.testing.assert_close(y, expected.half(), rtol=0, atol=0)
        torch.testing.assert_close(dx, (dy.float() @ w_ref).half(), rtol=0, atol=0)
        torch.testing.assert_close(dh, (dy.float() @ up.float()).half(), rtol=0, atol=0)
        torch.testing.assert_close(dw, (dy.float().T @ hidden.float()).half(), rtol=0, atol=0)


@pytest.mark.hardware
@pytest.mark.skipif(not _HAS_SM75, reason="requires physical T10/SM75 GPU")
@pytest.mark.parametrize("scale_format", _FORMATS)
@pytest.mark.parametrize("stochastic_rounding", [False, True], ids=["rn", "sr"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf], ids=["nan", "posinf", "neginf"])
@pytest.mark.parametrize("clip", [False, True], ids=["unclipped", "clipped"])
def test_sm75_hardware_gradscaler_overflow(sm75_device, scale_format, stochastic_rounding, bad, clip):
    """Only the native INT8 backward connects the poisoned dy to the optimizer."""
    ext = ops.ensure_jetfire_cuda_loaded(device=sm75_device)
    assert ext is not None, ops._FAILED_REASON
    weight = torch.eye(128, device="cuda", dtype=torch.float16)
    codes, scales = ext.jf_quantize(weight, True, False, 0)
    param = torch.nn.Parameter(torch.ones_like(weight, dtype=torch.float32))
    optimizer = torch.optim.SGD([param], lr=0.1)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    before = param.detach().clone()
    output = torch.ops.dragon_jetfire.linear_forward.default(
        param.half(), codes, scales, None, None, 128, 128, "e8m0", "e8m0",
        "bidirectional_int8", scale_format, stochastic_rounding,
    )
    assert torch.isfinite(output).all()
    dy = torch.ones_like(output)
    dy[0, 0] = bad
    scaler.scale(output).backward(dy)
    scaler.unscale_(optimizer)
    assert torch.isnan(param.grad[0, 0])
    assert torch.isfinite(param.grad[32:]).all()
    if clip:
        norm = torch.nn.utils.clip_grad_norm_([param], 1.0)
        assert not torch.isfinite(norm)
    scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    assert scaler.get_scale() == scale * scaler.get_backoff_factor()
    assert torch.equal(param, before)
