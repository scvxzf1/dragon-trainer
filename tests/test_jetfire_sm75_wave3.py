"""CPU-only Wave 3 regressions. Skip only while the corresponding patch is absent."""

from __future__ import annotations

import ast
import itertools
import operator
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bench import jetfire_sm75_t10_accept as bench

ROOT = Path(__file__).resolve().parents[1]
QUANT = ROOT / "library/quantization"
CSRC = QUANT / "csrc"


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


def test_bench_dry_run_and_tail_slide():
    result = subprocess.run(
        [sys.executable, "bench/jetfire_sm75_t10_accept.py", "--dry-run"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    rows = [line for line in result.stdout.splitlines() if line.startswith("M=")]
    assert len(rows) == 7
    assert "M=4589 N=16384 K=3072 Mp=4608 slide=0 crop=19" in rows[-2]
    assert "M=4573 N=16384 K=3072 Mp=4576 slide=32 crop=3" in rows[-1]
    assert all("arms=P,L,U,F,B0,A,B,C,D" in row for row in rows)
    assert "B BN=64 CTAs=9216 waves=[165, 83, 55]" in result.stdout
    assert "K32=-96 single-K=0" in result.stdout
    assert bench.parse_args(["--plan-only"]).dry_run

    # Different products along both block axes. A full-K dot cancels every
    # element, but the two separately scaled dots never cancel.
    a = torch.ones((64, 64), device="cpu", dtype=torch.int8)
    b = a.clone()
    b[:, 32:] = -1
    sa = torch.tensor([[127, 128], [126, 129]], device="cpu", dtype=torch.uint8)
    sb = torch.tensor([[127, 128], [128, 128]], device="cpu", dtype=torch.uint8)
    expected = torch.tensor([[-96, -64], [-240, -224]], device="cpu", dtype=torch.float32)
    expected = expected.repeat_interleave(32, 0).repeat_interleave(32, 1)
    assert not torch._int_mm(a, b.T).any()
    assert torch.equal(bench.k32_reference(a, b, sa, sb), expected)
    hidden = torch.ones((61, 16), device="cpu", dtype=torch.float16)
    up = torch.ones((64, 16), device="cpu", dtype=torch.float16)
    actual = bench.k32_reference(a, b, sa, sb, hidden=hidden, up=up)
    assert torch.equal(actual, expected[:61] + 16)


def test_bench_schedule_and_gates(monkeypatch, capsys):
    order = list(bench.schedule())
    for arm in bench.ARMS:
        assert [i for i, name in order if name == arm] == list(range(20))
    for first, second in (("P", "F"), ("L", "U")):
        pair = "".join("A" if name == first else "B" for _, name in order if name in (first, second))
        assert pair == "ABBABAAB" * 5
    bf16 = [[name for i, name in order if i == w and name in bench.BF16] for w in range(20)]
    assert len({tuple(row) for row in bf16}) == 10
    assert bf16[:2] == [["B0", "A", "B", "C", "D"], ["B0", "D", "C", "B", "A"]]
    assert bench.aggregate([1.0] * 20)["stable"]
    assert not bench.aggregate([1.0, 1.2] * 10)["stable"]
    with pytest.raises(ValueError, match="incomplete or invalid"):
        bench.aggregate([1.0] * 19)
    with pytest.raises(SystemExit) as error:
        bench.parse_args(["--dry-run", "--rank", "0"])
    assert error.value.code == 2
    capsys.readouterr()
    monkeypatch.setattr(bench, "smi", lambda *_: pytest.fail("empty mask must fail before nvidia-smi"))
    assert bench.main([]) == 2
    message = capsys.readouterr()
    assert not message.out and len(message.err.splitlines()) == 1
    assert "CUDA_VISIBLE_DEVICES" in message.err and "Traceback" not in message.err
    assert bench.pci_id("00000000:af:00.0") == bench.pci_id("0000:AF:00.0")
    assert bench.TDP_MARK_W == 142.5


def _source(name):
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", (CSRC / name).read_text(encoding="utf-8"), flags=re.DOTALL)


def _body(source, name):
    match = re.search(rf"\b{name}\s*\([^;{{]*\)\s*\{{(.*?)^\}}", source, re.MULTILINE | re.DOTALL)
    assert match, f"missing definition of {name}"
    return match[1]


def _compact(text):
    return re.sub(r"\s+", "", text)


def _raw_checks(body, kernel, names):
    # Both paths call record(), but only the scalar path names the BF16 result.
    # Trace the bad flag passed to each call back to its own raw loads.
    stats = re.search(r"\bFusedQuantStats\s+(\w+)", body)
    assert stats, kernel
    assert re.search(rf"emit_quant_tile32_warp\([^;]*\b{stats[1]}\b", body), kernel
    calls = list(re.finditer(rf"\b{stats[1]}\s*\.\s*record\([^;]+,\s*(\w+)\s*,[^;]+\);", body))
    assert len(calls) == 2, kernel
    start = 0
    for call in calls:
        branch = body[start : call.start()]
        start = call.end()
        if kernel == "jf_fused_situ_glu_quant_bf16":
            branch = branch[: branch.index("tanhf(")]
        bad = re.search(rf"\b{call[1]}\s*=\s*([^;]+);", branch)
        assert bad, f"{kernel}: missing raw input check before activation"
        terms = _compact(bad[1]).split("||")
        for name in names:
            assert f"!isfinite({name})" in terms, (kernel, name, terms)
            assert re.search(rf"\b{name}\s*=\s*bf16_to_float\(", branch[: bad.start()]), kernel
        if kernel == "jf_norm_mod_q_stage2_bf16":
            assert "row_bad" in terms
    if kernel != "jf_norm_mod_q_stage2_bf16":
        assert "!k128&&nt>=K_tiles" in _compact(body)
        assert re.search(r"emit_quant_tile32_warp\([^;]+,\s*k128\);", body)


def test_w3_fused_quant_stats_guard():
    source = _source("jetfire_cuda_kernels.cu")
    if "FusedQuantStats" not in source:
        pytest.skip("Wave 3 CUDA FusedQuantStats pending")
    kernels = {
        "jf_fused_gelu_quant_bf16": ("v",),
        "jf_fused_swiglu_quant_bf16": ("gv", "uv"),
        "jf_fused_situ_glu_quant_bf16": ("hv", "gv"),
        "jf_norm_mod_q_stage2_bf16": ("x",),
    }
    for kernel, names in kernels.items():
        _raw_checks(_body(source, kernel), kernel, names)

    # Restrict to the fused path. The standalone Wave 2 quantizer already
    # contains an independent bad[4] reduction and both poison constants.
    record = _compact(source.split("struct FusedQuantStats", 1)[1].split("};", 1)[0])
    assert "lane_bad|=raw_bad||!isfinite(rounded)" in record
    assert "returnraw_bad?0x7fc0u:qh;" in record.lower()
    fused = _compact(_body(source, "emit_quant_tile32_warp"))
    assert re.search(r"__any_sync\(0xffffffffu?,stats\.lane_bad\)", fused.lower())
    assert re.search(r"__shared__(?:bool|int|unsigned|uint32_t)bad\[4\]", fused)
    write = re.search(r"bad\[(?:wid|warp(?:_id)?|threadIdx\.x>>5)\]=", fused)
    assert write
    read = re.search(r"bad\[0\]\|{1,2}bad\[1\]\|{1,2}bad\[2\]\|{1,2}bad\[3\]", fused)
    assert read and write.end() < read.start()
    between = fused[write.end() : read.start()]
    if "__syncthreads()" not in between:
        assert "quant_group_max(" in between
        assert "__syncthreads()" in _compact(_body(source, "quant_group_max"))
    assert "if(k128)" in fused[: write.start()]
    assert read.end() < fused.index("if(nt>=N_tiles)return;") < fused.index("if(tile_bad)")
    poison = fused.split("if(tile_bad)", 1)[1].split("return;", 1)[0]
    assert re.search(r"if\(is_e8m0\)[^;]*=255u?;", poison)
    assert "0x7fc00000" in poison.lower()
    assert re.search(r"make_uint2\(0u?,0u?\)", poison)


class _E8WithoutAssertions(ast.NodeTransformer):
    """Keep just the E8M0 path with the optional debug assertion disabled."""

    def visit_If(self, node):
        if isinstance(node.test, ast.Name) and node.test.id in ("CHECK_FINITE", "IS_E8M0"):
            self.generic_visit(node)
            return node.orelse if node.test.id == "CHECK_FINITE" else node.body
        return self.generic_visit(node)


def _check_triton_bad_stores(functions):
    # A multi-group CTA defers *all* stores on error. Only an isolated K32
    # tile or K128 group can zero codes without also erasing finite neighbours.
    quant = functions["_quantize_tiles"]
    body = ast.unparse(quant)
    assert "scaled, stored = _scale_tiles(tile, IS_E8M0, CHECK_FINITE, K128)" in body
    assert "any_bad = tl.max(stored.to(tl.int32), axis=None) == 255" in body
    (bad,) = [node for node in quant.body if isinstance(node, ast.If) and ast.unparse(node.test) == "any_bad"]
    (single,) = bad.body
    assert isinstance(single, ast.If) and not single.orelse
    assert ast.unparse(single.test) == "ROW_TILES == 1 and (K128 or COL_TILES == 1)"
    # The sentinel is carried by stored. None bypasses both rounding modes
    # and selects the INT8 zero fill in the shared store helper.
    (store,) = single.body
    assert ast.unparse(store).startswith("_store_tiles(Q, S, None, stored,")
    writer = functions["_store_tiles"]
    (zero,) = [
        node
        for node in writer.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "rounded is None"
    ]
    assert ast.unparse(zero.body) == "codes = tl.full((ROW_TILES, 32, COL_TILES, 32), 0, tl.int8)"
    writes = [
        node
        for node in ast.walk(writer)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "tl.store"
    ]
    assert any(
        ast.unparse(c.args[0]).startswith("Q +") and ast.unparse(c.args[1]).startswith("codes.reshape(")
        for c in writes
    )
    assert any(
        ast.unparse(c.args[0]).startswith("S +") and ast.unparse(c.args[1]) == "stored" for c in writes
    )
    assert "libdevice.rint" in ast.unparse(bad.orelse)
    assert "tl.rand" in ast.unparse(bad.orelse)
    assert ast.unparse(quant.body[-1]) == "return any_bad"
    entry = functions["_quantize_block_int8_2d_kernel"]
    assert "group_cols: tl.constexpr = 4 if K128 else 1" in ast.unparse(entry)
    (retry,) = [
        node for node in ast.walk(entry) if isinstance(node, ast.If) and ast.unparse(node.test) == "any_bad"
    ]
    assert "1, group_cols, IS_E8M0, CHECK_FINITE, STOCHASTIC, K128" in ast.unparse(retry)


def test_w3_triton_e8m0_nonfinite_guard():
    path = QUANT / "_jetfire_triton_kernels.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    scales = functions["_scale_tiles"]
    if "_quantize_tiles" not in functions and not any(
        isinstance(node, ast.Name) and "bad" in node.id for node in ast.walk(scales)
    ):
        pytest.skip("Wave 3 Triton max_bits bad path pending")
    _E8WithoutAssertions().visit(tree)
    statements = [ast.unparse(node) for node in scales.body]
    guard = f"bad = max_bits >= {0x7F800000}"
    assert guard in statements, "max_bits must flag non-finite inputs with CHECK_FINITE disabled"
    flag = statements.index(guard)
    assert any("tl.broadcast_to(tl.max(max_bits, 1)" in stmt for stmt in statements[:flag])
    assert any(stmt.startswith("stored = tl.where(bad, 255,") for stmt in statements[flag + 1 :])
    assert statements[-1] == "return (scaled, stored)"
    _check_triton_bad_stores(functions)
    # Oracle on raw bits, including negative NaNs, subnormals and the last
    # finite FP32 value. K128 broadcasts the worst of all four K32 stripes.
    values = np.array(
        [0, 0x80000000, 1, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7FC01234, 0xFF800001], dtype=np.uint32
    )
    tiles = np.zeros((8, 32, 4, 32), dtype=np.uint32)
    tiles[:, 7, 2, 19] = values
    max_bits = (tiles & 0x7FFFFFFF).max(axis=(1, 3))
    invalid = max_bits >= 0x7F800000
    np.testing.assert_array_equal(invalid, ~np.isfinite(tiles.view(np.float32)).all(axis=(1, 3)))
    invalid_group = max_bits.max(axis=1) >= 0x7F800000
    assert invalid_group.tolist() == [False] * 4 + [True] * 4
    assert np.where(invalid_group, 255, 127).tolist() == [127] * 4 + [255] * 4
    assert np.where(invalid_group, 0, 1).tolist() == [1] * 4 + [0] * 4


def _fake_devices(monkeypatch):
    """Two CUDA indices without allocating a CUDA tensor or opening a driver."""
    caps = ((8, 6), (7, 5))
    current = 0

    def index(device=None):
        if device is None:
            return current
        if isinstance(device, int):
            return device
        return torch.device(device).index

    def select(device):
        nonlocal current
        current = index(device)

    @contextmanager
    def guard(device):
        old = current
        select(device)
        try:
            yield
        finally:
            select(old)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(torch.cuda, "set_device", select)
    monkeypatch.setattr(torch.cuda, "device", guard)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: caps[index(device)])
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("unexpected CUDA initialization"))
    return select


def _isolated_loader(monkeypatch, ops, fail75):
    attempts = []

    def init_cubin(path, *args):
        sm = re.search(r"sm(\d+)", Path(path).name)[1]
        # The one-argument host ABI initializes the current CUDA device.
        # Record it here, since the loader catches exceptions from init.
        attempts.append((sm, torch.cuda.current_device()))
        if fail75 and sm == "75":
            raise RuntimeError("SM75-only init failure")

    def compile_cubin(cache_dir, digest, major, minor):
        return cache_dir / f"sm{major}{minor}.cubin"

    ext = SimpleNamespace(init_cubin=init_cubin)
    cpp = SimpleNamespace(_get_build_directory=lambda *a, **kw: str(ROOT), load=lambda **kw: ext)
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", cpp)
    monkeypatch.setattr(ops, "_EXT_MODULE", None)
    for name, value in vars(ops).items():
        if name.startswith(("_FAILED_", "_LOADED_")):
            empty = type(value)() if isinstance(value, (dict, set)) else None
            monkeypatch.setattr(ops, name, empty)
    monkeypatch.setattr(ops, "_cuda_ext_disabled", lambda: False)
    monkeypatch.setattr(ops, "_has_cuda_driver_lib", lambda: True)
    monkeypatch.setattr(ops, "_compile_cubin", compile_cubin)
    return ext, attempts


def test_w3_heterogeneous_dual_gpu_ops(monkeypatch):
    if "_LOADED_CAPS" not in (QUANT / "_jetfire_cuda_ops.py").read_text(encoding="utf-8"):
        pytest.skip("Wave 3 per-capability loader pending")
    from library import quantization
    from library.quantization import _jetfire_cuda_ops as ops

    # The loader imports these for CUDA schema registration. Keep this test
    # isolated from registration and any compiler or device discovery.
    for name in ("jetfire_triton", "jetfire_fused_nonlinear"):
        monkeypatch.setattr(quantization, name, SimpleNamespace(), raising=False)

    select = _fake_devices(monkeypatch)
    tensor = SimpleNamespace(device=torch.device("cuda:1"))
    ensure, loaded = ops.ensure_jetfire_cuda_loaded, ops.is_jetfire_cuda_loaded
    for fail75 in (False, True):
        with monkeypatch.context() as patch:
            ext, attempts = _isolated_loader(patch, ops, fail75)
            select(0)
            assert not loaded()
            assert ensure() is ext and loaded()
            assert not loaded(tensor.device)
            # Explicit tensor device wins over current device even on cold init.
            expected = None if fail75 else ext
            assert ensure(tensor.device) is expected
            assert attempts == [("86", 0), ("75", 1)]
            # No argument queries the process-wide host extension. Always
            # supply a device to check the cubin for a specific capability.
            assert torch.cuda.current_device() == 0 and loaded() and loaded(0)
            assert loaded(tensor.device) is (not fail75)
            assert not loaded(torch.device("cpu"))
            for device in (1, 0, 1, 0):
                select(device)
                success = device == 0 or not fail75
                assert loaded() and loaded(device) is success
                assert loaded(torch.device("cuda")) is success
                assert ensure() is (ext if success else None)
                assert loaded(0) and loaded(1) is (not fail75)
                assert torch.cuda.current_device() == device
            assert attempts == [("86", 0), ("75", 1)]
            assert (8, 6) in ops._LOADED_CAPS
            assert ((7, 5) in ops._LOADED_CAPS) is (not fail75)
            assert ops._FAILED_CAPS == ({(7, 5): "SM75-only init failure"} if fail75 else {})


def _extent(expr, values):
    """Evaluate only the integer and guard operations in the host padding code."""
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Lt: operator.lt,
        ast.NotEq: operator.ne,
        ast.BitAnd: operator.and_,
        ast.LShift: operator.lshift,
        ast.RShift: operator.rshift,
    }
    functions = {
        "max": max,
        "ceil_div": lambda a, b: (a + b - 1) // b,
        "round_up": lambda a, b: (a + b - 1) // b * b,
    }

    def visit(node):
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return ~visit(node.operand)
        if isinstance(node, ast.BinOp):
            return ops[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            return ops[type(node.ops[0])](visit(node.left), visit(node.comparators[0]))
        if isinstance(node, ast.BoolOp):
            combine = all if isinstance(node.op, ast.And) else any
            return combine(visit(value) for value in node.values)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return functions[node.func.id](*(visit(arg) for arg in node.args))
        raise AssertionError(f"unsupported dimension expression {expr}")

    expr = re.sub(r"(?:std::|<int64_t>|\(int64_t\)|(?<=\d)[uUlL]+\b)", "", expr)
    expr = expr.replace("ds.is_sm75", "sm75").replace("&&", " and ").replace("||", " or ")
    return visit(ast.parse(expr.strip(), mode="eval").body)


def _check_padding(source):
    gemm = _body(source, "jf_gemm_internal")
    guard = re.search(r"\bpad_sm75\s*=\s*([^;]+);", gemm)
    assert guard
    pad = re.search(r"if\s*\(pad_sm75\)\s*\{(.*?)\}\s*else\s+if\s*\(transpose_right\)", gemm, re.DOTALL)
    assert pad
    formulas = dict(re.findall(r"\b(eff_[MNK]p)\s*=\s*([^;]+);", pad[1]))
    for m, n, k in itertools.product((1, 96, 97, 128, 129), (127, 128, 129), (63, 64, 65)):
        mp, npad, kp = ((v + 31) // 32 * 32 for v in (m, n, k))
        values = {"M": m, "N": n, "K": k, "M_pad": mp, "N_pad": npad, "K_pad": kp}
        actual = tuple(_extent(formulas[key], values) for key in ("eff_Mp", "eff_Np", "eff_Kp"))
        expected = (max(128, mp), (n + 127) // 128 * 128, (k + 63) // 64 * 64)
        assert actual == expected, (m, n, k, formulas)
        # M is already packed in K32 rows. M=97/128/129 all bypass repacking
        # for N=128, K=64, whereas M=1/96 still need a full 128-row tile.
        assert _extent(guard[1], values | {"sm75": True}) is ((mp, n, k) != expected), (m, n, k)
        assert not _extent(guard[1], values | {"sm75": False})

    helper = _compact(_body(source, "sm75_pad_matrix"))
    assert helper.index("returnsrc.contiguous()") < helper.index("torch::zeros(") < helper.index("copy_(src)")
    padded = _compact(pad[1])
    assert "sm75_pad_matrix(left_codes.narrow(0,0,M).narrow(1,0,K),eff_Mp,eff_Kp)" in padded
    assert "sm75_pad_matrix(b.narrow(0,0,N).narrow(1,0,K),eff_Np,eff_Kp)" in padded
    assert "sm75_pad_matrix(left_scales,eff_Mp/32,eff_Kp/32)" in padded
    assert "sm75_pad_matrix(sb,eff_Np/32,eff_Kp/32)" in padded
    compact = _compact(gemm)
    assert compact.count("sm75_pad_matrix(") == padded.count("sm75_pad_matrix(")
    assert "elseif(transpose_right){r_c_tmp=aligned_right;r_s_tmp=right_scales;" in compact
    assert "right_codes.clone():right_codes;" in compact
    assert re.search(r"lc_c=pad_sm75\?[^;]+left_codes\.clone\(\):left_codes\)?;", compact)
    assert "ls_c=pad_sm75?padded_sa:left_scales;" in compact
    assert compact.index("logical_N=N;") < compact.index("N=N_pad=eff_Np;")
    assert "if(N!=logical_N)Y=Y.narrow(1,0,logical_N)" in compact


def test_w3_situ_fallback_and_sm75_padding_guard():
    source = _source("jetfire_cuda_host.cpp")
    situ = _body(source, "cuda_fused_situ_glu_quant_fwd")
    if "eff_Mp" not in source and "isfinite" not in situ:
        pytest.skip("Wave 3 SiTU fallback and SM75 padding pending")
    before, after = _compact(situ).split("tanh(", 1)
    assert re.search(r"isfinite\((?:hidden|h)\)", before)
    assert re.search(r"isfinite\((?:gate|g)\)", before)
    assert "jf_quantize_internal(" in after
    fallback = _compact(situ).split("jf_quantize_internal(", 1)[0]
    assert "where(" in fallback or "masked_fill" in fallback
    assert re.search(r"quiet_NaN|NAN|nan\(", fallback)
    _check_padding(source)
