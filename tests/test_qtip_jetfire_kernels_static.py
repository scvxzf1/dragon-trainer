"""CPU arithmetic and offline Triton checks. With CUDA hidden, never probe a driver."""

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import inspect
from itertools import count
import os
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl
import triton.language.core as tl_core
from triton._C.libtriton import ir, passes
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.compiler import make_backend
from triton.runtime.cache import get_cache_key
from triton.runtime.interpreter import InterpretedFunction
from triton.runtime.jit import compute_cache_key, create_function_from_signature

from library.quantization import _qtip_jetfire_kernels as fused
from library.quantization import jetfire_block_int8 as jetfire
from library.quantization import qtip_trellis as qtip
from library.quantization import qtip_triton
from library.quantization._qtip_bitshift import pack_kbit_codes, states_from_packed
from library.quantization.jetfire_triton import PackedBlockInt8Matrix, decode_e8m0_scales_u8, pack_reference_to_triton

FORMATS = ("e8m0", "fp32", "e8m0_k128")
DTYPES = (torch.bfloat16, torch.float16, torch.float32)
WEIGHT_KERNEL = fused._qtip_1mad_dequant_block_int8_kernel
WHT_KERNEL = fused._qtip_wht64_quantize_block_int8_kernel


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_tiles():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


@pytest.mark.parametrize(("kernel", "launcher", "constexprs"), [
    (WEIGHT_KERNEL, fused.launch_qtip_dequant_block_int8,
     ("PACKED_BYTES", "BITS", "L", "SEQ_LEN", "BLOCK_K", "IS_E8M0")),
    (WHT_KERNEL, fused.launch_qtip_wht64_quantize_block_int8,
     ("SIGN_MASK", "BLOCK_K", "IS_E8M0", "STOCHASTIC_ROUNDING")),
])
def test_jit_and_launch_contract(kernel, launcher, constexprs):
    tree = ast.parse(inspect.getsource(fused))
    assert isinstance(kernel, triton.runtime.JITFunction)
    assert tuple(kernel.arg_names[i] for i in kernel.constexprs) == constexprs
    functions = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    definition = functions[kernel.__name__]
    assert kernel.do_not_specialize == (["SR_SEED"] if kernel is WHT_KERNEL else [])
    annotations = {a.arg: ast.unparse(a.annotation) for a in definition.args.args if a.annotation}
    if kernel is WHT_KERNEL:
        assert annotations.pop("SR_SEED") == "tl.uint64"
        assert kernel.signature.parameters["STOCHASTIC_ROUNDING"].default is False
    assert annotations == dict.fromkeys(constexprs, "tl.constexpr")
    calls = [node for node in ast.walk(functions[launcher.__name__])
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)]
    call, = calls
    assert ast.unparse(call.func.value) == kernel.__name__
    assert len(call.args) == len(kernel.arg_names) - len(constexprs)
    options = ["num_warps"]
    if kernel is WHT_KERNEL:
        options.extend(["enable_fp_fusion", "enable_reflect_ftz"])
        assert all(ast.unparse(kw.value) == "not stochastic_rounding" for kw in call.keywords[-2:])
    assert [kw.arg for kw in call.keywords] == [*constexprs, *options]
    inspect.signature(kernel.fn).bind(*call.args, **{kw.arg: kw.value for kw in call.keywords if kw.arg in constexprs})


@pytest.mark.parametrize("fmt", FORMATS)
def test_sr_seed_runtime_specialization(fmt):
    # Run the JIT's actual binder and compiler key path with an offline target.
    target = GPUTarget("cuda", 80, 32)
    backend = make_backend(target)
    bind = create_function_from_signature(WHT_KERNEL.signature, WHT_KERNEL.params, backend)
    width = 128 if fmt == "e8m0_k128" else 64
    x = torch.empty((33, 64))
    q = torch.empty((64, width), dtype=torch.int8)
    s = torch.empty((2, width // 32), dtype=torch.float32 if fmt == "fp32" else torch.uint8)
    index = WHT_KERNEL.arg_names.index("SR_SEED")
    kwargs = {
        "SIGN_MASK": 5, "BLOCK_K": width, "IS_E8M0": fmt != "fp32", "STOCHASTIC_ROUNDING": True,
        "num_warps": 4, "enable_fp_fusion": False, "enable_reflect_ftz": False,
    }
    keys = set()
    for seed in (0, 1, 16, 2**32, 2**63, 2**64 - 1):
        args, specialization, extra = bind(x, q, s, 33, 64, 64, 1, width, seed, **kwargs)
        assert args["SR_SEED"] == seed
        assert specialization[index][0] == "u64"
        jit_key = compute_cache_key({}, specialization, extra)
        options, signature, constants, attrs = WHT_KERNEL._pack_args(backend, kwargs, args, specialization, extra)
        assert (index,) not in constants and not attrs.get((index,))
        source = ASTSource(WHT_KERNEL, signature, constants, attrs)
        keys.add((jit_key, get_cache_key(source, backend, options, env_vars={})))
    assert len(keys) == 1

    # Lower this specialization in memory through PTX, stopping before cubin.
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = source.make_ir(
        target, options, backend.get_codegen_implementation(options), backend.get_module_map(), context,
    )
    stages = {}
    backend.add_stages(stages, options, source.language)
    metadata = vars(options).copy()
    for stage in ("ttir", "ttgir", "llir", "ptx"):
        module = stages[stage](module, metadata)
    # The Philox scale is nextafter(2**-31, 0). Require separate FP32
    # round-to-nearest operations, then floor/ceil without flush-to-zero.
    assert any("mul.rn.f32" in line and "0f2FFFFFFF" in line for line in module.splitlines())
    assert "add.rn.f32" in module and "fma." not in module
    assert "cvt.rmi.f32.f32" in module and "cvt.rpi.f32.f32" in module
    assert ".ftz.f32" not in module


def test_next_sr_seed_concurrent_wrap(monkeypatch):
    start = 2**64 - 32
    monkeypatch.setattr(fused, "_STOCHASTIC_SEEDS", count(start))
    with ThreadPoolExecutor(max_workers=4) as pool:
        seeds = list(pool.map(lambda _: fused._next_sr_seed(), range(64)))
    assert sorted(seeds) == [*range(32), *range(start, 2**64)]


@InterpretedFunction
def _capture_sr_offsets(Out, OUT_K, BLOCK_K: tl.constexpr):
    # Write by program ID so overlapping counters cannot hide each other.
    rows, cols = fused._tile_indices.fn(OUT_K, BLOCK_K)
    offsets = fused._sr_offsets.fn(rows, cols, OUT_K)
    lanes = tl.arange(0, 32 * BLOCK_K)
    tl.store(Out + tl.program_id(0) * (32 * BLOCK_K) + lanes, offsets.reshape((32 * BLOCK_K,)))


@pytest.mark.parametrize("fmt", ["e8m0", "e8m0_k128"])
@pytest.mark.parametrize("k", [64, 128, 192, 3072, 8192])
def test_sr_cta_counters_and_zero_padding(fmt, k):
    width, block, grid = fused._geometry(33, k, fmt, wht=True)
    counters = torch.empty((2, width // block, 32, block), dtype=torch.int64)
    _capture_sr_offsets[grid](counters, width, block)
    ordered = counters.transpose(1, 2).reshape(64, width)
    stride = width + (-width % 128)
    assert torch.equal(ordered, torch.arange(64 * stride).reshape(64, stride)[:, :width])
    assert (ordered.flatten().diff() > 0).all()

    x = torch.zeros(33, k)
    x[0, 0], x[32, -1] = 1016, -1016
    packed = fused.cpu_wht64_quantize_block_int8(x, 0, scale_format=fmt, stochastic_rounding=True)
    assert not packed.codes[33:].count_nonzero()
    assert not packed.codes[:, k:].count_nonzero()  # K is a complete H64 boundary.
    assert packed.codes.count_nonzero() == 128


@InterpretedFunction
def _capture_uniform(Words, U, N: tl.constexpr):
    lanes = tl.arange(0, N)
    # Execute Triton's own conversion, which uses the language.core builtins.
    words = tl_core.load(Words + lanes).to(tl.uint32)
    tl.store(U + lanes, tl.uint_to_uniform_float.fn(words))


@InterpretedFunction
def _capture_sr_codes(X, U, Q, N: tl.constexpr):
    lanes = tl.arange(0, N)
    rounded = fused._sr_round.fn(tl.load(X + lanes), tl.load(U + lanes))
    tl.store(Q + lanes, tl.minimum(tl.maximum(rounded, -127.0), 127.0).to(tl.int8))


def test_sr_fp32_boundaries():
    words = torch.tensor([0, 0x13333333, 0x40000000, 0x7FFFFFFF, 0x80000000, 0xD9999999, 0xFFFFFF00, 0xFFFFFFFF])
    uniform = fused._cpu_uint_to_uniform_float(words)
    interpreted = torch.empty_like(uniform)
    _capture_uniform[(1,)](words, interpreted, words.numel())
    assert torch.equal(interpreted.view(torch.int32), uniform.view(torch.int32))
    high24 = (words >> 8).float() * 2.0**-24
    upper = 1 - 2.0**-24
    assert uniform[[0, 3, 4, 7]].tolist() == [0, upper, upper, 0]
    assert high24[-1] == upper
    noise = torch.cat((uniform, high24))
    assert ((noise >= 0) & (noise < 1)).all()
    scaled = torch.tensor([
        -127.5, -127, -1, -0.85, -0.15, -1e-6, -1e-8, -2.0**-149,
        -0.0, 0.0, 1e-8, 1e-6, 0.15, 0.85, 127, 127.5,
    ])
    x, u = (t.contiguous() for t in torch.meshgrid(scaled, noise, indexing="ij"))
    codes = torch.empty_like(x, dtype=torch.int8)
    _capture_sr_codes[(1,)](x, u, codes, x.numel())
    expected = fused._cpu_sr_round(x, u).clamp(-127, 127).to(torch.int8)
    assert torch.equal(codes, expected)
    integral = scaled == scaled.floor()
    assert torch.equal(codes[integral], x[integral].to(torch.int8))
    assert (codes[0] == -127).all() and (codes[-1] == 127).all()
    assert scaled[6] + upper == upper and codes[6, 3] == 0
    assert codes[7, 0] == -1


def _check_masked_loads(module, kernel, stochastic):
    # Inline trellis history so this also checks every lag and the extra
    # byte of 3-bit transitions. Track SSA operands, independent of IR names.
    pm = ir.pass_manager(module.context)
    passes.common.add_inliner(pm)
    pm.run(module, "check_masked_loads")
    assert module.verify()
    fn = module.get_function(module.get_entry_func_name())
    sources = {fn.args(i).id(): {kernel.arg_names[i]} for i in range(fn.get_num_args())}
    loads = []
    masks = set()
    weight = kernel is WEIGHT_KERNEL

    def visit(op):
        args = [sources.get(op.get_operand(i).id(), set()) for i in range(op.get_num_operands())]
        if op.get_name() == "arith.andi" and {"M"} in args and {"K"} in args:
            masks.add(op.get_result(0).id())
        if op.get_name() == "tt.load":
            if not weight:
                assert op.get_operand(1).id() in masks
            loads.append(args)
        if op.get_name() == "tt.gather":
            assert loads and "X" in args[0]
        if op.get_name() == "tt.store":
            assert ("SR_SEED" in args[1]) == (stochastic and "Q" in args[0])
        # Count comparison bounds only. PADDED_K in the byte address alone
        # must never satisfy the requirement for a column mask.
        deps = args[1] if op.get_name() == "arith.cmpi" else set().union(*args)
        for i in range(op.get_num_results()):
            sources[op.get_result(i).id()] = deps

    module.walk(visit)
    assert len(loads) >= 2 if weight else len(loads) == 1
    for address, mask, other in loads:
        assert ({"PADDED_K"} if weight else {"STRIDE_M", "STRIDE_K"}) <= address
        assert ({"N", "PADDED_K"} if weight else {"M", "K"}) <= mask
        assert not other


def _front_end(kernel, types, **constants):
    # Only build and verify TTIR in memory. This resolves nested JIT helpers,
    # including names, shapes and types, without a target, driver or codegen.
    context = ir.context()
    ir.load_dialects(context)
    signature = dict(zip(kernel.arg_names, types + ["constexpr"] * len(constants), strict=True))
    source = ASTSource(kernel, signature=signature, constexprs=constants)
    options = SimpleNamespace(debug=False, sanitize_overflow=False)
    module = source.make_ir(None, options, {}, {}, context)
    assert module.verify()
    body = str(module)
    assert body.count("tt.store ") == 2
    width = constants["BLOCK_K"]
    tile = f"tensor<1x32x{width // 32}x32xf32>"
    stochastic = constants.get("STOCHASTIC_ROUNDING", False)
    if stochastic:
        assert "__nv_rintf" not in body and "math.floor" in body
        assert "philox" in body and body.count("tt.mulhiui") == 20
    else:
        rint, = (line for line in body.splitlines() if "__nv_rintf" in line)
        assert f"({tile}) -> {tile}" in rint
        assert "philox" not in body and "tt.mulhiui" not in body and "math.floor" not in body
    divisions = [line for line in body.splitlines() if "tt.precise_divf" in line]
    assert divisions and all("xf32>" in line for line in divisions)
    if width == 128 or kernel is WHT_KERNEL:
        _check_masked_loads(module, kernel, stochastic)
    assert any("tt.addptr" in line and f"tensor<32x{width}xi64>" in line for line in body.splitlines())
    return body


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_weight_static_ir(fmt, bits):
    e8 = fmt != "fp32"
    width = 128 if fmt == "e8m0_k128" else 32
    body = _front_end(
        WEIGHT_KERNEL, ["*u8", "*fp32", "*i8", "*u8" if e8 else "*fp32", "i32", "i32", "i32"],
        PACKED_BYTES=2**32 + 64, BITS=bits, L=12, SEQ_LEN=71 if bits == 3 else 256,
        BLOCK_K=width, IS_E8M0=e8,
    )
    # One precise division for the codeword and one for absmax / 127,
    # plus the per-value division for FP32 scales.
    assert body.count("tt.precise_divf") == (2 if e8 else 3)
    # Check the bit-offset product itself, before the byte shift, for >4 GiB streams.
    assert any("arith.muli" in line and f"tensor<32x{width}xi64>" in line for line in body.splitlines())


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("dtype", ["*bf16", "*fp16", "*fp32"])
@pytest.mark.parametrize("stochastic", [False, True])
def test_wht_static_ir(fmt, dtype, stochastic):
    e8 = fmt != "fp32"
    body = _front_end(
        WHT_KERNEL, [dtype, "*i8", "*u8" if e8 else "*fp32", "i32", "i32", "i64", "i64", "i32", "u64"],
        SIGN_MASK=(1 << 63) | 5, BLOCK_K=128 if fmt == "e8m0_k128" else 64, IS_E8M0=e8,
        STOCHASTIC_ROUNDING=stochastic,
    )
    assert body.count("tt.gather ") == 0
    assert body.count("tt.split ") == 6
    assert body.count("tt.join ") == 6
    assert body.count("tt.precise_divf") == (1 if e8 else 2)


def _width(k, fmt):
    alignment = 128 if fmt == "e8m0_k128" else 64
    return k + (-k % alignment)


def _payload(n, k, bits, length=12, seq_len=71):
    config = qtip.QtipConfig(bits=bits, L=length, seq_len=seq_len, seed=7)
    count = n * _width(k, "fp32")
    generator = torch.Generator().manual_seed(131 * bits + k + n)
    transitions = torch.randint(0, 1 << bits, (count,), generator=generator)
    scales = torch.rand((n, count // n // 64), generator=generator) * 3
    if n > 1:
        scales[1] = 0
    return qtip.QtipTrellisTensor((n, k), pack_kbit_codes(transitions, bits), scales.flatten(), config)


def _reference_weight(weight, fmt):
    n, k = weight.shape
    config = weight.config
    padded = _width(k, "fp32")
    # dequantize_qtip_trellis also inverts H64. Stop in the rotated domain.
    states = states_from_packed(weight.packed_codes, config.K, config.L, config.seq_len, 0, n * padded)
    words = qtip.decode_qtip_states(states, config).reshape(-1, 64)
    matrix = (words * weight.scales[:, None]).reshape(n, padded)
    return torch.nn.functional.pad(matrix, (0, _width(k, fmt) - padded))


def _assert_packed(result, reference, fmt):
    expected = pack_reference_to_triton(jetfire.quantize_block_int8_2d(reference, scale_format=fmt))
    assert isinstance(result, PackedBlockInt8Matrix)
    assert result.shape == expected.shape and result.block_size == 32 and result.scale_format == fmt
    assert result.codes.is_contiguous() and result.scales.is_contiguous()
    assert result.codes.dtype == torch.int8 and result.scales.dtype == expected.scales.dtype
    torch.testing.assert_close(result.codes.cpu(), expected.codes, atol=0, rtol=0)
    torch.testing.assert_close(result.scales.cpu().view(torch.uint8), expected.scales.view(torch.uint8), atol=0, rtol=0)
    assert not result.codes.cpu()[reference.shape[0]:].count_nonzero()
    if fmt == "e8m0_k128":
        groups = result.scales.cpu().reshape(-1, 4)
        assert torch.equal(groups, groups[:, :1].expand_as(groups))


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("n", [1, 31, 33, 65])
@pytest.mark.parametrize("k", [63, 70, 130])
@pytest.mark.parametrize("fmt", FORMATS)
def test_weight_cpu_bit_exact(bits, n, k, fmt):
    weight = _payload(n, k, bits)
    got = fused.cpu_dequant_qtip_block_int8(weight, scale_format=fmt)
    reference = _reference_weight(weight, fmt)
    assert torch.equal(fused._cpu_weight_values(weight, reference.shape[1])[:n], reference)
    _assert_packed(got, reference, fmt)
    assert not got.codes[:, _width(k, "fp32"):].count_nonzero()
    if n > 1:
        assert not got.codes[1].count_nonzero()


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("k", [64, 192])
def test_k128_weight_exact_stream_stride(bits, k):
    weight = _payload(33, k, bits)
    assert weight.packed_codes.numel() == 33 * k * bits // 8
    assert weight.scales.numel() == 33 * k // 64
    got = fused.cpu_dequant_qtip_block_int8(weight, scale_format="e8m0_k128")
    _assert_packed(got, _reference_weight(weight, "e8m0_k128"), "e8m0_k128")
    assert got.shape == (33, k + 64)
    assert not got.codes[:, k:].count_nonzero()
    assert got.codes[32, k - 64:k].count_nonzero()


@pytest.mark.parametrize(("bits", "length", "seq_len"), [
    (2, 2, 1), (3, 3, 256), (4, 4, 31), (2, 11, 2), (3, 8, 64), (4, 9, 257),
])
def test_trellis_history_limits_and_sequence_resets(bits, length, seq_len):
    weight = _payload(5, 65, bits, length, seq_len)
    got = fused.cpu_dequant_qtip_block_int8(weight, scale_format="fp32")
    _assert_packed(got, _reference_weight(weight, "fp32"), "fp32")


def test_every_12_bit_codeword_matches_trellis_fp32_division():
    # Three 4-bit transitions per sequence visit each L=12 state exactly
    # once at the final step, including states whose uint32 hash wraps.
    config = qtip.QtipConfig(bits=4, L=12, seq_len=3)
    states = torch.arange(4096)
    transitions = (states[:, None] >> torch.tensor([8, 4, 0])) & 15
    packed = pack_kbit_codes(transitions, 4)
    rows = transitions.numel() // 64
    weight = qtip.QtipTrellisTensor((rows, 64), packed, torch.ones(rows), config)
    values = fused._cpu_weight_values(weight, 64).reshape(-1, 3)[:, -1]
    assert torch.equal(values, qtip.decode_qtip_states(states, config).flatten())


@pytest.mark.parametrize("fmt", FORMATS)
def test_real_encoded_weight_and_zero_tiles(fmt):
    matrix = torch.zeros(33, 70)
    matrix[-1] = torch.linspace(-1, 1, 70)
    weight = qtip.quantize_qtip_trellis(matrix, qtip.QtipConfig(bits=3, L=5, seq_len=64))
    got = fused.cpu_dequant_qtip_block_int8(weight, scale_format=fmt)
    _assert_packed(got, _reference_weight(weight, fmt), fmt)
    assert not got.scales[0].count_nonzero() and not got.codes[:32].count_nonzero()


@pytest.mark.parametrize("m", [1, 31, 32, 33, 65])
@pytest.mark.parametrize("k", [1, 63, 64, 65, 130])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fmt", FORMATS)
def test_wht_cpu_bit_exact_against_matmul(m, k, dtype, fmt):
    # Dyadic data keep all partial sums exact in FP32 across both reduction
    # orders. Also exercise non-contiguous positive strides and zero rows.
    gen = torch.Generator().manual_seed(m * 131 + k)
    x = (torch.randint(-127, 128, (k, m), generator=gen).float() / 32).to(dtype).T
    if m > 1:
        x[1] = 0
    config = qtip.QtipConfig(seed=19)
    got = fused.cpu_wht64_quantize_block_int8(x, qtip_triton._sign_mask(config), scale_format=fmt)
    reference = qtip_triton._apply_hadamard64(x, config, _width(k, fmt), torch.float32)
    _assert_packed(got, reference, fmt)
    if m > 1:
        assert not got.codes[1].count_nonzero()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fmt", FORMATS)
def test_wht_random_full_precision_against_butterfly(dtype, fmt):
    # On general FP32 values the CPU matmul in _apply_hadamard64 may differ
    # by several ULPs. Use the existing Sylvester butterfly for an exact oracle.
    x = torch.randn((33, 130), generator=torch.Generator().manual_seed(99)).to(dtype)
    config = qtip.QtipConfig(seed=7)
    width = _width(x.shape[1], fmt)
    blocks = torch.nn.functional.pad(x.float(), (0, width - x.shape[1])).reshape(-1, 64)
    signs = qtip._hadamard_signs(config, x.device)
    reference = qtip._rotate_blocks(blocks, signs).reshape(len(x), width)
    values = fused._cpu_wht64_values(x, qtip_triton._sign_mask(config), width)
    assert torch.equal(values[:len(x)], reference)
    _assert_packed(fused.cpu_wht64_quantize_block_int8(x, config, scale_format=fmt), reference, fmt)
    matmul = qtip_triton._apply_hadamard64(x, config, width, torch.float32)
    torch.testing.assert_close(reference, matmul, atol=4e-6, rtol=0)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_scale_bits_powers_neighbors_and_underflow(dtype):
    # All powers for which the corresponding peak 127 * 2**e fits FP32.
    exact = torch.tensor([127.0 * 2.0**e for e in range(-126, 122)], dtype=torch.float32)
    assert torch.all(torch.frexp(exact / 127.0).mantissa == 0.5)
    below = torch.nextafter(exact, torch.zeros_like(exact))
    above = torch.nextafter(exact, torch.full_like(exact, torch.inf))
    tiny = torch.tensor([0, 1, 63, 64, 127, 0x007FFFFF, 0x00800000], dtype=torch.int32).view(torch.float32)
    peaks = torch.cat((tiny, exact, below, above, torch.tensor([torch.finfo(torch.float32).max])))
    expected = jetfire._encode_scales(peaks, dtype)
    encoded = fused._cpu_encode_scales(peaks, dtype)
    assert torch.equal(encoded.view(torch.uint8), expected.view(torch.uint8))
    if dtype == torch.uint8:
        assert encoded[:7].tolist() == [0, 127, 127, 1, 1, 1, 1]
        assert encoded[len(tiny):len(tiny) + len(exact)].tolist() == list(range(1, 249))
        assert encoded[-1] == 249


def _tie_inputs():
    peaks = torch.tensor([127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, -127.0])
    # An impulse at lane zero rotates to a constant row. The first two
    # scale groups have exactly representable half ties with scale one.
    return (peaks * 8).reshape(-1, 1)


@pytest.mark.parametrize("fmt", FORMATS)
def test_rounding_and_padding_before_rotation(fmt):
    x = _tie_inputs()
    result = fused.cpu_wht64_quantize_block_int8(x, 0, scale_format=fmt)
    expected = torch.tensor([127, 0, 0, 2, -2, 2, -2, -127], dtype=torch.int8)
    assert torch.equal(result.codes[:len(x), :64], expected[:, None].expand(-1, 64))
    assert not result.codes[:, 64:].count_nonzero()


@pytest.mark.parametrize(("seed", "bits"), [
    (0, [0x3F4C4FD1, 0x3D63666A, 0x3E8830F2, 0x3EE937D5, 0x3F55A18B, 0x3F69BCF9]),
    (2**64 - 1, [0x3F6548ED, 0x3E4FF6A8, 0x3F582887, 0x3EF6A634, 0x3F74A18C, 0x3D15222C]),
])
def test_philox_uniform_bits(seed, bits):
    # Independent scalar Philox4x32-10 vectors, including both signs of
    # word 0 and a carry into counter word 1. Compare the final FP32 bits.
    offsets = torch.tensor([0, 1, 128, 2**32 - 1, 2**32, 2**62 + 1])
    noise = fused._cpu_philox_uniform(offsets, seed)
    assert noise.view(torch.int32).tolist() == bits


@pytest.mark.parametrize("fmt", FORMATS)
def test_wht_sr_default_cpu_seed_and_counter_stride(fmt):
    # Jetfire's contiguous layout starts row 1 at offset 128 even for K=64.
    # These half ties use offsets 128..135 and 256..263 with seed zero.
    packed = fused.cpu_wht64_quantize_block_int8(_tie_inputs(), 0, scale_format=fmt, stochastic_rounding=True)
    assert packed.codes[1, :8].tolist() == [0, 1, 1, 1, 1, 1, 0, 0]
    assert packed.codes[2, :8].tolist() == [-1, 0, -1, 0, 0, 0, -1, 0]


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("k", [64, 70, 130])
def test_wht_sr_strides_seeds_and_padding(fmt, k):
    x = torch.full((33, 2 * k + 1), 4096.0)[:, 1::2]
    x.copy_(torch.randn(x.shape, generator=torch.Generator().manual_seed(21)))
    x[1] = x[32] = 0
    x[0, -1] = 64
    mask = 1 << 63
    options = {"scale_format": fmt, "stochastic_rounding": True}
    got = fused.cpu_wht64_quantize_block_int8(x, mask, sr_seed=2**64 - 1, **options)
    same = fused.cpu_wht64_quantize_block_int8(x.contiguous(), mask, sr_seed=2**64 - 1, **options)
    other = fused.cpu_wht64_quantize_block_int8(x, mask, sr_seed=2**32 - 1, **options)
    deterministic = fused.cpu_wht64_quantize_block_int8(x, mask, scale_format=fmt)
    assert torch.equal(got.codes, same.codes)
    assert not torch.equal(got.codes, other.codes)
    for packed in (same, other, deterministic):
        assert torch.equal(got.scales.view(torch.uint8), packed.scales.view(torch.uint8))
    assert got.shape == (33, _width(k, fmt))
    assert not got.codes[1].count_nonzero() and not got.codes[32:].count_nonzero()
    assert not got.scales[1].count_nonzero()
    if k % 64:
        assert got.codes[0, k:_width(k, "fp32")].count_nonzero()
    assert not got.codes[:, _width(k, "fp32"):].count_nonzero()
    if fmt == "e8m0_k128":
        groups = got.scales.reshape(-1, 4)
        assert torch.equal(groups, groups[:, :1].expand_as(groups))


@pytest.mark.parametrize("fmt", FORMATS)
def test_wht_sr_unbiased_dequantization(fmt):
    # An impulse gives a constant rotated row. The two peaks fix the scale
    # exactly, so each mean covers 256 seeds x 5 rows x 64 independent lanes.
    scale = 0.25
    targets = torch.tensor([0.15, -0.35, 1.25, -2.625, 63.9, -64.75]) * scale
    rows = torch.cat((targets.repeat_interleave(5), torch.tensor([127, -127]) * scale))
    x = (rows * 8)[:, None]
    total = torch.zeros_like(targets)
    for seed in range(256):
        packed = fused.cpu_wht64_quantize_block_int8(x, 0, scale_format=fmt, stochastic_rounding=True, sr_seed=seed)
        scales = packed.scales if fmt == "fp32" else decode_e8m0_scales_u8(packed.scales)
        dequant = packed.codes[:30, :64] * scales[:, :2].repeat_interleave(32, dim=1)
        total += dequant.reshape(len(targets), -1).mean(dim=1)
    torch.testing.assert_close(total / 256, targets, atol=0.006 * scale, rtol=0)


@pytest.mark.parametrize("fmt", FORMATS)
def test_wht_sr_exact_integers_and_extreme_scale(fmt):
    codes = torch.tensor([127, 126, 1, 0, -1, -126] + [-127] * 18, dtype=torch.int8)
    x = (codes.float() * 2.0**121)[:, None]
    # At (23, 58), seed 25 yields u=0.9999988079. FP32 addition alone
    # would turn -127 into -126. The integer guard must keep it exact.
    packed = fused.cpu_wht64_quantize_block_int8(x, 0, scale_format=fmt, stochastic_rounding=True, sr_seed=25)
    assert torch.isfinite(packed.scales).all()
    assert torch.equal(packed.codes[:len(x), :64], codes[:, None].expand(-1, 64))
    assert not packed.codes[:, 64:].count_nonzero()


def test_wht_sr_subnormal_scale_clamps_before_int8_cast():
    # absmax / 127 rounds down to one FP32 subnormal unit, giving scaled = +/-190.
    x = torch.tensor([[190.0], [-190.0]]) * 2.0**-146
    packed = fused.cpu_wht64_quantize_block_int8(x, 0, scale_format="fp32", stochastic_rounding=True)
    assert packed.scales.view(torch.int32).tolist() == [[1, 1]]
    assert packed.codes[0].tolist() == [127] * 64 and packed.codes[1].tolist() == [-127] * 64


@pytest.mark.parametrize("dtype", DTYPES)
def test_k128_strided_single_h64_ignores_adjacent_storage(dtype):
    # Both strides exceed one. Poison gaps and the entire absent H64 block.
    storage = torch.full((33, 257), 4096, dtype=dtype)
    x = storage[:, 1:129:2]
    x.zero_()
    x[0, 0], x[32, 63] = 8, 16
    got = fused.cpu_wht64_quantize_block_int8(x, 1 << 63, scale_format="e8m0_k128")
    assert got.scales.tolist() == [[121] * 4, [122] * 4]
    assert not got.codes[:, 64:].count_nonzero()
    assert got.codes[0, :64].tolist() == [64] * 64
    assert got.codes[32, :2].tolist() == [-64, 64]
    with pytest.raises(ValueError, match="CUDA"):
        fused.launch_qtip_wht64_quantize_block_int8(x, 0, scale_format="e8m0_k128")


def test_scale_reduction_independent_tiles_and_shared_k128():
    x = torch.zeros((33, 256))
    # Lanes 0 and 32 add in one half of H64 and subtract in the other.
    x[0, [0, 32, 64, 96]] = torch.tensor([12., 4., 36., -28.])
    x[-1, 128 + 63] = 8
    mask = 1 << 63
    per_tile = fused.cpu_wht64_quantize_block_int8(x, mask, scale_format="e8m0")
    shared = fused.cpu_wht64_quantize_block_int8(x, mask, scale_format="e8m0_k128")
    assert per_tile.scales[0].tolist() == [122, 121, 121, 124, 0, 0, 0, 0]
    assert shared.scales.tolist() == [[124] * 4 + [0] * 4, [0] * 4 + [121] * 4]
    assert shared.codes[0, :128:32].tolist() == [16, 8, 8, 64]
    assert shared.codes[-32, 128:130].tolist() == [-64, 64]


@pytest.mark.parametrize("fmt", FORMATS)
def test_subnormal_quantized_codes_and_zero_sentinel(fmt):
    peaks = torch.tensor([0, 1, 63, 64, 127, 0x007FFFFF, 0x00800000], dtype=torch.int32).view(torch.float32)
    x = torch.zeros((len(peaks) * 32, 1))
    x[::32, 0] = peaks * 8
    got = fused.cpu_wht64_quantize_block_int8(x, 0, scale_format=fmt)
    reference = torch.zeros((len(x), _width(1, fmt)))
    reference[::32, :64] = peaks[:, None]
    _assert_packed(got, reference, fmt)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_large_stream_addresses(bits):
    # Exercise both the int32 bit-product boundary and the 4 GiB byte
    # boundary using just the selected positions in the conceptual stream.
    for boundary in (2**31, 8 * 2**32):
        start = boundary // bits - 4
        dtype = torch.int32 if boundary == 2**31 else torch.int64
        indices = torch.arange(start, start + 9, dtype=dtype)
        byte, shift = fused._cpu_bit_address(indices, bits)
        assert byte.dtype == torch.int64
        expected = [divmod(i * bits, 8) for i in range(start, start + 9)]
        assert list(zip(byte.tolist(), shift.tolist(), strict=True)) == expected


def test_grid_and_large_offsets_without_large_allocations():
    n, k = 2**22 + 1, 1025
    for wht in (False, True):
        width, block, grid = fused._geometry(n, k, "e8m0_k128", wht=wht)
        assert (width, block, grid) == (1152, 128, ((2**17 + 1) * 9,))
        assert grid[0] * 32 * block > 2**32
        assert fused._geometry(33, 65, "fp32", wht=wht) == ((128, 64, (4,)) if wht else (128, 32, (8,)))
        with pytest.raises(ValueError, match="grid"):
            fused._geometry(2**36, 128, "e8m0_k128", wht=wht)


@pytest.mark.parametrize("fmt", FORMATS)
def test_no_cuda_launch_or_empty_grid(fmt):
    # QTIP weights require positive dimensions, even with matching empty buffers.
    weight = qtip.QtipTrellisTensor((0, 64), torch.empty(0, dtype=torch.uint8), torch.empty(0), qtip.QtipConfig())
    for fn in (fused.cpu_dequant_qtip_block_int8, fused.launch_qtip_dequant_block_int8):
        with pytest.raises(ValueError, match="positive integer dimensions"):
            fn(weight, scale_format=fmt)
    x = torch.empty((0, 65))
    for stochastic in (False, True):
        empty = fused.cpu_wht64_quantize_block_int8(x, 0, scale_format=fmt, stochastic_rounding=stochastic)
        assert empty.codes.shape == (0, 128) and empty.scales.shape == (0, 4)
    with pytest.raises(ValueError, match="CUDA"):
        fused.launch_qtip_wht64_quantize_block_int8(x, 0, scale_format=fmt)
    with pytest.raises(ValueError, match="CUDA"):
        fused.launch_qtip_dequant_block_int8(_payload(1, 63, 3), scale_format=fmt)


@pytest.mark.parametrize("fn", [fused.launch_qtip_dequant_block_int8, fused.cpu_dequant_qtip_block_int8])
def test_weight_contract_rejected_before_dispatch(fn):
    weight = _payload(3, 70, 3)
    for bad in [
        replace(weight, shape=(1,)), replace(weight, shape=(0, 70)),
        replace(weight, packed_codes=weight.packed_codes[:-1]),
        replace(weight, packed_codes=weight.packed_codes.int()),
        replace(weight, packed_codes=weight.packed_codes.repeat_interleave(2)[::2]),
        replace(weight, scales=weight.scales.reshape(3, 2)),
        replace(weight, scales=weight.scales.half()),
        replace(weight, scales=weight.scales.repeat_interleave(2)[::2]),
        replace(weight, scales=weight.scales.to("meta")),
        replace(weight, config=qtip.QtipConfig(two_sided=True)),
        replace(weight, config=qtip.QtipConfig(V=2)),
        replace(weight, config=qtip.QtipConfig(decoder_mode="3inst")),
        replace(weight, config=qtip.QtipConfig(hadamard_block_size=32)),
    ]:
        with pytest.raises(ValueError, match="QTIP|Qtip|dimensions|scales|packed_codes"):
            fn(bad)
    with pytest.raises(ValueError, match="scale_format"):
        fn(weight, scale_format="fp16")


@pytest.mark.parametrize("fn", [fused.launch_qtip_wht64_quantize_block_int8, fused.cpu_wht64_quantize_block_int8])
def test_wht_contract_rejected_before_dispatch(fn):
    x = torch.ones((2, 64))
    for bad in [x[0], x[:, :0], x.unsqueeze(0), x.double(), x.int(), x[:1].expand(3, -1), x.to_sparse()]:
        with pytest.raises(ValueError, match="activation|BF16"):
            fn(bad, 0)
    for mask in [True, -1, 2**64, 0.5, qtip.QtipConfig(two_sided=True)]:
        with pytest.raises(ValueError, match="sign_mask|QTIP"):
            fn(x, mask)
    with pytest.raises(ValueError, match="scale_format"):
        fn(x, 0, scale_format="e8m0_k64")
    for flag in (0, 1, None, "true", torch.tensor(True)):
        with pytest.raises(ValueError, match="stochastic_rounding"):
            fn(x, 0, stochastic_rounding=flag)
    for seed in (True, -1, 2**64, 1.0, "0", torch.tensor(0)):
        for flag in (False, True):
            with pytest.raises(ValueError, match="sr_seed"):
                fn(x, 0, stochastic_rounding=flag, sr_seed=seed)


# Short-circuit the availability probe in the explicitly CPU-only run.
requires_cuda = pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available(),
    reason="CUDA required",
)


@pytest.fixture
def sm80():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80+ required")


@requires_cuda
@pytest.mark.hardware
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("fmt", FORMATS)
def test_cuda_dequant_block_int8(sm80, bits, fmt):
    weight = _payload(33, 130, bits)
    device_weight = replace(weight, packed_codes=weight.packed_codes.cuda(), scales=weight.scales.cuda())
    got = fused.launch_qtip_dequant_block_int8(device_weight, scale_format=fmt)
    _assert_packed(got, _reference_weight(weight, fmt), fmt)


@requires_cuda
@pytest.mark.hardware
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fmt", FORMATS)
def test_cuda_wht64_block_int8(sm80, dtype, fmt):
    config = qtip.QtipConfig(seed=19)
    x = torch.randn((130, 33), generator=torch.Generator().manual_seed(21)).to(dtype).cuda().T
    x[0] = 0
    got = fused.launch_qtip_wht64_quantize_block_int8(x, config, scale_format=fmt)
    reference = qtip_triton._apply_hadamard64(x, config, _width(130, fmt), torch.float32)
    _assert_packed(got, reference.cpu(), fmt)


@requires_cuda
@pytest.mark.hardware
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fmt", FORMATS)
def test_cuda_wht64_sr_bit_exact(sm80, dtype, fmt):
    x = torch.randn((130, 33), generator=torch.Generator().manual_seed(21)).to(dtype).T
    x[0] = 0
    device_x = x.cuda()
    mask = (1 << 63) | 5
    for seed in (0, 1, 2**64 - 1):
        expected = fused.cpu_wht64_quantize_block_int8(
            x, mask, scale_format=fmt, stochastic_rounding=True, sr_seed=seed,
        )
        got = fused.launch_qtip_wht64_quantize_block_int8(
            device_x, mask, scale_format=fmt, stochastic_rounding=True, sr_seed=seed,
        )
        assert torch.equal(got.codes.cpu(), expected.codes)
        assert torch.equal(got.scales.cpu().view(torch.uint8), expected.scales.view(torch.uint8))


@requires_cuda
@pytest.mark.hardware
def test_cuda_wht64_unseeded_sr(sm80):
    x = _tie_inputs().cuda()
    first = fused.launch_qtip_wht64_quantize_block_int8(x, 0, stochastic_rounding=True)
    second = fused.launch_qtip_wht64_quantize_block_int8(x, 0, stochastic_rounding=True)
    assert not torch.equal(first.codes, second.codes)
    assert torch.equal(first.scales, second.scales)


@requires_cuda
@pytest.mark.hardware
@pytest.mark.parametrize("fmt", FORMATS)
def test_cuda_wht_rounding_and_underflow(sm80, fmt):
    x = torch.zeros((128, 1))
    x[:8] = _tie_inputs()
    x[32, 0], x[64, 0] = 8 * 2.0**-149, 8 * 64 * 2.0**-149
    got = fused.launch_qtip_wht64_quantize_block_int8(x.cuda(), 0, scale_format=fmt)
    reference = torch.zeros((128, _width(1, fmt)))
    reference[:, :64] = x / 8
    _assert_packed(got, reference, fmt)
