"""Run the actual QTIP unpacker in Triton's CPU interpreter and inspect inlined TTIR."""

from math import gcd
import re
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl
from triton._C.libtriton import ir, passes
from triton.compiler import ASTSource
from triton.runtime.interpreter import InterpretedFunction

from library.quantization import _qtip_jetfire_kernels as jetfire
from library.quantization import _qtip_triton_kernels as kernels
from library.quantization._qtip_bitshift import pack_kbit_codes, states_from_packed


CASES = (
    [(3, length) for length in range(3, 13)]
    + [(2, length) for length in (2, 4, 8, 12)]
    + [(4, length) for length in (4, 8, 10, 12)]
)


@InterpretedFunction
def _capture_states(P, Out, Old, COUNT: tl.constexpr, PACKED_BYTES: tl.constexpr,
                    BITS: tl.constexpr, L: tl.constexpr, SEQ_LEN: tl.constexpr,
                    WIDE: tl.constexpr, BLOCK: tl.constexpr):
    # Duplicate all absolute indices in a fully masked row, including 0, 1, 2.
    lanes = tl.arange(0, 2 * BLOCK)
    indices = lanes % BLOCK
    if WIDE:
        indices = indices.to(tl.int64)
    valid = lanes < COUNT
    states = kernels._trellis_states.fn(P, indices, valid, PACKED_BYTES, BITS, L, SEQ_LEN)
    tl.store(Out + lanes, states)

    # Original per-lag decoder, still using the unmodified transition reader.
    position = indices % SEQ_LEN
    old = kernels._read_transition.fn(P, indices, valid, PACKED_BYTES, BITS)
    for lag in tl.static_range(1, (L - 1) // BITS + 1):
        previous = kernels._read_transition.fn(
            P, indices - lag, valid & (position >= lag) & (indices >= lag), PACKED_BYTES, BITS,
        )
        old |= previous << (lag * BITS)
    tl.store(Old + lanes, old & ((1 << L) - 1))


def _check_states(packed, limit, count, bits, length, seq_len):
    block = triton.next_power_of_2(count)
    actual = torch.empty(2 * block, dtype=torch.int32)
    old = torch.empty_like(actual)
    _capture_states[(1,)](packed, actual, old, count, limit, bits, length, seq_len, seq_len == 17, block)
    # The reference needs a full buffer. Only zero its copy so a missing
    # PACKED_BYTES guard in either interpreter path would read real data.
    reference = packed.clone()
    reference[limit:] = 0
    expected = states_from_packed(reference, bits, length, seq_len, 0, count)
    assert torch.equal(actual[:count], expected), limit
    assert not actual[count:].count_nonzero()
    assert torch.equal(actual, old), limit


@pytest.mark.parametrize(("bits", "length"), CASES)
@pytest.mark.parametrize("seq_len", [17, 64, 128])
def test_unpack_parity(bits, length, seq_len):
    count = 257
    size = (count * bits + 7) // 8
    packed = torch.randint(1, 256, (size,), generator=torch.Generator().manual_seed(42), dtype=torch.uint8)
    for limit in (0, 1, 2, 3, size - 2, size - 1, size):
        _check_states(packed, limit, count, bits, length, seq_len)


def test_three_bit_byte_spans():
    offsets = {((i - 2) * 3) % 8 for i in range(257)}
    assert offsets == set(range(8))
    assert {(shift + 9 + 7) // 8 for shift in offsets} == {2}
    assert {shift for shift in offsets if shift + 12 > 16} == {5, 6, 7}


@pytest.mark.parametrize(("bits", "length"), CASES)
def test_every_window_at_every_alignment(bits, length):
    steps = (length + bits - 1) // bits
    # An odd stride visits every reachable bit offset before the next word.
    # When steps is even, a trailing zero code provides the extra step.
    stride = steps | 1
    alignments = 8 // gcd(bits, 8)
    words = torch.arange(1 << (steps * bits)).repeat_interleave(alignments)
    codes = (words[:, None] >> (torch.arange(stride) * bits)) & ((1 << bits) - 1)
    packed = pack_kbit_codes(codes, bits)
    _check_states(packed, packed.numel(), codes.numel(), bits, length, stride)


def test_jetfire_uses_shared_unpacker():
    assert jetfire._trellis_states is kernels._trellis_states


def _inlined_ttir(kernel, types, **constants):
    context = ir.context()
    ir.load_dialects(context)
    signature = dict(zip(kernel.arg_names, types + ["constexpr"] * len(constants), strict=True))
    source = ASTSource(kernel, signature=signature, constexprs=constants)
    options = SimpleNamespace(debug=False, sanitize_overflow=False)
    module = source.make_ir(None, options, {}, {}, context)
    pm = ir.pass_manager(context)
    passes.common.add_inliner(pm)
    pm.run(module, "check_qtip_unpack")
    assert module.verify()
    return str(module)


def _check_loads(body, packed_bytes, scale, bounds):
    # Follow SSA definitions to check the comparison against the *same*
    # address used by each addptr, including byte + 1 and byte + 2.
    defs = dict(re.findall(r"^\s*(%\w+) = (.*?) : ", body, re.MULTILINE))

    def scalar(name):
        while defs.get(name, "").startswith(("tt.splat ", "arith.extsi ")):
            name = defs[name].split()[1]
        if name not in defs:
            return name
        return defs[name].removeprefix("arith.constant dense<").removesuffix(">")

    def guards(mask):
        op, args = defs[mask].split(" ", 1)
        if op == "tt.broadcast":
            return guards(args)
        if op == "arith.andi":
            left, right = args.split(", ")
            return guards(left) | guards(right)
        assert op == "arith.cmpi"
        predicate, addr, bound = args.split(", ")
        return {(predicate, addr, scalar(bound))}

    loads = []
    for expr in defs.values():
        if expr.startswith("tt.load "):
            ptr, mask, other = expr.removeprefix("tt.load ").split(", ")
            base, addr = defs[ptr].removeprefix("tt.addptr ").split(", ")
            assert float(scalar(other)) == 0
            loads.append((scalar(base), addr, guards(mask)))
    assert len(loads) == body.count("tt.load ")
    valid, = (checks for base, _, checks in loads if base == scale)
    assert {(op, limit) for op, _, limit in valid} == {("slt", limit) for limit in bounds}
    for base, addr, checks in loads:
        if base != scale:
            assert base == "%P"
            assert valid | {("sge", addr, "0"), ("slt", addr, str(packed_bytes))} <= checks
    return len(loads) - 1


@pytest.mark.parametrize(("bits", "length"), CASES)
@pytest.mark.parametrize("block_k", [None, 32, 128], ids=["rotated", "jetfire32", "jetfire128"])
def test_masked_load_budget(bits, length, block_k):
    size = (257 * bits + 7) // 8
    options = dict(PACKED_BYTES=size, BITS=bits, L=length, SEQ_LEN=17)
    if block_k is None:
        body = _inlined_ttir(
            kernels._qtip_1mad_dequant_rotated_kernel, ["*u8", "*fp32", "*bf16"],
            TOTAL_ELEMS=257, BLOCK_ELEMS=512, **options,
        )
        count = _check_loads(body, size, "%S", {"257"})
    else:
        body = _inlined_ttir(
            jetfire._qtip_1mad_dequant_block_int8_kernel,
            ["*u8", "*fp32", "*i8", "*u8", "i32", "i32", "i32"],
            BLOCK_K=block_k, IS_E8M0=True, **options,
        )
        count = _check_loads(body, size, "%RMS", {"%N", "%PADDED_K"})
    transitions = (length + bits - 1) // bits
    spans = [((i * bits) % 8 + transitions * bits + 7) // 8 for i in range(8)]
    assert 0 < count <= max(spans)
    assert count <= transitions * (2 if bits == 3 else 1)
    if (bits, length) == (3, 8):
        assert count <= 2 and body.count("tt.load ") <= 3


@pytest.mark.parametrize("total", [2**31 // 3 + 1, 2**34 + 1])
def test_large_rotated_offsets(total):
    size = (total * 3 + 7) // 8
    body = _inlined_ttir(
        kernels._qtip_1mad_dequant_rotated_kernel, ["*u8", "*fp32", "*bf16"],
        TOTAL_ELEMS=total, PACKED_BYTES=size, BITS=3, L=8, SEQ_LEN=128, BLOCK_ELEMS=512,
    )
    assert re.search(r"arith.muli .* : i64 ", body)  # program ID times block size
    assert re.search(r"arith.muli .* : tensor<512xi64>", body)  # bit offset
    assert _check_loads(body, size, "%S", {str(total)}) <= 2
