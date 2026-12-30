"""CPU-only SM75 Jetfire models. No CUDA compilation, launch or device queries."""

import numpy as np
import pytest
import torch


# PTX mma.row.col: each group of four lanes owns a row of A and a column of B.
_LANE = np.arange(32)
_GROUP, _THREAD = np.divmod(_LANE, 4)
_ROW = _GROUP[:, None]
_PAIR = 2 * _THREAD[:, None] + np.arange(2)  # C/D columns and FP16 K indices


def _b32(values):
    """Pack the last axis (four s8 or two f16) low element first."""
    return np.ascontiguousarray(values).view("<u4").reshape(values.shape[:-1])


def _pack_m8n8k16(a, b):
    k = 4 * _THREAD[:, None] + np.arange(4)
    return _b32(a[_ROW, k]), _b32(b[k, _ROW])


def _mma_m8n8k16(a_reg, b_reg, c):
    """mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32, one b32 per input/lane."""
    a = a_reg.view(np.int8).reshape(32, 4).astype(np.int32)
    b = b_reg.view(np.int8).reshape(32, 4).astype(np.int32)
    d = c.copy()  # [lane, 2] s32
    for part in range(4):
        # Gather the same four K bytes from the source lanes for each D pair.
        lhs = a[4 * _GROUP + part]
        rhs = b[4 * _PAIR + part]
        d += (lhs[:, None, :] * rhs).sum(axis=-1, dtype=np.int32)
    return d


def test_m8n8k16_register_order():
    a = np.arange(128, dtype=np.int8).reshape(8, 16)
    b = np.arange(128, dtype=np.int8).reshape(16, 8)
    ar, br = _pack_m8n8k16(a, b)
    assert ar.shape == br.shape == (32,)
    lanes = [0, 1, 4, 31]
    np.testing.assert_array_equal(ar[lanes], [0x03020100, 0x07060504, 0x13121110, 0x7F7E7D7C])
    np.testing.assert_array_equal(br[lanes], [0x18100800, 0x38302820, 0x19110901, 0x7F776F67])
    # Flattening the 32 register pairs must enumerate all 64 outputs in row order.
    np.testing.assert_array_equal((8 * _ROW + _PAIR).ravel(), np.arange(64))


@pytest.mark.parametrize("corner", [False, True])
def test_m8n8k16_signed_dot_and_accumulate(corner):
    rng = np.random.default_rng(7516)
    for _ in range(1 if corner else 32):
        a = rng.integers(-128, 128, (8, 16), dtype=np.int8)
        b = rng.integers(-128, 128, (16, 8), dtype=np.int8)
        if corner:
            a.fill(-128)
            b.fill(-128)
        dot = a.astype(np.int32) @ b.astype(np.int32)
        if corner:
            assert np.all(dot == 262_144)
        ar, br = _pack_m8n8k16(a, b)
        for c in (np.zeros((8, 8), np.int32), rng.integers(-10000, 10000, (8, 8), dtype=np.int32)):
            d = _mma_m8n8k16(ar, br, c[_ROW, _PAIR])
            np.testing.assert_array_equal(d.reshape(8, 8), dot + c, strict=True)


def _swiz_64b_off(r, k_byte):
    # jetfire_cuda_kernels.cu: a pair of rows occupies one 128-byte region.
    rp = r >> 1
    chunk = ((r & 1) << 2) + (k_byte >> 4)
    return (rp << 7) + ((chunk ^ (rp & 7)) << 4) + (k_byte & 15)


def _x4_pointers(operand, base_row, k_base):
    # jetfire_sm86_gemm.cuh load4: A varies M first, transposed storage of B varies K first.
    if operand == "A":
        r, k = _LANE & 15, _LANE & 16
    else:
        r, k = (_LANE & 7) + ((_LANE & 16) >> 1), (_LANE & 8) * 2
    return (_swiz_64b_off(base_row + r, k) ^ k_base).reshape(4, 8)


def test_swiz_64b_byte_bijection_and_alignment():
    offsets = _swiz_64b_off(*np.indices((128, 64)))
    np.testing.assert_array_equal(np.sort(offsets.ravel()), np.arange(128 * 64))
    starts = offsets[:, ::16]
    assert np.all(starts % 16 == 0)
    np.testing.assert_array_equal(offsets.reshape(128, 4, 16), starts[..., None] + np.arange(16))


def _check_x4_banks(ptr):
    assert np.all(ptr % 16 == 0)
    banks = (ptr.reshape(4, 8, 1) // 4 + np.arange(4)) % 32
    assert np.all(np.sort(banks.reshape(4, 32), axis=1) == np.arange(32))


@pytest.mark.parametrize("operand", ["A", "B"])
def test_ldmatrix_x4_row_pointer_banks(operand):
    # Each group of eight addresses supplies one 8x8 b16 matrix (128 bytes).
    # Check 32 distinct 4-byte banks per group, not across the entire 512-byte load.
    for row in range(0, 128, 16):
        for k in (0, 32):
            _check_x4_banks(_x4_pointers(operand, row, k))


def _ldmatrix_x4(tile, operand, k_base):
    """Stage 16x64 signed bytes and return four b32 registers per lane."""
    smem = np.empty(tile.size, dtype=np.int8)
    smem[_swiz_64b_off(*np.indices(tile.shape))] = tile
    return _load_x4(smem, _x4_pointers(operand, 0, k_base))


def _load_x4(smem, byte_ptr):
    """Non-transposed ldmatrix.m8n8.x4.b16, indexed by register then lane."""
    ptr = byte_ptr.reshape(4, 8)
    assert np.all(ptr % 16 == 0)
    words = smem.view("<u4")[ptr[:, _GROUP] // 4 + _THREAD]
    return np.ascontiguousarray(words)


def test_ldmatrix_x4_matches_ptx_fragments():
    # A shared permutation of K in both operands would be invisible in A @ B.
    rng = np.random.default_rng(7504)
    a = rng.integers(-128, 128, (16, 64), dtype=np.int8)
    b = rng.integers(-128, 128, (64, 16), dtype=np.int8)
    for k in (0, 32):
        ar = _ldmatrix_x4(a, "A", k)
        br = _ldmatrix_x4(b.T, "B", k)
        for ki in range(2):
            ks = slice(k + 16 * ki, k + 16 * (ki + 1))
            for block in range(2):
                rows = slice(8 * block, 8 * (block + 1))
                a_ref, b_ref = _pack_m8n8k16(a[rows, ks], b[ks, rows])
                np.testing.assert_array_equal(ar[2 * ki + block], a_ref, strict=True)
                np.testing.assert_array_equal(br[2 * block + ki], b_ref, strict=True)


@pytest.mark.parametrize("rhs_fill", [None, -128, 127])
def test_four_m8n8k16_per_16x8x32_tile(rhs_fill):
    rng = np.random.default_rng(7532)
    a = rng.integers(-128, 128, (16, 64), dtype=np.int8)
    b = rng.integers(-128, 128, (64, 16), dtype=np.int8)
    if rhs_fill is not None:
        a.fill(-128)
        b.fill(rhs_fill)
    bound = 32 * 128 * 128
    assert bound == 524_288 < 2**24

    for k in (0, 32):
        ar = _ldmatrix_x4(a, "A", k)
        br = _ldmatrix_x4(b.T, "B", k)
        for ni, n in enumerate((0, 8)):
            lhs, rhs = a[:, k:k + 32], b[k:k + 32, n:n + 8]
            tile = np.empty((16, 8), dtype=np.int32)
            for mi in range(2):
                d = np.zeros((32, 2), dtype=np.int32)
                for ki in range(2):
                    d = _mma_m8n8k16(ar[2 * ki + mi], br[2 * ni + ki], d)
                tile[mi * 8 + _ROW, _PAIR] = d
            ref = lhs.astype(np.int32) @ rhs.astype(np.int32)
            np.testing.assert_array_equal(tile, ref, strict=True)
            assert np.abs(tile).max() <= bound
            if rhs_fill == -128:
                assert np.all(tile == bound)
            # All partial sums are exact before applying the K32 scale.
            fp32 = lhs.astype(np.float32) @ rhs.astype(np.float32)
            np.testing.assert_array_equal(fp32.view(np.uint32), tile.astype(np.float32).view(np.uint32))
            np.testing.assert_array_equal(fp32.astype(np.int32), ref)


def _float_to_bf16(x):
    """Software RN-even, with the PyTorch CPU 0xffff quiet NaN convention."""
    bits = x.view(np.uint32)
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return np.where(nan, 0xFFFF, rounded).astype(np.uint16)


def _bf16_to_float(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def test_bf16_rne_boundaries_and_torch_cpu_bits():
    # Every sign/exponent/retained mantissa, at and immediately around each tie.
    # Includes both zeros, infinities, F32 subnormals, sNaNs and qNaNs of both signs.
    high = np.arange(65536, dtype=np.uint32)[:, None]
    low = np.array([0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF], dtype=np.uint32)
    bits = ((high << 16) | low).ravel()
    x = bits.view(np.float32)
    actual = _float_to_bf16(x)
    expected = torch.from_numpy(x).to(torch.bfloat16).view(torch.uint16).numpy()
    np.testing.assert_array_equal(actual, expected, strict=True)

    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    assert np.all(actual[nan] == 0xFFFF)
    assert np.isnan(_bf16_to_float(actual[nan])).all()
    # Include independent even/odd ties, signed zero and carry into the minimum normal.
    ties = np.array([0x3F808000, 0x3F818000, 0xBF818000, 0x00008000, 0x80008000, 0x007F8000], np.uint32)
    np.testing.assert_array_equal(
        _float_to_bf16(ties.view(np.float32)), [0x3F80, 0x3F82, 0xBF82, 0, 0x8000, 0x0080]
    )


def test_bf16_widen_preserves_all_bits():
    bits = np.arange(65536, dtype=np.uint16)
    expected = torch.from_numpy(bits).view(torch.bfloat16).float().numpy()
    np.testing.assert_array_equal(_bf16_to_float(bits).view(np.uint32), expected.view(np.uint32))


def _jetfire_decode_e8m0(u):
    """Literal jetfire_cuda_kernels.cu decode_e8m0, including its zero code."""
    bits = (u.astype(np.uint32) << 23) | ((u == 255).astype(np.uint32) << 22)
    return bits.view(np.float32)


def _decode_e8m0(u):
    # E8M0 code 0 is 2**-127, a subnormal in binary32 (fraction bit 22).
    bits = _jetfire_decode_e8m0(u).view(np.uint32)
    return np.where(u == 0, 0x00400000, bits).view(np.float32)


def test_e8m0_all_codes_and_jetfire_zero_difference():
    u = np.arange(256, dtype=np.uint8)
    decoded = _decode_e8m0(u)
    powers = np.ldexp(np.float32(1), np.arange(-127, 128, dtype=np.int32))
    np.testing.assert_array_equal(decoded[:255].view(np.uint32), powers.view(np.uint32))
    assert np.isnan(decoded[255])
    cuda_model = _jetfire_decode_e8m0(u).view(np.uint32)
    np.testing.assert_array_equal(cuda_model[1:], decoded[1:].view(np.uint32))
    assert cuda_model[255] == 0x7FC00000
    assert cuda_model[0] == 0 and decoded[0].view(np.uint32) == 0x00400000


# SM75 resource ceilings for 256-thread CTAs. Scratch reused across phases
# contributes its peak footprint, independent of the number of pipeline stages.
_SMEM_PER_SM = 65_536
_REGS_PER_SM = 65_536
_THREADS_PER_SM = 1_024
_THREADS_PER_CTA = 256


def _resident_ctas(smem_bytes, regs_per_thread):
    regs_per_warp = ((32 * regs_per_thread + 255) // 256) * 256
    regs_per_cta = (_THREADS_PER_CTA // 32) * regs_per_warp
    return min(_SMEM_PER_SM // smem_bytes, _REGS_PER_SM // regs_per_cta, _THREADS_PER_SM // _THREADS_PER_CTA)


@pytest.mark.parametrize(
    "stages, n, k, expected_bytes, max_ctas",
    [
        (3, 128, 64, 49_152, 1),  # SM86 kSmem128
        (3, 64, 64, 36_864, 1),   # SM86 kSmem64
        (2, 128, 64, 32_768, 2),
        (2, 64, 64, 24_576, 2),
        (2, 128, 32, 16_384, 4),
    ],
)
def test_sm75_int8_pipeline_capacity(stages, n, k, expected_bytes, max_ctas):
    smem = stages * (128 + n) * k  # A and B, one byte per element
    assert smem == expected_bytes
    assert _SMEM_PER_SM // smem == max_ctas
    assert _resident_ctas(smem, 64) == max_ctas
    assert _resident_ctas(smem, 128) == min(2, max_ctas)
    assert _resident_ctas(smem, 129) == 1


def test_sm75_k32_register_allocation_cliffs():
    # 85 is the unrounded estimate. 81..85 require 2816 registers per warp,
    # i.e. 67,584 registers for three 8-warp CTAs, exceeding 65,536.
    assert _REGS_PER_SM // (3 * _THREADS_PER_CTA) == 85
    smem = 2 * (128 + 128) * 32
    for lo, hi, expected in [(1, 64, 4), (65, 80, 3), (81, 128, 2), (129, 255, 1)]:
        for regs in range(lo, hi + 1):
            assert _resident_ctas(smem, regs) == expected


def test_lora_tile_r_peak_shared_memory():
    # apply_lora_epilogue_bf16 reuses the GEMM buffer as sH and sW with +8 padding.
    scratch = {r: (128 + 128) * (r + 8) * 2 for r in (16, 32, 64)}
    assert scratch == {16: 12_288, 32: 20_480, 64: 36_864}
    assert scratch[16] < scratch[32] < 32 * 1024 < scratch[64]
    assert [_resident_ctas(max(32_768, scratch[r]), 128) for r in (16, 32, 64)] == [2, 2, 1]
    assert [_resident_ctas(max(16_384, scratch[r]), 64) for r in (16, 32)] == [4, 3]


def test_sm86_output_staging_would_limit_sm75():
    # Reusing the SM86 128x128 output_tile verbatim would also break the 32 KiB budget.
    warp_n = 128 // 2
    pitch = warp_n // 2 + 4  # uint32 words
    output_bytes = (_THREADS_PER_CTA // 32) * 32 * pitch * 4
    assert output_bytes == 36_864
    assert _resident_ctas(max(32_768, output_bytes), 64) == 1


def test_t10_ridge_points_and_moss_waves():
    bandwidth = 403.2e9  # bytes/s
    assert 160e12 / bandwidth == pytest.approx(396.8254, abs=1e-4)
    assert 80e12 / bandwidth == pytest.approx(198.4127, abs=1e-4)
    wave = 56 * _resident_ctas(32_768, 128)
    assert wave == 112
    for n, full, remainder in [(16_384, 41, 16), (3072, 7, 80)]:
        ctas = (4608 // 128) * (n // 128)
        assert divmod(ctas, wave) == (full, remainder)


def _pack_m16n8k8(a, b):
    # A: two f16x2 registers separated by eight rows. B: one f16x2 down K.
    a_pairs = np.stack((a[_ROW, _PAIR], a[_ROW + 8, _PAIR]), axis=1)
    return _b32(a_pairs), _b32(b[_PAIR, _ROW])


def _mma_m16n8k8(a_reg, b_reg, c):
    """mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 with sequential FP32 sums."""
    a = a_reg.view("<f2").reshape(32, 2, 2).astype(np.float32)
    b = b_reg.view("<f2").reshape(32, 2).astype(np.float32)
    d = c.copy()  # d0,d1 at row g, d2,d3 at row g+8
    for k in range(8):
        lhs = a[4 * _GROUP + k // 2, :, k % 2]
        rhs = b[4 * _PAIR + k // 2, k % 2]
        d += (lhs[:, :, None] * rhs[:, None, :]).reshape(32, 4)
    return d


def test_m16n8k8_register_order():
    a = np.arange(128, dtype="<f2").reshape(16, 8)
    b = np.arange(64, dtype="<f2").reshape(8, 8)
    ar, br = _pack_m16n8k8(a, b)
    assert ar.shape == (32, 2) and br.shape == (32,)
    # Lane 5 has group 1, K pair (2,3). Lane 31 reaches the last element.
    np.testing.assert_array_equal(ar.view("<f2")[[5, 31]], [[10, 11, 74, 75], [62, 63, 126, 127]])
    np.testing.assert_array_equal(br.view("<f2").reshape(32, 2)[[5, 31]], [[17, 25], [55, 63]])


def test_rank32_lora_four_m16n8k8_slices():
    rng = np.random.default_rng(7508)
    h = rng.uniform(-1, 1, (16, 32)).astype(np.float32)
    w = rng.uniform(-1, 1, (8, 32)).astype(np.float32)
    base = rng.uniform(-1, 1, (16, 8)).astype(np.float32)
    h16, w16 = h.astype("<f2"), w.astype("<f2")
    d = np.column_stack((base[_ROW, _PAIR], base[_ROW + 8, _PAIR]))
    for k in range(0, 32, 8):
        ar, br = _pack_m16n8k8(h16[:, k:k + 8], w16[:, k:k + 8].T)
        d = _mma_m16n8k8(ar, br, d)
    actual = d.reshape(8, 4, 2, 2).transpose(2, 0, 1, 3).reshape(16, 8)

    # Separate accumulation error from the input rounding in H @ W.T.
    hq, wq = h16.astype(np.float32), w16.astype(np.float32)
    rounded = base + (torch.from_numpy(hq) @ torch.from_numpy(wq).T).numpy()
    np.testing.assert_allclose(actual, rounded, rtol=1e-6, atol=2e-6)
    full = base + (torch.from_numpy(h) @ torch.from_numpy(w).T).numpy()
    rounding_bound = np.abs(h - hq) @ np.abs(w).T + np.abs(hq) @ np.abs(w - wq).T
    assert np.all(np.abs(actual - full) <= rounding_bound + 4e-6)


# SM75 prototype: A and B_T share the same register order, unlike SM86 above.
def _sector(bk, row, k):
    return (row * bk + k) ^ ((row & 7) << 4)


def _fragment_base(bk, base, row):
    return base + _sector(bk, row + (_LANE & 15), _LANE & 16)


@pytest.mark.parametrize("bk", [32, 64])
def test_sm75_sector_permutation_and_fragment_arithmetic(bk):
    row, k = np.indices((128, bk))
    off = _sector(bk, row, k)
    np.testing.assert_array_equal(np.sort(off.ravel()), np.arange(128 * bk))
    assert np.all(off[:, ::16] % 16 == 0)
    np.testing.assert_array_equal(off.reshape(128, -1, 16), off[:, ::16, None] + np.arange(16))
    # For BK=32 the XOR can flip bit 6 but cannot leave a four-row region.
    np.testing.assert_array_equal(off >> 7, row // (128 // bk))
    if bk == 32:
        np.testing.assert_array_equal((off ^ (row * bk + k)) & 64, (row & 4) << 4)

    for base in (0, 128 * bk):
        for sub in range(bk // 32):
            r, c = row[:-16, :32], k[:-16, :32]
            addr = (base + _sector(bk, r, c)) ^ (sub * 32)
            np.testing.assert_array_equal(addr, base + _sector(bk, r, c + sub * 32))
            np.testing.assert_array_equal(addr + 16 * bk, base + _sector(bk, r + 16, c + sub * 32))
            for start in range(0, 128, 16):
                ptr = _fragment_base(bk, base, start) ^ (sub * 32)
                want = base + off[start + (_LANE & 15), (_LANE & 16) + sub * 32]
                np.testing.assert_array_equal(ptr, want)
                _check_x4_banks(ptr)


def _dot32(a, b, n, scale, acc):
    for m in range(2):
        dot = _mma_m8n8k16(a[m], b[n], np.zeros((32, 2), dtype=np.int32))
        dot = _mma_m8n8k16(a[m + 2], b[n + 2], dot)
        pair = acc[:, 2 * m:2 * m + 2]
        # These bounded dyadic inputs are exact in FP64 before the FP32 store.
        pair[:] = dot.astype(np.float64) * scale + pair


def test_sm75_dot32_fused_rounding():
    # 96 * (1 + 2**-23) is exactly halfway between two float32 values.
    # Cancelling the 96 exposes any rounding before the addition.
    a = np.full((4, 32), 0x01010101, dtype="<u4")
    b = np.full((4, 32), 0x03030303, dtype="<u4")
    acc = np.full((32, 4), -96, dtype=np.float32)
    scale = np.float32(1 + 2**-23)
    _dot32(a, b, 1, scale, acc)
    expected = np.float32(96 * 2**-23)
    assert np.float32(96) * scale - np.float32(96) != expected
    np.testing.assert_array_equal(acc, expected)


def _sm75_warp(a, bt, sa, sb, wm, wn):
    bk = a.shape[1]
    smem = np.empty(a.size + bt.size, dtype=np.int8)
    offsets = _sector(bk, *np.indices(a.shape))
    smem[offsets] = a
    smem[a.size + offsets] = bt
    ap = _fragment_base(bk, 0, wm * 32)
    bp = _fragment_base(bk, a.size, wn * 64)
    acc = np.zeros((2, 8, 32, 4), dtype=np.float32)
    for sub in range(bk // 32):
        ar = [_load_x4(smem, (ap ^ (sub * 32)) + i * 16 * bk) for i in range(2)]
        for p in range(4):
            br = _load_x4(smem, (bp ^ (sub * 32)) + p * 16 * bk)
            scale = sa[wm, sub] * sb[wn * 2 + p // 2, sub]
            for i in range(2):
                for n in range(2):
                    _dot32(ar[i], br, n, scale, acc[i, p * 2 + n])
    return acc


def _store_warp(acc):
    # Each lane writes a pair of adjacent columns at each of two rows.
    i, n, lane, j = np.indices(acc.shape)
    row = i * 16 + (j // 2) * 8 + (lane >> 2)
    col = n * 8 + (lane & 3) * 2 + j % 2
    np.testing.assert_array_equal(np.sort((row * 64 + col).ravel()), np.arange(32 * 64))
    tile = np.empty((32, 64), dtype=acc.dtype)
    tile[row, col] = acc
    return tile


def _int8_inputs(bk, extremes=False):
    rng = np.random.default_rng(7500 + bk)
    a, bt = rng.integers(-128, 128, (2, 128, bk), dtype=np.int8)
    if extremes:
        a.fill(-128)
        bt[::2] = -128
        bt[1::2] = 127
    # Distinct powers of two for each 32-row/column block and K32 slice.
    sa = np.array([[1, 2], [2, 1], [4, 1], [1, 4]], np.float32) / 512
    sb = np.array([[1, 4], [2, 1], [4, 2], [1, 2]], np.float32) / 512
    return a, bt, sa[:, :bk // 32], sb[:, :bk // 32]


def _int8_reference(a, bt, sa, sb):
    out = np.zeros((128, 128), dtype=np.float32)
    for sub in range(a.shape[1] // 32):
        ks = slice(sub * 32, sub * 32 + 32)
        dot = a[:, ks].astype(np.int32) @ bt[:, ks].astype(np.int32).T
        left = np.repeat(sa[:, sub], 32)[:, None]
        right = np.repeat(sb[:, sub], 32)[None, :]
        out += dot.astype(np.float32) * left * right
    return out


@pytest.mark.parametrize("bk", [32, 64])
@pytest.mark.parametrize("extremes", [False, True])
def test_sm75_warp_tile64_dot32_and_store(bk, extremes):
    inputs = _int8_inputs(bk, extremes)
    ref = _int8_reference(*inputs)
    for wm in range(4):
        for wn in range(2):
            tile = _store_warp(_sm75_warp(*inputs, wm, wn))
            expected = ref[wm * 32:(wm + 1) * 32, wn * 64:(wn + 1) * 64]
            np.testing.assert_array_equal(tile.view(np.uint32), expected.view(np.uint32))


_TILE_R = 16
_PITCH_R = 24
_W_BASE = 128 * _PITCH_R * 2  # byte offset of sW after sH


def _lora_ptr(base, row):
    offset = (_LANE & 15) * _PITCH_R + (_LANE >> 4) * 8
    return base + (row * _PITCH_R + offset) * 2


def _stage_lora(h, w, start):
    # Only the unused rank positions are zero. Poison the eight pitch-padding
    # elements so a stray load cannot silently contribute a valid product.
    smem = np.full((2, 128, _PITCH_R), np.nan, dtype="<f2")
    count = min(_TILE_R, h.shape[1] - start)
    smem[:, :, count:_TILE_R] = 0
    smem[0, :, :count] = h[:, start:start + count]
    smem[1, :, :count] = w[:, start:start + count]
    return smem.ravel()


def test_sm75_lora_pitch_alignment_and_banks():
    # The first eight 48-byte rows start at eight different four-bank groups.
    first = _lora_ptr(0, 0)[:8]
    np.testing.assert_array_equal(first // 4 % 32, [0, 12, 24, 4, 16, 28, 8, 20])
    for base in (0, _W_BASE):
        for row in range(0, 128, 16):
            ptr = _lora_ptr(base, row)
            _check_x4_banks(ptr)
            np.testing.assert_array_equal(ptr[:16], base + np.arange(row, row + 16) * 48)
            np.testing.assert_array_equal(ptr[16:], ptr[:16] + 16)


def _apply_lora(acc, h, w, wm, wn):
    ha = _lora_ptr(0, wm * 32)
    wa = _lora_ptr(_W_BASE, wn * 64)
    stride = 16 * _PITCH_R * 2
    for start in range(0, h.shape[1], _TILE_R):
        smem = _stage_lora(h, w, start)
        a = [_load_x4(smem, ha + m * stride) for m in range(2)]
        for p in range(4):
            b = _load_x4(smem, wa + p * stride)
            _lora_mma_pair(acc, p, a, b)


def _lora_mma_pair(acc, p, a, b):
    for s in (0, 2):
        for m in range(2):
            ar = np.stack((a[m][s], a[m][s + 1]), axis=1)
            for n in range(2):
                dst = acc[m, p * 2 + n]
                dst[:] = _mma_m16n8k8(ar, b[s + n], dst)


@pytest.mark.parametrize("rank", [13, 16, 32])
@pytest.mark.parametrize("exact", [True, False], ids=["dyadic", "random-fp16"])
def test_sm75_apply_lora_on_int8_warp(rank, exact):
    rng = np.random.default_rng(75100 + rank)
    if exact:
        # Products and the INT8 base share a 2**-18 grid. Keep all partial
        # sums within 24 significant bits so even a one-bit error is visible.
        h, w = rng.integers(-32, 33, (2, 128, rank)).astype("<f2") / 64
    else:
        h, w = rng.uniform(-0.5, 0.5, (2, 128, rank)).astype("<f2")
    inputs = _int8_inputs(64)
    serial = _int8_reference(*inputs)
    ref = serial + (torch.from_numpy(h).float() @ torch.from_numpy(w).float().T).numpy()
    # Independent dense outer products, in the same FP32 addition order as the warp.
    for k in range(rank):
        serial += h[:, k, None].astype(np.float32) * w[None, :, k].astype(np.float32)
    actual = np.empty_like(ref)
    for wm in range(4):
        for wn in range(2):
            acc = _sm75_warp(*inputs, wm, wn)
            _apply_lora(acc, h, w, wm, wn)
            actual[wm * 32:(wm + 1) * 32, wn * 64:(wn + 1) * 64] = _store_warp(acc)
    np.testing.assert_array_equal(actual.view(np.uint32), serial.view(np.uint32))
    if exact:
        np.testing.assert_array_equal(actual.view(np.uint32), ref.view(np.uint32))
    else:
        np.testing.assert_allclose(actual, ref, rtol=3e-6, atol=3e-6)


def _schedule(pid, m_pad, grids_n, group_m):
    """Vectorized SM75 schedule on logical 128x128 tile IDs."""
    grids_m = (m_pad + 127) // 128
    group = pid // (group_m * grids_n)
    rows = np.minimum(group_m, grids_m - group * group_m)
    inner = pid - group * group_m * grids_n
    first_owned_row = (group * group_m + inner % rows) * 128
    block_m = np.minimum(first_owned_row, m_pad - 128)
    column = inner // rows
    column = np.where(group & 1, grids_n - 1 - column, column)
    overlap_rows = first_owned_row - block_m
    return block_m, column, overlap_rows


def _check_schedule_coverage(m_pad, n, group_m, order, tail):
    # Each cell is an entire 32x64 region. Count repeated indices separately.
    hits = np.zeros((m_pad // 32, n // 64), dtype=np.int32)
    main = len(order) - tail
    for bn, count in ((128, main), (64, 2 * tail)):
        if not count:
            continue
        block_id = np.arange(count)
        # As in the SM86 launch, two consecutive suffix CTAs share one logical ID.
        pid = block_id if bn == 128 else main + (block_id >> 1)
        block_m, column, overlap = _schedule(pid, m_pad, n // 128, group_m)
        np.testing.assert_array_equal(block_m + overlap, order[pid, 0])
        np.testing.assert_array_equal(column, order[pid, 1])
        np.testing.assert_array_equal(overlap, np.maximum(order[pid, 0] + 128 - m_pad, 0))
        assert np.all((block_m >= 0) & (block_m + 128 <= m_pad) & (block_m % 32 == 0))
        assert np.all((overlap >= 0) & (overlap < 128) & (overlap % 32 == 0))

        cta, wm = np.nonzero(np.arange(4) * 32 >= overlap[:, None])
        rows = block_m[cta] // 32 + wm
        cols = column[cta] * 2
        if bn == 64:
            cols += block_id[cta] & 1
        np.add.at(hits, (rows[:, None], cols[:, None] + np.arange(bn // 64)), 1)
    np.testing.assert_array_equal(hits, 1, err_msg=f"{tail} logical suffix tiles")


@pytest.mark.parametrize("m_pad", [128, 160, 192, 4608])
@pytest.mark.parametrize("n", [3072, 16384])
@pytest.mark.parametrize("group_m", [4, 8])
def test_sm75_t10_schedule_ownership(m_pad, n, group_m):
    # Independently enumerate the snake, including the last short row group.
    order = []
    for group, top in enumerate(range(0, m_pad, 128 * group_m)):
        columns = range(n // 128)
        rows = range(top, min(top + 128 * group_m, m_pad), 128)
        for col in (reversed(columns) if group % 2 else columns):
            order.extend((row, col) for row in rows)
    order = np.asarray(order)
    # Unsplit plus partial final waves at one and two CTAs per T10 SM.
    for tail in sorted({0, len(order) % 56, len(order) % 112}):
        _check_schedule_coverage(m_pad, n, group_m, order, tail)
