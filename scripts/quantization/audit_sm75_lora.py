"""Offline CUDA 12.8 audit and CPU model for the SM75 fused LoRA header.

Run with python scripts/quantization/audit_sm75_lora.py [--keep-tmp].
The cubin includes the optional U2 entries. No CUDA driver is loaded.
W17 k32_4st_ld128 + burst counts are static per K128/R16 loop body.
Occupancy is an estimate.
"""

import argparse
import os
import re
import sys
import tempfile
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from . import audit_sm75_cubin as base
else:
    import audit_sm75_cubin as base


RANKS = (1, 7, 16, 17, 32, 33, 48, 64)
U3 = base.LORA_U3
U2 = tuple(
    f"jf_sm75_lora_u2_{left}_e8_fp16_r{rank}"
    for rank in (16, 32)
    for left in ("e8", "fp")
)
ENTRIES = U3 + U2
ABI = ["64"] * 6 + ["32"] * 9 + ["64", "64", "32"]
FORBIDDEN_PTX = re.compile(
    r"cp\.async|mbarrier|L2::256B|m16n8k(?:16|32)|\.bf16|\.tf32|wgmma|stmatrix|ldmatrix\.sync\.aligned\.m16",
    re.IGNORECASE,
)
FORBIDDEN_SASS = re.compile(
    r"STRONG\.CTA|LDGSTS|LDGDEPBAR|CPASYNC|IMMA\.168|HMMA\.16816|BF16|TF32|WGMMA|UTMA|STSM|"
    r"\b(?:LDL|STL|MEMBAR)\b"
)
LAUNCH = base.U3_LAUNCHES[U3[0]]
IMMA = "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32"
HMMA = "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"


def compile_header(directory: Path) -> tuple[str, str, str]:
    for tool in ("nvcc", "ptxas", "nvdisasm"):
        version = base.run_tool(directory, tool, "-V")
        if "release 12.8," not in version:
            raise RuntimeError(f"Expected CUDA 12.8 for {tool}, got {version}")
    lines = ["#define JF_SM75_LORA_ENABLE_U2 1", '#include "jetfire_sm75_lora.cuh"']
    # Dynamic SMEM is absent from ptxas resource lines. Assert the actual
    # launch constants in the same TU, independently of the occupancy model.
    for name in ENTRIES:
        lines.append(
            f"static_assert({name}_threads == 256 && {name}_smem_bytes == 32768);"
        )
    source = directory / "lora.cu"
    source.write_text("\n".join(lines) + "\n")
    log, sass = base.compile_unit(directory, source, "lora")
    return (directory / "lora.ptx").read_text(), log, sass


def check_rank_loop(name: str, body: str) -> None:
    # Counted HMMA instructions alone cannot distinguish 16 from 64.
    # Inspect the back edge between the last HMMA and the scratch handoff.
    tail = body[body.rindex("mma.sync.aligned.m16n8k8") :].split("bar.sync", 1)[0]
    if name.endswith("_r16"):
        if re.search(r"\bbra\b", tail):
            raise ValueError(f"{name}: expected single R16 pass")
        return
    rank = re.search(r"ld\.param\.u32\s+(%r\d+), \[\w+_param_17\]", body)
    loop = re.search(
        r"add\.s32\s+(%r\d+), %r\d+, 16;\s+"
        r"setp\.lt\.[su]32\s+(%p\d+), \1, (\w+|%r\d+);\s+"
        r"@\2 bra\s+([\w$]+);",
        tail,
    )
    if not rank or not loop or loop[3] != ("32" if name.endswith("_r32") else rank[1]):
        raise ValueError(f"{name}: incorrect R16 stride or rank bound")
    start = body.find("\n" + loop[4] + ":")
    if (
        start < 0
        or body[start:].count("bar.sync") != 3
        or body[start:].count("mma.sync.aligned.m16n8k8") != 32
    ):
        raise ValueError(f"{name}: rank loop misses cooperative load or HMMA")


def check_ptx_batch(name: str, body: str) -> None:
    # Kp is argument 11. Clamp vector reads to Kp-16 even when a stage
    # is inactive. Only the four Kp guards may bypass scale loads and dots.
    _, load, compute, panels, _, _ = body.split("bar.sync")
    kp = re.search(r"ld\.param\.u32\s+(%r\d+), \[\w+_param_11\]", body)
    if not kp or not re.search(
        rf"add\.s32\s+(%r\d+), {kp[1]}, -16;\s+min\.s32\s+%r\d+, %r\d+, \1;", load
    ):
        raise ValueError(f"{name}: missing Kp-16 tail clamp")
    if (load.count("ld.global.nc.v4.u32") != 8 or load.count("st.shared.v4.u32") != 8
            or panels.count("ld.global.nc.v4.u32") != 2):
        raise ValueError(f"{name}: wrong batch or LoRA vector loads/stores")
    guards = list(re.finditer(
        rf"setp\.ge\.s32\s+(%p\d+), (%r\d+), {kp[1]};\s+@\1 bra\s+([\w$]+);", compute
    ))
    if len(guards) != 4:
        raise ValueError(f"{name}: expected four Kp guards")
    k = guards[0][2]
    end = 0
    fp = int("_fp_e8_" in name)
    for i, guard in enumerate(guards):
        if guard.start() < end or (i and not re.search(
            rf"add\.s32\s+{guard[2]}, {k}, {32 * i};", compute[end:guard.start()]
        )):
            raise ValueError(f"{name}: wrong K32 guard offset")
        end = compute.find("\n" + guard[3] + ":", guard.end())
        step = compute[guard.end():end]
        # PTX has four SB references. ptxas merges each pair into one LDG.
        if (
            end < 0 or "@" in step or re.search(r"\b(?:bra|brx|ret|exit)\b", step)
            or step.count(IMMA) != 64 or step.count("fma.rn.f32") != 64
            or step.count("ldmatrix.sync.aligned.m8n8.x4.shared.b16") != 6
            or step.count("ld.global.f32") != fp or step.count("ld.global.u8") != 5 - fp
            or step.count(", 255;") != 5 - fp or step.count(", 4194304, 0,") != 5 - fp
            or step.count("0fCB400000") != 64
        ):
            raise ValueError(f"{name}: incomplete K32 step or conditional NaN accumulation")
    if not re.search(
        rf"add\.s32\s+{k}, {k}, 128;\s+setp\.lt\.s32\s+(%p\d+), {k}, {kp[1]};\s+@\1 bra\s+",
        compute[end:],
    ):
        raise ValueError(f"{name}: wrong K128 batch stride or bound")


def check_ptx(ptx: str, *, expected=ENTRIES) -> None:
    if ".target sm_75" not in ptx or not re.search(
        r"\.extern \.shared \.align 128 \.b8 \w*jf_sm75_lora\w*\[\];", ptx
    ):
        raise ValueError("Missing SM75 target or aligned dynamic SMEM")
    if bad := FORBIDDEN_PTX.search(ptx):
        raise ValueError(f"Forbidden SM75 PTX instruction: {bad[0]}")
    entries = re.findall(
        r"\.entry\s+(\w+)\s*\(([^)]*)\)([^{]*)\{(.*?)^\}", ptx, re.MULTILINE | re.DOTALL
    )
    if sorted(name for name, *_ in entries) != sorted(expected) or not set(U3).issubset(expected):
        raise ValueError("PTX entry manifest mismatch")
    for name, params, bounds, body in entries:
        if name not in ENTRIES:
            continue
        if re.findall(r"\.param\s+\.[ubs](\d+)", params) != ABI:
            raise ValueError(f"{name}: expected 18-argument GEMM ABI")
        if ".maxntid 256, 1, 1" not in bounds or ".minnctapersm 2" not in bounds:
            raise ValueError(f"{name}: incorrect launch bounds")
        required = {
            IMMA: 256,
            HMMA: 32,
            "ld.global.nc.v4.u32": 10,
            "bar.sync": 5,  # two for K128, two for R16, final scratch handoff
            "st.global.v4.u32": 8 if "_fp16_" in name else 0,
            "st.global.u32": 32 if "_fp16_" in name else 0,
            "st.global.v2.f32": 32 if "_fp32_" in name else 0,
        }
        for op, count in required.items():
            if body.count(op) != count:
                raise ValueError(f"{name}: expected {count} PTX {op}")
        check_ptx_batch(name, body)
        check_rank_loop(name, body)


def check_bias(name: str, section: str) -> None:
    # The two words of parameter 4 must guard every bias access. Column
    # predicates are required even if the bias buffer is not Np-padded.
    post = section[section.rindex("HMMA.1688") :]
    guard = re.search(
        r"ISETP\.NE\.U32\.AND (P\d+), PT, RZ, c\[0x0\]\[0x180\], PT.*?"
        r"ISETP\.NE\.AND\.EX \1, PT, RZ, c\[0x0\]\[0x184\], PT, \1.*?"
        r"@!\1 BRA `?\(([\w.$]+)\)",
        post,
        re.DOTALL,
    )
    end = post.find("\n" + guard[2] + ":") if guard else -1
    if not guard or end <= guard.end():
        raise ValueError(f"{name}: missing null bias guard")
    body = post[guard.end() : end]
    load = r"LDG\.E\.SYS" if "_fp32_" in name else r"LDG\.E\.U16\.SYS"
    masked = re.findall(r"@!?P\d+\s+" + load + r"\b", body)
    if len(masked) != 16 or post.count("LDG.") != 16 or body.count("FADD") != 64:
        raise ValueError(f"{name}: missing masked bias loads or adds")


def check_sass(name: str, section: str) -> dict:
    if bad := FORBIDDEN_SASS.search(section):
        raise ValueError(f"{name}: forbidden SASS {bad[0]}")
    ops = [op for _, op in base.INSTRUCTION.findall(section)]
    counts = base.count_ops(ops, (*base.OPS, "IADD3"))
    loop = base.k32_loop(name, section)
    expected = {
        "LDG.E.128": 8,
        "LDG.E.128.CONSTANT.SYS": 8,
        "IMMA.8816": 256,
        "BAR.SYNC": 2,
        "FFMA": 256,
        "I2F": 0,
        "I2FP": 0,
        "FADD": 256,
    }
    for op, count in expected.items():
        if loop[op] != count:
            raise ValueError(f"{name}: expected {count} K128 {op}, got {loop[op]}")
    if loop["last_ldg_pc"] >= loop["first_imma_pc"] or loop["magic_loads"] != 8:
        raise ValueError(f"{name}: late prefetch or repeated IMMA seed reload")
    fp16 = "_fp16_" in name
    if (
        counts["STG.E.128"] != (8 if fp16 else 0)
        or counts["STG.E.64"] != (0 if fp16 else 32)
        or ops.count("STG.E.SYS") != (32 if fp16 else 0)
        or counts["BAR.SYNC"] != 5 or counts["STS.128"] != 12
        or counts["LDG.E.128"] != 10 or ops.count("LDG.E.128.CONSTANT.SYS") != 10
        or counts["HMMA.1688"] != 32 or counts["IMMA.8816"] != 256
        or counts["I2F"] or counts["I2FP"]
    ):
        raise ValueError(f"{name}: wrong vector loads/stores, barriers or tensor core conversion")
    check_bias(name, section)
    return {
        **base.instruction_encoding(name, section, len(ops)),
        "IADD3": counts["IADD3"],
        "k32": loop, "hmma": counts["HMMA.1688"], "bar": counts["BAR.SYNC"],
        "ldg128": counts["LDG.E.128"], "stg128": counts["STG.E.128"], "stg64": counts["STG.E.64"],
    }


def audit(ptx: str, log: str, sass: str) -> dict:
    check_ptx(ptx)
    report = base.parse_ptxas(log, frozenset(ENTRIES))
    parts = re.split(r"(?m)^\s*\.section\s+\.text\.([^,\s]+)", sass)
    if sorted(parts[1::2]) != sorted(ENTRIES):
        raise ValueError("SASS entry manifest mismatch")
    for name, section in zip(parts[1::2], parts[2::2], strict=True):
        row = report[name]
        if any(row[key] for key in ("spill_loads", "spill_stores", "stack_frame")):
            raise ValueError(f"{name}: spill or stack frame: {row}")
        smem = row["static_smem"] + LAUNCH.dynamic_smem
        if not 0 < row["regs"] <= 128 or smem != 32768:
            raise ValueError(f"{name}: register or SMEM budget exceeded: {row}")
        ctas = base.occupancy(row["regs"], smem, LAUNCH, 56)["cta_per_sm"]
        if ctas != 2:
            raise ValueError(f"{name}: expected two CTAs per SM, got {ctas}")
        row.update(smem=smem, cta_per_sm=ctas, **check_sass(name, section))
    return report


def _decode(scales):
    if scales.dtype == np.float32:
        return scales
    bits = scales.astype(np.uint32) << 23
    bits[scales == 255] |= 0x400000
    return bits.view(np.float32)


def _dense(codes, scales):
    # Independent oracle: dequantize individual elements before a dense
    # FP64 dot. The deterministic inputs below are exactly representable.
    s = scales.astype(np.float64)
    if scales.dtype == np.uint8:
        s = np.exp2(s - 127)
        s[scales == 0] = 0
        s[scales == 255] = np.nan
    return codes * s.repeat(32, axis=0).repeat(32, axis=1)


def tiles(mp: int, npad: int):
    """Yield the physical origin and number of rows owned by the previous CTA."""
    rows = (mp + 127) // 128
    cols = npad // 128
    for pid in range(rows * cols):
        group, inner = divmod(pid, 8 * cols)
        column, offset = divmod(inner, min(8, rows - 8 * group))
        first = (8 * group + offset) * 128
        start = min(first, mp - 128)
        yield start, 128 * (cols - 1 - column if group & 1 else column), first - start


def _panel(src, start, k):
    # One 128x24 panel, two threads per row. Poison the eight unused
    # columns so any accidental inclusion in a dot is observable.
    panel = np.full((128, 24), np.nan, np.float32)
    row, half = np.divmod(np.arange(256), 2)
    row, col = np.broadcast_arrays(row[:, None], half[:, None] * 8 + np.arange(8))
    r, c = start + row, k + col
    valid = (r < src.shape[0]) & (c < src.shape[1])
    panel[:, :16] = 0
    panel[row[valid], col[valid]] = src[r[valid], c[valid]]
    return panel


def _convert(dot, magic):
    # U3 and U2 seed m8 row groups 0, 1 and 2. The four-seed control
    # skips group 1. Unseeded groups add the bias after both IMMA dots.
    seed = np.int32(0x4B400000)
    rows = np.arange(128)[:, None]
    seeded = (rows % 16 < 8) | ((magic == 6) & (rows % 32 < 16))
    initial = np.where(seeded, seed, np.int32(0))
    bits = (initial + dot) + (seed - initial)
    return bits.view(np.float32) - np.float32(12582912)


def _batches(a, b):
    # Replicate load_batch's eight 16-byte vectors per row, including
    # the clamped reads into unused stages of the final K128 batch.
    kp = a.shape[1]
    for k in range(0, kp, 128):
        starts = np.minimum(k + np.arange(0, 128, 16), kp - 16)
        cols = (starts[:, None] + np.arange(16)).reshape(4, 32)
        lhs, rhs = a[:, cols].astype(np.int32), b[:, cols].astype(np.int32)
        for sub in range(4):
            if k + 32 * sub < kp:
                yield k // 32 + sub, lhs[:, sub], rhs[:, sub]


def tiled(a, b, sa, sb, hidden, up, bias, magic=LAUNCH.bias_eighths):
    """Model four K32 stages, R16 and G8 ownership before the final cast."""
    mp = a.shape[0]
    npad = b.shape[0]
    m, rank = hidden.shape
    sa, sb = _decode(sa), _decode(sb)
    output = np.empty((m, npad), np.float32)
    writes = np.zeros_like(output, dtype=np.int32)
    for row, col, overlap in tiles(mp, npad):
        acc = np.zeros((128, 128), np.float32)
        for i, lhs, rhs in _batches(a[row : row + 128], b[col : col + 128]):
            dot = lhs @ rhs.T
            left = sa[row // 32 : row // 32 + 4, i].repeat(32)
            right = sb[col // 32 : col // 32 + 4, i].repeat(32)
            acc += _convert(dot, magic) * (left[:, None] * right[None, :])
        for k in range(0, rank, 16):
            h, w = _panel(hidden, row, k), _panel(up, col, k)
            for s in (0, 8):
                acc += np.einsum("ik,jk->ij", h[:, s : s + 8], w[:, s : s + 8])
        if bias is not None:
            valid = bias[col : col + 128]
            acc[:, : len(valid)] += valid
        for warp in range(0, 128, 32):
            if warp < overlap or row + warp >= m:
                continue
            count = min(32, m - row - warp)
            dst = np.s_[row + warp : row + warp + count, col : col + 128]
            output[dst] = acc[warp : warp + count]
            writes[dst] += 1
    np.testing.assert_array_equal(writes, 1)
    return output[:, : up.shape[0]]


def cpu_case(
    rank, left_e8, promote, with_bias, *, nonfinite=False, shape=(137, 131, 65), magic=LAUNCH.bias_eighths
):
    """Compare against dequantized FP64 GEMM plus one full dense LoRA dot."""
    m, n, k = shape
    mp = max(128, (m + 31) // 32 * 32)
    npad = (n + 127) // 128 * 128
    kp = (k + 31) // 32 * 32
    dtype = np.float32 if promote else np.float16
    rng = np.random.default_rng(7500 + rank)

    def operand(rows, padded, e8):
        codes = np.zeros((padded, kp), np.int8)
        codes[:rows, :k] = rng.integers(-16, 17, (rows, k), dtype=np.int8)
        size = (padded // 32, kp // 32)
        scales = rng.integers(119, 122, size, dtype=np.uint8)
        if not e8:
            scales = rng.integers(1, 7, size).astype(np.float32) / 256
        scales[0, 0] = 0
        return codes, scales

    a, sa = operand(m, mp, left_e8)
    b, sb = operand(n, npad, True)
    hidden = rng.integers(-8, 9, (m, rank)).astype(np.float16) / 16
    up = rng.integers(-8, 9, (n, rank)).astype(np.float16) / 16
    bias = rng.integers(-8, 9, n).astype(dtype) / 32 if with_bias else None
    if nonfinite:
        # Both NaN scales meet all-zero codes. Check row and column
        # propagation separately from NaNs in the final rank tile and bias.
        a[32:64, :32] = 0
        b[:32, -32:] = 0
        sa[1, 0] = 255 if left_e8 else np.nan
        sb[0, -1] = 255
        hidden[-1, -1] = up[-2, -1] = np.nan
        if bias is not None:
            bias[-1] = np.nan
    lhs, rhs = _dense(a, sa)[:m, :k], _dense(b, sb)[:n, :k]
    ref = np.einsum("ik,jk->ij", lhs, rhs)
    ref += np.einsum("ik,jk->ij", hidden, up, dtype=np.float64)
    if bias is not None:
        ref += bias
    result = tiled(a, b, sa, sb, hidden, up, bias, magic)
    np.testing.assert_array_equal(result, ref)
    np.testing.assert_array_equal(result.astype(dtype), ref.astype(dtype))
    return result


def cpu_parity() -> int:
    cases = 0
    for rank, left_e8 in product(RANKS, (True, False)):
        for promote, bias, bad in product((False, True), repeat=3):
            cpu_case(rank, left_e8, promote, bias, nonfinite=bad)
            cases += 1
        if rank <= 32:
            # Keep the previous four-seed control alongside the six-seed default.
            cpu_case(rank, left_e8, False, True, magic=4)
            cases += 1
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--keep-tmp", action="store_true", help="retain PTX, cubin, ptxas log and SASS"
    )
    parser.add_argument(
        "--cpu-only", action="store_true", help="run just the NumPy parity checks"
    )
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    print(f"CPU parity: {cpu_parity()} cases passed")
    if args.cpu_only:
        return 0
    with tempfile.TemporaryDirectory(
        prefix="jf-sm75-lora-", delete=not args.keep_tmp
    ) as tmp:
        if args.keep_tmp:
            print(f"Retained artifacts: {tmp}")
        report = audit(*compile_header(Path(tmp)))
    print(
        "Kernel                          Reg  SMEM  CTA/SM  Stack  Spill S/L  SASS IADD3  IMMA HMMA  BAR  LDG128 STG128 STG64"
    )
    for name in ENTRIES:
        r = report[name]
        loop = r["k32"]
        print(
            f"{name:<31} {r['regs']} {r['smem']} {r['cta_per_sm']:>6} {r['stack_frame']:>6} "
            f"{r['spill_stores']:>7}/{r['spill_loads']} {r['instructions']:>5} {r['IADD3']:>5} "
            f"{loop['IMMA.8816']:>5} {r['hmma']:>4} {r['bar']:>4} "
            f"{r['ldg128']:>7} {r['stg128']:>6} {r['stg64']:>5}"
        )
    print("All entries passed. STRONG.CTA and forbidden instructions: 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
