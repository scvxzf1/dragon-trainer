"""Offline CUDA 12.8 audit of the SM75 BM64 E8/E8 kernels.

Run python scripts/quantization/audit_sm75_small_m.py [--keep-tmp].
The two t256 controls are opt-in. Counts are static per K32 loop body,
except STG128 (whole epilogue). CTA/SM is a resource ceiling, not timing.
"""

import argparse
import os
import re
import tempfile
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np

if __package__:
    from . import audit_sm75_cubin as base
    from . import audit_sm75_lora as lora
else:
    import audit_sm75_cubin as base
    import audit_sm75_lora as lora


class Kernel(NamedTuple):
    bn: int
    threads: int
    min_ctas: int
    fp32: bool

    @property
    def smem(self):
        return 2 * (64 + self.bn) * 32

    @property
    def wn(self):
        return 64 * self.bn // self.threads


ENTRIES = {
    f"jf_sm75_bm64_n{bn}_fp{bits}{'_t256' if threads == 256 else ''}": Kernel(
        bn, threads, ctas, bits == 32
    )
    for bn, threads, ctas in ((128, 128, 4), (64, 128, 6), (128, 256, 3))
    for bits in (16, 32)
}
DEFAULT = frozenset(name for name, cfg in ENTRIES.items() if cfg.threads == 128)
M_VALUES = (64, 96, 97, 512, 576, 608, 1152, 1216)
N_VALUES = (64, 128, 192, 1024, 1536)
K_VALUES = (64, 128, 192)


def compile_header(directory: Path) -> tuple[str, str, str]:
    # base.cuda_bin resolves CUDA_HOME, CUDA_PATH, nvcc on PATH, then cuda128.
    # compile_unit runs nvcc -ptx, ptxas -arch=sm_75 -O3 -v and nvdisasm -c -hex.
    for tool in ("nvcc", "ptxas", "nvdisasm"):
        version = base.run_tool(directory, tool, "-V")
        if "release 12.8," not in version:
            raise RuntimeError(f"Expected CUDA 12.8 for {tool}, got {version}")
    lines = [
        "#define JF_SM75_SMALL_M_COMPARE 1",
        '#include "jetfire_sm75_small_m.cuh"',
    ]
    # Dynamic SMEM isn't reported by ptxas. Check the actual launch constants.
    for name, cfg in ENTRIES.items():
        lines.append(f"static_assert({name}_threads == {cfg.threads});")
        lines.append(f"static_assert({name}_smem_bytes == {cfg.smem});")
    source = directory / "small_m.cu"
    source.write_text("\n".join(lines) + "\n")
    log, sass = base.compile_unit(directory, source, "small_m")
    return (directory / "small_m.ptx").read_text(), log, sass


def check_ptx(ptx: str) -> None:
    if ".target sm_75" not in ptx or ".extern .shared .align 128" not in ptx:
        raise ValueError("Expected SM75 and aligned dynamic SMEM")
    if bad := lora.FORBIDDEN_PTX.search(ptx):
        raise ValueError(f"Forbidden PTX: {bad[0]}")
    entries = re.findall(
        r"\.entry\s+(\w+)\s*\(([^)]*)\)([^{]*)\{(.*?)^\}", ptx, re.MULTILINE | re.DOTALL
    )
    if sorted(name for name, *_ in entries) != sorted(ENTRIES):
        raise ValueError("PTX entry manifest mismatch")
    for name, params, bounds, body in entries:
        cfg = ENTRIES[name]
        if re.findall(r"\.param\s+\.[ubs](\d+)", params) != lora.ABI:
            raise ValueError(f"{name}: expected 18-argument jf_aligned ABI")
        if (
            f".maxntid {cfg.threads}, 1, 1" not in bounds
            or f".minnctapersm {cfg.min_ctas}" not in bounds
        ):
            raise ValueError(f"{name}: incorrect launch bounds")
        required = {
            "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32": cfg.wn,
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16": 2 + cfg.wn // 16,
            "ld.global.nc.v4.u32": 2 * (1 + cfg.wn // 32),
            "bar.sync": 2,  # K32 and final scratch handoff
            "0fCB400000": cfg.wn // 2,
            "fma.rn.f32": cfg.wn,
            "st.global.v4.u32": cfg.wn // (4 if cfg.fp32 else 8),
        }
        for op, count in required.items():
            if body.count(op) != count:
                raise ValueError(f"{name}: expected {count} PTX {op}")


def check_bias(name: str, section: str) -> None:
    # Parameter 4 is the nullable bias. Both words must guard all scalar
    # loads, and each column needs its own predicate for an odd logical N.
    cfg = ENTRIES[name]
    post = section[section.rindex("IMMA.8816") :]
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
    load = r"LDG\.E\.SYS" if cfg.fp32 else r"LDG\.E\.U16\.SYS"
    masked = re.findall(r"@!?P\d+\s+" + load + r"\b", body)
    if (
        len(masked) != cfg.wn // 4
        or post.count("LDG.") != len(masked)
        or body.count("FADD") != cfg.wn
    ):
        raise ValueError(f"{name}: incorrect masked bias loads or adds")


def check_sass(name: str, section: str) -> dict:
    if bad := lora.FORBIDDEN_SASS.search(section):
        raise ValueError(f"{name}: forbidden SASS {bad[0]}")
    cfg = ENTRIES[name]
    loop = base.k32_loop(name, section)
    expected = {
        "LDG.E.128": 1 + cfg.wn // 32,
        "LDG.E.128.CONSTANT.SYS": 1 + cfg.wn // 32,
        "IMMA.8816": cfg.wn,
        "I2F": cfg.wn // 2,
        "I2FP": 0,
        "FADD": cfg.wn // 2,
        "FFMA": cfg.wn,
        "BAR.SYNC": 1,
    }
    for op, count in expected.items():
        if loop[op] != count:
            raise ValueError(f"{name}: expected {count} K32 {op}, got {loop[op]}")
    if loop["last_ldg_pc"] >= loop["first_imma_pc"] or loop["magic_loads"] != 2:
        raise ValueError(f"{name}: late prefetch or wrong magic seed load count")
    accumulation = section[section.index("IMMA.8816") : section.rindex("FFMA") + 4]
    if re.search(r"@!?\w+\s+FFMA|\b(?:BRA|BRX|JMP|EXIT|RET)\b", accumulation):
        raise ValueError(f"{name}: conditional accumulation can suppress NaNs")
    ops = [op for _, op in base.INSTRUCTION.findall(section)]
    counts = base.count_ops(ops, (*base.OPS, "LDG.E.U8", "LDG.E.128.CONSTANT.SYS"))
    if (
        counts["STG.E.128"] != cfg.wn // (4 if cfg.fp32 else 8)
        or counts["BAR.SYNC"] != 2
        or counts["LDG.E.U8"] != 1 + cfg.wn // 32
        or counts["LDG.E.128.CONSTANT.SYS"] != 2 * expected["LDG.E.128"]
    ):
        raise ValueError(f"{name}: incorrect vector store, barrier or E8/E8 load count")
    check_bias(name, section)
    return {"k32": loop, "stg128": counts["STG.E.128"]}


def audit(ptx: str, log: str, sass: str) -> dict:
    check_ptx(ptx)
    report = base.parse_ptxas(log, frozenset(ENTRIES))
    parts = re.split(r"(?m)^\s*\.section\s+\.text\.([^,\s]+)", sass)
    if sorted(parts[1::2]) != sorted(ENTRIES):
        raise ValueError("SASS entry manifest mismatch")
    for name, section in zip(parts[1::2], parts[2::2], strict=True):
        cfg = ENTRIES[name]
        row = report[name]
        if any(row[key] for key in ("spill_loads", "spill_stores", "stack_frame")):
            raise ValueError(f"{name}: spill or stack frame: {row}")
        smem = row["static_smem"] + cfg.smem
        if smem > 16384 or not 0 < row["regs"] <= 255:
            raise ValueError(f"{name}: SMEM or register budget exceeded: {row}")
        launch = base.Launch(bn=cfg.bn, bk=32, threads=cfg.threads)
        ctas = base.occupancy(row["regs"], smem, launch, 56)["cta_per_sm"]
        if ctas < cfg.min_ctas:
            raise ValueError(f"{name}: expected >= {cfg.min_ctas} CTA/SM, got {ctas}")
        row.update(
            smem=smem,
            cta_per_sm=ctas,
            cta_32k=min(ctas, 32768 // smem),
            **check_sass(name, section),
        )
    return report


def tiles(mp: int, npad: int, bn: int):
    """Enumerate G8 in traversal order, independently of the PID formula."""
    rows = (mp + 63) // 64
    for group in range(0, rows, 8):
        columns = range(0, npad, bn)
        if group // 8 % 2:
            columns = reversed(columns)
        for col in columns:
            for i in range(group, min(group + 8, rows)):
                row = min(64 * i, mp - 64)
                yield row, col, 64 * i - row


def convert(dot):
    """Model the m8 seed in the first eight rows of each 16-row panel."""
    seeded = (dot + np.int32(0x4B400000)).view(np.float32) - np.float32(12582912)
    return np.where(np.arange(64)[:, None] % 16 < 8, seeded, dot.astype(np.float32))


def tiled(a, b, sa, sb, m, bn, bias):
    """Return FP32 output before and after optional bias in the same pass."""
    mp, kp = a.shape
    npad = b.shape[0]
    sa, sb = lora._decode(sa), lora._decode(sb)
    bare = np.empty((m, npad), np.float32)
    result = np.empty_like(bare)
    writes = np.zeros((mp, npad), np.uint8)
    for row, col, overlap in tiles(mp, npad, bn):
        acc = np.zeros((64, bn), np.float32)
        for i in range(kp // 32):
            ks = slice(i * 32, (i + 1) * 32)
            lhs = a[row : row + 64, ks].astype(np.int32)
            rhs = b[col : col + bn, ks].astype(np.int32)
            dot = lhs[:, :16] @ rhs[:, :16].T + lhs[:, 16:] @ rhs[:, 16:].T
            left = sa[row // 32 : row // 32 + 2, i].repeat(32)
            right = sb[col // 32 : (col + bn) // 32, i].repeat(32)
            acc += convert(dot) * (left[:, None] * right[None, :])
        for wm in (0, 32):
            start = row + wm
            if wm < overlap or start >= m:
                continue
            count = min(32, m - start)
            dst = np.s_[start : start + count, col : col + bn]
            bare[dst] = acc[wm : wm + count]
            result[dst] = bare[dst]
            if bias is not None:
                valid = bias[col : col + bn]
                result[start : start + count, col : col + len(valid)] += valid
            writes[dst] += 1
    if not np.all(writes[:m] == 1) or np.any(writes[m:]):
        raise AssertionError("Missing, duplicate or out-of-bounds write")
    return bare, result


def cpu_case(m, n, k, bn, *, nonfinite=True, with_bias=True):
    """Compare K16+K16 with dense dequantized FP64 on exact dyadic inputs."""
    if min(m, n, k) < 1 or bn not in (64, 128):
        raise ValueError("Positive dimensions and BN=64 or 128 required")
    mp = max(64, (m + 31) // 32 * 32)
    npad = (n + bn - 1) // bn * bn
    kp = (k + 31) // 32 * 32
    rng = np.random.default_rng(7500 + m + n + k)

    def operand(rows, padded):
        codes = np.zeros((padded, kp), np.int8)
        codes[:rows, :k] = rng.integers(-16, 17, (rows, k), dtype=np.int8)
        scales = rng.integers(119, 122, (padded // 32, kp // 32), dtype=np.uint8)
        scales[0, 0] = 0
        return codes, scales

    a, sa = operand(m, mp)
    b, sb = operand(n, npad)
    bias = rng.integers(-8, 9, n).astype(np.float32) / 32 if with_bias else None
    if nonfinite:
        # Zero dots must still propagate both a left and a right NaN scale.
        a[:32, :32] = 0
        b[:32, -32:] = 0
        sa[0, 0] = sb[0, -1] = 255
        if bias is not None:
            bias[-1] = np.nan
    lhs, rhs = lora._dense(a, sa)[:m, :k], lora._dense(b, sb)[:n, :k]
    ref = np.einsum("ik,jk->ij", lhs, rhs)
    bare, result = tiled(a, b, sa, sb, m, bn, bias)
    np.testing.assert_array_equal(bare[:, :n], ref)
    if bias is not None:
        ref += bias
    np.testing.assert_array_equal(result[:, :n], ref)
    np.testing.assert_array_equal(
        result[:, :n].astype(np.float16), ref.astype(np.float16)
    )
    np.testing.assert_array_equal(result[:, n:], bare[:, n:])
    return result[:, :n]


def cpu_parity() -> int:
    cases = 0
    for m, n, k, bn in product(M_VALUES, N_VALUES, K_VALUES, (128, 64)):
        cpu_case(m, n, k, bn)
        cases += 1
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--keep-tmp", action="store_true", help="retain compiler artifacts"
    )
    parser.add_argument("--cpu-only", action="store_true", help="only run NumPy parity")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    print(f"CPU parity: {cpu_parity()} shape/tile cases passed (bias, no bias, NaN)")
    if args.cpu_only:
        return
    with tempfile.TemporaryDirectory(
        prefix="jf-sm75-small-m-", delete=not args.keep_tmp
    ) as tmp:
        if args.keep_tmp:
            print(f"Retained artifacts: {tmp}")
        report = audit(*compile_header(Path(tmp)))
    print(
        "CTA/SM estimates for 64/32 KiB shared memory. K32 loop counts, STG128 per epilogue."
    )
    print(
        "Kernel                        Thr Reg  SMEM Stack Spill S/L CTA/SM LDG128 IMMA I2F FADD FFMA STG128"
    )
    for name, cfg in ENTRIES.items():
        r = report[name]
        loop = r["k32"]
        print(
            f"{name:<29} {cfg.threads} {r['regs']:>3} {r['smem']:>5} {r['stack_frame']:>5} "
            f"{r['spill_stores']:>6}/{r['spill_loads']} {r['cta_per_sm']:>5}/{r['cta_32k']} "
            f"{loop['LDG.E.128']:>5} {loop['IMMA.8816']:>4} {loop['I2F']:>3} "
            f"{loop['FADD']:>4} {loop['FFMA']:>4} {r['stg128']:>6}"
        )
    print("SM75 ABI passed. STRONG.CTA and forbidden instructions: 0")


if __name__ == "__main__":
    main()
