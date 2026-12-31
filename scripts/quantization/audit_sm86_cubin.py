"""Offline GA102 audit. Run with python scripts/quantization/audit_sm86_cubin.py [--json].

No CUDA driver or PyTorch. The temporary build includes live controls, never a
production cache. Counts are static per warp. A full K64 loop has two K32 steps.
--opt controls the standalone ptxas pass. CUDA 12.8 -O1 can avoid the base
kernel's spill but changes scheduling and the mb50_lora seed count.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import math
import os
import re
import struct
import subprocess
import tempfile
from itertools import product
from pathlib import Path

BIN = Path("/opt/conda-envs/cuda128/bin")
CSRC = Path(__file__).resolve().parents[2] / "library/quantization/csrc"
LIVE = "jf_aligned_e8_s12"
LIVE_LORA = "jf_aligned_lora_s12"
BASE = "jf_sm86_mb0"
MODES = {
    LIVE: 0,
    **{f"jf_sm86_mb{25 * mode}": mode for mode in range(5)},
    "jf_sm86_mb50_g8": 2,
    "jf_sm86_mb50_2stage": 2,
    LIVE_LORA: 0,
    "jf_sm86_mb50_lora": 2,
    "jf_sm86_mb100_lora": 4,
}
OPS = ("IMMA.16832", "I2F", "I2FP", "FADD", "FFMA", "LDL", "STL", "LDGSTS", "HMMA")
INSTRUCTION = re.compile(r"/\*[\da-f]+\*/\s+((?:@!?\w+\s+)?([\w.]+)[^;\n]*;)")


def dynamic_smem(name: str) -> int:
    return (2 if name.endswith("_2stage") else 3) * 16384


def check_rounding() -> int:
    """Exact dyadic cases with known BF16 results. Compare NaNs by class only."""

    def bf16_bits(value):
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16

    # Two finite, nonzero E8M0 scales can overflow the FP32 product.
    overflow = ct.c_float(2.0**127 * 2.0).value
    cases = (
        (1, 1.0, 2.0**-8, 0x3F80),  # halfway above an even significand
        (1, 1.0, 3 * 2.0**-8, 0x3F82),
        (-1, 1.0, -(2.0**-8), 0xBF80),
        (0, 1.0, -0.0, 0x0000),
        (-1, 2.0**-134, 0.0, 0x8000),  # negative half of the smallest BF16 subnormal
        (1, overflow, 0.0, 0x7F80),
        (-1, overflow, 0.0, 0xFF80),
        (0, overflow, 1.0, None),
        (1, overflow, -math.inf, None),
        (0, math.nan, 1.0, None),
    )
    # These products/sums are exact in binary64 or non-finite, so no intermediate
    # rounding is needed to model an FP32 FMA on the selected operands.
    for dot, scale, acc, expected in cases:
        biased = struct.unpack("<f", struct.pack("<I", 0x4B400000 + dot))[0] - 12582912.0
        for x in (float(dot), biased):
            result = x * scale + acc
            actual = None if math.isnan(result) else bf16_bits(result)
            if actual != expected:
                raise ArithmeticError(f"BF16 rounding mismatch: {dot}, {scale}, {acc}, {actual}")
    return len(cases)


def check_xor_tile() -> int:
    """Enumerate all producers and uint4 consumers of the compact two-stage epilogue."""
    words = dynamic_smem("jf_sm86_mb50_2stage") // 4
    pending = {}
    for warp, lane, mi, nb, nj, half in product(range(8), range(32), range(2), range(2), range(4), range(2)):
        r = 16 * mi + (lane >> 2)
        col = nb * 16 + 4 * nj + (lane & 3)
        index = (32 * r + col) ^ ((lane >> 2) << 2)
        address = warp * 1024 + index + half * 256
        if address in pending or not 0 <= address < words:
            raise ArithmeticError(f"duplicate or out-of-bounds packed write at {address}")
        pending[address] = (warp, r + 8 * half, col)
    for warp, lane, j in product(range(8), range(32), range(8)):
        r, col = 4 * j + lane // 8, (lane % 8) * 4
        address = warp * 1024 + r * 32 + (col ^ ((r & 7) << 2))
        for word in range(4):
            if address % 4 or pending.pop(address + word, None) != (warp, r, col + word):
                raise ArithmeticError(f"unaligned or mismatched uint4 read at {address}")
    if pending or words != 8192:
        raise ArithmeticError("compact epilogue must cover exactly 32 KiB")
    return words


def cpu_check() -> dict:
    """Check FP32 bits (including +0) for all possible signed S8 K32 dots."""
    u32, f32 = struct.Struct("<I"), struct.Struct("<f")
    bound = 32 * 128**2
    for dot in range(-bound, bound + 1):
        x = f32.unpack(u32.pack(0x4B400000 + dot))[0] - 12582912.0
        if f32.pack(x) != f32.pack(dot):
            raise ArithmeticError(f"magic conversion failed for {dot}")
    zero = f32.unpack(u32.pack(0x4B400000))[0] - 12582912.0
    nan = f32.unpack(u32.pack((255 << 23) | 0x400000))[0]
    if not math.isnan(zero * nan + 1.0):
        raise ArithmeticError("lost E8M0 NaN on zero dot")
    return {
        "min": -bound,
        "max": bound,
        "bit_exact": 2 * bound + 1,
        "zero_times_nan": True,
        "bf16_cases": check_rounding(),
        "xor_words": check_xor_tile(),
    }


def check_ptx(ptx: str) -> None:
    for name, mode in MODES.items():
        signature = re.search(rf"\.entry {name}\(([^)]*)\)\s*\.maxntid 256, 1, 1", ptx)
        types = re.findall(r"\.param \.u(\d+)", signature[1]) if signature else []
        if types != ["64"] * 6 + ["32"] * 9 + ["64", "64", "32"]:
            raise ValueError(f"bad launch bounds or 18-argument ABI for {name}: {types}")
        end = ptx.index("\n}", signature.end())
        body = ptx[signature.end() : end]
        expected = {
            "sub.rn.f32": 32 * mode,
            "cvt.rn.f32.s32": 128 - 32 * mode,
            "mul.f32": 4,
            "fma.rn.f32": 128,
            "cvt.rn.bf16x2.f32": 32,
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32": 48 if "lora" in name else 0,
        }
        for op, count in expected.items():
            if body.count(op) != count:
                raise ValueError(f"{name} expected {count} {op}, got {body.count(op)}")


def compile_cubin(directory: Path, opt: int = 3) -> tuple[str, str]:
    def run(tool, *args):
        proc = subprocess.run(
            [BIN / tool, *args],
            cwd=directory,
            check=False,
            text=True,
            capture_output=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            timeout=120,
        )
        if proc.returncode:
            raise RuntimeError(f"{tool} exited {proc.returncode}\n{proc.stdout}{proc.stderr}")
        return proc.stdout + proc.stderr

    lines = ["#include <type_traits>", '#include "jetfire_sm86_exp.cuh"']
    for name in MODES:
        lines.append(f"static_assert(std::is_same_v<decltype({name}), decltype({LIVE})>);")
        if name.startswith("jf_sm86_"):
            lines.append(f"static_assert({name}_smem_bytes == {dynamic_smem(name)});")
    (directory / "audit.cu").write_text("\n".join(lines) + "\n")
    run(
        "nvcc",
        "-ccbin",
        BIN / "x86_64-conda-linux-gnu-g++",
        "-std=c++17",
        "-O3",
        "-arch=compute_80",
        "-ptx",
        "-I",
        CSRC,
        "audit.cu",
        "-o",
        "audit.ptx",
    )
    check_ptx((directory / "audit.ptx").read_text())
    log = run(
        "ptxas", "-arch=sm_86", f"-O{opt}", "-v", "-e", ",".join(MODES), "audit.ptx", "-o", "audit.cubin"
    )
    return log, run("nvdisasm", "-c", "audit.cubin")


def resources(name: str, block: str) -> dict:
    frame = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", block)
    usage = re.search(r"Used (\d+) registers(.*)", block)
    if not frame or not usage:
        raise ValueError(f"incomplete ptxas output for {name}")
    regs = int(usage[1])
    stack, stores, loads = map(int, frame.groups())
    static = sum(map(int, re.findall(r"(\d+) bytes smem\b", usage[2])))
    smem = static + dynamic_smem(name)
    # SM86 limit at maximum carveout. 8 warps/CTA, 256-register warp
    # allocation granularity, 1 KiB driver reserve per CTA. Confirm on device.
    per_cta = 8 * ((regs + 7) // 8) * 256
    ctas = min(16, 48 // 8, 65536 // per_cta, 102400 // (smem + 1024))
    return {
        "regs": regs,
        "static_smem_bytes": static,
        "smem_bytes": smem,
        "stack_bytes": stack,
        "spill_store_bytes": stores,
        "spill_load_bytes": loads,
        "ctas_per_sm": ctas,
    }


def count(section: str) -> dict:
    inst = INSTRUCTION.findall(section)
    # Match a complete mnemonic so I2F.RP and I2FP.F32.S32 stay separate.
    result = {key: sum(op == key or op.startswith(key + ".") for _, op in inst) for key in OPS}
    result["seed"] = sum("0x4b400000" in line.lower() for line, _ in inst)
    result["biased_imma"] = sum(
        op.startswith("IMMA.") and not re.search(r", RZ\s*;", line) for line, op in inst
    )
    return result


def k64_loop(section: str) -> str:
    first = section.index("IMMA.16832")
    for branch in re.finditer(r"\bBRA(?:\.\w+)*\s+`?\(([\w.$]+)\)", section):
        start = section.find("\n" + branch[1] + ":")
        if 0 <= start < first < branch.start():
            return section[start : branch.end()]
    raise ValueError("missing K64 loop back edge")


def normalized(section: str) -> list[str]:
    """Keep predicates, operands and branch targets. Ignore global label numbering."""
    labels = {m[1]: m[2] for m in re.finditer(r"^(\.L_\w+):\s*/\*([\da-f]+)\*/", section, re.MULTILINE)}
    return [re.sub(r"\.L_\w+", lambda m: labels[m[0]], line) for line, _ in INSTRUCTION.findall(section)]


def parse(log: str, sass: str, opt: int = 3) -> dict:
    def blocks(pattern, text):
        parts = re.split(pattern, text, flags=re.MULTILINE)
        result = dict(zip(parts[1::2], parts[2::2]))
        if result.keys() != MODES.keys() or len(parts) != 2 * len(MODES) + 1:
            raise ValueError(f"missing, duplicate or unexpected kernels: {result.keys() ^ MODES.keys()}")
        return result

    reports = blocks(r"Compiling entry function '([^']+)'", log)
    sections = blocks(r"^\.text\.(\w+):", sass)
    if normalized(sections[LIVE]) != normalized(sections[BASE]):
        raise ValueError("mb0 differs from live jf_aligned_e8_s12 SASS")
    rows = {}
    for name, mode in MODES.items():
        full, loop = count(sections[name]), count(k64_loop(sections[name]))
        expected = {
            "IMMA.16832": 32,
            "biased_imma": 8 * mode,
            "I2F": 0,
            "I2FP": 128 - 32 * mode,
            "FADD": 32 * mode,
            "FFMA": 128,
            "seed": 16 if opt == 1 and name == "jf_sm86_mb50_lora" else (4 if mode else 0),
            "LDGSTS": 4,
            "HMMA": 0,
        }
        if any(loop[k] != v for k, v in expected.items()):
            raise ValueError(f"{name} unexpected K64 mix: {loop}, expected {expected}")
        full["bf16_pack"] = sections[name].count("F2FP.BF16.PACK_AB")
        if (
            full["bf16_pack"] != 32
            or bool(full["HMMA"]) != ("lora" in name)
            or full["LDGSTS"] != dynamic_smem(name) // 4096
        ):
            raise ValueError(f"{name} unexpected epilogue or stage count: {full}")
        rows[name] = {
            **resources(name, reports[name]),
            "full": full,
            "k64": loop,
            "ptxas": [
                line.strip()
                for line in reports[name].splitlines()
                if "bytes stack frame" in line or "Used " in line
            ],
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--opt", type=int, choices=(1, 2, 3), default=3, help="ptxas optimization level")
    args = parser.parse_args()
    cpu = cpu_check()
    with tempfile.TemporaryDirectory(prefix="jf-sm86-") as tmp:
        rows = parse(*compile_cubin(Path(tmp), args.opt), opt=args.opt)
    if args.json:
        print(
            json.dumps(
                {"cpu": cpu, "opt": args.opt, "mb0_matches_live_sass": True, "kernels": rows}, indent=2
            )
        )
        return
    print(f"CPU {cpu} | sm_86 -O{args.opt} mb0 SASS == live | 18 args | 256 threads | BF16 RN packs=32")
    print(
        "Bytes/thread stack & spill S/L. Static full kernel counts, K64 loop in parentheses. CTA/SM is a resource bound."
    )
    print(
        "kernel                  regs smemKiB stack spillS/L CTA/SM IMMA.16832 I2F   I2FP    FADD   FFMA   seed  LDL  STL  LDGSTS HMMA"
    )
    for name, row in rows.items():
        full, loop = row["full"], row["k64"]
        spill = f"{row['spill_store_bytes']}/{row['spill_load_bytes']}"
        counts = [f"{full[k]}({loop[k]})" for k in (*OPS[:5], "seed", *OPS[5:])]
        print(
            f"{name:23} {row['regs']:4} {row['smem_bytes'] / 1024:7g} {row['stack_bytes']:5} "
            f"{spill:>8} {row['ctas_per_sm']:6} "
            + " ".join(f"{c:>{w}}" for c, w in zip(counts, (10, 5, 8, 7, 8, 5, 4, 4, 6, 4)))
        )


if __name__ == "__main__":
    main()
