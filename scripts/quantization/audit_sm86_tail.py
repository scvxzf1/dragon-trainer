"""Driver-free GA102 S12 audit. Run directly with [--json] or --cpu-only.

Build the live controls and experimental entry points in the same temporary
translation unit. Only the reported kernels are assembled into the benchmark
cubin. CTA/SM is a resource upper bound at maximum shared-memory carveout.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.quantization import audit_sm86_cubin as common

LIVE = common.LIVE
LIVE_LORA = common.LIVE_LORA
LIVE_BIAS = "jf_aligned_lora_bias_s12"
TAIL = "jf_sm86_lora_tail_bn64"
BM64 = "jf_sm86_bm64_n128"
LORA2 = "jf_sm86_lora_2stage"
SMS = 82
KREA = ((576, 6144, 16384), (608, 6144, 16384), (576, 16384, 6144))
QWEN = ((4712, 4096, 12288), (4544, 4096, 12288))
MOSS = ((4608, 16384, 3072), (4608, 3072, 8192))
ANIMA = ((4032, 8192, 2048),)
SHAPES = KREA + QWEN + MOSS + ANIMA


class Tile(NamedTuple):
    bm: int = 128
    bn: int = 128
    stages: int = 3
    group: int = 12

    @property
    def smem(self):
        return (self.bm + self.bn) * 64 * self.stages


KERNELS = {
    LIVE: Tile(),
    "jf_sm86_s12_2stage": Tile(stages=2),
    "jf_sm86_s12_g8": Tile(group=8),
    "jf_sm86_s12_g16": Tile(group=16),
    BM64: Tile(bm=64),
    BM64 + "_2stage": Tile(bm=64, stages=2),
    LIVE_LORA: Tile(),
    LIVE_BIAS: Tile(),
    TAIL: Tile(bn=64),
    LORA2: Tile(stages=2),
}


def grid(shape, bm=128):
    m, n, k = shape
    if m <= 96 or n <= 0 or n % 128 or not 128 <= k <= (2**31 - 1) // 64 or k % 64:
        raise ValueError(f"invalid aligned shape {shape}")
    return ((m + bm - 1) // bm) * (n // 128)


def tail_tiles(shape):
    """Apply the production deep-K quarter-wave heuristic to fused LoRA."""
    total = grid(shape)
    rem = total % (2 * SMS)
    return rem if shape[2] >= 4096 and total > rem and 0 < rem <= SMS // 2 else 0


def launches(shape, name, *, bias=False, split=None):
    """Return (symbol, grid.x) in stream order. Never launch an empty prefix."""
    if name != TAIL:
        return ((name, grid(shape, KERNELS[name].bm)),)
    tail = tail_tiles(shape) if split is None else split
    if not 0 < tail < grid(shape):
        raise ValueError(f"invalid suffix {tail} for {shape}")
    return ((LIVE_BIAS if bias else LIVE_LORA, grid(shape) - tail), (TAIL, 2 * tail))


def check_schedule(shape, name, split=None):
    """Check each 32-row scale block x 64 columns, clipping the last logical row.

    The launch mapper follows the device arithmetic. The expected traversal is
    generated independently in nested group, column and row order.
    """
    m, n, _ = shape
    mp, gn = (m + 31) // 32 * 32, n // 128
    bm, _, _, group = KERNELS[name]
    gm = (mp + bm - 1) // bm
    expected = []
    for i, first in enumerate(range(0, gm, group)):
        cols = range(gn) if i % 2 == 0 else reversed(range(gn))
        expected.extend(
            (r * bm, c * 128)
            for c in cols
            for r in range(first, min(first + group, gm))
        )
    pending = set(product(range(0, m, 32), range(0, n, 64)))
    for symbol, count in launches(shape, name, split=split):
        bn = KERNELS[symbol].bn
        for bid in range(count):
            pid = gm * gn - count // 2 + bid // 2 if bn == 64 else bid
            g, inner = divmod(pid, group * gn)
            col, row = divmod(inner, min(group, gm - g * group))
            start = (g * group + row) * bm
            c = (gn - 1 - col if g & 1 else col) * 128
            if (start, c) != expected[pid]:
                raise ArithmeticError(f"wrong snake order: {shape} {symbol} {bid}")
            if bn == 64:
                c += (bid & 1) * 64
            block = min(start, mp - bm)
            overlap = (-block) & (bm - 1)
            if block < 0 or block % 32 or block + overlap != start or block + bm > mp:
                raise ArithmeticError(f"bad packed row slide: {shape} {symbol} {bid}")
            for key in product(
                range(block + overlap, block + bm, 32), range(c, c + bn, 64)
            ):
                if key not in pending:
                    raise ArithmeticError(
                        f"duplicate or out-of-range store: {shape} {symbol} {key}"
                    )
                pending.remove(key)
    if pending:
        raise ArithmeticError(f"missing store: {shape} {name} {min(pending)}")


def check_output(tile):
    """Invert warp-local BF16 pair stores through the actual uint4 read layout."""
    width = tile.bn // (256 // tile.bm)
    compact = tile.stages == 2 and width == 64
    pitch = width // 2 + (0 if compact else 4)
    lanes = width // 8
    pending = {}
    for warp, lane, mi, nb, nj, half in product(
        range(8), range(32), range(2), range(width // 32), range(4), range(2)
    ):
        row = mi * 16 + (lane >> 2) + half * 8
        col = nb * 16 + nj * 4 + (lane & 3)
        index = (warp * 32 + row) * pitch + col
        if compact:
            index ^= (lane >> 2) << 2
        if index in pending or not 0 <= index < tile.smem // 4:
            raise ArithmeticError(f"bad BF16 word {tile} {index}")
        pending[index] = (warp, row, col)
    for warp, lane, j in product(range(8), range(32), range(lanes)):
        row, col = (32 // lanes) * j + lane // lanes, (lane % lanes) * 4
        src = col ^ ((row & 7) << 2) if compact else col
        addr = (warp * 32 + row) * pitch + src
        for i in range(4):
            if addr % 4 or pending.pop(addr + i, None) != (warp, row, col + i):
                raise ArithmeticError(f"bad uint4 read {tile} {addr}")
    if pending:
        raise ArithmeticError(f"unread BF16 output in {tile}")


def check_staging(tile):
    """Match cp.async producers and both K32 substeps of all ldmatrix consumers."""

    def swizzle(r, c):
        return (r >> 1) * 128 + (((r & 1) * 4 + c // 16) ^ ((r >> 1) & 7)) * 16

    stride = (tile.bm + tile.bn) * 64
    producers = {}
    for tid, chunk in product(range(256), range(stride // 4096)):
        r, c = tid >> 2, (tid & 3) * 16
        addr = chunk * 4096 + swizzle(r, c)
        if addr in producers or addr % 16 or not 0 <= addr < stride:
            raise ArithmeticError(f"invalid 16-byte copy {tile} {addr}")
        producers[addr] = (chunk * 64 + r, c)
    reads = set()
    for row_base, rows, is_b in ((0, tile.bm, False), (tile.bm, tile.bn, True)):
        for r, lane, sub in product(range(0, rows, 16), range(32), range(2)):
            dr = (lane & 7) + ((lane & 16) >> 1) if is_b else lane & 15
            c = (lane & 8) * 2 if is_b else lane & 16
            addr = row_base * 64 + (swizzle(r + dr, c) ^ (sub << 5))
            if producers.get(addr) != (row_base + r + dr, c + 32 * sub):
                raise ArithmeticError(f"bad K32 fragment {tile} {addr}")
            reads.add(addr)
    if reads != producers.keys() or stride * tile.stages != tile.smem:
        raise ArithmeticError(f"incomplete shared staging {tile}")
    for iters in (2, 3, 4, 5, 96, 256):
        slots = list(range(tile.stages - 1)) + [None]
        stage = 0
        for it in range(iters):
            future = it + tile.stages - 1
            if future < iters:
                slots[stage - 1] = future
            if slots[stage] != it:
                raise ArithmeticError(f"stale pipeline slot {tile} {it}")
            stage = (stage + 1) % tile.stages


def check_rank_layout():
    """Check vector and pair copies, including the odd last element and zero fill."""
    for name in (TAIL, LORA2):
        tile = KERNELS[name]
        if (128 + tile.bn) * 64 * 2 > tile.smem:
            raise ArithmeticError(f"LoRA exceeds {name} staging")
    for rank in range(1, 65):
        padded = (rank + 15) & ~15
        for width in (2, 8) if rank % 8 == 0 else (2,):
            check_rank_chunks(rank, padded, width)


def check_rank_chunks(rank, padded, width):
    # Each eight rows repeat the same XOR permutation.
    pending = {}
    for row, col in product(range(8), range(0, padded, width)):
        dst = row * 64 + (col ^ (row << 3))
        for i in range(width):
            pending[dst + i] = (row, col + i if col + i < rank else None)
    for row, k in product(range(8), range(0, padded, 8)):
        src = row * 64 + ((k // 8) ^ row) * 8
        for i in range(8):
            expected = (row, k + i if k + i < rank else None)
            if pending.pop(src + i, None) != expected:
                raise ArithmeticError(f"rank {rank}: invalid LoRA chunk {row} {k}")
    if pending:
        raise ArithmeticError(f"rank {rank}: stray shared words")


def cpu_check():
    layouts = {tile._replace(group=12) for tile in KERNELS.values()}
    for tile in layouts:
        check_staging(tile)
        check_output(tile)
    check_rank_layout()
    schedules = 0
    # Include odd M, exactly one tile, partial groups in both directions and
    # forced suffix boundaries that bisect a column or cross a snake turn.
    for shape in (
        *SHAPES,
        (97, 128, 128),
        (157, 384, 192),
        (1665, 384, 4096),
        (3105, 512, 128),
    ):
        for name in (LIVE, "jf_sm86_s12_g8", "jf_sm86_s12_g16", BM64):
            check_schedule(shape, name)
            schedules += 1
        for split in {1, 3, grid(shape) - 1, tail_tiles(shape)}:
            if 0 < split < grid(shape):
                check_schedule(shape, TAIL, split)
                schedules += 1
    krea = [grid(s, 64) for s in KREA[:2]]
    qwen = [tail_tiles(s) for s in QWEN]
    if krea != [432, 480] or qwen != [36, 4]:
        raise ArithmeticError(f"unexpected GA102 grids: {krea} {qwen}")
    return {
        "layouts": len(layouts),
        "schedules": schedules,
        "ranks": 64,
        "krea_bm64_ctas": krea,
        "qwen_tail_tiles": qwen,
    }


def check_ptx(ptx):
    """Verify the pointer/scalar ABI, stage depth and per-warp arithmetic."""
    for name, tile in KERNELS.items():
        sig = re.search(rf"\.entry {name}\(([^)]*)\)\s*\.maxntid 256, 1, 1", ptx)
        types = re.findall(r"\.param\s+\.(\w+)", sig[1]) if sig else []
        if types != ["u64"] * 6 + ["u32"] * 9 + ["u64", "u64", "u32"]:
            raise ValueError(f"{name}: invalid 18-parameter ABI or block size {types}")
        body = ptx[sig.end() : ptx.index("\n}", sig.end())]
        dots = tile.bm * tile.bn // 512
        has_bias = name in (LIVE_BIAS, LORA2, TAIL)
        expected = {
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32": dots,
            "cvt.rn.f32.s32": 4 * dots,
            "fma.rn.f32": 4 * dots,
            "mul.f32": dots // 8,
            "sub.rn.f32": 0,
            "add.f32": 2 * dots if has_bias else 0,
            "cp.async.cg.shared.global.L2::256B": tile.smem // 4096,
            "cp.async.commit_group": tile.stages,
            f"cp.async.wait_group {tile.stages - 2};": 2,
            "st.global.v4": dots // 4,
        }
        for op, value in expected.items():
            if body.count(op) != value:
                raise ValueError(f"{name}: expected {value} {op}, got {body.count(op)}")
        # nvcc can clone packs on the nullable bias branch and unroll live rank loops.
        packs = body.count("cvt.rn.bf16x2.f32")
        hmma = body.count("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32")
        if packs != dots and not (name in (TAIL, LORA2) and packs == 2 * dots):
            raise ValueError(f"{name}: bad BF16 pack count {packs}")
        if (hmma > 0) != ("lora" in name) or hmma % (dots // 2):
            raise ValueError(f"{name}: bad LoRA fragment count {hmma}")


def compile_cubin(directory):
    """Use one CUDA toolkit, preferring the same 12.8 installation as the SM86 audit."""
    nvcc = common.BIN / "nvcc"
    if not nvcc.is_file():
        path = shutil.which("nvcc")
        if not path:
            raise FileNotFoundError("need nvcc, ptxas and nvdisasm from one toolkit")
        nvcc = Path(path).resolve()
    cc = nvcc.parent / "x86_64-conda-linux-gnu-g++"

    def run(tool, *args):
        proc = subprocess.run(
            [nvcc.parent / tool, *args],
            cwd=directory,
            check=False,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode:
            raise RuntimeError(
                f"{tool} exited {proc.returncode}\n{proc.stdout}{proc.stderr}"
            )
        return proc.stdout + proc.stderr

    lines = ["#include <type_traits>", '#include "jetfire_sm86_tail_exp.cuh"']
    for name, tile in KERNELS.items():
        lines.append(
            f"static_assert(std::is_same_v<decltype({name}), decltype({LIVE})>);"
        )
        if name.startswith("jf_sm86_"):
            lines.append(
                f"static_assert({name}_bm == {tile.bm} && {name}_bn == {tile.bn} && "
                f"{name}_group_m == {tile.group} && {name}_smem_bytes == {tile.smem});"
            )
    (directory / "audit.cu").write_text("\n".join(lines) + "\n")
    run(
        "nvcc",
        *(["-ccbin", cc] if cc.exists() else []),
        "-std=c++17",
        "-arch=compute_80",
        "-O3",
        "-ptx",
        "-I",
        common.CSRC,
        "audit.cu",
        "-o",
        "audit.ptx",
    )
    check_ptx((directory / "audit.ptx").read_text())
    log = run(
        "ptxas",
        "-arch=sm_86",
        "-O3",
        "-v",
        "-e",
        ",".join(KERNELS),
        "audit.ptx",
        "-o",
        "audit.cubin",
    )
    return log, run("nvdisasm", "-c", "audit.cubin")


def resources(name, block):
    frame = re.search(
        r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
        block,
    )
    usage = re.search(r"Used (\d+) registers(.*)", block)
    if not frame or not usage:
        raise ValueError(f"incomplete ptxas report: {name}")
    regs = int(usage[1])
    stack, stores, loads = map(int, frame.groups())
    static = sum(map(int, re.findall(r"(\d+) bytes smem\b", usage[2])))
    smem = KERNELS[name].smem + static
    # 8 warps/CTA, 256-register allocation units per warp, 1 KiB driver reserve per CTA.
    ctas = min(48 // 8, 65536 // (8 * ((regs + 7) // 8) * 256), 102400 // (smem + 1024))
    if static or ctas < (3 if name == BM64 + "_2stage" else 2):
        raise ValueError(
            f"{name}: unexpected static SMEM {static} or occupancy bound {ctas}"
        )
    return {
        "regs": regs,
        "smem_bytes": smem,
        "stack_bytes": stack,
        "spill_store_bytes": stores,
        "spill_load_bytes": loads,
        "ctas_per_sm": ctas,
    }


def parse(log, sass):
    def sections(pattern, data):
        parts = re.split(pattern, data, flags=re.MULTILINE)
        result = dict(zip(parts[1::2], parts[2::2]))
        if result.keys() != KERNELS.keys() or len(parts) != 2 * len(KERNELS) + 1:
            raise ValueError(
                f"missing, unexpected or duplicate symbols: {result.keys() ^ KERNELS.keys()}"
            )
        return result

    reports = sections(r"Compiling entry function '([^']+)'", log)
    kernels = sections(r"^\.text\.(\w+):", sass)
    rows = {}
    for name, tile in KERNELS.items():
        code = kernels[name]
        full, loop = common.count(code), common.count(common.k64_loop(code))
        dots = tile.bm * tile.bn // 512
        mix = {
            "IMMA.16832": dots,
            "I2FP": dots * 4,
            "FFMA": dots * 4,
            "seed": 0,
            "biased_imma": 0,
        }
        for counts, expected in (
            (loop, dict(mix, LDGSTS=(tile.bm + tile.bn) // 64, HMMA=0, FADD=0, I2F=0)),
            (full, dict(mix, LDGSTS=tile.smem // 4096)),
        ):
            if any(counts[key] != n for key, n in expected.items()):
                raise ValueError(f"{name}: got {counts}, expected {expected}")
        full["bf16_pack"] = code.count("F2FP.BF16.PACK_AB")
        if full["bf16_pack"] != dots and not (
            name in (TAIL, LORA2) and full["bf16_pack"] == 2 * dots
        ):
            raise ValueError(f"{name}: bad BF16 output {full}")
        if bool(full["HMMA"]) != ("lora" in name) or full["HMMA"] % (dots // 2):
            raise ValueError(f"{name}: invalid HMMA mix {full}")
        rows[name] = {**resources(name, reports[name]), "full": full, "k64": loop}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--cpu-only", action="store_true", help="skip toolkit and binary checks"
    )
    args = parser.parse_args()
    cpu = cpu_check()
    rows = {}
    if not args.cpu_only:
        with tempfile.TemporaryDirectory(prefix="jf-sm86-tail-") as tmp:
            rows = parse(*compile_cubin(Path(tmp)))
    if args.json:
        print(
            json.dumps(
                {"cpu": cpu, "arch": "sm_86", "opt": 3, "kernels": rows}, indent=2
            )
        )
        return
    print(f"CPU {cpu}")
    if rows:
        print("sm_86 -O3 | 18 args | 256 threads | static SASS | CTA/SM upper bound")
        print(
            "kernel                       regs smemKiB stack spillS/L CTA/SM LDGSTS IMMA HMMA K64 LDL/STL"
        )
    for name, row in rows.items():
        full, loop = row["full"], row["k64"]
        spill = f"{row['spill_store_bytes']}/{row['spill_load_bytes']}"
        print(
            f"{name:28} {row['regs']:4} {row['smem_bytes'] // 1024:7} {row['stack_bytes']:5} "
            f"{spill:>8} {row['ctas_per_sm']:6} {full['LDGSTS']:6} {full['IMMA.16832']:4} "
            f"{full['HMMA']:4} {loop['LDL']:7}/{loop['STL']}"
        )


if __name__ == "__main__":
    main()
