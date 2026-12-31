"""Compile and audit the Jetfire SM75 GEMMs without loading a CUDA driver.

The full SM75 translation unit must match the eight standalone GEMMs and
twelve U3 entries, including resources and every encoded instruction word.
Wave counts assume a complete grid of each tile shape. A split tail launch
covers only the suffix assigned to it by the host. SASS counts are static.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


def cuda_bin() -> Path:
    """Keep the compiler, assembler and disassembler on the same toolkit."""
    for key in ("CUDA_HOME", "CUDA_PATH"):
        if root := os.environ.get(key):
            nvcc = Path(root).expanduser() / "bin" / "nvcc"
            if nvcc.is_file() and os.access(nvcc, os.X_OK):
                return nvcc.parent.resolve()
    if nvcc_path := shutil.which("nvcc"):
        return Path(nvcc_path).resolve().parent
    return Path("/opt/conda-envs/cuda128/bin")


BIN = cuda_bin()
CUDA_INCLUDE = BIN.parent / "targets/x86_64-linux/include"
if not (CUDA_INCLUDE / "cuda.h").is_file():
    CUDA_INCLUDE = BIN.parent / "include"
HOST = BIN / "x86_64-conda-linux-gnu-g++"
CCBIN = ("-ccbin", HOST) if HOST.is_file() else ()
CSRC = Path(__file__).resolve().parents[2] / "library/quantization/csrc"
SHAPES = ((4608, 16384), (4608, 3072))
# Turing nvdisasm uses I2F, including I2F.RP for some address arithmetic.
# Count it separately so an absent I2FP is visible in the disassembly audit.
OPS = (
    "IMMA.8816",
    "HMMA.1688",
    "LDG.E.128",
    "STS.128",
    "STG.E.64",
    "STG.E.128",
    "LDSM",
    "I2FP",
    "I2F",
    "FADD",
    "FFMA",
    "MOV",
    "BAR.SYNC",
    "LDL",
    "STL",
    "BRA",
)
K32_OPS = (
    "IMMA.8816",
    "I2F",
    "I2FP",
    "FADD",
    "FFMA",
    "MOV",
    "IMAD.MOV",
    "BAR.SYNC",
    "LDG.E.128",
    "LDG.E.128.CONSTANT",
    "LDG.E.128.CONSTANT.SYS",
    "MEMBAR",
)
INSTRUCTION = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+(?:@!?\w+\s+)?([\w.]+)")


@dataclass(frozen=True)
class Launch:
    bn: int = 128
    bk: int = 64
    threads: int = 256
    stages: int = 2
    bias_eighths: int = 0
    coalesced: bool = False
    lora: bool = False
    k32_steps: int = 1

    @property
    def dynamic_smem(self) -> int:
        # U4 uses half of the last vector round for B. All eight warps
        # need their entire 2 KiB slab when writing the result.
        stage = (128 + self.bn) * self.bk
        chunk = 16 * self.threads
        return self.stages * ((stage + chunk - 1) // chunk) * chunk


# FnId 8..15, in host dispatch order. One K128 batch holds four K32 stages.
PRODUCTION = {
    f"jf_sm75_{scales}_{output}": Launch(
        bk=32, stages=4, bias_eighths=8, coalesced=output == "fp16", k32_steps=4
    )
    for output in ("fp16", "fp32")
    for scales in ("e8_e8", "fp_e8", "e8_fp", "fp_fp")
}
# Separate jf_sm75_lora::names table. Keep FnId 8..15 as the standalone GEMM controls.
LORA_U3 = tuple(
    f"jf_sm75_lora_u3_{left}_e8_{output}_r{rank}"
    for rank in (16, 32, 64)
    for output in ("fp16", "fp32")
    for left in ("e8", "fp")
)
U3_LAUNCHES = {
    name: Launch(bk=32, stages=4, bias_eighths=4, coalesced="_fp16_" in name, lora=True, k32_steps=4)
    for name in LORA_U3
}
PRODUCTION_LAUNCHES = {**PRODUCTION, **U3_LAUNCHES}
BM64 = ("jf_sm75_bm64_n128_fp16", "jf_sm75_bm64_n128_fp32")
PRODUCTION_ENTRIES = frozenset(
    {
        *PRODUCTION,
        *LORA_U3,
        *BM64,
        "jf_tr_64x64_u8",
        "jf_tr_64x64_f32",
        "jf_lora_up_add_fp16",
        *(
            f"jf_q_{dtype}_{suffix}"
            for dtype in ("bf16", "fp16", "fp32")
            for suffix in ("e8", "e8_sr", "fp", "sr", "k128")
        ),
    }
)
BASELINES = {
    "jf_sm75_e8_bf16": Launch(),
    "jf_sm75_fp_bf16": Launch(),
    "jf_sm75_e8_fp16": Launch(),
    "jf_sm75_e8_fp16_lora": Launch(lora=True),
    "jf_sm75_e8_bf16_tail": Launch(bn=64),
    "jf_sm75_e8_fp16_tail": Launch(bn=64),
    **PRODUCTION_LAUNCHES,
}
WAVE4 = {
    "jf_sm75_candidate_e": Launch(bk=32),
    "jf_sm75_candidate_f": Launch(bk=32, stages=3),
    "jf_sm75_candidate_g": Launch(bk=32, coalesced=True),
    "jf_sm75_candidate_h": Launch(bk=32, coalesced=True),
    "jf_sm75_candidate_i": Launch(bk=32, coalesced=True, lora=True),
    "jf_sm75_candidate_j": Launch(bk=32, bias_eighths=4),
    "jf_sm75_candidate_k": Launch(bk=32, bias_eighths=8),
    "jf_sm75_candidate_m": Launch(bk=32, bias_eighths=4, coalesced=True),
    "jf_sm75_candidate_n": Launch(bk=32, bias_eighths=8, coalesced=True, lora=True),
    "jf_sm75_candidate_o": Launch(bk=32, stages=3, bias_eighths=8),
}
WAVE5 = {
    "jf_sm75_candidate_p375": Launch(bk=32, bias_eighths=3, coalesced=True),
    "jf_sm75_candidate_p625": Launch(bk=32, bias_eighths=5, coalesced=True),
    "jf_sm75_candidate_p750": Launch(bk=32, bias_eighths=6, coalesced=True),
    "jf_sm75_candidate_q": Launch(bk=32, bias_eighths=4, coalesced=True, lora=True),
    "jf_sm75_candidate_r": WAVE4["jf_sm75_candidate_m"],
    "jf_sm75_candidate_s": WAVE4["jf_sm75_candidate_m"],
    "jf_sm75_candidate_t": WAVE4["jf_sm75_candidate_m"],
}
WAVE6 = {
    "jf_sm75_candidate_u1": Launch(bk=32, bias_eighths=4, coalesced=True, k32_steps=2),
    "jf_sm75_candidate_u2": WAVE5["jf_sm75_candidate_p750"],
    "jf_sm75_candidate_u3": WAVE5["jf_sm75_candidate_q"],
    "jf_sm75_candidate_u4": Launch(bn=64, bk=32, bias_eighths=4, coalesced=True),
}
K32_LAUNCHES = {**PRODUCTION_LAUNCHES, **WAVE4, **WAVE5, **WAVE6}
HOISTED = {*PRODUCTION_LAUNCHES, "jf_sm75_candidate_t", *WAVE6}
LAUNCHES = {
    **BASELINES,
    "jf_sm75_candidate_a": Launch(),
    # B can exceed 128 regs/thread at 128 threads. C's 3-CTA target
    # requires <= 80 regs/thread. Neither tuning target gates the baselines.
    "jf_sm75_candidate_b": Launch(bn=64, threads=128),
    "jf_sm75_candidate_c": Launch(bk=32),
    "jf_sm75_candidate_d": Launch(),
    **WAVE4,
    **WAVE5,
    **WAVE6,
}


def run_tool(directory: Path, tool: str, *args: str | Path) -> str:
    result = subprocess.run(
        [BIN / tool, *args], cwd=directory, capture_output=True, text=True, check=False
    )
    if result.returncode:
        raise RuntimeError(
            f"{tool} exited {result.returncode}\n{result.stdout}{result.stderr}"
        )
    if tool == "nvcc" and result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    return result.stdout + result.stderr


def _lora_audit():
    # The standalone LoRA audit also uses this module's compiler and SASS parser.
    if __package__:
        from . import audit_sm75_lora
    else:
        import audit_sm75_lora
    return audit_sm75_lora


def compile_cubin(directory: Path) -> tuple[str, str]:
    # Dynamic allocation is absent from ptxas -v. Check the launch contract
    # against the actual specialization in the same translation unit.
    lines = ['#include "jetfire_sm75_gemm.cuh"', '#include "jetfire_sm75_lora.cuh"']
    for name, launch in LAUNCHES.items():
        lines.append(f"static_assert({name}_smem_bytes == {launch.dynamic_smem});")
        lines.append(f"static_assert({name}_threads == {launch.threads});")
    (directory / "audit.cu").write_text("\n".join(lines) + "\n")
    result = compile_unit(directory, "audit.cu", "audit")
    _lora_audit().check_ptx((directory / "audit.ptx").read_text(), expected=LAUNCHES)
    return result


def compile_unit(directory: Path, source: str | Path, stem: str) -> tuple[str, str]:
    ptx, cubin = f"{stem}.ptx", f"{stem}.cubin"
    run_tool(
        directory,
        "nvcc",
        *CCBIN,
        "-std=c++17",
        "-O3",
        "-arch=compute_75",
        "-code=compute_75",
        "-ptx",
        "-I",
        CSRC,
        source,
        "-o",
        ptx,
    )
    log = run_tool(directory, "ptxas", "-arch=sm_75", "-O3", "-v", ptx, "-o", cubin)
    (directory / ("ptxas.log" if stem == "audit" else f"{stem}.log")).write_text(log)
    sass = run_tool(directory, "nvdisasm", "-c", "-hex", cubin)
    (directory / f"{stem}.sass").write_text(sass)
    return log, sass


def parse_ptxas(log: str, expected=frozenset(LAUNCHES)) -> dict:
    entries = re.split(r"Compiling entry function '([^']+)'", log)
    result = {}
    for name, block in zip(entries[1::2], entries[2::2]):
        frame = re.search(
            r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
            block,
        )
        usage = re.search(r"Used (\d+) registers([^\n]*)", block)
        if not frame or not usage or name in result:
            raise ValueError(
                f"Missing or duplicate ptxas statistics for {name}\n{block}"
            )
        stack, stores, loads = map(int, frame.groups())
        memory = usage[2]
        result[name] = {
            "regs": int(usage[1]),
            "static_smem": sum(map(int, re.findall(r"(\d+) bytes smem\b", memory))),
            "stack_frame": stack,
            "spill_stores": stores,
            "spill_loads": loads,
            "cmem": sum(map(int, re.findall(r"(\d+) bytes cmem\[\d+\]", memory))),
        }
    if result.keys() != expected:
        raise ValueError(
            f"Unexpected or missing entries: {sorted(result.keys() ^ expected)}"
        )
    return result


def count_ops(opcodes: list[str], ops: tuple[str, ...]) -> dict[str, int]:
    instructions = Counter(opcodes)
    return {
        op: sum(
            n
            for inst, n in instructions.items()
            if inst == op or inst.startswith(op + ".")
        )
        for op in ops
    }


def check_burst_steps(name: str, body: str) -> None:
    # Only the four Kp tail guards may skip work. A conditional FFMA on
    # a zero dot would silently suppress NaN propagation from either scale.
    if re.search(r"@!?\w+\s+(?:FFMA|IMMA)\b|\b(?:BRX|JMP|EXIT|RET)\b", body):
        raise ValueError(f"{name} conditional accumulation can suppress NaNs")
    guards = list(re.finditer(r"@(P\d+) BRA `?\(([\w.$]+)\)", body))
    if len(guards) != 4 or body.count("BRA") != 4:
        raise ValueError(f"{name} expected four guarded K32 steps")
    # Kp is parameter 11 at byte 0x1a4. Each branch must skip exactly one
    # complete step, including the one SA and two SB scale loads.
    lora = name.startswith("jf_sm75_lora_")
    if lora:
        left, right = name.split("_")[4:6]
        # All four Kp predicates are computed before the first branch.
        # Reusing one predicate would execute an inactive stage on short tails.
        predicates = re.findall(
            r"ISETP\.GE\.AND (P\d+), PT, R\d+(?:\.reuse)?, c\[0x0\]\[0x1a4\], PT",
            body[:guards[0].start()],
        )
        if len(set(predicates)) != 4 or predicates != [guard[1] for guard in guards]:
            raise ValueError(f"{name} unexpected K32 guard order")
    else:
        left, right, _ = name.removeprefix("jf_sm75_").split("_")
    e8 = int(left == "e8") + 2 * int(right == "e8")
    end = 0
    for guard in guards:
        if guard.start() < end or not re.search(
            rf"ISETP\.GE\.AND {guard[1]}, PT, R\d+(?:\.reuse)?, c\[0x0\]\[0x1a4\], PT", body[:guard.start()]
        ):
            raise ValueError(f"{name} unexpected K32 guard")
        end = body.find("\n" + guard[2] + ":", guard.end())
        step = body[guard.end():end]
        ops = Counter(op for _, op in INSTRUCTION.findall(step))
        if (
            end < 0 or step.count("IMMA.8816") != 64 or ops["FFMA"] != 64
            or ops["FADD"] != 64 or not re.search(r"\b0x4b400000\b", step, re.IGNORECASE)
            or ops["LDSM.16.M88.4"] != 6 or ops["LDG.E.U8.SYS"] != e8
            or ops["LDG.E.SYS"] != 3 - e8 or step.count(", 0xff,") != e8
        ):
            raise ValueError(f"{name} incomplete K32 step or wrong scale loads")
        if lora:
            # Burst seeds four (U3) or six (U2) fragments. The other
            # fragments add the same magic integer after the signed dot.
            adds = len(re.findall(r"\bIADD3\b[^;]*, 0x4b400000,", step))
            if (adds != (16 if "_u2_" in name else 32)
                    or len(re.findall(r"ISETP\.NE\.AND [^;]*, 0xff, PT", step)) != e8
                    or len(re.findall(r"\bSEL R\d+, RZ, 0x400000, P\d+", step)) != e8):
                raise ValueError(f"{name} wrong burst conversion or E8M0 NaN sentinel")


def k32_loop(name: str, section: str) -> dict[str, int]:
    # Use the back edge enclosing the first IMMA to exclude address I2F.RP,
    # the LoRA rank loop and the epilogue from the K32 counts.
    first = section.find("IMMA.8816")
    for branch in re.finditer(r"\bBRA(?:\.\w+)*\s+`?\(([\w.$]+)\)", section):
        start = section.find("\n" + branch[1] + ":")
        if 0 <= start < first < branch.start():
            body = section[start : branch.start()]
            break
    else:
        raise ValueError(f"Cannot locate K32 loop in {name}")
    instructions = [(int(pc, 16), op) for pc, op in INSTRUCTION.findall(body)]
    opcodes = [op for _, op in instructions]
    if name in PRODUCTION or name.startswith("jf_sm75_lora_"):
        check_burst_steps(name, body)
    counts = count_ops(opcodes, K32_OPS)
    # Only A/B prefetches, excluding prologue LDGs and the U8 scale loads.
    loads = [pc for pc, op in instructions if op.startswith("LDG.E.128")]
    imma = [pc for pc, op in instructions if op.startswith("IMMA.8816")]
    if not loads or not imma:
        raise ValueError(f"Missing K32 LDG.E.128 or IMMA.8816 in {name}")
    counts.update(
        first_ldg_pc=loads[0],
        last_ldg_pc=loads[-1],
        first_imma_pc=imma[0],
        imma_before_ldg=sum(pc < loads[0] for pc in imma),
    )
    # W17 also uses the constant in IADD3 after IMMA. Those additions
    # are checked per step above, separately from MOV/IMAD.MOV.U32 seeds.
    seed = r"\b0x4b400000\b"
    if name.startswith("jf_sm75_lora_"):
        seed = r"\bMOV(?:\.U32)?\s+[^;]*" + seed
    counts["magic_loads"] = len(re.findall(seed, body, re.IGNORECASE))
    lead = 0
    for opcode in opcodes:
        op = opcode.partition(".")[0]
        if op == "IMMA":
            lead += 1
        elif lead and op in ("I2F", "I2FP", "FADD", "FFMA"):
            break
    counts["imma_before_conversion"] = lead
    return counts


def instruction_encoding(name: str, section: str, size: int) -> dict:
    # nvdisasm assigns different local label numbers in the two cubins.
    # Hash both 64-bit words per SM75 instruction, including scheduling bits.
    words = re.findall(r"/\*\s+0x([0-9a-fA-F]{16})\s+\*/", section)
    if len(words) != 2 * size:
        raise ValueError(f"{name} incomplete nvdisasm -hex output")
    return {
        "instructions": size,
        "encoding_sha256": hashlib.sha256(bytes.fromhex("".join(words))).hexdigest(),
    }


def production_sass(name: str, section: str, size: int) -> dict:
    # Include the grid division and epilogue in the conversion/fence check.
    if bad := re.search(r"\b(?:I2FP?|LDGSTS|LDGDEPBAR|CPASYNC|MEMBAR|STSM|BF16|TF32)\b", section):
        raise ValueError(f"{name} forbidden SASS {bad[0]}")
    if PRODUCTION[name].coalesced and section.count("STG.E.SYS") != 32:
        raise ValueError(f"{name} missing FP16 pair-aligned fallback")

    # The fifth pointer is the nullable bias (SM75 parameter base 0x160).
    # Require a forward null branch over all its loads and additions.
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
        raise ValueError(f"{name} missing bias == nullptr fast path")
    body = Counter(op for _, op in INSTRUCTION.findall(post[guard.end() : end]))
    load = "LDG.E.U16.SYS" if PRODUCTION[name].coalesced else "LDG.E.SYS"
    if body[load] != 16 or body["FADD"] != 64 or post.count("LDG.") != 16:
        raise ValueError(f"{name} expected 16 {load} and 64 FADD behind bias guard")
    return {
        **instruction_encoding(name, section, size),
        "bias_ldg": body[load],
        "bias_fadd": body["FADD"],
    }


def parse_sass(sass: str, expected=frozenset(LAUNCHES)) -> dict:
    sections = re.split(r"(?m)^\s*\.section\s+\.text\.([^,\s]+)", sass)
    counts = {}
    for name, section in zip(sections[1::2], sections[2::2]):
        opcodes = [op for _, op in INSTRUCTION.findall(section)]
        if not opcodes or name in counts:
            raise ValueError(f"Empty or duplicate SASS section for {name}")
        counts[name] = count_ops(opcodes, OPS)
        if name in HOISTED:
            counts[name]["STRONG.CTA"] = sum(".STRONG.CTA" in op for op in opcodes)
        if name in U3_LAUNCHES:
            counts[name].update(_lora_audit().check_sass(name, section))
            counts[name].update(instruction_encoding(name, section, len(opcodes)))
        elif name in K32_LAUNCHES:
            loop = k32_loop(name, section)
            counts[name]["k32"] = loop
        if name in K32_LAUNCHES:
            counts[name]["imma_before_conversion"] = counts[name]["k32"]["imma_before_conversion"]
        if name in PRODUCTION:
            counts[name].update(production_sass(name, section, len(opcodes)))
    if counts.keys() != expected:
        raise ValueError(
            f"Unexpected or missing SASS sections: {sorted(expected ^ counts.keys())}"
        )
    return counts


def occupancy(regs: int, smem: int, launch: Launch, sm_count: int) -> dict:
    # cuda_occupancy.h allocates whole 256-register units per warp in
    # each of the four SM75 sub-partitions. Our CTAs have 4 or 8 warps.
    regs_per_warp = ((regs * 32 + 255) // 256) * 256
    warps_per_cta = launch.threads // 32
    reg_warps = 4 * ((65536 // 4) // regs_per_warp)
    ctas = min(reg_warps // warps_per_cta, 65536 // smem, 1024 // launch.threads)
    capacity = ctas * sm_count
    waves = {}
    for m, n in SHAPES:
        tiles = ((m + 127) // 128) * ((n + launch.bn - 1) // launch.bn)
        waves[f"{m}x{n}"] = {
            "ctas": tiles,
            "waves": (tiles + capacity - 1) // capacity if capacity else None,
            "fractional_waves": tiles / capacity if capacity else None,
        }
    return {
        "regs_per_warp": regs_per_warp,
        "aligned_regs": regs_per_warp // 32,
        "cta_per_sm": ctas,
        "warps_per_sm": ctas * warps_per_cta,
        "waves": waves,
    }


def check_loop(name: str, launch: Launch, sass: dict) -> list[str]:
    failures = []
    loop = sass["k32"]
    # Production retires/publishes a whole batch at two barriers. U1
    # unrolls two K32s, U4 gives each warp half as many output columns.
    steps = launch.k32_steps
    outputs = launch.bn // 2 * steps
    # U3 also converts the unseeded fragments by integer add + FADD.
    biased = outputs if name in U3_LAUNCHES else outputs * launch.bias_eighths // 8
    expected = {
        "IMMA.8816": outputs,
        "LDG.E.128": 2 * steps,
        "I2F": outputs - biased,
        "I2FP": 0,
        "FADD": biased,
        "FFMA": outputs,
        "BAR.SYNC": 2 if name in PRODUCTION_LAUNCHES else steps,
    }
    if name in PRODUCTION and (sass["STS.128"] != 8 or sass["BAR.SYNC"] != 2 + int(launch.coalesced)):
        failures.append(f"{name} unexpected stage stores or epilogue barrier")
    if name in HOISTED:
        expected["LDG.E.128.CONSTANT.SYS"] = 2 * steps
        expected["MEMBAR"] = 0
        if sass["STRONG.CTA"]:
            failures.append(f"{name} unexpected STRONG.CTA")
        if loop["last_ldg_pc"] >= loop["first_imma_pc"]:
            failures.append(f"{name} must issue all prefetches before the first IMMA")
    for op, count in expected.items():
        if loop[op] != count:
            failures.append(
                f"{name} K{32 * steps} {op} count {loop[op]}, expected {count}"
            )
    if loop["magic_loads"] > 2 * steps:
        failures.append(f"{name} reloads the IMMA seed more than twice per K32")
    return failures


def audit(log: str, sass: str, sm_count: int, *, production: bool = False) -> dict:
    launches = PRODUCTION_LAUNCHES if production else LAUNCHES
    expected = PRODUCTION_ENTRIES if production else frozenset(launches)
    resources = parse_ptxas(log, expected)
    counts = parse_sass(sass, expected)
    failures = [
        f"{name} spills registers"
        for name, stats in resources.items()
        if stats["spill_stores"] or stats["spill_loads"]
    ]
    if production:
        failures.extend(f"{name} uses stack" for name, stats in resources.items() if stats["stack_frame"])
        if "STRONG.CTA" in sass:
            failures.append("SM75 production SASS contains STRONG.CTA")
        for name in BM64:
            if resources[name]["regs"] > 128 or resources[name]["static_smem"]:
                failures.append(f"{name} exceeds the four-CTA/SM resource budget")
    for name, launch in launches.items():
        stats = resources[name]
        if stats["regs"] <= 0:
            raise ValueError(f"{name} invalid register count")
        smem = stats["static_smem"] + launch.dynamic_smem
        stats.update(
            baseline=name in BASELINES,
            threads=launch.threads,
            dynamic_smem=launch.dynamic_smem,
            smem=smem,
            sass=counts[name],
            **occupancy(stats["regs"], smem, launch, sm_count),
        )
        if (name in BASELINES or name in K32_LAUNCHES) and (
            smem > 32768 or stats["regs"] > 128
        ):
            failures.append(f"{name} exceeds 32 KiB SMEM or 128 registers/thread")
        if name in K32_LAUNCHES:
            failures.extend(check_loop(name, launch, counts[name]))
            if stats["cta_per_sm"] < 2:
                failures.append(f"{name} cannot fit two CTAs/SM")
            if stats["stack_frame"] or counts[name]["LDL"] or counts[name]["STL"]:
                failures.append(f"{name} uses local memory")
            if launch.coalesced and not counts[name]["STG.E.128"]:
                failures.append(f"{name} missing vectorized output stores")
            if name in WAVE5 or name in HOISTED:
                expected_smem = 32768 if name in PRODUCTION_LAUNCHES else 16384
                if smem != expected_smem or stats["cta_per_sm"] != 2:
                    failures.append(f"{name} expected {expected_smem} B SMEM and two CTAs/SM")
                if launch.coalesced and counts[name]["STG.E.128"] != launch.bn // 16:
                    failures.append(f"{name} unexpected FP16 vector store count")
                if not launch.coalesced and (
                    counts[name]["STG.E.64"] != 32 or counts[name]["STG.E.128"]
                ):
                    failures.append(f"{name} expected 32 float2 stores")
                if counts[name]["HMMA.1688"] != (32 if launch.lora else 0):
                    failures.append(f"{name} unexpected FP16 LoRA instruction count")
        if not counts[name]["IMMA.8816"] or (
            launch.lora and not counts[name]["HMMA.1688"]
        ):
            failures.append(f"{name} missing required tensor core instructions")
    kernels = {name: resources[name] for name in launches}
    return {"sm_count": sm_count, "kernels": kernels, "failures": failures}


def compare_production(directory: Path, report: dict) -> None:
    log, sass = compile_unit(directory, CSRC / "jetfire_cuda_kernels.cu", "production")
    ptx = (directory / "production.ptx").read_text()
    entries = re.findall(r"\.entry\s+(\w+)\s*\(([^)]*)\)", ptx)
    symbols = run_tool(directory, "cuobjdump", "--dump-elf-symbols", "production.cubin")
    elf = re.findall(r"STO_ENTRY\s+(\S+)", symbols)
    expected = sorted(PRODUCTION_ENTRIES)
    if sorted(name for name, _ in entries) != expected or sorted(elf) != expected:
        raise ValueError(
            f"SM75 production PTX/ELF entry list differs from the {len(expected)}-symbol ABI"
        )
    widths = ["64"] * 6 + ["32"] * 9 + ["64", "64", "32"]
    for name, params in entries:
        if (
            (name in PRODUCTION or name in LORA_U3 or name in BM64)
            and re.findall(r"\.param\s+\.[ubs](\d+)", params) != widths
        ):
            raise ValueError(f"{name} does not match the 18-argument ABI")
    for op in ("cp.async", "L2::256B", "m16n8k32", "cvt.rn.bf16", "m16n8k16"):
        if op in ptx:
            raise ValueError(f"SM75 production PTX contains forbidden {op}")

    _lora_audit().check_ptx(ptx, expected=PRODUCTION_ENTRIES)
    full = audit(log, sass, report["sm_count"], production=True)
    report["failures"].extend(full["failures"])
    matched = []
    for name, actual in full["kernels"].items():
        standalone = report["kernels"][name]
        if actual == standalone:
            matched.append(name)
            continue
        for path in metric_differences(standalone, actual, name):
            report["failures"].append(f"standalone vs production: {path}")
    report["production"] = {"symbols": len(elf), "matched": matched}


def metric_differences(left: dict, right: dict, prefix: str):
    for key in sorted(left.keys() | right.keys()):
        path = f"{prefix}.{key}"
        if key not in left or key not in right:
            yield f"{path} missing in {'standalone' if key not in left else 'production'}"
        elif isinstance(left[key], dict) and isinstance(right[key], dict):
            yield from metric_differences(left[key], right[key], path)
        elif left[key] != right[key]:
            yield f"{path}: {left[key]!r} != {right[key]!r}"


def print_summary(report: dict) -> None:
    shapes = " / ".join(f"{m}x{n}" for m, n in SHAPES)
    print(f"SM75, {report['sm_count']} SMs. Full-grid waves for {shapes}.")
    print(
        "SMEM = static + launch bytes. Static SASS in order " + " / ".join(OPS) + ".\n"
    )
    print(
        "| Kernel | T | Reg | SMEM B | Stack B | Spill S/L B | CMEM B | CTA/SM | Warps/SM | Waves | SASS |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for name, row in report["kernels"].items():
        waves = "/".join(str(shape["waves"]) for shape in row["waves"].values())
        mix = "/".join(str(row["sass"][op]) for op in OPS)
        print(
            f"| {name} | {row['threads']} | {row['regs']} | {row['smem']} | {row['stack_frame']} "
            f"| {row['spill_stores']}/{row['spill_loads']} | {row['cmem']} | {row['cta_per_sm']} "
            f"| {row['warps_per_sm']} | {waves} | {mix} |"
        )
    print(
        "\nGEMM loop only (FnId 8..15 and U3 = 4 x K32, U1 = 2 x K32, U4 = half width). "
        "Seed loads include MOV and IMAD.MOV. "
        "Lead counts IMMA before conversion. LDG PCs refer to LDG.E.128 only."
    )
    print(
        "| Arm | "
        + " | ".join(K32_OPS)
        + " | Seed loads | Lead | Last LDG PC | First IMMA PC | IMMA before LDG |"
    )
    print("|---|" + "---:|" * (len(K32_OPS) + 5))
    for name in K32_LAUNCHES:
        loop = report["kernels"][name]["sass"]["k32"]
        arm = name.removeprefix("jf_sm75_candidate_").upper()
        mix = " | ".join(str(loop[op]) for op in K32_OPS)
        print(
            f"| {arm} | {mix} | {loop['magic_loads']} | {loop['imma_before_conversion']} "
            f"| {loop['last_ldg_pc']:#06x} | {loop['first_imma_pc']:#06x} | {loop['imma_before_ldg']} |"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-json", type=Path, help="write detailed per-kernel metrics"
    )
    parser.add_argument(
        "--keep-tmp",
        action="store_true",
        help="retain wrapper, PTX, CUBIN, log and SASS",
    )
    parser.add_argument(
        "--sm-count", type=int, default=56, help="SMs for wave estimates (default 56)"
    )
    args = parser.parse_args()
    if args.sm_count < 1:
        parser.error("--sm-count must be positive")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        with tempfile.TemporaryDirectory(
            prefix="jf-sm75-", dir="/tmp", delete=not args.keep_tmp
        ) as tmp:
            if args.keep_tmp:
                print(f"Retained audit directory: {tmp}", file=sys.stderr)
            log, sass = compile_cubin(Path(tmp))
            report = audit(log, sass, args.sm_count)
            compare_production(Path(tmp), report)
        print_summary(report)
        prod = report["production"]
        instructions = sum(
            report["kernels"][name]["sass"]["instructions"] for name in prod["matched"]
        )
        print(
            f"Production PTX/ELF: {prod['symbols']} entries. "
            f"FnId 8..15 and U3 resource, SASS and encoding matches: "
            f"{len(prod['matched'])}/{len(PRODUCTION_LAUNCHES)} ({instructions} instructions)."
        )
        if args.out_json:
            args.out_json.write_text(json.dumps(report, indent=2) + "\n")
        for failure in report["failures"]:
            print(failure, file=sys.stderr)
        return int(bool(report["failures"]))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"SM75 audit failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
