"""Compile and audit the Jetfire SM75 prototype without loading a CUDA driver.

Wave counts assume a complete grid of each tile shape. A split tail launch
covers only the suffix assigned to it by the host. SASS counts are static.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

BIN = Path("/opt/conda-envs/cuda128/bin")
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

    @property
    def dynamic_smem(self) -> int:
        return self.stages * (128 + self.bn) * self.bk


BASELINES = {
    "jf_sm75_e8_bf16": Launch(),
    "jf_sm75_fp_bf16": Launch(),
    "jf_sm75_e8_fp16": Launch(),
    "jf_sm75_e8_fp16_lora": Launch(lora=True),
    "jf_sm75_e8_bf16_tail": Launch(bn=64),
    "jf_sm75_e8_fp16_tail": Launch(bn=64),
    # Wave 2 FnId 8..15, in dispatch order.
    **{
        f"jf_sm75_{scales}_{output}": Launch()
        for output in ("fp16", "fp32")
        for scales in ("e8_e8", "fp_e8", "e8_fp", "fp_fp")
    },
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
K32_LAUNCHES = {**WAVE4, **WAVE5}
LAUNCHES = {
    **BASELINES,
    "jf_sm75_candidate_a": Launch(),
    # B can exceed 128 regs/thread at 128 threads. C's 3-CTA target
    # requires <= 80 regs/thread. Neither tuning target gates the baselines.
    "jf_sm75_candidate_b": Launch(bn=64, threads=128),
    "jf_sm75_candidate_c": Launch(bk=32),
    "jf_sm75_candidate_d": Launch(),
    **K32_LAUNCHES,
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


def compile_cubin(directory: Path) -> tuple[str, str]:
    # Dynamic allocation is absent from ptxas -v. Check the launch contract
    # against the actual specialization in the same translation unit.
    lines = ['#include "jetfire_sm75_gemm.cuh"']
    for name, launch in LAUNCHES.items():
        lines.append(f"static_assert({name}_smem_bytes == {launch.dynamic_smem});")
        lines.append(f"static_assert({name}_threads == {launch.threads});")
    (directory / "audit.cu").write_text("\n".join(lines) + "\n")
    host = BIN / "x86_64-conda-linux-gnu-g++"
    ccbin = ("-ccbin", host) if host.exists() else ()
    run_tool(
        directory,
        "nvcc",
        *ccbin,
        "-std=c++17",
        "-O3",
        "-arch=compute_75",
        "-code=compute_75",
        "-ptx",
        "-I",
        CSRC,
        "audit.cu",
        "-o",
        "audit.ptx",
    )
    log = run_tool(
        directory, "ptxas", "-arch=sm_75", "-O3", "-v", "audit.ptx", "-o", "audit.cubin"
    )
    (directory / "ptxas.log").write_text(log)
    sass = run_tool(directory, "nvdisasm", "-c", "audit.cubin")
    (directory / "audit.sass").write_text(sass)
    return log, sass


def parse_ptxas(log: str) -> dict:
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
    if result.keys() != LAUNCHES.keys():
        raise ValueError(
            f"Unexpected or missing entries: {sorted(result.keys() ^ LAUNCHES.keys())}"
        )
    return {name: result[name] for name in LAUNCHES}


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
    # ptxas can materialize the same seed via MOV or IMAD.MOV.U32.
    counts["magic_loads"] = len(re.findall(r"\b0x4b400000\b", body, re.IGNORECASE))
    lead = 0
    for opcode in opcodes:
        op = opcode.partition(".")[0]
        if op == "IMMA":
            lead += 1
        elif lead and op in ("I2F", "I2FP", "FADD", "FFMA"):
            break
    counts["imma_before_conversion"] = lead
    return counts


def parse_sass(sass: str) -> dict:
    sections = re.split(r"(?m)^\s*\.section\s+\.text\.([^,\s]+)", sass)
    counts = {}
    for name, section in zip(sections[1::2], sections[2::2]):
        opcodes = [op for _, op in INSTRUCTION.findall(section)]
        if not opcodes or name in counts:
            raise ValueError(f"Empty or duplicate SASS section for {name}")
        counts[name] = count_ops(opcodes, OPS)
        if name in K32_LAUNCHES:
            loop = k32_loop(name, section)
            counts[name]["k32"] = loop
            counts[name]["imma_before_conversion"] = loop["imma_before_conversion"]
    if missing := LAUNCHES.keys() - counts.keys():
        raise ValueError(f"Missing SASS sections: {sorted(missing)}")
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


def audit(log: str, sass: str, sm_count: int) -> dict:
    resources = parse_ptxas(log)
    counts = parse_sass(sass)
    failures = []
    for name, launch in LAUNCHES.items():
        stats = resources[name]
        smem = stats["static_smem"] + launch.dynamic_smem
        stats.update(
            baseline=name in BASELINES,
            threads=launch.threads,
            dynamic_smem=launch.dynamic_smem,
            smem=smem,
            sass=counts[name],
            **occupancy(stats["regs"], smem, launch, sm_count),
        )
        if stats["spill_stores"] or stats["spill_loads"]:
            failures.append(f"{name} spills registers")
        if (name in BASELINES or name in K32_LAUNCHES) and (
            smem > 32768 or stats["regs"] > 128
        ):
            failures.append(f"{name} exceeds 32 KiB SMEM or 128 registers/thread")
        if name in K32_LAUNCHES:
            loop = counts[name]["k32"]
            biased = 8 * launch.bias_eighths
            expected = {
                "IMMA.8816": 64,
                "LDG.E.128": 2,
                "I2F": 64 - biased,
                "I2FP": 0,
                "FADD": biased,
                "FFMA": 64,
                "BAR.SYNC": 1,
            }
            if name == "jf_sm75_candidate_t":
                expected["LDG.E.128.CONSTANT"] = 2
                expected["MEMBAR"] = 0
                if loop["last_ldg_pc"] >= loop["first_imma_pc"]:
                    failures.append(
                        f"{name} must issue both prefetches before the first IMMA"
                    )
            for op, count in expected.items():
                if loop[op] != count:
                    failures.append(
                        f"{name} K32 {op} count {loop[op]}, expected {count}"
                    )
            if loop["magic_loads"] > 2:
                failures.append(f"{name} reloads the IMMA seed more than twice per K32")
            if stats["cta_per_sm"] < 2:
                failures.append(f"{name} cannot fit two CTAs/SM")
            if stats["stack_frame"] or counts[name]["LDL"] or counts[name]["STL"]:
                failures.append(f"{name} uses local memory")
            if launch.coalesced and not counts[name]["STG.E.128"]:
                failures.append(f"{name} missing vectorized output stores")
            if name in WAVE5:
                if smem != 16384 or stats["cta_per_sm"] != 2:
                    failures.append(f"{name} expected 16 KiB SMEM and two CTAs/SM")
                if counts[name]["STG.E.128"] != 8:
                    failures.append(f"{name} expected eight vectorized output stores")
                if counts[name]["HMMA.1688"] != (32 if launch.lora else 0):
                    failures.append(f"{name} unexpected FP16 LoRA instruction count")
        if not counts[name]["IMMA.8816"] or (
            launch.lora and not counts[name]["HMMA.1688"]
        ):
            failures.append(f"{name} missing required tensor core instructions")
    return {"sm_count": sm_count, "kernels": resources, "failures": failures}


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
        "\nWave 4/5 K32 loop only. Seed loads include MOV and IMAD.MOV. "
        "Lead counts IMMA before conversion. LDG PCs refer to LDG.E.128 only."
    )
    print(
        "| Arm | "
        + " | ".join(K32_OPS)
        + " | Seed loads | Lead | First LDG PC | First IMMA PC | IMMA before LDG |"
    )
    print("|---|" + "---:|" * (len(K32_OPS) + 5))
    for name in K32_LAUNCHES:
        loop = report["kernels"][name]["sass"]["k32"]
        arm = name.removeprefix("jf_sm75_candidate_").upper()
        mix = " | ".join(str(loop[op]) for op in K32_OPS)
        print(
            f"| {arm} | {mix} | {loop['magic_loads']} | {loop['imma_before_conversion']} "
            f"| {loop['first_ldg_pc']:#06x} | {loop['first_imma_pc']:#06x} | {loop['imma_before_ldg']} |"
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
        print_summary(report)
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
