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
    "LDSM",
    "I2FP",
    "I2F",
    "FFMA",
    "LDL",
    "STL",
    "BRA",
)


@dataclass(frozen=True)
class Launch:
    bn: int = 128
    bk: int = 64
    threads: int = 256

    @property
    def dynamic_smem(self) -> int:
        return 2 * (128 + self.bn) * self.bk


BASELINES = {
    "jf_sm75_e8_bf16": Launch(),
    "jf_sm75_fp_bf16": Launch(),
    "jf_sm75_e8_fp16": Launch(),
    "jf_sm75_e8_fp16_lora": Launch(),
    "jf_sm75_e8_bf16_tail": Launch(bn=64),
    "jf_sm75_e8_fp16_tail": Launch(bn=64),
    # Wave 2 FnId 8..15, in dispatch order.
    **{
        f"jf_sm75_{scales}_{output}": Launch()
        for output in ("fp16", "fp32")
        for scales in ("e8_e8", "fp_e8", "e8_fp", "fp_fp")
    },
}
LAUNCHES = {
    **BASELINES,
    "jf_sm75_candidate_a": Launch(),
    # B can exceed 128 regs/thread at 128 threads. C's 3-CTA target
    # requires <= 80 regs/thread. Neither tuning target gates the baselines.
    "jf_sm75_candidate_b": Launch(bn=64, threads=128),
    "jf_sm75_candidate_c": Launch(bk=32),
    "jf_sm75_candidate_d": Launch(),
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


def parse_sass(sass: str) -> dict:
    sections = re.split(r"(?m)^\s*\.section\s+\.text\.([^,\s]+)", sass)
    counts = {}
    for name, section in zip(sections[1::2], sections[2::2]):
        instructions = Counter(
            re.findall(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?\w+\s+)?([\w.]+)", section)
        )
        if not instructions or name in counts:
            raise ValueError(f"Empty or duplicate SASS section for {name}")
        counts[name] = {
            op: sum(
                n
                for inst, n in instructions.items()
                if inst == op or inst.startswith(op + ".")
            )
            for op in OPS
        }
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
        if name in BASELINES:
            if stats["spill_stores"] or stats["spill_loads"]:
                failures.append(f"{name} spills registers")
            if smem > 32768 or stats["regs"] > 128:
                failures.append(f"{name} exceeds 32 KiB SMEM or 128 registers/thread")
        if not counts[name]["IMMA.8816"] or (
            "lora" in name and not counts[name]["HMMA.1688"]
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
