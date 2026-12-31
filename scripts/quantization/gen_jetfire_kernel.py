"""Offline Jetfire generator. No CUDA runtime or device is needed.

  python scripts/quantization/gen_jetfire_kernel.py --plan-only
  python scripts/quantization/gen_jetfire_kernel.py --cache-dir /tmp/jf --out-json /tmp/jf.json
  python scripts/quantization/gen_jetfire_kernel.py --sweep magic_bias_sweep --emit-manifest /tmp/jf.h
  python scripts/quantization/gen_jetfire_kernel.py --group sm86_magic --emit-manifest /tmp/jf86.h
  python scripts/quantization/gen_jetfire_kernel.py --group sm86_tail --emit-manifest /tmp/tail.json
  python scripts/quantization/gen_jetfire_kernel.py --arch sm_86 --ptxas-opt 1
  python scripts/quantization/gen_jetfire_kernel.py --group sm75_small_m --emit-manifest /tmp/bm64.json
  python scripts/quantization/gen_jetfire_kernel.py --group sm75_tail_wave --emit-manifest /tmp/bn64.json

Each kernel overrides defaults. A sweep replaces the kernel list and expands
defaults + base + one value per grid axis or one explicit variant. By default
build the four SM75 kernels. --group all adds the nine SM86 magic entries.
Select sm75_small_m (BN128), sm75_tail_wave (BN64) or sm86_tail explicitly
with --group or --sweep. Both SM75 BM64 groups share one compute_75 source.
Each SM86 group shares compute_80 PTX, with one sm_86 cubin per entry.
ptxas_opt defaults to -O3. Use -O1 for comparison with nvcc fixed at -O3. SM86 caps
spill stores/loads at 8/8 bytes (8/12 for jf_sm86_lora_2stage) and requires
zero stack/spill for non-LoRA O1. Bare --sweep selects the magic-bias sweeps.
The cache retains a standalone wrapper, template include, PTX, cubin, ptxas
log and SASS per key. Add the repo's library/quantization/csrc to the include
path to rebuild a wrapper. The manifest reports dynamic launch memory.
Pass its smem_bytes to both cuFuncSetAttribute and cuLaunchKernel. The
scorecard also accounts for static shared memory when computing occupancy.
For BM64 BN64 only, the v1 JSON loader requires a 12 KiB launch allocation
(5 CTA/SM). The native 8 KiB and 6 CTA/SM remain in the scorecard, C++ header
and JSON native_smem_bytes/native_cta_per_sm fields.
source_hash covers the wrapper, template and header closure. cache_key
additionally binds the spec, generator, tool versions and compiler flags.
When commands differ, the JSON scorecard lists them by kernel symbol.
For repeated use in a Python process, call build(load_specs(path, None), root)
with pathlib.Path arguments. build_ms includes cache validation and any misses.
"""

import argparse
import hashlib
import itertools
import json
import os
import re
import time
from pathlib import Path

if __name__ == "__main__" and not __package__:
    import audit_sm86_cubin as sm86
    import audit_sm86_tail as tail
else:
    from scripts.quantization import audit_sm86_cubin as sm86
    from scripts.quantization import audit_sm86_tail as tail

HERE = Path(__file__).resolve().parent
CSRC = HERE.parents[1] / "library/quantization/csrc"
BIN = Path("/opt/conda-envs/cuda128/bin")
SMALL_GROUPS = {"sm75_small_m": 128, "sm75_tail_wave": 64}
SMALL_SYMBOLS = {f"jf_sm75_bm64_n{bn}_{out}": bn for bn in SMALL_GROUPS.values() for out in ("fp16", "fp32")}
EXPLICIT_GROUPS = {"sm86_tail", *SMALL_GROUPS}
GROUPS = {"sm75_curated": "sm_75", **dict.fromkeys(SMALL_GROUPS, "sm_75"),
          "sm86_magic": "sm_86", "sm86_tail": "sm_86", "all": None}
TAIL_SYMBOLS = {name for name in tail.KERNELS if name.startswith("jf_sm86_")}
OUTPUTS = ("bf16", "fp16", "fp32")
EIGHTHS = (0, 4, 8, 3, 5, 6)
# Resident warps, shared bytes per SM, allocation unit, driver reserve per CTA.
LIMITS = {"sm_75": (32, 65536, 256, 0), "sm_86": (48, 102400, 128, 1024)}
BOOLS = {"prefetch_reg", "hoist_ldg", "coalesce_stg128", "left_e8", "right_e8",
         "bias", "lora", "require_zero_spill"}
INTS = {"bm", "bn", "bk", "stages", "group_m", "threads", "magic_bias_mode",
        "smem_cap_bytes", "max_regs", "min_ctas_per_sm", "ptxas_opt"}
FIELDS = BOOLS | INTS | {"arch", "out_mode"}
PLAN_AXES = {"magic_pct", "model_family"}
FAMILIES = ("anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image")


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def check_keys(obj, allowed, where):
    if not isinstance(obj, dict):
        raise TypeError(f"{where}: expected an object")
    if extra := obj.keys() - allowed:
        raise ValueError(f"{where}: unknown fields {sorted(extra)}")


def check_fields(obj, where):
    check_keys(obj, FIELDS, where)
    for field, value in obj.items():
        kind = bool if field in BOOLS else int if field in INTS else str
        if type(value) is not kind:
            raise ValueError(f"{where}: {field} must be {kind.__name__}")
        minimum = 0 if field == "magic_bias_mode" else 1
        if kind is int and not (minimum <= value <= 2**31 - 1):
            raise ValueError(f"{where}: invalid {field}={value}")
    for field, choices in (("arch", LIMITS), ("out_mode", OUTPUTS), ("ptxas_opt", (1, 3)),
                           ("magic_bias_mode", range(6)), ("max_regs", range(1, 256)),
                           ("min_ctas_per_sm", range(1, 17))):
        if field in obj and obj[field] not in choices:
            raise ValueError(f"{where}: invalid {field}={obj[field]}")


def magic_pct(spec):
    if "magic_pct" in spec:
        return spec["magic_pct"]
    return 100 * EIGHTHS[spec["magic_bias_mode"]] / 8


def validate_sm86(spec):
    name = spec["name"]
    if (spec["out_mode"] != "bf16" or not spec["left_e8"] or not spec["right_e8"]
            or not spec["coalesce_stg128"] or spec["bias"] or spec["prefetch_reg"] or spec["hoist_ldg"]):
        raise ValueError(f"{name}: SM86 requires E8 x E8, BF16 STG128, no bias or SM75 prefetch")
    # ptxas -e selects a fixed entry. Never label one with another entry's parameters.
    if name in TAIL_SYMBOLS:
        tile = tail.Tile(spec["bm"], spec["bn"], spec["stages"], spec["group_m"])
        if (tile != tail.KERNELS[name] or spec["bk"] != 64 or spec["threads"] != 256
                or spec.get("magic_pct") != 0 or "magic_bias_mode" in spec):
            raise ValueError(f"{name}: invalid SM86 tail tile, threads or magic_pct")
        args = (*tile, str(spec["lora"]).lower(), spec["min_ctas_per_sm"])
        entry = rf"^JF_TAIL_ENTRY\({name},\s*" + r",\s*".join(map(str, args)) + r"\)$"
        if not re.search(entry, (CSRC / "jetfire_sm86_tail_exp.cuh").read_text(), re.MULTILINE):
            raise ValueError(f"{name}: parameters do not match JF_TAIL_ENTRY")
        return
    if (spec["bm"], spec["bn"], spec["bk"], spec["threads"]) != (128, 128, 64, 256):
        raise ValueError(f"{name}: SM86 requires 128x128x64, 256 threads")
    mode = sm86.MODES.get(name)
    if not name.startswith("jf_sm86_") or mode is None or spec.get("magic_pct") != 25 * mode:
        raise ValueError(f"{name}: unsupported SM86 symbol or magic_pct")
    args = (mode, str(spec["lora"]).lower(), spec["group_m"], spec["stages"])
    entry = rf"^JF_SM86_ENTRY\({name},\s*" + r",\s*".join(map(str, args)) + r"\)$"
    if not re.search(entry, (CSRC / "jetfire_sm86_exp.cuh").read_text(), re.MULTILINE):
        raise ValueError(f"{name}: parameters do not match JF_SM86_ENTRY")


def validate_sm75_small(spec):
    # These are fixed JF_SMALL_ENTRY symbols, including nullable output-typed bias.
    name, bn = spec["name"], spec["bn"]
    if SMALL_SYMBOLS.get(name) != bn or not name.endswith("_" + spec["out_mode"]):
        raise ValueError(f"{name}: invalid SM75 BM64 symbol, BN or output mode")
    fixed = {
        "arch": "sm_75", "bm": 64, "bk": 32, "stages": 2, "group_m": 8, "threads": 128,
        "left_e8": True, "right_e8": True, "prefetch_reg": True, "hoist_ldg": True,
        "coalesce_stg128": True, "bias": True, "lora": False, "magic_bias_mode": 1,
        "min_ctas_per_sm": 4 if bn == 128 else 6, "require_zero_spill": True,
    }
    for field, expected in fixed.items():
        if spec[field] != expected:
            raise ValueError(f"{name}: SM75 BM64 requires {field}={expected}")
    args = (bn, spec["threads"], spec["min_ctas_per_sm"], str(spec["out_mode"] == "fp32").lower())
    entry = rf"^JF_SMALL_ENTRY\({name},\s*" + r",\s*".join(map(str, args)) + r"\)$"
    if not re.search(entry, (CSRC / "jetfire_sm75_small_m.cuh").read_text(), re.MULTILINE):
        raise ValueError(f"{name}: parameters do not match JF_SMALL_ENTRY")


def validate(spec):
    name = spec["name"]
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError(f"invalid kernel symbol: {name!r}")
    required = FIELDS - {"magic_bias_mode"} if "magic_pct" in spec else FIELDS
    if missing := required - spec.keys():
        raise ValueError(f"{name}: missing {sorted(missing)}")
    bm, bn, bk = spec["bm"], spec["bn"], spec["bk"]
    stages, threads = spec["stages"], spec["threads"]
    smem = stages * (bm + bn) * bk
    planned = spec.get("status") == "planned"
    if "model_family" in spec and (not planned or spec["model_family"] not in FAMILIES):
        raise ValueError(f"{name}: invalid planned model_family")
    if "magic_pct" in spec:
        pct = spec["magic_pct"]
        if spec["arch"] != "sm_86" or type(pct) is not int or pct not in range(0, 101, 25):
            raise ValueError(f"{name}: SM86 requires magic_pct in 0, 25, 50, 75, 100")
    if smem > spec["smem_cap_bytes"]:
        raise ValueError(f"{name}: {smem} bytes exceed smem_cap_bytes={spec['smem_cap_bytes']}")
    if name in SMALL_SYMBOLS or (spec["arch"] == "sm_75" and bm == 64 and not planned):
        validate_sm75_small(spec)
        return smem
    if spec["arch"] == "sm_86":
        if smem > 99 * 1024 or threads % 32 or threads > 1024:
            raise ValueError(f"{name}: invalid SM86 launch size")
        if not planned:
            validate_sm86(spec)
        return smem
    small_m = planned and bm == 64 and "model_family" in spec
    if (bm != 128 and not small_m) or bn not in (64, 128) or bk not in (32, 64):
        raise ValueError(f"{name}: unsupported SM75 tile {bm}x{bn}x{bk}")
    if smem > 32768 or stages not in (2, 3) or (stages == 3 and not spec["prefetch_reg"]):
        raise ValueError(f"{name}: SM75 requires <=32768 bytes and 2 stages or 3 with prefetch_reg")
    if small_m and threads != 128:
        raise ValueError(f"{name}: planned BM64 requires 128 threads")
    if not small_m and threads != 256 and (threads != 128 or bn != 64):
        raise ValueError(f"{name}: only BN64 accepts 128 threads, otherwise use 256")
    if any(dim % (threads * 16 // bk) for dim in (bm, bn)):
        raise ValueError(f"{name}: tile does not cover a full vector load per thread")
    if spec["hoist_ldg"] and not (spec["prefetch_reg"] and stages == 2 and bk == 32):
        raise ValueError(f"{name}: hoist_ldg requires prefetch_reg, 2 stages and BK32")
    if (spec["coalesce_stg128"] or spec["lora"]) and (bm != 128 or bn != 128 or spec["out_mode"] != "fp16"):
        raise ValueError(f"{name}: STG128 and LoRA require 128x128 FP16")
    if spec["coalesce_stg128"] and spec["bias"]:
        raise ValueError(f"{name}: STG128 cannot apply bias")
    return smem


def load_specs(path: Path, sweep: str | None = None, *, arch=None, group=None) -> list[tuple[dict, int]]:
    if group is not None:
        if group not in GROUPS or arch is not None or sweep is not None:
            raise ValueError("select a single group without --arch or --sweep")
        arch = GROUPS[group]
        if group in EXPLICIT_GROUPS:
            sweep = group
    doc = json.loads(path.read_text(), object_pairs_hook=unique_object)
    check_keys(doc, {"defaults", "kernels", "sweeps"}, "root")
    defaults = doc.get("defaults", {})
    check_fields(defaults, "defaults")
    kernels, sweeps = doc.get("kernels", []), doc.get("sweeps", {})
    if not isinstance(kernels, list) or not isinstance(sweeps, dict):
        raise TypeError("expected a kernels array and sweeps object")
    names, selected = set(), []

    def register(name, overrides, include, status=None):
        axes = {key: overrides.pop(key) for key in PLAN_AXES if key in overrides}
        check_fields(overrides, str(name))
        spec = {"ptxas_opt": 3, **defaults, **overrides, **axes, "name": name}
        if "magic_pct" in axes:
            if "magic_bias_mode" in overrides:
                raise ValueError(f"{name}: cannot specify both magic_pct and magic_bias_mode")
            # SM86 percentages do not index the SM75 fragment table.
            spec.pop("magic_bias_mode", None)
        available = spec.get("arch") in BACKENDS
        spec["status"] = status or ("buildable" if available else "planned")
        smem = validate(spec)
        if spec["status"] == "buildable" and not available:
            raise ValueError(f"{name}: no compiler backend for {spec['arch']}")
        if name in names:
            raise ValueError(f"duplicate kernel name: {name}")
        names.add(name)
        if include and arch in (None, spec["arch"]):
            selected.append((spec, smem))

    for kernel in kernels:
        check_keys(kernel, FIELDS | {"name", "magic_pct"}, "kernel")
        register(kernel.pop("name", None), kernel, sweep is None)
    for name, recipe in sweeps.items():
        check_keys(recipe, {"base", "grid", "variants", "status", "note"}, name)
        if "note" in recipe and not isinstance(recipe["note"], str):
            raise ValueError(f"{name}: note must be a string")
        status = recipe.get("status", "buildable")
        if status not in ("buildable", "planned"):
            raise ValueError(f"{name}: unknown sweep status {status!r}")
        base, grid = recipe.get("base", {}), recipe.get("grid")
        check_fields(base, name)
        include = sweep == name or (sweep == "*" and status == "buildable")
        if "variants" in recipe:
            variants = recipe["variants"]
            if "grid" in recipe or not isinstance(variants, list) or not variants:
                raise ValueError(f"{name}: expected nonempty variants without grid")
            if sweep is None and (arch == "sm_86" or group == "all"):
                include = status == "buildable"
            # Preserve the existing --arch, --group all and bare --sweep catalogs.
            if name in EXPLICIT_GROUPS:
                include = sweep == name
            for variant in variants:
                check_keys(variant, FIELDS | {"name", "magic_pct"}, name)
                if name in SMALL_GROUPS and SMALL_SYMBOLS.get(variant.get("name")) != SMALL_GROUPS[name]:
                    raise ValueError(f"{name}: unsupported SM75 BM64 symbol: {variant.get('name')!r}")
                if name == "sm86_tail" and variant.get("name") not in TAIL_SYMBOLS:
                    raise ValueError(f"unsupported SM86 tail symbol: {variant.get('name')!r}")
                register(variant.pop("name", None), base | variant, include, status)
            continue
        check_keys(grid, FIELDS | PLAN_AXES if status == "planned" else FIELDS, name)
        if not grid or any(not isinstance(v, list) or not v for v in grid.values()):
            raise ValueError(f"{name}: grid requires nonempty arrays")
        for values in itertools.product(*grid.values()):
            params = dict(zip(grid, values, strict=True))
            suffix = "".join(f"_{key}_{str(value).lower()}" for key, value in params.items())
            register(name + suffix, base | params, include, status)
    if not selected:
        raise ValueError(f"no kernels selected (sweep={sweep!r}, arch={arch!r})")
    return selected


def occupancy(arch: str, threads: int, regs: int, smem: int) -> dict:
    """cuda_occupancy.h rounds per warp before dividing each SM partition."""
    warps, capacity, unit, reserved = LIMITS[arch]
    per_warp = (regs * 32 + 255) // 256 * 256
    per_cta = (threads + 31) // 32
    reg_warps = 4 * (16384 // per_warp)
    allocated = (smem + reserved + unit - 1) // unit * unit
    ctas = min(16, warps // per_cta, reg_warps // per_cta, capacity // max(allocated, unit))
    return {"regs_per_warp": per_warp, "cta_per_sm": ctas}


def sm75_template():
    # The public header undefines the entry macro after emitting its entire
    # catalog. Keep its exact template and ABI, stopping before the first entry.
    header = CSRC / "jetfire_sm75_gemm.cuh"
    source = header.read_text()
    prefix, marker, _ = source.partition("\n#ifndef JF_SM75_ONLY_WAVE2\nJF_SM75_ENTRY(")
    if not marker or "#define JF_SM75_ENTRY_IMPL(" not in prefix:
        raise ValueError(f"{header}: cannot isolate SM75 entry macro")
    return header, prefix + "\n#endif\n"


def sm75_wrapper(s, smem):
    args = (s["name"], s["left_e8"], s["right_e8"], s["bias"], s["lora"],
            OUTPUTS.index(s["out_mode"]), s["bm"], s["bn"], s["bk"], s["stages"],
            s["group_m"], s["prefetch_reg"], s["threads"], s["coalesce_stg128"],
            False, s["magic_bias_mode"], s["hoist_ldg"])  # BURST is independent of magic bias.
    params = ", ".join(str(v).lower() if isinstance(v, bool) else str(v) for v in args)
    wrapper = (
        '// From jetfire_sm75_gemm.cuh\n#include "templates.inc"\n'
        f'JF_SM75_ENTRY_IMPL({params})\n'
        f'static_assert({s["name"]}_threads == {s["threads"]});\n'
        f'static_assert({s["name"]}_smem_bytes == {smem});\n'
    )
    return wrapper


def sm75_small_template():
    header = CSRC / "jetfire_sm75_small_m.cuh"
    return header, header.read_text()


def sm75_small_wrapper(_spec, _smem):
    lines = ["// From jetfire_sm75_small_m.cuh", '#include "templates.inc"',
             "namespace sm = jf_sm75_small_m;",
             "static_assert(sm::BM == 64 && sm::BK == 32 && sm::STAGES == 2 && sm::GROUP_M == 8);"]
    for name, bn in SMALL_SYMBOLS.items():
        lines.append(f"static_assert({name}_threads == 128 && {name}_smem_bytes == {2 * (64 + bn) * 32});")
    return "\n".join(lines) + "\n"


def sm86_template():
    header = CSRC / "jetfire_sm86_exp.cuh"
    return header, header.read_text()


def sm86_tail_template():
    header = CSRC / "jetfire_sm86_tail_exp.cuh"
    return header, header.read_text()


def sm86_tail_wrapper(_spec, _smem):
    lines = ["// From jetfire_sm86_tail_exp.cuh", "#include <type_traits>", '#include "templates.inc"']
    for name, tile in tail.KERNELS.items():
        lines.append(f"static_assert(std::is_same_v<decltype({name}), decltype({tail.LIVE})>);")
        if name in TAIL_SYMBOLS:
            lines.append(
                f"static_assert({name}_bm == {tile.bm} && {name}_bn == {tile.bn} && "
                f"{name}_group_m == {tile.group} && {name}_smem_bytes == {tile.smem});"
            )
    return "\n".join(lines) + "\n"


def sm86_wrapper(_spec, _smem):
    # Keep the same TU as the reference audit, including its live controls.
    lines = ["// From jetfire_sm86_exp.cuh", "#include <type_traits>", '#include "templates.inc"']
    for name in sm86.MODES:
        lines.append(f"static_assert(std::is_same_v<decltype({name}), decltype({sm86.LIVE})>);")
        if name.startswith("jf_sm86_"):
            lines.append(f"static_assert({name}_smem_bytes == {sm86.dynamic_smem(name)});")
    return "\n".join(lines) + "\n"


def resources(log, spec, dynamic):
    name, arch = spec["name"], spec["arch"]
    entries = re.findall(r"Compiling entry function '([^']+)' for '([^']+)'", log)
    frame = re.findall(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", log)
    regs = re.findall(r"Used (\d+) registers", log)
    if entries != [(name, arch)] or len(frame) != 1 or len(regs) != 1 or not 1 <= int(regs[0]) <= 255:
        raise ValueError(f"{name}: incomplete or ambiguous ptxas statistics")
    stack, stores, loads = map(int, frame[0])
    static = sum(map(int, re.findall(r"(\d+) bytes smem\b", log)))
    total = dynamic + static
    usage = occupancy(arch, spec["threads"], int(regs[0]), total)
    max_regs, min_ctas = spec["max_regs"], spec["min_ctas_per_sm"]
    if name in SMALL_SYMBOLS and (stack or stores or loads or static):
        raise ValueError(f"{name}: expected zero stack/spill and no static smem, got {stack}/{stores}/{loads}/{static}")
    if arch == "sm_86":
        max_regs, min_ctas = min(max_regs, 128), max(min_ctas, 2)
        if spec["ptxas_opt"] == 1 and not spec["lora"] and (stack or stores or loads):
            raise ValueError(f"{name}: O1 requires zero stack/spill, got {stack} B and {stores}/{loads} B")
        # CUDA 12.8 emits one additional 4-byte reload for this fused tail entry.
        load_limit = 12 if name == tail.LORA2 else 8
        if stores > 8 or loads > load_limit:
            raise ValueError(f"{name}: spill {stores}/{loads} B exceeds SM86 limit 8/{load_limit} B")
        if name in TAIL_SYMBOLS and static:
            raise ValueError(f"{name}: unexpected static smem={static}")
    if spec["require_zero_spill"] and (stores or loads):
        raise ValueError(f"{name}: spill stores={stores}, loads={loads}")
    if total > min(spec["smem_cap_bytes"], 32768 if arch == "sm_75" else 99 * 1024):
        raise ValueError(f"{name}: {arch} total smem={total} exceeds cap")
    if int(regs[0]) > max_regs:
        raise ValueError(f"{name}: {regs[0]} registers exceed max_regs={max_regs}")
    if usage["cta_per_sm"] < min_ctas:
        raise ValueError(f"{name}: {usage['cta_per_sm']} CTA/SM below {min_ctas}")
    return dict(usage, regs=int(regs[0]), stack_frame=stack, spill_s=stores, spill_l=loads,
                static_smem=static, dynamic_smem=dynamic, smem_bytes=total)


def check_sm75_ptx(ptx, name):
    expected = sorted(SMALL_SYMBOLS) if name in SMALL_SYMBOLS else [name]
    if sorted(re.findall(r"\.entry\s+(\w+)", ptx)) != expected or not re.search(r"\.target\s+sm_75\b", ptx):
        raise ValueError(f"{name}: wrong PTX target or entry")
    forbidden = re.search(r"cp\.async|L2::256B|m16n8k(?:32|16)|cvt\.\w+\.bf16|mma\.sp|mbarrier\.", ptx)
    if forbidden:
        raise ValueError(f"{name}: forbidden PTX {forbidden[0]}")


# Match instructions including predicated loads. Check every instruction for
# forbidden operations, then restrict conversion counts to the inner K32 loop.
INSTRUCTION = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+(?:@!?\w+\s+)?([\w.:]+)")
FORBIDDEN = re.compile(
    r"^(?:LDGSTS|LDGDEPBAR|CPASYNC|CP\.ASYNC|DMMA|REDUX|U?F2FP|I2FP|MBARRIER|"
    r"IMMA\.(?!8816)|HMMA\.(?!1688))|\.BF16|\.TF32|\.L2::256B"
)


def loop_body(section, name):
    # As in audit_sm75_cubin.k32_loop, take the first back edge around
    # IMMA.8816. For BK64 the vector loads live in a separate outer loop.
    first = section.find("IMMA.8816")
    for branch in re.finditer(r"\bBRA(?:\.\w+)*\s+\x60?\(([\w.$]+)\)", section):
        start = section.find("\n" + branch[1] + ":")
        if 0 <= start < first < branch.start():
            return section[start:branch.start()]
    raise ValueError(f"{name}: no K32 back edge around IMMA.8816")


def compute_floor(counts, spec):
    # Idealized SM75 issue model, in cycles per CTA per K32. Assume independent
    # pipes: 1024 INT8 MACs, 16 conversions, 64 FP32 instructions per SM-cycle.
    # A warp IMMA.8816 does 1024 MACs. Excludes memory, scheduling and epilogues.
    threads = spec["threads"]
    pipes = {
        "imma": counts["IMMA.8816"] * (threads // 32),
        "i2f": counts["I2F"] * threads // 16,
        "fp32": (counts["FADD"] + counts["FFMA"]) * threads // 64,
    }
    cycles = max(pipes.values())
    return {"pipe_cycles": pipes, "cycles_per_cta_k32": cycles,
            "lower_bound_cycles": cycles * 128 * 128 // (spec["bm"] * spec["bn"])}


def audit_sm75_sass(sass, spec):
    from collections import Counter

    name = spec["name"]
    if re.findall(r"\.section\s+\.text\.([^,\s]+)", sass) != [name] or "EF_CUDA_SM75" not in sass:
        raise ValueError(f"{name}: wrong SASS target or section")
    ops = [op for _, op in INSTRUCTION.findall(sass)]
    if forbidden := sorted({op for op in ops if FORBIDDEN.search(op)}):
        raise ValueError(f"{name}: forbidden SASS {forbidden}")
    if name in SMALL_SYMBOLS and (bad := re.search(r"STRONG\.CTA|WGMMA|UTMA|STSM|\b(?:LDL|STL|MEMBAR)\b", sass)):
        raise ValueError(f"{name}: forbidden SASS {bad[0]}")
    stg = sum(op.startswith("STG.E.128") for op in ops)
    hmma = sum(op.startswith("HMMA.1688") for op in ops)
    elements = spec["bm"] * spec["bn"] // spec["threads"]
    expected_stg = elements // (4 if spec["out_mode"] == "fp32" else 8)
    if spec["coalesce_stg128"] and stg != expected_stg:
        raise ValueError(f"{name}: expected {expected_stg} STG.E.128, got {stg}")
    if hmma != (32 if spec["lora"] else 0):
        raise ValueError(f"{name}: unexpected HMMA.1688 count {hmma}")
    body = [(int(pc, 16), op) for pc, op in INSTRUCTION.findall(loop_body(sass, name))]
    counts = Counter(op.partition(".")[0] for _, op in body)
    mma = [pc for pc, op in body if op.startswith("IMMA.8816")]
    loads = [pc for pc, op in body if op.startswith("LDG.E.128")]
    biased = elements * EIGHTHS[spec["magic_bias_mode"]] // 8
    expected = {"I2F": elements - biased, "FADD": biased, "FFMA": elements, "IMMA.8816": elements}
    actual = {key: counts[key] for key in expected}
    actual["IMMA.8816"] = len(mma)
    if actual != expected:
        raise ValueError(f"{name}: K32 counts {actual}, expected {expected}")
    hoisted = bool(loads) and max(loads) < min(mma)
    if spec["hoist_ldg"]:
        vectors = (spec["bm"] + spec["bn"]) * spec["bk"] // (16 * spec["threads"])
        constant = sum(op.startswith("LDG.E.128.CONSTANT") for _, op in body)
        if not hoisted or len(loads) != vectors or constant != vectors or counts["MEMBAR"]:
            raise ValueError(f"{name}: expected {vectors} read-only LDGs before the first IMMA and no MEMBAR")
    return {
        "k32": dict(actual, ldg_pcs=loads, first_imma_pc=min(mma), ldg_hoisted=hoisted),
        "stg128": stg, "hmma1688": hmma, "forbidden_ops": 0, **compute_floor(actual, spec),
    }


def check_sm86_ptx(ptx, name):
    if not re.search(r"\.target\s+sm_80\b", ptx) or ptx.count(f".entry {name}(") != 1:
        raise ValueError(f"{name}: wrong PTX target or entry")
    (tail if name in TAIL_SYMBOLS else sm86).check_ptx(ptx)


def audit_tail_counts(spec, full, loop):
    """Per-entry counterpart of audit_sm86_tail.parse, which expects a multi-entry cubin."""
    name = spec["name"]
    tile = tail.KERNELS[name]
    dots = tile.bm * tile.bn // 512
    mix = {"IMMA.16832": dots, "I2FP": 4 * dots, "FFMA": 4 * dots, "seed": 0, "biased_imma": 0}
    expected = dict(mix, LDGSTS=(tile.bm + tile.bn) // 64, HMMA=0, FADD=0, I2F=0)
    if any(loop[k] != v for k, v in expected.items()):
        raise ValueError(f"{name}: K64 counts {loop}, expected {expected}")
    packs = (dots, 2 * dots) if spec["lora"] else (dots,)
    if (any(full[k] != v for k, v in mix.items()) or full["LDGSTS"] != tile.smem // 4096
            or full["bf16_pack"] not in packs or bool(full["HMMA"]) != spec["lora"]
            or full["HMMA"] % (dots // 2)):
        raise ValueError(f"{name}: unexpected epilogue or stage count: {full}")


def audit_sm86_sass(sass, spec):
    name, mode = spec["name"], spec["magic_pct"] // 25
    if re.findall(r"\.section\s+\.text\.([^,\s]+)", sass) != [name] or "EF_CUDA_SM86" not in sass:
        raise ValueError(f"{name}: wrong SASS target or section")
    full = sm86.count(sass)
    loop = sm86.count(sm86.k64_loop(sass))
    full["bf16_pack"] = sass.count("F2FP.BF16.PACK_AB")
    if name in TAIL_SYMBOLS:
        audit_tail_counts(spec, full, loop)
        return {"full": full, "k64": loop}
    expected = {
        "IMMA.16832": 32, "biased_imma": 8 * mode, "I2F": 0, "I2FP": 128 - 32 * mode,
        "FADD": 32 * mode, "FFMA": 128, "LDGSTS": 4, "HMMA": 0,
        "seed": 16 if spec["ptxas_opt"] == 1 and name == "jf_sm86_mb50_lora" else (4 if mode else 0),
    }
    if any(loop[k] != v for k, v in expected.items()):
        raise ValueError(f"{name}: K64 counts {loop}, expected {expected}")
    if (full["bf16_pack"] != 32 or full["HMMA"] != (48 if spec["lora"] else 0)
            or full["LDGSTS"] != 4 * spec["stages"]):
        raise ValueError(f"{name}: unexpected epilogue or stage count: {full}")
    return {"full": full, "k64": loop}


BACKENDS = {
    "sm_75": {
        "template": sm75_template,
        "wrapper": sm75_wrapper,
        "ptx": check_sm75_ptx,
        "sass": audit_sm75_sass,
    },
    "sm75_small_m": {
        "template": sm75_small_template,
        "wrapper": sm75_small_wrapper,
        "ptx": check_sm75_ptx,
        "sass": audit_sm75_sass,
    },
    "sm_86": {
        "template": sm86_template,
        "wrapper": sm86_wrapper,
        "ptx": check_sm86_ptx,
        "sass": audit_sm86_sass,
    },
    "sm86_tail": {
        "template": sm86_tail_template,
        "wrapper": sm86_tail_wrapper,
        "ptx": check_sm86_ptx,
        "sass": audit_sm86_sass,
    },
}


def backend_key(spec):
    # Separate translation units and include graphs even on the same target.
    if spec["name"] in SMALL_SYMBOLS:
        return "sm75_small_m"
    if spec["arch"] == "sm_86" and spec["name"] in TAIL_SYMBOLS:
        return "sm86_tail"
    return spec["arch"]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def commands(arch, *, lineinfo=False, ptxas_opt=3, entry=None):
    host = BIN / "x86_64-conda-linux-gnu-g++"
    ccbin = ["-ccbin", str(host)] if host.exists() else []
    debug = ["-lineinfo"] if lineinfo else []
    compute = "compute_80" if arch == "sm_86" else f"compute_{arch[3:]}"
    select = ["-e", entry] if entry else []
    return [
        [str(BIN / "nvcc"), *ccbin, "-std=c++17", "-O3", *debug, f"-arch={compute}",
         "-I", str(CSRC), "-ptx", "kernel.cu", "-o", "kernel.ptx"],
        [str(BIN / "ptxas"), f"-arch={arch}", f"-O{ptxas_opt}", "-v", *select, "kernel.ptx", "-o", "kernel.cubin"],
        [str(BIN / "nvdisasm"), "-c", "kernel.cubin"],
    ]


def run(directory, cmd):
    import subprocess

    try:
        result = subprocess.run(cmd, cwd=directory, capture_output=True, text=True, timeout=60, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{cmd[0]} timed out after 60 seconds") from exc
    if result.returncode:
        raise RuntimeError(f"{cmd[0]} exited {result.returncode}\n{result.stdout}{result.stderr}")
    return result.stdout + result.stderr


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish complete files even when two CLI invocations build the same key.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def load_json(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None


def header_hash(paths):
    sha = hashlib.sha256()
    for path in paths:
        sha.update(path.encode() + b"\0")
        sha.update(hashlib.sha256(Path(path).read_bytes()).digest())
    return sha.hexdigest()


def file_identity(path):
    info = os.stat(path)
    return (path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def input_signature(headers):
    # Always read project headers. Reuse the toolchain headers' content digest
    # only while all file identities, sizes, mtimes and change times match.
    project = str(CSRC) + os.sep
    return digest([header_hash([p for p in headers if p.startswith(project)]),
                   [file_identity(p) for p in headers if not p.startswith(project)]])


def write_source(directory, template, wrapper):
    (directory / "templates.inc").write_text(template)
    (directory / "kernel.cu").write_text(wrapper)


def build_inputs(root, cmds, header, template, wrapper):
    """All wrappers share one include graph.

    nvcc -M includes implicit CUDA, system headers and nested project headers.
    """
    programs = [cmd[0] for cmd in cmds]
    if "-ccbin" in cmds[0]:
        programs.append(cmds[0][cmds[0].index("-ccbin") + 1])
    identities = [file_identity(p) for p in programs]
    # Entry selection and ptxas optimization do not affect nvcc dependencies.
    lookup = root / ("inputs-" + digest([cmds[0], identities, str(header)]) + ".json")
    meta = load_json(lookup)
    if isinstance(meta, dict) and meta.get("versions") and meta.get("sha256") and meta.get("headers"):
        try:
            if input_signature(meta["headers"]) == meta.get("signature"):
                return meta
        except (OSError, TypeError, AttributeError):
            pass

    import tempfile

    versions = {Path(p).name: run(root, [p, "--version"]).strip() for p in programs}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        write_source(work, template, wrapper)
        options = cmds[0][:cmds[0].index("-ptx")]
        run(work, [*options, "-M", "kernel.cu", "-o", "headers.d"])
        deps = (work / "headers.d").read_text().replace("\\\n", " ")
        paths = [p.replace("\\ ", " ") for p in re.split(r"(?<!\\)\s+", deps.split(":", 1)[1].strip())]
        headers = sorted({str(header), *(str(work / p) for p in paths
                                          if p not in ("kernel.cu", "templates.inc"))})
    meta = {"versions": versions, "headers": headers, "sha256": header_hash(headers),
            "signature": input_signature(headers)}
    write_json(lookup, meta)
    return meta


ARTIFACTS = ("kernel.cu", "templates.inc", "kernel.ptx", "kernel.cubin", "ptxas.log", "kernel.sass")


def artifact_hash(directory, stats):
    sha = hashlib.sha256(digest(stats).encode())
    for filename in ARTIFACTS:
        sha.update(hashlib.sha256((directory / filename).read_bytes()).digest())
    return sha.hexdigest()


def compile_one(directory, cmds, template, wrapper, spec, smem, shared_ptx=None):
    import tempfile

    backend = BACKENDS[backend_key(spec)]
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        work = Path(tmp)
        write_source(work, template, wrapper)
        if shared_ptx is None:
            run(work, cmds[0])
            backend["ptx"]((work / "kernel.ptx").read_text(), spec["name"])
        else:
            (work / "kernel.ptx").write_bytes(shared_ptx)
        log = run(work, cmds[1])
        stats = resources(log, spec, smem)
        sass = run(work, cmds[2])
        stats.update(backend["sass"](sass, spec))
        if spec["arch"] == "sm_86" and spec["name"] == sm86.BASE:
            # Compare to the shipping kernel at the same optimization level
            # without adding a second entry to the published cubin.
            control = commands("sm_86", ptxas_opt=spec["ptxas_opt"], entry=sm86.LIVE)
            run(work, [*control[1][:-1], "live.cubin"])
            live = run(work, [*control[2][:-1], "live.cubin"])
            if sm86.normalized(live) != sm86.normalized(sass):
                raise ValueError(f"{sm86.BASE} differs from live {sm86.LIVE} SASS")
            stats["mb0_matches_live_sass"] = True
        (work / "ptxas.log").write_text(log)
        (work / "kernel.sass").write_text(sass)
        record = {"key": directory.name, "stats": stats, "checksum": artifact_hash(work, stats)}
        directory.mkdir(exist_ok=True)
        for file in ARTIFACTS:
            (work / file).replace(directory / file)
        write_json(directory / "result.json", record)
        return stats


def cached_result(directory):
    record = load_json(directory / "result.json")
    if isinstance(record, dict) and record.get("key") == directory.name:
        stats = record.get("stats")
        try:
            if isinstance(stats, dict) and artifact_hash(directory, stats) == record.get("checksum"):
                return stats
        except OSError:
            pass
    return None


def shared_ptx(root, rows, nvcc, template, wrapper, check_ptx):
    """Reuse a checksum-verified sibling from the same translation unit on partial misses."""
    import tempfile

    for row in rows:
        if row["cache_hit"]:
            return Path(row["cubin"]).with_suffix(".ptx").read_bytes()
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        write_source(work, template, wrapper)
        run(work, nvcc)
        ptx = (work / "kernel.ptx").read_bytes()
        check_ptx(ptx.decode(), rows[0]["symbol"])
        return ptx


def build_arch(selected, root, lineinfo):
    first, smem = selected[0]
    arch = first["arch"]
    backend_name = backend_key(first)
    backend = BACKENDS[backend_name]
    # Only the original SM75 template emits a custom wrapper per symbol.
    shared = backend_name != "sm_75"
    header, template = backend["template"]()
    make_wrapper = backend["wrapper"]
    common_cmds = commands(arch, lineinfo=lineinfo)
    first_wrapper = make_wrapper(first, smem)
    inputs = build_inputs(root, common_cmds, header, template, first_wrapper)
    # A generator change (including stricter gates or a new scoring model)
    # invalidates previous results, even when the wrapper ABI hasn't changed.
    common_source = digest([inputs["sha256"], template])
    audit = Path(sm86.__file__).read_text() if arch == "sm_86" else None
    if backend_name == "sm86_tail":
        audit = [audit, Path(tail.__file__).read_text()]
    toolchain = digest([inputs["versions"], Path(__file__).read_text(), audit])
    rows, misses = [], []
    by_symbol = {}
    for spec, smem in selected:
        symbol = spec["name"]
        cmds = commands(arch, lineinfo=lineinfo, ptxas_opt=spec["ptxas_opt"],
                        entry=symbol if shared else None)
        by_symbol[symbol] = cmds
        wrapper = first_wrapper if shared else make_wrapper(spec, smem)
        source_hash = digest([common_source, wrapper])
        key = digest([toolchain, cmds, spec, source_hash])
        directory = root / key
        stats = cached_result(directory)
        row = {"symbol": symbol, "spec": spec, "cache_key": key, "source_hash": source_hash,
               "magic_pct": magic_pct(spec), "ptxas_opt": spec["ptxas_opt"],
               "cache_hit": stats is not None, "cubin": str(directory / "kernel.cubin")}
        if stats is None:
            misses.append((row, directory, wrapper, spec, smem))
        else:
            row.update(stats)
        rows.append(row)

    if misses:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        ptx = None
        if shared:
            ptx = shared_ptx(root, rows, common_cmds[0], template, first_wrapper, backend["ptx"])

        def compile_miss(job):
            row, directory, wrapper, spec, smem = job
            row.update(compile_one(directory, by_symbol[spec["name"]], template, wrapper, spec, smem, ptx))

        # Only external, CPU-only toolchain processes run concurrently.
        with ThreadPoolExecutor(max_workers=min(4, len(misses))) as pool:
            futures = [pool.submit(compile_miss, job) for job in misses]
            try:
                for future in as_completed(futures):
                    future.result()
            finally:
                for future in futures:
                    future.cancel()

    if arch == "sm_75":
        rows.sort(key=lambda row: (row["lower_bound_cycles"], row["symbol"]))
    return rows, inputs, by_symbol


def build(selected: list[tuple[dict, int]], root: Path, *, lineinfo=False) -> dict:
    started = time.perf_counter()
    if not selected:
        raise ValueError("no kernels selected")
    targets, names = {}, set()
    for spec, smem in selected:
        if spec.get("status") != "buildable" or spec["arch"] not in BACKENDS:
            raise ValueError("planned templates cannot be compiled, use --plan-only")
        # Python callers can edit or combine plans. Validate the exact snapshot
        # used for the symbol-indexed commands, cache key and launch manifest.
        spec = spec.copy()
        name = spec["name"]
        if name in names:
            raise ValueError(f"duplicate kernel name: {name}")
        names.add(name)
        check_fields({k: v for k, v in spec.items() if k in FIELDS}, name)
        if validate(spec) != smem:
            raise ValueError(f"{name}: stale dynamic smem size")
        targets.setdefault(backend_key(spec), []).append((spec, smem))
    root.mkdir(parents=True, exist_ok=True)
    rows, headers, by_symbol = [], {}, {}
    for key, recipes in targets.items():
        built, inputs, cmds = build_arch(recipes, root, lineinfo)
        rows.extend(built)
        headers[key] = inputs["sha256"]
        by_symbol.update(cmds)
    hits = sum(r["cache_hit"] for r in rows)
    # Retain the original single-command report for homogeneous SM75 builds.
    first = next(iter(by_symbol.values()))
    return {"build_ms": (time.perf_counter() - started) * 1000,
            "versions": inputs["versions"], "headers_sha256": inputs["sha256"] if len(headers) == 1 else headers,
            "commands": first if all(c == first for c in by_symbol.values()) else by_symbol,
            "kernels": rows, "built": len(rows) - hits, "hits": hits}


def launch_entries(rows, *, json_v1=False):
    """Share the launch ABI across C++ and JSON. Only dynamic SMEM is passed at launch."""
    for row in rows:
        spec = row["spec"]
        entry = {
            "symbol": row["symbol"], "arch": spec["arch"], "source_hash": row["source_hash"],
            "threads": spec["threads"], "smem_bytes": row["dynamic_smem"],
            "cta_per_sm": row["cta_per_sm"], "regs": row["regs"], "ptxas_opt": row["ptxas_opt"],
            "magic_pct": row["magic_pct"], "has_lora": spec["lora"], "hoist_ldg": spec["hoist_ldg"],
            "stack_frame": row["stack_frame"], "spill_s": row["spill_s"], "spill_l": row["spill_l"],
        }
        if json_v1 and SMALL_SYMBOLS.get(row["symbol"]) == 64:
            # The v1 reader's smallest SM75 allocation is 12 KiB. Reserve the
            # extra 4 KiB at launch and account for it in the residency bound.
            entry.update(native_smem_bytes=entry["smem_bytes"], native_cta_per_sm=entry["cta_per_sm"])
            entry["smem_bytes"] = 12 * 1024
            if entry["smem_bytes"] > spec["smem_cap_bytes"]:
                raise ValueError(f"{row['symbol']}: v1 JSON launch exceeds smem_cap_bytes, use a C++ manifest")
            usage = occupancy(entry["arch"], entry["threads"], entry["regs"], entry["smem_bytes"])
            entry["cta_per_sm"] = usage["cta_per_sm"]
        yield entry


def manifest(rows):
    lines = [
        "#pragma once",
        "namespace jetfire {",
        "struct KernelLaunch {",
        "    const char* symbol;",
        "    int threads;",
        "    int smem_bytes;  // Dynamic bytes for both cuFuncSetAttribute and cuLaunchKernel.",
        "    int cta_per_sm;",
        "    int regs;  // Per thread, before warp allocation rounding.",
        "    double magic_pct;  // Includes fractional percentages such as 37.5.",
        "    bool has_lora;",
        "    bool hoist_ldg;",
        "    const char* source_hash;  // SHA-256 of the source inputs.",
        "    const char* arch;",
        "    int ptxas_opt;",
        "    int stack_frame;  // Bytes per thread.",
        "    int spill_s;      // Spill stores in bytes.",
        "    int spill_l;      // Spill loads in bytes.",
        "};",
        "inline constexpr KernelLaunch kernels[] = {",
    ]
    for r in launch_entries(rows):
        lines.append(
            f'    {{"{r["symbol"]}", {r["threads"]}, {r["smem_bytes"]}, {r["cta_per_sm"]}, '
            f'{r["regs"]}, {r["magic_pct"]}, {str(r["has_lora"]).lower()}, '
            f'{str(r["hoist_ldg"]).lower()}, "{r["source_hash"]}", "{r["arch"]}", '
            f'{r["ptxas_opt"]}, {r["stack_frame"]}, {r["spill_s"]}, {r["spill_l"]}}},'
        )
    return "\n".join([*lines, "};", "}  // namespace jetfire", ""])


def scorecard_sm75(rows):
    print("| Kernel | Regs | Smem B | CTA/SM | Spill S/L | I2F/FADD | LDG before IMMA | Cycles* | Cache |")
    print("|:--|--:|--:|--:|:--:|:--:|:--:|--:|:--|")
    for r in rows:
        loop = r["k32"]
        hoist = "yes" if loop["ldg_hoisted"] else "no" if loop["ldg_pcs"] else "outer"
        print(f"| {r['symbol']} | {r['regs']} | {r['smem_bytes']} | {r['cta_per_sm']} | "
              f"{r['spill_s']}/{r['spill_l']} | {loop['I2F']}/{loop['FADD']} | {hoist} | "
              f"{r['lower_bound_cycles']} | {'hit' if r['cache_hit'] else 'built'} |")
    print("\n* Ideal compute cycles per 128x128x32 equivalent, excluding epilogues and memory.")


def scorecard(report):
    rows = [r for r in report["kernels"] if r["spec"]["arch"] == "sm_75"]
    if rows:
        scorecard_sm75(rows)
    rows = [r for r in report["kernels"] if r["spec"]["arch"] == "sm_86"]
    if rows:
        print("| SM86 kernel | Opt | Regs | Smem B | CTA/SM | Stack B | Spill S/L | K64 I2FP/FADD | Cache |")
        print("|:--|--:|--:|--:|--:|--:|:--:|:--:|:--|")
        for r in rows:
            print(f"| {r['symbol']} | O{r['ptxas_opt']} | {r['regs']} | {r['smem_bytes']} | "
                  f"{r['cta_per_sm']} | {r['stack_frame']} | {r['spill_s']}/{r['spill_l']} | "
                  f"{r['k64']['I2FP']}/{r['k64']['FADD']} | {'hit' if r['cache_hit'] else 'built'} |")
    print(f"\nBuilt {report['built']}, cache hits {report['hits']}, "
          f"build {report['build_ms']:.2f} ms, elapsed {report['elapsed_ms']:.2f} ms.")


def main():
    started = time.perf_counter()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path, nargs="?", help="JSON file (default: adjacent jetfire_kernel_specs.json)")
    parser.add_argument("--specs", "--spec", type=Path, help="alternate spelling for the JSON file")
    parser.add_argument("--sweep", nargs="?", const="*", metavar="NAME",
                        help="expand a named sweep, or the default magic-bias sweeps")
    parser.add_argument("--arch", choices=LIMITS, help="select matching recipes")
    parser.add_argument("--group", choices=GROUPS, help="select one group (all = sm75_curated + sm86_magic)")
    parser.add_argument("--ptxas-opt", type=int, choices=(1, 3), help="override ptxas_opt for selected entries")
    parser.add_argument("--plan-only", "--dry-run", action="store_true", help="validate and plan without tools or cache")
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache/jetfire/kernels")
    parser.add_argument("--lineinfo", action="store_true", help="compile with nvcc -lineinfo (separate cache key)")
    parser.add_argument("--out-json", type=Path, help="write a build scorecard or a validation plan")
    parser.add_argument("--emit-manifest", type=Path, nargs="?", const=Path("-"), metavar="FILE",
                        help="emit a C++17 header (default: stdout) or a v1 launch manifest for .json files")
    args = parser.parse_args()
    if args.file and args.specs:
        parser.error("provide a single spec file")
    path = args.file or args.specs or HERE / "jetfire_kernel_specs.json"
    destinations = [p.resolve() for p in (args.out_json, args.emit_manifest) if p]
    if path.resolve() in destinations or len(destinations) != len(set(destinations)):
        parser.error("spec file, scorecard and manifest must have distinct paths")
    try:
        selected = load_specs(path, args.sweep, arch=args.arch, group=args.group)
        if args.ptxas_opt is not None:
            for spec, _ in selected:
                spec["ptxas_opt"] = args.ptxas_opt
        if args.plan_only:
            report = {"plan_only": True, "kernels": []}
            for spec, smem in selected:
                backend = BACKENDS.get(backend_key(spec)) if spec["status"] == "buildable" else None
                row = {"spec": spec, "dynamic_smem": smem, "backend_available": bool(backend),
                       "status": spec["status"], "magic_pct": magic_pct(spec), "ptxas_opt": spec["ptxas_opt"]}
                if backend:
                    row["wrapper"] = backend["wrapper"](spec, smem)
                report["kernels"].append(row)
                mode = f"mode={spec['magic_bias_mode']} " if "magic_bias_mode" in spec else ""
                print(f"{spec['name']} {spec['arch']} {spec['bm']}x{spec['bn']}x{spec['bk']} "
                      f"threads={spec['threads']} smem={smem} {mode}magic_pct={row['magic_pct']:g} "
                      f"group_m={spec['group_m']} ptxas_opt={spec['ptxas_opt']} status={spec['status']}")
        else:
            report = build(selected, args.cache_dir.resolve(), lineinfo=args.lineinfo)
            report["elapsed_ms"] = (time.perf_counter() - started) * 1000
            scorecard(report)
            if args.emit_manifest == Path("-"):
                print("\n```cpp\n" + manifest(report["kernels"]) + "```")
            elif args.emit_manifest and args.emit_manifest.suffix.lower() == ".json":
                entries = list(launch_entries(report["kernels"], json_v1=True))
                if any("native_smem_bytes" in entry for entry in entries):
                    print("BN64 JSON v1 reserves 12 KiB (5 CTA/SM). Native C++ launch uses 8 KiB (6 CTA/SM).")
                write_json(args.emit_manifest, {"schema_version": 1, "kernels": entries})
            elif args.emit_manifest:
                args.emit_manifest.parent.mkdir(parents=True, exist_ok=True)
                args.emit_manifest.write_text(manifest(report["kernels"]))
        if args.out_json:
            write_json(args.out_json, report)
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
