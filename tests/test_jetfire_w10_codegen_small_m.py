"""Offline SM75 BM64 selection, per-entry cubins, cache and launch contracts."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from library.quantization.jetfire_manifest import load_manifest, select_kernel
from scripts.quantization import gen_jetfire_kernel as gen

SPECS = gen.HERE / "jetfire_kernel_specs.json"
GROUPS = {"sm75_small_m": (128, 12288, 4), "sm75_tail_wave": (64, 8192, 6)}


def generate(tmp_path, group, *args, manifest="launch.json"):
    report = tmp_path / "report.json"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "tasks.py",
            "jetfire-codegen",
            "--group",
            group,
            "--cache-dir",
            tmp_path / "cache",
            "--out-json",
            report,
            "--emit-manifest",
            tmp_path / manifest,
            *args,
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"},
        check=True,
        timeout=60,
    )
    return json.loads(report.read_text())


def test_bm64_is_opt_in_and_all_sweeps_are_buildable():
    sweeps = json.loads(SPECS.read_text())["sweeps"]
    assert all(recipe["status"] == "buildable" for recipe in sweeps.values())
    for group in GROUPS:
        assert all(family in sweeps[group]["note"] for family in gen.FAMILIES)
    curated = gen.load_specs(SPECS)
    magic = gen.load_specs(SPECS, group="sm86_magic")
    assert (
        curated
        == gen.load_specs(SPECS, arch="sm_75")
        == gen.load_specs(SPECS, group="sm75_curated")
    )
    assert magic == gen.load_specs(SPECS, arch="sm_86")
    assert len(curated) == 4 and len(magic) == 9
    assert len(gen.load_specs(SPECS, group="sm86_tail")) == 7
    assert gen.load_specs(SPECS, group="all") == curated + magic
    assert (
        gen.load_specs(SPECS, "*") == gen.load_specs(SPECS, "magic_bias_sweep") + magic
    )


@pytest.mark.parametrize("group", GROUPS)
def test_plan_has_two_fixed_entries_without_cache(tmp_path, group):
    bn, smem, ctas = GROUPS[group]
    selected = gen.load_specs(SPECS, group=group)
    assert selected == gen.load_specs(SPECS, group)
    rows = generate(tmp_path, group, "--plan-only")["kernels"]
    assert not (tmp_path / "cache").exists()
    assert [(r["spec"], r["dynamic_smem"]) for r in rows] == selected
    for row, out in zip(rows, ("fp16", "fp32"), strict=True):
        spec = row["spec"]
        assert row["status"] == "buildable" and row["backend_available"]
        assert "jetfire_sm75_small_m.cuh" in row["wrapper"]
        assert spec["name"] == f"jf_sm75_bm64_n{bn}_{out}" and spec["out_mode"] == out
        assert (spec["arch"], spec["bm"], spec["bn"], spec["bk"]) == (
            "sm_75",
            64,
            bn,
            32,
        )
        assert (spec["threads"], row["dynamic_smem"], spec["min_ctas_per_sm"]) == (
            128,
            smem,
            ctas,
        )
        assert row["magic_pct"] == 50 and row["ptxas_opt"] == 3


@pytest.mark.parametrize(
    "edit",
    [
        {"name": "jf_sm75_bm64_n128_fp16_t256"},
        {"arch": "sm_86"},
        {"out_mode": "fp32"},
        {"bm": 128},
        {"bn": 64},
        {"bk": 64},
        {"threads": 256},
        {"group_m": 4},
        {"stages": 3},
        {"left_e8": False},
        {"right_e8": False},
        {"bias": False},
        {"lora": True},
        {"prefetch_reg": False},
        {"magic_bias_mode": 0},
        {"hoist_ldg": False},
        {"coalesce_stg128": False},
        {"require_zero_spill": False},
        {"min_ctas_per_sm": 2},
        {"smem_cap_bytes": 8192},
    ],
)
def test_mislabeled_entry_rejected_before_cache(tmp_path, edit):
    spec, smem = gen.load_specs(SPECS, group="sm75_small_m")[0]
    with pytest.raises(ValueError, match="jf_sm75_bm64_"):
        gen.build([(spec | edit, smem)], tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def check_cubin(report, row, group):
    bn, smem, ctas = GROUPS[group]
    name = row["symbol"]
    cubin = Path(row["cubin"])
    assert cubin.read_bytes().startswith(b"\x7fELF")
    assert (
        cubin.with_name("templates.inc").read_bytes()
        == (gen.CSRC / "jetfire_sm75_small_m.cuh").read_bytes()
    )
    nvcc, ptxas, _ = report["commands"][name]
    assert "-arch=compute_75" in nvcc and "-O3" in nvcc
    assert (
        "-arch=sm_75" in ptxas
        and "-O3" in ptxas
        and ptxas[ptxas.index("-e") + 1] == name
    )
    ptx = cubin.with_suffix(".ptx").read_text()
    assert re.search(
        rf"\.entry {name}\([^)]*\)\s+\.maxntid 128, 1, 1\s+\.minnctapersm {ctas}\b", ptx
    )
    assert (
        row["stack_frame"]
        == row["spill_s"]
        == row["spill_l"]
        == row["static_smem"]
        == 0
    )
    assert row["smem_bytes"] == row["dynamic_smem"] == smem <= 12288
    assert row["cta_per_sm"] == ctas >= 4
    assert row["k32"]["IMMA.8816"] == row["k32"]["FFMA"] == bn // 2
    assert row["k32"]["I2F"] == row["k32"]["FADD"] == bn // 4
    sass = cubin.with_suffix(".sass").read_text()
    assert re.findall(r"\.section\s+\.text\.([^,\s]+)", sass) == [name]
    assert row["forbidden_ops"] == 0 and "STRONG.CTA" not in sass
    assert not re.search(
        r"LDGSTS|LDGDEPBAR|CPASYNC|IMMA\.168|HMMA\.16816|BF16|TF32|I2FP", sass
    )
    for op in ("LDG.E.128.STRONG.CTA", "LDGSTS", "IMMA.16832"):
        with pytest.raises(ValueError, match="forbidden SASS"):
            gen.audit_sm75_sass(sass.replace("IMMA.8816", op, 1), row["spec"])
    log = cubin.with_name("ptxas.log").read_text()
    with pytest.raises(ValueError, match="zero stack/spill"):
        gen.resources(
            log.replace("0 bytes stack frame", "4 bytes stack frame"), row["spec"], smem
        )


def check_manifest(tmp_path, report, hashes):
    manifest = load_manifest(
        tmp_path / "launch.json", arch="sm_75", expected_source_hash=hashes
    )
    assert len(manifest["kernels"]) == 2
    for row in report["kernels"]:
        entry = select_kernel(manifest, row["symbol"])
        assert entry["threads"] == 128 and entry["smem_bytes"] == 12288
        assert entry["regs"] == row["regs"] and entry["ptxas_opt"] == row["ptxas_opt"]
        if row["spec"]["bn"] == 64:
            # v1 cannot encode an 8 KiB launch. Check both the allocation
            # consumed by the loader and the unpadded kernel requirement.
            assert entry["native_smem_bytes"] == row["dynamic_smem"] == 8192
            assert entry["native_cta_per_sm"] == row["cta_per_sm"] == 6
            assert entry["cta_per_sm"] == 65536 // entry["smem_bytes"] == 5
        else:
            assert entry["smem_bytes"] == row["dynamic_smem"]
            assert entry["cta_per_sm"] == row["cta_per_sm"] == 4


@pytest.mark.integration
@pytest.mark.skipif(
    not all((gen.BIN / tool).is_file() for tool in ("nvcc", "ptxas", "nvdisasm")),
    reason="offline CUDA 12.8 toolchain required",
)
@pytest.mark.parametrize("group", GROUPS)
def test_real_cubins_cache_and_manifest(tmp_path, group):
    cold = generate(tmp_path, group)
    assert (cold["built"], cold["hits"]) == (2, 0)
    for tool in ("nvcc", "ptxas", "nvdisasm"):
        assert "release 12.8," in cold["versions"][tool]
    before = {r["symbol"]: r for r in cold["kernels"]}
    assert len({r["source_hash"] for r in before.values()}) == 1
    assert len({r["cache_key"] for r in before.values()}) == 2
    for row in before.values():
        assert re.fullmatch("[0-9a-f]{64}", row["cache_key"])
        check_cubin(cold, row, group)
    hashes = {name: row["source_hash"] for name, row in before.items()}
    check_manifest(tmp_path, cold, hashes)
    if group == "sm75_tail_wave":
        row = cold["kernels"][0]
        capped = row | {"spec": row["spec"] | {"smem_cap_bytes": 8192}}
        assert next(gen.launch_entries([capped]))["smem_bytes"] == 8192
        with pytest.raises(ValueError, match="exceeds smem_cap_bytes"):
            list(gen.launch_entries([capped], json_v1=True))

    hot = generate(tmp_path, group, manifest="launch.h")
    assert (hot["built"], hot["hits"]) == (0, 2)
    header = (tmp_path / "launch.h").read_text()
    for row in hot["kernels"]:
        assert row == before[row["symbol"]] | {"cache_hit": True}
        assert (
            f'"{row["symbol"]}", 128, {row["dynamic_smem"]}, {row["cta_per_sm"]},'
            in header
        )
    doc = json.loads(SPECS.read_text())
    variant = doc["sweeps"][group]["variants"][0]
    variant["ptxas_opt"] = 1
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(doc))
    mixed = generate(tmp_path, group, "--spec", edited)
    assert (mixed["built"], mixed["hits"]) == (1, 1)
    for row in mixed["kernels"]:
        name = row["symbol"]
        changed = name == variant["name"]
        assert row["cache_hit"] != changed
        assert row["source_hash"] == before[name]["source_hash"]
        assert (row["cache_key"] != before[name]["cache_key"]) == changed
        assert row["ptxas_opt"] == (1 if changed else 3)

    check_manifest(tmp_path, mixed, hashes)
