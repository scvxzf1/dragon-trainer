"""Jetfire offline planning, resource limits and real per-entry cache behavior."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.quantization import audit_sm86_cubin as audit
from scripts.quantization import gen_jetfire_kernel as gen

SPECS = gen.HERE / "jetfire_kernel_specs.json"


def test_selection_and_launch_contract():
    default = gen.load_specs(SPECS)
    assert default == gen.load_specs(SPECS, group="sm75_curated") == gen.load_specs(SPECS, arch="sm_75")
    assert [s["name"] for s, _ in default] == [
        "sm75_prod_fp16", "sm75_champion_t", "sm75_lora_q", "sm75_tail_128x64",
    ]
    assert all(s["ptxas_opt"] == 3 for s, _ in default)
    magic = gen.load_specs(SPECS, group="sm86_magic")
    assert magic == gen.load_specs(SPECS, arch="sm_86") == gen.load_specs(SPECS, "sm86_magic_bias")
    assert gen.load_specs(SPECS, group="all") == default + magic
    assert len(gen.load_specs(SPECS, "*")) == 18 + 9
    assert len(magic) == 9
    assert {s["name"] for s, _ in magic} == audit.MODES.keys() - {audit.LIVE, audit.LIVE_LORA}
    for spec, smem in magic:
        name = spec["name"]
        assert spec["status"] == "buildable" and spec["ptxas_opt"] == 3
        assert "note" not in spec
        assert spec["magic_pct"] == 25 * audit.MODES[name] and "magic_bias_mode" not in spec
        assert spec["group_m"] == (8 if name.endswith("_g8") else 12)
        assert spec["lora"] == name.endswith("_lora")
        assert smem == audit.dynamic_smem(name) == (32768 if name.endswith("_2stage") else 49152)


@pytest.mark.parametrize("sweep", ["sm75_small_m", "sm75_tail_wave"])
def test_five_family_proposals_stay_planned(tmp_path, sweep):
    recipes = gen.load_specs(SPECS, sweep)
    assert [s["model_family"] for s, _ in recipes] == list(gen.FAMILIES)
    assert all(s["bm"] == 64 and s["status"] == "planned" for s, _ in recipes)
    with pytest.raises(ValueError, match="planned templates"):
        gen.build(recipes, tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def override_entry(tmp_path, **fields):
    doc = json.loads(SPECS.read_text())
    variants = doc["sweeps"]["sm86_magic_bias"]["variants"]
    next(v for v in variants if v["name"] == "jf_sm86_mb50").update(fields)
    path = tmp_path / "recipes.json"
    path.write_text(json.dumps(doc))
    return path


@pytest.mark.parametrize("fields", [
    {"ptxas_opt": 2}, {"ptxas_opt": True}, {"ptxas_opt": "1"}, {"magic_pct": 75},
    {"magic_bias_mode": 2}, {"group_m": 8}, {"lora": True}, {"stages": 2},
    {"threads": 128}, {"out_mode": "fp16"}, {"right_e8": False}, {"bias": True},
])
def test_reject_unrepresentable_specs(tmp_path, fields):
    with pytest.raises(ValueError, match="jf_sm86_mb50"):
        gen.load_specs(override_entry(tmp_path, **fields), group="sm86_magic")


def test_edited_plans_are_checked_before_cache_access(tmp_path):
    spec, size = gen.load_specs(SPECS, arch="sm_86")[0]
    with pytest.raises(ValueError, match="ptxas_opt"):
        gen.build([({**spec, "ptxas_opt": 2}, size)], tmp_path)
    with pytest.raises(ValueError, match="stale dynamic smem"):
        gen.build([(spec, size // 2)], tmp_path)
    with pytest.raises(ValueError, match="duplicate kernel"):
        gen.build([(spec, size), ({**spec, "ptxas_opt": 1}, size)], tmp_path)
    assert not list(tmp_path.iterdir())


def usage(opt=1, *, regs=123, stack=0, stores=0, loads=0, static=0, lora=False):
    name = "jf_sm86_mb50_lora" if lora else "jf_sm86_mb50"
    spec, dynamic = next(pair for pair in gen.load_specs(SPECS, arch="sm_86") if pair[0]["name"] == name)
    # Deliberately relax user limits to exercise the architecture's hard gates.
    spec.update(ptxas_opt=opt, max_regs=255, min_ctas_per_sm=1, smem_cap_bytes=98304)
    log = (
        f"ptxas info : Compiling entry function '{name}' for 'sm_86'\n"
        f"{stack} bytes stack frame, {stores} bytes spill stores, {loads} bytes spill loads\n"
        f"ptxas info : Used {regs} registers, {static} bytes smem\n"
    )
    return gen.resources(log, spec, dynamic)


def test_static_resource_boundaries():
    assert usage(regs=128)["cta_per_sm"] == 2
    assert usage(3, stack=8, stores=8, loads=8)["spill_l"] == 8
    assert usage(1, lora=True, stack=8, stores=4, loads=8)["spill_s"] == 4
    for kwargs in ({"stack": 4}, {"stores": 4}, {"loads": 4}):
        with pytest.raises(ValueError, match="zero stack/spill"):
            usage(**kwargs)
    for kwargs in ({"stores": 9}, {"loads": 9}):
        with pytest.raises(ValueError, match="8/8"):
            usage(3, **kwargs)
    with pytest.raises(ValueError, match="max_regs"):
        usage(regs=129)
    with pytest.raises(ValueError, match="CTA/SM"):
        usage(static=2048)


def generate(tmp_path, *args):
    report = tmp_path / "report.json"
    subprocess.run(
        [sys.executable, "-B", gen.__file__, "--group", "sm86_magic", "--cache-dir", tmp_path / "cache",
         "--out-json", report, "--emit-manifest", tmp_path / "launch.h", *args],
        check=True, timeout=90,
    )
    return json.loads(report.read_text())


def check_manifest(tmp_path, rows):
    code = ['#include "launch.h"', "using jetfire::kernels;", "static_assert(sizeof(kernels)/sizeof(*kernels) == 9);"]
    for i, row in enumerate(rows):
        for field in ("smem_bytes", "ptxas_opt", "regs", "stack_frame", "spill_s", "spill_l", "cta_per_sm"):
            expected = audit.dynamic_smem(row["symbol"]) if field == "smem_bytes" else row[field]
            code.append(f"static_assert(kernels[{i}].{field} == {expected});")
    host = gen.BIN / "x86_64-conda-linux-gnu-g++"
    subprocess.run(
        [host if host.exists() else "g++", "-std=c++17", "-fsyntax-only", "-x", "c++", "-"],
        cwd=tmp_path, check=True, timeout=15, text=True, input="\n".join(code),
    )


@pytest.mark.integration
@pytest.mark.skipif(
    not all((gen.BIN / tool).is_file() for tool in ("nvcc", "ptxas", "nvdisasm"))
    or not (gen.BIN / "x86_64-conda-linux-gnu-g++").exists() and not shutil.which("g++"),
    reason="offline CUDA 12.8 toolchain and C++17 compiler required",
)
def test_real_cubins_manifest_and_single_entry_opt_invalidation(tmp_path):
    cold = generate(tmp_path)
    assert (cold["built"], cold["hits"]) == (9, 0)
    before = {r["symbol"]: r for r in cold["kernels"]}
    assert before[audit.BASE]["mb0_matches_live_sass"]
    for name, row in before.items():
        assert row["ptxas_opt"] == 3 and "-O3" in cold["commands"][name][1]
        assert max(row["spill_s"], row["spill_l"]) <= 8
        assert row["regs"] <= 128 and row["cta_per_sm"] >= 2
        assert row["static_smem"] == 0 and row["dynamic_smem"] == audit.dynamic_smem(name)
        assert row["k64"]["biased_imma"] == 8 * audit.MODES[name]
        assert Path(row["cubin"]).read_bytes().startswith(b"\x7fELF")
    hot = generate(tmp_path)
    assert (hot["built"], hot["hits"]) == (0, 9)
    mixed = generate(tmp_path, "--spec", override_entry(tmp_path, ptxas_opt=1))
    assert (mixed["built"], mixed["hits"]) == (1, 8)
    for row in mixed["kernels"]:
        name = row["symbol"]
        changed = name == "jf_sm86_mb50"
        assert row["cache_hit"] != changed
        assert row["source_hash"] == before[name]["source_hash"]
        assert (row["cache_key"] != before[name]["cache_key"]) == changed
        assert row["ptxas_opt"] == (1 if changed else 3)
        assert f"-O{row['ptxas_opt']}" in mixed["commands"][name][1]
    check_manifest(tmp_path, mixed["kernels"])
    o1 = generate(tmp_path, "--ptxas-opt", "1")
    assert (o1["built"], o1["hits"]) == (8, 1)
    for row in o1["kernels"]:
        assert row["ptxas_opt"] == 1 and "-O1" in o1["commands"][row["symbol"]][1]
        if not row["spec"]["lora"]:
            assert row["stack_frame"] == row["spill_s"] == row["spill_l"] == 0
    lora = before["jf_sm86_mb50_lora"]
    sass = Path(lora["cubin"]).with_suffix(".sass").read_text()
    with pytest.raises(ValueError, match="K64"):
        gen.audit_sm86_sass(sass, {**lora["spec"], "ptxas_opt": 1})
    with pytest.raises(ValueError, match="epilogue"):
        gen.audit_sm86_sass(sass.replace("F2FP.BF16.PACK_AB", "NOP", 1), lora["spec"])
