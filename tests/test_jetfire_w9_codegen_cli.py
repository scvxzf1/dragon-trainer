"""Offline Jetfire task dispatch, SM86 tail cubins and launch manifest validation."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from library.quantization.jetfire_manifest import load_manifest, select_kernel
from scripts.quantization import audit_sm86_tail as tail
from scripts.quantization import gen_jetfire_kernel as gen

SPECS = gen.HERE / "jetfire_kernel_specs.json"
TAIL_SMEM = {
    name: tile.smem
    for name, tile in tail.KERNELS.items()
    if name.startswith("jf_sm86_")
}
ENTRY = {
    "symbol": "jf_sm86_s12_g8",
    "arch": "sm_86",
    "source_hash": "a" * 64,
    "smem_bytes": 49152,
    "threads": 256,
    "regs": 128,
    "cta_per_sm": 2,
    "ptxas_opt": 3,
}


def task(*args, code=0):
    result = subprocess.run(
        [sys.executable, "-B", "tasks.py", *args],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == code, result.stdout + result.stderr
    return result.stdout + result.stderr


def test_task_dispatch(tmp_path):
    help_text = task("--help")
    assert "jetfire-codegen" in help_text and "jetfire-accept" in help_text
    assert "--emit-manifest" in task("jetfire-codegen", "--", "--help")
    assert "--gpu-uuid" in task("jetfire-accept", "--", "--help")
    plan = task("jetfire-accept", "--dry-run", "--arch", "sm86")
    assert (
        "[static_compile]" in plan
        and "sm_86.cubin" in plan
        and "sm_75.cubin" not in plan
    )
    assert "invalid choice" in task("jetfire-codegen", "--ptxas-opt", "2", code=2)
    path = tmp_path / "plan with spaces.json"
    task("jetfire-codegen", "--plan-only", "--out-json", path)
    assert [r["spec"]["name"] for r in json.loads(path.read_text())["kernels"]] == [
        "sm75_prod_fp16",
        "sm75_champion_t",
        "sm75_lora_q",
        "sm75_tail_128x64",
    ]


def test_tail_plan(tmp_path):
    selected = gen.load_specs(SPECS, group="sm86_tail")
    assert selected == gen.load_specs(SPECS, "sm86_tail")
    assert {s["name"]: size for s, size in selected} == TAIL_SMEM
    cache, path = tmp_path / "cache", tmp_path / "plan.json"
    task(
        "jetfire-codegen",
        "--group",
        "sm86_tail",
        "--plan-only",
        "--cache-dir",
        cache,
        "--out-json",
        path,
    )
    assert not cache.exists()
    rows = json.loads(path.read_text())["kernels"]
    assert len(rows) == 7
    for row in rows:
        spec = row["spec"]
        assert row["status"] == "buildable" and row["backend_available"]
        assert "jetfire_sm86_tail_exp.cuh" in row["wrapper"]
        assert spec["arch"] == "sm_86" and spec["threads"] == 256
        assert row["dynamic_smem"] == TAIL_SMEM[spec["name"]]
        assert (row["ptxas_opt"], row["magic_pct"]) == (3, 0)
        assert spec["lora"] == ("lora" in spec["name"])


@pytest.mark.parametrize(
    "edit",
    [
        {"group_m": 16},
        {"stages": 2},
        {"threads": 128},
        {"bm": 64},
        {"bk": 32},
        {"magic_pct": 25},
        {"lora": True},
        {"min_ctas_per_sm": 1},
        {"smem_cap_bytes": 32768},
        {"name": "jf_sm86_unknown"},
    ],
)
def test_reject_mislabeled_tail_before_compilation(tmp_path, edit):
    spec, smem = gen.load_specs(SPECS, group="sm86_tail")[0]
    with pytest.raises(ValueError, match="jf_sm86_"):
        gen.build([(spec | edit, smem)], tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def write_manifest(tmp_path, *rows, version=1):
    path = tmp_path / "launch.json"
    path.write_text(json.dumps({"schema_version": version, "kernels": rows}))
    return path


def test_pin_each_source_and_select_exact_symbol(tmp_path):
    other = dict(
        ENTRY,
        symbol="sm75_prod_fp16",
        arch="sm_75",
        smem_bytes=32768,
        source_hash="b" * 64,
    )
    path = write_manifest(tmp_path, ENTRY, other)
    hashes = {r["symbol"]: r["source_hash"] for r in (ENTRY, other)}
    manifest = load_manifest(path, expected_source_hash=hashes)
    assert select_kernel(manifest, other["symbol"]) == other
    with pytest.raises(KeyError, match="sm75_prod"):
        select_kernel(manifest, "sm75_prod")
    with pytest.raises(ValueError, match="arch"):
        load_manifest(path, arch="sm_86")
    for stale in (
        ENTRY["source_hash"],
        {ENTRY["symbol"]: ENTRY["source_hash"]},
        hashes | {other["symbol"]: "c" * 64},
    ):
        with pytest.raises(ValueError, match="source_hash"):
            load_manifest(path, expected_source_hash=stale)
    with pytest.raises(ValueError, match="smem_bytes"):
        load_manifest(write_manifest(tmp_path, dict(other, smem_bytes=49152)))


def test_invalid_manifest_structure(tmp_path):
    for version in (None, True, 1.0, 2, "1"):
        with pytest.raises(ValueError, match="schema_version"):
            load_manifest(write_manifest(tmp_path, ENTRY, version=version))
    with pytest.raises(ValueError, match="kernels"):
        load_manifest(write_manifest(tmp_path))
    with pytest.raises(ValueError, match="duplicate kernel symbol"):
        load_manifest(write_manifest(tmp_path, ENTRY, ENTRY))
    path = write_manifest(tmp_path, ENTRY)
    path.write_text(
        path.read_text().replace('"threads":', '"threads": 128, "threads":')
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_manifest(path)


def test_tail_launch_contract_is_symbol_specific(tmp_path):
    bm64 = dict(
        ENTRY,
        symbol="jf_sm86_bm64_n128_2stage",
        smem_bytes=24576,
        regs=80,
        cta_per_sm=3,
    )
    assert load_manifest(write_manifest(tmp_path, ENTRY, bm64))["kernels"] == [
        ENTRY,
        bm64,
    ]
    for field, value in (
        ("arch", "sm_75"),
        ("smem_bytes", 32768),
        ("cta_per_sm", 2),
        ("source_hash", "b" * 64),
    ):
        with pytest.raises(ValueError, match=field):
            load_manifest(write_manifest(tmp_path, ENTRY, bm64 | {field: value}))


@pytest.mark.parametrize("field", ENTRY)
def test_missing_launch_field(tmp_path, field):
    row = ENTRY.copy()
    del row[field]
    with pytest.raises(ValueError, match=field):
        load_manifest(write_manifest(tmp_path, row))


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("symbol", "bad name"),
        ("arch", "sm_90"),
        ("source_hash", "a" * 63),
        ("source_hash", "g" * 64),
        ("smem_bytes", -1),
        ("smem_bytes", 0),
        ("smem_bytes", 49153),
        ("smem_bytes", 102400),
        ("threads", 0),
        ("threads", 255),
        ("threads", 128),
        ("threads", 2048),
        ("threads", 256.0),
        ("regs", 0),
        ("regs", 129),
        ("regs", True),
        ("cta_per_sm", 0),
        ("cta_per_sm", 3),
        ("cta_per_sm", "2"),
        ("ptxas_opt", 2),
        ("ptxas_opt", True),
    ],
)
def test_invalid_launch_field(tmp_path, field, bad):
    with pytest.raises(ValueError, match=field):
        load_manifest(write_manifest(tmp_path, ENTRY | {field: bad}))


def build_tail(tmp_path, manifest, *args):
    report = tmp_path / "report.json"
    task(
        "jetfire-codegen",
        "--group",
        "sm86_tail",
        "--cache-dir",
        tmp_path / "cache",
        "--out-json",
        report,
        "--emit-manifest",
        tmp_path / manifest,
        *args,
    )
    result = json.loads(report.read_text())
    print(
        f"sm86_tail built={result['built']} hits={result['hits']} time={result['build_ms']:.2f} ms"
    )
    return result


def check_tail_launch(tmp_path, report):
    digest = report["kernels"][0]["source_hash"]
    manifest = load_manifest(
        tmp_path / "launch.json", expected_source_hash=digest, arch="sm_86"
    )
    assert len(manifest["kernels"]) == len(TAIL_SMEM)
    code = [
        '#include "launch.h"',
        "using jetfire::kernels;",
        "static_assert(sizeof(kernels)/sizeof(*kernels) == 7);",
    ]
    for i, row in enumerate(report["kernels"]):
        symbol = row["symbol"]
        entry = select_kernel(manifest, symbol)
        cubin = Path(row["cubin"])
        assert cubin.read_bytes().startswith(b"\x7fELF")
        assert (
            cubin.with_name("templates.inc").read_bytes()
            == (gen.CSRC / "jetfire_sm86_tail_exp.cuh").read_bytes()
        )
        assert row["static_smem"] == 0 and row["k64"]["biased_imma"] == 0
        ptxas = report["commands"][symbol][1]
        assert ptxas[ptxas.index("-e") + 1] == symbol
        log = cubin.with_name("ptxas.log").read_text()
        usage = tail.resources(symbol, log)
        assert entry["smem_bytes"] == usage["smem_bytes"] == TAIL_SMEM[symbol]
        assert entry["threads"] == 256 and entry["ptxas_opt"] == 3
        assert entry["regs"] == usage["regs"]
        assert entry["cta_per_sm"] == usage["ctas_per_sm"]
        for field in ("threads", "smem_bytes", "regs", "cta_per_sm", "ptxas_opt"):
            code.append(f"static_assert(kernels[{i}].{field} == {entry[field]});")
    subprocess.run(
        [
            gen.BIN / "x86_64-conda-linux-gnu-g++",
            "-std=c++17",
            "-fsyntax-only",
            "-x",
            "c++",
            "-",
        ],
        cwd=tmp_path,
        check=True,
        timeout=15,
        text=True,
        input="\n".join(code),
    )


@pytest.mark.integration
@pytest.mark.skipif(
    not all(
        (gen.BIN / tool).is_file()
        for tool in ("nvcc", "ptxas", "nvdisasm", "x86_64-conda-linux-gnu-g++")
    ),
    reason="offline CUDA 12.8 and host compiler required",
)
def test_tail_cubins_cache_and_manifests(tmp_path):
    cold = build_tail(tmp_path, "launch.json")
    assert (cold["built"], cold["hits"]) == (7, 0)
    before = {r["symbol"]: r for r in cold["kernels"]}
    assert before.keys() == TAIL_SMEM.keys()
    hot = build_tail(tmp_path, "launch.h")
    assert (hot["built"], hot["hits"]) == (0, 7)
    check_tail_launch(tmp_path, hot)

    doc = json.loads(SPECS.read_text())
    variant = doc["sweeps"]["sm86_tail"]["variants"][0]
    variant["ptxas_opt"] = 1
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(doc))
    mixed = build_tail(tmp_path, "mixed.json", "--spec", edited)
    assert (mixed["built"], mixed["hits"]) == (1, 6)
    manifest = load_manifest(
        tmp_path / "mixed.json",
        expected_source_hash=before[variant["name"]]["source_hash"],
    )
    for row in mixed["kernels"]:
        name = row["symbol"]
        changed = name == variant["name"]
        assert row["cache_hit"] != changed
        assert (row["cache_key"] != before[name]["cache_key"]) == changed
        assert select_kernel(manifest, name)["ptxas_opt"] == (1 if changed else 3)
