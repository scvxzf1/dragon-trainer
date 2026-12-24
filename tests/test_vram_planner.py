"""Focused CPU tests for P1-1 five-family VRAM budget planner, CLI, and REST route."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from library.models.family_registry import get_model_family_spec
from library.training.compat_matrix import check_training_compat
from library.training.vram_planner import parse_sm_capability, plan_vram_profiles
import tasks as tasks_mod
from web.routes.config import setup_config_routes


ALL_FAMILIES = ("anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image")


@pytest.mark.parametrize("family", ALL_FAMILIES)
@pytest.mark.parametrize("vram_gib", [12, 16, 20, 24])
def test_all_five_families_ampere_pass_compat_matrix(family, vram_gib):
    plan = plan_vram_profiles(
        model_family=family,
        vram_gib=vram_gib,
        sm=(8, 6),
        resolution=1024,
        batch_size=1,
        lora_rank=16,
        top_k=3,
    )
    recs = plan["recommendations"]
    assert len(recs) >= 1
    max_swap = get_model_family_spec(family).topology.default_num_blocks - 2
    for rec in recs:
        patch = dict(rec["config_patch"])
        assert 0 <= patch["blocks_to_swap"] <= max_swap
        compat = check_training_compat(
            patch,
            world_size=1,
            cuda_available=True,
            device_capability=(8, 6),
            selected_device_capabilities=((8, 6),),
        )
        assert compat.ok, f"{family}@{vram_gib}G failed compat: {[e.message for e in compat.errors]}"


@pytest.mark.parametrize("family", ALL_FAMILIES)
@pytest.mark.parametrize("prefer_eager", [False, True])
def test_jetfire_nonlinear_recommendation(family, prefer_eager):
    plan = plan_vram_profiles(
        model_family=family, vram_gib=24, sm=(8, 6), top_k=8, prefer_eager=prefer_eager,
    )
    patch = next(r["config_patch"] for r in plan["recommendations"] if r["quant_mode"] == "w8a8_jetfire")
    assert patch["dit_triton_fusion"] == ("auto" if prefer_eager and family != "moss_image" else "off")
    assert patch["torch_compile"] is False
    assert patch["jetfire_fused_nonlinear"] is (family not in {"anima", "z_image"} or not prefer_eager)


def test_ga102_20gb_calibration_matches_observed_profiles():
    anima = plan_vram_profiles(model_family="anima", vram_gib=20, sm=(8, 6), top_k=5)
    assert any(r["fits_vram"] and r["config_patch"]["blocks_to_swap"] == 0 for r in anima["recommendations"])

    krea = plan_vram_profiles(
        model_family="krea2_raw",
        vram_gib=20,
        sm=(8, 6),
        include_prequantized=True,
        top_k=8,
    )
    by_quant = {r["quant_mode"]: r for r in krea["recommendations"]}
    assert by_quant["bf16"]["config_patch"]["blocks_to_swap"] > 0
    assert by_quant["w8a8_jetfire"]["config_patch"]["blocks_to_swap"] == 0
    assert by_quant["qtip_4bit"]["config_patch"]["blocks_to_swap"] == 0

    moss = plan_vram_profiles(model_family="moss_image", vram_gib=20, sm=(8, 6), top_k=5)
    for rec in moss["recommendations"]:
        assert rec["config_patch"]["attn_mode"] == "torch"
        assert rec["config_patch"]["torch_compile"] is False

    qwen_t2i = plan_vram_profiles(model_family="qwen_image_2_1", vram_gib=20, sm=(8, 6), task="t2i", top_k=5)
    qwen_edit = plan_vram_profiles(model_family="qwen_image_2_1", vram_gib=20, sm=(8, 6), task="edit", top_k=5)
    t2i_bf16 = next(r for r in qwen_t2i["recommendations"] if r["id"] == "bf16_eager_balanced")
    edit_bf16 = next(r for r in qwen_edit["recommendations"] if r["id"] == "bf16_eager_balanced")
    assert edit_bf16["breakdown"]["activations_and_state_gib"] > t2i_bf16["breakdown"]["activations_and_state_gib"]


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_pre_ampere_sm70_avoids_bf16_only_paths_and_passes_compat(family):
    plan = plan_vram_profiles(
        model_family=family,
        vram_gib=16,
        sm=(7, 0),
        include_experimental=True,
        top_k=5,
    )
    assert len(plan["recommendations"]) >= 1
    assert plan["hardware"]["supports_bf16"] is False
    for rec in plan["recommendations"]:
        patch = dict(rec["config_patch"])
        assert patch["base_compute"] != "w8a8_jetfire"
        assert rec["prequantized_format"] is None
        compat = check_training_compat(
            patch,
            world_size=1,
            cuda_available=True,
            device_capability=(7, 0),
            selected_device_capabilities=((7, 0),),
        )
        assert compat.ok, f"sm70 {family} failed compat: {[e.message for e in compat.errors]}"


def test_fail_closed_validation_and_sm_parsing():
    assert parse_sm_capability("8.6") == (8, 6)
    assert parse_sm_capability("sm70") == (7, 0)
    assert parse_sm_capability("89") == (8, 9)

    with pytest.raises(ValueError):
        plan_vram_profiles(model_family="unknown_family", vram_gib=20)
    with pytest.raises(ValueError):
        plan_vram_profiles(model_family="anima", vram_gib=0)
    with pytest.raises(ValueError):
        plan_vram_profiles(model_family="anima", vram_gib=-4)
    with pytest.raises(ValueError):
        plan_vram_profiles(model_family="anima", vram_gib=20, sm="invalid_sm")
    with pytest.raises(ValueError):
        plan_vram_profiles(model_family="qwen_image_2_1", vram_gib=20, task="bogus")


def test_cli_plan_vram_json_and_tasks_registration():
    assert "plan-vram" in tasks_mod.COMMANDS
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/plan_vram.py",
            "--model_family",
            "krea2_raw",
            "--vram_gb",
            "20",
            "--sm",
            "8.6",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    payload = json.loads(proc.stdout)
    assert payload["model_family"] == "krea2_raw"
    assert len(payload["recommendations"]) >= 1

    tasks_proc = subprocess.run(
        [
            sys.executable,
            "tasks.py",
            "plan-vram",
            "--",
            "--model_family",
            "krea2_raw",
            "--vram_gb",
            "20",
            "--sm",
            "8.6",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    tasks_payload = json.loads(tasks_proc.stdout)
    assert tasks_payload["model_family"] == "krea2_raw"


def test_web_vram_plan_route_contracts():
    async def exercise():
        app = web.Application()
        setup_config_routes(app)
        async with TestClient(TestServer(app)) as client:
            ok_resp = await client.post(
                "/api/config/vram-plan",
                json={"model_family": "moss_image", "vram_gib": 20, "sm": "8.6", "top_k": 3},
            )
            assert ok_resp.status == 200
            ok_data = await ok_resp.json()
            assert ok_data["ok"] is True
            assert ok_data["model_family"] == "moss_image"
            assert len(ok_data["recommendations"]) >= 1

            bad_family = await client.post(
                "/api/config/vram-plan",
                json={"model_family": "no_such_model", "vram_gib": 20, "sm": "8.6"},
            )
            assert bad_family.status == 400
            bad_family_data = await bad_family.json()
            assert bad_family_data["ok"] is False

            bad_vram = await client.post(
                "/api/config/vram-plan",
                json={"model_family": "anima", "vram_gib": -1, "sm": "8.6"},
            )
            assert bad_vram.status == 400

    asyncio.run(exercise())
