"""Focused CPU & security tests for P1-2 five-family cache governance."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace
import zipfile

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from library.datasets.cache_governance import (
    apply_cache_cleanup_plan,
    audit_cache_directory,
    build_cache_cleanup_plan,
    classify_sidecar_filename,
)
import tasks as tasks_mod
from web.routes.data_management import setup_data_management_routes
from web.services import data_management_service as dm_mod
from web.services.data_management_service import DataManagementService


def _write_safetensors(path: Path, metadata: dict[str, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    encoded = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded)


def _write_npz(path: Path, *, corrupt: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if corrupt:
        path.write_bytes(b"not-a-zip")
        return
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("latents.npy", b"\x93NUMPY\x01\x00")


def test_five_family_sidecar_classification_and_shared_anima_latent():
    assert classify_sidecar_filename("cat_1024x1024_anima.npz")["owner_families"] == ("anima", "krea2_raw")
    assert classify_sidecar_filename("cat_1024x1024_z_image.npz")["primary_family"] == "z_image"
    assert classify_sidecar_filename("cat_1024x1024_qwen_image_2_1.npz")["primary_family"] == "qwen_image_2_1"
    assert classify_sidecar_filename("cat_1024x1024_moss_image.npz")["primary_family"] == "moss_image"
    assert classify_sidecar_filename("_anima_uncond_te.safetensors")["is_global"] is True
    assert classify_sidecar_filename("cat_krea2_te.safetensors")["owner_families"] == ("krea2_raw",)
    assert classify_sidecar_filename("cat_z_image_te.safetensors")["owner_families"] == ("z_image",)
    assert classify_sidecar_filename("cat_qwen_image_2_1_te.safetensors")["owner_families"] == ("qwen_image_2_1",)
    assert classify_sidecar_filename("cat_moss_image_te_nf4.safetensors")["moss_quant"] == "nf4"
    assert classify_sidecar_filename("cat_moss_image_te_bf16.safetensors")["moss_quant"] == "bf16"
    assert classify_sidecar_filename("cat_anima_pe_spatial.safetensors")["kind"] == "pe"

    for non_cache in ("cat.png", "cat.jpg", "cat.txt", "dataset.toml", "adapter-step00100.safetensors", "meta.json"):
        assert classify_sidecar_filename(non_cache) is None


def test_krea2_shares_anima_latent_while_other_families_mark_foreign(tmp_path: Path):
    cache = tmp_path / "cache"
    _write_npz(cache / "img_1024x1024_anima.npz")
    _write_safetensors(cache / "img_krea2_te.safetensors")
    _write_safetensors(cache / "img_anima_te.safetensors")

    krea_audit = audit_cache_directory(cache, active_family="krea2_raw")
    by_path_krea = {item["path"]: item["status"] for item in krea_audit["items"]}
    assert by_path_krea["img_1024x1024_anima.npz"] == "valid_active"
    assert by_path_krea["img_krea2_te.safetensors"] == "valid_active"
    assert by_path_krea["img_anima_te.safetensors"] == "foreign_family"

    z_audit = audit_cache_directory(cache, active_family="z_image")
    assert all(item["status"] == "foreign_family" for item in z_audit["items"])


def test_moss_te_schema_drift_corrupt_headers_and_nested_orphans(tmp_path: Path):
    images = tmp_path / "images"
    cache = tmp_path / "cache"
    (images / "sub").mkdir(parents=True)
    (images / "sub" / "keep.png").write_bytes(b"png")

    _write_npz(cache / "sub" / "keep_1024x1024_moss_image.npz")
    _write_safetensors(
        cache / "sub" / "keep_moss_image_te_nf4.safetensors",
        {"quantization": "nf4", "max_text_tokens": "4096"},
    )
    _write_safetensors(
        cache / "sub" / "keep_moss_image_te_bf16.safetensors",
        {"quantization": "bf16", "max_text_tokens": "4096"},
    )
    _write_npz(cache / "sub" / "corrupt_1024x1024_moss_image.npz", corrupt=True)
    (images / "sub" / "corrupt.png").write_bytes(b"png")
    _write_npz(cache / "sub" / "gone_1024x1024_moss_image.npz")

    audit = audit_cache_directory(
        cache,
        active_family="moss_image",
        image_dir=images,
        moss_te_quantization="nf4",
        moss_max_token_length=4096,
    )
    statuses = {item["path"]: item["status"] for item in audit["items"]}
    assert statuses["sub/keep_1024x1024_moss_image.npz"] == "valid_active"
    assert statuses["sub/keep_moss_image_te_nf4.safetensors"] == "valid_active"
    assert statuses["sub/keep_moss_image_te_bf16.safetensors"] == "schema_drifted"
    assert statuses["sub/corrupt_1024x1024_moss_image.npz"] == "schema_drifted"
    assert statuses["sub/gone_1024x1024_moss_image.npz"] == "orphan_no_image"

    # Changing expected token cap flags the 4096 TE cache as drifted.
    cap_audit = audit_cache_directory(
        cache,
        active_family="moss_image",
        image_dir=images,
        moss_te_quantization="nf4",
        moss_max_token_length=2048,
    )
    cap_statuses = {item["path"]: item["status"] for item in cap_audit["items"]}
    assert cap_statuses["sub/keep_moss_image_te_nf4.safetensors"] == "schema_drifted"


def test_global_uncond_preserved_and_safety_guards_enforced(tmp_path: Path):
    images = tmp_path / "images"
    cache = tmp_path / "cache"
    outside = tmp_path / "outside_secret.safetensors"
    images.mkdir()
    cache.mkdir()
    (images / "a.png").write_bytes(b"img")
    (cache / "a.png").write_bytes(b"raw_image_must_stay")
    (cache / "a.txt").write_text("caption_must_stay", encoding="utf-8")
    outside.write_bytes(b"secret")
    (cache / "link_anima_te.safetensors").symlink_to(outside)

    _write_safetensors(cache / "_anima_uncond_te.safetensors", {})
    _write_safetensors(cache / "a_anima_te.safetensors", {})
    _write_safetensors(cache / "orphan_anima_te.safetensors", {})

    audit = audit_cache_directory(cache, active_family="anima", image_dir=images)
    statuses = {item["path"]: item["status"] for item in audit["items"]}
    assert statuses["_anima_uncond_te.safetensors"] == "valid_active"
    assert statuses["a_anima_te.safetensors"] == "valid_active"
    assert statuses["orphan_anima_te.safetensors"] == "orphan_no_image"
    assert "link_anima_te.safetensors" not in statuses

    with pytest.raises(ValueError, match="invalid cleanup category"):
        build_cache_cleanup_plan(cache, active_family="anima", image_dir=images, categories=["valid_active"])

    plan = build_cache_cleanup_plan(cache, active_family="anima", image_dir=images, categories=["orphan_no_image"])
    assert plan["expected_items"] == ["orphan_anima_te.safetensors"]

    # Mutate planned file to test TOCTOU plan_revision rejection
    _write_safetensors(cache / "orphan_anima_te.safetensors", {"extra": "changed"})
    with pytest.raises(ValueError, match="plan_revision mismatch"):
        apply_cache_cleanup_plan(
            cache,
            active_family="anima",
            categories=["orphan_no_image"],
            plan_revision=plan["plan_revision"],
            expected_items=plan["expected_items"],
            image_dir=images,
            confirmed=True,
        )
    assert (cache / "orphan_anima_te.safetensors").exists()

    # Fresh plan applies cleanly and never touches raw/caption/valid/symlink
    fresh_plan = build_cache_cleanup_plan(cache, active_family="anima", image_dir=images, categories=["orphan_no_image"])
    applied = apply_cache_cleanup_plan(
        cache,
        active_family="anima",
        categories=["orphan_no_image"],
        plan_revision=fresh_plan["plan_revision"],
        expected_items=fresh_plan["expected_items"],
        image_dir=images,
        confirmed=True,
    )
    assert applied["deleted_paths"] == ["orphan_anima_te.safetensors"]
    assert not (cache / "orphan_anima_te.safetensors").exists()
    assert (cache / "_anima_uncond_te.safetensors").exists()
    assert (cache / "a_anima_te.safetensors").exists()
    assert (cache / "a.png").exists()
    assert (cache / "a.txt").exists()
    assert outside.exists()


def test_web_cache_governance_routes_respect_read_only_and_active_leases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    project = tmp_path / "project"
    runs = project / "output" / "runs"
    raw_images = project / "image_dataset"
    post = project / "post_image_dataset"
    for d in (runs, raw_images, post):
        d.mkdir(parents=True)

    (raw_images / "keep.png").write_bytes(b"img")
    _write_safetensors(raw_images / "keep_krea2_te.safetensors")
    _write_safetensors(post / "keep_anima_te.safetensors")
    _write_safetensors(post / "stale_krea2_te.safetensors")

    monkeypatch.setattr(DataManagementService, "_project_root", staticmethod(lambda: project.resolve()))
    monkeypatch.setattr(dm_mod.settings_service, "resolve_output_root", lambda: runs)
    monkeypatch.setattr(dm_mod, "get_configs_root", lambda: project / "configs")
    monkeypatch.setattr(dm_mod, "get_training_history_root", lambda: project / "history")
    monkeypatch.setattr(dm_mod, "get_training_queue_root", lambda: project / "queue")

    async def exercise():
        app = web.Application()
        app["training_service"] = SimpleNamespace(
            status="idle",
            current_task_dir=None,
            current_output_dir="",
            current_runtime_info={},
            _queue={"items": []},
        )
        app["image_test_service"] = None
        app["tagging_service"] = None
        setup_data_management_routes(app)

        async with TestClient(TestServer(app)) as client:
            audit_resp = await client.post(
                "/api/data-management/cache-audit",
                json={"root_id": "postprocessed-dataset", "model_family": "anima"},
            )
            assert audit_resp.status == 200
            audit_data = await audit_resp.json()
            assert audit_data["by_status"]["valid_active"]["count"] == 1
            assert audit_data["by_status"]["foreign_family"]["count"] == 1

            ro_preview = await client.post(
                "/api/data-management/cache-cleanup/preview",
                json={
                    "root_id": "image-dataset",
                    "model_family": "anima",
                    "categories": ["foreign_family"],
                },
            )
            assert ro_preview.status == 403

            preview_resp = await client.post(
                "/api/data-management/cache-cleanup/preview",
                json={
                    "root_id": "postprocessed-dataset",
                    "model_family": "anima",
                    "categories": ["foreign_family"],
                },
            )
            assert preview_resp.status == 200
            preview_data = await preview_resp.json()
            assert preview_data["expected_items"] == ["stale_krea2_te.safetensors"]

            unconfirmed = await client.post(
                "/api/data-management/cache-cleanup",
                json={
                    "root_id": "postprocessed-dataset",
                    "model_family": "anima",
                    "categories": ["foreign_family"],
                    "expected_items": preview_data["expected_items"],
                    "plan_revision": preview_data["plan_revision"],
                    "confirmed": False,
                },
            )
            assert unconfirmed.status == 400

            # Active training status must block dataset cache cleanup (409)
            app["training_service"].status = "running"
            blocked = await client.post(
                "/api/data-management/cache-cleanup",
                json={
                    "root_id": "postprocessed-dataset",
                    "model_family": "anima",
                    "categories": ["foreign_family"],
                    "expected_items": preview_data["expected_items"],
                    "plan_revision": preview_data["plan_revision"],
                    "confirmed": True,
                },
            )
            assert blocked.status == 409
            app["training_service"].status = "idle"

            clean_ok = await client.post(
                "/api/data-management/cache-cleanup",
                json={
                    "root_id": "postprocessed-dataset",
                    "model_family": "anima",
                    "categories": ["foreign_family"],
                    "expected_items": preview_data["expected_items"],
                    "plan_revision": preview_data["plan_revision"],
                    "confirmed": True,
                },
            )
            assert clean_ok.status == 200
            clean_data = await clean_ok.json()
            assert clean_data["deleted_paths"] == ["stale_krea2_te.safetensors"]
            assert not (post / "stale_krea2_te.safetensors").exists()
            assert (post / "keep_anima_te.safetensors").exists()
            assert (raw_images / "keep.png").exists()

    asyncio.run(exercise())


def test_cli_cache_audit_and_tasks_registration(tmp_path: Path):
    assert "cache-audit" in tasks_mod.COMMANDS
    cache = tmp_path / "cache"
    _write_npz(cache / "a_1024x1024_moss_image.npz")
    _write_safetensors(cache / "a_moss_image_te_bf16.safetensors", {"quantization": "bf16"})
    _write_safetensors(cache / "a_anima_te.safetensors")

    audit_proc = subprocess.run(
        [
            sys.executable,
            "scripts/cache_audit.py",
            "--cache_dir",
            str(cache),
            "--model_family",
            "moss_image",
            "--moss_te_quantization",
            "nf4",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    audit_payload = json.loads(audit_proc.stdout)
    assert audit_payload["by_status"]["valid_active"]["count"] == 1
    assert audit_payload["by_status"]["schema_drifted"]["count"] == 1
    assert audit_payload["by_status"]["foreign_family"]["count"] == 1

    plan_proc = subprocess.run(
        [
            sys.executable,
            "scripts/cache_audit.py",
            "--cache_dir",
            str(cache),
            "--model_family",
            "moss_image",
            "--plan_cleanup",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    plan_payload = json.loads(plan_proc.stdout)
    assert plan_payload["plan_revision"].startswith("cache-v1:")
    assert plan_payload["delete_count"] == 2

    tasks_proc = subprocess.run(
        [
            sys.executable,
            "tasks.py",
            "cache-audit",
            "--",
            "--cache_dir",
            str(cache),
            "--model_family",
            "moss_image",
            "--moss_te_quantization",
            "nf4",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    tasks_payload = json.loads(tasks_proc.stdout)
    assert tasks_payload["by_status"]["valid_active"]["count"] == 1
