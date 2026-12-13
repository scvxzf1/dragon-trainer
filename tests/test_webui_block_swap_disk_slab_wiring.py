"""CPU coverage for disk-backed block-swap slab CLI, WebUI, and preflight wiring."""

from __future__ import annotations

import asyncio
import re
from ast import literal_eval
from pathlib import Path

import pytest
import toml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from library.config.io import read_config_from_file
from library.models.family_registry import MODEL_FAMILY_REGISTRY
from library.training.cli_args import setup_parser
from library.training.compat_matrix import check_training_compat
from tests.training_resume_test_support import (
    _patch_runtime_service_paths,
    _write_runtime_config_tree,
)
from tests.web_config_test_support import _write_selected_checkpoint_preflight_config
from web.routes import config as config_routes
from web.services import config_service, training_service
from web.services.config import metadata, schema_gate
from web.services.config.compat_messages_zh import STATIC_COMPAT_MESSAGES_ZH

FRONTEND_DOMAIN = (
    Path(__file__).resolve().parents[1]
    / "web/frontend-next/src/features/training-config/domain"
)
DISK_SLAB_KEYS = (
    "block_swap_disk_slab_dir",
    "block_swap_disk_ring_size",
    "block_swap_disk_evict_page_cache",
)
DISK_SLAB_VALUES = {
    "block_swap_disk_slab_dir": "/mnt/nvme/slab_tmp",
    "block_swap_disk_ring_size": 3,
    "block_swap_disk_evict_page_cache": True,
}


def test_disk_slab_form_surfaces_match_cli_schema():
    catalog = (FRONTEND_DOMAIN / "config-field-catalog.js").read_text(encoding="utf-8")
    labels = (FRONTEND_DOMAIN / "labels-options.js").read_text(encoding="utf-8")
    defaults = (FRONTEND_DOMAIN / "defaults.js").read_text(encoding="utf-8")
    summaries = (FRONTEND_DOMAIN / "field-help-summary.js").read_text(encoding="utf-8")
    help_resources = (FRONTEND_DOMAIN / "help/resources.js").read_text(encoding="utf-8")
    schema = schema_gate.ensure_schema_populated()
    performance = metadata.get_groups()["groups"]["Performance"]

    assert schema["block_swap_disk_slab_dir"].type == "str"
    assert schema["block_swap_disk_slab_dir"].default == ""
    assert schema["block_swap_disk_ring_size"].type == "int"
    assert schema["block_swap_disk_ring_size"].default is None
    assert schema["block_swap_disk_evict_page_cache"].type == "bool"
    assert schema["block_swap_disk_evict_page_cache"].default is None

    for key in DISK_SLAB_KEYS:
        assert key not in metadata.RETIRED_TOP_LEVEL_CONFIG_FIELDS
        assert key not in metadata.UI_ONLY_CONFIG_FIELDS
        assert key not in metadata.BASIC_FIELDS
        assert key in metadata.FORM_GROUPS["Performance"]
        assert key in performance
        assert metadata.FIELD_HELP[key]["en"].startswith("[Experimental]")
        assert metadata.FIELD_HELP[key]["ko"].startswith("[실험적]")
        assert re.search(rf"^\s*'{key}',", catalog, re.MULTILINE)
        assert re.search(rf"^\s*{key}: '[^']+'", labels, re.MULTILINE)
        assert re.search(rf"^\s*{key}: ", defaults, re.MULTILINE)
        assert re.search(rf"^  {key}: \{{", help_resources, re.MULTILINE)
        assert re.search(rf'^\s*"{key}": ".+"', summaries, re.MULTILINE)

    ring_opts = re.search(r"^\s*block_swap_disk_ring_size: (\[[^\n]+\]),", labels, re.MULTILINE)
    assert ring_opts is not None
    assert literal_eval(ring_opts[1]) == [2, 3, 4]


def test_disk_slab_raw_patch_merge_runtime_and_cli_roundtrip(tmp_path, monkeypatch):
    _write_runtime_config_tree(tmp_path)
    _patch_runtime_service_paths(monkeypatch, tmp_path)
    source_rel = "configs/imported/disk_slab_test.toml"
    (tmp_path / source_rel).write_text('model_family = "anima"\n', encoding="utf-8")

    async def patch_config():
        app = web.Application()
        config_routes.setup_config_routes(app)
        async with TestClient(TestServer(app)) as client:
            response = await client.patch(
                "/api/config/raw",
                json={"file": source_rel, "values": dict(DISK_SLAB_VALUES)},
            )
            payload = await response.json()
            assert response.status == 200, payload
            return payload

    payload = asyncio.run(patch_config())
    assert set(payload["changed"]) == set(DISK_SLAB_KEYS)
    assert not payload["warnings"], payload

    saved = toml.load(tmp_path / source_rel)
    merged = config_service.load_merged_config("disk_slab_test", "default", "imported")
    runtime = training_service._prepare_web_runtime_config(
        "disk_slab_test", "default", "imported", source_config_file=source_rel
    )
    runtime_path = tmp_path / runtime["runtime_config_file"]
    runtime_cfg = toml.load(runtime_path)
    argv = [
        "--method", "disk_slab_test", "--preset", "default", "--methods_subdir", "imported",
        "--config_file", str(runtime_path), "--no-config-snapshot",
    ]
    parser = setup_parser()
    parsed = read_config_from_file(parser.parse_args(argv), parser, argv=argv)

    for stage, config in (
        ("saved TOML", saved),
        ("merged config", merged),
        ("runtime TOML", runtime_cfg),
        ("CLI args", vars(parsed)),
    ):
        assert {key: config.get(key) for key in DISK_SLAB_KEYS} == DISK_SLAB_VALUES, stage


def _web_preflight(tmp_path, monkeypatch, **overrides):
    config = {
        "model_family": "anima",
        "attn_mode": "torch",
        "torch_compile": False,
        "blocks_to_swap": 4,
        "gradient_checkpointing": True,
        "block_swap_restore_mode": "slab",
        "block_swap_transfer_dtype": "bf16",
        **DISK_SLAB_VALUES,
        **overrides,
    }
    _write_selected_checkpoint_preflight_config(tmp_path, monkeypatch, [])
    selected_path = tmp_path / "configs" / "imported" / "selected.toml"
    selected = {**toml.load(selected_path), **config}
    family = selected["model_family"]
    if family in {"moss_image", "z_image"}:
        model_root = tmp_path / "models" / family
        for component in ("transformer", "text_encoder", "vae"):
            component_dir = model_root / component
            component_dir.mkdir(parents=True)
            (component_dir / "config.json").write_text("{}", encoding="utf-8")
            (component_dir / "model.safetensors").touch()
        tokenizer = model_root / "tokenizer"
        tokenizer.mkdir()
        for name in ("tokenizer_config.json", "tokenizer.json"):
            (tokenizer / name).write_text("{}", encoding="utf-8")
        selected.update(pretrained_model_name_or_path=str(model_root), qwen3=str(model_root), vae=str(model_root))
    selected_path.write_text(toml.dumps(selected), encoding="utf-8")
    result = config_service.preflight_training_config(
        "lora", "default", "imported",
        config_file="configs/imported/selected.toml", world_size=1,
    )
    return config, result


@pytest.mark.parametrize("family", list(MODEL_FAMILY_REGISTRY))
def test_disk_slab_web_preflight_allows_all_families_with_warning(tmp_path, monkeypatch, family):
    _, result = _web_preflight(tmp_path, monkeypatch, model_family=family)
    assert result["ok"], result["errors"]
    assert {
        "level": "warning",
        "key": "block_swap_disk_slab_dir",
        "message": STATIC_COMPAT_MESSAGES_ZH["block_swap_disk_slab_experimental"],
    } in result["checks"]


@pytest.mark.parametrize(
    ("overrides", "level", "code"),
    [
        ({"block_swap_disk_slab_dir": "/mnt/nvme/../bad"}, "error", "invalid_block_swap_disk_slab_dir"),
        ({"block_swap_disk_ring_size": 1}, "error", "invalid_block_swap_disk_ring_size"),
        ({"block_swap_disk_evict_page_cache": "bad"}, "error", "invalid_block_swap_disk_evict_page_cache"),
        ({"block_swap_restore_mode": "foreach"}, "error", "block_swap_disk_slab_restore_mode"),
        ({"block_swap_transfer_dtype": "int8"}, "error", "block_swap_disk_slab_transfer_dtype"),
        ({"blocks_to_swap": 0}, "warning", "block_swap_disk_slab_ignored"),
        ({"base_compute": "w8a8_jetfire"}, "warning", "block_swap_disk_slab_non_bf16_base"),
        ({}, "warning", "block_swap_disk_slab_experimental"),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_disk_slab_web_preflight_translations(tmp_path, monkeypatch, overrides, level, code):
    config, result = _web_preflight(tmp_path, monkeypatch, **overrides)
    compat = check_training_compat(config, world_size=1, cuda_available=False)
    issues = compat.errors if level == "error" else compat.warnings
    issue = next(item for item in issues if item.code == code)
    translated = STATIC_COMPAT_MESSAGES_ZH[code]

    assert re.search(r"[\u4e00-\u9fff]", translated), code
    assert translated != issue.message
    assert {"level": level, "key": issue.key, "message": translated} in result["checks"]
    assert result["ok"] == (level == "warning"), result["errors"]
