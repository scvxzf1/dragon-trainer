"""CPU coverage for the Jetfire M2.3 WebUI config and preflight paths."""

from __future__ import annotations

import asyncio
import json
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
from library.training.pp.contract import validate_no_quantization
from library.training.pp.errors import PipelineParallelError
from tests.test_mixed_nf4_preflight_risks import header_checkpoint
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
JETFIRE_VALUES = {
    "base_compute": "w8a8_jetfire",
    "jetfire_mode": "bidirectional_int8",
    "jetfire_scope": "mlp",
    "jetfire_backward_scale": "e8m0",
    "jetfire_stochastic_rounding": True,
    "jetfire_fused_nonlinear": True,
}


def test_jetfire_runtime_base_compute_family_parity():
    model_family_source = (FRONTEND_DOMAIN / "model-family.js").read_text(encoding="utf-8")
    snapshot_source = (FRONTEND_DOMAIN / "model-family-snapshot.generated.js").read_text(
        encoding="utf-8"
    )
    assert "import { FALLBACK_MODEL_FAMILIES } from './model-family-snapshot.generated.js';" in model_family_source
    assert "export { FALLBACK_MODEL_FAMILIES };" in model_family_source
    assert "configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);" in model_family_source

    snapshot_prefix = "export const FALLBACK_MODEL_FAMILIES = Object.freeze("
    assert snapshot_source.count(snapshot_prefix) == 1
    snapshot_body = snapshot_source.split(snapshot_prefix, 1)[1].strip()
    assert snapshot_body.endswith(");")
    snapshot = json.loads(snapshot_body[:-2])
    assert isinstance(snapshot, list) and snapshot
    fallback = {
        item["name"]: set(item["ui_constraints"]["runtime_base_compute"])
        for item in snapshot
    }
    registered = {
        family: spec.quantization.runtime_base_compute
        for family, spec in MODEL_FAMILY_REGISTRY.items()
    }
    assert fallback == registered
    assert {family for family, choices in registered.items() if "w8a8_jetfire" in choices} == {
        "anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image",
    }
    for family in ("z_image", "qwen_image_2_1", "moss_image"):
        assert registered[family] == {"bf16", "w8a8_jetfire", "composable_int8", "w8a8_fp8", "w8a8_mxfp8"}


def test_jetfire_form_surfaces_match_cli_schema():
    catalog = (FRONTEND_DOMAIN / "config-field-catalog.js").read_text(encoding="utf-8")
    labels = (FRONTEND_DOMAIN / "labels-options.js").read_text(encoding="utf-8")
    summaries = (FRONTEND_DOMAIN / "field-help-summary.js").read_text(encoding="utf-8")
    help_resources = (FRONTEND_DOMAIN / "help/resources.js").read_text(encoding="utf-8")
    schema = schema_gate.ensure_schema_populated()
    performance = metadata.get_groups()["groups"]["Performance"]

    for key in JETFIRE_VALUES:
        assert key not in metadata.RETIRED_TOP_LEVEL_CONFIG_FIELDS
        assert key not in metadata.UI_ONLY_CONFIG_FIELDS
        assert key in metadata.FORM_GROUPS["Performance"]
        assert key in performance
        assert metadata.FIELD_HELP[key]["en"].strip()
        assert metadata.FIELD_HELP[key]["ko"].strip()
        assert re.search(rf"^\s*'{key}',", catalog, re.MULTILINE)
        assert re.search(rf"^\s*{key}: '[^']+'", labels, re.MULTILINE)
        help_entry = re.search(rf"^  {key}: \{{\n(.*?)^  \}},", help_resources, re.MULTILINE | re.DOTALL)
        assert help_entry, key
        if key in {"jetfire_stochastic_rounding", "jetfire_fused_nonlinear"}:
            assert schema[key].type == "bool"
            assert schema[key].default is False
            assert not schema[key].choices
        else:
            choices = re.search(rf"^\s*{key}: (\[[^\n]+\]),", labels, re.MULTILINE)
            assert choices, key
            assert tuple(literal_eval(choices[1])) == tuple(schema[key].choices)
            assert tuple(re.findall(r"\{\s*value: '([^']+)'", help_entry[1])) == tuple(schema[key].choices)
        assert re.search(rf'^\s*"{key}": ".+"', summaries, re.MULTILINE)
        if key != "base_compute":
            assert metadata.FIELD_HELP[key]["en"].startswith("[Experimental]")
            assert metadata.FIELD_HELP[key]["ko"].startswith("[실험적]")


def test_web_anima_lora_defaults_to_bf16_and_saves_block_int8(tmp_path, monkeypatch):
    _write_runtime_config_tree(tmp_path)
    _patch_runtime_service_paths(monkeypatch, tmp_path)
    template = "configs/gui-methods/lora.toml"
    (tmp_path / template).write_bytes((Path(__file__).resolve().parents[1] / template).read_bytes())
    assert config_service.load_merged_config("lora", "default").get("base_compute", "bf16") == "bf16"

    destination = "configs/imported/lora.toml"
    ok, message, _ = config_service.save_raw_file(destination, config_service.load_raw_file(template))
    assert ok, message
    assert toml.load(tmp_path / destination).get("base_compute", "bf16") == "bf16"
    ok, message, *_ = config_service.patch_raw_file_values(destination, {"base_compute": "blockint8"})
    assert ok, message
    assert training_service._load_config_file_config(destination)["base_compute"] == "w8a8_jetfire"
    ok, message, *_ = config_service.patch_raw_file_values(destination, {"base_compute": "bf16"})
    assert ok, message
    assert config_service.load_merged_config("lora", "default", "imported")["base_compute"] == "bf16"
    assert training_service._load_config_file_config(destination)["base_compute"] == "bf16"


@pytest.mark.parametrize("imported_alias", [None, "jetfire", "blockint8", "block_int8"])
def test_jetfire_raw_patch_merge_runtime_and_cli_roundtrip(tmp_path, monkeypatch, imported_alias):
    _write_runtime_config_tree(tmp_path)
    _patch_runtime_service_paths(monkeypatch, tmp_path)
    source_rel = "configs/imported/522.toml"
    values = dict(JETFIRE_VALUES)
    if imported_alias:
        with (tmp_path / source_rel).open("a", encoding="utf-8") as source:
            source.write(f'\nbase_compute = "{imported_alias}"\n')
        assert config_service.load_merged_config("522", "default", "imported")["base_compute"] == "w8a8_jetfire"
        assert training_service._load_config_file_config(source_rel)["base_compute"] == "w8a8_jetfire"
        del values["base_compute"]

    async def patch_config():
        app = web.Application()
        config_routes.setup_config_routes(app)
        async with TestClient(TestServer(app)) as client:
            response = await client.patch(
                "/api/config/raw", json={"file": source_rel, "values": values}
            )
            payload = await response.json()
            assert response.status == 200, payload
            return payload

    payload = asyncio.run(patch_config())
    assert set(payload["changed"]) == JETFIRE_VALUES.keys()
    assert not payload["warnings"], payload

    saved = toml.load(tmp_path / source_rel)
    merged = config_service.load_merged_config("522", "default", "imported")
    runtime = training_service._prepare_web_runtime_config(
        "522", "default", "imported", source_config_file=source_rel
    )
    runtime_path = tmp_path / runtime["runtime_config_file"]
    runtime_cfg = toml.load(runtime_path)
    argv = [
        "--method", "522", "--preset", "default", "--methods_subdir", "imported",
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
        assert {key: config.get(key) for key in JETFIRE_VALUES} == JETFIRE_VALUES, stage


def _web_preflight(tmp_path, monkeypatch, *, world_size=1, mixed_nf4=False, **overrides):
    config = {
        "model_family": "krea2_raw",
        "attn_mode": "torch",
        "torch_compile": False,
        "blocks_to_swap": 0,
        **JETFIRE_VALUES,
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
    if mixed_nf4:
        relative_checkpoint = "models/mixed_nf4.safetensors"
        header_checkpoint(tmp_path / relative_checkpoint, family=family)
        selected["pretrained_model_name_or_path"] = relative_checkpoint
        config["pretrained_model_name_or_path"] = str(tmp_path / relative_checkpoint)
    selected_path.write_text(toml.dumps(selected), encoding="utf-8")
    result = config_service.preflight_training_config(
        "lora", "default", "imported",
        config_file="configs/imported/selected.toml", world_size=world_size,
    )
    return config, result


@pytest.mark.parametrize(
    ("family", "base_compute", "mode"),
    [
        ("anima", "w8a8_jetfire", "bidirectional_int8"),
        ("krea2_raw", "w8a8_jetfire", "bidirectional_int8"),
        ("krea2_raw", "jetfire", "forward_int8_backward_bf16"),
        ("anima", "blockint8", "bidirectional_int8"),
        ("krea2_raw", "block_int8", "forward_int8_backward_bf16"),
    ],
)
def test_jetfire_web_preflight_accepts_eager_without_swap(tmp_path, monkeypatch, family, base_compute, mode):
    _, result = _web_preflight(
        tmp_path, monkeypatch, model_family=family, base_compute=base_compute, jetfire_mode=mode,
    )
    assert result["ok"], result["errors"]
    assert not {
        item["key"] for item in result["warnings"]
    }.intersection((*JETFIRE_VALUES, "blocks_to_swap", "torch_compile", "block_swap_transfer_dtype"))


@pytest.mark.parametrize("family", list(MODEL_FAMILY_REGISTRY))
def test_jetfire_web_preflight_accepts_eager_with_native_swap(tmp_path, monkeypatch, family):
    _, result = _web_preflight(
        tmp_path, monkeypatch, model_family=family, blocks_to_swap=2,
        gradient_checkpointing=True, block_swap_transfer_dtype="bf16",
    )
    assert result["ok"], result["errors"]
    assert not {"blocks_to_swap", "block_swap_transfer_dtype"}.intersection(
        item["key"] for item in result["warnings"]
    )


@pytest.mark.parametrize(
    ("overrides", "level", "code"),
    [
        ({"model_family": "z_image", "base_compute": "nf4"}, "error", "z_image_base_compute"),
        ({"model_family": "qwen_image_2_1", "base_compute": "w8a16_convrot"}, "error", "qwen_image_2_1_base_compute"),
        ({"model_family": "moss_image", "base_compute": "w8a8_convrot"}, "error", "moss_image_base_compute"),
        ({"block_swap_transfer_dtype": "int8"}, "error", "jetfire_block_swap_int8_mutex"),
        ({"blocks_to_swap": 2, "block_swap_transfer_dtype": "fp8_e4m3"}, "error", "jetfire_block_swap_fp8_mutex"),
        ({"torch_compile": True}, "warning", "jetfire_torch_compile"),
        ({"dit_triton_fusion": "norm,rope"}, "warning", "dit_triton_fusion_jetfire_fused_overlap"),
        ({"jetfire_mode": "invalid"}, "error", "invalid_jetfire_mode"),
        ({"jetfire_scope": "invalid"}, "error", "invalid_jetfire_scope"),
        ({"jetfire_backward_scale": "invalid"}, "error", "invalid_jetfire_backward_scale"),
        ({"jetfire_stochastic_rounding": "bad"}, "error", "invalid_jetfire_stochastic_rounding"),
        ({"jetfire_fused_nonlinear": "bad"}, "error", "invalid_jetfire_fused_nonlinear"),
        ({"base_compute": "invalid"}, "error", "invalid_base_compute"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_jetfire_web_preflight_severity_and_translation(tmp_path, monkeypatch, overrides, level, code):
    config, result = _web_preflight(tmp_path, monkeypatch, **overrides)
    compat = check_training_compat(config, world_size=1, cuda_available=False)
    issues = compat.errors if level == "error" else compat.warnings
    issue = next(issue for issue in issues if issue.code == code)
    translated = STATIC_COMPAT_MESSAGES_ZH[code]

    assert re.search(r"[\u4e00-\u9fff]", translated), code
    assert translated != issue.message
    assert {"level": level, "key": issue.key, "message": translated} in result["checks"]
    assert result["ok"] == (level == "warning"), result["errors"]
    if code == "invalid_base_compute":
        assert "w8a8_jetfire、jetfire" in translated


def test_jetfire_is_rejected_by_pp_v0():
    validate_no_quantization({"base_compute": "bf16"})
    with pytest.raises(PipelineParallelError, match="base_compute=w8a8_jetfire") as exc:
        validate_no_quantization(JETFIRE_VALUES)
    assert exc.value.code == "pp_quantization_unsupported"
