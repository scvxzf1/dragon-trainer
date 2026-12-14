from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from library.models.family_registry import MODEL_FAMILY_REGISTRY
from library.quantization.base_export import (
    build_converter_argv,
    estimate_output_bytes,
    get_base_quant_catalog,
    suggest_output_filename,
    validate_base_quant_request,
)
from library.quantization.policy import FAMILIES
from scripts.quantization.convert_mixed_nf4 import convert


def _source(path: Path, family="krea2_raw"):
    root, mlp, names = FAMILIES[family]
    state = {}
    for name in names:
        state[f"{root}.0.{mlp}.{name}.weight"] = torch.randn(64, 64, dtype=torch.bfloat16)
    state[f"{root}.0.attn.weight"] = torch.randn(64, 64, dtype=torch.bfloat16)
    if family == "qwen_image_2_1":
        state["tiny.weight"] = torch.randn(64, 64, dtype=torch.bfloat16)
    save_file(state, str(path))
    return path


def _tiny_model(family="krea2_raw"):
    root, mlp, names = FAMILIES[family]
    model = torch.nn.Module()
    block = torch.nn.Module()
    feed_forward = torch.nn.Module()
    for name in names:
        setattr(feed_forward, name, torch.nn.Linear(64, 64, dtype=torch.bfloat16))
    setattr(block, mlp, feed_forward)
    block.attn = torch.nn.Linear(64, 64, dtype=torch.bfloat16)
    blocks = torch.nn.ModuleList([block])
    setattr(model, root, blocks)
    if family == "qwen_image_2_1":
        model.tiny = torch.nn.Linear(64, 64, dtype=torch.bfloat16)
    return model


def test_catalog_tracks_runtime_registry():
    catalog = get_base_quant_catalog()
    formats = {item["id"]: item for item in catalog["formats"]}
    assert formats["qtip_1mad"]["supported_families"] == ["krea2_raw", "moss_image", "qwen_image_2_1", "z_image"]
    assert "moss_image" not in formats["mixed_nf4"]["supported_families"]
    assert catalog["families"] == [
        {"id": key, "label": MODEL_FAMILY_REGISTRY[key].display_name}
        for key in MODEL_FAMILY_REGISTRY
    ]
    for preset in sum((item["presets"] for item in formats.values()), []):
        assert preset["description"]
    assert all("requires_hessian_dir" not in p["params"] for p in formats["qtip_1mad"]["presets"])


@pytest.mark.parametrize("params", [
    {"seed": True}, {"seed": 1.0}, {"score_device": "cuda:-1"},
    {"quantize_device": "cuda:x"}, {"keep_bf16_ratio": True},
    {"keep_bf16_ratio": 1.0},
])
def test_qtip_validation_fails_closed(params):
    with pytest.raises(ValueError):
        validate_base_quant_request(
            fmt="qtip_1mad", action="plan", family="krea2_raw",
            source="source.safetensors", output=None, params=params,
        )


def test_filename_estimate_and_argv():
    assert suggest_output_filename("model.safetensors", fmt="mixed_nf4", family="krea2_raw") == "model_nf4_main_mlp.safetensors"
    assert estimate_output_bytes(100, fmt="mixed_nf4") == 64 * 1024 * 1024
    argv = build_converter_argv(fmt="mixed_nf4", action="plan", family="krea2_raw", source="in.safetensors", output=None, params={"policy": "main-mlp"})
    assert argv[:3] == ["scripts/quantization/convert_mixed_nf4.py", "--family", "krea2_raw"]
    assert "--plan-only" in argv and "--policy" in argv


@pytest.mark.parametrize("policy,family", [("main-mlp", "krea2_raw"), ("all-linear", "qwen_image_2_1")])
def test_static_plan_does_not_load_model_or_write_output(tmp_path, monkeypatch, policy, family):
    source = _source(tmp_path / "source.safetensors", family)
    monkeypatch.setattr("scripts.quantization.convert_mixed_nf4._load_source_model", lambda *a: _tiny_model(family))
    report_path = tmp_path / "report.json"
    report = convert(family=family, source=source, policy=policy, plan_only=True, report_json=report_path)
    assert report["quantized_count"] == len(report["quantized_modules"]) > 0
    assert report["kept_bf16_count"] == len(report["kept_bf16_modules"])
    assert report_path.exists() and json.loads(report_path.read_text()) == report


def test_aqlora_plan_uses_synthetic_weights(tmp_path):
    source = _source(tmp_path / "source.safetensors")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("scripts.quantization.convert_mixed_nf4._load_source_model", lambda *args: _tiny_model())
    try:
        report = convert(family="krea2_raw", source=source, policy="aqlora", plan_only=True, keep_bf16_ratio=0.25)
    except ImportError as exc:
        pytest.skip(f"AQLoRA optional dependency unavailable: {exc}")
    finally:
        monkeypatch.undo()
    assert report["candidate_count"] == report["quantized_count"] + report["kept_bf16_count"]
    assert report["keep_bf16_ratio"] == 0.25


def test_task_cli_catalog_and_mixed_help():
    root = Path(__file__).resolve().parents[1]
    catalog = subprocess.run([sys.executable, "tasks.py", "convert-base", "--", "--print-catalog"], cwd=root, check=True, capture_output=True, text=True)
    catalog_json = next(line for line in catalog.stdout.splitlines() if line.startswith("{"))
    assert json.loads(catalog_json)["formats"]
    help_result = subprocess.run([sys.executable, "tasks.py", "convert-mixed-nf4", "--", "--help"], cwd=root, check=True, capture_output=True, text=True)
    assert "--plan-only" in help_result.stdout
