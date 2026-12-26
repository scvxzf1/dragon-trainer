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
    build_hessian_collector_argv,
    estimate_hessian_bytes,
    estimate_output_bytes,
    get_base_quant_catalog,
    suggest_hessian_dirname,
    suggest_output_filename,
    validate_base_quant_request,
)
from library.quantization.policy import FAMILIES
from scripts.quantization.convert_mixed_nf4 import convert, verify


def _source(path: Path, family="krea2_raw", *, packed_qwen=False):
    root, mlp, names = FAMILIES[family]
    state = {}
    if packed_qwen and family == "qwen_image_2_1":
        state[f"{root}.0.{mlp}.gate_up.weight"] = torch.randn(128, 64, dtype=torch.bfloat16)
        state[f"{root}.0.{mlp}.out.weight"] = torch.randn(64, 64, dtype=torch.bfloat16)
    else:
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
    assert "moss_image" in formats["mixed_nf4"]["supported_families"]
    assert catalog["families"] == [
        {"id": key, "label": MODEL_FAMILY_REGISTRY[key].display_name}
        for key in MODEL_FAMILY_REGISTRY
    ]
    assert catalog["cpu_info"]["logical_cores"] >= 1
    for preset in sum((item["presets"] for item in formats.values()), []):
        assert preset["description"]
    assert all("requires_hessian_dir" not in p["params"] for p in formats["qtip_1mad"]["presets"])


@pytest.mark.parametrize("params", [
    {"seed": True}, {"seed": 1.0}, {"score_device": "cuda:-1"},
    {"quantize_device": "cuda:x"}, {"keep_bf16_ratio": True},
    {"keep_bf16_ratio": 1.0}, {"threads": 0}, {"threads": True},
    {"interop_threads": 0}, {"interop_threads": False},
])
def test_qtip_validation_fails_closed(params):
    with pytest.raises(ValueError):
        validate_base_quant_request(
            fmt="qtip_1mad", action="plan", family="krea2_raw",
            source="source.safetensors", output=None, params=params,
        )


def test_filename_estimate_and_argv():
    assert suggest_output_filename("model.safetensors", fmt="mixed_nf4", family="krea2_raw") == "model_nf4_main_mlp.safetensors"
    assert suggest_output_filename(
        "model.safetensors", fmt="qtip_1mad", family="krea2_raw", params={"bits": 4, "L": None},
    ) == "model_qtip_4b_l10.safetensors"
    assert suggest_output_filename(
        "model.safetensors", fmt="qtip_1mad", family="krea2_raw", params={"bits": 3, "L": "auto", "encoder_mode": "scale_refit"},
    ) == "model_qtip_3b_l8_scale_refit.safetensors"
    assert estimate_output_bytes(100, fmt="mixed_nf4") == 64 * 1024 * 1024
    argv = build_converter_argv(fmt="mixed_nf4", action="plan", family="krea2_raw", source="in.safetensors", output=None, params={"policy": "main-mlp", "threads": 6, "interop_threads": 2})
    assert argv[:3] == ["scripts/quantization/convert_mixed_nf4.py", "--family", "krea2_raw"]
    assert "--plan-only" in argv and "--policy" in argv
    assert "--threads" in argv and "6" in argv
    assert "--interop-threads" in argv and "2" in argv
    qtip_argv = build_converter_argv(fmt="qtip_1mad", action="plan", family="krea2_raw", source="in.safetensors", output=None, params={"bits": 4, "threads": 4, "interop_threads": 1})
    assert "--threads" in qtip_argv and "--interop-threads" in qtip_argv


@pytest.mark.parametrize(
    "policy,family,packed_qwen",
    [
        ("main-mlp", "krea2_raw", False),
        ("main-mlp", "moss_image", False),
        ("main-mlp", "z_image", False),
        ("all-linear", "qwen_image_2_1", False),
        ("all-linear", "qwen_image_2_1", True),
    ],
)
def test_static_plan_does_not_load_model_or_write_output(tmp_path, monkeypatch, policy, family, packed_qwen):
    source = _source(tmp_path / "source.safetensors", family, packed_qwen=packed_qwen)

    def _forbid_model_load(*_args, **_kwargs):
        pytest.fail("_load_source_model must not be called for static plan")

    monkeypatch.setattr("scripts.quantization.convert_mixed_nf4._load_source_model", _forbid_model_load)
    report_path = tmp_path / "report.json"
    report = convert(family=family, source=source, policy=policy, plan_only=True, report_json=report_path)
    assert report["quantized_count"] == len(report["quantized_modules"]) > 0
    assert report["kept_bf16_count"] == len(report["kept_bf16_modules"])
    assert report_path.exists() and json.loads(report_path.read_text()) == report
    if packed_qwen:
        assert "transformer_blocks.0.img_mlp.gate_layer" in report["quantized_modules"]
        assert "transformer_blocks.0.img_mlp.proj" in report["quantized_modules"]


@pytest.mark.parametrize("policy", ["main-mlp", "aqlora"])
def test_moss_sharded_diffusers_plan_convert_verify(tmp_path, policy):
    from library.models.moss_image.dit import MOSSImageTransformer

    source = tmp_path / "moss"
    component = source / "transformer"
    model = MOSSImageTransformer(dim=64, ffn_dim=128, num_heads=2, num_layers=1, text_dim=64)
    model.bfloat16().save_pretrained(component, max_shard_size="160KB")
    assert len(list(component.glob("*.safetensors"))) == 3

    output = tmp_path / "mixed.safetensors"
    plan = convert(family="moss_image", source=component, policy=policy, plan_only=True)
    if policy == "main-mlp":
        assert plan["quantized_modules"] == ["layers.0.proj.ffn_up_gate", "layers.0.proj.ffn_down"]
    else:
        assert plan["scope"] == "main-blocks"
    convert(family="moss_image", source=source, policy=policy, output=output)
    result = verify(family="moss_image", source=component, output=output)
    assert result["quantized_weights"] == plan["quantized_count"] > 0

    for path in (component / "config.json", next(component.glob("*.safetensors"))):
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="source_sha256 mismatch"):
            verify(family="moss_image", source=source, output=output)
        path.write_bytes(original)
    assert verify(family="moss_image", source=source, output=output)["source_sha256"] == result["source_sha256"]


def test_moss_directory_rejects_invalid_shards(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    _source(tmp_path / "first.safetensors", "moss_image")
    save_file({"other.weight": torch.zeros(64, 64, dtype=torch.int8)}, str(tmp_path / "second.safetensors"))
    with pytest.raises(ValueError, match="ordinary BF16/FP32"):
        convert(family="moss_image", source=tmp_path, policy="main-mlp", plan_only=True)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "../outside.safetensors"}}))
    with pytest.raises(ValueError, match="Illegal shard path"):
        convert(family="moss_image", source=tmp_path, policy="main-mlp", plan_only=True)


def test_moss_directory_rejects_unindexed_shard_outside_component(tmp_path):
    component = tmp_path / "transformer"
    component.mkdir()
    (component / "config.json").write_text("{}")
    source = _source(tmp_path / "outside.safetensors", "moss_image")
    (component / "diffusion_pytorch_model.safetensors").symlink_to(source)
    with pytest.raises(ValueError, match="invalid shard"):
        convert(family="moss_image", source=component, policy="main-mlp", plan_only=True)


def test_aqlora_plan_uses_synthetic_weights(tmp_path, monkeypatch):
    source = _source(tmp_path / "source.safetensors")
    monkeypatch.setattr("scripts.quantization.convert_mixed_nf4._load_source_model", lambda *_args: _tiny_model())
    report = convert(family="krea2_raw", source=source, policy="aqlora", plan_only=True, keep_bf16_ratio=0.25)
    assert report["candidate_count"] == report["quantized_count"] + report["kept_bf16_count"]
    assert report["keep_bf16_ratio"] == 0.25


def test_convert_forwards_quantize_device_for_static_policies(tmp_path, monkeypatch):
    from scripts.quantization.convert_mixed_nf4 import convert

    source = _source(tmp_path / "moss_src.safetensors", "moss_image")
    seen = {}

    def _fake_save(model, path, **kwargs):
        seen.update(kwargs)
        return {"output": str(path)}

    monkeypatch.setattr("scripts.quantization.convert_mixed_nf4._load_source_model", lambda *_args: _tiny_model())
    monkeypatch.setattr("library.quantization.mixed_nf4.save_mixed_nf4", _fake_save)
    convert(family="moss_image", source=source, output=tmp_path / "out.safetensors", policy="main-mlp", quantize_device="cuda")
    assert seen["quantize_device"] == "cuda"


def test_task_cli_catalog_and_mixed_help():
    root = Path(__file__).resolve().parents[1]
    catalog = subprocess.run([sys.executable, "tasks.py", "convert-base", "--", "--print-catalog"], cwd=root, check=True, capture_output=True, text=True)
    catalog_json = next(line for line in catalog.stdout.splitlines() if line.startswith("{"))
    assert json.loads(catalog_json)["formats"]
    help_result = subprocess.run([sys.executable, "tasks.py", "convert-mixed-nf4", "--", "--help"], cwd=root, check=True, capture_output=True, text=True)
    assert "--plan-only" in help_result.stdout


def test_hessian_suggestion_estimate_and_collector_argv():
    assert suggest_hessian_dirname("models/krea2_raw_bf16.safetensors", family="krea2_raw", mode="diag_h") == "krea2_raw_bf16_krea2_raw_hessian_diag_h"
    assert estimate_hessian_bytes(10**9, mode="diag_h") == 16 * 1024 * 1024
    assert estimate_hessian_bytes(10**10, mode="block_ldlq", filtered=False) > estimate_hessian_bytes(10**10, mode="block_ldlq", filtered=True)
    argv = build_hessian_collector_argv(
        family="krea2_raw",
        source="models/krea.safetensors",
        output_dir="output/hess",
        params={
            "mode": "block_ldlq",
            "synthetic": True,
            "num_samples": 4,
            "timesteps": "0.2, 0.5",
            "max_modules_per_pass": 8,
            "module_filter": "blocks.0.*",
            "device": "cuda",
            "acc_device": "cuda",
            "stream_blocks": True,
            "resume": True,
            "threads": 6,
            "interop_threads": 2,
        },
    )
    assert argv[:3] == ["scripts/quantization/collect_qtip_hessian.py", "--family", "krea2_raw"]
    assert "--stream-blocks" in argv and "--resume" in argv and "--synthetic" in argv
    assert "--threads" in argv and "--interop-threads" in argv and "--max-modules-per-pass" in argv
    with pytest.raises(ValueError):
        build_hessian_collector_argv(family="krea2_raw", source="m.safetensors", output_dir="out", params={"synthetic": False})
    with pytest.raises(ValueError):
        build_hessian_collector_argv(family="krea2_raw", source="m.safetensors", output_dir="out", params={"synthetic": True, "timesteps": "0,1"})
