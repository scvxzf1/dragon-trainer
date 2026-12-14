from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from safetensors.torch import save_file
from torch import nn

from library.quantization.policy import FAMILIES
from library.quantization.qtip_hessian import resolve_hessian_file, save_qtip_hessian
from scripts.quantization import convert_base_model


ROOT = Path(__file__).resolve().parents[1]


def _tiny_model(family: str = "krea2_raw") -> nn.Module:
    torch.manual_seed(23)
    model = nn.Module()
    root, mlp_name, projection_names = FAMILIES[family]
    block = nn.Module()
    mlp = nn.Module()
    for name in projection_names:
        setattr(mlp, name, nn.Linear(64, 64, dtype=torch.bfloat16))
    setattr(block, mlp_name, mlp)
    block.attn = nn.Module()
    block.attn.proj = nn.Linear(64, 64, dtype=torch.bfloat16)
    setattr(model, root, nn.ModuleList([block]))
    if family == "qwen_image_2_1":
        model.extra = nn.Linear(64, 64, dtype=torch.bfloat16)
    return model.eval()


def _source(path: Path, family: str = "krea2_raw") -> tuple[Path, nn.Module]:
    torch.manual_seed(23)
    model = _tiny_model(family)
    save_file(model.state_dict(), str(path))
    return path, model


def _tiny_qtip_model() -> nn.Module:
    torch.manual_seed(23)
    model = nn.Module()
    block = nn.Module()
    block.attn = nn.Module()
    block.attn.proj = nn.Linear(64, 64, dtype=torch.bfloat16)
    model.blocks = nn.ModuleList([block])
    return model.eval()


def _run_base(monkeypatch, capsys, *, family, source, fmt, action, output=None, model=None, **options):
    model = model if model is not None else _tiny_model(family)
    monkeypatch.setattr(
        "scripts.quantization.convert_mixed_nf4._load_source_model",
        lambda *_args: model,
    )
    monkeypatch.setattr(
        "scripts.quantization.convert_qtip_1mad._load_source_model",
        lambda *_args: model,
    )
    argv = ["--format", fmt, "--family", family, "--action", action, "--source", str(source)]
    if output is not None:
        argv += ["--output", str(output)]
    for name, value in options.items():
        argv += ["--" + name.replace("_", "-"), str(value)]
    convert_base_model.main(argv)
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def _assert_source_hash(result: dict, source: Path) -> None:
    assert result["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()


def test_mixed_nf4_unified_main_mlp_and_aqlora_e2e(tmp_path, monkeypatch, capsys):
    source, _ = _source(tmp_path / "krea.safetensors")
    report = tmp_path / "main-plan.json"
    plan = _run_base(
        monkeypatch, capsys, family="krea2_raw", source=source,
        fmt="mixed_nf4", action="plan", policy="main-mlp", report_json=report,
    )
    assert plan["quantized_count"] > 0
    assert json.loads(report.read_text()) == plan

    output = tmp_path / "main-nf4.safetensors"
    _run_base(monkeypatch, capsys, family="krea2_raw", source=source,
              fmt="mixed_nf4", action="convert", output=output, policy="main-mlp")
    verified = _run_base(monkeypatch, capsys, family="krea2_raw", source=source,
                         fmt="mixed_nf4", action="verify", output=output)
    _assert_source_hash(verified, source)
    assert verified["quantized_weights"] == plan["quantized_count"]

    report = tmp_path / "aqlora-plan.json"
    plan = _run_base(
        monkeypatch, capsys, family="krea2_raw", source=source,
        fmt="mixed_nf4", action="plan", policy="aqlora", aqlora_scope="main-blocks",
        keep_bf16_ratio=0.25, report_json=report,
    )
    assert plan["quantized_count"] + plan["kept_bf16_count"] == plan["candidate_count"]
    assert json.loads(report.read_text()) == plan
    output = tmp_path / "aqlora-nf4.safetensors"
    _run_base(monkeypatch, capsys, family="krea2_raw", source=source,
              fmt="mixed_nf4", action="convert", output=output, policy="aqlora",
              aqlora_scope="main-blocks", keep_bf16_ratio=0.25)
    verified = _run_base(monkeypatch, capsys, family="krea2_raw", source=source,
                         fmt="mixed_nf4", action="verify", output=output)
    _assert_source_hash(verified, source)
    assert verified["policy"] == "aqlora-nf4-v1"


def test_mixed_nf4_qwen_all_linear_unified_e2e(tmp_path, monkeypatch, capsys):
    source, _ = _source(tmp_path / "qwen.safetensors", "qwen_image_2_1")
    report = tmp_path / "qwen-plan.json"
    plan = _run_base(
        monkeypatch, capsys, family="qwen_image_2_1", source=source,
        fmt="mixed_nf4", action="plan", policy="all-linear", report_json=report,
    )
    assert plan["quantized_count"] == 5
    assert json.loads(report.read_text()) == plan
    output = tmp_path / "qwen-all-linear.safetensors"
    _run_base(monkeypatch, capsys, family="qwen_image_2_1", source=source,
              fmt="mixed_nf4", action="convert", output=output, policy="all-linear")
    verified = _run_base(monkeypatch, capsys, family="qwen_image_2_1", source=source,
                         fmt="mixed_nf4", action="verify", output=output)
    _assert_source_hash(verified, source)
    assert verified["quantized_weights"] == 5


def test_qtip_unified_base_scale_refit_and_diag_h_e2e(tmp_path, monkeypatch, capsys):
    source, _ = _source(tmp_path / "qtip.safetensors")
    model = _tiny_qtip_model()
    monkeypatch.setattr("scripts.quantization.convert_qtip_1mad._load_source_model", lambda *_args: model)
    monkeypatch.setattr("scripts.quantization.convert_mixed_nf4._load_source_model", lambda *_args: model)

    report = tmp_path / "qtip-plan.json"
    plan = _run_base(monkeypatch, capsys, family="krea2_raw", source=source,
                     fmt="qtip_1mad", action="plan", bits=4, encoder_mode="base",
                     model=model, report_json=report)
    assert plan["candidate_count"] > 0
    assert json.loads(report.read_text()) == plan

    for bits, mode in ((4, "base"), (3, "scale_refit")):
        output = tmp_path / f"qtip-{bits}-{mode}.safetensors"
        _run_base(monkeypatch, capsys, family="krea2_raw", source=source,
                  fmt="qtip_1mad", action="convert", output=output, bits=bits,
                  encoder_mode=mode, keep_bf16_ratio=0.0, model=model)
        verified = _run_base(monkeypatch, capsys, family="krea2_raw", source=source,
                              fmt="qtip_1mad", action="verify", output=output, model=model)
        _assert_source_hash(verified, source)
        assert verified["qtip_config"]["bits"] == bits

    candidates = plan["quantized_modules"]
    hessian_dir = tmp_path / "hessians"
    for module in candidates:
        save_qtip_hessian(
            resolve_hessian_file(hessian_dir, module),
            diag_h=torch.ones(64, dtype=torch.float64),
            n_tokens=1,
        )
    output = tmp_path / "qtip-2-diag-h.safetensors"
    _run_base(monkeypatch, capsys, family="krea2_raw", source=source,
              fmt="qtip_1mad", action="convert", output=output, bits=2,
              encoder_mode="diag_h", keep_bf16_ratio=0.0, hessian_dir=hessian_dir, model=model)
    verified = _run_base(monkeypatch, capsys, family="krea2_raw", source=source,
                         fmt="qtip_1mad", action="verify", output=output, model=model)
    _assert_source_hash(verified, source)
    assert verified["qtip_config"]["bits"] == 2


def test_tasks_subprocess_catalog_plan_and_mixed_help(tmp_path):
    py = sys.executable
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH", "")]))
    catalog_run = subprocess.run(
        [py, "tasks.py", "convert-base", "--", "--print-catalog"],
        cwd=ROOT, env=env, check=True, capture_output=True, text=True, timeout=15,
    )
    catalog = json.loads(next(line for line in catalog_run.stdout.splitlines() if line.startswith("{")))
    formats = {item["id"]: item for item in catalog["formats"]}
    assert set(formats) == {"mixed_nf4", "qtip_1mad"}
    assert set(formats["mixed_nf4"]["supported_families"]) == {"anima", "krea2_raw", "qwen_image_2_1", "z_image"}
    assert formats["qtip_1mad"]["supported_families"] == ["krea2_raw", "moss_image", "qwen_image_2_1", "z_image"]
    assert {preset["id"] for spec in formats.values() for preset in spec["presets"]}
    assert {family["id"] for family in catalog["families"]} >= set(formats["mixed_nf4"]["supported_families"])

    source, _ = _source(tmp_path / "subprocess.safetensors")
    shim_dir = tmp_path / "python-shim"
    shim_dir.mkdir()
    (shim_dir / "sitecustomize.py").write_text(
        "import torch\n"
        "from torch import nn\n"
        "from library.models.krea2_raw import weights\n"
        "from library.quantization.policy import FAMILIES\n"
        "def _tiny(*args, **kwargs):\n"
        "    model = nn.Module()\n"
        "    block = nn.Module()\n"
        "    mlp = nn.Module()\n"
        "    root, mlp_name, names = FAMILIES['krea2_raw']\n"
        "    for name in names:\n"
        "        setattr(mlp, name, nn.Linear(64, 64, dtype=torch.bfloat16))\n"
        "    setattr(block, mlp_name, mlp)\n"
        "    setattr(model, root, nn.ModuleList([block]))\n"
        "    return model\n"
        "weights.load_krea2_dit = _tiny\n",
        encoding="utf-8",
    )
    subprocess_env = env.copy()
    subprocess_env["PYTHONPATH"] = os.pathsep.join(
        [str(shim_dir), str(ROOT), "/mnt/ssd/训练器相关/dragon-trainer/.venv/lib/python3.13/site-packages"]
    )
    report = tmp_path / "subprocess-plan.json"
    plan_run = subprocess.run(
        [py, "tasks.py", "convert-base", "--", "--format", "mixed_nf4", "--action", "plan",
         "--family", "krea2_raw", "--source", str(source), "--policy", "main-mlp",
         "--report-json", str(report)],
        cwd=ROOT, env=subprocess_env, check=True, capture_output=True, text=True, timeout=20,
    )
    plan = json.loads(next(line for line in plan_run.stdout.splitlines() if line.startswith("{")))
    assert plan["quantized_count"] == 3
    assert json.loads(report.read_text()) == plan

    help_run = subprocess.run(
        [py, "tasks.py", "convert-mixed-nf4", "--", "--help"],
        cwd=ROOT, env=env, check=True, capture_output=True, text=True, timeout=15,
    )
    assert "--plan-only" in help_run.stdout
