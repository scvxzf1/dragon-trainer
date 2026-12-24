"""CPU tests for the five-family acceptance plan and train.py artifact protocol."""

import json
from pathlib import Path
import re
import tomllib
from uuid import uuid4

import pytest
import toml
import torch
from PIL import Image
from safetensors.torch import save_file

from bench.jetfire_acceptance import audit, preflight, run
from bench.jetfire_acceptance.suites import ANIMA, COMPILE, INPUT_KEYS, JET, QUALITY, Z_PARITY, cases
from library.training.compat_matrix import check_training_compat
from library.training.progress import ProgressSink


def _json(path):
    return json.loads(path.read_text())


def _write(path, value):
    path.write_text(json.dumps(value))


def _keys(data):
    if isinstance(data, dict):
        return set(data).union(*(_keys(value) for value in data.values()))
    if isinstance(data, list):
        return set().union(*map(_keys, data))
    return set()


def test_all_arms_through_real_training_parser_and_matrix(tmp_path, repo_root, monkeypatch):
    monkeypatch.delenv("JETFIRE_INPUTS", raising=False)
    args = run.parse_args(["--out-dir", str(tmp_path), "--suite", "all", "--include-bf16", "--check-compat"])
    root, plan = run.prepare(args)
    report = _json(root / "preflight.json")
    assert report["compat_checked"] and report["inputs"] == "placeholders"
    assert len(plan["cases"]) == len(report["compat"]) == 25
    assert not list(root.rglob("train.log"))
    configs = repo_root / "configs"
    sources = [configs / "base.toml", configs / "presets.toml", *(configs / "methods").glob("*.toml")]
    known = set().union(*(_keys(tomllib.loads(path.read_text())) for path in sources))
    parser = preflight.training_parser()
    for entry in plan["cases"]:
        directory = root / entry["name"]
        config = tomllib.loads((directory / "case.toml").read_text())
        dataset = tomllib.loads((directory / "dataset.toml").read_text())
        assert not _keys(config | dataset) - known
        assert all(not Path(config[key]).is_absolute() for key in INPUT_KEYS[:3])
        assert not re.search(r"GPU-[\da-fA-F-]{36}", entry["command"])
        assert entry["argv"][1] == "train.py"
        assert config["seed"] == 42 and config["use_moe_style"] is False
        flags = vars(parser.parse_args(entry["argv"][2:]))
        merged = {**flags, **config, **dataset}
        result = check_training_compat(merged, world_size=1, unverified_policy="strict")
        assert not result.errors and not result.mutations
        assert report["compat"][entry["name"]]["errors"] == []
        if config["torch_compile"]:
            assert config["blocks_to_swap"] == 0
            assert config["model_family"] in ("krea2_raw", "qwen_image_2_1")
            assert config["compile_dynamic_seq"] == (config["model_family"] == "qwen_image_2_1")
            assert "jetfire_torch_compile" in {issue.code for issue in result.warnings}
        if entry["name"].startswith(QUALITY):
            assert config["max_train_steps"] == 400 and config["save_every_n_steps"] == 100
        if config["model_family"] == "moss_image":
            invalid = check_training_compat({**merged, "weighting_scheme": "uniform"})
            assert "moss_image_weighting_scheme" in {issue.code for issue in invalid.errors}


def test_track_a_abba_and_other_controls():
    schedule = cases(ANIMA)
    assert [case.arm for case in schedule] == ["A1", "B1", "B2", "A2"]
    assert [case.fused for case in schedule] == [False, True, True, False]
    assert cases(ANIMA, include_bf16=True)[-1].base_compute == "bf16"
    for case in schedule:
        flags = case.train_args(Path("."))
        assert flags[flags.index("--dit_triton_fusion") + 1] == "auto"
        assert ("--jetfire_fused_nonlinear" in flags) == case.fused
        assert case.base_compute == JET and not case.sr and not case.swap
        assert case.size == (896, 1200)
    assert len(cases(COMPILE)) == 2
    assert len(cases(Z_PARITY, swap3=False)) == 3
    for swap in (0, 3):
        assert [(c.base_compute, c.fused) for c in cases(Z_PARITY) if c.swap == swap] == [
            ("bf16", False), (JET, False), (JET, True)]
    for family in ("krea2_raw", "z_image", "qwen_image_2_1", "moss_image"):
        assert [(c.base_compute, c.sr) for c in cases(QUALITY) if c.family == family] == [
            ("bf16", False), (JET, False), (JET, True)]


def test_execution_rejected_before_device_query(capsys, monkeypatch):
    # Only exercise argument rejection. No GPU query or trainer process.
    with pytest.raises(SystemExit) as exc:
        run.parse_args(["--execute"])
    assert exc.value.code != 0 and "--gpu-uuid" in capsys.readouterr().err
    uuid = f"GPU-{uuid4()}"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        preflight.check_environment(uuid, 16000)
    with pytest.raises(ValueError, match="full"):
        preflight.check_environment("0", 16000)


def test_device_gate_on_cpu_strings():
    uuid = f"GPU-{uuid4()}"
    line = f"{uuid}, 0000:01:00.0, test, 0, 8.6, 20000, 19000, 1"
    assert preflight.validate_gpu(uuid, 19000, line, "")["uuid"] == uuid
    assert preflight.validate_gpu(uuid, 19000, line, "123, 500")["uuid"] == uuid
    with pytest.raises(ValueError, match="free MiB"):
        preflight.validate_gpu(uuid, 19001, line, "")
    for processes in ("123, 14\n456, 501", "123", "123, N/A", "123, -1"):
        with pytest.raises(ValueError, match="busy GPU"):
            preflight.validate_gpu(uuid, 19000, line, processes)
    with pytest.raises(ValueError, match="unexpected device"):
        preflight.validate_gpu(uuid, 19000, line.replace("8.6", "7.0"), "")
    with pytest.raises(ValueError, match="exactly one GPU"):
        preflight.validate_gpu(uuid, 19000, line + "\n" + line, "")


def test_device_gate_rechecks_only_utilization_after_training(monkeypatch):
    uuid = f"GPU-{uuid4()}"
    gpu = f"{uuid}, 0000:01:00.0, test, 0, 8.6, 20480, 20000, "
    busy, idle = gpu + "79", gpu + "0"
    waits = []
    monkeypatch.setattr(preflight.time, "sleep", waits.append)

    def snapshot(*responses, after_training=True):
        samples = iter(responses)
        monkeypatch.setattr(preflight.subprocess, "check_output", lambda *a, **kw: next(samples))
        return preflight.gpu_snapshot(uuid, 16000, after_training=after_training)

    with pytest.raises(ValueError, match="busy GPU"):
        snapshot(busy, "123, 14", after_training=False)
    with pytest.raises(ValueError, match="busy GPU"):
        snapshot(busy, "123, 501")
    assert not waits
    assert snapshot(busy, "123, 14", idle, "123, 14")["utilization.gpu"] == "0"
    with pytest.raises(ValueError, match="busy GPU"):
        snapshot(busy, "123, 14", busy, "123, 14")
    with pytest.raises(ValueError, match="busy GPU"):
        snapshot(busy, "123, 14", idle, "456, 501")
    assert waits == [2, 2, 2]


def test_preprocessed_paths_and_bucket(tmp_path):
    image = tmp_path / "sample.png"
    Image.new("RGB", (896, 1200)).save(image)
    inputs = {key: str(tmp_path) for key in INPUT_KEYS}
    path = tmp_path / "inputs.toml"
    path.write_text(toml.dumps({"anima": inputs}))
    with pytest.raises(ValueError, match="no safetensors weights"):
        preflight.load_inputs(cases(ANIMA), path)
    save_file({"dummy": torch.ones(1)}, tmp_path / "weights.safetensors")
    with pytest.raises(ValueError, match="cache"):
        preflight.load_inputs(cases(ANIMA), path)
    (tmp_path / "sample_0896x1200_anima.npz").write_bytes(b"fixture")
    (tmp_path / "sample_anima_te.safetensors").write_bytes(b"fixture")
    alias = tmp_path / "text_encoder.safetensors"
    alias.symlink_to(tmp_path / "weights.safetensors")
    path.write_text(toml.dumps({"anima": {**inputs, "qwen3": str(alias)}}))
    resolved, counts = preflight.load_inputs(cases(ANIMA), path)
    assert counts == {"anima": 1}
    assert resolved["anima"]["qwen3"] == str(alias)
    Image.new("RGB", (512, 512)).save(image)
    with pytest.raises(ValueError, match="896x1200"):
        preflight.load_inputs(cases(ANIMA), path)


def _checkpoint(path, case, step, issue=None):
    tensors = {
        "lora_unet_proj.lora_up.weight": torch.ones(8, 16),
        "lora_unet_proj.lora_down.weight": torch.ones(16, 8),
        "lora_unet_proj.alpha": torch.tensor(16.0),
    }
    if issue == "zero":
        tensors["lora_unet_proj.lora_up.weight"].zero_()
    if issue == "inf":
        tensors["lora_unet_proj.lora_down.weight"][0, 0] = torch.inf
    if issue == "key":
        del tensors["lora_unet_proj.alpha"]
    metadata = dict(ss_steps=str(step), ss_base_compute=case.base_compute)
    if case.family != "anima":
        metadata["ss_model_family"] = case.family
    if case.base_compute == JET:
        metadata["ss_jetfire_backend"] = "cuda"
    save_file(tensors, path, metadata=metadata)


def _fixture(directory, case, seconds=1, peak=4):
    model = directory / "model"
    model.mkdir(parents=True)
    _write(directory / "exit.json", {"returncode": 0})
    path = directory / "progress.jsonl"
    sink = ProgressSink(str(path), run="probe", method=None, preset=None)
    sink.run_start(total_steps=case.steps, total_epochs=1, pid=1)
    for step in range(1, case.steps + 1):
        sink.log({"loss/current": 0.2, "loss/average": 0.3, "cuda/max_memory_allocated_gb": peak},
                 global_step=step, epoch=1)
    sink.log({"loss/epoch_average": 0.3}, global_step=case.steps, epoch=1)
    sink.run_end(status="ok", final_step=case.steps)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for index, row in enumerate(rows):
        row["ts"] = index * seconds + (50 if index else 0)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = dict(
        status="completed", precision=dict(mixed_precision="bf16"), nonfinite_observations={"sites": {}},
        contract=dict(model_family=case.family, torch_compile=case.suite == COMPILE,
                      base_compute=case.base_compute, blocks_to_swap=case.swap),
        updates=dict(effective=case.steps, total_global_step=case.steps, skipped=0, step_attempts=case.steps,
                     windows=dict(committed=case.steps, replayed=0, discarded=0),
                     dropped_by_scaler_or_guard=0, skipped_by_scaler=0, attribution={"L1_originating_causes": {}}),
    )
    _write(model / "precision_report.json", report)
    log = "model saved."
    if case.base_compute == JET:
        log += (f"\n[jetfire] mode=bidirectional_int8 scope=main_blocks backward_scale_format=fp32 "
                f"lora_patched=1 skipped=15 stochastic_rounding={case.sr} fused_nonlinear={case.fused} "
                f"fused_producers={int(case.fused)} backend=cuda\n")
    (directory / "train.log").write_text(log)
    _checkpoint(model / "probe.safetensors", case, case.steps)


def test_audit_run_result_and_thresholds(tmp_path, monkeypatch):
    monkeypatch.delenv("JETFIRE_INPUTS", raising=False)
    root, plan = run.prepare(run.parse_args(["--suite", ANIMA, "--out-dir", str(tmp_path), "--min-gain", ".1"]))
    for case in cases(ANIMA):
        _fixture(root / case.name, case, seconds=8 if case.fused else 10)
    assert run.main(["--audit", str(root)]) == 0
    record = _json(root / "result.json")
    assert record.keys() >= {"script", "schema_version", "timestamp_utc", "env", "git", "args", "metrics", "artifacts"}
    assert record["env"]["device"] == "cpu" and "summary.md" in record["artifacts"]
    assert record["metrics"]["abba"]["gain"] == pytest.approx(0.2)
    assert record["metrics"]["cases"][0]["peak_mib"] == 4096
    assert "PASS" in (root / "summary.md").read_text()
    plan["min_gain"] = 0.3
    _write(root / "plan.json", plan)
    assert not audit.audit_run(root)
    assert "FAIL" in (root / "summary.md").read_text()
    rows = record["metrics"]["cases"]
    rows[1]["peak_mib"] += 100
    assert not audit.abba(rows, 0.1, 99)["passed"]
    (root / cases(ANIMA)[0].name / "model/probe.safetensors").unlink()
    assert run.main(["--audit", str(root)]) != 0
    assert "probe.safetensors" in _json(root / "result.json")["metrics"]["cases"][0]["error"]


@pytest.mark.parametrize("issue", ["skip", "grad", "replay", "loss", "log", "duplicate", "zero", "inf", "key"])
def test_audit_rejects_invalid_evidence(tmp_path, issue):
    case = cases(Z_PARITY)[2]
    _fixture(tmp_path, case)
    if issue in ("skip", "grad", "replay"):
        path = tmp_path / "model/precision_report.json"
        data = _json(path)
        updates = data["updates"]
        if issue == "skip":
            updates["dropped_by_scaler_or_guard"] = 1
        if issue == "replay":
            updates["windows"]["replayed"] = 1
        if issue == "grad":
            updates["attribution"]["L1_originating_causes"]["guard_drop_nonfinite_grad"] = 1
        _write(path, data)
    elif issue in ("loss", "duplicate"):
        path = tmp_path / "progress.jsonl"
        rows = path.read_text().splitlines()
        row = json.loads(rows[2])
        if issue == "loss":
            row["loss/current"] = float("nan")
        else:
            row["global_step"] = 1
        rows[2] = json.dumps(row)
        path.write_text("\n".join(rows))
    elif issue == "log":
        with (tmp_path / "train.log").open("a") as stream:
            stream.write("non-finite gradients after backward")
    else:
        _checkpoint(tmp_path / "model/probe.safetensors", case, case.steps, issue)
    expected = {
        "skip": "skipped", "replay": "replayed", "grad": "non-finite gradients",
        "loss": "non-finite loss/current", "duplicate": "duplicate", "log": "training log failure",
        "inf": "non-finite or empty", "zero": "zero LoRA up", "key": "LoRA keys",
    }
    with pytest.raises(ValueError, match=expected[issue]):
        audit.audit_case(tmp_path, case)


def test_quality_requires_all_periodic_files(tmp_path):
    case = cases(QUALITY)[2]
    _fixture(tmp_path, case)
    for step in (100, 200, 300, 400):
        _checkpoint(tmp_path / f"model/probe-step{step:08d}.safetensors", case, step)
    metrics, _ = audit.audit_case(tmp_path, case)
    assert metrics["checkpoints"] == 5 and metrics["effective"] == 400
    assert len(metrics["step_s"]) == 394
    (tmp_path / "model/probe-step00000200.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="probe-step00000200"):
        audit.audit_case(tmp_path, case)


def test_same_swap_bf16_comparison_and_config_drift(tmp_path, monkeypatch):
    monkeypatch.delenv("JETFIRE_INPUTS", raising=False)
    root, _ = run.prepare(run.parse_args(["--suite", Z_PARITY, "--out-dir", str(tmp_path)]))
    for case in cases(Z_PARITY):
        _fixture(root / case.name, case, seconds=case.swap + (2 if case.base_compute == JET else 4))
    assert audit.audit_run(root)
    rows = _json(root / "result.json")["metrics"]["cases"]
    assert rows[1]["vs_bf16"]["gain"] == 0.5
    assert rows[-1]["vs_bf16"]["gain"] == pytest.approx(1 - 5 / 7)
    path = root / rows[-1]["name"] / "case.toml"
    path.write_text(path.read_text().replace("seed = 42", "seed = 43"))
    assert not audit.audit_run(root)
    assert "case.toml drift" in (root / "summary.md").read_text()


def test_compile_smoke_requires_dispatch_evidence(tmp_path):
    for case, marker in zip(cases(COMPILE), ("compile signature: fixed", "Qwen Image 2.1 compiled 32/32")):
        directory = tmp_path / case.name
        _fixture(directory, case)
        with pytest.raises(ValueError, match="missing compile evidence"):
            audit.audit_case(directory, case)
        with (directory / "train.log").open("a") as stream:
            stream.write(marker)
        assert audit.audit_case(directory, case)[0]["effective"] == 5
