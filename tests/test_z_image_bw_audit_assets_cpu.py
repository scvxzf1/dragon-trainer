"""CPU-only contracts for the Z-Image BW launcher and synthetic benchmark."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/hygon_bw/run_z_image_bw_opt.sh"
BENCH = ROOT / "bench/hygon_bw/bench_z_image_bw_int8.py"
MODEL = "/tmp/models/z_image/Z-Image"
RUN = "/root/private_data/dragon-dtk/runs/z_probe"
OUT = "/tmp/runs/z_probe"


def run(*argv, **overrides):
    options = {
        "PATH": os.environ["PATH"], "PY": sys.executable, "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1", "RUN_NAME": "z_probe",
        # A previously sourced BW profile must not contaminate an arm.
        "DRAGON_BW_INT8_BACKEND": "mmac", "DRAGON_BW_HIP_FUSE_ROPE": "1",
        "DRAGON_BW_INT8_CACHE_WT": "1", "DRAGON_DIT_TRITON_FUSION": "all",
        "ANIMA_EXPANDABLE_SEGMENTS": "1", "DRAGON_HIP_FA2_CUSTOMOP": "0",
    }
    return subprocess.run(argv, cwd=ROOT, env={**options, **overrides}, text=True,
                          capture_output=True, timeout=10, check=False)


def preview(*args, **overrides):
    result = run("bash", LAUNCHER, *args, **overrides)
    assert result.returncode == 0, result.stderr
    assert ".SYNC_STATE" not in result.stdout + result.stderr
    cmd, dataset = [line for line in result.stdout.splitlines() if not line.startswith("#")]
    return result.stdout, shlex.split(cmd), json.loads(dataset)["datasets"][0]


def test_bash_syntax_and_artifact_names():
    result = run("bash", "-n", LAUNCHER)
    assert result.returncode == 0, result.stderr
    source = LAUNCHER.read_text()
    assert ".SYNC_STATE" not in source
    assert "STATUS.json" in source and ".READY" in source
    assert "write_status done" in source and "write_status failed" in source


@pytest.mark.parametrize(
    ("mode", "arm", "base", "fusion"),
    [("bf16", "B0", "bf16", "off"), ("bf16-fuse", "B1", "bf16", "norm,act,rope"),
     ("int8", "B2", "w8a8_jetfire", "norm,act,rope")],
)
def test_baseline_command(mode, arm, base, fusion):
    text, cmd, dataset = preview("--dry-run", MODE=mode, BS="2", STEPS="7")
    assert f"# {arm} MODE={mode}" in text
    assert "torch_compile=false" in text
    assert not any(arg.startswith("--torch_compile") for arg in cmd)
    assert "--gradient_checkpointing" in cmd
    expected = {
        "--model_family": "z_image", "--pretrained_model_name_or_path": MODEL,
        "--qwen3": MODEL, "--vae": MODEL, "--dataset_config": f"{RUN}/dataset.json",
        "--output_dir": OUT, "--output_name": "z_probe", "--mixed_precision": "bf16",
        "--network_dim": "16", "--network_alpha": "16", "--lora_target_preset": "attn_mlp",
        "--train_batch_size": "2", "--max_train_steps": "7", "--attn_mode": "flash",
        "--discrete_flow_shift": "6.0", "--timestep_sampling": "uniform", "--weighting_scheme": "none",
        "--blocks_to_swap": "0", "--selective_checkpoint": "off",
        "--base_compute": base, "--dit_triton_fusion": fusion,
    }
    assert dataset["batch_size"] == 2
    assert dataset["subsets"][0]["cache_dir"] == "/tmp/caches/z_image"
    assert "ANIMA_EXPANDABLE_SEGMENTS=0" in text
    assert "DRAGON_HIP_FA2_CUSTOMOP=1" in text
    assert "DRAGON_BW_HIP_FUSE_ROPE=0" in text
    assert "DRAGON_BW_INT8_CACHE_WT=0" in text
    if arm == "B2":
        expected.update({"--jetfire_mode": "bidirectional_int8", "--jetfire_scope": "main_blocks"})
        assert "--no-jetfire_fused_nonlinear" in cmd
        assert "DRAGON_BW_INT8_BACKEND=rocblas" in text
        assert "DRAGON_BW_INT8_FUSE_LORA=1" in text
        assert "DRAGON_BW_INT8_FUSE_LORA_BWD=1" in text
        for direction in ("FWD", "BWD"):
            assert f"DRAGON_BW_HIP_LORA_{direction}_VARIANT=v4_lds16" in text
    else:
        assert "--jetfire_mode" not in cmd
        assert "DRAGON_BW_INT8_BACKEND=off" in text
        assert "DRAGON_BW_INT8_FUSE_LORA=0" in text
    for flag, value in expected.items():
        assert cmd.count(flag) == 1 and cmd[cmd.index(flag) + 1] == value, flag


def test_env_dry_run_is_read_only(tmp_path):
    text, cmd, dataset = preview(
        DRY_RUN="1", MODE="int8", GCKPT="0", CACHE_WT="1", ATTN_MODE="torch",
        RUNS_ROOT=str(tmp_path / "run root"), TMP_RUNS_ROOT=str(tmp_path / "temp"),
        IMAGE_DIR="images with spaces", CACHE_DIR="cache with spaces",
    )
    assert not list(tmp_path.iterdir())
    assert "DRAGON_BW_INT8_CACHE_WT=1" in text
    assert "--gradient_checkpointing" not in cmd
    assert cmd[cmd.index("--attn_mode") + 1] == "torch"
    assert str(tmp_path / "run root/z_probe/dataset.json") in cmd
    assert dataset["subsets"][0]["image_dir"] == "images with spaces"
    assert dataset["subsets"][0]["cache_dir"] == "cache with spaces"


@pytest.mark.parametrize("invalid", [{"MODE": "unknown"}, {"GCKPT": "partial"}, {"BS": "0"},
                                     {"STEPS": "-1"}, {"RUN_NAME": "../escape"}])
def test_invalid_settings_rejected(invalid):
    assert run("bash", LAUNCHER, "--dry-run", **invalid).returncode == 2


def test_cli_passthrough_and_help():
    for flag in ("-h", "--help"):
        res = run("bash", LAUNCHER, flag)
        assert res.returncode == 0, res.stderr
        assert "--dry-run" in res.stdout and "DRAGON_HIP_FA2_CUSTOMOP=1" in res.stdout

    _, cmd, _ = preview(
        "--dry-run", "--selective_checkpoint", "every_other", "--max_train_steps", "9",
        MODE="int8", GCKPT="0",
    )
    assert cmd[-4:] == ["--selective_checkpoint", "every_other", "--max_train_steps", "9"]

    _, cmd_sep, _ = preview(
        "--dry-run", "--", "--lora_target_preset", "attn", "--output_name", "z space",
        MODE="int8",
    )
    assert cmd_sep[-4:] == ["--lora_target_preset", "attn", "--output_name", "z space"]


def test_emitted_flags_exist_in_cli_args():
    from library.training.cli_args import setup_parser

    known = {opt for action in setup_parser()._actions for opt in action.option_strings}
    for mode in ("bf16", "bf16-fuse", "int8"):
        _, cmd, _ = preview("--dry-run", MODE=mode)
        emitted = [tok.split("=", 1)[0] for tok in cmd[3:] if tok.startswith("--")]
        assert emitted and set(emitted) <= known


def test_benchmark_help_without_site_packages():
    result = run(sys.executable, "-I", "-S", BENCH, "--help")
    assert result.returncode == 0, result.stderr
    assert all(word in result.stdout for word in ("bw_rocblas", "LoRA16", "Kineto", "Core%", "--no-profile"))
