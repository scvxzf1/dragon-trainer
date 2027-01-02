"""Exercise the printed Qwen BW plan with no accelerator, model files or training imports."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts/hygon_bw/run_qwen21_bw_opt.sh"
BENCH = ROOT / "bench/hygon_bw/bench_qwen21_bw_int8.py"
MODEL = "/tmp/models/qwen_image_2_1/Qwen-Image-2.1"
RUN = "/root/private_data/dragon-dtk/runs/qwen21-test"
IMAGES = "/input/images with spaces"


def invoke(*argv, **options):
    # Clear accidental host overrides. A dry run must not need a working trainer.
    return subprocess.run(
        argv,
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        env={
            "PATH": os.environ["PATH"],
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PY": "/missing/python",
            "RUN_NAME": "qwen21-test",
            "IMAGE_DIR": IMAGES,
            "DRAGON_BW_INT8_BACKEND": "mmac",
            "DRAGON_BW_INT8_FUSE_LORA": "1",
            "DRAGON_BW_HIP_FUSE_ROPE": "1",
            "DRAGON_DIT_TRITON_FUSION": "all",
            "ANIMA_EXPANDABLE_SEGMENTS": "1",
            "DRAGON_HIP_FA2_CUSTOMOP": "0",
            **options,
        },
    )


def parse_dry_run(result):
    assert result.returncode == 0, result.stderr
    assert ".SYNC_STATE" not in result.stdout + result.stderr
    header, configs = result.stdout.split("# train.toml\n")
    train_text, data = configs.split("# dataset.toml\n")
    dataset_text, command = data.split("# command\n")
    switches = dict(line.split("=", 1) for line in header.splitlines()[1:])
    return header, switches, tomllib.loads(train_text), tomllib.loads(dataset_text), shlex.split(command)


def test_launcher_syntax_and_sync_boundary():
    result = invoke("bash", "-n", LAUNCH)
    assert result.returncode == 0, result.stderr
    assert ".SYNC_STATE" not in LAUNCH.read_text(encoding="utf-8")


@pytest.mark.parametrize("mode,arm", [("bf16", "B0"), ("bf16-fuse", "B1"), ("int8", "B2")])
@pytest.mark.parametrize("checkpoint", [True, False])
def test_dry_run(mode, arm, checkpoint):
    flags = ["--dry-run"] if checkpoint else []
    result = invoke(
        "bash",
        LAUNCH,
        *flags,
        MODE=mode,
        STEPS="17",
        BS="2",
        CACHE_WT="1",
        GCKPT=str(int(checkpoint)),
        DRY_RUN=str(int(not checkpoint)),
    )
    header, switches, train, dataset_doc, args = parse_dry_run(result)
    assert f"# {arm} MODE={mode} RUN_NAME=qwen21-test cfg_dropout=0" in header
    assert switches["ANIMA_EXPANDABLE_SEGMENTS"] == "0"
    assert switches["DRAGON_HIP_FA2_CUSTOMOP"] == "1"
    assert switches["DRAGON_BW_HIP_FUSE_ROPE"] == "0"
    expected_fusion = "off" if arm == "B0" else "norm,act,rope"
    assert switches["DRAGON_DIT_TRITON_FUSION"] == expected_fusion
    assert switches["DRAGON_DIT_TRITON_HIP_WAVE64"] == ("0" if arm == "B0" else "1")
    assert switches["DRAGON_HIP_WARP_TUNE"] == ("0" if arm == "B0" else "1")
    assert switches["DRAGON_BW_INT8_BACKEND"] == ("rocblas" if arm == "B2" else "off")
    assert switches["DRAGON_BW_INT8_CACHE_WT"] == ("1" if arm == "B2" else "0")
    for key in ("DRAGON_BW_INT8_FUSE_LORA", "DRAGON_BW_INT8_FUSE_LORA_BWD"):
        assert switches[key] == ("1" if arm == "B2" else "0")
    if arm == "B2":
        assert (
            switches["DRAGON_BW_HIP_LORA_FWD_VARIANT"]
            == switches["DRAGON_BW_HIP_LORA_BWD_VARIANT"]
            == "v4_lds16"
        )

    assert train["gradient_checkpointing"] is checkpoint
    for key in ("torch_compile", "auto_block_swap", "jetfire_fused_nonlinear", "jetfire_stochastic_rounding"):
        assert train[key] is False
    (dataset,) = dataset_doc["datasets"]
    (subset,) = dataset["subsets"]
    assert dataset["batch_size"] == 2
    assert subset["image_dir"] == IMAGES
    assert subset["cache_dir"] == "/tmp/caches/qwen_image_2_1"
    assert subset["caption_dropout_rate"] == 0.0

    assert args[:2] == ["/missing/python", str(ROOT / "train.py")]
    assert not {"--method", "--torch_compile", "--gradient_checkpointing"}.intersection(args)
    for flag in ("--use_text_cache", "--use_vae_cache", "--network_train_unet_only"):
        assert flag in args
    expected = {
        "model_family": "qwen_image_2_1",
        "config_file": f"{RUN}/train.toml",
        "dataset_config": f"{RUN}/dataset.toml",
        "progress_jsonl": f"{RUN}/progress.jsonl",
        "pretrained_model_name_or_path": f"{MODEL}/transformer",
        "qwen3": f"{MODEL}/text_encoder",
        "vae": f"{MODEL}/vae",
        "output_dir": "/tmp/runs/qwen21-test",
        "output_name": "qwen21-test",
        "train_batch_size": "2",
        "max_train_steps": "17",
        "attn_mode": "flash",
        "blocks_to_swap": "0",
        "mixed_precision": "bf16",
        "caption_dropout_rate": "0.0",
        "timestep_sampling": "uniform",
        "weighting_scheme": "none",
        "network_dim": "16",
        "network_alpha": "16",
        "lora_target_preset": "attn",
        "base_compute": "w8a8_jetfire" if arm == "B2" else "bf16",
        "qwen_fused_projections": "off",
        "dit_triton_fusion": expected_fusion,
        "jetfire_scope": "main_blocks",
        "jetfire_mode": "bidirectional_int8",
    }
    for name, value in expected.items():
        flag = f"--{name}"
        assert args.count(flag) == 1 and args[args.index(flag) + 1] == value, flag


def test_env_overrides_and_extra_pythonpath(tmp_path):
    overlay = str(tmp_path / "py_qwen21_custom")
    res = invoke(
        "bash",
        LAUNCH,
        "--dry-run",
        MODE="int8",
        MODEL="/custom/qwen_model",
        QWEN3_PATH="/custom/qwen3_te",
        CACHE_DIR="/custom/qwen_cache",
        RUN_ROOT="/custom/runs",
        TMP_ROOT="/custom/tmp",
        PY="/custom/bin/python",
        LORA_TARGET_PRESET="attn_mlp",
        DIT_TRITON_FUSION="norm,act",
        QWEN21_EXTRA_PYTHONPATH=overlay,
        PYTHONPATH="/existing/site",
    )
    _, switches, _, dataset_doc, args = parse_dry_run(res)
    assert switches["DRAGON_DIT_TRITON_FUSION"] == "norm,act"
    assert switches["DRAGON_BW_HIP_FUSE_ROPE"] == "0"
    assert switches["PYTHONPATH"] == f"{overlay}:/existing/site"
    assert args[0] == "/custom/bin/python"
    assert dataset_doc["datasets"][0]["subsets"][0]["cache_dir"] == "/custom/qwen_cache"
    expected = {
        "--config_file": "/custom/runs/qwen21-test/train.toml",
        "--dataset_config": "/custom/runs/qwen21-test/dataset.toml",
        "--progress_jsonl": "/custom/runs/qwen21-test/progress.jsonl",
        "--pretrained_model_name_or_path": "/custom/qwen_model/transformer",
        "--qwen3": "/custom/qwen3_te",
        "--vae": "/custom/qwen_model/vae",
        "--output_dir": "/custom/tmp/qwen21-test",
        "--lora_target_preset": "attn_mlp",
        "--dit_triton_fusion": "norm,act",
    }
    for flag, value in expected.items():
        assert args.count(flag) == 1 and args[args.index(flag) + 1] == value, flag

    # Explicitly setting QWEN21_EXTRA_PYTHONPATH="" disables auto-prepending /tmp/py_qwen21.
    res_empty = invoke(
        "bash", LAUNCH, "--dry-run", MODE="int8", QWEN21_EXTRA_PYTHONPATH="", PYTHONPATH="/existing/site"
    )
    _, switches_empty, _, _, _ = parse_dry_run(res_empty)
    assert switches_empty["PYTHONPATH"] == "/existing/site"

    # Unset QWEN21_EXTRA_PYTHONPATH auto-prepends /tmp/py_qwen21 iff it exists locally.
    res_unset = invoke("bash", LAUNCH, "--dry-run", MODE="int8", PYTHONPATH="/existing/site")
    _, switches_unset, _, _, _ = parse_dry_run(res_unset)
    if Path("/tmp/py_qwen21").is_dir():
        assert switches_unset["PYTHONPATH"] == "/tmp/py_qwen21:/existing/site"
    else:
        assert switches_unset["PYTHONPATH"] == "/existing/site"


def test_cli_passthrough_and_help():
    for flag in ("-h", "--help"):
        res = invoke("bash", LAUNCH, flag)
        assert res.returncode == 0, res.stderr
        assert "--dry-run" in res.stdout and "DIT_TRITON_FUSION" in res.stdout

    res = invoke(
        "bash",
        LAUNCH,
        "--dry-run",
        "--selective_checkpoint",
        "every_other",
        "--lora_target_preset",
        "attn_mlp",
        MODE="int8",
    )
    _, _, _, _, args = parse_dry_run(res)
    assert args[-4:] == ["--selective_checkpoint", "every_other", "--lora_target_preset", "attn_mlp"]

    res_sep = invoke(
        "bash",
        LAUNCH,
        "--dry-run",
        "--",
        "--max_train_steps",
        "5",
        "--output_name",
        "qwen space",
        MODE="int8",
    )
    _, _, _, _, args_sep = parse_dry_run(res_sep)
    assert args_sep[-4:] == ["--max_train_steps", "5", "--output_name", "qwen space"]


def test_emitted_flags_exist_in_cli_args():
    from library.training.cli_args import setup_parser

    known = {opt for action in setup_parser()._actions for opt in action.option_strings}
    for mode in ("bf16", "bf16-fuse", "int8"):
        _, _, _, _, args = parse_dry_run(invoke("bash", LAUNCH, "--dry-run", MODE=mode))
        emitted = [tok.split("=", 1)[0] for tok in args[2:] if tok.startswith("--")]
        assert emitted and set(emitted) <= known


@pytest.mark.parametrize(
    "override",
    [
        {"MODE": "bad"},
        {"STEPS": "0"},
        {"BS": "1.5"},
        {"GCKPT": "bad"},
        {"RUN_NAME": "../other"},
        {"CACHE_WT": "2"},
        {"LORA_TARGET_PRESET": "invalid"},
    ],
)
def test_invalid_plan_is_rejected(override):
    assert invoke("bash", LAUNCH, "--dry-run", **override).returncode == 2


def test_bench_help_without_site_packages():
    result = invoke(sys.executable, "-S", BENCH, "--help")
    assert result.returncode == 0, result.stderr
    assert all(
        token in result.stdout
        for token in ("BF16", "bw_rocblas", "LoRA16", "Kineto", "Core%", "--no-profile")
    )
