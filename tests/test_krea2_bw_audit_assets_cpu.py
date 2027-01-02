"""CPU-only checks for Krea-2 BW launch assets. No training or model downloads."""
from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/hygon_bw/run_krea2_bw_opt.sh"
BENCH = ROOT / "bench/hygon_bw/bench_krea2_bw_int8.py"
AUDIT = ROOT / "_archive/docs/hygon_bw/krea2_bw_static_audit.md"


def run(*args, **options):
    return subprocess.run(
        args, cwd=ROOT, capture_output=True, text=True, timeout=10,
        env={"PATH": os.environ["PATH"], "CUDA_VISIBLE_DEVICES": "", "RUN_NAME": "krea2-test", **options},
    )


def plan(*args, **options):
    result = run("bash", LAUNCHER, *args, **options)
    assert result.returncode == 0, result.stderr
    assert ".SYNC_STATE" not in result.stdout
    headers = {}
    for line in result.stdout.splitlines()[:-1]:
        headers.update(token.split("=", 1) for token in shlex.split(line.removeprefix("# ")))
    cmd = shlex.split(result.stdout.splitlines()[-1])
    assert Path(cmd[1]) == ROOT / "train.py"
    assert "--torch_compile" not in cmd and "--method" not in cmd and "--config_file" not in cmd
    return headers, cmd


def check_flags(cmd, expected):
    for flag, value in expected.items():
        assert cmd.count(flag) == 1, flag
        assert cmd[cmd.index(flag) + 1] == value, flag


def test_launcher_syntax():
    result = run("bash", "-n", LAUNCHER)
    assert result.returncode == 0, result.stderr
    assert ".SYNC_STATE" not in LAUNCHER.read_text(encoding="utf-8")


@pytest.mark.parametrize(("mode", "arm", "base", "fusion"), [
    ("bf16", "B0", "bf16", "off"),
    ("bf16-fuse", "B1", "bf16", "norm,act,rope"),
    ("int8", "B2", "w8a8_jetfire", "norm,act,rope"),
])
def test_baseline_plans(mode, arm, base, fusion):
    headers, cmd = plan("--dry-run", MODE=mode, STEPS="7", BS="2", DRAGON_BW_INT8_BACKEND="mmac",
                        DRAGON_BW_HIP_FUSE_ROPE="1", DRAGON_DIT_TRITON_FUSION="all",
                        ANIMA_EXPANDABLE_SEGMENTS="1", DRAGON_HIP_FA2_CUSTOMOP="0")
    run_dir = "/root/private_data/dragon-dtk/runs/krea2-test"
    scratch = "/tmp/runs/krea2-test"
    assert headers["ARM"] == arm and headers["MODE"] == mode
    assert headers["RUN_DIR"] == run_dir and headers["TMPDIR"] == scratch
    assert headers["CACHE_DIR"] == "/tmp/caches/krea2"
    assert headers["torch_compile"] == "false"
    assert headers["gradient_checkpointing"] == "true" and "--gradient_checkpointing" in cmd
    assert headers["ANIMA_EXPANDABLE_SEGMENTS"] == "0"
    assert headers["DRAGON_HIP_FA2_CUSTOMOP"] == "1"
    assert headers["DRAGON_DIT_TRITON_FUSION"] == fusion
    assert headers["DRAGON_BW_HIP_FUSE_ROPE"] == "0"
    assert headers["DRAGON_BW_INT8_CACHE_WT"] == "0"
    check_flags(cmd, {
        "--model_family": "krea2_raw", "--base_compute": base, "--dit_triton_fusion": fusion,
        "--pretrained_model_name_or_path": "/tmp/models/krea2/diffusion_models/krea2_raw_bf16.safetensors",
        "--qwen3": "/tmp/models/krea2/text_encoders/qwen3vl_4b_bf16.safetensors",
        "--vae": "/tmp/models/krea2/vae/qwen_image_vae.safetensors",
        "--dataset_config": "/tmp/caches/krea2/dataset.toml", "--output_dir": scratch,
        "--logging_dir": f"{run_dir}/logs", "--progress_jsonl": f"{run_dir}/metrics.jsonl",
        "--network_module": "networks.lora_anima", "--network_dim": "16", "--network_alpha": "8",
        "--lora_target_preset": "attn_mlp", "--mixed_precision": "bf16", "--blocks_to_swap": "0",
        "--attn_mode": "flash", "--max_train_steps": "7", "--train_batch_size": "2",
    })
    assert {"--network_train_unet_only", "--use_vae_cache", "--use_text_cache"} <= set(cmd)
    if arm == "B2":
        assert headers["DRAGON_BW_INT8_BACKEND"] == "rocblas"
        assert headers["DRAGON_BW_INT8_SKIP"] == ""
        assert headers["DRAGON_BW_INT8_FUSE_LORA"] == headers["DRAGON_BW_INT8_FUSE_LORA_BWD"] == "1"
        for direction in ("FWD", "BWD"):
            assert headers[f"DRAGON_BW_HIP_LORA_{direction}_VARIANT"] == "v4_lds16"
        check_flags(cmd, {"--jetfire_mode": "bidirectional_int8", "--jetfire_scope": "all"})
        assert "--no-jetfire_fused_nonlinear" in cmd
    else:
        assert headers["DRAGON_BW_INT8_BACKEND"] == "off"
        assert headers["DRAGON_BW_INT8_SKIP"] == ""
        assert headers["DRAGON_BW_INT8_FUSE_LORA"] == headers["DRAGON_BW_INT8_FUSE_LORA_BWD"] == "0"
        assert "--jetfire_mode" not in cmd


def test_env_dry_run_and_checkpoint_toggle():
    headers, cmd = plan(
        DRY_RUN="1", MODE="int8", GCKPT="0", CACHE_WT="1",
        JETFIRE_SCOPE="main_blocks", DRAGON_BW_INT8_SKIP="attn.gate",
        DATASET="/data/a b.toml",
    )
    assert headers["gradient_checkpointing"] == "false" and "--gradient_checkpointing" not in cmd
    assert headers["DRAGON_BW_INT8_CACHE_WT"] == "1"
    assert headers["DRAGON_BW_INT8_SKIP"] == "attn.gate"
    check_flags(cmd, {
        "--dataset_config": "/data/a b.toml", "--train_batch_size": "1",
        "--jetfire_scope": "main_blocks",
    })


def test_cli_passthrough_and_help():
    for flag in ("-h", "--help"):
        help_res = run("bash", LAUNCHER, flag)
        assert help_res.returncode == 0, help_res.stderr
        assert "--dry-run" in help_res.stdout and "JETFIRE_SCOPE" in help_res.stdout

    _, cmd = plan(
        "--dry-run", "--selective_checkpoint", "every_other", "--max_train_steps", "12",
        MODE="int8", GCKPT="0",
    )
    assert cmd[-4:] == ["--selective_checkpoint", "every_other", "--max_train_steps", "12"]

    _, cmd_sep = plan(
        "--dry-run", "--", "--jetfire_scope", "main_blocks", "--output_name", "krea space",
        MODE="int8",
    )
    assert cmd_sep[-4:] == ["--jetfire_scope", "main_blocks", "--output_name", "krea space"]


def test_emitted_flags_exist_in_cli_args():
    from library.training.cli_args import setup_parser

    known = {opt for action in setup_parser()._actions for opt in action.option_strings}
    for mode in ("bf16", "bf16-fuse", "int8"):
        _, cmd = plan("--dry-run", MODE=mode)
        emitted = [tok.split("=", 1)[0] for tok in cmd[2:] if tok.startswith("--")]
        assert emitted and set(emitted) <= known


@pytest.mark.parametrize("bad", [
    {"MODE": "unknown"}, {"RUN_NAME": "../old"}, {"STEPS": "0"}, {"BS": "-1"},
    {"GCKPT": "yes"}, {"JETFIRE_SCOPE": "bad"},
])
def test_invalid_plan_rejected(bad):
    assert run("bash", LAUNCHER, "--dry-run", **bad).returncode == 2


def test_benchmark_help_without_site_packages():
    result = run(sys.executable, "-IS", BENCH, "--help")
    assert result.returncode == 0, result.stderr
    for label in ("SingleStreamBlock", "bw_rocblas", "Kineto", "--attn-mode", "--iters", "--no-profile"):
        assert label in result.stdout


def test_kineto_core_share_matches_wave2():
    from bench.hygon_bw.bench_krea2_bw_int8 import core_percent, kernel_group

    # Four shares from anima_bw_opt_wave2_plan.md:307. Split the remaining
    # 22.6% between two non-core categories to exercise the denominator.
    times = {
        kernel_group("flash_bwd_dq", None): 44.5,
        kernel_group("Cijk_INT8", "aten::_int_mm"): 17.6,
        kernel_group("k_bw_epilogue_i32_bf16_lora16_v4_lds16", None): 8.9,
        kernel_group("Cijk_BF16", "aten::mm"): 6.4,
        kernel_group("k_bw_quant_rw_1pass", None): 10.0,
        kernel_group("Memcpy DtoD", "aten::_int_mm"): 12.6,
    }
    assert set(times) == {"flash", "_int_mm", "lora_v4_epilogue", "bf16_gemm", "k_bw_quant", "other"}
    assert core_percent(times) == pytest.approx(77.4)
    assert core_percent({}) is None
    assert core_percent({**times, kernel_group("Cijk_unknown", None): 1.0}) is None


def test_audit_status_and_links():
    import re

    doc = AUDIT.read_text(encoding="utf-8")
    assert "状态：" in "\n".join(doc.splitlines()[:25])
    assert "file://" not in doc.lower()
    for href in re.findall(r"\]\(([^)]+)\)", doc):
        target = (AUDIT.parent / href.split("#", 1)[0]).resolve()
        assert not Path(href).is_absolute() and target.is_relative_to(ROOT) and target.is_file(), href
