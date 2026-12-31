"""Wave 9 recommendation boundaries and CPU-only checks for the step smoke."""

import json
import math
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace

import pytest

from bench import jetfire_dual_arch_step_smoke as smoke
from library.quantization.jetfire_adaptive_policy import (
    DeviceProfile,
    DispatchDecision,
    GemmRequest,
    decide_dispatch,
    recommend_tail_kernel,
)

SM75 = DeviceProfile((7, 5), 56, native_loaded=True)
SM86 = DeviceProfile((8, 6), 82, native_loaded=True)
ANIMA = GemmRequest(512, 1024, 4096, out_dtype="fp16", ptr_aligned16=True)
GQA = GemmRequest(1152, 1536, 6144, out_dtype="bf16", ptr_aligned16=True)
LORA = replace(GQA, has_lora=True, lora_rank=16)
QWEN = replace(LORA, m=4712, n=4096, k=12288)
FULL = "sm86_lora_tail_bn64_full"
SPLIT = "sm86_lora_tail_bn64_split"


@pytest.mark.parametrize(
    "profile,request_data,hint",
    [
        (SM75, ANIMA, "sm75_bm64_n128"),  # 32 < 56
        (SM75, replace(ANIMA, m=128, n=55 * 128), "sm75_bm64_n128"),
        (SM75, replace(ANIMA, m=896), None),  # 56 == 56
        (SM75, replace(ANIMA, m=769), None),  # partial M tile also counts
        (SM75, replace(GQA, out_dtype="fp16"), None),  # 108
        (SM75, replace(ANIMA, has_lora=True, lora_rank=16), None),
        (SM75, replace(ANIMA, left_scale="fp32"), None),
        (SM86, GQA, "sm86_bm64_n128_2stage"),
        (SM86, replace(GQA, bias_dtype="bf16"), None),
        (SM86, replace(GQA, m=576, n=6144, k=16384), None),
        (SM86, LORA, FULL),
        (SM86, replace(LORA, bias_dtype="bf16", lora_rank=64), FULL),
        (SM86, QWEN, SPLIT),  # 1184 = 7 * 164 + 36
        (SM86, replace(QWEN, bias_dtype="bf16"), SPLIT),
        (SM86, replace(LORA, transpose_right=False), None),
        (SM86, replace(LORA, lora_rank=65), None),
        (SM86, replace(LORA, k128=True), None),
        (replace(SM86, sm_count=54), LORA, None),
        (replace(SM86, sm_count=55), LORA, FULL),
    ],
)
def test_only_the_hint_changes(profile, request_data, hint):
    baseline = decide_dispatch(replace(profile, sm_count=0), request_data)
    decision = decide_dispatch(profile, request_data)
    assert baseline.tail_hint is None
    assert decision == replace(baseline, tail_hint=hint)
    assert recommend_tail_kernel(profile, request_data) == hint
    with pytest.raises(FrozenInstanceError, match="tail_hint"):
        decision.tail_hint = None


@pytest.mark.parametrize(
    "tiles,k,expected",
    [(163, 128, FULL), (164, 4096, None), (165, 4032, None), (165, 4096, SPLIT),
     (205, 4096, SPLIT), (206, 4096, None), (328, 8192, None)],
)
def test_sm86_quarter_wave(tiles, k, expected):
    req = replace(LORA, m=128, n=tiles * 128, k=k)
    assert recommend_tail_kernel(SM86, req) == expected


@pytest.mark.parametrize("count", [0, -1, None, True, 82.0, "82"])
def test_unknown_sm_count_is_inert(count):
    profile = replace(SM86, sm_count=count)
    assert decide_dispatch(profile, LORA) == DispatchDecision(
        "native_sm86_aligned", "sm86_aligned", None, 1.0, True, (),
    )


@pytest.mark.parametrize(
    "profile,req,options,tier",
    [
        (SM86, replace(LORA, lora_rank=0), {}, "reject"),
        (SM86, replace(LORA, ptr_aligned16=False), {}, "native_sm86_general"),
        (replace(SM86, cap=(8, 9)), LORA, {}, "native_sm86_general"),
        (SM75, replace(ANIMA, n=1023), {}, "native_sm75_padded"),
        (SM86, LORA, {"native_in_cooldown": True}, "triton_int8"),
        (SM75, ANIMA, {"check_finite": True}, "triton_int8"),
        (replace(SM86, native_loaded=False), LORA, {"triton_available": False}, "aten_fallback"),
    ],
)
def test_never_hint_ineligible_dispatch(profile, req, options, tier):
    decision = decide_dispatch(profile, req, **options)
    assert decision.tier == tier and decision.tail_hint is None


@pytest.mark.parametrize("arch,dtype,hint", [
    ("sm75", "fp16", "sm75_bm64_n128"),
    ("sm86", "bf16", "sm86_bm64_n128_2stage"),
])
def test_dry_run_without_site_packages(arch, dtype, hint, tmp_path):
    path = tmp_path / "plan.json"
    cmd = [sys.executable, "-I", "-S", "-B", smoke.__file__, "--arch", arch, "--dry-run", "--steps", "4", "--json"]
    result = subprocess.run(cmd + [str(path)], cwd=tmp_path, capture_output=True, text=True, timeout=10, check=True)
    plan = json.loads(result.stdout)
    assert plan == json.loads(path.read_text())
    assert (plan["arch"], plan["dtype"], plan["steps"], plan["status"]) == (arch, dtype, 4, "dry_run")
    assert plan["dispatch_probe"]["tail_hint"] == hint
    assert [case["family"] for case in plan["cases"]] == ["anima", "moss_image", "krea2_raw"]
    assert "telemetry" not in plan and "device" not in plan
    with pytest.raises(SystemExit, match="2"):
        smoke.main(["--arch", arch, "--dry-run", "--json", str(path)])


@pytest.mark.parametrize("args", [
    [], ["--expected-uuid", "GPU-short"], ["--dry-run", "--steps", "0"], ["--dry-run", "--steps", "17"],
])
def test_cli_refuses_unpinned_or_unbounded_runs(args):
    with pytest.raises(SystemExit, match="2"):
        smoke.main(["--arch", "sm75", *args])


def test_hidden_device_cannot_report_success(monkeypatch, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    uuid = "GPU-00000000-0000-0000-0000-000000000000"
    assert smoke.main(["--arch", "sm86", "--expected-uuid", uuid, "--json"]) != 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "failed" and "CUDA_VISIBLE_DEVICES" in report["error"]


def test_cache_and_dispatch_failures_block_success():
    dispatch = dict(available=True, fallback_count=0, rejects=0)
    dx = dict(available=True, hits=6, misses=2, bypasses=0, bytes_live=1024, bytes_saved_est=3072)
    snapshot = dict(dispatch=dispatch, breaker_open=False, dx_cache=dx)
    smoke.check_telemetry(snapshot, 2, 4)
    for change in (
        {"dispatch": {"available": False}}, {"dispatch": dict(dispatch, fallback_count=1)},
        {"dispatch": dict(dispatch, rejects=1)}, {"breaker_open": True}, {"dx_cache": {"available": False}},
        {"dx_cache": dict(dx, hits=5)}, {"dx_cache": dict(dx, bypasses=1)}, {"dx_cache": dict(dx, misses=3)},
        {"dx_cache": dict(dx, bytes_saved_est=0)},
    ):
        with pytest.raises(RuntimeError, match="unexpected dX" if "dx_cache" in change else "unhealthy Jetfire"):
            smoke.check_telemetry(snapshot | change, 2, 4)


def test_tiny_real_ffns_train_both_lora_factors_on_cpu():
    torch = pytest.importorskip("torch")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(smoke.SEED)
        for family, count in (("anima", 2), ("moss_image", 2), ("krea2_raw", 3)):
            case = smoke.Case(family, 64, 96, 256, 4, 4)
            block, network, wiring = smoke.build_block(case, "cpu", torch.float32)
            assert wiring.lora_patched == count and wiring.mode == "bidirectional_int8"
            assert all(not p.requires_grad for p in block.parameters())
            metrics = smoke.train_steps(case, block, network, 2, "cpu", torch.float32)
            assert len(metrics) == 2
            for row in metrics:
                assert math.isfinite(row["loss"]) and row["dx_norm"] > 0
                for key in ("grad_norms", "update_norms"):
                    assert len(row[key]) == 2 * count
                    assert all(math.isfinite(n) and n > 0 for n in row[key].values())
