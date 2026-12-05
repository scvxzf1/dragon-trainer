import json
import os
import subprocess
import sys

import pytest

from scripts import env_snapshot as snap

GPU0 = '0, "GPU, model", GPU-abc1, 00:01, 580.1, 1, 3, 8, 16, 300.5, 210, 28, 48, 20480'
GPU1 = (
    "1, Second, GPU-abc2, 00:02, 580.1, 3, 3, [N/A], 16, [N/A], 210, 28, 14390, 16384"
)
APPS = "GPU-abc1, 1, /usr/bin/kwin_wayland, 14\nGPU-abc2, 2, /home/user/python, 14390\nGPU-abc2, 3, worker, [N/A]"


def gpu_queries(monkeypatch, apps=APPS):
    monkeypatch.setattr(
        snap,
        "_query",
        lambda args: (
            apps if args[1].startswith("--query-compute-apps") else GPU0 + "\n" + GPU1
        ),
    )


def test_parse_and_filter(monkeypatch):
    gpu_queries(monkeypatch)
    assert snap.parse_nvidia_smi_gpus("") == []
    info = snap.collect_gpu_info(gpu_filter=["GPU-abc2", "1"])
    assert info["physical_gpu_count"] == 2
    (gpu,) = info["gpus"]
    assert gpu["power_limit_w"] is None and gpu["memory_total_mib"] == 16384
    assert [a["process_name"] for a in info["compute_apps"]] == ["python", "worker"]
    assert info["compute_apps"][1]["used_gpu_memory_mib"] is None
    assert snap.collect_gpu_info(gpu_filter=["0"])["gpus"][0]["name"] == "GPU, model"
    for key in ["GPU-abc", "9"]:
        with pytest.raises(ValueError):
            snap.collect_gpu_info(gpu_filter=[key])


def test_warnings(monkeypatch):
    gpu_queries(monkeypatch)
    s = dict(
        **snap.collect_gpu_info(),
        git={"dirty": True},
        env=snap.collect_env_flags({"CUDA_VISIBLE_DEVICES": "0"}),
    )
    warnings = snap.evaluate_warnings(s)
    levels = {w["code"]: w["severity"] for w in warnings}
    assert levels == {
        "cuda_device_order_unset": "warn",
        "pcie_width_downgraded": "warn",
        "pcie_gen_below_max": "info",
        "gpu_compute_busy": "warn",
        "worktree_dirty": "warn",
    }
    busy = [w["message"] for w in warnings if w["code"] == "gpu_compute_busy"]
    assert len(busy) == 2
    assert "14390 MiB" in busy[0] and "worker" in busy[1]
    assert all("kwin" not in message for message in busy)
    s.update(physical_gpu_count=1, env=snap.collect_env_flags({}))
    assert snap.evaluate_warnings(s)[0]["severity"] == "info"


@pytest.mark.parametrize(
    "apps,expected", [(None, None), ("", []), ("malformed csv", None)]
)
def test_unknown_apps_distinct_from_idle(monkeypatch, apps, expected):
    gpu_queries(monkeypatch, apps)
    info = snap.collect_gpu_info()
    assert info["compute_apps"] == expected
    warnings = snap.evaluate_warnings(
        dict(**info, git={"dirty": False}, env=snap.collect_env_flags({}))
    )
    assert ("nvidia_smi_unavailable" in {w["code"] for w in warnings}) == (
        expected is None
    )


def test_output_protection_and_header(tmp_path, monkeypatch, capsys):
    gpu_queries(monkeypatch)
    monkeypatch.setattr(snap, "ROOT", tmp_path)
    monkeypatch.setattr(
        snap,
        "collect_git_info",
        lambda root: {
            "branch": "dev",
            "commit": "deadbeef",
            "dirty": False,
            "dirty_count": 0,
        },
    )
    dest = tmp_path / "snapshot.json"
    dest.write_text("prior")
    args = ["--no-torch", "--out", str(dest)]
    assert snap.main(args) == 1 and dest.read_text() == "prior"
    assert snap.main([*args, "--force"]) == 0
    data = json.loads(dest.read_text())
    assert data["software"]["torch_version"] is None
    out = capsys.readouterr().out
    for token in ("Python", "PCIe", "MiB", "GiB", "GPU-abc1", "kwin_wayland"):
        assert token in out
    for path in ("/mnt/", "/home/", "/usr/bin/"):
        assert path not in out


def test_tasks_json_without_nvidia_smi(tmp_path):
    result = subprocess.run(
        [sys.executable, "tasks.py", "env-snapshot", "--", "--json", "--no-torch"],
        cwd=snap.ROOT,
        env={**os.environ, "PATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    data = json.loads(result.stdout)
    assert data["gpus"] is None and data["git"]["dirty"] is None
    assert "nvidia_smi_unavailable" in {w["code"] for w in data["warnings"]}
