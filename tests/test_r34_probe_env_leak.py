"""Regression tests for probe CUDA environment isolation."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


PROBES = (
    "scripts.krea2.probe_nf4_ablation",
    "scripts.krea2.probe_nf4_ex_spectrum",
    "scripts.krea2.probe_nf4_correction",
)


def _run_python(code: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _run_cli_before_torch_import(
    root: Path, script: str, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "import builtins, os, runpy\n"
            "class StopBeforeTorch(Exception):\n"
            "    pass\n"
            "original_import = builtins.__import__\n"
            "def stop_before_torch(name, *args, **kwargs):\n"
            "    if name == 'torch' or name.startswith('torch.'):\n"
            "        raise StopBeforeTorch(f'CUDA={os.environ.get(\"CUDA_VISIBLE_DEVICES\")!r}')\n"
            "    return original_import(name, *args, **kwargs)\n"
            "builtins.__import__ = stop_before_torch\n"
            f"try:\n    runpy.run_path({str(root / script)!r}, run_name='__main__')\n"
            "except StopBeforeTorch as error:\n    print(error)\n",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_probe_imports_have_no_cuda_environment_side_effects() -> None:
    selected = "supervisor-selected-device"
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": selected,
        "CUDA_DEVICE_ORDER": "FASTEST_FIRST",
        "HF_HUB_OFFLINE": "1",
    }
    imports = "; ".join(f"import {module}" for module in PROBES)
    result = _run_python(
        f"import os; {imports}; "
        f"assert os.environ['CUDA_VISIBLE_DEVICES'] == {selected!r}; "
        "assert os.environ['CUDA_DEVICE_ORDER'] == 'FASTEST_FIRST'",
        env,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_probe_imports_leave_missing_environment_untouched() -> None:
    env = {**os.environ, "K2_ABL_GPU": "", "K2_EX_GPU": "unknown-device", "K2_CORR_GPU": "0"}
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("CUDA_DEVICE_ORDER", None)
    imports = "; ".join(f"import {module}" for module in PROBES)
    result = _run_python(
        f"import os; {imports}; "
        "assert 'CUDA_VISIBLE_DEVICES' not in os.environ; "
        "assert 'CUDA_DEVICE_ORDER' not in os.environ",
        env,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_probe_cli_sets_default_before_torch_import() -> None:
    root = Path(__file__).resolve().parents[1]
    for script, gpu_key in (
        ("scripts/krea2/probe_nf4_ablation.py", "K2_ABL_GPU"),
        ("scripts/krea2/probe_nf4_ex_spectrum.py", "K2_EX_GPU"),
        ("scripts/krea2/probe_nf4_correction.py", "K2_CORR_GPU"),
    ):
        env = {**os.environ, "HF_HUB_OFFLINE": "1"}
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop(gpu_key, None)
        result = _run_cli_before_torch_import(root, script, env)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "CUDA='1'" in result.stdout


def test_probe_cli_preserves_external_and_empty_selection() -> None:
    root = Path(__file__).resolve().parents[1]
    for script, gpu_key in (
        ("scripts/krea2/probe_nf4_ablation.py", "K2_ABL_GPU"),
        ("scripts/krea2/probe_nf4_ex_spectrum.py", "K2_EX_GPU"),
        ("scripts/krea2/probe_nf4_correction.py", "K2_CORR_GPU"),
    ):
        for selected in ("external-selection", ""):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": selected, gpu_key: "unknown-device"}
            result = _run_cli_before_torch_import(root, script, env)
            assert result.returncode == 0, result.stdout + result.stderr
            assert f"CUDA={selected!r}" in result.stdout
