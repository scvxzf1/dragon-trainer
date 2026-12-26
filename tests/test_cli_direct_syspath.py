from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script", ["config_compat.py", "config_explain.py", "edit.py", "merge_to_dit.py"])
@pytest.mark.parametrize("outside_repo", [False, True], ids=["repo", "tmp"])
def test_direct_help_without_pythonpath(script: str, outside_repo: bool, tmp_path: Path) -> None:
    path = Path("scripts") / script
    result = subprocess.run(
        [sys.executable, "-B", ROOT / path if outside_repo else path, "--help"],
        cwd=tmp_path if outside_repo else ROOT,
        env={
            "PATH": os.environ["PATH"],
            "HOME": os.environ["HOME"],
            "CUDA_VISIBLE_DEVICES": "",
            # merge_to_dit checks CUDA availability while building its argument parser.
            "PYTORCH_NVML_BASED_CUDA_CHECK": "1",
        },
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert "ModuleNotFoundError" not in result.stderr, result.stderr
    assert result.returncode == 0, result.stderr
