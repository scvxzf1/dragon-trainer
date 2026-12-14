from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session", autouse=True)
def _chdir_repo_root(repo_root: Path):
    prev = os.getcwd()
    os.chdir(repo_root)
    try:
        yield
    finally:
        os.chdir(prev)


@pytest.fixture(autouse=True)
def _isolate_host_webui_paths_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Prevent host `.anima-webui-settings.toml` / env overrides from leaking into tests.

    Tests that explicitly monkeypatch ``library.env.project_root`` to a temp dir
    continue reading ``tmp_path / ".anima-webui-settings.toml"`` unchanged.
    """
    import library.env as library_env

    isolated_file = tmp_path / ".host-isolated-webui-settings.toml"
    monkeypatch.delenv("ANIMA_WEBUI_SETTINGS_FILE", raising=False)
    monkeypatch.delenv("ANIMA_CONFIGS_ROOT", raising=False)
    monkeypatch.delenv("ANIMA_TRAINING_HISTORY_ROOT", raising=False)
    monkeypatch.delenv("ANIMA_TRAINING_QUEUE_ROOT", raising=False)
    monkeypatch.setattr(
        library_env,
        "_webui_paths_file",
        lambda: (
            isolated_file
            if library_env.project_root() == REPO_ROOT
            else library_env.project_root() / ".anima-webui-settings.toml"
        ),
    )


@pytest.fixture
def tiny_args() -> argparse.Namespace:
    return argparse.Namespace(
        method="lora",
        preset="default",
        mixed_precision="bf16",
        learning_rate=1e-4,
        network_dim=4,
        network_alpha=4,
        seed=42,
    )


@pytest.fixture
def tiny_latents():
    import torch

    torch.manual_seed(0)
    return torch.randn(1, 16, 8, 8, dtype=torch.float32)


def iter_method_names():
    methods_dir = REPO_ROOT / "configs" / "methods"
    for path in sorted(methods_dir.glob("*.toml")):
        yield path.stem
