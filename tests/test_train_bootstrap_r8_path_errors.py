"""CPU-only checks for sample prompt lookup and diagnostics."""

import logging
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import library.env as env


@pytest.fixture
def resolve(monkeypatch, tmp_path, repo_root):
    # Isolate the unused training dependencies while running the real resolver.
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "accelerate", SimpleNamespace(Accelerator=object))
        imports.setattr("library.train_util", None, raising=False)
        imports.setitem(
            sys.modules,
            "library.training.preview_live_decode",
            SimpleNamespace(decode_live_preview_for_family=None),
        )
        module = runpy.run_path(str(repo_root / "library/training/train_bootstrap.py"))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(env, "get_configs_root", lambda: tmp_path / "external")
    monkeypatch.setattr(env, "project_root", lambda: tmp_path / "project")
    return module["resolve_sample_prompts_path"]


@pytest.mark.parametrize("target", ["external/demo.txt", "project/configs/demo.txt"])
def test_resolves_file(resolve, tmp_path, target, caplog):
    prompt = tmp_path / target
    prompt.parent.mkdir(parents=True)
    prompt.write_text("sunrise\n", encoding="utf-8")
    assert resolve("configs/demo.txt") == str(prompt)
    assert not caplog.records


def test_missing_and_non_directory_are_quiet(resolve, caplog):
    assert resolve("configs/demo.txt") is None
    env.get_configs_root().touch()
    env.project_root().touch()
    assert resolve("configs/demo.txt") is None
    assert not caplog.records


@pytest.mark.parametrize("symbol", ["get_configs_root", "project_root"])
def test_missing_import_warns(resolve, monkeypatch, caplog, symbol):
    monkeypatch.delattr(env, symbol)
    assert resolve("configs/demo.txt") is None
    assert any(
        record.levelno == logging.WARNING
        and symbol in record.message
        and "cannot import name" in record.message
        for record in caplog.records
    )
    assert env.__file__ not in caplog.text


@pytest.mark.parametrize("symbol", ["get_configs_root", "project_root"])
def test_unexpected_import_error_propagates(resolve, monkeypatch, symbol):
    def fail_import(name):
        if name == symbol:
            raise RuntimeError("root import failed")
        raise AttributeError(name)

    monkeypatch.delattr(env, symbol)
    monkeypatch.setattr(env, "__getattr__", fail_import, raising=False)
    with pytest.raises(RuntimeError, match="root import failed"):
        resolve("configs/demo.txt")


@pytest.mark.parametrize("root", ["configs", "project"])
@pytest.mark.parametrize(
    "error", [FileNotFoundError, NotADirectoryError, PermissionError, OSError]
)
def test_probe_failure(resolve, monkeypatch, caplog, root, error):
    project_file = env.project_root() / "configs/demo.txt"
    if root == "configs":
        failing_path = env.get_configs_root() / "demo.txt"
        project_file.parent.mkdir(parents=True)
        project_file.touch()
        expected = str(project_file)
    else:
        failing_path = project_file
        expected = None
    original_is_file = Path.is_file

    def probe(path):
        if path == failing_path:
            raise error("probe failed")
        return original_is_file(path)

    monkeypatch.setattr(Path, "is_file", probe)
    assert resolve("configs/demo.txt") == expected
    if error in (FileNotFoundError, NotADirectoryError):
        assert not caplog.records
    else:
        assert any(
            record.levelno == logging.WARNING and "probe failed" in record.message
            for record in caplog.records
        )
