import ast
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from library.config.io import _git_sha
from library.training.hashing import get_git_revision_hash
from web.services.config.file_group_paths import _read_git_head_file


@pytest.mark.parametrize(
    "reader, args, command, fallback",
    [
        (_read_git_head_file, ("configs/base.toml",), "run", None),
        (_git_sha, (), "check_output", None),
        (get_git_revision_hash, (), "check_output", "(unknown)"),
    ],
)
def test_git_timeout_fallback(reader, args, command, fallback):
    with patch.object(subprocess, command, side_effect=subprocess.TimeoutExpired("git", 5)) as git:
        assert reader(*args) == fallback
    assert git.call_args.kwargs["timeout"] == 5


def test_git_head_missing_git():
    with patch.object(subprocess, "run", side_effect=FileNotFoundError("git")):
        assert _read_git_head_file("configs/base.toml") is None


def test_git_head_propagates_type_error():
    with patch.object(subprocess, "run", side_effect=TypeError("bad argument")):
        with pytest.raises(TypeError, match="bad argument"):
            _read_git_head_file("configs/base.toml")


@pytest.mark.parametrize("returncode", [0, 128])
def test_git_head_decodes_utf8_and_ignores_non_utf8_stderr(monkeypatch, returncode):
    content = '# 中文注释\nname = "训练配置"\n'
    run = subprocess.run

    def git_show(cmd, **kwargs):
        assert cmd == ["git", "show", "HEAD:configs/base.toml"]
        assert kwargs["encoding"] == "utf-8"
        assert kwargs.get("errors") in (None, "strict")
        script = (
            "import sys\n"
            f"sys.stdout.buffer.write({content.encode('utf-8')!r})\n"
            "sys.stderr.buffer.write(b'\\xff')\n"
            f"sys.exit({returncode})"
        )
        return run([sys.executable, "-c", script], **kwargs)

    monkeypatch.setattr(subprocess, "run", git_show)
    assert _read_git_head_file("configs/base.toml") == (content if returncode == 0 else None)


@pytest.mark.parametrize("filename", ["resume_checkpoint.py", "resume_runtime.py"])
def test_resume_read_text_uses_utf8(filename):
    path = Path(__file__).resolve().parents[1] / "library/training/adaptive_runtime" / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    reads = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "read_text"
    ]
    assert reads
    for call in reads:
        assert any(
            kw.arg == "encoding" and isinstance(kw.value, ast.Constant) and kw.value.value == "utf-8"
            for kw in call.keywords
        ), f"{filename}:{call.lineno} must read UTF-8 explicitly"
