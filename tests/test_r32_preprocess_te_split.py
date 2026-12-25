"""R32 contract checks for the TE preprocessing split."""

import ast
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from library.models import family_registry
from scripts.tasks import preprocess, preprocess_te


def test_te_symbols_are_implemented_and_facaded():
    expected = {
        "_run_preprocess_te", "_run_preprocess_te_from_plugin",
        "_run_preprocess_te_anima", "_run_preprocess_te_krea2", "_run_preprocess_te_z_image",
        "_run_preprocess_te_qwen_image_2_1", "_run_preprocess_te_moss_image",
        "_text_cache_dir_for_row",
    }
    assert set(preprocess_te.TE_PREPROCESS_SYMBOLS) == expected
    assert expected.issubset(preprocess_te.__all__)
    assert all(callable(getattr(preprocess_te, name)) for name in expected)
    assert all(callable(getattr(preprocess, name)) for name in expected)
    assert callable(preprocess.cmd_preprocess_te)


def test_te_split_has_one_way_ast_imports():
    tree = ast.parse(Path(preprocess_te.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "scripts.tasks.preprocess" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module not in {"preprocess", "scripts.tasks.preprocess"}
            if node.module in {None, "scripts.tasks"}:
                assert all(alias.name != "preprocess" for alias in node.names)


def test_te_imports_without_loading_facade():
    script = (
        "import sys\n"
        "import scripts.tasks.preprocess_te as te\n"
        "assert 'scripts.tasks.preprocess' not in sys.modules\n"
        "from scripts.tasks import preprocess\n"
        "assert preprocess._preprocess_te is te\n"
    )
    subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=10,
    )


@pytest.mark.parametrize("family", ["synthetic_sixth", "", "  \t"])
@pytest.mark.parametrize("entry", ["cmd_preprocess_te", "_run_preprocess_te"])
def test_te_rejects_invalid_family_before_backup_or_launch(monkeypatch, family, entry):
    monkeypatch.setattr(preprocess, "_path_overrides_value", lambda: {"model_family": family})
    monkeypatch.setattr(preprocess, "_preprocess_rows", lambda: [{}])
    monkeypatch.setattr(preprocess, "_run_caption_backup", lambda row: pytest.fail("backup attempted"))
    monkeypatch.setattr(preprocess, "run", lambda cmd: pytest.fail("launch attempted"))

    with pytest.raises(family_registry.ModelFamilyHandlerError, match="preprocess model_family") as exc:
        if entry == "cmd_preprocess_te":
            preprocess.cmd_preprocess_te([])
        else:
            preprocess._run_preprocess_te({}, [])
    assert repr(family) in str(exc.value)
    assert isinstance(exc.value.__cause__, ValueError)


@pytest.mark.parametrize(("overrides", "runner"), [
    ({}, "_run_preprocess_te_from_plugin"),
    ({"model_family": "qwen_image_2_1"}, "_run_preprocess_te_qwen_image_2_1"),
    ({"model_family": "moss_image"}, "_run_preprocess_te_moss_image"),
])
def test_te_dispatch_uses_facade_runner(monkeypatch, overrides, runner):
    row, extra = {"caption_extension": ".txt"}, ["--no_drop_lowres"]
    backup, target = Mock(), Mock()
    monkeypatch.setattr(preprocess, "_path_overrides_value", lambda: overrides)
    monkeypatch.setattr(preprocess, "_run_caption_backup", backup)
    monkeypatch.setattr(preprocess, runner, target)
    monkeypatch.setattr(preprocess, "run", lambda cmd: pytest.fail("facade runner bypassed"))

    assert preprocess._run_preprocess_te(row, extra, "2", "0") is None
    backup.assert_called_once_with(row)
    if overrides:
        target.assert_called_once_with(row, extra, "2", "0")
    else:
        plugin = family_registry.get_family_plugin("anima", capability="cache")
        target.assert_called_once_with(row, extra, "2", "0", plugin=plugin)


@pytest.mark.parametrize(("runner", "module"), [
    ("_run_preprocess_te", "scripts.preprocess.cache_text_embeddings"),
    ("_run_preprocess_te_anima", "scripts.preprocess.cache_text_embeddings"),
    ("_run_preprocess_te_krea2", "scripts.krea2.preprocess_te_cache"),
    ("_run_preprocess_te_z_image", "scripts.z_image.preprocess_te_cache"),
    ("_run_preprocess_te_qwen_image_2_1", "scripts.qwen_image_2_1.preprocess_te_cache"),
])
def test_te_runners_use_patched_facade_dependencies(monkeypatch, runner, module):
    calls = []
    monkeypatch.setattr(preprocess, "PY", "patched-python")
    monkeypatch.setattr(preprocess, "run", calls.append)
    monkeypatch.setattr(preprocess, "os", SimpleNamespace(environ={"CAPTION_SOURCE_MODE": "json"}))
    monkeypatch.setattr(preprocess, "_path_overrides_value", lambda: {})
    monkeypatch.setattr(preprocess, "_path", lambda key, default: f"patched-{key}")
    monkeypatch.setattr(preprocess, "_run_caption_backup", lambda row: None)
    monkeypatch.setattr(preprocess, "_preprocess_cache_batch_sizes", lambda: (3, 17))
    monkeypatch.setattr(preprocess, "_preprocess_precision_dtype", lambda: "float32")
    monkeypatch.setattr(preprocess, "_reuse_overwrite_args", lambda row, *, kind: [f"patched-{kind}"])
    row = {"caption_extension": ".txt"}
    assert getattr(preprocess, runner)(row, ["--no_drop_lowres", "--extra"], "2", "0") is None
    cmd, = calls
    assert cmd[:3] == ["patched-python", "-m", module]
    for flag, value in {
        "--dir": "patched-source_image_dir", "--cache_dir": "patched-lora_cache_dir",
        "--qwen3": "patched-qwen3", "--batch_size": "17", "--dtype": "float32",
        "--caption_source_mode": "json",
    }.items():
        assert cmd[cmd.index(flag) + 1] == value
    assert cmd[-2:] == ["patched-te", "--extra"]


def test_te_propagates_plugin_runner_error(monkeypatch):
    failure = OSError("TE runner failed")
    monkeypatch.setattr(preprocess, "_model_family", lambda: "anima")
    monkeypatch.setattr(preprocess, "_run_preprocess_te_from_plugin", Mock(side_effect=failure))
    monkeypatch.setattr(preprocess, "_run_caption_backup", lambda row: pytest.fail("unexpected backup"))
    monkeypatch.setattr(preprocess, "run", lambda cmd: pytest.fail("unexpected launch"))
    with pytest.raises(OSError) as exc:
        preprocess._run_preprocess_te({}, [], backup_captions=False)
    assert exc.value is failure
