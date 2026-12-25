"""Regression tests for optional codecs, recoverable metadata errors and PP gates."""

import ast
import errno
import logging
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_corrupt_webui_settings_warn_without_disclosing_values(
    tmp_path, monkeypatch, caplog
):
    from library import env

    monkeypatch.setattr(env, "project_root", lambda: tmp_path)
    monkeypatch.delenv("ANIMA_HOME", raising=False)
    monkeypatch.delenv("ANIMA_CONFIGS_ROOT", raising=False)
    settings = tmp_path / ".anima-webui-settings.toml"
    settings.write_text('[paths]\nconfigs_root = "private-marker\n', encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger=env.__name__):
        assert env.get_configs_root() == tmp_path / "configs"
    warnings = [r for r in caplog.records if r.name == env.__name__]
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING
    assert "tomldecodeerror" in warnings[0].getMessage().lower()
    assert warnings[0].exc_info is None
    assert "private-marker" not in caplog.text
    assert str(tmp_path) not in caplog.text


def test_webui_settings_without_third_party_toml(tmp_path, monkeypatch):
    from library import env

    monkeypatch.setitem(sys.modules, "toml", None)
    monkeypatch.setattr(env, "project_root", lambda: tmp_path)
    monkeypatch.delenv("ANIMA_HOME", raising=False)
    monkeypatch.setenv("ANIMA_CONFIGS_ROOT", "env-configs")
    settings = tmp_path / ".anima-webui-settings.toml"
    assert env.get_configs_root() == tmp_path / "env-configs"
    settings.write_text('[paths]\nconfigs_root = "custom"\n', encoding="utf-8")
    assert env.get_configs_root() == tmp_path / "custom"


def test_webui_paths_io_failure_returns_empty_dict(monkeypatch, caplog):
    from library import env

    settings = Mock()
    settings.exists.side_effect = PermissionError("private-marker")
    monkeypatch.setattr(env, "_webui_paths_file", lambda: settings)
    with caplog.at_level(logging.WARNING, logger=env.__name__):
        assert env._webui_paths_section() == {}
    assert "PermissionError" in caplog.text
    assert "private-marker" not in caplog.text


@pytest.mark.parametrize(
    "jxlpy,pillow_jxl", [(True, True), (True, False), (False, True), (False, False)]
)
def test_jxl_extensions_registered_once(monkeypatch, jxlpy, pillow_jxl):
    plugin = SimpleNamespace(JXLImagePlugin=object())
    monkeypatch.setitem(sys.modules, "jxlpy", plugin if jxlpy else None)
    monkeypatch.setitem(sys.modules, "pillow_jxl", plugin if pillow_jxl else None)
    monkeypatch.setitem(
        sys.modules, "library.jpeg_xl_util", SimpleNamespace(get_jxl_size=object())
    )
    # Run module initialization without changing any already-imported extension list.
    source = Path(__file__).parents[1] / "library/datasets/image_utils.py"
    extensions = runpy.run_path(str(source))["IMAGE_EXTENSIONS"]
    expected = int(jxlpy or pillow_jxl)
    assert extensions.count(".jxl") == extensions.count(".JXL") == expected


@pytest.fixture
def resume_hessian(tmp_path, monkeypatch):
    from library.quantization import qtip_hessian_collect as collect

    name = "blocks.0.attn.to_q"
    cached = collect.resolve_hessian_file(tmp_path, name)
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.touch()
    monkeypatch.setattr(collect, "qtip_candidate_paths", lambda *args, **kwargs: [name])

    def resume(error):
        load = Mock(side_effect=error)
        monkeypatch.setattr(collect, "load_qtip_hessian", load)
        result = collect.collect_qtip_hessian(
            model=collect.torch.nn.Module(),
            family="krea2_raw",
            output_dir=tmp_path,
            synthetic=True,
            resume=True,
            dry_run=True,
        )
        load.assert_called_once_with(cached)
        return result

    return name, resume


@pytest.mark.parametrize("error_type", [OSError, ValueError, RuntimeError])
def test_unreadable_hessian_is_pending(resume_hessian, error_type, caplog):
    name, resume = resume_hessian
    with caplog.at_level(logging.WARNING):
        result = resume(error_type("private-marker"))
    assert result["pending_modules"] == [name]
    assert result["skipped"] == 0
    assert any(name in msg and error_type.__name__ in msg for msg in caplog.messages)
    assert "private-marker" not in caplog.text


def test_hessian_memory_errors_propagate(resume_hessian):
    import torch

    _, resume = resume_hessian
    for error in (
        MemoryError(),
        torch.OutOfMemoryError(),
        RuntimeError("CUDA out of memory"),
        OSError(errno.ENOMEM, "cannot allocate memory"),
    ):
        with pytest.raises(type(error)) as caught:
            resume(error)
        assert caught.value is error


@pytest.mark.parametrize(
    "raw,reason", [("private-marker", "ValueError"), ([], "TypeError")]
)
def test_invalid_lokr_factor_warns_once_and_infers_from_weights(raw, reason, caplog):
    import torch

    from networks.plugins import lokr

    ctx = SimpleNamespace(
        metadata={"ss_lokr_factor": raw},
        state={},
        lora_name="layer",
        value=torch.ones(3, 3),
        modules_dim={},
        modules_alpha={},
        plain_module_names=set(),
    )
    with caplog.at_level(logging.WARNING, logger=lokr.__name__):
        for ctx.key in ("layer.lokr_w1", "layer.lokr_w2"):
            assert lokr._detect_from_weights(ctx)
    detected = lokr._finish_weight_detection(
        ctx.state, ctx.modules_dim, ctx.modules_alpha
    )
    assert detected["plugin_args"]["lokr_factor"] == 3
    warnings = [msg for msg in caplog.messages if "ss_lokr_factor" in msg]
    assert len(warnings) == 1 and reason in warnings[0]
    assert "private-marker" not in caplog.text


def test_pp_step_uses_only_combined_symmetry_check():
    source = Path(__file__).parents[1] / "library/training/pp/transactions.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    transaction = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PpFp16Transaction"
    )
    methods = {
        node.name: node
        for node in transaction.body
        if isinstance(node, ast.FunctionDef)
    }
    assert "_assert_next_scale_agreement" not in methods
    assert "_assert_step_symmetry" in methods
    assert any(
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "_assert_step_symmetry"
        and [arg.id for arg in call.args if isinstance(arg, ast.Name)]
        == ["next_scale", "skipped"]
        for call in ast.walk(methods["step"])
    )
