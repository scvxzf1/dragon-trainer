"""Exercise both WebUI weight checks against the same on-disk settings."""

import asyncio
import shutil
from pathlib import Path

import pytest
import toml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from tests.training_resume_test_support import _write_continue_lora_weight
from tests.web_config_test_support import (
    _write_selected_checkpoint_preflight_config,
    _write_valid_anima_caches,
)
from web.routes.training import setup_training_routes
from web.services import settings_service, training_service


def _check_routes(
    root: Path, monkeypatch, weight: Path, *, output_root: Path | None, output_dir: Path
):
    cfg = {
        "output_dir": str(output_dir),
        "network_weights": str(weight),
        "dim_from_weights": True,
        "dataset_config": "",
    }
    _write_selected_checkpoint_preflight_config(root, monkeypatch, [toml.dumps(cfg)])
    if output_dir == output_root:
        # A destination under the configured root also triggers runtime cache checks.
        images = root / "image_dataset"
        shutil.copytree(images / "selected", images / "selected_resized")
        _write_valid_anima_caches(
            images / "selected_resized/sample.png", images / "selected_lora_cache"
        )
    monkeypatch.setattr(training_service, "ROOT", root)
    monkeypatch.setattr(settings_service, "ROOT", root)
    if output_root is not None:
        (root / "configs/web-ui-settings.toml").write_text(
            toml.dumps({"global": {"output_root": str(output_root)}}), encoding="utf-8"
        )

    async def request():
        app = web.Application()
        setup_training_routes(app)
        config = {"methods_subdir": "imported", "config_file": "configs/imported/selected.toml"}
        async with TestClient(TestServer(app)) as client:
            inspected = await client.post(
                "/api/training/continue-lora/inspect", json={**config, "path": str(weight)}
            )
            preflight = await client.post("/api/training/preflight", json=config)
            result = await preflight.json()
            assert preflight.status == 200, result
            (check,) = [item for item in result["checks"] if item["key"] == "network_weights"]
            return inspected.status, await inspected.json(), result, check

    return asyncio.run(request())


@pytest.mark.parametrize("location", ["external", "relative", "default"])
def test_hotstart_allowed_weights(tmp_path, monkeypatch, location):
    root = tmp_path / "project"
    output = tmp_path / "external"
    if location == "external":
        weight = output / "run/training_output/demo.safetensors"
    elif location == "relative":
        weight = Path("weights/demo.safetensors")
    else:
        output = None
        weight = Path("output/runs/demo.safetensors")
    target = _write_continue_lora_weight(root / weight)

    status, info, result, check = _check_routes(
        root, monkeypatch, weight, output_root=output, output_dir=root / "new-run"
    )
    assert status == 200 and info["compatible"], info
    assert info["abs_path"] == str(target.resolve())
    assert info["path"] == check["path"] == weight.as_posix()
    assert result["ok"], result["errors"]
    assert check["level"] == "ok"
    assert "将从权重读取维度" in check["message"]


def test_hotstart_displays_inspected_path_when_output_dir_matches_root(tmp_path, monkeypatch):
    output = tmp_path / "external"
    monkeypatch.setenv("TRACK_C_RUN", "other")
    target = _write_continue_lora_weight(output / "$TRACK_C_RUN/demo.safetensors")
    link = output / "latest.safetensors"
    link.symlink_to(target)

    status, info, result, check = _check_routes(
        tmp_path / "project", monkeypatch, link, output_root=output, output_dir=output
    )
    assert status == 200 and info["compatible"], info
    assert result["ok"], result["errors"]
    assert check["path"] == info["abs_path"] == str(target.resolve())


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("outside", "路径超出允许范围"),
        ("symlink", "路径超出允许范围"),
        ("parent", "路径不允许包含 .."),
        ("suffix", "只支持 .safetensors"),
        ("default", "路径超出允许范围"),
    ],
)
def test_hotstart_rejects_unsafe_weights(tmp_path, monkeypatch, case, error):
    output = tmp_path / "external"
    output.mkdir()
    # Setting output_dir to the outside file's parent must not grant access.
    untrusted = tmp_path / "untrusted"
    weight = _write_continue_lora_weight(untrusted / "demo.safetensors")
    if case == "symlink":
        link = output / weight.name
        link.symlink_to(weight)
        weight = link
    elif case == "parent":
        _write_continue_lora_weight(output / weight.name)
        weight = output / ".." / output.name / weight.name
    elif case == "suffix":
        weight = _write_continue_lora_weight(output / "demo.txt")

    status, info, result, check = _check_routes(
        tmp_path / "project",
        monkeypatch,
        weight,
        output_root=None if case == "default" else output,
        output_dir=untrusted,
    )
    assert status == 400 and not info["ok"]
    assert error in info["error"]
    assert not result["ok"] and check in result["errors"]
    assert check["message"] == f"热启动权重不可用：{info['error']}"
