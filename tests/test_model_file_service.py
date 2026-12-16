from __future__ import annotations

import asyncio
import errno
from pathlib import Path
import threading

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest
import toml

from web.routes.settings import setup_settings_routes
from web.services import model_file_service, settings_service


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ANIMA_HOME", str(tmp_path))
    monkeypatch.setattr(settings_service, "SETTINGS_FILE", tmp_path / "settings.toml")
    return tmp_path


def _configure(home: Path, **paths: str) -> None:
    (home / "settings.toml").write_text(toml.dumps({"global": paths}), encoding="utf-8")


def test_filter_sort_page_and_parent_contract(home: Path) -> None:
    models = home / "models"
    models.mkdir()
    for name in ("Z-folder", "a-folder", ".private"):
        (models / name).mkdir()
    for name in ("z.safetensors", "A.BIN", "b.pt", "c.pth", "d.ckpt", "e.gguf", "readme.txt", ".secret.pt"):
        (models / name).touch()
    payload = model_file_service.list_model_files(limit=3)
    assert payload == {
        "ok": True,
        "roots": [{"name": "models", "path": str(models)}],
        "directory": str(models),
        "parent": str(home),
        "selected_file": None,
        "entries": [
            {"name": "a-folder", "path": str(models / "a-folder"), "kind": "directory"},
            {"name": "Z-folder", "path": str(models / "Z-folder"), "kind": "directory"},
            {"name": "A.BIN", "path": str(models / "A.BIN"), "kind": "file", "size_bytes": 0},
        ],
        "offset": 0, "next_offset": 3, "total": 8, "truncated": False,
    }
    next_page = model_file_service.list_model_files(str(models), offset=3, limit=200)
    assert [entry["name"] for entry in next_page["entries"]] == ["b.pt", "c.pth", "d.ckpt", "e.gguf", "z.safetensors"]
    assert next_page["next_offset"] is None
    assert model_file_service.list_model_files(str(models / "a-folder"))["parent"] == str(models)


def test_roots_expand_server_settings_and_deduplicate(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights = home / "external"
    weights.mkdir()
    (weights / "dit.pt").touch()
    monkeypatch.setenv("MODEL_BROWSER_WEIGHTS", str(weights))
    monkeypatch.setenv("HOME", str(home))
    _configure(home, pretrained_model_name_or_path="$MODEL_BROWSER_WEIGHTS/dit.pt", qwen3="~/external", vae="external/missing.safetensors")
    before = (home / "settings.toml").read_bytes()
    payload = model_file_service.list_model_files()
    assert payload["roots"] == [
        {"name": "models", "path": str(home / "models")},
        {"name": "external", "path": str(weights)},
    ]
    assert payload["directory"] == str(weights)
    assert (home / "settings.toml").read_bytes() == before


def test_missing_roots_fall_back_to_home_but_explicit_missing_is_404(home: Path) -> None:
    payload = model_file_service.list_model_files()
    assert payload["directory"] == str(home)
    assert payload["entries"] == []
    with pytest.raises(FileNotFoundError):
        model_file_service.list_model_files(str(home / "models"))


def test_arbitrary_directory_parent_to_root_and_file_target(home: Path) -> None:
    models = home / "models"
    models.mkdir()
    outside = home / "outside"
    outside.mkdir()
    weight = outside / "secret.pt"
    weight.write_bytes(b"12345")
    (models / "escape").symlink_to(outside, target_is_directory=True)
    (models / "escape.pt").symlink_to(weight)
    (models / ".hidden").mkdir()
    (models / "visible").mkdir()
    (models / "real.pt").touch()

    assert [entry["name"] for entry in model_file_service.list_model_files()["entries"]] == [
        "escape", "visible", "escape.pt", "real.pt"
    ]
    outside_payload = model_file_service.list_model_files(str(outside))
    assert outside_payload["directory"] == str(outside)
    assert outside_payload["parent"] == str(home)
    assert outside_payload["entries"] == [
        {"name": "secret.pt", "path": str(weight), "kind": "file", "size_bytes": 5}
    ]
    file_payload = model_file_service.list_model_files(str(weight))
    assert file_payload["directory"] == str(outside)
    assert file_payload["selected_file"] == str(weight)

    root_payload = model_file_service.list_model_files("/")
    assert root_payload["directory"] == "/"
    assert root_payload["parent"] is None

    with pytest.raises(ValueError, match=r"\.\."):
        model_file_service.list_model_files(str(models / ".." / "outside"))


def test_filesystem_roots_cannot_be_granted_by_settings(home: Path) -> None:
    _configure(home, pretrained_model_name_or_path="/", qwen3="/missing.pt", vae="C:\\")
    assert model_file_service.list_model_files()["roots"] == [{"name": "models", "path": str(home / "models")}]


@pytest.mark.parametrize("kwargs", [{"offset": -1}, {"limit": 0}, {"limit": 201}, {"directory": ""}])
def test_invalid_arguments(home: Path, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        model_file_service.list_model_files(**kwargs)


def test_large_directory_scan_is_bounded(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = home / "models"
    models.mkdir()
    for index in range(6):
        (models / f"{index}.pt").touch()
    monkeypatch.setattr(model_file_service, "MAX_DIRECTORY_ENTRIES", 3)
    payload = model_file_service.list_model_files()
    assert payload["truncated"] is True
    assert payload["total"] == len(payload["entries"]) == 3


def test_route_status_and_read_only_contract(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = home / "models"
    models.mkdir()
    (models / "dit.pt").touch()

    async def run() -> None:
        app = web.Application()
        setup_settings_routes(app)
        async with TestServer(app) as server, TestClient(server) as client:
            for query, status in (
                ({}, 200), ({"directory": str(home)}, 200),
                ({"directory": str(models / "missing")}, 404),
                ({"directory": str(models / "..")}, 400),
                ({"limit": "no"}, 400), ({"offset": "-1"}, 400),
                ({"directory": str(models / ("x" * 300))}, 400),
            ):
                response = await client.get("/api/settings/model-files", params=query)
                assert response.status == status
                assert (await response.json())["ok"] is (status == 200)
            (home / "settings.toml").write_text("[broken", encoding="utf-8")
            response = await client.get("/api/settings/model-files")
            assert response.status == 409
            (home / "settings.toml").unlink()

            def forbidden_scan(_path):
                raise PermissionError("denied")

            monkeypatch.setattr(model_file_service.os, "scandir", forbidden_scan)
            response = await client.get("/api/settings/model-files")
            assert response.status == 403

            def io_failure(_path):
                raise OSError(errno.EIO, "fixture error")

            monkeypatch.setattr(model_file_service.os, "scandir", io_failure)
            response = await client.get("/api/settings/model-files")
            assert response.status == 503
            assert (await response.json())["ok"] is False
    asyncio.run(run())


def test_route_performs_filesystem_work_off_event_loop(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import web.routes.settings as routes
    caller_thread = threading.get_ident()
    seen = []

    def list_files(directory, **kwargs):
        seen.append((threading.get_ident(), directory, kwargs))
        return {"ok": True}

    monkeypatch.setattr(routes, "list_model_files", list_files)

    async def run() -> None:
        app = web.Application()
        setup_settings_routes(app)
        async with TestServer(app) as server, TestClient(server) as client:
            response = await client.get("/api/settings/model-files?directory=models&offset=2&limit=10")
            assert response.status == 200
    asyncio.run(run())
    assert seen[0][0] != caller_thread
    assert seen[0][1:] == ("models", {"offset": 2, "limit": 10})


def test_locate_model_file_and_route(home: Path) -> None:
    models = home / "models"
    sub_a = models / "diffusion_models"
    sub_b = models / "text_encoders"
    dup_dir = models / "backup"
    for folder in (sub_a, sub_b, dup_dir):
        folder.mkdir(parents=True)
    target = sub_b / "qwen3.safetensors"
    target.write_bytes(b"123456")
    other = dup_dir / "qwen3.safetensors"
    other.write_bytes(b"12")
    (sub_a / "loop").symlink_to(models, target_is_directory=True)

    exact = model_file_service.locate_model_file("qwen3.safetensors", size_bytes=6, hint_dir=str(sub_a))
    assert [m["path"] for m in exact["matches"]] == [str(target)]
    assert exact["matches"][0]["exact_size"] is True

    multi = model_file_service.locate_model_file("qwen3.safetensors", hint_dir=str(sub_a))
    assert {m["path"] for m in multi["matches"]} == {str(target), str(other)}

    for bad in ("", "../x.pt", "sub/x.pt", "sub\\x.pt"):
        with pytest.raises(ValueError):
            model_file_service.locate_model_file(bad)

    async def run() -> None:
        app = web.Application()
        setup_settings_routes(app)
        async with TestServer(app) as server, TestClient(server) as client:
            resp = await client.post(
                "/api/settings/model-files/locate",
                json={"filename": "qwen3.safetensors", "size_bytes": 6, "hint_dir": str(sub_a)},
            )
            assert resp.status == 200
            body = await resp.json()
            assert body["matches"] == [{"path": str(target), "size_bytes": 6, "exact_size": True}]

            bad_resp = await client.post("/api/settings/model-files/locate", json={"filename": "../evil.pt"})
            assert bad_resp.status == 400
            assert (await bad_resp.json())["ok"] is False

    asyncio.run(run())
