from __future__ import annotations

import base64
from io import BytesIO

import pytest
import tomlkit
from PIL import Image

from tests.web_config_test_support import _patch_config_service_paths, _write_minimal_config_tree
from web.services import config_service
from web.services.config import mask_editor as masks

FILE = "configs/datasets/manual-mask.toml"


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    _write_minimal_config_tree(tmp_path)
    _patch_config_service_paths(monkeypatch, tmp_path)
    for directory in ["source/nested", "training/nested", "source-two", "training-two"]:
        (tmp_path / directory).mkdir(parents=True)
    Image.new("RGB", (80, 60), (80, 120, 200)).save(tmp_path / "source/nested/photo.jpg")
    Image.new("RGB", (64, 48), (80, 120, 200)).save(tmp_path / "training/nested/photo.png")
    config_service.save_dataset_preset(FILE, [{
        "source_dir": "source", "image_dir": "training", "cache_dir": "cache",
        "mask_mode": "none", "num_repeats": 1,
    }, {
        "source_dir": "source-two", "image_dir": "training-two", "cache_dir": "cache-two",
        "mask_mode": "none", "num_repeats": 1,
    }], {"resolution": 64, "enable_bucket": False})
    return tmp_path


def png(size=(64, 48), value=0):
    output = BytesIO()
    image = Image.new("L", size, value)
    image.paste(255, (0, 0, size[0] // 2, size[1]))
    image.save(output, format="PNG")
    return output.getvalue()


def test_save_reload_apply_and_training_loader(dataset):
    from library.datasets.image_utils import load_mask_from_dir

    source = "source/nested/photo.jpg"
    before = masks.read_mask(FILE, 0, source, "anima")
    assert before["basis"] == "training"
    assert (before["width"], before["height"]) == (64, 48)
    result = masks.save_mask(FILE, 0, source, before["revision"], png(), "anima")
    after = masks.read_mask(FILE, 0, source, "anima")
    assert result["revision"] == after["revision"] != before["revision"]
    assert after["has_mask"]
    decoded = Image.open(BytesIO(base64.b64decode(after["mask_url"].split(",")[1])))
    assert decoded.getpixel((0, 0)) == 255 and decoded.getpixel((63, 0)) == 0
    assert masks.list_masks(FILE, 0)["images"][0]["has_mask"]
    # Save alone must not silently change training semantics.
    assert config_service.load_dataset_preset(FILE)["datasets"][0]["mask_mode"] == "none"
    listing = masks.list_masks(FILE, 0)
    masks.apply_masks(FILE, 0, listing["config_revision"])
    row = config_service.load_dataset_preset(FILE)["datasets"][0]
    assert row["mask_mode"] == "external" and row["alpha_mask"] is True
    tensor = load_mask_from_dir(str(dataset / row["mask_dir"]),
                               str(dataset / "training/nested/photo.png"), (64, 48),
                               str(dataset / "training"))
    assert tensor is not None and tensor[0, 0] == 1 and tensor[0, -1] == 0
    assert not list((dataset / "source").rglob("*_mask.png"))


def test_batch_apply_uses_explicit_targets_and_one_atomic_config_write(dataset):
    page = masks.list_masks(FILE, 0)
    result = masks.apply_masks(FILE, 0, page["config_revision"], [0, 1])
    rows = config_service.load_dataset_preset(FILE)["datasets"]
    assert result["indices"] == [0, 1]
    assert len(rows) == 2
    assert all(row["mask_mode"] == "external" for row in rows)
    assert all(row["mask_dir"] == page["mask_dir"] for row in rows)

    before = (dataset / FILE).read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        masks.apply_masks(FILE, 0, masks.list_masks(FILE, 0)["config_revision"], [0, 0])
    with pytest.raises(ValueError, match="范围"):
        masks.apply_masks(FILE, 0, masks.list_masks(FILE, 0)["config_revision"], [0, 2])
    assert (dataset / FILE).read_text(encoding="utf-8") == before


def test_conflicts_and_invalid_images_are_non_destructive(dataset):
    source = "source/nested/photo.jpg"
    before = masks.read_mask(FILE, 0, source, "anima")
    for content in [b"not an image", png((1, 1))]:
        with pytest.raises((ValueError, OSError)):
            masks.save_mask(FILE, 0, source, before["revision"], content, "anima")
    with pytest.raises(masks.MaskConflict):
        masks.save_mask(FILE, 0, source, "stale", png(), "anima")
    assert not masks.read_mask(FILE, 0, source, "anima")["has_mask"]
    masks.save_mask(FILE, 0, source, before["revision"], png(), "anima")
    with pytest.raises(masks.MaskConflict):
        masks.save_mask(FILE, 0, source, before["revision"], png(value=255), "anima")


def test_paths_and_symlinks_fail_closed(dataset):
    with pytest.raises(ValueError):
        masks.read_mask(FILE, 0, "training/nested/photo.png", "anima")
    with pytest.raises(ValueError):
        masks.read_mask(FILE, -1, "source/nested/photo.jpg", "anima")
    page = masks.list_masks(FILE, 0)
    root = dataset / page["mask_dir"]
    root.mkdir(parents=True)
    (root / "nested").symlink_to(dataset / "source/nested", target_is_directory=True)
    with pytest.raises(ValueError, match="越界"):
        masks.read_mask(FILE, 0, "source/nested/photo.jpg", "anima")


def test_projected_geometry_matches_preprocessing(dataset):
    from library.preprocess.images import process_image

    (dataset / "training/nested/photo.png").unlink()
    path = dataset / "source/nested/photo.jpg"
    pattern = Image.new("RGB", (80, 60))
    pattern.putdata([(x * 3 % 256, y * 4 % 256, (x + y) * 2 % 256)
                     for y in range(60) for x in range(80)])
    exif = Image.Exif()
    exif[274] = 6
    pattern.save(path, exif=exif)
    process_image(path, dataset / "expected", ((64, 64), 256, 2048, 64, True, False, False))
    result = masks.read_mask(FILE, 0, "source/nested/photo.jpg", "anima")
    assert result["basis"] == "projected"
    actual = Image.open(BytesIO(base64.b64decode(result["image_url"].split(",")[1])))
    expected = Image.open(dataset / "expected/photo.png")
    assert actual.size == expected.size == (64, 64)
    assert actual.tobytes() == expected.tobytes()
    assert actual.getexif().get(274) is None


def test_projected_geometry_passes_model_family_to_the_bucket_selector(
    dataset, monkeypatch,
):
    from web.services.config import mask_editor_geometry as geometry

    seen: dict[str, str] = {}

    def selector(settings, model_family):
        seen["family"] = model_family
        return lambda width, height: (width, height)

    monkeypatch.setattr(geometry, "_source_bucket_selector", selector)
    (dataset / "training/nested/photo.png").unlink()
    masks.read_mask(FILE, 0, "source/nested/photo.jpg", "qwen_image_2_1")
    assert seen["family"] == "qwen_image_2_1"


def test_projected_geometry_uses_the_family_specific_bucket(dataset, monkeypatch):
    from web.services.config import mask_editor_geometry as geometry

    sizes = {"anima": (64, 64), "qwen_image_2_1": (32, 32)}

    def selector(_settings, model_family):
        size = sizes[model_family]
        return lambda _width, _height: size

    monkeypatch.setattr(geometry, "_source_bucket_selector", selector)
    (dataset / "training/nested/photo.png").unlink()
    anima = masks.read_mask(FILE, 0, "source/nested/photo.jpg", "anima")
    qwen = masks.read_mask(FILE, 0, "source/nested/photo.jpg", "qwen_image_2_1")
    assert (anima["width"], anima["height"]) == (64, 64)
    assert (qwen["width"], qwen["height"]) == (32, 32)


def test_service_projection_requires_an_explicit_model_family(dataset):
    (dataset / "training/nested/photo.png").unlink()
    with pytest.raises(TypeError):
        masks.read_mask(FILE, 0, "source/nested/photo.jpg")
    with pytest.raises(TypeError):
        masks.save_mask(FILE, 0, "source/nested/photo.jpg", "revision", png())


def test_apply_preserves_comments_and_unrelated_fields(dataset):
    path = dataset / FILE
    content = path.read_text()
    path.write_text("# keep this comment\n" + content)
    page = masks.list_masks(FILE, 0)
    masks.apply_masks(FILE, 0, page["config_revision"])
    assert path.read_text().startswith("# keep this comment\n")
    assert tomlkit.parse(path.read_text())["datasets"][0]["subsets"][0]["num_repeats"] == 1
    with pytest.raises(masks.MaskConflict):
        masks.apply_masks(FILE, 0, page["config_revision"])


def test_locked_preset_cannot_write_masks(dataset, monkeypatch):
    original = masks.presets.load_dataset_preset
    def locked(file):
        result = original(file)
        result["readonly"] = True
        return result
    monkeypatch.setattr(masks.presets, "load_dataset_preset", locked)
    before = masks.read_mask(FILE, 0, "source/nested/photo.jpg", "anima")
    with pytest.raises(PermissionError):
        masks.save_mask(FILE, 0, "source/nested/photo.jpg", before["revision"], png(), "anima")


def test_duplicate_stems_cannot_overwrite_each_other(dataset):
    Image.new("RGB", (80, 60)).save(dataset / "source/nested/photo.png")
    with pytest.raises(ValueError, match="重名"):
        masks.read_mask(FILE, 0, "source/nested/photo.jpg", "anima")


def test_legacy_auto_masks_are_loaded_and_applied_in_place(dataset):
    path = dataset / FILE
    path.write_text(path.read_text().replace('mask_mode = "none"', 'mask_mode = "auto"'))
    legacy = dataset / "masks/sam/nested"
    legacy.mkdir(parents=True)
    (legacy / "photo_mask.png").write_bytes(png())
    page = masks.list_masks(FILE, 0)
    assert page["mask_dir"] == "masks/sam"
    assert masks.read_mask(FILE, 0, "source/nested/photo.jpg", "anima")["has_mask"]
    masks.apply_masks(FILE, 0, page["config_revision"])
    assert config_service.load_dataset_preset(FILE)["datasets"][0]["mask_dir"] == "masks/sam"


def test_mask_directory_cannot_overwrite_source_assets(dataset):
    path = dataset / FILE
    path.write_text(path.read_text().replace('mask_mode = "none"',
                    'mask_mode = "external"\nmask_dir = "source"'))
    with pytest.raises(ValueError, match="独立目录"):
        masks.list_masks(FILE, 0)


def test_list_masks_is_lightweight_and_loads_preset_once(dataset, monkeypatch):
    from web.services.config import dataset_media

    calls = 0
    original = masks.presets.load_dataset_preset

    def load_once(file):
        nonlocal calls
        calls += 1
        return original(file)

    def unexpected(*_args, **_kwargs):
        raise AssertionError("mask listing must not read preview metadata")

    monkeypatch.setattr(masks.presets, "load_dataset_preset", load_once)
    monkeypatch.setattr(masks.presets, "list_dataset_preset_images", unexpected)
    monkeypatch.setattr(masks.presets, "resolve_dataset_preview_image", unexpected)
    monkeypatch.setattr(dataset_media, "_dataset_image_preview_meta", unexpected)
    monkeypatch.setattr(dataset_media, "_dataset_caption_meta", unexpected)
    monkeypatch.setattr(dataset_media, "_dataset_image_dimensions", unexpected)

    page = masks.list_masks(FILE, 0)
    assert calls == 1
    assert page["total"] == page["returned"] == 1
    assert len(page["images"]) == 1
    image = page["images"][0]
    assert {key: value for key, value in image.items() if key != "thumbnail_url"} == {
        "file": "source/nested/photo.jpg",
        "name": "photo.jpg",
        "url": "/api/config/dataset-presets/image?file=configs/datasets/manual-mask.toml"
               "&dataset_index=0&source=source&image=source/nested/photo.jpg",
        "has_mask": False,
    }
    assert image["thumbnail_url"].startswith(
        "/api/config/dataset-presets/thumbnail?file=configs/datasets/manual-mask.toml"
    )
    assert "&v=" in image["thumbnail_url"]


def test_list_masks_pagination_and_mask_status(dataset):
    source = dataset / "source/nested"
    for index in range(50):
        (source / f"image-{index:02d}.jpg").write_bytes(b"image bytes")
    first = masks.list_masks(FILE, 0)
    root = dataset / first["mask_dir"]
    (root / "nested").mkdir(parents=True)
    (root / "nested/image-00_mask.png").write_bytes(png())
    (root / "image-01_mask.png").write_bytes(png())
    first = masks.list_masks(FILE, 0)
    second = masks.list_masks(FILE, 0, offset=first["next_offset"])
    assert (first["total"], first["returned"], first["next_offset"]) == (51, 48, 48)
    assert first["has_more_after"] and not first["has_more_before"]
    assert {item["name"] for item in first["images"] if item["has_mask"]} == {
        "image-00.jpg", "image-01.jpg",
    }
    assert (second["offset"], second["returned"], second["next_offset"]) == (48, 3, 51)
    assert second["has_more_before"] and not second["has_more_after"]
    assert all(not item["has_mask"] for item in second["images"])


def test_list_masks_rejects_source_symlink_escape(dataset):
    outside = dataset / "outside.jpg"
    outside.write_bytes(b"not opened")
    (dataset / "source/escape.jpg").symlink_to(outside)
    with pytest.raises(ValueError, match="图片不属于"):
        masks.list_masks(FILE, 0)


def test_list_masks_rejects_symlink_to_non_image(dataset):
    (dataset / "source/not-image.txt").write_text("caption")
    (dataset / "source/alias.jpg").symlink_to(dataset / "source/not-image.txt")
    with pytest.raises(ValueError, match="只允许读取数据集图片"):
        masks.list_masks(FILE, 0)


def test_http_round_trip_and_conflict_status(dataset):
    import asyncio
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from web.routes.mask_editor import setup_mask_editor_routes

    async def exercise():
        app = web.Application()
        setup_mask_editor_routes(app)
        async with TestClient(TestServer(app)) as client:
            params = {
                "file": FILE, "dataset_index": "0", "model_family": "anima",
                "image": "source/nested/photo.jpg",
            }
            response = await client.get("/api/config/dataset-masks/image", params=params)
            assert response.status == 200 and response.headers["Cache-Control"] == "no-store"
            revision = (await response.json())["revision"]
            headers = {"Content-Type": "image/png", "If-Match": revision}
            missing_save_family = await client.put(
                "/api/config/dataset-masks/image",
                params={"file": FILE, "dataset_index": "0", "image": "source/nested/photo.jpg"},
                headers=headers,
                data=png(),
            )
            assert missing_save_family.status == 400
            assert "model_family" in (await missing_save_family.json())["error"]
            response = await client.put("/api/config/dataset-masks/image", params=params, headers=headers, data=png())
            assert response.status == 200
            response = await client.put("/api/config/dataset-masks/image", params=params, headers=headers, data=png())
            assert response.status == 409
            response = await client.put("/api/config/dataset-masks/image", params=params, data=b"invalid")
            assert response.status == 415
            assert (await response.json())["ok"] is False
            listing = await client.get("/api/config/dataset-masks", params={
                "file": FILE, "dataset_index": "0",
            })
            assert listing.status == 200
            config_revision = (await listing.json())["config_revision"]
            unknown_list = await client.get("/api/config/dataset-masks", params={
                "file": FILE, "dataset_index": "0", "model_family": "unknown_family",
            })
            assert unknown_list.status == 400
            unknown_apply = await client.post(
                "/api/config/dataset-masks/apply",
                params={
                    "file": FILE, "dataset_index": "0",
                    "model_family": "unknown_family",
                },
                headers={"If-Match": config_revision},
                json={"indices": [0]},
            )
            assert unknown_apply.status == 400
            before_apply = (dataset / FILE).read_bytes()
            malformed = await client.post(
                "/api/config/dataset-masks/apply",
                params={"file": FILE, "dataset_index": "0"},
                headers={"If-Match": config_revision, "Content-Type": "application/json"},
                data="{",
            )
            assert malformed.status == 400
            assert (await malformed.json())["ok"] is False
            assert (dataset / FILE).read_bytes() == before_apply
            response = await client.post(
                "/api/config/dataset-masks/apply",
                params={"file": FILE, "dataset_index": "0"},
                headers={"If-Match": config_revision},
                json={"indices": [0, 1]},
            )
            assert response.status == 200
            assert (await response.json())["indices"] == [0, 1]
            stale = await client.post(
                "/api/config/dataset-masks/apply",
                params={"file": FILE, "dataset_index": "0"},
                headers={"If-Match": config_revision},
                json={"indices": [0, 1]},
            )
            assert stale.status == 409
            invalid = await client.post(
                "/api/config/dataset-masks/apply",
                params={"file": FILE, "dataset_index": "0"},
                json={"indices": [0, "1"]},
            )
            assert invalid.status == 400
            response = await client.get("/api/config/dataset-masks", params={
                "file": FILE, "dataset_index": "bad", "model_family": "anima",
            })
            assert response.status == 400
            assert (await response.json())["ok"] is False
            response = await client.get("/api/config/dataset-masks", params={
                "file": FILE, "model_family": "anima", "offset": "bad",
            })
            assert response.status == 400
            assert (await response.json())["ok"] is False
            missing_family = await client.get(
                "/api/config/dataset-masks/image",
                params={"file": FILE, "dataset_index": "0", "image": "source/nested/photo.jpg"},
            )
            assert missing_family.status == 400
            assert "model_family" in (await missing_family.json())["error"]
            empty_family = await client.get(
                "/api/config/dataset-masks/image",
                params={
                    "file": FILE, "dataset_index": "0", "model_family": "",
                    "image": "source/nested/photo.jpg",
                },
            )
            assert empty_family.status == 400
            unknown_family = await client.get(
                "/api/config/dataset-masks/image",
                params={
                    "file": FILE, "dataset_index": "0",
                    "model_family": "unknown_family",
                    "image": "source/nested/photo.jpg",
                },
            )
            assert unknown_family.status == 400
            assert "model_family" in (await unknown_family.json())["error"]
            response = await client.post(
                "/api/config/dataset-masks/apply",
                params={"file": FILE, "dataset_index": "bad"},
                json={"indices": [0]},
            )
            assert response.status == 400
            assert (await response.json())["ok"] is False
    asyncio.run(exercise())


def test_http_binary_streaming_and_etag_caching(dataset):
    import asyncio
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from web.routes.mask_editor import setup_mask_editor_routes

    async def exercise():
        app = web.Application()
        setup_mask_editor_routes(app)
        async with TestClient(TestServer(app)) as client:
            params = {
                "file": FILE,
                "dataset_index": "0",
                "image": "source/nested/photo.jpg",
                "binary": "1",
                "model_family": "anima",
            }
            for endpoint in ("base", "raw"):
                missing = {k: v for k, v in params.items() if k != "model_family"}
                rejected = await client.get(f"/api/config/dataset-masks/{endpoint}", params=missing)
                assert rejected.status == 400
                assert "model_family" in (await rejected.json())["error"]
            meta_resp = await client.get("/api/config/dataset-masks/image", params=params)
            assert meta_resp.status == 200
            meta = await meta_resp.json()
            assert meta["image_url"].startswith("/api/config/dataset-masks/base?")
            assert meta["mask_url"] == ""
            assert meta["has_mask"] is False

            base_resp = await client.get(meta["image_url"])
            assert base_resp.status == 200
            assert base_resp.headers["Cache-Control"] == "private, max-age=86400"
            etag = base_resp.headers["ETag"]
            other = await (await client.get("/api/config/dataset-masks/image", params={**params, "model_family": "qwen_image_2_1"})).json()
            assert other["revision"] != meta["revision"]
            other_base = await client.get(other["image_url"], headers={"If-None-Match": etag})
            assert other_base.status == 200 and other_base.headers["ETag"] != etag
            await other_base.read()
            base_bytes = await base_resp.read()
            with Image.open(BytesIO(base_bytes)) as img:
                assert img.size == (64, 48)

            not_modified = await client.get(meta["image_url"], headers={"If-None-Match": etag})
            assert not_modified.status == 304

            save_resp = await client.put(
                "/api/config/dataset-masks/image",
                params=params,
                headers={"Content-Type": "image/png", "If-Match": meta["revision"]},
                data=png(),
            )
            assert save_resp.status == 200

            after_meta = await (await client.get("/api/config/dataset-masks/image", params=params)).json()
            assert after_meta["has_mask"] is True
            assert after_meta["mask_url"].startswith("/api/config/dataset-masks/raw?")
            raw_resp = await client.get(after_meta["mask_url"])
            assert raw_resp.status == 200
            assert raw_resp.headers["Cache-Control"] == "private, max-age=86400"
            with Image.open(BytesIO(await raw_resp.read())) as mask_img:
                assert mask_img.getpixel((0, 0)) == 255 and mask_img.getpixel((63, 0)) == 0

            raw_304 = await client.get(
                after_meta["mask_url"],
                headers={"If-None-Match": raw_resp.headers["ETag"]},
            )
            assert raw_304.status == 304

    asyncio.run(exercise())
