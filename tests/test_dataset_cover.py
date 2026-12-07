from io import BytesIO
import base64
from pathlib import Path

from PIL import Image

from web.services.config import dataset_cover as cover
from tests.web_config_test_support import _patch_config_service_paths, _write_minimal_config_tree
from web.services import config_service


def test_cover_source_fallback_cache_and_small_thumbnail(tmp_path, monkeypatch):
    _write_minimal_config_tree(tmp_path)
    _patch_config_service_paths(monkeypatch, tmp_path)
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (500, 300), "red").save(images / "one.png")
    file = "configs/datasets/cover.toml"
    config_service.save_dataset_preset(file, [{"source_dir": "missing", "image_dir": "images", "num_repeats": 1}], {})
    result = cover.dataset_cover(file)
    with Image.open(BytesIO(base64.b64decode(result["image"].split(",", 1)[1]))) as image:
        assert max(image.size) <= 96
    monkeypatch.setattr(cover, "_detect", lambda *_: (_ for _ in ()).throw(AssertionError("cache miss")))
    assert cover.dataset_cover(file) == result


def test_cover_missing_empty_corrupt_and_symlink(tmp_path):
    resolve = lambda value: Path(value).resolve()
    assert "不存在" in cover._detect([{"source_dir": str(tmp_path / "missing")}], resolve)["reason"]
    assert cover._detect([{"source_dir": str(tmp_path)}], resolve)["image"] is None
    (tmp_path / "bad.png").write_bytes(b"broken")
    assert "读取失败" in cover._detect([{"source_dir": str(tmp_path)}], resolve)["reason"]
    (tmp_path / "bad.png").unlink()
    (tmp_path / "loop").symlink_to(tmp_path, target_is_directory=True)
    assert cover._detect([{"source_dir": str(tmp_path)}], resolve)["image"] is None


def test_cover_scan_limit_and_filter(tmp_path, monkeypatch):
    for index in range(5):
        Image.new("RGB", (3, 3)).save(tmp_path / f"{index}.png")
    resolve = lambda value: Path(value).resolve()
    row = {"source_dir": str(tmp_path), "path_pattern": "*.jpg"}
    monkeypatch.setattr(cover, "MAX_ENTRIES", 2)
    assert "扫描上限" in cover._detect([row], resolve)["reason"]
    monkeypatch.setattr(cover, "MAX_ENTRIES", 100)
    assert cover._detect([row], resolve)["image"] is None


def test_cover_invalid_path_rejected(tmp_path, monkeypatch):
    import pytest
    _write_minimal_config_tree(tmp_path)
    _patch_config_service_paths(monkeypatch, tmp_path)
    with pytest.raises(ValueError):
        cover.dataset_cover("../outside.toml")


def _cover_fixture(root, monkeypatch):
    _write_minimal_config_tree(root)
    _patch_config_service_paths(monkeypatch, root)
    monkeypatch.delenv('DRAGON_WEBUI_CACHE_DIR', raising=False)
    images = root / 'pictures' / 'nested'
    images.mkdir(parents=True)
    file = 'configs/datasets/cover.toml'
    config_service.save_dataset_preset(file, [{'source_dir': 'pictures', 'num_repeats': 1}], {})
    return file, images / 'test.png'


def test_persistent_cover_and_source_invalidation(tmp_path, monkeypatch):
    file, image = _cover_fixture(tmp_path, monkeypatch)
    assert cover.dataset_cover(file)['image'] is None
    Image.new('RGB', (20, 20), 'red').save(image)
    first = cover.dataset_cover(file)
    assert first['image']
    assert list((tmp_path / '.cache/webui-covers-v1').glob('*.json'))
    assert list((tmp_path / '.cache/webui-thumbs-v1').iterdir())
    cover.clear_cover_cache()
    with monkeypatch.context() as m:
        m.setattr(cover, '_detect', lambda *_: (_ for _ in ()).throw(AssertionError('unexpected rescan')))
        assert cover.dataset_cover(file) == first
    Image.new('RGB', (31, 32), 'blue').save(image)
    assert cover.dataset_cover(file)['image'] != first['image']
    image.unlink()
    assert cover.dataset_cover(file)['image'] is None
    cache_file, = (tmp_path / '.cache/webui-covers-v1').glob('*.json')
    cache_file.write_text('{')
    cover.clear_cover_cache()
    assert cover.dataset_cover(file)['image'] is None


def test_cold_scans_deduplicated_and_parallel(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    file, image = _cover_fixture(tmp_path, monkeypatch)
    Image.new('RGB', (4, 4)).save(image)
    other = 'configs/datasets/other.toml'
    (tmp_path / other).write_bytes((tmp_path / file).read_bytes())
    detect = cover._detect
    gate = Barrier(2, timeout=5)
    calls = []

    def blocked(*args):
        calls.append(True)
        gate.wait()
        return detect(*args)

    monkeypatch.setattr(cover, '_detect', blocked)
    with ThreadPoolExecutor(max_workers=3) as pool:
        a, b, c = pool.map(cover.dataset_cover, [file, file, other])
    assert a == b == c and a['image']
    assert len(calls) == 2


def test_cover_etag_revalidation_and_error_headers(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from web.routes.config import handle_dataset_preset_cover

    file, image = _cover_fixture(tmp_path, monkeypatch)
    Image.new('RGB', (4, 4)).save(image)
    request = SimpleNamespace(query={'file': file}, headers={})
    response = asyncio.run(handle_dataset_preset_cover(request))
    assert response.status == 200 and 'private' in response.headers['Cache-Control']
    request.headers['If-None-Match'] = response.headers['ETag']
    assert asyncio.run(handle_dataset_preset_cover(request)).status == 304
    image.unlink()
    assert asyncio.run(handle_dataset_preset_cover(request)).status == 200
    request.query['file'] = '../outside.toml'
    assert 'no-store' in asyncio.run(handle_dataset_preset_cover(request)).headers['Cache-Control']
