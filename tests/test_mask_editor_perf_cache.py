"""Regression tests for the in-memory media read path."""
from tests.test_web_mask_editor import FILE, dataset
from web.services import config_service
from web.services.config import dataset_presets_api as presets, mask_editor


def test_media_reads_skip_library_metadata(dataset, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError('media reads should not enumerate the config library')

    files = set(dataset.rglob('*'))
    monkeypatch.setattr(presets, 'get_config_file_meta', unexpected)
    image = 'source/nested/photo.jpg'
    assert presets.resolve_dataset_preview_image(FILE, 0, image, source='source') == dataset / image
    assert mask_editor.read_mask_base_media(FILE, 0, image, 'anima').path == dataset / 'training/nested/photo.png'
    assert set(dataset.rglob('*')) == files


def test_parsed_rows_are_isolated_and_refresh_after_edit(dataset):
    preset = presets.load_dataset_preset_light(FILE)
    preset['datasets'][0]['source_dir'] = 'changed-in-memory'
    assert presets.load_dataset_preset_light(FILE)['datasets'][0]['source_dir'] == 'source'
    path = dataset / FILE
    path.write_text(path.read_text().replace('"source"', '"renamed-source"'))
    assert presets.load_dataset_preset_light(FILE)['datasets'][0]['source_dir'] == 'renamed-source'


def test_group_lookup_matches_first_display_group(dataset):
    seen = set()
    for group in config_service.list_config_file_groups():
        for item in group['files']:
            if item['path'] in seen:
                continue
            seen.add(item['path'])
            meta = config_service.get_config_file_meta(item['path'])
            assert (meta['group'], meta['locked']) == (group['id'], item['locked'])
    assert FILE in seen
