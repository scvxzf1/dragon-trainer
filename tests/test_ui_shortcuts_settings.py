import toml

from web.services import settings_service as settings


def test_shortcuts_roundtrip_and_reset(tmp_path, monkeypatch):
    path = tmp_path / 'configs' / 'web-ui-settings.toml'
    monkeypatch.setattr(settings, 'ROOT', tmp_path)
    monkeypatch.setattr(settings, 'SETTINGS_FILE', path)
    monkeypatch.setattr(settings, '_explicit_settings_file_override', lambda: None)
    assert settings.get_global_settings()['ui_shortcuts'] == {}
    bindings = {'mask_editor.tool_brush': 'P', 'history.clear_selection': ''}
    settings.save_global_settings({'ui_shortcuts': {**bindings, 'invalid': 'Q'}})
    assert toml.loads(path.read_text())['ui_shortcuts'] == bindings
    assert settings.save_global_settings({'ui_scale': 90})['ui_shortcuts'] == bindings
    assert settings.save_global_settings({'ui_shortcuts': {}})['ui_shortcuts'] == {}
    assert 'ui_shortcuts' not in toml.loads(path.read_text())
