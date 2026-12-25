from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from library.models.qwen_image_2_1.preview_memory import configuration_errors
from web.services.config import dataset_presets_api as presets


@pytest.mark.parametrize("config", [{}, {"model_family": None}])
def test_preview_defaults_to_anima(config):
    assert configuration_errors(config) == []
    assert configuration_errors({**config, "qwen_sample_blocks_to_swap": 1}) == [
        ("qwen_sample_blocks_to_swap", "Qwen preview memory overrides require qwen_image_2_1")
    ]


@pytest.mark.parametrize("blank", ["", "   "])
def test_preview_rejects_blank_without_misattributing_overrides(blank):
    config = {"model_family": blank, "qwen_sample_blocks_to_swap": 1}
    expected = [("model_family", "model_family must not be empty")]
    assert configuration_errors(config) == expected
    assert configuration_errors({**config, "model_family": "qwen_image_2_1"}, family=blank) == expected


def test_preview_accepts_qwen_overrides():
    config = {"model_family": "qwen_image_2_1", "qwen_sample_blocks_to_swap": 1}
    assert configuration_errors(config) == []


@pytest.fixture
def apply_preset(tmp_path, monkeypatch):
    train = tmp_path / "train.toml"
    train.touch()
    monkeypatch.setattr(presets, "_normalize_dataset_preset_path", lambda path, **kw: path)
    monkeypatch.setattr(presets, "_safe_resolve", lambda path: train)
    monkeypatch.setattr(presets, "load_dataset_preset", lambda path: {"datasets": [{"source_dir": "images"}]})
    monkeypatch.setattr(presets, "_prepare_raw_file_patch", lambda *a, **kw: (True, "", train, "", [], []))
    monkeypatch.setattr(presets, "save_raw_file", Mock(return_value=(True, "", [])))
    return lambda content: presets.apply_dataset_preset_to_training_config("preset.toml", "train.toml", content)


@pytest.mark.parametrize("config", [{}, {"model_family": None}])
def test_preset_defaults_to_anima_without_inserting_family(apply_preset, monkeypatch, config):
    # TOML cannot represent None, so supply the decoded mapping directly.
    monkeypatch.setattr(presets, "toml", SimpleNamespace(loads=lambda text: config))
    tasks = Mock(wraps=presets.task_config_values)
    monkeypatch.setattr(presets, "task_config_values", tasks)
    result = apply_preset("")
    tasks.assert_called_once_with("anima", "t2i")
    assert "model_family" not in result["values"]


@pytest.mark.parametrize("blank", ["", "   "])
def test_preset_rejects_blank_before_save(apply_preset, blank):
    with pytest.raises(ValueError, match="^训练配置 model_family 不能为空$"):
        apply_preset(f'model_family = "{blank}"')
    presets.save_raw_file.assert_not_called()


@pytest.mark.parametrize("family", ["qwen_image_2_1", "qwen21"])
def test_preset_only_rewrites_alias(apply_preset, family):
    values = apply_preset(f'model_family = "{family}"')["values"]
    assert values["qwen_image_2_1_task"] == "t2i"
    assert values.get("model_family") == ("qwen_image_2_1" if family == "qwen21" else None)
