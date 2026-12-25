"""Regression tests for Web image generation, bucket estimates and family defaults."""

import tomllib
from dataclasses import replace

import pytest
from PIL import Image

from library.env import DEFAULT_MODEL_FAMILY
from library.models import family_registry
from web.services import image_test_service, model_config_service, settings_service
from web.services.config.estimate_buckets import _source_bucket_selector


def _options(family, payload=None, cfg=None):
    return image_test_service._normalize_image_test_family_options(
        payload or {},
        cfg or {},
        family_registry.get_model_family_spec(family),
        runtime_dtype="bf16",
        text_encoder_dtype="same",
        width=1024,
        height=1024,
    )


def _extra_argv(family, options):
    argv = image_test_service._build_generation_command({
        "config": {"pretrained_model_name_or_path": "dit", "qwen3": "te", "vae": "vae"},
        "model_family": family,
        "runtime_dtype": "bf16",
        "text_encoder_dtype": "same",
        "prompt": "test",
        "negative_prompt": "",
        "height": 1024,
        "width": 1024,
        "infer_steps": 28,
        "guidance_scale": 4.0,
        "flow_shift": 1.0,
        "sampler": "euler",
        "seed": 1,
        "weight_path": "",
        "lora_multiplier": 1.0,
        "device": "cpu",
        "attn_mode": "torch",
        "save_path": "sample",
        **options,
    })
    return argv[argv.index("--runtime_dtype"):]


@pytest.mark.parametrize(("family", "options", "flags"), [
    ("anima", {}, []),
    ("krea2_raw", {}, []),
    ("z_image", {}, []),
    ("qwen_image_2_1", {"qwen_image_2_1_task": "t2i"}, ["--qwen_image_2_1_task", "t2i"]),
    ("moss_image", {"moss_te_quantization": "nf4"}, ["--moss_te_quantization", "nf4"]),
])
def test_image_test_family_defaults_and_command(family, options, flags):
    normalized = _options(family)
    assert normalized == options
    assert _extra_argv(family, normalized) == [
        "--runtime_dtype", "bf16", "--text_encoder_dtype", "same", "--model_family", family,
        *flags,
    ]


def test_qwen_edit_keeps_reference_order(tmp_path):
    refs = [str(tmp_path / "second.png"), str(tmp_path / "first.png")]
    for path in refs:
        Image.new("RGB", (32, 32)).save(path)
    payload = {"qwen_image_2_1_task": "edit", "reference_images": refs}
    options = _options("qwen_image_2_1", payload)
    assert options == payload
    assert _extra_argv("qwen_image_2_1", options) == [
        "--runtime_dtype", "bf16", "--text_encoder_dtype", "same", "--model_family", "qwen_image_2_1",
        "--qwen_image_2_1_task", "edit", "--reference_images", *refs,
    ]


def test_moss_quantization_override_and_reference_guard():
    cfg = {"moss_te_quantization": "bf16"}
    assert _options("moss_image", cfg=cfg) == cfg
    options = _options("moss_image", {"moss_te_quantization": "auto"}, cfg)
    assert options == {"moss_te_quantization": "auto"}
    assert image_test_service._build_image_test_family_argv({"model_family": "moss_image", **options}) == [
        "--moss_te_quantization", "auto",
    ]
    with pytest.raises(ValueError, match="暂不支持参考图编辑推理"):
        _options("moss_image", {"reference_image": "test.png"})


@pytest.mark.parametrize("family", ["anima", "krea2_raw", "z_image", "moss_image"])
def test_unaligned_bucket_families(family):
    settings = {"bucket_no_upscale": True}
    assert _source_bucket_selector({}, family)(470, 700) == (896, 1200)
    assert _source_bucket_selector(settings, family)(1000, 700) == (960, 640)
    assert _source_bucket_selector(settings, family, training_directory=True)(1000, 700) == (1000, 700)


@pytest.mark.parametrize("family", ["qwen_image_2_1", "qwen21"])
def test_qwen_bucket_manager_and_resolution_alignment(family):
    assert _source_bucket_selector({}, family)(470, 700) == (800, 1344)
    for training_directory in (False, True):
        select = _source_bucket_selector({"bucket_no_upscale": True}, family, training_directory=training_directory)
        assert select(1000, 700) == (992, 672)
    select = _source_bucket_selector({"enable_bucket": False, "resolution": 1000}, family)
    assert select(1000, 700) == (992, 992)


def test_missing_sixth_family_handlers_fail_closed(monkeypatch):
    # A family sharing Qwen's option group must still pass the exhaustive dispatch check.
    sixth = replace(family_registry.get_model_family_spec("qwen_image_2_1"), name="sixth")
    monkeypatch.setattr(family_registry, "MODEL_FAMILY_REGISTRY", {
        **family_registry.MODEL_FAMILY_REGISTRY, sixth.name: sixth,
    })
    with pytest.raises(family_registry.ModelFamilyHandlerError, match="missing=sixth"):
        _options(sixth.name)
    with pytest.raises(family_registry.ModelFamilyHandlerError, match="missing=sixth"):
        _extra_argv(sixth.name, {})
    with pytest.raises(family_registry.ModelFamilyHandlerError, match="missing=sixth"):
        _source_bucket_selector({}, sixth.name)


@pytest.mark.parametrize(("stored", "expected"), [
    ("", ""), ("  ", ""), (DEFAULT_MODEL_FAMILY, ""), (" ANIMA ", ""), ("qwen21", "qwen_image_2_1"),
])
def test_settings_fold_only_default_family(tmp_path, stored, expected):
    settings = settings_service._load_settings(
        tmp_path / "settings.toml", raw={"global": {"model_family": stored}},
    )
    assert settings["model_family"] == expected


@pytest.mark.parametrize("family", [DEFAULT_MODEL_FAMILY, "moss_image"])
def test_model_config_only_drops_default_from_global_settings(tmp_path, monkeypatch, family):
    path = tmp_path / "settings.toml"
    path.write_text('[global]\nmodel_family = "krea2_raw"\nui_scale = 100\n', encoding="utf-8")
    monkeypatch.setattr(settings_service, "SETTINGS_FILE", path)
    item = {
        "id": "selected", "name": "Selected", "model_family": family,
        "pretrained_model_name_or_path": "dit", "qwen3": "te", "vae": "vae",
    }
    model_config_service.save_model_configs({
        "revision": model_config_service.get_model_configs()["revision"],
        "default_id": item["id"],
        "items": [item],
    })
    saved = tomllib.loads(path.read_text(encoding="utf-8"))
    assert saved[model_config_service.MODEL_CONFIG_SECTION]["items"] == [item]
    assert saved["global"]["ui_scale"] == 100
    if family == DEFAULT_MODEL_FAMILY:
        assert "model_family" not in saved["global"]
    else:
        assert saved["global"]["model_family"] == family
