"""Compatibility contracts for the image-test request split."""

import subprocess
import sys
from dataclasses import replace
from textwrap import dedent

import pytest

from library.models.family_registry import get_model_family_spec, known_model_families
from web.services import image_test_service as service
from web.services.image_test_request import _normalize_image_test_request


def test_direct_import_and_first_call_without_preloaded_service(tmp_path, monkeypatch) -> None:
    # Other tests import the service during collection. Use a fresh interpreter.
    monkeypatch.setenv("ANIMA_HOME", str(tmp_path))
    monkeypatch.setenv("ANIMA_CONFIGS_ROOT", str(tmp_path))
    monkeypatch.setenv("ANIMA_WEBUI_SETTINGS_FILE", str(tmp_path / "settings.toml"))
    script = dedent("""
        import sys
        from pathlib import Path
        from web.services.image_test_request import _normalize_image_test_request
        from library import env

        root = Path(sys.argv[1])
        env.project_root = lambda: root
        config = {"model_family": "qwen21"}
        for key in ("pretrained_model_name_or_path", "qwen3", "vae"):
            path = root / key
            path.touch()
            config[key] = str(path)

        assert "web.services.image_test_service" not in sys.modules
        result = _normalize_image_test_request({
            "config": config, "prompt": "test", "attn_mode": "torch",
        })
        assert result["model_family"] == "qwen_image_2_1"
        assert result["qwen_image_2_1_task"] == "t2i"
        from web.services import image_test_service
        assert image_test_service._normalize_image_test_request is _normalize_image_test_request
    """)
    subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path)], check=True, timeout=45)


def test_request_helpers_are_reexported() -> None:
    from web.services import image_test_request

    for name in (
        "_normalize_image_test_request",
        "_normalize_image_test_family_options",
        "_normalize_qwen_image_test_options",
        "_normalize_moss_image_test_options",
        "_resolve_image_test_model_family",
        "_normalize_runtime_dtype",
        "_normalize_text_encoder_dtype",
    ):
        assert getattr(service, name) is getattr(image_test_request, name)


@pytest.fixture
def payload(monkeypatch):
    monkeypatch.setattr(service, "_apply_global_model_path_defaults", lambda cfg: {**cfg, "vae": "vae"})
    monkeypatch.setattr(service, "_resolve_image_test_model_paths", lambda cfg: {**cfg, "qwen3": "te"})
    monkeypatch.setattr(service, "resolve_image_test_save_root", lambda: "sample")
    return {
        "prompt": "  test  ",
        "config": {"model_family": "anima", "pretrained_model_name_or_path": "dit"},
    }


def test_request_defaults_and_service_patches(payload, monkeypatch, tmp_path) -> None:
    app = {"weights": tmp_path}

    def resolve_weight(value, *, app):
        return app["weights"] / value

    monkeypatch.setattr(service, "_resolve_image_test_weight_path", resolve_weight)
    payload["weight_path"] = " demo.safetensors "
    normalized = service._normalize_image_test_request(payload, app=app)

    assert normalized == {
        "prompt": "test",
        "negative_prompt": "",
        "width": 1024,
        "height": 1024,
        "infer_steps": 28,
        "guidance_scale": 4.0,
        "flow_shift": 1.0,
        "sampler": "euler",
        "attn_mode": "flash",
        "model_family": "anima",
        "runtime_dtype": "bf16",
        "text_encoder_dtype": "same",
        "device": None,
        "gpu_index": None,
        "gpu_label": "自动",
        "seed": None,
        "weight_path": str(tmp_path / "demo.safetensors"),
        "lora_multiplier": 1.0,
        "anima_selective_lora": False,
        "anima_selective_preset": "default",
        "anima_selective_strength": 1.0,
        "anima_selective_blocks": [],
        "anima_selective_block_strengths": {},
        "save_path": "sample",
        "config": {**payload["config"], "vae": "vae", "qwen3": "te"},
    }


def test_family_dispatch_uses_service_binding(payload, monkeypatch) -> None:
    payload["config"]["model_family"] = "moss_image"
    payload["attn_mode"] = "torch"
    assert _normalize_image_test_request(payload)["moss_te_quantization"] == "nf4"
    monkeypatch.setattr(
        service,
        "_normalize_moss_image_test_options",
        lambda payload, cfg, **kwargs: {"moss_te_quantization": "bf16"},
    )
    monkeypatch.setattr(service, "resolve_image_test_save_root", lambda: "patched")
    normalized = _normalize_image_test_request(payload)
    assert normalized["moss_te_quantization"] == "bf16"
    assert normalized["save_path"] == "patched"


@pytest.mark.parametrize(("overrides", "message"), [
    ({"prompt": "  "}, "请输入正向提示词"),
    ({"width": "0"}, "宽度 必须大于 0"),
    ({"sampler": "invalid"}, "采样器 不支持: invalid"),
])
def test_invalid_request_preserves_error(payload, overrides, message) -> None:
    with pytest.raises(ValueError) as exc:
        service._normalize_image_test_request({**payload, **overrides})
    assert str(exc.value) == message


@pytest.mark.parametrize("family", ["", "   ", "unknown"])
def test_invalid_explicit_family_does_not_fall_back(payload, monkeypatch, family) -> None:
    monkeypatch.setattr(service.settings_service, "get_global_settings", lambda: {"model_family": "anima"})
    payload["config"]["model_family"] = family
    with pytest.raises(ValueError) as exc:
        service._normalize_image_test_request(payload)
    allowed = ", ".join(known_model_families())
    assert str(exc.value) == f"image-test config.model_family must be one of: {allowed}; got {family!r}"


@pytest.mark.parametrize("config", [{}, {"model_family": None}])
def test_missing_family_respects_settings_and_environment(config, monkeypatch) -> None:
    settings = {"model_family": "qwen21"}
    monkeypatch.setattr(service.settings_service, "get_global_settings", lambda: settings)
    monkeypatch.setenv("ANIMA_MODEL_FAMILY", "moss_image")
    assert service._resolve_image_test_model_family(config) == "qwen_image_2_1"
    settings["model_family"] = ""
    assert service._resolve_image_test_model_family(config) == "moss_image"


@pytest.mark.parametrize("family", ["   ", "unknown"])
def test_invalid_global_family_does_not_fall_back(monkeypatch, family) -> None:
    monkeypatch.setattr(service.settings_service, "get_global_settings", lambda: {"model_family": family})
    monkeypatch.setenv("ANIMA_MODEL_FAMILY", "anima")
    with pytest.raises(ValueError, match="image-test global model_family"):
        service._resolve_image_test_model_family({})


@pytest.mark.parametrize("family", ["qwen_image_2_1", "moss_image"])
@pytest.mark.parametrize("invalid", ["", "   ", "unknown"])
def test_family_dispatch_rejects_invalid_spec_before_options(family, invalid) -> None:
    spec = replace(get_model_family_spec(family), name=invalid)
    with pytest.raises(ValueError, match="image test options model_family"):
        service._normalize_image_test_family_options(
            {}, {}, spec, runtime_dtype="bf16", text_encoder_dtype="same", width=512, height=512,
        )


@pytest.mark.parametrize(("family", "key", "default", "label"), [
    ("qwen_image_2_1", "qwen_image_2_1_task", "t2i", "Qwen Image 2.1 任务"),
    ("moss_image", "moss_te_quantization", "nf4", "MOSS-Image 文本编码器量化"),
])
def test_family_options_keep_own_defaults_and_reject_invalid_choices(
    payload, family, key, default, label,
) -> None:
    payload["config"]["model_family"] = family
    payload["attn_mode"] = "torch"
    normalized = _normalize_image_test_request({**payload, key: ""})
    assert normalized["model_family"] == family
    assert normalized[key] == default
    for invalid in ("   ", "unknown"):
        with pytest.raises(ValueError) as exc:
            _normalize_image_test_request({**payload, key: invalid})
        assert str(exc.value) == f"{label} 不支持: {invalid}"
