"""WebUI image-test normalization contracts for Z-Image and MOSS plain LoRA."""

from __future__ import annotations

from pathlib import Path
import pytest

from library.models.family_registry import model_family_capability_catalog
from web.services import image_test_service


def _base_payload(family: str, weight_path: str) -> dict:
    return {
        "prompt": "a clean portrait",
        "negative_prompt": "",
        "width": 512,
        "height": 512,
        "infer_steps": 10,
        "guidance_scale": 4.0,
        "sampler": "euler",
        "attn_mode": "torch",
        "runtime_dtype": "bf16",
        "text_encoder_dtype": "bf16",
        "weight_path": weight_path,
        "lora_multiplier": 0.75,
        "config": {
            "model_family": family,
            "pretrained_model_name_or_path": "dit",
            "qwen3": "te",
            "vae": "vae",
        },
    }


@pytest.mark.parametrize("family", ["z_image", "moss_image"])
def test_image_test_allows_plain_lora_for_z_image_and_moss(monkeypatch, tmp_path, family):
    weight = tmp_path / f"{family}_lora.safetensors"
    weight.write_bytes(b"stub")
    monkeypatch.setattr(
        image_test_service,
        "_resolve_image_test_model_paths",
        lambda cfg: {**cfg, "pretrained_model_name_or_path": "dit", "qwen3": "te", "vae": "vae"},
    )
    monkeypatch.setattr(
        image_test_service,
        "_resolve_image_test_weight_path",
        lambda raw, app=None: Path(weight),
    )

    normalized = image_test_service._normalize_image_test_request(_base_payload(family, weight.name))
    cmd = image_test_service._build_generation_command(normalized)

    assert normalized["weight_path"] == str(weight)
    assert normalized["lora_multiplier"] == 0.75
    assert "--lora_weight" in cmd and str(weight) in cmd
    assert "--lora_multiplier" in cmd

    with pytest.raises(ValueError, match="暂不支持 Anima LoRA 分层加载"):
        image_test_service._normalize_image_test_request(
            {**_base_payload(family, weight.name), "anima_selective_lora": True}
        )


def test_capability_catalog_exposes_inference_lora_policy():
    by_name = {item["name"]: item for item in model_family_capability_catalog()}
    assert by_name["anima"]["inference_lora_policy"] == "existing"
    assert by_name["krea2_raw"]["inference_lora_policy"] == "existing"
    assert by_name["z_image"]["inference_lora_policy"] == "plain_single"
    assert by_name["moss_image"]["inference_lora_policy"] == "plain_single"
    assert by_name["qwen_image_2_1"]["inference_lora_policy"] == "plain_single"
