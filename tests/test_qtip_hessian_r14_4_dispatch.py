from __future__ import annotations

import pytest
import torch

from library.models.family_registry import (
    MODEL_FAMILY_REGISTRY,
    ModelFamilyHandlerError,
    ModelFamilySpec,
)
from library.quantization import qtip_hessian_collect as mod


def test_family_specs_cover_all_registered_families():
    assert set(mod._FAMILY_SPECS) == set(MODEL_FAMILY_REGISTRY)


def test_anima_explicitly_rejected_instead_of_falling_through_to_moss():
    with pytest.raises(ValueError, match="does not support model_family='anima'"):
        mod._synthetic_latent_shape("anima", None)
    with pytest.raises(ValueError, match="does not support model_family='anima'"):
        mod._synthetic_text("anima", None, torch.Generator(), torch.float32)


def test_synthetic_shapes_and_text_structures_for_supported_families():
    gen = torch.Generator().manual_seed(0)
    assert mod._synthetic_latent_shape("krea2_raw", {"channels": 16, "patch": 2}) == (1, 16, 1, 8, 8)
    assert mod._synthetic_latent_shape("z_image", {"in_channels": 16}) == (1, 16, 1, 8, 8)
    assert mod._synthetic_latent_shape("qwen_image_2_1", {}) == (1, 64, 8, 8)
    assert mod._synthetic_latent_shape("moss_image", {"in_channels": 128}) == (1, 128, 8, 8)

    krea_h, krea_m = mod._synthetic_text("krea2_raw", {"txtdim": 16, "txtlayers": 3}, gen, torch.float32)
    assert krea_h.shape == (1, 8, 3, 16)
    assert krea_m.shape == (1, 8)

    z_text = mod._synthetic_text("z_image", {"cap_feat_dim": 16}, gen, torch.float32)
    assert isinstance(z_text, list) and z_text[0].shape == (8, 16)
    assert mod._move_text(z_text, "z_image", "cpu", torch.float16)[0].dtype == torch.float16

    q_h, q_m = mod._synthetic_text("qwen_image_2_1", {}, gen, torch.float32)
    assert q_h.shape == (1, 8, 4096) and q_m.dtype == torch.bool


def test_sixth_family_missing_handler_fails_closed(monkeypatch):
    anima = MODEL_FAMILY_REGISTRY["anima"]
    fake = ModelFamilySpec(
        name="fake_family_qtip",
        display_name="Fake",
        aliases=frozenset(),
        latent_space=anima.latent_space,
        text_cache=anima.text_cache,
        supported_network_specs=frozenset({"lora"}),
        supports_method_adapters=False,
        plain_lora_only=True,
        supported_inference_modes=frozenset({"single"}),
        supported_inference_samplers=frozenset({"euler"}),
        supported_attention_modes=frozenset({"torch"}),
        sdpa_aliases_to_torch=False,
        flash_runtime_dtypes=None,
        image_test_flow_shift_default=1.0,
        automatic_flow_shift=False,
        supports_anima_selective_lora=False,
        pipeline_parallel=None,
    )
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, "fake_family_qtip", fake)
    with pytest.raises(ModelFamilyHandlerError):
        mod._synthetic_latent_shape("fake_family_qtip", None)
