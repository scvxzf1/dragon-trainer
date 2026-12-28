from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from networks.lora_anima.factory_scan import _scan_lora_checkpoint_keys
from networks.lora_anima.persistence import stamp_lora_save_metadata
from networks.attn_fuse import refuse_qkv_state_dict
from networks import lora_save
from networks.lora_utils import (
    relayout_adaln_comfy_to_runtime,
    relayout_adaln_runtime_to_comfy,
)


FIVE_FAMILY_MODULE_STEMS = {
    "anima": (
        "lora_unet_blocks_0_self_attn_qkv_proj",
        "lora_unet_blocks_0_mlp_layer1",
        "lora_unet_blocks_0_adaln_fused_down_1",
        "lora_unet_blocks_0_adaln_up_mlp",
    ),
    "z_image": (
        "lora_unet_layers_0_feed_forward_w1",
        "lora_unet_layers_0_feed_forward_w2",
        "lora_unet_layers_0_feed_forward_w3",
        "lora_unet_layers_0_adaLN_modulation",
    ),
    "qwen_image_2_1": (
        "lora_unet_transformer_blocks_0_img_mlp_gate_layer",
        "lora_unet_transformer_blocks_0_img_mlp_proj",
        "lora_unet_transformer_blocks_0_img_mlp_out",
        "lora_unet_transformer_blocks_0_img_mod",
    ),
    "krea2_raw": (
        "lora_unet_blocks_0_mlp_up",
        "lora_unet_blocks_0_mlp_down",
        "lora_unet_blocks_0_mlp_gate",
        "lora_unet_blocks_0_attn_gate",
    ),
    "moss_image": (
        "lora_unet_layers_0_proj_ffn_up_gate",
        "lora_unet_layers_0_proj_ffn_down",
        "lora_unet_layers_0_proj_q",
        "lora_unet_layers_0_proj_o",
    ),
}


def _plain_lora_payload(stems):
    payload = {}
    for stem in stems:
        payload[f"{stem}.lora_down.weight"] = torch.ones(2, 3)
        payload[f"{stem}.lora_up.weight"] = torch.ones(4, 2)
        payload[f"{stem}.alpha"] = torch.tensor(2.0)
    return payload


def test_five_family_module_names_are_scannable_by_checkpoint_loader():
    payload = {}
    for stems in FIVE_FAMILY_MODULE_STEMS.values():
        payload.update(_plain_lora_payload(stems))

    scan = _scan_lora_checkpoint_keys(payload)

    expected = {
        stem
        for stems in FIVE_FAMILY_MODULE_STEMS.values()
        for stem in stems
    }
    assert set(scan.modules_dim) == expected
    assert all(scan.modules_dim[stem] == 2 for stem in expected)


def test_old_moss_168_proj_qkvo_modules_survive_runtime_refuse():
    payload = {}
    for layer in range(42):
        for projection in "qkvo":
            stem = f"lora_unet_layers_{layer}_proj_{projection}"
            payload.update(_plain_lora_payload((stem,)))

    assert len({key.split(".", 1)[0] for key in payload}) == 42 * 4
    refused = refuse_qkv_state_dict(dict(payload))
    assert set(refused) == set(payload)
    for key in payload:
        assert torch.equal(refused[key], payload[key])


def _metadata_cfg(family: str):
    return SimpleNamespace(
        model_family=family,
        lora_dim=16,
        alpha=16.0,
        plugin_args={},
        specialize_experts_by_sigma_buckets=False,
        num_sigma_buckets=3,
        sigma_bucket_boundaries=None,
        use_moe_style=False,
        route_per_layer=False,
        router_source="none",
        use_timestep_mask=False,
        min_rank=1,
        alpha_rank_scale=1.0,
        ortho_centered_gate=False,
        use_dora=False,
        num_registers=0,
        register_insert_block=8,
        fei_feature_dim=0,
        fei_sigma_low_div=4.0,
        use_chimera_hydra=False,
        unet_target_replace_modules=["FamilyBlock"],
        text_encoder_target_replace_modules=[],
    )


@pytest.mark.parametrize("family", tuple(FIVE_FAMILY_MODULE_STEMS))
def test_metadata_stamps_family_and_target_container_for_roundtrip(family):
    metadata = {"ss_audit_fixture": "true"}

    stamp_lora_save_metadata(metadata, _metadata_cfg(family), SimpleNamespace(name="lora"))

    assert metadata["ss_network_spec"] == "lora"
    assert json.loads(metadata["ss_unet_target_replace_modules"]) == ["FamilyBlock"]
    if family == "anima":
        assert "ss_model_family" not in metadata
    else:
        assert metadata["ss_model_family"] == family


def test_adaln_comfy_roundtrip_preserves_all_branches_and_fused_down():
    runtime = {
        f"lora_unet_blocks_0_adaln_up_{branch}.lora_down.weight": torch.tensor([1.0])
        for branch in ("self_attn", "cross_attn", "mlp")
    }
    runtime["lora_unet_blocks_0_adaln_fused_down_1.lora_down.weight"] = torch.tensor(
        [2.0]
    )
    original = dict(runtime)

    metadata = lora_save._relayout_adaln_to_comfy(runtime, {})

    assert metadata == {"ss_adaln_layout": "comfy"}
    assert "lora_unet_blocks_0_adaln_fused_down_1.lora_down.weight" in runtime
    assert all(
        f"lora_unet_blocks_0_adaln_modulation_{branch}_2.lora_down.weight" in runtime
        for branch in ("self_attn", "cross_attn", "mlp")
    )
    roundtripped = relayout_adaln_comfy_to_runtime(
        relayout_adaln_runtime_to_comfy(original)
    )
    assert set(roundtripped) == set(original)
    for key in original:
        assert torch.equal(roundtripped[key], original[key])


def test_plain_five_family_keys_are_not_marked_dynamic_by_merge_scanner():
    from scripts.merge_to_dit import scan_non_bakeable_keys

    assert scan_non_bakeable_keys(
        _plain_lora_payload(
            stem
            for stems in FIVE_FAMILY_MODULE_STEMS.values()
            for stem in stems
        )
    ) == {}
