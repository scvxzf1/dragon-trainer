from __future__ import annotations

from types import SimpleNamespace

import pytest

from library.models.family_registry import (
    get_model_family_spec,
    model_family_capability_catalog,
)
from library.models.krea2_raw.lora_targets import KREA2_LORA_TARGET_SPEC
from library.models.z_image.lora_targets import z_image_target_kwargs
from library.models.qwen_image_2_1.lora_targets import qwen_image_2_1_target_kwargs
from library.models.moss_image.pipeline_parallel import moss_adapter_block_index
from library.training.compat_matrix import check_training_compat
from library.training.pp.errors import PipelineParallelError
from library.training.pp.krea2_runtime import Krea2StageLayout, adapter_modules_for_stage


def _codes(items) -> set[str]:
    return {item.code for item in items}


@pytest.mark.parametrize(
    ("family", "expected_errors"),
    [
        ("anima", set()),
        ("z_image", set()),
        ("qwen_image_2_1", {"family_plain_lora_only"}),
        ("moss_image", {"family_plain_lora_only", "moss_image_train_adaln"}),
    ],
)
def test_train_adaln_compatibility_outcomes_are_explicit(
    family: str, expected_errors: set[str]
) -> None:
    """Record the current family split instead of treating all presets alike."""

    result = check_training_compat(
        {"model_family": family, "network_module": "networks.lora_anima", "train_adaln": True}
    )

    assert expected_errors <= _codes(result.errors)
    if family in {"anima", "z_image"}:
        assert "family_plain_lora_only" not in _codes(result.errors)


def test_z_and_qwen_targets_keep_mlp_and_modulation_out_of_default_lora() -> None:
    z_default_excludes = z_image_target_kwargs()["exclude_patterns"]
    qwen_default_excludes = qwen_image_2_1_target_kwargs()["exclude_patterns"]
    assert z_default_excludes == [r".*\.adaLN_modulation(?:\..*)?"]
    assert qwen_default_excludes == [r".*\.img_mod(?:\..*)?"]

    z_attn_excludes = z_image_target_kwargs("attn")["exclude_patterns"]
    qwen_attn_excludes = qwen_image_2_1_target_kwargs("attn")["exclude_patterns"]
    assert r".*\.feed_forward\..*" in z_attn_excludes
    assert z_default_excludes[0] in z_attn_excludes
    assert r".*\.img_mlp\..*" in qwen_attn_excludes
    assert qwen_default_excludes[0] in qwen_attn_excludes


def test_krea_block_adapter_names_are_owned_by_global_block_index() -> None:
    adapters = [
        SimpleNamespace(lora_name="lora_unet_blocks_0_mlp_up"),
        SimpleNamespace(lora_name="lora_unet_blocks_1_feed_forward_w1"),
        SimpleNamespace(lora_name="lora_unet_blocks_2_attn_gate"),
        SimpleNamespace(lora_name="lora_unet_blocks_3_adaLN_modulation"),
    ]
    network = SimpleNamespace(unet_loras=adapters)
    first = Krea2StageLayout(stage_index=0, stages=2, block_range=(0, 2), num_blocks=4)
    last = Krea2StageLayout(stage_index=1, stages=2, block_range=(2, 4), num_blocks=4)

    assert adapter_modules_for_stage(network, first) == adapters[:2]
    assert adapter_modules_for_stage(network, last) == adapters[2:]

    with pytest.raises(PipelineParallelError, match="cannot resolve a Krea-2 stage"):
        adapter_modules_for_stage(
            SimpleNamespace(unet_loras=[SimpleNamespace(lora_name="lora_unet_bad_name")]),
            first,
        )


@pytest.mark.parametrize(
    "adapter_name",
    [
        "lora_unet_layers_0_mlp_up",
        "lora_unet_layers_0_feed_forward_w1",
        "lora_unet_layers_0_attn_gate",
        "lora_unet_layers_0_adaLN_modulation",
    ],
)
def test_moss_pp_rejects_non_projection_adapter_names(adapter_name: str) -> None:
    with pytest.raises(PipelineParallelError, match="cannot resolve a layers index"):
        moss_adapter_block_index(adapter_name)


def test_moss_pp_accepts_only_its_declared_projection_shape() -> None:
    assert moss_adapter_block_index("lora_unet_layers_7_proj_q") == 7
    assert moss_adapter_block_index("lora_unet_layers_7_proj_o") == 7


def test_krea_target_policy_excludes_attn_gate_but_keeps_mlp_targets() -> None:
    exclusions = KREA2_LORA_TARGET_SPEC.exclude_patterns

    assert any("attn\\.gate" in pattern for pattern in exclusions)
    assert not any("blocks\\.\\d+\\.mlp" in pattern for pattern in exclusions)


def test_preset_capability_is_not_advertised_without_an_implementation() -> None:
    """A future preset must update the registry and generated snapshot together."""

    assert not hasattr(get_model_family_spec("anima"), "lora_target_presets")
    assert all("lora_target_presets" not in item for item in model_family_capability_catalog())
    assert all("lora_target_preset" not in item for item in model_family_capability_catalog())


def test_z_image_pipeline_is_not_admitted_as_a_trainer_runtime() -> None:
    pipeline = get_model_family_spec("z_image").pipeline_parallel

    assert pipeline is not None
    assert pipeline.runtime_backend is None
    assert pipeline.trainer_wired is False
