from __future__ import annotations

import pytest

from library.models.capability_specs import QuantizationCapabilitySpec
from library.models.family_registry import MODEL_FAMILY_REGISTRY, ModelFamilyHandlerError
from library.quantization import base_export, policy, qtip_format, training


def test_quantization_sets_derived_from_family_registry():
    assert qtip_format.QTIP_RUNTIME_FAMILIES == frozenset(
        {"krea2_raw", "z_image", "qwen_image_2_1", "moss_image"}
    )
    assert training.COMPILE_RISK_FAMILIES == frozenset({"krea2_raw", "qwen_image_2_1"})
    for family in qtip_format.QTIP_RUNTIME_FAMILIES:
        assert MODEL_FAMILY_REGISTRY[family].quantization.qtip_export_source_kinds


def test_default_quantization_capability_spec_is_fail_closed():
    default = QuantizationCapabilitySpec()
    assert default.supports_qtip_runtime is False
    assert default.qtip_export_source_kinds == ()
    assert default.supports_mixed_nf4_export is False
    assert default.mixed_nf4_compile_risk is False
    assert default.mixed_nf4_extra_mlp_paths == ()


def test_extra_mlp_paths_reads_registry_and_fails_closed():
    assert policy._extra_mlp_paths("qwen_image_2_1") == ("img_mlp.gate_up",)
    for fam in ("anima", "krea2_raw", "z_image", "moss_image"):
        assert policy._extra_mlp_paths(fam) == ()
    with pytest.raises(ModelFamilyHandlerError):
        policy._extra_mlp_paths("unknown_sixth_family")


def test_base_export_catalog_uses_registry_metadata():
    catalog, _ = base_export._catalog_data()
    by_id = {entry["id"]: entry for entry in catalog}
    assert by_id["mixed_nf4"]["family_capabilities"]["moss_image"] == {
        "source_kinds": ["file", "dir"],
        "policies": ["main-mlp", "aqlora"],
        "default_aqlora_scope": "main-blocks",
    }
    assert by_id["qtip_1mad"]["family_capabilities"]["z_image"]["source_kinds"] == ["file", "dir"]
    assert by_id["qtip_1mad"]["family_capabilities"]["moss_image"]["source_kinds"] == ["dir"]
