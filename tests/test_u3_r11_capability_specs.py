"""Registry drift guards and pre-migration VRAM planner snapshots."""

import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from library.models.capability_specs import (
    AdaptiveRuntimeCapabilitySpec,
    VramPlannerCapabilitySpec,
)
from library.models.family_registry import MODEL_FAMILY_REGISTRY, ModelFamilySpec


def test_capability_imports_do_not_load_torch():
    script = """
import sys
import library.models.capability_specs
import library.models.family_registry
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True)


def test_unprofiled_family_fails_closed(monkeypatch):
    from library.training.vram_planner import plan_vram_profiles

    fields = vars(MODEL_FAMILY_REGISTRY["anima"]).copy()
    del fields["vram_planner"], fields["adaptive_runtime"]
    fields.update(name="unprofiled", aliases=frozenset())
    spec = ModelFamilySpec(**fields)
    assert spec.vram_planner is None
    assert spec.adaptive_runtime == AdaptiveRuntimeCapabilitySpec()
    assert not spec.adaptive_runtime.supported
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, spec.name, spec)
    with pytest.raises(ValueError, match="^no VRAM budget model registered for 'unprofiled'$"):
        plan_vram_profiles(model_family=spec.name, vram_gib=16)


@pytest.mark.parametrize("family", MODEL_FAMILY_REGISTRY)
def test_registry_matches_adaptive_runtime(family):
    from library.training.adaptive_runtime import (
        native_family,
        precision,
        training_config,
    )

    spec = MODEL_FAMILY_REGISTRY[family]
    assert isinstance(spec.vram_planner, VramPlannerCapabilitySpec)
    runtime = spec.adaptive_runtime
    assert isinstance(runtime, AdaptiveRuntimeCapabilitySpec)
    assert runtime.supported == (family in training_config.ADAPTIVE_FAMILIES)
    if runtime.supports_native_fp16:
        assert native_family.native_family(family) == family
        assert runtime.fp32_buffer_names == native_family.fp32_buffers(family)
        assert runtime.native_guard_policy == {
            "anima": "anima_fp32_residual",
            "krea2_raw": "krea2_native_guards",
        }[family]
    else:
        with pytest.raises(ValueError, match="native FP16"):
            native_family.native_family(family)
        assert runtime.native_guard_policy is None
        assert not runtime.fp32_buffer_names

    if not runtime.supported:
        assert runtime == AdaptiveRuntimeCapabilitySpec()
        return

    config = {"model_family": family, "adaptive_precision": "auto", "mixed_precision": "fp16"}
    assert runtime.auto_fp16_mode == training_config.resolved_mode(config)
    assert runtime.auto_fp16_mode == precision.resolve_adaptive_precision(
        SimpleNamespace(**config), get_capability=(7, 0)
    )
    # Explicit islands have no extra attention restriction on Anima.
    config["adaptive_precision"] = "fp16_fp32"
    allowed = {
        mode for mode in spec.attention.accepted_modes
        if not training_config.configuration_errors(dict(config, attn_mode=mode))
    }
    assert (runtime.fp16_attention_modes or spec.attention.accepted_modes) == allowed


def test_swap_search_and_report_use_topology(monkeypatch):
    from library.training.vram_planner import plan_vram_profiles

    spec = MODEL_FAMILY_REGISTRY["anima"]
    topology = replace(spec.topology, min_resident_blocks=4)
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, spec.name, replace(spec, topology=topology))
    result = plan_vram_profiles(model_family=spec.name, num_blocks=40, vram_gib=1)
    assert result["max_swappable_blocks"] == 36
    assert {r["config_patch"]["blocks_to_swap"] for r in result["recommendations"]} == {36}


@pytest.mark.parametrize(
    "family, error",
    [
        ("qwen21", "invalid task 'bad' for qwen_image_2_1; expected ['edit', 't2i']"),
        ("anima", "task='bad' is not supported for anima"),
    ],
)
def test_task_validation_errors(family, error):
    from library.training.vram_planner import plan_vram_profiles

    with pytest.raises(ValueError) as exc:
        plan_vram_profiles(model_family=family, vram_gib=16, task=" BAD ")
    assert str(exc.value) == error


@pytest.mark.parametrize(
    "family, sm, task, expected",
    [
        ("anima", "sm86", None, [
            ("bf16_eager_no_ckpt", 9.48, 1.44, 0),
            ("w8a8_jetfire_eager", 5.22, 1.318, 0),
            ("bf16_eager_balanced", 6.68, 1.22, 0),
        ]),
        ("krea2_raw", "sm70", None, [
            ("krea2_sm7x_nf4_dir1", 12.31, 0.72, 0),
            ("fp16_eager_balanced", 14.28, 0.646, 17),
        ]),
        ("krea2_raw", "sm86", None, [
            ("krea2_runtime_nf4", 12.31, 0.72, 0),
            ("w8a8_jetfire_eager", 14.16, 1.065, 7),
            ("bf16_eager_balanced", 14.28, 0.646, 17),
        ]),
        ("z_image", "sm70", None, [("fp16_eager_balanced", 14.4, 1.2, 0)]),
        ("z_image", "sm86", None, [
            ("w8a8_jetfire_eager", 9.42, 1.32, 0),
            ("bf16_eager_balanced", 14.4, 1.2, 0),
        ]),
        ("qwen_image_2_1", "sm86", None, [
            ("w8a8_jetfire_eager", 14.07, 1.495, 0),
            ("bf16_eager_balanced", 13.92, 0.756, 16),
        ]),
        ("qwen_image_2_1", "sm86", "edit", [
            ("w8a8_jetfire_eager", 14.39, 1.267, 4),
            ("bf16_eager_balanced", 14.0, 0.718, 18),
        ]),
        ("moss_image", "sm86", None, [
            ("w8a8_jetfire_eager", 8.12, 1.682, 0),
            ("bf16_eager_balanced", 11.8, 1.45, 0),
        ]),
    ],
)
def test_runtime_profile_snapshots(family, sm, task, expected):
    from library.training.vram_planner import plan_vram_profiles

    result = plan_vram_profiles(
        model_family=family, sm=sm, vram_gib=16, task=task,
        include_prequantized=False, include_experimental=True, top_k=10,
    )
    assert result["rejected"] == []
    assert [
        (
            r["id"],
            r["estimated_peak_vram_gib"],
            r["estimated_relative_speed"],
            r["config_patch"]["blocks_to_swap"],
        )
        for r in result["recommendations"]
    ] == expected
    for rec in result["recommendations"]:
        patch = rec["config_patch"]
        if family == "qwen_image_2_1":
            assert patch["qwen_image_2_1_task"] == result["workload"]["task"] == (task or "t2i")
        else:
            assert "qwen_image_2_1_task" not in patch
        if rec["quant_mode"] == "w8a8_jetfire":
            assert patch["jetfire_fused_nonlinear"] is (family not in {"anima", "z_image"})
        if family == "moss_image":
            assert patch["moss_triton_fusion"] == "all"
            assert patch["dit_triton_fusion"] == "off"
            assert patch["attn_mode"] == "torch"
        if rec["quant_mode"] == "nf4":
            assert patch["mixed_precision"] == "bf16"
            assert patch["base_compute"] == "nf4"
            assert patch["dit_triton_fusion"] == "off"
            if sm == "sm70":
                assert patch["nf4_dir1"] is patch["krea2_attn_fp16"] is True
                assert patch["attn_mode"] == "torch"
            else:
                assert "nf4_dir1" not in patch and "krea2_attn_fp16" not in patch
        if family == "z_image" and sm == "sm70":
            assert patch["adaptive_precision"] == "fp16_fp32"
            assert patch["max_data_loader_n_workers"] == 0
            assert patch["block_swap_restore_mode"] == "foreach"
        else:
            assert patch["adaptive_precision"] == "off"


@pytest.mark.parametrize("family", ["anima", "z_image", "moss_image"])
def test_jetfire_without_eager_fusion(family):
    from library.training.vram_planner import plan_vram_profiles

    result = plan_vram_profiles(model_family=family, vram_gib=16, prefer_eager=False)
    patch = next(r["config_patch"] for r in result["recommendations"] if r["quant_mode"] == "w8a8_jetfire")
    assert patch["jetfire_fused_nonlinear"] is True
    assert patch["dit_triton_fusion"] == "off"
    if family == "moss_image":
        assert patch["moss_triton_fusion"] == "off"
