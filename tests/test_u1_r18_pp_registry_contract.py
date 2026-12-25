from __future__ import annotations

import pytest

from library.models import pipeline_parallel
from library.models.family_registry import (
    MODEL_FAMILY_REGISTRY,
    PipelineParallelFamilySpec,
)
from library.training.pp import checkpoint_state, trainer_adapters


def test_pp_formats_derived_from_family_registry():
    assert checkpoint_state.checkpoint_format_for_family(None) == checkpoint_state.PP_CHECKPOINT_FORMAT
    assert checkpoint_state.checkpoint_format_for_family("anima") == "anima-pp-stage-checkpoint"
    assert checkpoint_state.checkpoint_format_for_family("krea2_raw") == "krea2-pp-stage-checkpoint"
    assert checkpoint_state.checkpoint_format_for_family("moss_image") == "moss-image-pp-stage-checkpoint"
    assert trainer_adapters.trainer_resume_format("anima") == "anima_pp_trainer_resume"
    assert trainer_adapters.trainer_resume_format("krea2_raw") == "krea2_raw_pp_trainer_resume"
    assert trainer_adapters.trainer_resume_format("moss_image") == "moss_image_pp_trainer_resume"


def test_pp_formats_fail_closed_for_unwired_families():
    for fam in ("z_image", "qwen_image_2_1"):
        with pytest.raises(ValueError, match="Unsupported PP checkpoint family"):
            checkpoint_state.checkpoint_format_for_family(fam)
        with pytest.raises(ValueError, match="Unsupported PP trainer resume family"):
            trainer_adapters.trainer_resume_format(fam)


def test_default_pipeline_spec_fields_fail_closed():
    spec = PipelineParallelFamilySpec(
        block_container="blocks",
        default_num_blocks=4,
        known_num_blocks=frozenset({4}),
        supported_stages=frozenset({2}),
        supported_schedules=frozenset({"1f1b"}),
        supported_splits=frozenset({"balanced"}),
    )
    assert spec.checkpoint_format is None
    assert spec.trainer_resume_format is None
    assert spec.stage_class_path is None


def test_stage_class_path_resolves_for_all_pp_families():
    for name, spec in MODEL_FAMILY_REGISTRY.items():
        if spec.pipeline_parallel is None:
            continue
        path = spec.pipeline_parallel.stage_class_path
        assert path and ":" in path, f"{name} missing stage_class_path"
    with pytest.raises((NotImplementedError, ValueError)):
        pipeline_parallel.build_pipeline_block_stage(
            object(), family="qwen_image_2_1", stage_index=0, stages=2
        )
