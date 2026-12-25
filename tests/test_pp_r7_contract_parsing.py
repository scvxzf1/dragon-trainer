"""CPU-only regression tests for PP runtime configuration parsing."""

import pytest

from library.training.pp.contract import (
    PipelineRuntimeConfig,
    quantization_markers,
    validate_no_quantization,
)
from library.training.pp.errors import (
    CODE_CONFIG_INVALID,
    CODE_QUANTIZATION_UNSUPPORTED,
    PipelineParallelError,
)


@pytest.mark.parametrize("value", [None, False, 0, "false", "0", "no", "off", " OFF "])
def test_disabled_quantization_flags_are_ignored(value):
    config = {"nf4": value, "load_in_4bit": value, "quantize": value}
    assert quantization_markers(config) == []
    validate_no_quantization(config)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("nf4", True),
        ("use_nf4", 1),
        ("fp8", "yes"),
        ("use_fp8", "on"),
        ("quantize_base", "true"),
        ("load_in_4bit", "1"),
        ("quantize", "true"),
    ],
)
def test_enabled_quantization_flags_are_refused(key, value):
    with pytest.raises(PipelineParallelError, match=key) as exc:
        validate_no_quantization({key: value})
    assert exc.value.code == CODE_QUANTIZATION_UNSUPPORTED


@pytest.mark.parametrize("value", ["maybe", "", 2, 0.0])
def test_invalid_quantization_flag_is_a_config_error(value):
    with pytest.raises(PipelineParallelError, match="quantize_base") as exc:
        validate_no_quantization({"quantize_base": value})
    assert exc.value.code == CODE_CONFIG_INVALID


@pytest.mark.parametrize("value", [False, True, "abc", "", 0.5, [], -1])
def test_invalid_stage_swap_is_a_config_error(value):
    with pytest.raises(PipelineParallelError, match="pipeline_parallel_blocks_to_swap") as exc:
        PipelineRuntimeConfig.from_config({"pipeline_parallel_blocks_to_swap": value})
    assert exc.value.code == CODE_CONFIG_INVALID


@pytest.mark.parametrize(("value", "expected"), [(None, 0), ("2", 2)])
def test_stage_swap_uses_family_integer_parsing(value, expected):
    config = PipelineRuntimeConfig.from_config(
        {
            "pipeline_parallel": True,
            "model_family": "krea2_raw",
            "pipeline_parallel_blocks_to_swap": value,
        }
    )
    assert config.blocks_to_swap == expected
