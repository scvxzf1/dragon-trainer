"""Model-family defaults and rejections at the PP gate."""

from argparse import Namespace

import pytest

from library.models.family_registry import PIPELINE_PARALLEL_RUNTIME_BACKEND_1F1B
from library.training.pp.errors import CODE_CONFIG_INVALID, PipelineParallelError
from library.training.pp.gate import family_runtime_backend, require_pipeline_runtime


@pytest.mark.parametrize("config", [{}, {"model_family": None}, Namespace(model_family=None)])
def test_missing_family_or_cli_default_uses_anima(config):
    assert family_runtime_backend(config) == ("anima", PIPELINE_PARALLEL_RUNTIME_BACKEND_1F1B)


@pytest.mark.parametrize("family", ["", "   "])
@pytest.mark.parametrize("gate", [family_runtime_backend, require_pipeline_runtime])
def test_explicit_blank_family_is_rejected(gate, family):
    with pytest.raises(PipelineParallelError, match="model_family must not be empty") as exc:
        gate({"pipeline_parallel": True, "model_family": family})
    assert exc.value.code == CODE_CONFIG_INVALID


def test_unknown_family_keeps_registry_error():
    with pytest.raises(PipelineParallelError, match="model_family must be one of.*unknown") as exc:
        family_runtime_backend({"model_family": "unknown"})
    assert exc.value.code == CODE_CONFIG_INVALID


@pytest.mark.parametrize(
    ("family", "backend"),
    [
        ("anima", PIPELINE_PARALLEL_RUNTIME_BACKEND_1F1B),
        ("krea2_raw", PIPELINE_PARALLEL_RUNTIME_BACKEND_1F1B),
        ("moss_image", PIPELINE_PARALLEL_RUNTIME_BACKEND_1F1B),
        ("z_image", None),
        ("qwen_image_2_1", None),
    ],
)
def test_registered_family_keeps_runtime_backend(family, backend):
    assert family_runtime_backend({"model_family": family}) == (family, backend)
