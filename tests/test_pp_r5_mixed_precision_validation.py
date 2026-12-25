"""CPU-only checks for PP precision and scaler ownership before stage construction."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from library.training.pp.contract import PipelineRuntimeConfig
from library.training.pp.errors import (
    CODE_GRAD_SCALER_MISSING,
    CODE_MIXED_PRECISION_UNSUPPORTED,
    CODE_STAGE_CONTRACT,
    PipelineParallelError,
)
from library.training.pp.generic_runtime import PpFamilyPlugin, _run_local_build_phase
from library.training.pp.krea2_runtime import Krea2PpPlugin
from library.training.pp.moss_runtime import MossPpPlugin
from library.training.pp.runtime import AnimaPpPlugin


def _local_scaler(plugin, *, rank, scaler, precision="fp16"):
    # Keep the real config and precision checks, without building a model or process group.
    stage = SimpleNamespace(trainable_parameters=lambda: ())
    plugin.resolve_wire_spec = Mock(return_value=None)
    plugin.build_stage_module = Mock(return_value=(None, stage))
    plugin.after_stage_module_built = Mock()
    *_, local_scaler, _, _ = _run_local_build_phase(
        plugin,
        model=None,
        config=PipelineRuntimeConfig(mixed_precision=precision),
        rank=rank,
        world_size=2,
        device=torch.device("cpu"),
        latent_shape=(4, 8),
        max_text_tokens=None,
        dtype=torch.float16,
        network=None,
        scaler=scaler,
        optimizer=None,
        optimizer_factory=None,
        group=None,
        extra={},
    )
    return local_scaler


@pytest.fixture(params=[AnimaPpPlugin, Krea2PpPlugin, MossPpPlugin])
def plugin(request):
    return request.param()


@pytest.mark.parametrize("rank", [0, 1])
def test_non_fp16_rejected_before_wire_resolution(plugin, rank):
    with pytest.raises(PipelineParallelError) as exc:
        _local_scaler(plugin, rank=rank, scaler=object() if rank else None, precision="bf16")
    assert exc.value.code == CODE_MIXED_PRECISION_UNSUPPORTED
    plugin.resolve_wire_spec.assert_not_called()


def test_last_stage_requires_scaler_even_without_optimizer(plugin):
    with pytest.raises(PipelineParallelError) as exc:
        _local_scaler(plugin, rank=1, scaler=None)
    assert exc.value.code == CODE_GRAD_SCALER_MISSING
    plugin.resolve_wire_spec.assert_not_called()


def test_valid_fp16_scaler_ownership(plugin):
    assert _local_scaler(plugin, rank=0, scaler=None) is None
    scaler = object()
    assert _local_scaler(plugin, rank=1, scaler=scaler) is scaler


@pytest.mark.parametrize("plugin_cls", [Krea2PpPlugin, MossPpPlugin])
@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_forbid_rejects_non_last_scaler_before_precision(plugin_cls, precision):
    with pytest.raises(PipelineParallelError, match="non-last stage") as exc:
        _local_scaler(plugin_cls(), rank=0, scaler=object(), precision=precision)
    assert exc.value.code == CODE_STAGE_CONTRACT


def test_drop_discards_non_last_scaler():
    assert _local_scaler(AnimaPpPlugin(), rank=0, scaler=object()) is None


@pytest.mark.parametrize("rank", [0, 1])
def test_unknown_policy_fails_closed(rank):
    plugin = PpFamilyPlugin()
    plugin.non_last_scaler_policy = "typo"
    with pytest.raises(PipelineParallelError, match="non_last_scaler_policy") as exc:
        _local_scaler(plugin, rank=rank, scaler=object() if rank else None)
    assert exc.value.code == CODE_STAGE_CONTRACT
