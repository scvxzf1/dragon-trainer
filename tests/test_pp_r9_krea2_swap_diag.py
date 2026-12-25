"""CPU-only diagnostics for the Krea-2 PP stage setup hook."""

import logging
import sys
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest


@pytest.fixture(scope="module")
def runtime():
    if find_spec("torch") is not None:
        from library.training.pp import krea2_runtime

        return krea2_runtime

    # Load the real hook without importing the training stack on torch-free hosts.
    path = Path(__file__).parents[1] / "library/training/pp/krea2_runtime.py"
    spec = spec_from_file_location("krea2_swap_runtime", path)
    module = module_from_spec(spec)
    imports = {
        spec.name: module,
        "torch": Mock(),
        "library.models.krea2_raw.pipeline_parallel": Mock(),
        "library.models.krea2_raw.pp_stages": Mock(Krea2FirstStage=object, Krea2LastStage=object),
        "library.training.pp.contract": Mock(),
        "library.training.pp.errors": Mock(),
        "library.training.pp.generic_runtime": Mock(GenericPipelineRuntime=object, PpFamilyPlugin=object),
        "library.training.pp.stages": Mock(),
    }
    with patch.dict(sys.modules, imports):
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def run_swap(runtime, monkeypatch, caplog):
    monkeypatch.delenv("KREA2_PP_PROBE", raising=False)
    monkeypatch.delenv("KREA2_PP_SWAP_BLOCKS", raising=False)
    caplog.set_level(logging.INFO, logger=runtime.__name__)
    swap = Mock()
    monkeypatch.setattr(runtime, "enable_stage_block_swap", swap)
    model = SimpleNamespace(blocks=[], named_children=lambda: ())
    device = SimpleNamespace(type="cpu")

    def run(configured, env, swapped, requested):
        if env is not None:
            monkeypatch.setenv("KREA2_PP_SWAP_BLOCKS", env)
        swap.return_value = swapped
        runtime.Krea2PpPlugin().after_stage_module_built(
            model, layout=None, stage_module=model, network=None, rank=1,
            device=device, config=SimpleNamespace(blocks_to_swap=configured),
        )
        if requested:
            swap.assert_called_once_with(model.blocks, device, num_swap=requested)
        else:
            swap.assert_not_called()
        return [r for r in caplog.records if r.name == runtime.__name__]

    return run


@pytest.mark.parametrize(
    "configured, env, source",
    [(2, "invalid", "config.pipeline_parallel_blocks_to_swap"), (0, "2", "env.KREA2_PP_SWAP_BLOCKS")],
)
def test_in_range_logs_source_without_warning(run_swap, configured, env, source):
    records = run_swap(configured, env, [4, 5], requested=2)
    assert any(r.levelno == logging.INFO and f"source={source}" in r.getMessage() for r in records)
    assert not any(r.levelno >= logging.WARNING for r in records)


@pytest.mark.parametrize(
    "configured, env, source, swapped",
    [(5, "2", "config.pipeline_parallel_blocks_to_swap", [4, 5]), (0, "5", "env.KREA2_PP_SWAP_BLOCKS", [])],
)
def test_reduction_reports_rank_source_and_counts(run_swap, configured, env, source, swapped):
    records = run_swap(configured, env, swapped, requested=5)
    warning, = [r.getMessage() for r in records if r.levelno == logging.WARNING]
    assert "rank=1" in warning and f"source={source}" in warning
    assert "requested=5" in warning and f"limit={len(swapped)}" in warning
    assert f"effective={len(swapped)}" in warning


@pytest.mark.parametrize("env", [None, "", "0"])
def test_disabled_swap_stays_quiet(run_swap, env):
    assert not run_swap(0, env, [], requested=0)


@pytest.mark.parametrize("env", ["bad", "1.5", "-1"])
def test_invalid_env_rejected_before_swap(run_swap, env, runtime):
    with pytest.raises(ValueError, match="KREA2_PP_SWAP_BLOCKS"):
        run_swap(0, env, [], requested=0)
    runtime.enable_stage_block_swap.assert_not_called()
