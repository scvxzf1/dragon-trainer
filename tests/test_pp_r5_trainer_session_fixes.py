"""CPU-only PP loss and bundle regressions, without a live process group."""

import sys
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from threading import Barrier
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest


@pytest.fixture(scope="module")
def pp():
    if find_spec("torch") is not None:
        from library.training import pp

        yield pp
        return

    # Keep the scalar and filesystem paths runnable without the training stack.
    training = ModuleType("library.training")
    training.__path__ = [str(Path(__file__).parents[1] / "library" / "training")]
    dist = SimpleNamespace(is_available=lambda: False)
    torch = SimpleNamespace(
        distributed=dist, Tensor=object, device=namedtuple("device", "type"),
        is_tensor=lambda value: False,
    )
    with patch.dict(sys.modules, {"library.training": training, "torch": torch, "torch.distributed": dist}):
        from library.training import pp

        yield pp


def _step(pp, scale, losses):
    runtime = Mock(device=pp.trainer_session.torch.device("cpu"), is_last=bool(losses))
    runtime.step.return_value = (None, losses)
    runtime.optimizer_step.return_value = pp.PpStepOutcome(False, False, False, scale, 2.0)
    inputs = Mock()
    inputs.step_kwargs.return_value = {}
    counters = pp.PpLoopCounters()
    pp.pp_train_step(runtime, inputs, counters)
    return counters.last_loss


@pytest.mark.parametrize("scale", [0.5, 0.25, 1.0, 8.0])
def test_loss_uses_current_scale_for_all_microbatches(pp, scale):
    assert _step(pp, scale, [0.25 * scale, 0.5 * scale]) == pytest.approx(0.75)


@pytest.mark.parametrize("scale", [0.0, -0.5, float("nan"), float("inf")])
@pytest.mark.parametrize("losses", [[], [1.0]])
def test_invalid_scale_rejected_on_both_stages(pp, scale, losses):
    with pytest.raises(pp.PipelineParallelError, match="pp_grad_scaler_missing: .*scale"):
        _step(pp, scale, losses)


def _bundle(output, *, missing=()):
    root = output / "pp_runs" / "run-step7"
    root.mkdir(parents=True)
    (root / "pp_checkpoint.json").write_text("{}")
    for rank in range(2):
        for name in (f"pp_stage-rank{rank}.pt", f"trainer_state_rank{rank}.pt"):
            if name not in missing:
                (root / name).write_bytes(b"saved")
    return root


def _save(pp, output, *, allow_existing=True, rank=0, group=None):
    runtime = SimpleNamespace(layout=SimpleNamespace(stage_index=rank), process_group=group)
    return pp.save_pp_bundle(
        SimpleNamespace(output_dir=output), runtime,
        counters=pp.PpLoopCounters(global_step=7), scheduler=None, run_id="run",
        accelerator=SimpleNamespace(is_main_process=rank == 0), allow_existing=allow_existing,
    )


def _two_rank_dist(gather):
    return SimpleNamespace(
        is_available=lambda: True, is_initialized=lambda: True,
        get_world_size=lambda group: 2, all_gather_object=gather, barrier=Mock(),
    )


def test_new_bundle_then_same_step_skip(pp, tmp_path):
    group = object()
    root = tmp_path / "pp_runs" / "run-step7"

    def agree(results, local, *, group):
        results[:] = [local, local]

    dist = _two_rank_dist(agree)
    with (
        patch.object(pp.trainer_session, "dist", dist),
        patch.object(pp.checkpoint, "save_distributed_checkpoint") as save,
        patch.object(pp.trainer_resume, "capture_trainer_payload", return_value={}),
        patch.object(pp.trainer_resume, "save_trainer_resume") as save_trainer,
    ):
        save.return_value = SimpleNamespace(root=root, step=7)
        assert _save(pp, tmp_path, rank=1, group=group) == str(root)
        _bundle(tmp_path)  # Files left by the two ranks after the first save.
        assert _save(pp, tmp_path, rank=1, group=group) == str(root)
        save.assert_called_once()
        assert save.call_args.kwargs["group"] is group
        save_trainer.assert_called_once_with(str(root), rank=1, payload={}, group=group)
        dist.barrier.assert_called_once_with(group=group)


def test_existing_bundle_refused_when_skip_disabled(pp, tmp_path):
    _bundle(tmp_path)
    with pytest.raises(pp.PipelineParallelError, match="pp_checkpoint_run_root_not_new"):
        _save(pp, tmp_path, allow_existing=False)


@pytest.mark.parametrize("missing", [
    ("trainer_state_rank0.pt", "trainer_state_rank1.pt", "pp_stage-rank0.pt", "pp_stage-rank1.pt"),
    ("trainer_state_rank0.pt", "trainer_state_rank1.pt"),
    ("trainer_state_rank1.pt",),
    ("pp_stage-rank0.pt",),
])
def test_incomplete_bundle_never_skips_or_overwrites(pp, tmp_path, missing):
    root = _bundle(tmp_path, missing=missing)
    with patch.object(pp.checkpoint, "save_distributed_checkpoint") as save:
        with pytest.raises(pp.PipelineParallelError, match="pp_checkpoint_incomplete") as error:
            _save(pp, tmp_path)
        save.assert_not_called()
    assert all(name in str(error.value) for name in missing)
    assert (root / "pp_checkpoint.json").read_text() == "{}"


@pytest.mark.parametrize("other_view", ["absent", "partial"])
def test_rank_disagreement_refuses_on_both_sides_before_save(pp, tmp_path, other_view):
    outputs = [tmp_path / "rank0", tmp_path / "rank1"]
    _bundle(outputs[0])
    if other_view == "partial":
        _bundle(outputs[1], missing=("trainer_state_rank1.pt",))

    # Exchange the actual local decisions in memory, with a bounded wait if
    # either rank incorrectly skips the collective.
    process_group = object()
    views = []
    ready = Barrier(2, timeout=3)

    def gather(results, local, *, group):
        assert group is process_group
        views.append(local)
        ready.wait()
        results[:] = views

    def attempt(rank):
        with pytest.raises(pp.PipelineParallelError, match="pp_checkpoint_incomplete") as error:
            _save(pp, outputs[rank], rank=rank, group=process_group)
        return error.value.code

    dist = _two_rank_dist(gather)
    with (
        patch.object(pp.trainer_session, "dist", dist),
        patch.object(pp.checkpoint, "save_distributed_checkpoint") as save,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        assert list(pool.map(attempt, range(2))) == ["pp_checkpoint_incomplete"] * 2
        dist.barrier.assert_not_called()
        save.assert_not_called()
