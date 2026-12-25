"""Check frozen PP boundaries without starting a process group."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from library.training.pp import stages
from library.training.pp.errors import (
    CODE_FROZEN_BOUNDARY_MISMATCH,
    PipelineParallelError,
)


@pytest.fixture
def dist(monkeypatch):
    mock = Mock()
    mock.is_available.return_value = True
    mock.is_initialized.return_value = True
    monkeypatch.setattr(stages, "dist", mock)
    return mock


def _check(dist, records, *, world_size=None):
    index, inputs, outputs = records[0]
    stage = SimpleNamespace(
        stage_index=index, frozen_input_indices=inputs, frozen_output_indices=outputs
    )
    dist.get_world_size.return_value = (
        len(records) if world_size is None else world_size
    )

    def gather(result, payload, *, group):
        assert len(result) == dist.get_world_size.return_value
        assert payload == records[0]
        result[:] = records

    dist.all_gather_object.side_effect = gather
    stages.assert_frozen_boundary_agreement(stage)


@pytest.mark.parametrize(
    "records",
    [
        [(0, (), (1,)), (1, (1,), ())],
        [(2, (2,), ()), (0, (), (1,)), (1, (1,), (2,))],
    ],
)
def test_matching_boundaries_in_stage_order(dist, records):
    _check(dist, records)
    dist.all_gather_object.assert_called_once()


def test_mismatch_on_second_boundary(dist):
    records = [(0, (), (1,)), (1, (1,), (2,)), (2, (), ())]
    with pytest.raises(PipelineParallelError, match="stage 1 drops gradients") as exc:
        _check(dist, records)
    assert exc.value.code == CODE_FROZEN_BOUNDARY_MISMATCH


@pytest.mark.parametrize(
    ("world_size", "indices", "reason"),
    [
        (2, [0, 0], "duplicate stage 0"),
        (3, [0, 2], "missing stages [1]"),
        (3, [0, 1], "missing stages [2]"),
        (2, [1, 2], "unexpected stages [2]"),
        (2, [-1, 0], "unexpected stages [-1]"),
        (2, [0, 1, 2], "unexpected stages [2]"),
    ],
)
def test_invalid_topology(dist, world_size, indices, reason):
    records = [(index, (), ()) for index in indices]
    with pytest.raises(PipelineParallelError) as exc:
        _check(dist, records, world_size=world_size)
    assert exc.value.code == CODE_FROZEN_BOUNDARY_MISMATCH
    assert reason in exc.value.detail


@pytest.mark.parametrize(
    "item",
    [
        None,
        (1, ()),
        (1, (1,), (), ()),
        (True, (1,), ()),
        (1, None, ()),
        (1, (1,), ("x",)),
        (1, (1,), (-1,)),
    ],
)
def test_malformed_gathered_item(dist, item):
    with pytest.raises(PipelineParallelError, match="rank 1") as exc:
        _check(dist, [(0, (), (1,)), item])
    assert exc.value.code == CODE_FROZEN_BOUNDARY_MISMATCH


@pytest.mark.parametrize("available", [False, True])
def test_skip_without_distributed_group(dist, available):
    dist.is_available.return_value = available
    dist.is_initialized.return_value = False
    stages.assert_frozen_boundary_agreement(SimpleNamespace())
    if not available:
        dist.is_initialized.assert_not_called()
    dist.get_world_size.assert_not_called()
    dist.all_gather_object.assert_not_called()
