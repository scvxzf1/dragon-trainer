from pathlib import Path
from runpy import run_path

import pytest

# Load the standalone helper without importing the training package and PyTorch.
batch_divisibility_message = run_path(
    str(Path(__file__).parents[1] / "library/training/pp/krea2_batch.py")
)["batch_divisibility_message"]


@pytest.mark.parametrize("batch", [2, 4])
def test_divisible_batch_is_valid(batch):
    assert batch_divisibility_message(batch, 2) is None


@pytest.mark.parametrize("batch", [0, -2])
def test_nonpositive_batch_is_rejected_even_when_divisible(batch):
    message = batch_divisibility_message(batch, 2)
    assert message is not None
    assert "positive integer" in message
    assert "batch_size >= 2" in message


@pytest.mark.parametrize("microbatches", [0, -2])
def test_nonpositive_microbatches_are_rejected(microbatches):
    message = batch_divisibility_message(4, microbatches)
    assert message is not None
    assert f"pipeline_parallel_microbatches={microbatches}" in message


@pytest.mark.parametrize("batch,suggestion", [
    (1, "Set batch_size=2"),
    (3, "Set --pipeline_parallel_microbatches=3"),
    (37, "Set train_batch_size / dataset batch_size=38"),
])
def test_nondivisible_batch_has_recommendation(batch, suggestion):
    message = batch_divisibility_message(batch, 2)
    assert message is not None
    assert suggestion in message
