"""Missing evidence must never make two commit-boundary digests agree."""

import json
import sys
from importlib.util import find_spec
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest


@pytest.fixture(scope="module")
def rank_digest(repo_root):
    if find_spec("torch") is not None:
        from library.training.multigpu import rank_digest

        yield rank_digest
        return

    # Skip the eager training imports. The byte-view test only needs dtype tokens.
    training = ModuleType("library.training")
    training.__path__ = [str(repo_root / "library" / "training")]
    torch = SimpleNamespace(uint8=object(), float32=object())
    with patch.dict(sys.modules, {"library.training": training, "torch": torch}):
        from library.training.multigpu import rank_digest

        yield rank_digest


def _fail():
    raise RuntimeError("state read failed")


def test_optional_absences_keep_the_normal_digest_and_comparison(rank_digest):
    pair = {i: rank_digest.build(rank=i, global_step=5) for i in range(2)}
    assert pair[0]["scaler"] == {"present": False}
    assert pair[0]["optimizer"] == {"step": None}
    assert pair[0]["scheduler"] == {"lrs": None}
    assert pair[0]["window"] == {}
    result = rank_digest.compare(pair, 2)
    assert result["equal"] is True
    assert result["codes"] == []
    assert result["differences"] == {}


def test_observed_optimizer_steps_still_report_the_actual_difference(rank_digest):
    pair = {
        i: rank_digest.build(rank=i, optimizer=SimpleNamespace(step_count=5 + i))
        for i in range(2)
    }
    result = rank_digest.compare(pair, 2)
    assert result["equal"] is False
    assert result["codes"] == [rank_digest.CODE_DIGEST_MISMATCH]
    assert result["differences"] == {"optimizer": {"0": {"step": 5}, "1": {"step": 6}}}


@pytest.mark.parametrize(
    "field,source",
    [
        ("scaler", SimpleNamespace(get_scale=_fail)),
        ("scaler", SimpleNamespace(get_scale=lambda: 8, state_dict=_fail)),
        ("optimizer", SimpleNamespace(state_dict=_fail)),
        ("scheduler", SimpleNamespace(get_last_lr=_fail, param_groups=[{"lr": 0.1}])),
    ],
)
def test_identical_failures_survive_disk_round_trip(rank_digest, tmp_path, field, source):
    for rank in range(2):
        digest = rank_digest.build(rank=rank, **{field: source})
        rank_digest.write(digest, str(tmp_path))
    summary = rank_digest.summarize_state_dir(str(tmp_path), 2)
    assert summary["complete"] is True
    assert summary["equal"] is False
    assert summary["differences"] == [field]
    if field in rank_digest.AXES:
        assert summary["axes"][field] is not True
    for rank in ("0", "1"):
        evidence = summary["ranks"][rank][field]
        assert evidence["status"] == "unavailable"
        assert "state read failed" in evidence["error"]


def test_failed_read_is_distinct_from_a_legitimately_absent_step(rank_digest):
    left = rank_digest.build(rank=0)
    right = rank_digest.build(rank=1, optimizer=SimpleNamespace(state_dict=_fail))
    result = rank_digest.compare({0: left, 1: right}, 2)
    assert result["equal"] is False
    assert result["optimizer_equal"] is not True
    assert result["scaler_equal"] is True
    values = result["differences"]["optimizer"]
    assert values["0"] == {"step": None}
    assert "RuntimeError: state read failed" in values["1"]["error"]


def test_raw_byte_failure_never_uses_a_float32_fallback(rank_digest):
    tensor = Mock(dtype="torch.float64", shape=(1,))
    tensor.numel.return_value = 1
    cpu = tensor.detach.return_value.to.return_value
    flat = cpu.contiguous.return_value.reshape.return_value
    flat.numel.return_value = 1
    flat.view.side_effect = RuntimeError("byte view failed")
    flat.to.return_value.numpy.return_value.tobytes.return_value = bytes(4)
    pair = {i: rank_digest.build(rank=i, adapter={"w": tensor}) for i in range(2)}
    flat.to.assert_not_called()
    result = rank_digest.compare(pair, 2)
    assert result["equal"] is False
    assert result["adapter_equal"] is not True
    assert "byte view failed" in result["differences"]["adapter"]["0"]["error"]
    assert pair[0]["adapter"]["aggregate"] is None


def test_failed_numel_does_not_produce_a_zero_count(rank_digest, monkeypatch):
    monkeypatch.setattr(rank_digest, "tensor_hash", lambda tensor: "hash")
    digest = rank_digest.build(adapter={"w": SimpleNamespace(numel=_fail)})
    assert digest["adapter"]["numel"] is None
    assert "state read failed" in digest["adapter"]["error"]


def test_both_ranks_missing_a_field_or_step_cannot_agree(rank_digest):
    pair = {i: rank_digest.build(rank=i) for i in range(2)}
    for digest in pair.values():
        del digest["epoch"]
        del digest["optimizer"]["step"]
    result = rank_digest.compare(pair, 2)
    assert result["equal"] is False
    assert result["position_equal"] is not True
    assert result["optimizer_equal"] is not True
    assert set(result["differences"]) == {"epoch", "optimizer"}


def test_missing_rank_cannot_confirm_any_axis(rank_digest):
    result = rank_digest.compare({0: rank_digest.build(rank=0)}, 2)
    assert result["missing"] == [1]
    assert result["position_equal"] is None
    assert all(value is None for value in result["axes"].values())


def test_unserializable_evidence_is_not_compared_as_text(rank_digest, tmp_path):
    digest = rank_digest.build(rank=0)
    digest["optimizer"]["step"] = object()
    result = rank_digest.compare({0: digest, 1: digest}, 2)
    assert result["equal"] is False
    assert "TypeError" in result["differences"]["optimizer"]["0"]["error"]
    json.dumps(result)
    rank_digest.write(digest, str(tmp_path))
    summary = rank_digest.summarize_state_dir(str(tmp_path), 1)
    assert summary["equal"] is False
    assert summary["differences"] == ["optimizer"]
    assert "TypeError" in summary["ranks"]["0"]["optimizer"]["error"]
    assert "step" in digest["optimizer"]


def test_memory_error_propagates_and_device_error_is_recorded(rank_digest):
    source = SimpleNamespace(state_dict=Mock(side_effect=MemoryError("out of memory")))
    with pytest.raises(MemoryError, match="out of memory"):
        rank_digest.build(optimizer=source)
    source.state_dict.side_effect = RuntimeError("CUDA error: device failure")
    evidence = rank_digest.build(optimizer=source)["optimizer"]
    assert evidence["status"] == "unavailable"
    assert "CUDA error: device failure" in evidence["error"]
