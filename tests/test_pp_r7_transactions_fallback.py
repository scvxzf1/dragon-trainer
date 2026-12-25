"""CPU regressions for PP gradient unscale and non-finite detection."""

import logging
from unittest.mock import Mock

import pytest
import torch

from library.training.pp import transactions as tx


@pytest.fixture(autouse=True)
def _isolate_warnings(monkeypatch, caplog):
    monkeypatch.setattr(tx, "_warned_foreach_fallbacks", set())
    caplog.set_level(logging.WARNING, logger=tx.__name__)


def test_homogeneous_unscale_uses_foreach_once(monkeypatch):
    mul = Mock(wraps=torch._foreach_mul_)
    monkeypatch.setattr(torch, "_foreach_mul_", mul)
    a, b = torch.tensor([8.0, -4.0]), torch.tensor([16.0])
    tx.divide_gradients(iter([a, None, b]), 8.0)
    mul.assert_called_once()
    assert a.tolist() == [1.0, -0.5]
    assert b.tolist() == [2.0]
    assert not tx.gradients_have_nonfinite([a, None, b])


@pytest.mark.parametrize("other", ["dtype", "device"])
def test_mixed_gradients_bypass_foreach_before_writing(monkeypatch, other):
    monkeypatch.setattr(torch, "_foreach_mul_", Mock(side_effect=AssertionError))
    monkeypatch.setattr(torch, "_foreach_norm", Mock(side_effect=AssertionError))
    a = torch.tensor([8.0])
    # A meta tensor supplies a second device without allocating accelerator memory.
    b = (
        torch.tensor([-4.0], dtype=torch.float64)
        if other == "dtype"
        else torch.empty(1, device="meta")
    )
    version = b._version
    tx.divide_gradients([a, b], 4.0)
    assert a.item() == 2.0
    assert b._version == version + 1
    if other == "dtype":
        assert b.item() == -1.0
    a.fill_(float("inf"))
    assert tx.gradients_have_nonfinite([a, b])


def test_unavailable_mul_warns_once_before_per_tensor_unscale(monkeypatch, caplog):
    monkeypatch.delattr(torch, "_foreach_mul_")
    for _ in range(2):
        grad = torch.tensor([12.0])
        tx.divide_gradients([grad], 4.0)
        assert grad.item() == 3.0
    warnings = [r for r in caplog.records if r.name == tx.__name__]
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING
    assert "_foreach_mul_" in warnings[0].message
    assert "unavailable" in warnings[0].message


@pytest.mark.parametrize("error", [
    MemoryError("allocation failed"),
    torch.cuda.OutOfMemoryError("allocation failed"),
    RuntimeError("out of memory"),
    RuntimeError("unsupported dtype on CUDA"),
    NotImplementedError("OOM"),
    RuntimeError("device-side assert triggered"),
    RuntimeError("unexpected norm failure"),
    TypeError("bad input"),
])
def test_scan_propagates_fatal_and_unknown_errors(monkeypatch, error):
    monkeypatch.setattr(torch, "_foreach_norm", Mock(side_effect=error))
    with pytest.raises(type(error)) as caught:
        tx.gradients_have_nonfinite([torch.tensor([1.0])])
    assert caught.value is error


@pytest.mark.parametrize("error", [
    RuntimeError("unsupported dtype"),
    TypeError("_foreach_norm() received an invalid combination of arguments"),
    NotImplementedError("missing norm kernel"),
])
def test_compatible_scan_fallback_warns_once_and_never_unscales_again(monkeypatch, caplog, error):
    monkeypatch.setattr(torch, "_foreach_norm", Mock(side_effect=error))
    grad = torch.tensor([8.0])
    tx.divide_gradients([grad], 4.0)
    assert not tx.gradients_have_nonfinite([grad])
    assert tx.gradients_have_nonfinite([grad, torch.tensor([float("nan")])])
    assert grad.item() == 2.0
    warnings = [r for r in caplog.records if r.name == tx.__name__]
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING
    assert "_foreach_norm" in warnings[0].message
    assert str(error) in warnings[0].message


@pytest.mark.parametrize("error", [RuntimeError("unsupported dtype"), torch.cuda.OutOfMemoryError()])
def test_partial_in_place_failure_is_never_retried(monkeypatch, error):
    def partial_mul(grads, factor):
        grads[0].mul_(factor)
        raise error

    monkeypatch.setattr(torch, "_foreach_mul_", partial_mul)
    a, b = torch.tensor([8.0]), torch.tensor([12.0])
    with pytest.raises(type(error)) as caught:
        tx.divide_gradients([a, b], 4.0)
    assert caught.value is error
    assert a.item() == 2.0
    assert b.item() == 12.0
