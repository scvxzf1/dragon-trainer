import logging
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from library.training.preview_lifecycle import preview_lifecycle


@pytest.mark.parametrize("existing", [False, True])
def test_preview_network_is_temporary(existing, caplog):
    previous = object()
    dit = SimpleNamespace(_preview_network=previous) if existing else SimpleNamespace()
    network = torch.nn.Identity()

    with preview_lifecycle(dit, network):
        assert dit._preview_network is network

    if existing:
        assert dit._preview_network is previous
    else:
        assert not hasattr(dit, "_preview_network")
    assert not caplog.records


def test_slotted_model_warns_and_continues(caplog):
    class SlottedDiT:
        __slots__ = ()

    dit = SlottedDiT()
    with preview_lifecycle(dit, torch.nn.Identity()):
        assert not hasattr(dit, "_preview_network")

    (warning,) = caplog.records
    assert warning.levelno == logging.WARNING
    assert "SlottedDiT" in warning.message
    assert "_preview_network" in warning.message
    assert "adapter routing" in warning.message


@pytest.mark.parametrize("error", [TypeError, RuntimeError])
def test_injection_error_on_existing_property(error, caplog):
    class ReadOnlyDiT:
        @property
        def _preview_network(self):
            return None

        @_preview_network.setter
        def _preview_network(self, value):
            raise error("hook rejected")

    network = torch.nn.Identity()
    if error is RuntimeError:
        with pytest.raises(RuntimeError, match="hook rejected"):
            with preview_lifecycle(ReadOnlyDiT(), network):
                pytest.fail("failed injection must stop preview")
    else:
        with preview_lifecycle(ReadOnlyDiT(), network):
            assert not network.training
        (warning,) = caplog.records
        assert warning.levelno == logging.WARNING
        assert "ReadOnlyDiT" in warning.message
        assert "hook rejected" in warning.message
        assert "adapter routing" in warning.message
    assert network.training


class StickyDiT:
    def __init__(self, error, existing):
        self.error = error
        if existing:
            self.value = None

    @property
    def _preview_network(self):
        return self.value

    @_preview_network.setter
    def _preview_network(self, value):
        if value is None:
            raise self.error("cannot restore hook")
        self.value = value

    @_preview_network.deleter
    def _preview_network(self):
        raise self.error("cannot delete hook")


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("error", [AttributeError, TypeError, RuntimeError])
def test_cleanup_error_preserves_training_mode(existing, error, caplog):
    network = torch.nn.Identity()
    dit = StickyDiT(error, existing)
    reason = "cannot restore hook" if existing else "cannot delete hook"
    expected = pytest.raises(RuntimeError, match=reason) if error is RuntimeError else nullcontext()
    with expected:
        with preview_lifecycle(dit, network):
            assert dit._preview_network is network
    assert network.training
    if error is not RuntimeError:
        (warning,) = caplog.records
        assert warning.levelno == logging.WARNING
        assert "StickyDiT" in warning.message
        assert reason in warning.message
        assert "_preview_network" in warning.message


def test_cleanup_runtime_error_is_reported_on_original_error():
    with pytest.raises(ValueError, match="sample failed") as caught:
        with preview_lifecycle(StickyDiT(RuntimeError, existing=False), torch.nn.Identity()):
            raise ValueError("sample failed")
    assert "cannot delete hook" in caught.value.__notes__[0]
