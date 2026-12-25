"""R34 narrow-except contracts for best-effort probes and fallbacks."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import subprocess
import torch

from library.config import loader
from library.quantization import fp8_linear
from library.runtime import offloading, offloading_helpers
from library.training import hashing


def test_foreach_copy_falls_back_only_for_runtime_backend_failure(monkeypatch):
    copy = Mock(side_effect=RuntimeError("unsupported"))
    monkeypatch.setattr(offloading, "torch", SimpleNamespace(_foreach_copy_=copy))
    dst = [SimpleNamespace(device=torch.device("cuda"), dtype=torch.float32, numel=lambda: 2)] * 2
    src = [torch.zeros(2), torch.ones(2)]

    assert offloading_helpers._try_foreach_h2d_copy(dst, src) is False

    copy.side_effect = TypeError("bad call")
    with pytest.raises(TypeError, match="bad call"):
        offloading_helpers._try_foreach_h2d_copy(dst, src)


@pytest.mark.parametrize("error", [AttributeError, OverflowError, RuntimeError, ValueError])
def test_master_size_ignores_invalid_optional_size_metadata(error):
    master = SimpleNamespace(stored_nbytes=Mock(side_effect=error("unavailable")), nbytes=9)
    assert offloading_helpers._master_stored_nbytes(master) == 0


def test_master_size_does_not_hide_type_errors():
    master = SimpleNamespace(stored_nbytes=Mock(side_effect=TypeError("bad size")))
    with pytest.raises(TypeError, match="bad size"):
        offloading_helpers._master_stored_nbytes(master)


def test_config_scalar_or_twodim_keeps_sequence_fallback():
    convert = loader.ConfigSanitizer._ConfigSanitizer__validate_and_convert_scalar_or_twodim
    assert convert(float, [1.0, 2.0]) == (1.0, 2.0)


def test_config_scalar_or_twodim_does_not_hide_type_errors(monkeypatch):
    calls = 0

    def fake_schema(_schema):
        nonlocal calls
        calls += 1
        if calls == 1:
            return lambda value: value
        return Mock(side_effect=TypeError("schema programming error"))

    monkeypatch.setattr(loader, "Schema", fake_schema)
    convert = loader.ConfigSanitizer._ConfigSanitizer__validate_and_convert_scalar_or_twodim
    with pytest.raises(TypeError, match="schema programming error"):
        convert(float, 1.0)


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("git missing"),
        subprocess.CalledProcessError(128, "git"),
        UnicodeDecodeError("ascii", b"\xff", 0, 1, "invalid byte"),
    ],
)
def test_git_hash_returns_unknown_for_expected_git_failures(monkeypatch, error):
    monkeypatch.setattr(hashing.subprocess, "check_output", Mock(side_effect=error))
    assert hashing.get_git_revision_hash() == "(unknown)"


def test_git_hash_does_not_hide_type_errors(monkeypatch):
    monkeypatch.setattr(hashing.subprocess, "check_output", Mock(side_effect=TypeError("bad subprocess call")))
    with pytest.raises(TypeError, match="bad subprocess call"):
        hashing.get_git_revision_hash()


def test_fp8_probe_reports_runtime_failures_but_propagates_type_errors(monkeypatch):
    fp8_linear.clear_fp8_hardware_probe_cache()
    monkeypatch.setattr(fp8_linear.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(fp8_linear.torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(fp8_linear.torch, "ones", Mock(side_effect=RuntimeError("probe failed")))

    supported, reason = fp8_linear._probe("rowwise", torch.device("cuda"))
    assert supported is False and "probe failed" in reason

    fp8_linear._probe.cache_clear()
    fp8_linear.torch.ones.side_effect = TypeError("bad tensor call")
    with pytest.raises(TypeError, match="bad tensor call"):
        fp8_linear._probe("rowwise", torch.device("cuda"))


def test_fp8_direction_probe_does_not_hide_type_errors(monkeypatch):
    monkeypatch.setattr(fp8_linear, "_product", Mock(side_effect=TypeError("bad probe call")))
    with pytest.raises(TypeError, match="bad probe call"):
        fp8_linear._probe_direction(object(), object(), False)


def test_fp8_public_probe_reports_device_runtime_failure(monkeypatch):
    monkeypatch.setattr(fp8_linear, "_probe", Mock(side_effect=RuntimeError("device failed")))
    assert fp8_linear.probe_fp8_hardware_support("rowwise", "cpu") == (
        False,
        "RuntimeError: device failed",
    )

    with pytest.raises(TypeError, match="device"):
        fp8_linear.probe_fp8_hardware_support("rowwise", object())
