"""CPU regression checks for the compile helpers exposed by the harness."""

import logging
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from library.runtime import dynamo, harness, harness_tuning


def test_harness_reexports_tuning_helpers():
    facade = import_module("library.runtime.harness")
    assert facade.log is harness_tuning.log
    for name in (
        "_apply_activation_memory_budget",
        "_apply_partitioner_tuning",
        "_apply_cudagraph_skip_dynamic",
        "_lokr_compile_signature",
        "_estimate_lokr_recompile_limit",
        "_disable_dynamo_lru_cache",
        "_pin_lokr_checkpoint_compile_budget",
    ):
        assert getattr(facade, name) is getattr(harness_tuning, name)


def test_tuning_defaults_log_to_harness(monkeypatch, caplog):
    env = {"ANIMA_CUDAGRAPH_SKIP_DYNAMIC": "1"}
    monkeypatch.setattr(harness, "os", SimpleNamespace(environ=env))
    with caplog.at_level(logging.INFO, logger="library.runtime.harness"):
        harness._apply_activation_memory_budget(0.85, grad_ckpt=True)
        harness._apply_partitioner_tuning(
            recompute_views=True, aggressive_recomputation=False, grad_ckpt=True
        )
        harness._apply_cudagraph_skip_dynamic("default")

    messages = [r.getMessage() for r in caplog.records if r.name == harness.__name__]
    assert len(messages) == 3
    assert "activation_memory_budget ignored" in messages[0]
    assert "partitioner tuning" in messages[1]
    assert "has no cudagraphs" in messages[2]


def test_lokr_estimator_uses_harness_signature_override(monkeypatch):
    network = SimpleNamespace(modules=lambda: [1, 2, 3, 4])
    signature = Mock(side_effect=[None, (8,), (8,), (16,)])
    monkeypatch.setattr(harness, "_lokr_compile_signature", signature)

    estimate = harness._estimate_lokr_recompile_limit(network, n_token_families=32)
    assert estimate == (72, 3, 2)


def test_lokr_signature_is_looked_up_for_each_module(monkeypatch):
    def modules():
        yield object()
        monkeypatch.setattr(harness, "_lokr_compile_signature", lambda module: (8,))
        yield object()

    network = SimpleNamespace(modules=modules)
    estimate = harness._estimate_lokr_recompile_limit(network, n_token_families=None)
    assert estimate == (64, 1, 1)


def test_lru_workaround_uses_harness_torch_override(monkeypatch):
    setter = Mock()
    frame = SimpleNamespace(_set_lru_cache=setter)
    core = SimpleNamespace(_dynamo=SimpleNamespace(eval_frame=frame))
    monkeypatch.setattr(harness, "torch", SimpleNamespace(_C=core))

    assert harness._disable_dynamo_lru_cache(logger=harness.log) is True
    setter.assert_called_once_with(False)


def test_lru_workaround_warns_if_torch_is_unavailable(monkeypatch, caplog):
    monkeypatch.delattr(harness, "torch")
    assert harness._disable_dynamo_lru_cache(logger=harness.log) is False
    assert "Dynamo LRU cache ordering workaround failed" in caplog.text


def test_lokr_budget_uses_harness_overrides_and_forwards_logger(monkeypatch):
    estimate = Mock(return_value=(300, 100, 4))
    pin = Mock(side_effect=lambda name, value: value)
    disable = Mock(return_value=True)
    monkeypatch.setattr(harness, "_estimate_lokr_recompile_limit", estimate)
    monkeypatch.setattr(harness, "_disable_dynamo_lru_cache", disable)
    monkeypatch.setattr(dynamo, "pin_dynamo_limit", pin)
    network = object()
    logger = Mock(spec=logging.Logger)

    harness._pin_lokr_checkpoint_compile_budget(
        network, n_token_families=3, grad_ckpt=True, logger=logger
    )

    estimate.assert_called_once_with(network, n_token_families=3)
    assert pin.call_args_list == [
        call("recompile_limit", 300),
        call("accumulated_recompile_limit", 1200),
    ]
    disable.assert_called_once_with(logger=logger)
    logger.warning.assert_called_once()


def test_lru_override_installed_during_estimation_is_respected(monkeypatch):
    original = Mock(return_value=False)
    replacement = Mock(return_value=True)

    def estimate(network, *, n_token_families):
        monkeypatch.setattr(harness, "_disable_dynamo_lru_cache", replacement)
        return 64, 1, 1

    monkeypatch.setattr(harness, "_disable_dynamo_lru_cache", original)
    monkeypatch.setattr(harness, "_estimate_lokr_recompile_limit", estimate)
    monkeypatch.setattr(dynamo, "pin_dynamo_limit", lambda name, value: value)
    harness._pin_lokr_checkpoint_compile_budget(
        object(), n_token_families=None, grad_ckpt=True, logger=harness.log
    )
    original.assert_not_called()
    replacement.assert_called_once_with(logger=harness.log)


def test_invalid_lokr_factor_raises_before_dynamo_changes(monkeypatch):
    module = SimpleNamespace(lokr_w1=object(), lokr_w2=object(), factor="invalid")
    network = SimpleNamespace(modules=lambda: [module])
    pin = Mock()
    disable = Mock()
    monkeypatch.setattr(dynamo, "pin_dynamo_limit", pin)
    monkeypatch.setattr(harness, "_disable_dynamo_lru_cache", disable)

    with pytest.raises(ValueError, match="invalid"):
        harness._pin_lokr_checkpoint_compile_budget(
            network, n_token_families=None, grad_ckpt=True, logger=harness.log
        )
    pin.assert_not_called()
    disable.assert_not_called()
