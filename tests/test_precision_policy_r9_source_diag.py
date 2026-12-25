"""CPU-only checks for mixed-precision source diagnostics."""

import logging
import runpy
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def resolve(monkeypatch, repo_root):
    # Exercise the policy without importing the training stack or probing CUDA.
    cuda = SimpleNamespace(is_available=lambda: True)
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
        policy = runpy.run_path(str(repo_root / "library/training/precision_policy.py"))
    monkeypatch.setattr("library.env.load_dotenv", lambda: {})
    return policy["resolve_mixed_precision"]


@pytest.mark.parametrize(
    ("family", "base_compute"),
    [("anima", "bf16"), ("anima", "nf4"), ("krea2_raw", "bf16")],
)
def test_pre_ampere_records_rewrite_source(resolve, family, base_compute):
    args = SimpleNamespace(
        mixed_precision="bf16", model_family=family, base_compute=base_compute
    )
    resolve(args, get_capability=lambda: (7, 5))

    assert args.mixed_precision == "fp16"
    assert args._mixed_precision_source == (
        "precision_policy:sm_75<8 has no native bf16 (rewritten from bf16)"
    )


def test_krea2_nf4_keeps_outer_bf16_and_source(resolve):
    args = SimpleNamespace(
        mixed_precision="bf16",
        model_family="krea2_raw",
        base_compute="nf4",
        _mixed_precision_source="launcher",
    )
    resolve(args, get_capability=lambda: (7, 0))

    assert args.mixed_precision == "bf16"
    assert args._mixed_precision_source == "launcher"


class ReadOnlySourceArgs:
    mixed_precision = "bf16"

    def __init__(self, error):
        self.error = error

    @property
    def _mixed_precision_source(self):
        return "launcher"

    @_mixed_precision_source.setter
    def _mixed_precision_source(self, value):
        raise self.error


@pytest.mark.parametrize("error", [AttributeError, TypeError])
def test_read_only_source_warns_and_keeps_fp16(resolve, caplog, error):
    args = ReadOnlySourceArgs(error("source is read-only"))
    with caplog.at_level(logging.WARNING):
        resolve(args, get_capability=lambda: (7, 0))

    assert args.mixed_precision == "fp16"
    assert args._mixed_precision_source == "launcher"
    assert any(
        record.levelno == logging.WARNING
        and "_mixed_precision_source" in record.message
        and "ReadOnlySourceArgs" in record.message
        and error.__name__ in record.message
        and "source is read-only" in record.message
        for record in caplog.records
    )


def test_unexpected_source_error_propagates(resolve):
    args = ReadOnlySourceArgs(RuntimeError("source write failed"))
    with pytest.raises(RuntimeError, match="source write failed"):
        resolve(args, get_capability=lambda: (7, 0))
