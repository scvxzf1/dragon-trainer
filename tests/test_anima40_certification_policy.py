"""Verify 40-block Anima separates structural admission from SHA256 certification."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch

from library.anima import checkpoint as anima_checkpoint
from library.anima import compat as anima_compat
from library.anima import weights as anima_utils
from library.training import model_loading


class _SentinelStop(RuntimeError):
    pass


def _run_load_anima_dit(monkeypatch: pytest.MonkeyPatch, layout, sha256: str):
    args = SimpleNamespace(
        pretrained_model_name_or_path="models/anima_test.safetensors",
        attn_mode="sdpa",
        xformers=False,
        lora_path=None,
        attn_softmax_scale=None,
        model_family="anima",
        network_module="networks.lora_anima",
        base_compute="bf16",
        network_args=[],
    )
    accelerator = SimpleNamespace(device=torch.device("cpu"))
    monkeypatch.setattr(anima_checkpoint, "inspect_anima_checkpoint", lambda _path: layout)
    monkeypatch.setattr(anima_checkpoint, "anima_checkpoint_sha256", lambda _path: sha256)

    def _stop_after_admission(*_a, **_kw):
        raise _SentinelStop("reached load_anima_model")

    monkeypatch.setattr(anima_utils, "load_anima_model", _stop_after_admission)
    with pytest.raises(_SentinelStop):
        model_loading._load_anima_dit(
            SimpleNamespace(is_swapping_blocks=False),
            args,
            torch.bfloat16,
            accelerator,
            [],
        )
    return args


def _layout(num_blocks: int) -> anima_checkpoint.AnimaCheckpointLayout:
    return anima_checkpoint.AnimaCheckpointLayout(
        arch="anima_29" if num_blocks == 40 else "anima_28",
        variant="anima-2.9b" if num_blocks == 40 else "anima-2b",
        num_blocks=num_blocks,
        model_channels=2048,
        num_heads=16,
        key_prefix="",
    )


def test_certified_40_block_anima_passes_without_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="library.training.model_loading"):
        args = _run_load_anima_dit(
            monkeypatch, _layout(40), anima_compat.ANIMA29_PREVIEW_V1_SHA256
        )
    assert args._anima_base_certified is True
    assert args.anima_base_sha256 == anima_compat.ANIMA29_PREVIEW_V1_SHA256
    assert not any("not the certified" in rec.message for rec in caplog.records)


def test_uncertified_40_block_anima_warns_and_preserves_sha256(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    custom_sha = "a" * 64
    with caplog.at_level(logging.WARNING, logger="library.training.model_loading"):
        args = _run_load_anima_dit(monkeypatch, _layout(40), custom_sha)
    assert args._anima_base_certified is False
    assert args.anima_base_sha256 == custom_sha
    assert any("not the certified" in rec.message for rec in caplog.records)


def test_28_block_anima_leaves_certification_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def _unexpected_hash(_path):
        nonlocal called
        called = True
        return "0" * 64

    args = SimpleNamespace(
        pretrained_model_name_or_path="models/anima_28.safetensors",
        attn_mode="sdpa",
        xformers=False,
        lora_path=None,
        attn_softmax_scale=None,
        model_family="anima",
        network_module="networks.lora_anima",
        base_compute="bf16",
        network_args=[],
    )
    accelerator = SimpleNamespace(device=torch.device("cpu"))
    monkeypatch.setattr(anima_checkpoint, "inspect_anima_checkpoint", lambda _p: _layout(28))
    monkeypatch.setattr(anima_checkpoint, "anima_checkpoint_sha256", _unexpected_hash)

    def _stop(*_a, **_kw):
        raise _SentinelStop("reached load_anima_model")

    monkeypatch.setattr(anima_utils, "load_anima_model", _stop)
    with pytest.raises(_SentinelStop):
        model_loading._load_anima_dit(
            SimpleNamespace(is_swapping_blocks=False),
            args,
            torch.bfloat16,
            accelerator,
            [],
        )
    assert called is False
    assert args._anima_base_certified is None
