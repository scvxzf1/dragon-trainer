"""CPU checks for Krea-2 PP cached text condition shapes, masks, and trimming."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch

from library.training.pp.errors import CODE_CONFIG_INVALID, PipelineParallelError
from library.training.pp.trainer_adapters import Krea2TrainerAdapter


def _batch(hiddens, mask, *, latents=None):
    return {
        "latents": latents if latents is not None else torch.zeros(2, 16, 8, 8),
        "text_encoder_outputs_list": [hiddens, mask],
    }


def _accel():
    return SimpleNamespace(device=torch.device("cpu"))


def test_wire_shape_reads_sequence_dim_not_layer_dim() -> None:
    adapter = Krea2TrainerAdapter()
    hiddens = torch.zeros(2, 64, 12, 16)
    mask = torch.ones(2, 64, dtype=torch.bool)
    wire_shape, max_text_tokens = adapter.wire_shape_from_batch(_batch(hiddens, mask))
    assert wire_shape == (2, 16, 1, 8, 8)
    assert max_text_tokens == 64


@pytest.mark.parametrize(
    "hiddens,mask",
    [
        (torch.zeros(2, 64, 16), torch.ones(2, 64, dtype=torch.bool)),  # 3D hiddens
        (torch.zeros(2, 64, 12, 16), torch.ones(2, 64, 1, dtype=torch.bool)),  # 3D mask
        (torch.zeros(2, 64, 12, 16), torch.ones(2, 32, dtype=torch.bool)),  # seq mismatch
        (torch.zeros(2, 64, 12, 16), torch.ones(1, 64, dtype=torch.bool)),  # batch mismatch
        (torch.zeros(2, 64, 12, 16), None),  # missing mask
        (None, torch.ones(2, 64, dtype=torch.bool)),  # missing hiddens
    ],
)
def test_invalid_text_bundle_fails_closed(hiddens, mask) -> None:
    adapter = Krea2TrainerAdapter()
    with pytest.raises(PipelineParallelError) as exc:
        adapter.wire_shape_from_batch(_batch(hiddens, mask))
    assert exc.value.code == CODE_CONFIG_INVALID
    with pytest.raises(PipelineParallelError) as exc2:
        adapter.prepare_conditions(
            None, None, _batch(hiddens, mask), accelerator=_accel(), weight_dtype=torch.bfloat16
        )
    assert exc2.value.code == CODE_CONFIG_INVALID


def test_prepare_conditions_trims_contiguous_prefix_mask() -> None:
    adapter = Krea2TrainerAdapter()
    hiddens = torch.arange(2 * 8 * 12 * 4, dtype=torch.float32).reshape(2, 8, 12, 4)
    mask = torch.tensor(
        [
            [True, True, True, False, False, False, False, False],
            [True, True, True, True, True, False, False, False],
        ]
    )
    out = adapter.prepare_conditions(
        None, None, _batch(hiddens, mask), accelerator=_accel(), weight_dtype=torch.float32
    )
    assert out["context"].shape == (2, 5, 12, 4)
    assert out["mask"].shape == (2, 5)
    assert torch.equal(out["context"], hiddens[:, :5])
    assert torch.equal(out["mask"], mask[:, :5])


def test_prepare_conditions_preserves_non_contiguous_mask_without_dropping_tokens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    adapter = Krea2TrainerAdapter()
    hiddens = torch.arange(2 * 6 * 12 * 4, dtype=torch.float32).reshape(2, 6, 12, 4)
    mask = torch.tensor(
        [
            [True, False, True, False, True, False],
            [True, True, False, False, False, False],
        ]
    )
    with caplog.at_level(logging.WARNING, logger="library.training.pp.trainer_adapters"):
        out = adapter.prepare_conditions(
            None, None, _batch(hiddens, mask), accelerator=_accel(), weight_dtype=torch.float32
        )
    assert out["context"].shape == (2, 6, 12, 4)
    assert out["mask"].shape == (2, 6)
    assert torch.equal(out["mask"], mask)
    assert any("not a contiguous prefix" in rec.message for rec in caplog.records)
