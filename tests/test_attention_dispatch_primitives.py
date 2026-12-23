from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from networks import attention_dispatch


def test_flash_varlen_shared_primitive_supports_key_padding_and_preserves_padding(monkeypatch):
    calls = SimpleNamespace()

    def fake_flash(q, k, v, cu_q, cu_k, max_q, max_k, *, softmax_scale=None):
        calls.values = (q.shape, k.shape, cu_q.tolist(), cu_k.tolist(), max_q, max_k, softmax_scale)
        return q

    monkeypatch.setattr(attention_dispatch, "flash_attn_available_for_tensor", lambda _tensor: True)
    monkeypatch.setattr(attention_dispatch, "flash_attn_varlen_func", fake_flash)
    q = torch.randn(2, 5, 4, 3, dtype=torch.float16, requires_grad=True)
    k = torch.randn(2, 5, 2, 3, dtype=torch.float16, requires_grad=True)
    valid = torch.tensor([[True, True, True, False, False], [True, True, True, True, False]])

    output = attention_dispatch.flash_varlen_with_bool_mask(q, k, k, mask=valid, softmax_scale=0.25)
    assert calls.values == (torch.Size([10, 4, 3]), torch.Size([7, 2, 3]), [0, 5, 10], [0, 3, 7], 5, 4, 0.25)
    assert output.shape == q.shape
    assert torch.isfinite(output).all()


def test_flash_varlen_shared_primitive_accepts_krea_outer_mask(monkeypatch):
    calls = SimpleNamespace()

    def fake_flash(q, k, v, cu_q, cu_k, max_q, max_k, *, softmax_scale=None):
        calls.values = (cu_q.tolist(), cu_k.tolist(), max_q, max_k)
        repeat = q.shape[1] // k.shape[1]
        return q + k.repeat_interleave(repeat, dim=1) + v.repeat_interleave(repeat, dim=1)

    monkeypatch.setattr(attention_dispatch, "flash_attn_available_for_tensor", lambda _tensor: True)
    monkeypatch.setattr(attention_dispatch, "flash_attn_varlen_func", fake_flash)
    q = torch.randn(2, 5, 4, 3, dtype=torch.float16)
    k = torch.randn(2, 5, 2, 3, dtype=torch.float16)
    valid = torch.tensor([[True, True, True, False, False], [True, True, True, True, False]])
    mask = valid[:, None, :, None] & valid[:, None, None, :]

    output = attention_dispatch.flash_varlen_with_bool_mask(q, k, k, mask=mask, max_seqlen=5)
    assert calls.values == ([0, 3, 7], [0, 3, 7], 5, 5)
    assert torch.count_nonzero(output[~valid]) == 0


@pytest.mark.parametrize("mask", [torch.ones(2, 5, 5, dtype=torch.bool), torch.ones(2, 1, 5, 5, dtype=torch.float32)])
def test_flash_varlen_shared_primitive_rejects_ambiguous_or_non_boolean_masks(monkeypatch, mask):
    monkeypatch.setattr(attention_dispatch, "flash_attn_available_for_tensor", lambda _tensor: True)
    with pytest.raises(ValueError, match="boolean|shaped"):
        attention_dispatch.flash_varlen_with_bool_mask(
            torch.randn(2, 5, 4, 3, dtype=torch.float16),
            torch.randn(2, 5, 2, 3, dtype=torch.float16),
            torch.randn(2, 5, 2, 3, dtype=torch.float16),
            mask=mask,
        )


def test_dispatch_flash_fails_closed_when_provider_is_missing(monkeypatch):
    monkeypatch.setattr(attention_dispatch, "flash_attn_func", None)
    monkeypatch.setattr(attention_dispatch, "flash_attn_varlen_func", None)
    q = torch.randn(1, 3, 2, 4, dtype=torch.float16)

    with pytest.raises(RuntimeError, match="provider is unavailable"):
        attention_dispatch.dispatch_attention(
            [q, q, q],
            attn_params=attention_dispatch.AttentionParams.create_attention_params("flash"),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA mask caching")
def test_packing_cache_tracks_edit_prefixes_offsets_and_in_place_changes():
    from networks._flash_packing import flash_packing

    keys = torch.zeros(2, 24, 2, 16, device="cuda")
    mask = torch.ones(2, 24, dtype=torch.bool, device="cuda")
    mask[:, 0] = False
    lengths = (4, 8, 12, 16, 24)
    plans = [flash_packing(keys[:, :end], mask[:, :end]) for end in lengths]
    for end, plan in zip(lengths, plans, strict=True):
        assert flash_packing(keys[:, :end], mask[:, :end]) is plan
        assert plan.cumulative.tolist() == [0, end - 1, 2 * (end - 1)]
    shifted = flash_packing(keys[:, :4], mask[:, 1:5])
    assert shifted.indices is None
    mask[:, 0] = True
    assert flash_packing(keys, mask).indices is None
    mask[0] = False
    with pytest.raises(ValueError, match="empty key sequences"):
        flash_packing(keys, mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA mask caching")
def test_inference_masks_repack_after_mutation_without_version_counters():
    from networks._flash_packing import flash_packing

    with torch.inference_mode():
        keys = torch.zeros(1, 4, 2, 16, device="cuda")
        mask = torch.ones(1, 4, dtype=torch.bool, device="cuda")
        assert flash_packing(keys, mask).indices is None
        mask[0, 1] = False
        assert flash_packing(keys, mask).indices.tolist() == [0, 2, 3]


@pytest.mark.parametrize("q_heads, v_heads", [(0, 2), (4, 1)])
def test_flash_rejects_mismatched_and_empty_heads_before_dispatch(q_heads, v_heads):
    q = torch.randn(2, 5, q_heads, 8)
    k = torch.randn(2, 5, 2, 8)
    v = torch.randn(2, 5, v_heads, 8)
    with pytest.raises(ValueError, match="GQA"):
        attention_dispatch.flash_varlen_with_bool_mask(q, k, v)


@pytest.mark.parametrize("masked_side", ["query", "key", "both"])
def test_anima_adapter_packing_preserves_independent_masks_and_gradients(masked_side):
    from networks._flash_packing import flash_packing

    for side, length in (("query", 3), ("key", 5)):
        values = torch.randn(2, length, 2, 8, requires_grad=True)
        valid = torch.ones(2, length, dtype=torch.bool)
        valid[0, 1] = False
        if side == "key":
            valid[1] = False  # Whole-caption dropout remains valid for the adapter.
        mask = valid if masked_side in {side, "both"} else None
        packing = flash_packing(values, mask, adapter=True)
        assert packing.maximum == length
        packed = packing.pack(values)
        expected = values[mask] if mask is not None else values.flatten(0, 1)
        torch.testing.assert_close(packed, expected)
        restored = packing.unpack(packed, 2, length)
        grad, = torch.autograd.grad(restored.sum(), values)
        keep = torch.ones_like(valid) if mask is None else valid
        torch.testing.assert_close(grad, keep[:, :, None, None].expand_as(grad).float())
