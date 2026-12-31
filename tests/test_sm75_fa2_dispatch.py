"""CPU-only checks for Anima's eager SM75 BSHD dispatch and autograd boundary."""
from unittest.mock import Mock, patch

import pytest
import torch
from torch.nn import functional as F

from library.anima import models, selective_checkpoint
from library.models.moss_image import sm75_fa2_bwd as bwd
from library.models.moss_image import sm75_fa2_fwd as fwd
from library.ops.sm75_fa2 import can_use_sm75_fa2_bshd, sm75_fa2_attention
from networks.attention_dispatch import AttentionParams, dispatch_attention


@pytest.fixture
def sm75(monkeypatch):
    # Keep CPU storage, strides, autograd and SDPA. Never load or launch a CUDA library.
    monkeypatch.setenv("DRAGON_SM75_FA2_FWD", "1")
    monkeypatch.setenv("DRAGON_SM75_FA2_BWD", "1")
    monkeypatch.setattr(torch.cuda, "get_device_capability", Mock(return_value=(7, 5)))
    for module in (fwd, bwd):
        monkeypatch.setattr(module, "_build_or_load_lib", Mock(return_value=object()))
    monkeypatch.setattr(fwd, "sm75_fa2_fwd", Mock(side_effect=AssertionError("unexpected FA2 forward")))
    monkeypatch.setattr(bwd, "sm75_fa2_bwd", Mock(side_effect=AssertionError("unexpected FA2 backward")))
    with patch.object(torch.Tensor, "is_cuda", True):
        yield torch.randn(1, 7, 2, 128, dtype=torch.float16)


def test_cpu_keeps_sdpa(monkeypatch):
    q = torch.randn(1, 7, 2, 128, dtype=torch.float16)
    monkeypatch.setattr(torch.cuda, "get_device_capability", Mock(side_effect=AssertionError))
    assert not can_use_sm75_fa2_bshd(q, q, q)
    params = AttentionParams("torch").for_attention_kind(is_selfattn=True)
    out = dispatch_attention(q, q, q, params)
    qh = q.transpose(1, 2)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(qh, qh, qh).transpose(1, 2).flatten(2))


def test_default_scale_and_strided_inputs_do_not_copy_during_probe(sm75):
    q, k, v = torch.empty(1, 7, 3, 2, 128, dtype=torch.float16).unbind(-3)
    assert all(not t.is_contiguous() for t in (q, k, v))
    with patch.object(torch.Tensor, "contiguous", side_effect=AssertionError):
        assert can_use_sm75_fa2_bshd(q, k, v, scale=128**-0.5)
        assert can_use_sm75_fa2_bshd(sm75, sm75, sm75)
        assert not can_use_sm75_fa2_bshd(q, k[:, :5], v[:, :5])
        torch.cuda.get_device_capability.return_value = (8, 6)
        assert not can_use_sm75_fa2_bshd(q, k, v)
    bwd._build_or_load_lib.assert_not_called()


@pytest.mark.parametrize("options", [
    {"qkv_format": "bhsd"}, {"causal": True}, {"dropout_p": 0.1},
    {"attn_mask": torch.ones(7, 7, dtype=torch.bool)}, {"bias": torch.zeros(7, 7)},
    {"scale": 0.1}, {"scale": torch.tensor(128**-0.5)},
])
def test_unsupported_options_reject_before_loading(sm75, options):
    assert not can_use_sm75_fa2_bshd(sm75, sm75, sm75, **options)
    fwd._build_or_load_lib.assert_not_called()


def _misaligned_like(tensor):
    return torch.randn(tensor.numel() + 1, dtype=tensor.dtype)[1:].view_as(tensor)


def test_invalid_tensor_metadata(sm75):
    q = sm75
    for invalid in (
        q.bfloat16(), q.flatten(2), q[..., :64], q[:, :0], q[:, :, :0],
        q.expand(32768, -1, -1, -1), q[:, :1].expand(-1, 2**31 - 64, -1, -1),
    ):
        assert not can_use_sm75_fa2_bshd(invalid, invalid, invalid)
    for invalid in (q.float(), q.to("meta"), _misaligned_like(q), torch._neg_view(q)):
        assert not can_use_sm75_fa2_bshd(q, invalid, q)
    fwd._build_or_load_lib.assert_not_called()


def test_forward_and_backward_switches(sm75, monkeypatch):
    q = sm75
    monkeypatch.setenv("DRAGON_SM75_FA2_FWD", "0")
    assert not can_use_sm75_fa2_bshd(q, q, q)
    monkeypatch.setenv("DRAGON_SM75_FA2_FWD", "1")
    monkeypatch.setenv("DRAGON_SM75_FA2_BWD", "0")
    v = q.detach().requires_grad_()
    assert not can_use_sm75_fa2_bshd(q, q, v)
    fwd._build_or_load_lib.assert_not_called()
    assert can_use_sm75_fa2_bshd(q, q, q)
    with torch.no_grad():
        assert can_use_sm75_fa2_bshd(q, q, v)
    bwd._build_or_load_lib.assert_not_called()


@pytest.mark.parametrize("mode", ["torch", "mem_efficient"])
def test_anima_self_dispatch_preserves_layout(sm75, mode):
    params = AttentionParams(mode).for_attention_kind(is_selfattn=True)
    qkv = list(torch.randn(1, 7, 3, 2, 128, dtype=torch.float16).unbind(-3))
    expected = qkv[2].flatten(2)
    fwd.sm75_fa2_fwd.side_effect = lambda q, k, v: (v.clone(), torch.zeros(1, 2, 7))
    actual = dispatch_attention(qkv, attn_params=params)
    assert not qkv
    fwd.sm75_fa2_fwd.assert_called_once()
    torch.testing.assert_close(actual, expected)


def test_anima_layer_uses_forward_only_in_no_grad_when_backward_disabled(sm75, monkeypatch):
    monkeypatch.setenv("DRAGON_SM75_FA2_BWD", "0")
    layer = models.Attention(16, n_heads=2, head_dim=128).half()
    x = torch.randn(1, 7, 16, dtype=torch.float16, requires_grad=True)
    params = AttentionParams("torch")
    with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
        layer(x, params, x).sum().backward()
        assert x.grad is not None
        sdpa.assert_called_once()
        fwd.sm75_fa2_fwd.assert_not_called()

        fwd.sm75_fa2_fwd.side_effect = lambda q, k, v: (v.clone(), torch.zeros(1, 2, 7))
        with torch.no_grad():
            actual = layer(x, params, x)
            v = layer.compute_qkv(x, x)[2]
            torch.testing.assert_close(actual, layer.output_proj(v.flatten(2)))
        sdpa.assert_called_once()
        fwd.sm75_fa2_fwd.assert_called_once()
        bwd._build_or_load_lib.assert_not_called()


@pytest.mark.parametrize("reason", ["mask", "dropout", "scale", "sm86"])
def test_ineligible_dispatch_preserves_sdpa_arguments(sm75, reason):
    mask = torch.ones(7, 7, dtype=torch.bool) if reason == "mask" else None
    dropout = 0.2 if reason == "dropout" else 0.0
    scale = 0.5 if reason == "scale" else None
    if reason == "sm86":
        torch.cuda.get_device_capability.return_value = (8, 6)
    params = AttentionParams("mem_efficient", attention_mask=mask, softmax_scale=scale)
    with patch.object(F, "scaled_dot_product_attention", side_effect=lambda q, *args, **kwargs: q) as sdpa:
        dispatch_attention([sm75] * 3, attn_params=params.for_attention_kind(is_selfattn=True), drop_rate=dropout)
    sdpa.assert_called_once()
    assert sdpa.call_args.args[0].shape == (1, 2, 7, 128)
    assert sdpa.call_args.kwargs == {"attn_mask": mask, "dropout_p": dropout, "scale": scale}
    fwd._build_or_load_lib.assert_not_called()


@pytest.mark.parametrize("mode", ["torch", "mem_efficient"])
def test_cross_attention_and_moss_stay_on_sdpa(sm75, mode, monkeypatch):
    q = sm75
    sdpa = Mock(side_effect=lambda query, *args, **kwargs: query)
    monkeypatch.setattr(F, "scaled_dot_product_attention", sdpa)
    shared = AttentionParams(mode)
    self_params = shared.for_attention_kind(is_selfattn=True)
    cross_params = self_params.for_attention_kind(is_selfattn=False)
    dispatch_attention([q, q, q], attn_params=cross_params)  # equal-length cross-attention
    dispatch_attention(q, q[:, :5], q[:, :5], self_params)
    dispatch_attention(q, q, q, shared if mode == "mem_efficient" else None)  # MOSS math.py
    assert sdpa.call_count == 3
    fwd._build_or_load_lib.assert_not_called()


@pytest.mark.parametrize("unavailable", [fwd, bwd])
def test_missing_library_falls_back_before_forward(sm75, unavailable):
    q = sm75.requires_grad_()
    unavailable._build_or_load_lib.return_value = None
    params = AttentionParams("torch").for_attention_kind(is_selfattn=True)
    dispatch_attention(q, q, q, params).sum().backward()
    assert q.grad is not None
    fwd.sm75_fa2_fwd.assert_not_called()


def test_backward_rechecks_switch_after_forward(sm75, monkeypatch):
    q = sm75.requires_grad_()
    params = AttentionParams("torch").for_attention_kind(is_selfattn=True)
    fwd.sm75_fa2_fwd.side_effect = lambda q, k, v: (v.clone(), torch.zeros(1, 2, 7))
    out = dispatch_attention(q, q, q, params)
    assert all(t.data_ptr() == q.data_ptr() for t in fwd.sm75_fa2_fwd.call_args.args)
    monkeypatch.setenv("DRAGON_SM75_FA2_BWD", "0")
    with pytest.raises(RuntimeError, match="DRAGON_SM75_FA2_BWD=1"):
        out.sum().backward()
    bwd.sm75_fa2_bwd.assert_not_called()


@pytest.mark.parametrize("grad_kind", ["strided", "offset", "negative"])
def test_autograd_packs_qkv_and_grad_out_and_masks_unused_gradient(sm75, grad_kind):
    fused = torch.randn(1, 7, 3, 2, 128, dtype=torch.float16, requires_grad=True)
    q, k, v = fused.unbind(-3)
    k = k.detach()
    lse = torch.randn(1, 2, 7, dtype=torch.float32)

    def forward(qc, kc, vc):
        assert all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (qc, kc, vc))
        return qc + 2 * kc + 3 * vc, lse

    def backward(dout, qc, kc, vc, out, saved_lse):
        assert saved_lse is lse
        assert dout.is_contiguous() and not dout.is_neg() and dout.data_ptr() % 16 == 0
        torch.testing.assert_close(dout, grad)
        torch.testing.assert_close(out, forward(qc, kc, vc)[0])
        return dout, 2 * dout, 3 * dout

    fwd.sm75_fa2_fwd.side_effect = forward
    bwd.sm75_fa2_bwd.side_effect = backward
    out = sm75_fa2_attention(q, k, v)
    inputs = []
    out.grad_fn.register_hook(lambda grad_inputs, _: inputs.extend(grad_inputs))
    if grad_kind == "strided":
        grad = torch.randn(1, 2, 7, 128, dtype=q.dtype).transpose(1, 2)
    elif grad_kind == "offset":
        grad = _misaligned_like(q)
    else:
        grad = torch._neg_view(sm75)
    out.backward(grad)
    bwd.sm75_fa2_bwd.assert_called_once()
    assert inputs[1] is None
    torch.testing.assert_close(fused.grad, torch.stack([grad, torch.zeros_like(grad), 3 * grad], dim=-3))


def test_split_attention_intercepts_real_cpu_sdpa_and_replay(sm75):
    q = sm75.requires_grad_()
    params = AttentionParams("torch").for_attention_kind(is_selfattn=True)
    forward, replay = selective_checkpoint.split_attention_context()
    with forward, models._SplitAttentionSDPA():
        assert not can_use_sm75_fa2_bshd(q, q, q)
        out = dispatch_attention([q, q, q], attn_params=params)
    with replay, models._SplitAttentionSDPA():
        reused = dispatch_attention([q, q, q], attn_params=params)
    torch.testing.assert_close(reused, out)
    fwd._build_or_load_lib.assert_not_called()
    assert can_use_sm75_fa2_bshd(q, q, q)
