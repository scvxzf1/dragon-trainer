"""MOSS FlashAttention dispatch, true-length isolation and CUDA gradient parity."""
import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention

from library.models.moss_image import math as moss_math
from library.models.moss_image.dit import MOSSImageTransformer
from library.models.moss_image.family import forward_for_loss
from networks import attention_dispatch


def _model(dim=32, heads=1):
    return MOSSImageTransformer(dim=dim, ffn_dim=dim * 2, num_heads=heads, num_layers=1,
                                text_dim=32, freq_dim=16)


def test_modes_and_flash_guards(monkeypatch):
    model = _model()
    blocks = [*model.layers, *model.text_embedder.blocks]
    assert model.attn_mode == 'torch' and all(b.attn_mode == 'torch' for b in blocks)
    monkeypatch.setattr(attention_dispatch, 'flash_attn_varlen_func', lambda *args: None)
    for mode in ('flash', 'sdpa', 'torch'):
        model.set_attn_mode(mode)
        expected = 'torch' if mode == 'sdpa' else mode
        assert model.attn_mode == expected and all(b.attn_mode == expected for b in blocks)
    with pytest.raises(ValueError, match='attention'):
        model.set_attn_mode('invalid')
    with pytest.raises(ValueError, match='head_dim'):
        _model(264).set_attn_mode('flash')
    model.set_attn_mode('flash')
    with pytest.raises(RuntimeError, match='CUDA'):
        model(torch.randn(1, 128, 2, 2), 1, torch.randn(1, 3, 32))
    x = torch.randn(1, 5, 32, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match='CUDA'):
        moss_math._attention_packed(x, x, x, x, 1, ((0, 2), (2, 5)), use_flash=True)
    with pytest.raises(ValueError, match='same device'):
        moss_math._attention(x, x, torch.empty_like(x, device='meta'), x, 1, use_flash=True)


def test_missing_varlen_fails_closed(monkeypatch):
    model = _model()
    monkeypatch.setattr(attention_dispatch, 'flash_attn_varlen_func', None)
    with pytest.raises(RuntimeError, match='flash_attn_varlen_func'):
        model.set_attn_mode('flash')
    assert model.attn_mode == 'torch'


def _dense(q, k, v, dropout, softmax_scale):
    assert dropout == 0 and softmax_scale is None
    assert q.dtype == k.dtype == v.dtype
    assert all(t.is_contiguous() for t in (q, k, v))
    return scaled_dot_product_attention(
        q.transpose(-3, -2), k.transpose(-3, -2), v.transpose(-3, -2)
    ).transpose(-3, -2)


def test_packed_single_call_and_isolation(monkeypatch):
    calls = []

    def varlen(q, k, v, cu_q, cu_k, max_q, max_k, dropout, softmax_scale):
        calls.append(1)
        assert all(t.shape == (11, 2, 16) for t in (q, k, v))
        assert cu_q is cu_k and cu_q.device == q.device and cu_q.dtype == torch.int32
        edges = cu_q.tolist()
        expected = ([0, 11], 11) if len(spans) == 1 else ([0, 4, 11], 7)
        assert (edges, max_q) == expected and max_k == max_q
        return torch.cat([_dense(q[s:e], k[s:e], v[s:e], dropout, softmax_scale)
                          for s, e in zip(edges, edges[1:])])

    monkeypatch.setattr(attention_dispatch, 'flash_attn_varlen_func', varlen)
    monkeypatch.setattr(moss_math, '_check_flash', lambda *args: None)
    qkv = torch.randn(1, 22, 96)[:, ::2]
    rope = torch.randn(1, 11, 16)
    spans = ((0, 4), (4, 11))

    def run(use_flash):
        return moss_math._attention_packed(*qkv.chunk(3, -1), rope, 2, spans, use_flash=use_flash)

    expected = run(False)
    actual = run(True)
    assert len(calls) == 1 and actual.shape == (1, 11, 32)
    torch.testing.assert_close(actual, expected)
    qkv[:, 4:] = torch.randn_like(qkv[:, 4:])
    torch.testing.assert_close(run(True)[:, :4], actual[:, :4], atol=0, rtol=0)
    assert len(calls) == 2

    # Exercise the same packed block entry used by unequal-length CUDA batches.
    calls.clear()
    model = _model(32, 2)
    model.set_attn_mode('flash')
    model.enable_gradient_checkpointing()
    block = model.layers[0]
    x = torch.randn(1, 11, 32, requires_grad=True)
    out = block(x, rope, torch.randn(2, 6, 32), spans=spans)
    assert len(calls) == 1
    dx, dw = torch.autograd.grad(out[:, :4].sum(), (x, block.proj['q'].weight))
    assert len(calls) == 2
    assert dx[:, :4].count_nonzero() and dw.count_nonzero()
    assert dx[:, 4:].count_nonzero() == 0

    spans = ((0, 11),)
    torch.testing.assert_close(run(True), run(False))
    for spans in ((), ((0, 0), (0, 11)), ((0, 4), (5, 11)), ((0, 4), (3, 11)), ((0, 10),)):
        with pytest.raises(ValueError, match='spans'):
            run(True)


def test_dense_flash_ignores_text_padding(monkeypatch):
    lengths = []

    def dense(q, k, v, dropout, softmax_scale):
        lengths.append(q.shape[1])
        return _dense(q, k, v, dropout, softmax_scale)

    monkeypatch.setattr(attention_dispatch, 'flash_attn_varlen_func', pytest.fail)
    monkeypatch.setattr(attention_dispatch, 'flash_attn_func', dense)
    monkeypatch.setattr(attention_dispatch, 'flash_attn_available_for_tensor', lambda q: True)
    monkeypatch.setattr(moss_math, '_check_flash', lambda *args: None)
    model = _model().bfloat16()
    model.enable_gradient_checkpointing()
    model.set_attn_mode('flash')
    z, text = torch.randn(1, 128, 2, 2), torch.randn(1, 4, 32)
    mask = torch.tensor([[True, False, True, False]])
    expected = forward_for_loss(model, z, (text, mask), torch.tensor([0.001]))
    assert lengths == [2, 2, 6]
    expected.sum().backward()
    assert lengths[3:] == [6, 2, 2]
    text[~mask] = float('nan')
    torch.testing.assert_close(model(z, 1, text, mask).sample, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for real FlashAttention-2')
def test_cuda_bf16_varlen_forward_backward_and_isolation():
    torch.manual_seed(43)
    model = _model(512, 4).to(device='cuda', dtype=torch.bfloat16)
    z = torch.randn(2, 128, 2, 3, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    text = torch.randn(2, 5, 32, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    mask = torch.tensor([[1, 0, 1, 0, 0], [0, 1, 1, 1, 1]], device='cuda', dtype=torch.bool)
    weights = (model.layers[0].proj['q'].weight, model.text_embedder.blocks[0].qkv.weight)
    upstream = torch.randn_like(z)

    def run(mode):
        model.set_attn_mode(mode)
        out = model(z, 125, text, mask).sample
        return out, torch.autograd.grad(out, (z, text, *weights), upstream)

    expected, ref_grads = run('torch')
    actual, grads = run('flash')
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.03)
    for grad, ref in zip(grads, ref_grads):
        rms = ref.float().square().mean().sqrt().item()
        assert rms > 0
        torch.testing.assert_close(grad, ref, atol=0.08 * rms, rtol=0.05)
    other_z, other_text = z.detach().clone(), text.detach().clone()
    other_z[1].normal_()
    other_text[1].normal_()
    other_text[~mask] = float('nan')
    changed = model(other_z, 125, other_text, mask).sample
    torch.testing.assert_close(changed[0], actual[0], atol=0, rtol=0)


def test_moss_meta_init_keeps_rope_bands_on_meta():
    with torch.device('meta'):
        model = _model(512, 4)
    non_meta = [name for name, tensor in model.state_dict().items() if tensor.device.type != 'meta']
    assert non_meta == []
