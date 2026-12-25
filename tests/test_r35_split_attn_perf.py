"""Regression checks for Anima's split_attention Flash SDPA boundary."""
import os
from collections import Counter

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

from library.anima import models, selective_checkpoint
from networks.attention_dispatch import AttentionParams


aten = torch.ops.aten
cuda_only = pytest.mark.skipif(os.getenv("ANIMA_RUN_SPLIT_ATTENTION_CUDA") != "1", reason="opt-in CUDA SDPA test")


def test_split_attention_policy_skips_layout_views(monkeypatch):
    events = []

    def contexts(policy):
        def record(ctx, op, *args, **kwargs):
            events.append((ctx.is_recompute, op))
            return policy(ctx, op, *args, **kwargs)

        return create_selective_checkpoint_contexts(record)

    monkeypatch.setattr(selective_checkpoint, "create_selective_checkpoint_contexts", contexts)
    block = models.Block(32, 32, 2)
    block.enable_gradient_checkpointing()
    block.self_attn.cache_sdpa = True
    x = torch.randn(1, 1, 9, 1, 32, requires_grad=True)
    block(x, torch.randn(1, 1, 32), torch.randn(1, 5, 32), AttentionParams("torch")).sum().backward()
    flash = aten._scaled_dot_product_flash_attention_for_cpu.default
    assert events == [(False, flash), (True, flash)]


class _FlashTrace(TorchDispatchMode):
    """Observe real kernels outside SAC without retaining activations."""

    def __init__(self, device):
        super().__init__()
        name = "_scaled_dot_product_flash_attention" + ("_for_cpu" if device == "cpu" else "")
        self.forward = getattr(aten, name).default
        self.backward = getattr(aten, name + "_backward").default
        self.outputs = []
        self.backward_inputs = []
        self.layouts = []
        self.copies = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func is self.forward:
            self.outputs.append((out[0].data_ptr(), out[1].data_ptr()))
        elif func is self.backward:
            # grad_out, Q, K, V, output, logsumexp have the same order on CPU and CUDA.
            self.backward_inputs.append(tuple(t.data_ptr() for t in args[1:6]))
            self.layouts.append(tuple((t.shape, t.stride(), t.dtype) for t in args[:6]))
        elif func in (aten.clone.default, aten.contiguous.default, aten._to_copy.default, aten.copy_.default):
            self.copies[func, args[0].shape, out.dtype] += 1
        elif func is aten.detach.default:
            assert out.data_ptr() == args[0].data_ptr()
        return out


def _check_flash(monkeypatch, device, dtype, length, heads, dim):
    torch.manual_seed(35)
    width = heads * dim
    attn = models.Attention(width, n_heads=heads, head_dim=dim).to(device=device, dtype=dtype)
    x = torch.randn(1, length, width, device=device, dtype=dtype, requires_grad=True)
    angles = torch.randn(length, 1, 1, dim, device=device)
    rope = (angles.cos().to(dtype), angles.sin().to(dtype))
    params = AttentionParams("torch", softmax_scale=0.125)
    qkv, projected = [], []
    compute = attn.compute_qkv

    def observe_qkv(*args, **kwargs):
        values = compute(*args, **kwargs)
        qkv.append(tuple(t.data_ptr() for t in values))
        return values

    monkeypatch.setattr(attn, "compute_qkv", observe_qkv)
    attn.output_proj.register_forward_pre_hook(lambda _, inputs: projected.append(inputs[0].data_ptr()))

    def run(cached):
        attn.cache_sdpa = cached
        options = {"context_fn": selective_checkpoint.split_attention_context} if cached else {}
        with _FlashTrace(device) as trace:
            with torch.autocast(device, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                y = checkpoint(attn, x, params, x, rope, use_reentrant=False, **options)
            targets = (x, attn.qkv_proj.weight, attn.output_proj.weight)
            grads = torch.autograd.grad(y.float().square().mean(), targets)
        return trace, (y, *grads)

    full, expected = run(False)
    qkv.clear()
    projected.clear()
    cached, actual = run(True)
    assert len(full.outputs) == 2 and len(cached.outputs) == 1
    output, lse = cached.outputs[0]
    assert len(qkv) == 2 and projected == [output, output]
    assert cached.backward_inputs == [(*qkv[1], output, lse)]
    assert cached.layouts == full.layouts
    assert all(stride[-1] == 1 for _, stride, _ in cached.layouts[0][:5])
    assert cached.copies == full.copies
    for ref, value in zip(expected, actual, strict=True):
        assert value.isfinite().all() and value.count_nonzero()
        assert torch.equal(value, ref)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cached_flash_backward_reuses_storage_and_matches_recompute(monkeypatch, dtype):
    _check_flash(monkeypatch, "cpu", dtype, 9, 2, 16)


def test_wrapped_sdpa_keeps_unmasked_padding_and_strided_values(monkeypatch):
    original = torch.nn.functional.scaled_dot_product_attention
    calls = []

    def log_sdpa(q, k, v, **kwargs):
        assert kwargs["attn_mask"] is None
        assert v.stride(-1) == 1 and not v.is_contiguous()
        calls.append((q.shape[-2], k.shape[-2]))
        return original(q, k, v, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", log_sdpa)
    model = models.Anima(
        max_img_h=4, max_img_w=4, max_frames=1, in_channels=4, out_channels=4,
        patch_spatial=2, patch_temporal=1, concat_padding_mask=False, model_channels=24,
        num_blocks=1, num_heads=2, crossattn_emb_channels=24, adaln_lora_dim=8, use_llm_adapter=False,
    ).requires_grad_(False)
    model.enable_selective_checkpointing("split_attention")
    x = torch.randn(2, 4, 1, 4, 4, requires_grad=True)
    with _FlashTrace("cpu") as trace:
        y = model(x, torch.rand(2), torch.randn(2, 7, 24), crossattn_seqlens=torch.tensor([2, 3]))
        y.square().mean().backward()
    assert calls == [(4, 4), (4, 7)] * 2
    assert len(trace.outputs) == 3 and len(trace.backward_inputs) == 2
    assert x.grad.isfinite().all() and x.grad.count_nonzero()


def test_cached_flash_when_torch_function_is_disabled(monkeypatch):
    with torch._C.DisableTorchFunction():
        _check_flash(monkeypatch, "cpu", torch.float32, 9, 2, 16)


@pytest.mark.hardware
@cuda_only
def test_cached_flash_backward_ga102(monkeypatch):
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        _check_flash(monkeypatch, "cuda", torch.bfloat16, 4200, 16, 128)
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.hardware
@cuda_only
def test_split_attention_rejects_flash_to_efficient_replay():
    attn = models.Attention(128, n_heads=2, head_dim=64).to("cuda", torch.bfloat16)
    attn.cache_sdpa = True
    x = torch.randn(1, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        y = checkpoint(
            attn, x, AttentionParams("torch"), x, use_reentrant=False,
            context_fn=selective_checkpoint.split_attention_context,
        )
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION), pytest.raises(RuntimeError, match="SDPA backend changed"):
        y.sum().backward()
    with pytest.raises(RuntimeError, match="requires a non-reentrant block checkpoint"):
        selective_checkpoint.self_sdpa_mode()
