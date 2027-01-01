"""Block-local fusion without changing class methods or global attention dispatch."""
from __future__ import annotations

import random
from collections.abc import Callable
from contextlib import nullcontext

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

from ._linear import Options
from ._producers import _consume, norm, situ


class _Retained(torch.autograd.Function):
    """A checkpoint owns this cache. Replay only recreates the QKV autograd edges."""

    @staticmethod
    def forward(ctx, q, k, v, mode, cache):
        from library.models.moss_image.retain_attention import _attn_fwd_with_lse
        if not cache:
            out, lse, extra, backend = _attn_fwd_with_lse(q, k, v, mode=mode)
            if out.dtype != q.dtype or lse.dtype != torch.float32:
                raise RuntimeError("MOSS retained attention output or logsumexp dtype mismatch")
            cache.append((out.detach(), lse, extra, backend))
        # Only the checkpoint replay closure owns the cache. Attributes on ctx
        # outlive backward if the caller still holds the previous step's loss.
        out, lse, ctx.extra, ctx.mode = cache[0]
        ctx.save_for_backward(q, k, v, out, lse)
        return out.view_as(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        from library.models.moss_image.retain_attention import _attn_bwd_with_lse
        grads = _attn_bwd_with_lse(grad, *ctx.saved_tensors, ctx.extra, ctx.mode)
        return *grads, None, None


def _attention(block, qkv, rope, tables, spans, cache):
    from library.models.moss_image import math as moss

    args = dict(use_flash=block.attn_mode == "flash", qk_norms=(block.q_norm, block.k_norm))
    if cache is not None:
        q, k, v = moss._attention_heads(*qkv, rope, block.heads, tables, **args)
        mode = {"flash": "flash", "mem_efficient": "efficient"}.get(block.attn_mode, "sdpa")
        return _Retained.apply(q, k, v, mode, cache).flatten(2)
    if spans is None:
        return moss._attention(*qkv, rope, block.heads, tables, attn_mode=block.attn_mode, **args)
    return moss._attention_packed(*qkv, rope, block.heads, spans, tables, attn_mode=block.attn_mode, **args)


def _run(block, opt, x, rope, modulation, spans, tables, ids, cache):
    from library.models.moss_image import math as moss
    from networks.lora_modules.base import batch_cast_lora_weights

    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
    dtype = moss._module_dtype(block.proj["q"])
    use_norm = moss.norm_fusion_enabled()
    if spans is not None and ids is None:
        ids = moss.build_span_sample_ids(spans, x.device)
    with batch_cast_lora_weights(block.proj.values(), dtype):
        with _consume(*norm(x, block.norm1, scale_a, shift_a, ids, dtype, opt)) as y:
            qkv = block._qkv(y, normalize=False)
        del y
        attn = _attention(block, qkv, rope, tables, spans, cache)
        x = moss._residual(x, block.proj["o"](attn), gate_a, use_norm, spans, ids)
        del qkv, attn
        with _consume(*norm(x, block.norm2, scale_f, shift_f, ids, dtype, opt)) as y:
            combined = block.proj["ffn_up_gate"](y)
        del y
        with _consume(*situ(combined, opt)) as y:
            del combined
            out = block.proj["ffn_down"](y)
        return moss._residual(x, out, gate_f, use_norm, spans, ids)


class _ReplayPythonRng:
    """Checkpoint can re-enter the same replay context after retain_graph=True."""

    def __init__(self):
        self.state = random.getstate()  # LoRA module dropout uses Python's RNG.

    def __enter__(self):
        self.current = random.getstate()
        random.setstate(self.state)

    def __exit__(self, *exc):
        random.setstate(self.current)


def make_forward(block: nn.Module, opt: Options) -> Callable:
    original = block.forward

    def forward(x: Tensor, rope, modulation: Tensor, spans=None, *, tables=None, sample_ids=None) -> Tensor:
        if not x.is_cuda or isinstance(rope, tuple):
            return original(x, rope, modulation, spans, tables=tables, sample_ids=sample_ids)
        grad = block.gradient_checkpointing and torch.is_grad_enabled()
        retain = grad and spans is None and getattr(block, "retain_attention", False)
        cache = [] if retain and x.dtype in (torch.float16, torch.bfloat16) else None

        def run(hidden, positions, mod, rope_tables, ids):
            return _run(block, opt, hidden, positions, mod, spans, rope_tables, ids, cache)

        args = (x, rope, modulation, tables, sample_ids)
        if not grad:
            return run(*args)
        return checkpoint(run, *args, use_reentrant=False,
                          context_fn=lambda: (nullcontext(), _ReplayPythonRng()))

    return forward
