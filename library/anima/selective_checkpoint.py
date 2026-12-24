"""Cache one fused SDPA result per non-reentrant Anima block checkpoint."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts


# Keep the dispatch mode local to the self-attention call. Cross-attention
# can have the same sequence length, and LoRA projections may use dropout.
_self_sdpa_mode = ContextVar("anima_self_sdpa_mode", default=None)

# The dropout argument follows Q/K/V on Flash, and bias + compute_lse
# on efficient/cuDNN. Skipping a stochastic kernel would shift replay RNG.
_DROPOUT_INDEX = {
    torch.ops.aten._scaled_dot_product_flash_attention.default: 3,
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default: 3,
    torch.ops.aten._scaled_dot_product_efficient_attention.default: 5,
    torch.ops.aten._scaled_dot_product_cudnn_attention.default: 5,
}


def self_sdpa_mode():
    mode = _self_sdpa_mode.get()
    if mode is None:
        raise RuntimeError("split_attention requires a non-reentrant block checkpoint")
    return mode


def split_attention_context():
    """Bind a fresh SAC pair to this invocation, including its later backward."""
    saved_op = None
    reused = False

    def policy(ctx, op, *args, **kwargs):
        nonlocal saved_op, reused
        index = _DROPOUT_INDEX.get(op)
        if index is None:
            return CheckpointPolicy.PREFER_RECOMPUTE
        dropout = args[index] if len(args) > index else kwargs.get("dropout_p", 0.0)
        if dropout:
            raise RuntimeError("split_attention requires SDPA dropout_p=0")
        if ctx.is_recompute:
            if op is not saved_op or reused:
                raise RuntimeError("split_attention SDPA backend changed during recomputation")
            reused = True
        elif saved_op is not None:
            raise RuntimeError("split_attention expected a single self-attention SDPA call")
        else:
            saved_op = op
        return CheckpointPolicy.MUST_SAVE

    @contextmanager
    def activate(mode, recompute):
        token = _self_sdpa_mode.set(mode)
        try:
            yield
            if saved_op is None or (recompute and not reused):
                raise RuntimeError(
                    "split_attention requires fused PyTorch SDPA (Flash, efficient or cuDNN); "
                    "no supported self-attention op was intercepted. Use selective_checkpoint=off."
                )
        finally:
            _self_sdpa_mode.reset(token)

    forward, replay = create_selective_checkpoint_contexts(policy)
    return activate(forward, False), activate(replay, True)
