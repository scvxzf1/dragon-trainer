"""Eager-only Anima fusion adapters for shared Triton operators."""

from __future__ import annotations

import torch

from library.ops import (
    fused_layernorm_mod,
    fused_qknorm_rope_cos_sin,
    fused_residual_gate,
    fused_residual_gate_norm_mod,
    fused_rmsnorm,
    norm_fusion_enabled,
    rope_fusion_enabled,
)


def _eager(module: torch.nn.Module, x: torch.Tensor) -> bool:
    return (
        not torch.compiler.is_compiling()
        and not getattr(module, "_jetfire_fused_enabled", False)
        and not isinstance(x, tuple)
    )


def _can_modulate(block, x, norm):
    return (
        _eager(block, x) and norm_fusion_enabled()
        and x.ndim == 5 and x.shape[1] == 1
        and type(norm) is torch.nn.LayerNorm and not norm.elementwise_affine
        and "forward" not in vars(norm)
        and not norm._forward_hooks and not norm._forward_pre_hooks
        and not norm._backward_hooks and not norm._backward_pre_hooks
    )


def layernorm_mod(block, x, norm, scale, shift, *, flatten: bool):
    if not _can_modulate(block, x, norm):
        return None
    batch, _, height, width, dim = x.shape
    values = x.reshape(batch, height * width, dim)
    result = fused_layernorm_mod(
        values, scale[:, 0, 0, 0], shift[:, 0, 0, 0], eps=norm.eps
    )
    return result if flatten else result.reshape_as(x)


def residual_gate_norm_mod(block, x, gate, branch, norm, scale, shift, *, group, bypass):
    previous = "qkv" if group == "cross" else "cross"
    if (
        bypass or not _can_modulate(block, x, norm)
        or getattr(block, f"_jetfire_{previous}_ok", False)
        or getattr(block, f"_jetfire_{group}_ok", False)
        or "_gated_residual_add" in vars(block)
        or branch.shape != x.shape or branch.dtype != x.dtype
    ):
        return block._gated_residual_add(x, gate, branch), None
    x_next, normalized = fused_residual_gate_norm_mod(
        x.contiguous(), branch.contiguous(), gate[:, 0, 0, 0].contiguous(),
        None, scale.contiguous(), shift.contiguous(), eps=norm.eps, is_rms=False,
    )
    return x_next, normalized.flatten(1, 3) if group == "cross" else normalized


def residual_gate(block, x, gate, branch):
    if (
        not _eager(block, x)
        or not norm_fusion_enabled()
        or x.ndim != 5
        or x.shape[1] != 1
        or block.fp32_residual
    ):
        return None
    return fused_residual_gate(x, branch, gate[:, 0, 0, 0])


def qknorm_rope(attention, q, k, rope_cos_sin):
    projection = attention.qkv_proj if attention.is_selfattn else attention.q_proj
    if (
        not torch.compiler.is_compiling()
        and not getattr(attention, "_jetfire_fused_enabled", False)
        and not hasattr(projection, "_jetfire_input_format")
        and not isinstance(q, tuple)
        and q.ndim == 4
        and k.ndim == 4
        and q.dtype == k.dtype
        and not attention.q_norm._forward_hooks
        and not attention.q_norm._forward_pre_hooks
        and not attention.q_norm._backward_hooks
        and not attention.q_norm._backward_pre_hooks
        and not attention.k_norm._forward_hooks
        and not attention.k_norm._forward_pre_hooks
        and not attention.k_norm._backward_hooks
        and not attention.k_norm._backward_pre_hooks
    ):
        if attention.is_selfattn and rope_cos_sin is not None and rope_fusion_enabled():
            return fused_qknorm_rope_cos_sin(
                q,
                k,
                *rope_cos_sin,
                attention.q_norm.weight,
                attention.k_norm.weight,
                eps=attention.q_norm.eps,
                layout=attention.qkv_format,
            )
        if not attention.is_selfattn and (
            norm_fusion_enabled() or rope_fusion_enabled()
        ):
            return (
                fused_rmsnorm(q, attention.q_norm.weight, attention.q_norm.eps),
                fused_rmsnorm(k, attention.k_norm.weight, attention.k_norm.eps),
            )
    return None
