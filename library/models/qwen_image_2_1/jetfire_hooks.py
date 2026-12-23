"""Jetfire fused nonlinear and shared-input projection hooks for Qwen Image 2.1 blocks."""

from __future__ import annotations

from types import MethodType

import torch
from diffusers.models.transformers.transformer_qwenimage21 import (
    QwenImage21AttnProcessor,
    QwenImage21SwiGLUFeedForward,
    QwenImage21TransformerBlock,
    _select_modulation_rows,
)
from torch import nn

from library import ops
from library.quantization.jetfire_fused_nonlinear import fused_norm_mod_quantize_block_int8_2d
from library.quantization.jetfire_fused_wiring import _can_bind_block
from library.quantization.jetfire_runtime import _has_hooks

from .attention_backend import QwenImage21FlashAttnProcessor
from .eager_fusion import (
    _block_forward,
    _install_rope,
    _is_jetfire_module,
    _modulate as _eager_modulate,
    _modulation_dtype,
    _plain,
    _prepare_split_qkv,
    _swiglu_forward,
)
from .packed_qkv import PackedQwenImage21AttnProcessor


def _standard_ffn(mlp):
    return type(mlp) is QwenImage21SwiGLUFeedForward and getattr(mlp.forward, "__func__", None) in (
        QwenImage21SwiGLUFeedForward.forward, _swiglu_forward,
    )


def producer_groups(module, swap):
    """Preserve custom processors, module hooks and activation overrides."""
    if type(module) is QwenImage21SwiGLUFeedForward:
        yield "out", (module.out,) if _standard_ffn(module) and _plain(module.activation_fn, nn.SiLU) else ()
        return
    attn, mlp = module.attn, module.img_mlp
    processor = attn.processor
    split = type(processor) is QwenImage21AttnProcessor
    if type(processor) is QwenImage21FlashAttnProcessor:
        split = processor._prepare_qkv in (processor._api.prepare_qkv, _prepare_split_qkv)
    if type(processor) is PackedQwenImage21AttnProcessor:
        split = processor._prepare_qkv is _prepare_split_qkv
    standard = _can_bind_block(module, swap, _block_forward, _jetfire_block_forward)
    can_qkv = standard and split and "forward" not in vars(attn) and not _has_hooks(attn) and _plain(module.img_norm1, nn.LayerNorm)
    can_mlp = standard and _standard_ffn(mlp) and not _has_hooks(mlp) and _plain(module.img_norm2, nn.LayerNorm)
    yield "qkv", (attn.to_q, attn.to_k, attn.to_v) if can_qkv else ()
    yield "mlp", (mlp.gate_layer, mlp.proj) if can_mlp else ()


def _residual_gate(hidden_states, branch_out, gate, target_token_mask, sample_ids, eager_norm: bool):
    if eager_norm:
        return ops.fused_residual_gate(hidden_states, branch_out, gate, sample_ids, tanh_gate=True)
    return hidden_states + _select_modulation_rows(gate, target_token_mask).tanh() * branch_out


def _norm_mod_input(block, hidden_states, norm, scale, target_token_mask, sample_ids, group: str, eager_norm: bool):
    if (
        getattr(block, "_jetfire_fused_enabled", False)
        and getattr(block, f"_jetfire_{group}_ok", False)
        and not _has_hooks(block.attn if group == "qkv" else block.img_mlp)
        and _plain(norm, nn.LayerNorm)
    ):
        return fused_norm_mod_quantize_block_int8_2d(
            hidden_states,
            norm.weight,
            norm.bias,
            scale,
            None,
            sample_ids=sample_ids,
            eps=norm.eps,
            is_layernorm=True,
            scale_format=block._jetfire_scale_format,
            write_fp=getattr(block, f"_jetfire_{group}_fp"),
            rounding="affine",
            out_dtype=torch.promote_types(hidden_states.dtype, scale.dtype),
        )
    if eager_norm:
        return _eager_modulate(norm, hidden_states, scale, target_token_mask)
    return norm(hidden_states) * (1 + _select_modulation_rows(scale, target_token_mask))


def _jetfire_block_forward(
    self,
    hidden_states,
    modulation,
    rotary_emb=None,
    attention_mask=None,
    target_token_mask=None,
    layer_cache=None,
    kv_cache_mode=None,
    cache_write_slice=None,
    segments=None,
    key_valid=None,
):
    batch, length, width = hidden_states.shape
    standard_mod = (
        "_modulate" not in vars(self)
        and modulation.ndim == 2
        and modulation.shape[-1] == 4 * width
        and (
            (target_token_mask is None and modulation.shape[0] == batch)
            or (
                target_token_mask is not None
                and target_token_mask.shape == (length,)
                and modulation.shape[0] == batch + 1
            )
        )
    )
    if not standard_mod:
        return type(self).forward(
            self,
            hidden_states,
            modulation,
            rotary_emb,
            attention_mask,
            target_token_mask,
            layer_cache,
            kv_cache_mode,
            cache_write_slice,
            segments,
            key_valid,
        )
    scale1, gate1, scale2, gate2 = modulation.chunk(4, dim=-1)
    sample_ids = None
    if target_token_mask is not None:
        rows = torch.arange(batch, device=hidden_states.device, dtype=torch.int64)[:, None]
        sample_ids = torch.where(target_token_mask[None, :], rows, batch).reshape(-1)
    eager_norm = (
        not torch.compiler.is_compiling()
        and not getattr(self.attn, "_disable_eager_fusion", False)
        and ops.norm_fusion_enabled()
        and hidden_states.dtype == modulation.dtype
    )
    attn_in = _norm_mod_input(
        self, hidden_states, self.img_norm1, scale1, target_token_mask, sample_ids, "qkv", eager_norm,
    )
    attn_output = self.attn(
        hidden_states=attn_in,
        attention_mask=attention_mask,
        rotary_emb=rotary_emb,
        layer_cache=layer_cache,
        kv_cache_mode=kv_cache_mode,
        cache_write_slice=cache_write_slice,
        segments=segments,
        key_valid=key_valid,
    )
    use_mlp_fused = (
        getattr(self, "_jetfire_fused_enabled", False)
        and getattr(self, "_jetfire_mlp_ok", False)
        and _plain(self.img_norm2, nn.LayerNorm)
    )
    if (
        not use_mlp_fused
        and eager_norm
        and _plain(self.img_norm2, nn.LayerNorm)
        and attn_output.dtype == hidden_states.dtype
    ):
        hidden_states, mlp_in = ops.fused_residual_gate_norm_mod(
            hidden_states.contiguous(),
            attn_output.contiguous(),
            gate1.contiguous(),
            self.img_norm2.weight,
            scale2,
            eps=self.img_norm2.eps,
            is_rms=False,
            norm_bias=self.img_norm2.bias,
            out_dtype=_modulation_dtype(hidden_states, scale2),
            sample_ids=sample_ids,
            tanh_gate=True,
        )
    else:
        hidden_states = _residual_gate(hidden_states, attn_output, gate1, target_token_mask, sample_ids, eager_norm)
        mlp_in = _norm_mod_input(
            self, hidden_states, self.img_norm2, scale2, target_token_mask, sample_ids, "mlp", eager_norm,
        )
    mlp_output = self.img_mlp(mlp_in)
    hidden_states = _residual_gate(hidden_states, mlp_output, gate2, target_token_mask, sample_ids, eager_norm)
    return hidden_states.clip(-65504, 65504) if hidden_states.dtype == torch.float16 else hidden_states


def install_qwen_image_2_1_jetfire_hooks(model: nn.Module) -> None:
    """Replace only split projection calls, keeping Flash and swap dispatch intact."""
    adapter = getattr(model, "_qwen_image_2_1_block_swap_adapter", None)
    for block in model.modules():
        if type(block) is not QwenImage21TransformerBlock:
            continue
        attn, mlp = block.attn, block.img_mlp
        if any(_is_jetfire_module(layer) for layer in (attn.to_q, attn.to_k, attn.to_v)):
            _install_rope(attn)
        if _standard_ffn(mlp) and any(_is_jetfire_module(layer) for layer in (mlp.gate_layer, mlp.proj, mlp.out)):
            mlp.forward = MethodType(_swiglu_forward, mlp)
        if getattr(block, "_jetfire_fused_enabled", False):
            index = adapter.block_indices.get(id(block)) if adapter is not None else None
            bound = MethodType(_jetfire_block_forward, block)
            if index is None:
                block.forward = bound
            else:
                adapter.inner_forwards[index] = bound
