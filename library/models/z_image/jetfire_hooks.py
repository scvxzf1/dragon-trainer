"""Jetfire fused nonlinear and shared-input projection hooks for Z-Image blocks."""

from __future__ import annotations

import weakref
from types import MethodType

import torch
from diffusers.models.normalization import RMSNorm
from diffusers.models.transformers.transformer_z_image import (
    FeedForward,
    ZImageTransformerBlock,
    ZSingleStreamAttnProcessor,
    select_per_token,
)

from library import ops
from library.quantization.jetfire_fused_nonlinear import fused_norm_mod_quantize_block_int8_2d
from library.quantization.jetfire_fused_wiring import _can_bind_block
from library.quantization.jetfire_runtime import _has_hooks

from .eager_fusion import _EagerProcessor, _block_forward, _feed_forward, _is_jetfire_module


def _plain_norm(norm):
    return type(norm) is RMSNorm and "forward" not in vars(norm) and not _has_hooks(norm)


def _standard_ffn(mlp):
    return type(mlp) is FeedForward and getattr(mlp.forward, "__func__", None) in (FeedForward.forward, _feed_forward)


def _balance_w2(layer):
    return (
        hasattr(layer, "_jetfire_base_forward")
        and layer.bias is None
        and not hasattr(layer, "_jetfire_bias_payload")
        and getattr(layer, "weight_bf16_for_backward", None) is None
        and (not getattr(layer, "_is_jetfire_triton_linear", False) or layer.weight is None)
    )


def producer_groups(module, swap):
    """Only send metadata-only carriers to entry points that understand them."""
    if type(module) is FeedForward:
        yield "w2", (module.w2,) if _standard_ffn(module) and _balance_w2(module.w2) else ()
        return
    attn, mlp = module.attention, module.feed_forward
    standard = _can_bind_block(module, swap, _block_forward, _jetfire_block_forward)
    split = type(attn.processor) in (ZSingleStreamAttnProcessor, _EagerProcessor)
    can_qkv = standard and split and "forward" not in vars(attn) and not _has_hooks(attn) and _plain_norm(module.attention_norm1)
    can_mlp = standard and _standard_ffn(mlp) and not _has_hooks(mlp) and _plain_norm(module.ffn_norm1)
    yield "qkv", (attn.to_q, attn.to_k, attn.to_v) if can_qkv else ()
    yield "mlp", (mlp.w1, mlp.w3) if can_mlp else ()


def _norm_inputs(block, x, norm, scale, group: str, *, eager_norm: bool, sample_ids=None):
    fused = getattr(block, "_jetfire_fused_enabled", False)
    consumer = block.attention if group == "qkv" else block.feed_forward
    if fused and getattr(block, f"_jetfire_{group}_ok", False) and _plain_norm(norm) and not _has_hooks(consumer):
        return fused_norm_mod_quantize_block_int8_2d(
            x,
            norm.weight,
            getattr(norm, "bias", None),
            scale,
            None,
            sample_ids=sample_ids,
            eps=norm.eps,
            is_layernorm=False,
            scale_format=block._jetfire_scale_format,
            write_fp=getattr(block, f"_jetfire_{group}_fp"),
            rounding="input",
            out_dtype=x.dtype,
        )
    if scale is None:
        return norm(x)
    if eager_norm and sample_ids is None and _plain_norm(norm):
        return ops.fused_rmsnorm_mod(x, norm.weight, scale, shift=None, eps=norm.eps, scale_offset=1.0)
    if sample_ids is None:
        return norm(x) * (1.0 + scale.unsqueeze(1))
    per_token = scale.index_select(0, sample_ids).view_as(x)
    return norm(x) * (1.0 + per_token)


def _residual(x, branch_out, norm, gate, *, eager_norm: bool):
    if eager_norm and _plain_norm(norm):
        return ops.fused_residual_gate_rmsnorm(
            x, branch_out, norm.weight, gate, eps=norm.eps, tanh_gate=True,
        )
    return x + gate.tanh().unsqueeze(1) * norm(branch_out)


def _jetfire_block_forward(
    self,
    x: torch.Tensor,
    attn_mask: torch.Tensor,
    freqs_cis: torch.Tensor,
    adaln_input: torch.Tensor | None = None,
    noise_mask: torch.Tensor | None = None,
    adaln_noisy: torch.Tensor | None = None,
    adaln_clean: torch.Tensor | None = None,
):
    eager_norm = not torch.compiler.is_compiling() and ops.norm_fusion_enabled()
    if self.modulation:
        if noise_mask is not None:
            batch = x.shape[0]
            mod_noisy = self.adaLN_modulation(adaln_noisy)
            mod_clean = self.adaLN_modulation(adaln_clean)
            scale_msa_n, gate_msa_n, scale_mlp_n, gate_mlp_n = mod_noisy.chunk(4, dim=1)
            scale_msa_c, gate_msa_c, scale_mlp_c, gate_mlp_c = mod_clean.chunk(4, dim=1)
            # Stack [noisy(0..B-1), clean(B..2B-1)] and index via sample_ids so
            # both fused norm-mod-quantize and standard paths avoid duplicate work.
            scale_msa = torch.cat((scale_msa_n, scale_msa_c), dim=0)
            scale_mlp = torch.cat((scale_mlp_n, scale_mlp_c), dim=0)
            rows = torch.arange(batch, device=x.device, dtype=torch.int64)[:, None]
            sample_ids = torch.where(noise_mask == 1, rows, rows + batch).reshape(-1)
            seq_len = x.shape[1]
            gate_msa = select_per_token(gate_msa_n.tanh(), gate_msa_c.tanh(), noise_mask, seq_len)
            gate_mlp = select_per_token(gate_mlp_n.tanh(), gate_mlp_c.tanh(), noise_mask, seq_len)
            attn_in = _norm_inputs(
                self, x, self.attention_norm1, scale_msa, "qkv",
                eager_norm=False, sample_ids=sample_ids,
            )
            attn_out = self.attention(attn_in, attention_mask=attn_mask, freqs_cis=freqs_cis)
            x = x + gate_msa * self.attention_norm2(attn_out)
            ffn_in = _norm_inputs(
                self, x, self.ffn_norm1, scale_mlp, "mlp",
                eager_norm=False, sample_ids=sample_ids,
            )
            return x + gate_mlp * self.ffn_norm2(self.feed_forward(ffn_in))

        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(adaln_input).chunk(4, dim=-1)
        attn_in = _norm_inputs(
            self, x, self.attention_norm1, scale_msa, "qkv", eager_norm=eager_norm,
        )
        attn_out = self.attention(attn_in, attention_mask=attn_mask, freqs_cis=freqs_cis)
        x = _residual(x, attn_out, self.attention_norm2, gate_msa, eager_norm=eager_norm)
        ffn_in = _norm_inputs(
            self, x, self.ffn_norm1, scale_mlp, "mlp", eager_norm=eager_norm,
        )
        return _residual(x, self.feed_forward(ffn_in), self.ffn_norm2, gate_mlp, eager_norm=eager_norm)

    attn_in = _norm_inputs(self, x, self.attention_norm1, None, "qkv", eager_norm=False)
    attn_out = self.attention(attn_in, attention_mask=attn_mask, freqs_cis=freqs_cis)
    x = x + self.attention_norm2(attn_out)
    ffn_in = _norm_inputs(self, x, self.ffn_norm1, None, "mlp", eager_norm=False)
    return x + self.ffn_norm2(self.feed_forward(ffn_in))


def install_z_image_jetfire_hooks(model) -> None:
    """Keep swap dispatch and attention settings, including pre-installed eager fusions."""
    swap = getattr(model, "_z_image_block_swap_adapter", None)
    model_ref = weakref.ref(model)
    for block in model.modules():
        if type(block) is not ZImageTransformerBlock:
            continue
        ffn, attn = block.feed_forward, block.attention
        if type(ffn) is FeedForward and _balance_w2(ffn.w2):
            ffn.w2._jetfire_rowwise = True
            # Keep adapters outside the balanced base GEMM, including custom
            # routers which must see the original activation magnitude.
            ffn.w2._jetfire_fused_lora_forward = None
        if _standard_ffn(ffn) and any(_is_jetfire_module(layer) for layer in (ffn.w1, ffn.w3, ffn.w2)):
            ffn._z_model_ref = model_ref
            ffn._z_act = ops.act_fusion_enabled()
            ffn._z_pack = False
            ffn.forward = MethodType(_feed_forward, ffn)
        if any(_is_jetfire_module(layer) for layer in (attn.to_q, attn.to_k, attn.to_v)):
            processor = attn.processor
            if type(processor) is ZSingleStreamAttnProcessor:
                wrapped = _EagerProcessor()
                wrapped._attention_backend = processor._attention_backend
                wrapped._parallel_config = processor._parallel_config
                attn.set_processor(wrapped)
            if type(attn.processor) is _EagerProcessor:
                attn.processor.rope = ops.rope_fusion_enabled()
                attn.processor.pack = False
                attn.processor._z_model_ref = model_ref
        if getattr(block, "_jetfire_fused_enabled", False):
            index = swap.block_indices.get(id(block)) if swap is not None else None
            bound = MethodType(_jetfire_block_forward, block)
            if index is None:
                block.forward = bound
            else:
                swap.inner_forwards[index] = bound
