"""Instance-local eager fusion for Diffusers Z-Image transformers."""

from __future__ import annotations

import weakref
from types import MethodType

import torch
from diffusers.models import AttentionBackendName
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_z_image import (
    FeedForward,
    ZImageTransformerBlock,
    ZSingleStreamAttnProcessor,
)
from torch import nn
from torch.nn import functional as F

from library import ops


def _has_block_swap(model) -> bool:
    return model is not None and bool(
        getattr(model, "blocks_to_swap", 0)
        or getattr(model, "_z_image_block_swap_adapter", None) is not None
        or getattr(model, "offloader", None) is not None
    )


def _packed_projection(linears, model_ref=None):
    """Resolve adapters after apply_to, sharing only the live split weights.

    No cached module may pin a CUDA allocation across swap or preview offload.
    Reuse a packed allocation only while all projections still own its slices.
    """
    model = model_ref() if model_ref is not None else None
    if _has_block_swap(model):
        return None
    if any(
        type(layer) is not nn.Linear
        or layer.weight.requires_grad
        or layer.bias is not None
        or getattr(layer, "_jetfire_fused_enabled", False)
        or hasattr(layer, "_jetfire_base_forward")
        for layer in linears
    ):
        return None
    try:
        chains = tuple(ops.extract_lora_adapters(layer) for layer in linears)
    except (TypeError, RuntimeError):
        return None
    weights = tuple(layer.weight for layer in linears)
    first = weights[0]
    sizes = tuple(weight.size(0) for weight in weights)
    offset = first.storage_offset()
    for weight in weights:
        if (
            weight.untyped_storage() is not first.untyped_storage()
            or weight.storage_offset() != offset
            or not weight.is_contiguous()
        ):
            packed = ops.pack_frozen_linears(linears, freeze=False)
            if all(parameter.untyped_storage().nbytes() == parameter.nbytes for parameter in weights):
                for parameter, part in zip(weights, packed.weight.detach().split(sizes)):
                    parameter.data = part
            return packed
        offset += weight.numel()
    joined = first.as_strided((sum(sizes), first.size(1)), first.stride())
    return ops.FrozenPackedLinear(joined, None, sizes, chains)


def _feed_forward(self, x):
    packed = _packed_projection((self.w1, self.w3), self._z_model_ref) if self._z_pack else None
    if packed is None:
        if not self._z_act:
            return FeedForward.forward(self, x)
        hidden = ops.fused_swiglu(self.w1(x), self.w3(x))
    elif self._z_act:
        if any(packed._lora_chains):
            gate_up = torch.cat(packed(x), dim=-1)
        else:
            gate_up = F.linear(x, packed.weight)
        hidden = ops.fused_swiglu_packed(gate_up, gate_first=True)
    else:
        hidden = self._forward_silu_gating(*packed(x))
    return self.w2(hidden)


class _EagerProcessor(ZSingleStreamAttnProcessor):
    pack = False
    rope = False

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, freqs_cis=None):
        projections = (attn.to_q, attn.to_k, attn.to_v)
        packed = _packed_projection(projections, self._z_model_ref) if self.pack else None
        # Diffusers supplies None for equal lengths. Avoid varlen's per-row
        # CUDA length reads and K/V concatenations without changing global state.
        dense_flash = (
            self._attention_backend == AttentionBackendName.FLASH_VARLEN
            and attention_mask is None and self._parallel_config is None
        )
        if not dense_flash and packed is None and (not self.rope or freqs_cis is None):
            return super().__call__(attn, hidden_states, encoder_hidden_states, attention_mask, freqs_cis)
        outputs = (
            packed(hidden_states)
            if packed is not None
            else (layer(hidden_states) for layer in projections)
        )
        query, key, value = (output.unflatten(-1, (attn.heads, -1)) for output in outputs)
        if self.rope and freqs_cis is not None:
            query, key = ops.fused_qknorm_rope_cos_sin(
                query, key, freqs_cis.real, freqs_cis.imag,
                q_weight=getattr(attn.norm_q, "weight", None),
                k_weight=getattr(attn.norm_k, "weight", None),
                eps=getattr(attn.norm_q, "eps", 1e-5), interleaved=True, layout="bshd",
            )
        else:
            if attn.norm_q is not None:
                query = attn.norm_q(query)
            if attn.norm_k is not None:
                key = attn.norm_k(key)
            if freqs_cis is not None:
                with torch.amp.autocast("cuda", enabled=False):
                    query = apply_rotary_emb(query, freqs_cis, use_real=False)
                    key = apply_rotary_emb(key, freqs_cis, use_real=False)
        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask[:, None, None, :]
        attended = dispatch_attention_fn(
            query, key.to(query.dtype), value, attn_mask=attention_mask,
            dropout_p=0.0, is_causal=False,
            backend=AttentionBackendName.FLASH if dense_flash else self._attention_backend,
            parallel_config=self._parallel_config,
        )
        output = attn.to_out[0](attended.flatten(2, 3).to(query.dtype))
        return attn.to_out[1](output) if len(attn.to_out) > 1 else output


def _install_processor(attention):
    processor = attention.processor
    if type(processor) is ZSingleStreamAttnProcessor:
        fused = _EagerProcessor()
        fused._attention_backend = processor._attention_backend
        fused._parallel_config = processor._parallel_config
        attention.set_processor(fused)
    return attention.processor


def install_z_image_flash_processors(dit):
    for block in dit.modules():
        if isinstance(block, ZImageTransformerBlock):
            _install_processor(block.attention)


def _modulate(hidden, norm, scale):
    return ops.fused_rmsnorm_mod(hidden, norm.weight, scale, shift=None, eps=norm.eps, scale_offset=1.0)


def _residual(hidden, output, norm, gate):
    return ops.fused_residual_gate_rmsnorm(hidden, output, norm.weight, gate, eps=norm.eps, tanh_gate=True)


def _block_forward(
    self, x, attn_mask, freqs_cis, adaln_input=None, noise_mask=None, adaln_noisy=None, adaln_clean=None,
):
    if noise_mask is not None:
        return ZImageTransformerBlock.forward(
            self, x, attn_mask, freqs_cis, adaln_input, noise_mask, adaln_noisy, adaln_clean,
        )
    scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(adaln_input).chunk(4, dim=-1)
    attended = self.attention(
        _modulate(x, self.attention_norm1, scale_msa), attention_mask=attn_mask, freqs_cis=freqs_cis,
    )
    hidden = _residual(x, attended, self.attention_norm2, gate_msa)
    output = self.feed_forward(_modulate(hidden, self.ffn_norm1, scale_mlp))
    return _residual(hidden, output, self.ffn_norm2, gate_mlp)


def install_z_image_eager_fusion(dit, *, pack_linears: bool | None = None) -> int:
    """Install once per block, returning the number of newly patched blocks."""
    norm, act, rope = ops.norm_fusion_enabled(), ops.act_fusion_enabled(), ops.rope_fusion_enabled()
    pack = ops.pack_fusion_enabled() if pack_linears is None else pack_linears
    if pack_linears is None and _has_block_swap(dit):
        pack = False
    if not (norm or act or rope or pack):
        return 0
    swap = getattr(dit, "_z_image_block_swap_adapter", None)
    model_ref = weakref.ref(dit)
    installed = 0
    for block in dit.modules():
        if not isinstance(block, ZImageTransformerBlock):
            continue
        changed = False
        if norm and block.modulation:
            index = swap.block_indices.get(id(block)) if swap is not None else None
            forward = block.forward if index is None else swap.inner_forwards[index]
            if getattr(forward, "__func__", None) is ZImageTransformerBlock.forward:
                if index is None:
                    block.forward = MethodType(_block_forward, block)
                else:
                    swap.inner_forwards[index] = MethodType(_block_forward, block)
                changed = True
        ffn = block.feed_forward
        ffn._z_model_ref = model_ref
        if act or pack:
            if getattr(ffn.forward, "__func__", None) is FeedForward.forward:
                ffn.forward = MethodType(_feed_forward, ffn)
                changed = True
            ffn._z_act, ffn._z_pack = act, pack
        if rope or pack:
            previous = block.attention.processor
            processor = _install_processor(block.attention)
            if processor is not previous:
                changed = True
            if isinstance(processor, _EagerProcessor):
                processor.rope, processor.pack = rope, pack
                processor._z_model_ref = model_ref
        installed += int(changed)
    return installed
