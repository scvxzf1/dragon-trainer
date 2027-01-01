"""Opt-in eager kernels for Qwen 2.1's joint text/image sequence."""

from __future__ import annotations

from types import MethodType

import torch
from torch import nn

import library
from library.runtime.device_backend import is_rocm_backend

from .attention_backend import QwenImage21FlashAttnProcessor
from .fused_mlp import FrozenQwenImage21SwiGLU, fuse_qwen_image_2_1_mlp
from .packed_qkv import PackedQwenImage21AttnProcessor, _check_install_timing, prepare_projected_qkv


def _triton_ops():
    if is_rocm_backend():
        from importlib import import_module

        try:
            import_module("triton.language.extra.hip.libdevice")
        except (ImportError, OSError):
            return None
    try:
        from library import ops
    except ImportError as exc:
        if isinstance(exc, ModuleNotFoundError) and exc.name == "triton":
            return None
        if is_rocm_backend() and exc.name in {
            "triton.language.extra.cuda",
            "triton.language.extra.cuda.libdevice",
        }:
            return None
        raise
    return ops


def _plain(module, expected):
    return type(module) is expected and not (
        "forward" in vars(module) or module._forward_hooks or module._forward_pre_hooks
        or module._backward_hooks or module._backward_pre_hooks
    )


def try_fused_qk_rope(attn, query, key, value, rotary_emb):
    ops = _triton_ops()
    if ops is None:
        return None
    from diffusers.models.normalization import RMSNorm

    if not (
        ops.rope_fusion_enabled() and isinstance(rotary_emb, torch.Tensor)
        and rotary_emb.is_complex() and not rotary_emb.requires_grad
        and rotary_emb.shape == (query.size(1), query.size(-1) // 2)
        and query.dtype == key.dtype == value.dtype
        and all(_plain(norm, RMSNorm) and norm.weight is not None and norm.bias is None
                for norm in (attn.norm_q, attn.norm_k))
        and attn.norm_q.eps == attn.norm_k.eps
    ):
        return None
    return ops.fused_qknorm_rope_cos_sin(
        query, key, rotary_emb.real, rotary_emb.imag, attn.norm_q.weight, attn.norm_k.weight,
        eps=attn.norm_q.eps, interleaved=True, layout="bshd",
    )


def _is_jetfire_module(module) -> bool:
    return (
        getattr(module, "_jetfire_fused_enabled", False)
        or hasattr(module, "_jetfire_base_forward")
    )


def _project_inputs(projections, hidden_states):
    # Tuples are already quantized and require Jetfire's payload handling.
    # For dense HIP inputs leave dispatch to each projection: the shared
    # quantizer imports CUDA libdevice even when running on a wave64 device.
    if isinstance(hidden_states, tuple) or (
        not is_rocm_backend() and any(_is_jetfire_module(layer) for layer in projections)
    ):
        from library.quantization.jetfire_fused_wiring import project_shared_input

        return project_shared_input(projections, hidden_states)
    return tuple(layer(hidden_states) for layer in projections)


def _prepare_split_qkv(attn, hidden_states, rotary_emb, layer_cache, kv_cache_mode, cache_write_slice):
    projected = _project_inputs((attn.to_q, attn.to_k, attn.to_v), hidden_states)
    return prepare_projected_qkv(attn, projected, rotary_emb, layer_cache, kv_cache_mode, cache_write_slice)


def _install_rope(attn):
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21AttnProcessor

    processor = attn.processor
    if type(processor) is QwenImage21AttnProcessor:
        replacement = PackedQwenImage21AttnProcessor()
        replacement._prepare_qkv = _prepare_split_qkv
        replacement._attention_backend = processor._attention_backend
        replacement._parallel_config = processor._parallel_config
        attn.set_processor(replacement)
    elif type(processor) is QwenImage21FlashAttnProcessor and processor._prepare_qkv is processor._api.prepare_qkv:
        processor._prepare_qkv = _prepare_split_qkv


def _swiglu_forward(self, hidden_states):
    gate, up = _project_inputs((self.gate_layer, self.proj), hidden_states)
    ops = _triton_ops()
    if ops is None:
        return self.out(self.activation_fn(gate) * up)
    if getattr(self, "_jetfire_out_ok", False) and _plain(self.activation_fn, nn.SiLU):
        from library.quantization.jetfire_fused_nonlinear import fused_swiglu_quantize_block_int8_2d
        from library.quantization.jetfire_fused_wiring import project

        payload = fused_swiglu_quantize_block_int8_2d(
            gate, up, scale_format=self._jetfire_out_format, write_fp=self._jetfire_out_fp,
        )
        return project(self.out, payload)
    if (
        not torch.compiler.is_compiling()
        and not getattr(self, "_disable_eager_fusion", False)
        and ops.act_fusion_enabled()
        and _plain(self.activation_fn, nn.SiLU)
    ):
        return self.out(ops.fused_swiglu(gate, up))
    return self.out(self.activation_fn(gate) * up)


def _install_mlp(block, pack_linears):
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21SwiGLUFeedForward

    mlp = block.img_mlp
    if not _plain(mlp, QwenImage21SwiGLUFeedForward) or not _plain(mlp.activation_fn, nn.SiLU):
        return
    projections = mlp.gate_layer, mlp.proj, mlp.out
    # attn_mlp is the default target preset. A patched projection already
    # carries its LoRA forward and must remain split so eager fusion cannot
    # replace or bypass the adapter.
    if any("forward" in vars(layer) for layer in projections):
        return
    ops = _triton_ops()
    if pack_linears is None:
        pack_linears = ops is not None and ops.pack_fusion_enabled() and not any(
            getattr(layer, "weight", None) is None or layer.weight.requires_grad
            for layer in projections
        )
    if pack_linears and all(
        _plain(layer, nn.Linear) and layer.weight.dtype == torch.bfloat16 and not _is_jetfire_module(layer)
        for layer in projections
    ):
        block.img_mlp = fuse_qwen_image_2_1_mlp(mlp, freeze=True)
    elif ops is not None and ops.act_fusion_enabled():
        mlp.forward = MethodType(_swiglu_forward, mlp)


def _modulation_dtype(states, scale):
    dtype = torch.float32 if states.is_cuda and torch.is_autocast_enabled() else states.dtype
    return torch.promote_types(dtype, scale.dtype)


def _modulate(norm, states, scale, mask):
    """Treat each masked token as a sample for the per-sample LayerNorm kernel."""
    from diffusers.models.transformers.transformer_qwenimage21 import _select_modulation_rows

    scale = _select_modulation_rows(scale, mask)
    ops = _triton_ops()
    if ops is None or not _plain(norm, nn.LayerNorm):
        return norm(states) * (1 + scale)
    inputs = states if mask is None else states.flatten(0, 1)
    if mask is not None:
        scale = scale.flatten(0, 1)
    shift = None if states.is_cuda else scale.new_zeros(1, states.size(-1)).expand_as(scale)
    result = ops.fused_layernorm_mod(
        inputs, scale, shift, norm.weight, norm.bias,
        eps=norm.eps, out_dtype=_modulation_dtype(states, scale),
    )
    return result.view_as(states)


def _block_forward(
    self, hidden_states, modulation, rotary_emb=None, attention_mask=None, target_token_mask=None,
    layer_cache=None, kv_cache_mode=None, cache_write_slice=None, segments=None, key_valid=None,
):
    ops = _triton_ops()
    batch, length, width = hidden_states.shape
    if (
        torch.compiler.is_compiling() or ops is None or not ops.norm_fusion_enabled()
        or hidden_states.dtype != modulation.dtype or "_modulate" in vars(self)
        or modulation.shape != (batch + int(target_token_mask is not None), 4 * width)
        or (target_token_mask is not None and target_token_mask.shape != (length,))
    ):
        return type(self).forward(
            self, hidden_states, modulation, rotary_emb, attention_mask, target_token_mask,
            layer_cache, kv_cache_mode, cache_write_slice, segments, key_valid,
        )
    scale1, gate1, scale2, gate2 = modulation.chunk(4, dim=-1)
    sample_ids = None
    if target_token_mask is not None:
        rows = torch.arange(batch, device=hidden_states.device)[:, None]
        sample_ids = torch.where(target_token_mask[None, :], rows, batch).flatten()
    inputs = _modulate(self.img_norm1, hidden_states, scale1, target_token_mask)
    output = self.attn(
        hidden_states=inputs, attention_mask=attention_mask, rotary_emb=rotary_emb,
        layer_cache=layer_cache, kv_cache_mode=kv_cache_mode, cache_write_slice=cache_write_slice,
        segments=segments, key_valid=key_valid,
    )
    norm = self.img_norm2
    if _plain(norm, nn.LayerNorm) and output.dtype == hidden_states.dtype:
        hidden_states, inputs = ops.fused_residual_gate_norm_mod(
            hidden_states.contiguous(), output.contiguous(), gate1.contiguous(), norm.weight, scale2,
            eps=norm.eps, is_rms=False, norm_bias=norm.bias, out_dtype=_modulation_dtype(hidden_states, scale2),
            sample_ids=sample_ids, tanh_gate=True,
        )
    else:
        hidden_states = ops.fused_residual_gate(hidden_states, output, gate1, sample_ids, tanh_gate=True)
        inputs = _modulate(norm, hidden_states, scale2, target_token_mask)
    hidden_states = ops.fused_residual_gate(hidden_states, self.img_mlp(inputs), gate2, sample_ids, tanh_gate=True)
    return hidden_states.clip(-65504, 65504) if hidden_states.dtype == torch.float16 else hidden_states


def _swap_masters_captured(model) -> bool:
    offloader = getattr(model, "offloader", None)
    if offloader is None:
        return bool(getattr(model, "blocks_to_swap", 0))
    return (
        not hasattr(offloader, "_cpu_weight_masters")
        or offloader._cpu_weight_masters is not None
        or any(entry is not None for entry in getattr(offloader, "_block_module_maps", ()))
    )


def _pack_qkv_if_eligible(model, blocks, network):
    if network is None or getattr(model, "_mixed_nf4_family", None) or getattr(model, "_qtip_family", None):
        return
    if getattr(model, "_qwen_image_2_1_blocks_compiled", False) or _swap_masters_captured(model):
        return
    from networks.lora_modules.base import BaseLoRAModule
    from .packed_qkv import install_qwen_image_2_1_packed_qkv

    loras = getattr(network, "unet_loras", None)
    if not isinstance(loras, (list, tuple)):
        return
    by_projection = {
        id(lora.org_module_ref[0]): lora for lora in loras
        if isinstance(lora, BaseLoRAModule) and lora.org_module_ref[0] is not None
    }
    qkv_loras = []
    for block in blocks:
        projections = tuple(getattr(block.attn, name, None) for name in ("to_q", "to_k", "to_v"))
        group = tuple(by_projection.get(id(projection)) for projection in projections)
        if any(lora is None or not getattr(lora, "supports_packed_qkv", False) for lora in group):
            return
        if any(
            type(projection) is not nn.Linear or projection.bias is not None
            or projection.weight.dtype != torch.bfloat16 or projection.weight.requires_grad
            or getattr(projection, "_jetfire_fused_enabled", False)
            or hasattr(projection, "_jetfire_base_forward")
            for projection in projections
        ):
            return
        qkv_loras.extend(group)
    try:
        install_qwen_image_2_1_packed_qkv(model, qkv_loras, freeze=True)
    except (TypeError, RuntimeError, ValueError):
        return


def install_qwen_image_2_1_eager_fusion(model, *, pack_linears=None, network=None) -> int:
    """Install before swap captures weights. Explicit pack_linears=True opts into base freezing."""
    ops = _triton_ops()
    if getattr(model, "_qwen_image_2_1_blocks_compiled", False):
        return 0
    # Inference initializes the shared fusion config and passes no pack flag.
    # Reuse it on HIP without importing library.ops (and CUDA libdevice) here.
    config = ops if ops is not None else getattr(library, "ops", None)
    if config is not None and config.dit_triton_fusion_mode() == "off":
        return 0
    if pack_linears is None:
        pack_linears = config is not None and config.pack_fusion_enabled()
    if ops is None and not pack_linears:
        return 0
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21TransformerBlock

    blocks = _check_install_timing(model)
    if any(hasattr(block, "_qwen_segmented_forward") for block in blocks):
        return 0
    pack = bool(pack_linears) and not (
        getattr(model, "_mixed_nf4_family", None) or getattr(model, "_qtip_family", None)
    )
    if pack and any(
        _is_jetfire_module(owner)
        for block in blocks
        for owner in (block, block.attn, block.img_mlp, *block.attn.modules(), *block.img_mlp.modules())
    ):
        pack = False
    if pack and _swap_masters_captured(model):
        pack = False
    if ops is None and not pack:
        return 0
    if pack:
        _pack_qkv_if_eligible(model, blocks, network)
    adapter = getattr(model, "_qwen_image_2_1_block_swap_adapter", None)
    installed = 0
    for index, block in enumerate(blocks):
        if type(block) is not QwenImage21TransformerBlock:
            continue
        if ops is not None and ops.rope_fusion_enabled():
            _install_rope(block.attn)
        _install_mlp(block, pack)
        if ops is None:
            installed += int(isinstance(block.img_mlp, FrozenQwenImage21SwiGLU) or hasattr(block.attn, "packed_qkv"))
            continue
        forward = block.forward if adapter is None else adapter.inner_forwards[index]
        if ops.norm_fusion_enabled() and getattr(forward, "__func__", None) is QwenImage21TransformerBlock.forward:
            if adapter is None:
                block.forward = MethodType(_block_forward, block)
            else:
                adapter.inner_forwards[index] = MethodType(_block_forward, block)
        installed += 1
    return installed
