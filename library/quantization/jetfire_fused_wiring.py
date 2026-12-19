"""Opt-in Jetfire producer/consumer binding after adapters and before compilation."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from library.runtime.convrot.checks import is_dora_module, raise_if_compiled

from ._jetfire_cuda_ops import ensure_jetfire_cuda_loaded, is_jetfire_cuda_loaded
from .jetfire_fused_nonlinear import (
    fused_gelu_quantize_block_int8_2d,
    fused_norm_mod_quantize_block_int8_2d,
    fused_situ_glu_quantize_block_int8_2d,
    fused_swiglu_quantize_block_int8_2d,
)
from .jetfire_triton import JetfireTritonLinear, _scale_dtype


@dataclass(frozen=True)
class JetfireFusedNonlinearSummary:
    enabled_modules: int
    fused_producers: int
    write_fp_producers: int
    scale_format: str


def _has_hooks(module):
    return bool(module._forward_hooks or module._forward_pre_hooks
                or module._backward_hooks or module._backward_pre_hooks)


def include_inner_adapters(loras_by_linear):
    """Follow already applied predecessors even if only the outer network was supplied."""
    from networks.lora_modules.base import BaseLoRAModule

    for base_id, registered in loras_by_linear.items():
        for adapter in tuple(registered):
            inner = getattr(getattr(adapter, "org_forward", None), "__self__", None)
            while isinstance(inner, BaseLoRAModule) and inner not in registered:
                if is_dora_module(inner):
                    raise ValueError("Jetfire is not supported with DoRA adapters.")
                refs = getattr(inner, "org_module_ref", ())
                if refs and id(refs[0]) != base_id:
                    raise ValueError("Stacked Jetfire adapters must share the same base Linear")
                registered.append(inner)
                inner = getattr(getattr(inner, "org_forward", None), "__self__", None)


def _resolve_adapters(module):
    """None rejects the chain. An empty tuple denotes a frozen base only."""
    if _has_hooks(module):
        return None
    standalone = type(module) is JetfireTritonLinear
    if standalone and module.weight is not None:
        return None
    if not standalone and (type(module) is not nn.Linear
                           or not callable(getattr(module, "_jetfire_prequant_base_forward", None))):
        return None
    if "forward" not in vars(module):
        return ()
    from networks.lora_modules.lora import LoRAModule

    base = getattr(module, "_jetfire_base_forward", None)
    forward = module.forward
    chain = []
    while forward is not base:
        if (standalone and getattr(forward, "__self__", None) is module
                and getattr(forward, "__func__", None) is JetfireTritonLinear.forward):
            return tuple(reversed(chain))
        adapter = getattr(forward, "__self__", None)
        if (type(adapter) is not LoRAModule or getattr(forward, "__func__", None) is not LoRAModule.forward
                or adapter in chain or _has_hooks(adapter) or getattr(adapter, "lora_A_moe", None) is not None
                or getattr(adapter, "org_module_ref", None) != [module] or "forward_with_base" in vars(adapter)):
            return None
        chain.append(adapter)
        forward = getattr(adapter, "org_forward", None)
    return tuple(reversed(chain)) if base is not None else None


def consumer_mode(module) -> tuple[bool, bool]:
    """Report whether the projection accepts a payload and whether it needs real FP values."""
    chain = _resolve_adapters(module)
    return chain is not None, chain is None or bool(chain)


def invoke_jetfire_prequantized(module, x_fp, x_codes, x_scales, x_scale_format):
    chain = module._jetfire_adapters if hasattr(module, "_jetfire_adapters") else _resolve_adapters(module)
    if chain is None:
        return module(x_fp)
    if hasattr(module, "_jetfire_bound_forward"):
        if module.__dict__.get("forward") is not module._jetfire_bound_forward or _has_hooks(module):
            raise RuntimeError("Projection changed after Jetfire binding. Reapply apply_jetfire_fused_nonlinear.")
    if chain and x_fp.ndim >= 3 and x_fp.shape[-2] >= 2048 and x_fp.shape[-2] % 8 == 0:
        if any(adapter._uses_fp32_compute() for adapter in chain):
            return module(x_fp)
    cuda_ext_active = x_fp.is_cuda and is_jetfire_cuda_loaded()
    rest_chain = chain
    fused_first = None
    if cuda_ext_active and chain:
        first = chain[0]
        can_prequant_lora = isinstance(module, JetfireTritonLinear) or hasattr(
            module, "_jetfire_prequant_fused_lora_forward"
        )
        if can_prequant_lora and type(first).__name__ == "LoRAModule" and first._can_fuse_epilogue_up(x_fp):
            fused_first = first._prepare_fused_epilogue_inputs(x_fp)

    if fused_first is not None:
        if isinstance(module, JetfireTritonLinear):
            result = module.forward_prequantized_lora(x_fp, x_codes, x_scales, x_scale_format, *fused_first)
        else:
            result = module._jetfire_prequant_fused_lora_forward(
                x_fp, x_codes, x_scales, x_scale_format, *fused_first
            )
        rest_chain = chain[1:]
    elif isinstance(module, JetfireTritonLinear):
        result = module.forward_prequantized(x_fp, x_codes, x_scales, x_scale_format)
    else:
        result = module._jetfire_prequant_base_forward(x_fp, x_codes, x_scales, x_scale_format)

    for adapter in rest_chain:
        if (result.is_cuda and result.ndim >= 2 and result.dtype == torch.bfloat16
                and type(adapter.lora_up) is nn.Linear and not adapter._uses_fp32_compute()
                and getattr(adapter.lora_up, "bias", None) is None
                and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == torch.bfloat16)):
            if adapter.lora_dim == 16:
                result = adapter._forward_with_base(x_fp, result, up_add=torch.ops.dragon_jetfire._lora_up_add.default)
                continue
            if cuda_ext_active and 1 <= adapter.lora_dim <= 64:
                result = adapter._forward_with_base(
                    x_fp, result, up_add=torch.ops.dragon_jetfire._lora_up_add_any.default,
                )
                continue
        result = adapter.forward_with_base(x_fp, result)
    return result


def project(module, value):
    if isinstance(value, tuple):
        return invoke_jetfire_prequantized(module, *value, module._jetfire_input_format)
    return module(value)


def _bind_group(owner, name, consumers, scale_format):
    modes = []
    for module in consumers:
        chain = _resolve_adapters(module)
        module._jetfire_adapters = chain
        module._jetfire_bound_forward = vars(module).get("forward")
        module._jetfire_input_format = scale_format
        modes.append((chain is not None, chain is None or bool(chain)))
    supported = any(mode[0] for mode in modes)
    write_fp = any(mode[1] for mode in modes)
    setattr(owner, f"_jetfire_{name}_ok", supported)
    setattr(owner, f"_jetfire_{name}_fp", write_fp)
    return supported, write_fp


def _producer_groups(module):
    match type(module).__module__, type(module).__name__:
        case "library.anima.models", "GPT2FeedForward":
            compatible = type(module.activation) is nn.GELU and not _has_hooks(module.activation)
            yield "layer2", (module.layer2,) if compatible else ()
        case "library.anima.models", "Block":
            yield "qkv", (module.self_attn.qkv_proj,)
            yield "cross", (module.cross_attn.q_proj,)
            yield "mlp", (module.mlp.layer1,)
        case "library.models.moss_image.math", "_Block":
            yield "qkv", tuple(module.proj[name] for name in ("q", "k", "v"))
            yield "mlp", (module.proj["ffn_up_gate"],)
            yield "down", (module.proj["ffn_down"],)
        case "library.models.krea2_raw.dit", "SwiGLU":
            yield "down", (module.down,)
        case "library.models.krea2_raw.dit", "SingleStreamBlock":
            qkv = (module.attn.wq, module.attn.wk, module.attn.wv, module.attn.gate)
            yield "qkv", () if _has_hooks(module.prenorm) else qkv
            yield "mlp", () if _has_hooks(module.postnorm) else (module.mlp.gate, module.mlp.up)


def apply_jetfire_fused_nonlinear(unet, *, scale_format="e8m0") -> JetfireFusedNonlinearSummary:
    """Resolve all chains once. No activation or swap-slot view survives a forward."""
    _scale_dtype(scale_format)
    raise_if_compiled(unet, context="Jetfire fused nonlinear")
    ensure_jetfire_cuda_loaded()
    enabled = producers = floating = 0
    for module in unet.modules():
        groups = tuple(_producer_groups(module))
        if not groups:
            continue
        modes = [_bind_group(module, name, consumers, scale_format) for name, consumers in groups]
        module._jetfire_fused_enabled = any(supported for supported, _ in modes)
        module._jetfire_scale_format = scale_format
        enabled += int(module._jetfire_fused_enabled)
        producers += sum(supported for supported, _ in modes)
        floating += sum(supported and write for supported, write in modes)
    return JetfireFusedNonlinearSummary(enabled, producers, floating, scale_format)


def anima_norm(block, x, norm, scale, shift, group):
    if getattr(block, f"_jetfire_{group}_ok") and not _has_hooks(norm):
        carrier, codes, scales = fused_norm_mod_quantize_block_int8_2d(
            x, norm.weight, norm.bias, scale, shift, eps=norm.eps, is_layernorm=True,
            scale_format=block._jetfire_scale_format, write_fp=getattr(block, f"_jetfire_{group}_fp"),
            rounding="affine", out_dtype=torch.promote_types(x.dtype, scale.dtype),
        )
        return (carrier if group == "mlp" else carrier.flatten(1, 3)), codes, scales
    result = norm(x) * (1 + scale) + shift
    return result if group == "mlp" else result.flatten(1, 3)


def anima_mlp(module, value):
    def activate(*inputs):
        hidden = project(module.layer1, inputs if len(inputs) == 3 else inputs[0])
        if not getattr(module, "_jetfire_layer2_ok", False):
            return module.activation(hidden)
        return fused_gelu_quantize_block_int8_2d(
            hidden, approximate=module.activation.approximate, scale_format=module._jetfire_scale_format,
            write_fp=module._jetfire_layer2_fp,
        )

    inputs = value if isinstance(value, tuple) else (value,)
    if module.training and module.layer1_checkpointing:
        result = checkpoint(activate, *inputs, use_reentrant=False)
    else:
        result = activate(*inputs)
    return project(module.layer2, result)


def moss_norm(block, x, norm, scale, shift, dtype, sample_ids, group):
    if getattr(block, f"_jetfire_{group}_ok") and not _has_hooks(norm):
        return fused_norm_mod_quantize_block_int8_2d(
            x, norm.weight, scale=scale, shift=shift, sample_ids=sample_ids, out_dtype=dtype, rounding="input",
            scale_format=block._jetfire_scale_format, write_fp=getattr(block, f"_jetfire_{group}_fp"),
        )
    if sample_ids is None:
        return (norm(x) * (1 + scale[:, None]) + shift[:, None]).to(dtype)
    return (norm(x) * (1 + scale[sample_ids]) + shift[sample_ids]).to(dtype)


def moss_ffn(block, x, scale, shift, dtype, sample_ids):
    from library.models.moss_image.math import _situ, fused_situ_glu, situ_fusion_enabled

    value = moss_norm(block, x, block.norm2, scale, shift, dtype, sample_ids, "mlp")
    combined = project(block.proj["ffn_up_gate"], value)
    del value
    if block._jetfire_down_ok:
        hidden = fused_situ_glu_quantize_block_int8_2d(
            combined, scale_format=block._jetfire_scale_format, write_fp=block._jetfire_down_fp,
        )
    elif combined.is_cuda and situ_fusion_enabled():
        hidden = fused_situ_glu(combined)
    else:
        hidden = _situ(*combined.chunk(2, -1))
    return project(block.proj["ffn_down"], hidden)


def krea_norm_args(block, norm, scale, shift, group):
    return (norm.scale.float() + 1.0, norm.eps, scale, shift, block._jetfire_scale_format,
            getattr(block, f"_jetfire_{group}_fp"))


def krea_norm_chunk(hidden, args, consumers, dtype):
    """Quantize inside the original slice so even nonaligned or batched chunks retain their tile grid."""
    weight, eps, scale, shift, scale_format, write = args
    payload = fused_norm_mod_quantize_block_int8_2d(
        hidden, weight, scale=scale, shift=shift, eps=eps, rounding="affine",
        scale_format=scale_format, write_fp=write, out_dtype=dtype,
    )
    return tuple(project(module, payload) for module in consumers)


def krea_mlp_chunk(module, hidden, norm_args, dtype):
    if norm_args is None:
        hidden = hidden.to(dtype)
        gate, up = module.gate(hidden), module.up(hidden)
    else:
        gate, up = krea_norm_chunk(hidden, norm_args, (module.gate, module.up), dtype)
    if not getattr(module, "_jetfire_down_ok", False):
        return module.down(F.silu(gate) * up)
    result = fused_swiglu_quantize_block_int8_2d(
        gate, up, scale_format=module._jetfire_scale_format, write_fp=module._jetfire_down_fp,
    )
    return project(module.down, result)
