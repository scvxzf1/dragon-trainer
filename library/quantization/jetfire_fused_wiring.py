"""Opt-in Jetfire producer/consumer binding after adapters and before compilation."""
from __future__ import annotations

import inspect
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from library.runtime.convrot.checks import is_dora_module

from ._jetfire_cuda_ops import (
    _dispatch_profile,
    ensure_jetfire_cuda_loaded,
    is_jetfire_cuda_loaded,
)
from .jetfire_adaptive_policy import GemmRequest, decide_dispatch
from .jetfire_block_int8 import _K128, _matrix_shape
from .jetfire_fused_nonlinear import (
    fused_gelu_quantize_block_int8_2d,
    fused_norm_mod_quantize_block_int8_2d,
    fused_situ_glu_quantize_block_int8_2d,
    fused_swiglu_quantize_block_int8_2d,
)
from .jetfire_runtime import _check_jetfire_uncompiled, _has_hooks
from .jetfire_triton import (
    _INT8_BACKWARD,
    _SWAP_BIAS,
    _SWAP_CODES,
    JetfireTritonLinear,
    _autocast_linear_input,
    _codes_aligned16,
    _linear_quantize,
    _scale_dtype,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JetfireFusedNonlinearSummary:
    enabled_modules: int
    fused_producers: int
    write_fp_producers: int
    scale_format: str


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


def bind_jetfire_consumers(unet, *, scale_format: str = "e8m0") -> int:
    """Cache adapter chains on all Jetfire-patched projections for shared-input dispatch."""
    _scale_dtype(scale_format)
    if scale_format == _K128:
        raise ValueError("Use an explicit FFN down allowlist for Jetfire K128")
    bound = 0
    for module in unet.modules():
        standalone = type(module) is JetfireTritonLinear
        if not standalone and not callable(getattr(module, "_jetfire_prequant_base_forward", None)):
            continue
        # _make_base_forward captures the same mode in all four Linear
        # closures. Resolve it once at binding, outside forward and tracing.
        if not standalone:
            base = getattr(module, "_jetfire_base_forward", None)
            if inspect.isfunction(base) and "mode" in base.__code__.co_freevars:
                module._jetfire_mode = inspect.getclosurevars(base).nonlocals["mode"]
        chain = _resolve_adapters(module)
        module._jetfire_adapters = chain
        module._jetfire_bound_forward = vars(module).get("forward")
        module._jetfire_input_format = getattr(module, "_jetfire_scale_format", None) or getattr(
            module, "scale_format", scale_format,
        )
        if chain is not None:
            bound += 1
    return bound


def consumer_mode(module) -> tuple[bool, bool]:
    """Report whether the projection accepts a payload and whether it needs real FP values."""
    chain = _resolve_adapters(module)
    return chain is not None, chain is None or bool(chain)


def _bound_chain(module):
    if hasattr(module, "_jetfire_adapters"):
        if module._jetfire_adapters is None:
            return None
        if hasattr(module, "_jetfire_bound_forward") and (
            module.__dict__.get("forward") is not module._jetfire_bound_forward or _has_hooks(module)
        ):
            raise RuntimeError("Projection changed after Jetfire binding. Reapply apply_jetfire_fused_nonlinear.")
        return module._jetfire_adapters
    return _resolve_adapters(module)


def _consumer_scale_format(module) -> str:
    return (
        getattr(module, "_jetfire_input_format", None)
        or getattr(module, "_jetfire_scale_format", None)
        or getattr(module, "scale_format", "e8m0")
    )


def _use_chunked_fp32_adapter(chain, x_fp: torch.Tensor) -> bool:
    return bool(
        chain
        and x_fp.ndim >= 3
        and x_fp.shape[-2] >= 2048
        and x_fp.shape[-2] % 8 == 0
        and any(adapter._uses_fp32_compute() for adapter in chain)
    )


def invoke_jetfire_prequantized(module, x_fp, x_codes, x_scales, x_scale_format):
    return _project_prequantized(module, x_fp, x_codes, x_scales, x_scale_format, defer_down=False)


def _sm75_fused_lora_max_k() -> int:
    # W17 U3 32 KiB pipeline beats W15 base + LoRA through K=8192 (MOSS down 1.053x).
    value = os.getenv("JETFIRE_SM75_FUSED_LORA_MAX_K", "8192")
    try:
        limit = int(value)
    except ValueError:
        limit = None
    if limit is None or limit <= 0:
        raise ValueError(
            f"JETFIRE_SM75_FUSED_LORA_MAX_K must be a positive integer, got {value!r}. "
            "Use JETFIRE_SM75_FUSED_LORA=0 to disable fusion."
        )
    return limit


def _allows_fused_lora(module, x_fp, x_codes, x_scale_format, first) -> bool:
    """Both callers have checked native availability on x_fp.device."""
    # Inspect the resident payload only. Calling the pack provider here could copy
    # swapped weights or capture a view across the checkpoint boundary.
    if isinstance(module, JetfireTritonLinear):
        codes, bias, weight_format = module.codes, module.bias, module.scale_format
    else:
        codes_payload = getattr(module, _SWAP_CODES, None)
        bias_payload = getattr(module, _SWAP_BIAS, None)
        codes = codes_payload.weight if codes_payload is not None else getattr(module, "_jetfire_codes", None)
        bias = bias_payload.weight if bias_payload is not None else module.bias
        weight_format = getattr(module, "_jetfire_scale_format", "e8m0")
    if codes is None or (x_codes is not None and codes.device != x_codes.device):
        return False
    if x_fp.dtype == torch.float16:
        # U3 accepts either activation scale, but only E8M0 weights. SM75
        # accumulates each K32 dot separately using the four replicated
        # E8M0 scale bytes stored for each K128 group.
        if torch.compiler.is_compiling() or os.getenv("JETFIRE_SM75_FUSED_LORA", "1") != "1":
            return False
        if x_fp.shape[-1] > _sm75_fused_lora_max_k():
            return False
        if weight_format not in ("e8m0", _K128) or (bias is not None and bias.dtype != torch.float16):
            return False
        if _K128 in (x_scale_format, weight_format) and x_fp.shape[-1] % 128:
            return False
        if codes.device != x_fp.device or codes.dtype != torch.int8 or not codes.is_contiguous():
            return False
        if first.lora_up.weight.device != x_fp.device or first.lora_down.weight.device != x_fp.device:
            return False
        if x_codes is not None and (x_codes.dtype != torch.int8 or not x_codes.is_contiguous()):
            return False
    if x_codes is None:
        # Direct FP16 quantization allocates fresh codes. Only the resident
        # weight has a packed pointer here, regardless of the FP input offset.
        if x_fp.dtype != torch.float16 or x_scale_format is not None:
            return False
        x_scale_format = weight_format
    profile, _ = _dispatch_profile(x_fp.device, native_loaded=True)
    if x_fp.dtype == torch.float16 and profile.cap != (7, 5):
        return False
    if torch.compiler.is_compiling():
        # Neither data_ptr nor storage_offset is traceable in a full graph.
        # jf_gemm_internal realigns offset views before the epilogue.
        aligned = (profile.cap >= (8, 0) and x_codes.dtype == codes.dtype == torch.int8
                   and x_codes.is_contiguous() and codes.is_contiguous())
    else:
        aligned = _codes_aligned16(x_codes if x_codes is not None else codes, codes)
    rows, inner = _matrix_shape(x_fp.shape)
    request = GemmRequest.from_matmul(
        rows, module.out_features, inner, dtype=x_fp.dtype, bias_dtype=bias.dtype if bias is not None else None,
        left_scale=x_scale_format, right_scale=weight_format, k128_format=_K128,
        mode=getattr(module, "_jetfire_mode", getattr(module, "mode", _INT8_BACKWARD)), transpose_right=True,
        ptr_aligned16=aligned, lora_rank=first.lora_dim,
    )
    decision = decide_dispatch(profile, request)
    return decision.allow_fused_lora


def _project_prequantized(module, x_fp, x_codes, x_scales, x_scale_format, *, defer_down, fanout=None):
    chain = _bound_chain(module)
    if chain is None:
        return module(x_fp)
    if _use_chunked_fp32_adapter(chain, x_fp):
        return module(x_fp)
    cuda_ext_active = x_fp.is_cuda and is_jetfire_cuda_loaded(device=x_fp.device)
    rest_chain = chain
    fused_first = None
    if cuda_ext_active and chain:
        first = chain[0]
        can_prequant_lora = isinstance(module, JetfireTritonLinear) or hasattr(
            module, "_jetfire_prequant_fused_lora_forward"
        )
        if (can_prequant_lora and not getattr(module, "_jetfire_rowwise", False)
                and first._can_fuse_epilogue_up(x_fp)
                and _allows_fused_lora(module, x_fp, x_codes, x_scale_format, first)):
            fused_first = first._prepare_fused_epilogue_inputs(x_fp)

    if fused_first is not None:
        # The down projection already used the first view. The fused epilogue
        # returns base dX directly and dH through that earlier down projection.
        if fanout is not None:
            x_fp = next(fanout)
        # Only a single native LoRA epilogue can cross the checkpoint boundary.
        # Failed preparation must fall through here without drawing dropout twice.
        if defer_down and len(chain) == 1 and type(module) is nn.Linear:
            return x_fp, x_codes, x_scales, x_scale_format, *fused_first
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

    # Only the SM75 cubin exports the FP16 up-add. Check the projection's
    # actual device once, including when the first adapter missed the GEMM.
    fp16_up_add = (
        bool(rest_chain) and cuda_ext_active and result.dtype == torch.float16
        and result.device.type == "cuda" and result.device == x_fp.device
        and _dispatch_profile(result.device, native_loaded=True)[0].cap == (7, 5)
    )
    for adapter in rest_chain:
        if fanout is not None:
            x_fp = next(fanout)
        if (result.ndim >= 2 and (fp16_up_add or (result.is_cuda and result.dtype == torch.bfloat16))
                and type(adapter.lora_up) is nn.Linear and not adapter._uses_fp32_compute()
                and getattr(adapter.lora_up, "bias", None) is None
                and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == result.dtype)):
            if cuda_ext_active and 1 <= adapter.lora_dim <= 64:
                result = adapter._forward_with_base(
                    x_fp, result, up_add=torch.ops.dragon_jetfire._lora_up_add_any.default,
                )
                continue
            if result.dtype == torch.bfloat16 and adapter.lora_dim == 16:
                result = adapter._forward_with_base(x_fp, result, up_add=torch.ops.dragon_jetfire._lora_up_add.default)
                continue
        result = adapter.forward_with_base(x_fp, result)
    return result


def project(module, value):
    if isinstance(value, tuple):
        # A replaced layer cannot consume a metadata-only carrier as a dense input.
        if not hasattr(module, "_jetfire_adapters"):
            raise RuntimeError("Projection changed after Jetfire binding. Reapply apply_jetfire_fused_nonlinear.")
        return invoke_jetfire_prequantized(module, *value, _consumer_scale_format(module))
    return module(value)


def _project_qkv_fanout(modules, x_fp, codes, scales, scale_format=None, chains=None):
    """Split only fully bound QKV groups whose individual input edges are known."""
    if (len(modules) != 3 or not torch.is_grad_enabled() or torch.compiler.is_compiling()
            or x_fp.dtype not in (torch.float16, torch.bfloat16)
            or os.getenv("DRAGON_FUSED_GRAD_ADD", "1") != "1"):
        return None
    if chains is None:
        # Preserve project()'s binding checks and ordinary-module fallbacks for
        # mixed groups, including a metadata-only carrier after replacement.
        chains = tuple(getattr(module, "_jetfire_adapters", None) for module in modules)
        if any(chain is None or _use_chunked_fp32_adapter(chain, x_fp) for chain in chains):
            return None
    n_edges = len(modules) + sum(len(chain) for chain in chains)
    if n_edges > 6:
        return None

    from library.ops.fused_grad_add import _SharedInputFanoutFn

    # Eager autograd visits these independent edges in reverse construction
    # order: V, K, Q. Within a projection the base is built first unless the
    # LoRA down feeds a fused epilogue. Allocate a slot at each actual use.
    fanout = reversed(_SharedInputFanoutFn.apply(x_fp, n_edges))
    return tuple(
        _project_prequantized(
            module, next(fanout), codes, scales, scale_format or _consumer_scale_format(module),
            defer_down=False, fanout=fanout,
        )
        for module in modules
    )


def project_shared_input(modules: Sequence[nn.Module], x: torch.Tensor | tuple) -> tuple[torch.Tensor, ...]:
    """Quantize a shared activation once across multiple Jetfire projections.

    Accepts either a prequantized 3-tuple ``(x_fp, x_codes, x_scales)`` or a
    normal Tensor. When at least two consumers are Jetfire-eligible with a
    matching scale format, ``x`` is quantized once and reused across every
    eligible consumer while preserving autograd gradients through ``x``.
    Set ``DRAGON_FUSED_GRAD_ADD=0`` to use eager QKV gradient accumulation.
    """
    if isinstance(x, tuple):
        if x[0].requires_grad:
            outputs = _project_qkv_fanout(modules, *x)
            if outputs is not None:
                return outputs
        return tuple(project(module, x) for module in modules)
    chains = tuple(_bound_chain(module) for module in modules)
    eligible = [
        index
        for index, (module, chain) in enumerate(zip(modules, chains))
        if chain is not None and not _use_chunked_fp32_adapter(chain, x)
    ]
    if len(eligible) < 2:
        return tuple(module(x) for module in modules)
    formats = {_consumer_scale_format(modules[index]) for index in eligible}
    if len(formats) != 1:
        return tuple(module(x) for module in modules)
    scale_format = next(iter(formats))
    x_q = _autocast_linear_input(x)
    if torch.compiler.is_compiling():
        codes, scales = torch.ops.dragon_jetfire.quantize_shared.default(x_q.detach(), scale_format)
    else:
        packed = _linear_quantize(x_q, scale_format=scale_format)
        codes, scales = packed.codes, packed.scales
        if x_q.requires_grad and len(eligible) == len(modules):
            outputs = _project_qkv_fanout(modules, x_q, codes, scales, scale_format, chains)
            if outputs is not None:
                return outputs
    return tuple(
        invoke_jetfire_prequantized(module, x_q, codes, scales, scale_format)
        if index in eligible
        else module(x)
        for index, module in enumerate(modules)
    )


def _bind_group(owner, name, consumers, scale_format):
    modes = []
    # Norm and shared-input groups retain the requested activation format. Only
    # a single FFN down consumer may request a rectangular activation tile.
    k128 = any(_consumer_scale_format(module) == _K128 for module in consumers)
    if k128 and (len(consumers) != 1 or name not in {"down", "layer2", "w2", "out"}):
        raise ValueError("Jetfire K128 requires a single FFN down consumer")
    producer_format = _K128 if k128 else scale_format
    setattr(owner, f"_jetfire_{name}_format", producer_format)
    for module in consumers:
        chain = _resolve_adapters(module)
        module._jetfire_adapters = chain
        module._jetfire_bound_forward = vars(module).get("forward")
        module._jetfire_input_format = producer_format
        modes.append((chain is not None, chain is None or bool(chain)))
    supported = any(mode[0] for mode in modes)
    write_fp = any(mode[1] for mode in modes)
    setattr(owner, f"_jetfire_{name}_ok", supported)
    setattr(owner, f"_jetfire_{name}_fp", write_fp)
    return supported, write_fp


def _can_bind_block(block, swap, eager_forward, fused_forward):
    index = swap.block_indices.get(id(block)) if swap is not None else None
    forward = block.forward if index is None else swap.inner_forwards[index]
    return getattr(forward, "__func__", None) in (type(block).forward, eager_forward, fused_forward)


def _producer_groups(module, unet):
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
        case "library.models.krea2_raw.dit", "SingleStreamBlock" | "TextFusionBlock":
            qkv = (module.attn.wq, module.attn.wk, module.attn.wv, module.attn.gate)
            yield "qkv", () if _has_hooks(module.prenorm) else qkv
            yield "mlp", () if _has_hooks(module.postnorm) else (module.mlp.gate, module.mlp.up)
        case "diffusers.models.transformers.transformer_z_image", "ZImageTransformerBlock" | "FeedForward":
            from library.models.z_image.jetfire_hooks import producer_groups

            yield from producer_groups(module, getattr(unet, "_z_image_block_swap_adapter", None))
        case "diffusers.models.transformers.transformer_qwenimage21", "QwenImage21TransformerBlock" | "QwenImage21SwiGLUFeedForward":
            from library.models.qwen_image_2_1.jetfire_hooks import producer_groups

            yield from producer_groups(module, getattr(unet, "_qwen_image_2_1_block_swap_adapter", None))


def install_jetfire_projection_hooks(unet):
    """Load only the Diffusers integrations present in this model."""
    module_paths = {type(module).__module__ for module in unet.modules()}
    if "diffusers.models.transformers.transformer_z_image" in module_paths:
        from library.models.z_image.jetfire_hooks import install_z_image_jetfire_hooks

        install_z_image_jetfire_hooks(unet)
    if "diffusers.models.transformers.transformer_qwenimage21" in module_paths:
        from library.models.qwen_image_2_1.jetfire_hooks import (
            install_qwen_image_2_1_jetfire_hooks,
        )

        install_qwen_image_2_1_jetfire_hooks(unet)


def apply_jetfire_fused_nonlinear(unet, *, scale_format="e8m0") -> JetfireFusedNonlinearSummary:
    """Resolve all chains once. No activation or swap-slot view survives a forward."""
    _scale_dtype(scale_format)
    _check_jetfire_uncompiled(unet)
    ensure_jetfire_cuda_loaded()
    bind_jetfire_consumers(unet, scale_format=scale_format)
    enabled = producers = floating = 0
    for module in unet.modules():
        groups = tuple(_producer_groups(module, unet))
        if not groups:
            continue
        modes = [_bind_group(module, name, consumers, scale_format) for name, consumers in groups]
        module._jetfire_fused_enabled = any(supported for supported, _ in modes)
        module._jetfire_scale_format = scale_format
        enabled += int(module._jetfire_fused_enabled)
        producers += sum(supported for supported, _ in modes)
        floating += sum(supported and write for supported, write in modes)
    install_jetfire_projection_hooks(unet)
    return JetfireFusedNonlinearSummary(enabled, producers, floating, scale_format)


def anima_fp16_projection_input(module, value):
    """Narrow only FP32 inputs to packed Jetfire projections on the FP16 path."""
    if value.dtype == torch.float32 and (
        (type(module) is JetfireTritonLinear and module.weight is None)
        or getattr(module, "_jetfire_adapters", None) is not None
    ):
        return value.half()
    return value


def anima_fp16_activations(block, x, scale) -> bool:
    """AdaLN may run in FP32 even when AMP selects FP16 for the projections."""
    if x.dtype == torch.bfloat16 or scale.dtype == torch.bfloat16:
        return False
    if torch.is_autocast_enabled(x.device.type):
        return torch.get_autocast_dtype(x.device.type) == torch.float16
    dtype = getattr(block, "_jetfire_compute_dtype", None)
    if dtype is None and scale.dtype == torch.float32:
        # Standalone packed linears remember their compute dtype. LoRA-patched
        # linears retain the original weight's dtype even after freeing storage.
        consumer = block.self_attn.qkv_proj
        dtype = getattr(consumer, "compute_dtype", None)
        if dtype is None and getattr(consumer, "_jetfire_adapters", None) is not None:
            dtype = consumer.weight.dtype
    return (dtype or scale.dtype) == torch.float16


def anima_norm(block, x, norm, scale, shift, group):
    fp16 = (
        getattr(block, "fp32_residual", False) and x.dtype == torch.float32
        and anima_fp16_activations(block, x, scale)
    )
    out_dtype = torch.float16 if fp16 else torch.promote_types(x.dtype, scale.dtype)
    if getattr(block, f"_jetfire_{group}_ok") and not _has_hooks(norm):
        # Keep the modulation and its VJP in FP32 until the carrier is emitted.
        carrier, codes, scales = fused_norm_mod_quantize_block_int8_2d(
            x, norm.weight, norm.bias, scale, shift, eps=norm.eps, is_layernorm=True,
            scale_format=block._jetfire_scale_format, write_fp=getattr(block, f"_jetfire_{group}_fp"),
            rounding="float" if fp16 else "affine", out_dtype=out_dtype,
        )
        return (carrier if group == "mlp" else carrier.flatten(1, 3)), codes, scales
    result = norm(x) * (1 + scale) + shift
    if fp16:
        result = result.half()
    return result if group == "mlp" else result.flatten(1, 3)


def _anima_activate(module, *inputs):
    hidden = project(module.layer1, inputs if len(inputs) == 3 else inputs[0])
    if not getattr(module, "_jetfire_layer2_ok", False):
        return module.activation(hidden)
    return fused_gelu_quantize_block_int8_2d(
        hidden, approximate=module.activation.approximate, scale_format=module._jetfire_layer2_format,
        out_dtype=torch.float16 if len(inputs) == 3 and inputs[0].dtype == torch.float16 else None,
        write_fp=module._jetfire_layer2_fp,
    )


def anima_mlp(module, value):
    inputs = value if isinstance(value, tuple) else (value,)
    if module.training and module.layer1_checkpointing:
        result = checkpoint(_anima_activate, module, *inputs, use_reentrant=False)
    else:
        result = _anima_activate(module, *inputs)
    return project(module.layer2, result)


def can_defer_anima_down(block, x, attn_params, use_fp32):
    """The split bypasses the MLP module call. Respect wrappers and instrumentation."""
    from library.anima.models import GPT2FeedForward

    mlp = block.mlp
    if not x.is_cuda or x.dtype != torch.bfloat16 or not is_jetfire_cuda_loaded(device=x.device):
        return False
    if (use_fp32 or block.fp32_residual or getattr(block._peak_probe, "record_block_ops", False)
            or attn_params.debug_finite_checks or "_forward" in vars(block) or "_gated_residual_add" in vars(block)):
        return False
    if (type(mlp) is not GPT2FeedForward or block.mlp_checkpointing or mlp.layer1_checkpointing
            or "forward" in vars(mlp) or mlp._compiled_call_impl is not None
            or _has_hooks(mlp) or nn.modules.module._has_any_global_hook()):
        return False
    if (not getattr(mlp, "_jetfire_fused_enabled", False) or not mlp._jetfire_layer2_ok
            or not mlp._jetfire_layer2_fp or mlp._jetfire_layer2_format != "e8m0"
            or type(mlp.activation) is not nn.GELU or _has_hooks(mlp.activation)):
        return False
    down = mlp.layer2
    chain = getattr(down, "_jetfire_adapters", None)
    return bool(chain and len(chain) == 1 and type(down) is nn.Linear
                and _consumer_scale_format(down) == "e8m0" and _resolve_adapters(down) == chain)


def _anima_down_prefix(block, *args, **kwargs):
    residual, gate, normalized, _, _ = block._forward_to_mlp(*args, **kwargs)
    mlp = block.mlp
    # A trainable gate would retain the full branch for dgate in every block.
    if gate.requires_grad:
        return block._gated_residual_add(residual, gate, mlp(normalized))
    inputs = normalized if isinstance(normalized, tuple) else (normalized,)
    activated = _anima_activate(mlp, *inputs)
    down = _project_prequantized(mlp.layer2, *activated, _consumer_scale_format(mlp.layer2), defer_down=True)
    if isinstance(down, tuple):
        return residual, gate, down
    return block._gated_residual_add(residual, gate, down)


def checkpoint_anima_down(block, *args, context_fn=None, **kwargs):
    if context_fn is not None:
        kwargs["context_fn"] = context_fn
    result = checkpoint(_anima_down_prefix, block, *args, **kwargs, use_reentrant=False)
    if not isinstance(result, tuple):
        return result
    residual, gate, down = result
    # Consume BF16 and INT8 immediately. Backward only saves the frozen weight
    # and low-rank factors, so replay stops before the large Down GEMM.
    branch = block.mlp.layer2._jetfire_prequant_fused_lora_forward(*down)
    if not getattr(block, "_jetfire_down_logged", False):
        block._jetfire_down_logged = True
        logger.log(logging.INFO if block._block_idx == 0 else logging.DEBUG,
                   "[jetfire] Anima block=%s down_recompute=off", block._block_idx)
    return block._gated_residual_add(residual, gate, branch)


def moss_norm(block, x, norm, scale, shift, dtype, sample_ids, group, *, split_grad=False):
    if getattr(block, f"_jetfire_{group}_ok") and not _has_hooks(norm):
        return fused_norm_mod_quantize_block_int8_2d(
            x, norm.weight, scale=scale, shift=shift, sample_ids=sample_ids, out_dtype=dtype, rounding="input",
            scale_format=block._jetfire_scale_format, write_fp=getattr(block, f"_jetfire_{group}_fp"),
            split_grad=split_grad,
        )
    if sample_ids is None:
        return (norm(x) * (1 + scale[:, None]) + shift[:, None]).to(dtype)
    return (norm(x) * (1 + scale[sample_ids]) + shift[sample_ids]).to(dtype)


def moss_ffn(block, x, scale, shift, dtype, sample_ids):
    from library.models.moss_image.math import (
        _situ,
        fused_situ_glu,
        situ_fusion_enabled,
    )

    value = moss_norm(block, x, block.norm2, scale, shift, dtype, sample_ids, "mlp")
    combined = project(block.proj["ffn_up_gate"], value)
    del value
    if block._jetfire_down_ok:
        hidden = fused_situ_glu_quantize_block_int8_2d(
            combined, scale_format=block._jetfire_down_format, write_fp=block._jetfire_down_fp,
        )
    elif situ_fusion_enabled():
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
        gate, up = project_shared_input((module.gate, module.up), hidden)
    else:
        gate, up = krea_norm_chunk(hidden, norm_args, (module.gate, module.up), dtype)
    if not getattr(module, "_jetfire_down_ok", False):
        return module.down(F.silu(gate) * up)
    result = fused_swiglu_quantize_block_int8_2d(
        gate, up, scale_format=module._jetfire_down_format, write_fp=module._jetfire_down_fp,
    )
    return project(module.down, result)
