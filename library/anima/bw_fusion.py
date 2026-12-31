"""Opt-in BW rowwise producers for one cached-text, eager Anima training forward."""

from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from inspect import unwrap

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class BWRows:
    """One differentiable BF16 activation and its codes for exactly one Linear."""

    y3: torch.Tensor
    q: torch.Tensor
    s: torch.Tensor
    key: tuple
    target: nn.Module
    grid: tuple | None


@dataclass(frozen=True, slots=True)
class _Plan:
    device: torch.device
    ln: frozenset[nn.Module]
    gelu: frozenset[nn.Module]
    context: nn.Module | None


_PLAN: ContextVar[_Plan | None] = ContextVar("anima_bw_plan", default=None)


@contextmanager
def _use_plan(plan):
    token = _PLAN.set(plan)
    try:
        yield
    finally:
        _PLAN.reset(token)


def _training_grad():
    return torch.is_grad_enabled() and not torch.is_inference_mode_enabled()


def plan_allows(module, feature: str) -> bool:
    if torch.compiler.is_compiling():
        return False
    plan = _PLAN.get()
    if plan is None or not _training_grad():
        return False
    if feature == "context":
        return module is plan.context and plan.context is not None
    if feature == "ln":
        return module in plan.ln
    return feature == "gelu" and module in plan.gelu


def _training_ok(context):
    ctx = getattr(context, "train_context", context)
    args = getattr(ctx, "args", None)
    if (not getattr(context, "is_train", False) or not _training_grad()
            or getattr(ctx, "weight_dtype", torch.bfloat16) != torch.bfloat16
            or getattr(getattr(ctx, "accelerator", None), "num_processes", 1) != 1
            or getattr(args, "model_family", "anima") != "anima"
            or getattr(args, "base_compute", "w8a8_jetfire") != "w8a8_jetfire"
            or getattr(args, "jetfire_mode", "bidirectional_int8") != "bidirectional_int8"
            or getattr(args, "jetfire_scope", "main_blocks") != "main_blocks"
            or getattr(args, "selective_checkpoint", "off") != "off"
            or any(getattr(args, key, False) for key in (
                "torch_compile", "gradient_checkpointing", "blocks_to_swap", "pipeline_parallel",
                "fp32_residual", "use_fp32", "jetfire_fused_nonlinear", "use_timestep_mask",
            ))):
        return False
    network = getattr(ctx, "network", None)
    net = getattr(network, "module", network)
    return (getattr(net, "training", True) and getattr(net, "enabled", True)
            and not getattr(net, "merged", False) and not getattr(net, "_fused", False)
            and not getattr(net, "use_timestep_mask", False)
            and not getattr(getattr(net, "cfg", None), "use_timestep_mask", False))


def _stack_ok(anima):
    from library.anima.models import Anima, Attention, Block, GPT2FeedForward
    from library.quantization.jetfire_runtime import _has_hooks

    hooks = nn.modules.module
    if (hooks._global_forward_pre_hooks or hooks._global_forward_hooks
            or hooks._global_backward_pre_hooks or hooks._global_backward_hooks):
        return False
    if (type(anima) is not Anima or not anima.blocks or _has_hooks(anima)
            or anima.blocks_to_swap or anima._paused_blocks_to_swap or anima.offloader is not None
            or anima.selective_checkpoint != "off" or anima._native_flatten
            or anima._peak_probe is not None or hasattr(anima, "_anima_compile_base_forward")
            or "forward_mini_train_dit" in vars(anima) or "_run_blocks" in vars(anima)
            or any(getattr(anima, key, False) for key in (
                "gradient_checkpointing", "pipeline_parallel", "fp32_residual", "use_fp32",
                "_compiled_call_impl",
            ))):
        return False
    # Accelerate's native AMP wrapper preserves the original bound forward.
    if "forward" in vars(anima) and (
        getattr(anima, "_original_forward", None) != Anima.forward.__get__(anima)
        or unwrap(anima.forward) is not Anima.forward
    ):
        return False
    for block in anima.blocks:
        if (type(block) is not Block or hasattr(block, "_anima_compile_base_forward")
                or "_forward" in vars(block) or "_forward_to_mlp" in vars(block)
                or block.gradient_checkpointing or block.mlp_checkpointing
                or block.adapter_aware_checkpointing or block.cpu_offload_checkpointing
                or block.unsloth_offload_checkpointing or block.fp32_residual
                or block._peak_probe is not None or getattr(block, "use_fp32", False)
                or type(block.mlp) is not GPT2FeedForward or block.mlp.layer1_checkpointing
                or "_layer1_activation" in vars(block.mlp)
                or getattr(block.mlp, "_jetfire_fused_enabled", False)
                or getattr(block, "_jetfire_fused_enabled", False)):
            return False
        for attn in (block.self_attn, block.cross_attn):
            if type(attn) is not Attention or "compute_qkv" in vars(attn) or attn.cache_sdpa:
                return False
        for module in (block, block.mlp, block.self_attn, block.cross_attn):
            if "forward" in vars(module) or module._compiled_call_impl is not None or _has_hooks(module):
                return False
    return True


def _build_plan(context, anima, gelu, ln, share):
    if not _training_ok(context) or not _stack_ok(anima):
        return None

    from library import ops
    from library.ops.bw_hip_gelu_quant import bw_gelu_quant_enabled
    from library.ops.bw_hip_layernorm_quant import bw_ln_quant_enabled
    from library.quantization._jetfire_hip_ops import _is_bw_r16_layer_eligible

    device = anima._mod_guidance_delta.device
    gelu = gelu and ops.act_fusion_enabled() and bw_gelu_quant_enabled(device)
    ln = ln and ops.norm_fusion_enabled()
    # The text-only arm needs the same gfx936 Wave64 check, independent of norm fusion.
    if (ln or share) and not bw_ln_quant_enabled(device):
        ln = share = False
    if not (gelu or ln or share) or (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
        return None

    blocks = frozenset(
        block for block in anima.blocks if ln and any(_is_bw_r16_layer_eligible(layer) for layer in (
            block.self_attn.qkv_proj, block.cross_attn.q_proj, block.mlp.layer1,
        ))
    )
    mlps = frozenset(
        block.mlp for block in anima.blocks if gelu and _is_bw_r16_layer_eligible(block.mlp.layer2)
    )
    if not (blocks or mlps or share):
        return None
    return _Plan(device, blocks, mlps, anima if share else None)


def requested_features() -> tuple[bool, bool, bool]:
    """Read the same explicit opt-ins at adapter installation and at the training call."""
    gelu = os.getenv("DRAGON_BW_ANIMA_GELU_QUANT") == "1"
    ln = os.getenv("DRAGON_BW_ANIMA_LN_QUANT") == "1"
    share = (os.getenv("DRAGON_BW_ANIMA_SHARE_CONTEXT") == "1"
             and os.getenv("DRAGON_BW_HIP_SHARE_QKV_QUANT") == "1")
    return gelu, ln, share


def bw_train_scope(context, anima):
    """The frozen DiT may be in eval even when the separate LoRA network is training."""
    if torch.compiler.is_compiling():
        return nullcontext()
    features = requested_features()
    plan = _build_plan(context, anima, *features) if any(features) else None
    # A nested disabled/eval forward must hide any enclosing training plan.
    if plan is None and _PLAN.get() is None:
        return nullcontext()
    return _use_plan(plan)


def _native_projection(layer, x):
    from library.quantization.jetfire_runtime import _has_hooks

    weight = getattr(layer, "_bw_i8_weight", None)
    return (type(layer) is nn.Linear and not _has_hooks(layer)
            and getattr(layer, "_bw_i8_backend", None) == "rocblas"
            and isinstance(weight, torch.Tensor) and weight.dtype == torch.int8
            and weight.device == x.device and weight.is_contiguous()
            and weight.shape == (x.shape[-1], layer.out_features)
            and layer.in_features == x.shape[-1] and layer.out_features % 8 == 0)


def eligible_context(anima, crossattn_emb) -> bool:
    from library.quantization._jetfire_hip_ops import _is_bw_r16_layer_eligible, _prequant_key

    x = crossattn_emb
    if (not isinstance(x, torch.Tensor) or x.ndim != 3 or x.requires_grad
            or _prequant_key(x) is None or x.shape[-1] % 8 or x.shape[0] * x.shape[1] < 17
            or x.data_ptr() % 16 or not _stack_ok(anima) or x.device != anima._mod_guidance_delta.device):
        return False
    count = 0
    for block in anima.blocks:
        kv = block.cross_attn.kv_proj
        if hasattr(kv, "_bw_r16_lora_ref") and not _is_bw_r16_layer_eligible(kv):
            return False
        if _native_projection(kv, x):
            count += 1
    return count >= 2


def make_rows(layer, y3, q, s, grid=None) -> BWRows:
    from library.quantization._jetfire_hip_ops import _prequant_key

    key = _prequant_key(y3)
    if y3.ndim != 3 or key is None:
        raise RuntimeError("invalid fused BW activation")
    return BWRows(y3, q, s, key, layer, grid)


def project_rows(layer, rows: BWRows):
    from library.quantization._jetfire_hip_ops import _prequant_key, shared_bw_prequant

    y3 = rows.y3
    if (layer is not rows.target or torch.compiler.is_compiling() or _PLAN.get() is None
            or not _training_grad() or _prequant_key(y3) != rows.key):
        return layer(y3)
    # End the inner slot before cross-attention calls kv_proj on the outer text slot.
    with shared_bw_prequant(y3, rows.q, rows.s):
        return layer(y3)


def _bf16(x):
    return (isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16 and x.layout == torch.strided
            and not x.is_inference() and not x.is_neg())


def _activation_view(x, target):
    from library.quantization._jetfire_hip_ops import _is_bw_r16_layer_eligible

    if (not _bf16(x) or not x.is_contiguous() or not x.numel()
            or not (x.ndim == 3 or (x.ndim == 5 and x.shape[1] == 1))
            or x.device != _PLAN.get().device or x.data_ptr() % 16 or x.shape[-1] % 8
            or not 17 <= x.numel() // x.shape[-1] < 2**31
            or not _is_bw_r16_layer_eligible(target) or not _native_projection(target, x)):
        return None
    return x if x.ndim == 3 else x.view(x.shape[0], -1, x.shape[-1])


def try_gelu_quant(mlp, h):
    if not plan_allows(mlp, "gelu") or mlp.layer1_checkpointing:
        return None
    from library.quantization.jetfire_runtime import _has_hooks

    act = mlp.activation
    if (type(act) is not nn.GELU or act.approximate != "none"
            or "forward" in vars(act) or _has_hooks(act) or _has_hooks(mlp.layer1)):
        return None
    h3 = _activation_view(h, mlp.layer2)
    if h3 is None:
        return None
    from library.ops.bw_hip_gelu_quant import bw_fused_gelu_quant

    return make_rows(mlp.layer2, *bw_fused_gelu_quant(h3))


def bw_mlp(mlp, x):
    if isinstance(x, BWRows):
        grid = x.grid
        h = project_rows(mlp.layer1, x)
    else:
        grid = x.shape
        h = mlp.layer1(x)
    act = try_gelu_quant(mlp, h)
    out = mlp.layer2(mlp.activation(h)) if act is None else project_rows(mlp.layer2, act)
    return out.view(grid) if grid is not None else out


def _modulation(value, x):
    if not _bf16(value) or value.device != x.device or value.shape != (x.shape[0], x.shape[-1]):
        return None
    # AdaLN chunk views have a strided batch dimension. Keep their gradient edges.
    value = value.contiguous()
    return value if value.data_ptr() % 16 == 0 else None


def try_ln_rows(block, group, x, norm, scale, shift, *, branch=None, gate=None):
    if not plan_allows(block, "ln"):
        return None
    from library.anima.eager_fusion import _can_modulate
    from library.quantization.jetfire_runtime import _has_hooks

    if (block.fp32_residual or not _can_modulate(block, x, norm)
            or norm.normalized_shape != (x.shape[-1],) or x.shape[-1] > 8192):
        return None
    if group == "qkv":
        target = block.self_attn.qkv_proj
    elif group == "cross":
        target = block.cross_attn.q_proj
    elif group == "mlp":
        if (_has_hooks(block.mlp.activation) or _has_hooks(block.mlp.layer2)
                or "forward" in vars(block.mlp.activation)):
            return None
        target = block.mlp.layer1
    else:
        return None
    x3 = _activation_view(x, target)
    if x3 is None:
        return None
    if branch is not None and (
        not _bf16(branch) or branch.shape != x.shape or branch.device != x.device
        or not branch.is_contiguous() or branch.data_ptr() % 16
    ):
        return None
    scale, shift = _modulation(scale, x), _modulation(shift, x)
    if scale is None or shift is None:
        return None
    from library.ops.bw_hip_layernorm_quant import bw_fused_ln_mod_quant, bw_fused_res_gate_ln_mod_quant

    if branch is None:
        return make_rows(target, *bw_fused_ln_mod_quant(x3, scale, shift, eps=norm.eps), grid=x.shape)
    gate = _modulation(gate, x)
    if gate is None:
        return None
    next3, y3, q, s = bw_fused_res_gate_ln_mod_quant(
        x3, branch.view_as(x3), gate, scale, shift, eps=norm.eps,
    )
    return next3.view_as(x), make_rows(target, y3, q, s, x.shape)
