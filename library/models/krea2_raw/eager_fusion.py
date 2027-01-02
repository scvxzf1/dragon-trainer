"""Opt-in eager operations for Krea-2 single-stream blocks."""

from __future__ import annotations

from importlib import import_module

import torch
from torch import nn
from torch.nn import functional as F

from library.runtime import device_backend


def _load_fusion_ops():
    hip = device_backend.is_rocm_backend()
    if hip:
        # HCU cannot translate CUDA __nv_* symbols. Probe the HIP module
        # itself once, outside the block loop and torch.compile tracing.
        try:
            import_module("triton.language.extra.hip.libdevice")
        except (ImportError, OSError):
            return None

    try:
        from library import ops
    except ImportError as exc:
        if isinstance(exc, ModuleNotFoundError) and exc.name == "triton":
            return None
        # Shared SiTU imports CUDA libdevice even though Krea's SwiGLU and
        # sigmoid gate use tl.sigmoid and never call SiTU.
        if hip and exc.name in {"triton.language.extra.cuda", "triton.language.extra.cuda.libdevice"}:
            return None
        raise
    return ops


ops = _load_fusion_ops()


def _plain(module, expected):
    return (type(module) is expected and "forward" not in vars(module)
            and not module._forward_hooks and not module._forward_pre_hooks
            and not module._backward_hooks and not module._backward_pre_hooks)


def _eligible_activations(block):
    return (
        not getattr(block, "fp32_residual", False)
        and not hasattr(block, "_krea_compile_base_forward")
    )


def _any_jetfire(modules):
    return any(
        getattr(target, "_jetfire_fused_enabled", False)
        or hasattr(target, "_jetfire_base_forward")
        for target in modules
    )


def _eligible_pack(owner, names):
    layers = tuple(getattr(owner, name) for name in names)
    return (
        not _any_jetfire((owner, *layers))
        and all(
            type(layer) is nn.Linear
            and not layer.weight.is_meta
            and not hasattr(layer, "_ci8_w")
            and not layer.weight.requires_grad
            and (layer.bias is None or not layer.bias.requires_grad)
            for layer in layers
        )
    )


def _enabled():
    return (not torch.compiler.is_compiling() and ops is not None
            and ops.dit_triton_fusion_mode() != "off" and not torch.distributed.is_initialized())


def for_block(block):
    if _enabled() and _eligible_activations(block):
        return _Fusion(block)
    return None


class _Fusion:
    def __init__(self, block):
        self.norm = ops.norm_fusion_enabled()
        self.act = ops.act_fusion_enabled()
        self.rope = ops.rope_fusion_enabled()
        self.qkvg = self.gate_up = None
        if ops.pack_fusion_enabled():
            self.qkvg = _packed(block.attn, _QKVG)
            self.gate_up = _packed(block.mlp, _GATE_UP)

    def can_rotate(self, norm, inputs, freqs):
        from .dit import QKNorm, RMSNorm

        return (
            self.rope and inputs.is_cuda and freqs is not None
            and freqs.dtype == torch.float32 and not freqs.requires_grad
            and freqs.shape[:2] == inputs.shape[:2]
            and _plain(norm, QKNorm) and _plain(norm.qnorm, RMSNorm) and _plain(norm.knorm, RMSNorm)
            and norm.qnorm.eps == norm.knorm.eps
        )

    def rotate(self, norm, query, key, freqs):
        """Krea QKNorm passes V through unchanged."""
        return ops.fused_qknorm_rope_2x2(
            query, key, freqs, norm.qnorm.scale, norm.knorm.scale,
            eps=norm.qnorm.eps, weight_offset=1.0,
        )

    def mlp_chunk(self, mlp, hidden):
        if self.gate_up is not None:
            gate, up = self.gate_up(hidden)
        elif _any_jetfire((mlp.gate, mlp.up)):
            from library.quantization.jetfire_fused_wiring import project_shared_input

            gate, up = project_shared_input((mlp.gate, mlp.up), hidden)
        else:
            gate, up = mlp.gate(hidden), mlp.up(hidden)
        return mlp.down(ops.fused_swiglu(gate, up) if self.act else F.silu(gate) * up)


def _can_modulate(fusion, norm):
    if fusion is None or not fusion.norm:
        return False
    from .dit import RMSNorm

    return _plain(norm, RMSNorm)


def modulate(fusion, norm, hidden, scale, shift):
    if _can_modulate(fusion, norm):
        return ops.fused_rmsnorm_mod(
            hidden, weight=norm.scale, scale=scale, shift=shift, eps=norm.eps,
            weight_offset=1.0, scale_offset=1.0,
        )
    return ((1 + scale) * norm(hidden) + shift).to(hidden.dtype)


def residual(fusion, hidden, gate, output):
    if fusion is not None and fusion.norm:
        return ops.fused_residual_gate(hidden, output, gate, tanh_gate=False)
    return hidden + gate * output


def residual_modulate(fusion, hidden, output, gate, norm, scale, shift):
    if _can_modulate(fusion, norm):
        return ops.fused_residual_gate_norm_mod(
            hidden.contiguous(), output.contiguous(), gate.contiguous(),
            norm.scale.contiguous(), scale.contiguous(), shift.contiguous(),
            eps=norm.eps, is_rms=True, weight_offset=1.0, scale_offset=1.0,
        )
    hidden = residual(fusion, hidden, gate, output)
    return hidden, modulate(None, norm, hidden, scale, shift)


def attention_gate(fusion, output, gate):
    if fusion is not None and fusion.act:
        return ops.fused_sigmoid_gate_mul(output, gate)
    return output * F.sigmoid(gate)


_QKVG = ("wq", "wk", "wv", "gate")
_GATE_UP = ("gate", "up")


class ProjectionGroup(nn.Module):
    """Keep split parameters authoritative when moving or casting a packed group."""

    def _apply(self, fn, recurse=True):
        vars(self).pop("_krea_packed", None)
        return super()._apply(fn, recurse=recurse)


def _views(packed, layers):
    for name in ("weight", "bias"):
        base = getattr(packed, name)
        if base is not None:
            for layer, view in zip(layers, base.split(packed.split_sizes), strict=True):
                yield getattr(layer, name), view


def _packed(owner, names, *, install=False):
    if not _eligible_pack(owner, names):
        return None
    layers = tuple(getattr(owner, name) for name in names)
    packed = getattr(owner, "_krea_packed", None)
    if packed is None and not install:
        return None
    try:
        chains = tuple(ops.extract_lora_adapters(layer) for layer in layers)
    except (TypeError, RuntimeError):
        return None
    if (packed is not None and packed._lora_chains == chains
            and all((layer.bias is None) == (packed.bias is None) for layer in layers)
            and all(param.is_set_to(view) for param, view in _views(packed, layers))):
        return packed
    if not install or layers[0].weight.is_meta:
        return None
    with torch.inference_mode(False), torch.no_grad():
        packed = ops.pack_frozen_linears(layers, freeze=False)
        for param, view in _views(packed, layers):
            param.set_(view)
    object.__setattr__(owner, "_krea_packed", packed)
    return packed


def install_krea2_packed_projections(dit) -> int:
    """Pack eligible frozen groups after LoRA attachment, preserving split state keys and storage views."""
    if not _enabled() or not ops.pack_fusion_enabled():
        return 0
    if getattr(dit, "blocks_to_swap", None) or getattr(dit, "offloader", None) is not None:
        return 0
    count = 0
    for block in getattr(dit, "blocks", (dit,)):
        if not _eligible_activations(block):
            continue
        for owner, names in ((block.attn, _QKVG), (block.mlp, _GATE_UP)):
            count += _packed(owner, names, install=True) is not None
    return count
