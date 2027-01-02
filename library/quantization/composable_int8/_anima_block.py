"""Instance-local Anima producers inside the native Block.forward checkpoint."""
from __future__ import annotations

import os
from contextlib import nullcontext

import torch
from torch import nn

from ._linear import Options, _projection_dtype
from ._producers import _GELU, _Norm, _consume

_SITES = ("qkv", "cross_q", "mlp_norm", "mlp_gelu")


def _modulations(block, emb, adaln):
    # Match Block._forward_to_mlp: keep AdaLN math in FP32 under fp32_residual
    # while leaving BF16/FP32 paths un-autocast.
    use_adaln_fp32 = bool(
        getattr(block, "fp32_residual", False) and emb.dtype == torch.float32 and emb.device.type != "cpu"
    )
    with torch.autocast(device_type=emb.device.type, dtype=torch.float32, enabled=use_adaln_fp32):
        if block.use_adaln_lora:
            down = block.adaln_fused_down(emb)
            bias = adaln.to(down.dtype)
            up = (block.adaln_up_self_attn, block.adaln_up_cross_attn, block.adaln_up_mlp)
            values = (layer(part) + bias for layer, part in zip(up, down.chunk(3, -1), strict=True))
        else:
            layers = (block.adaln_modulation_self_attn, block.adaln_modulation_cross_attn,
                      block.adaln_modulation_mlp)
            values = (layer(emb) for layer in layers)
        return tuple(value.chunk(3, -1) for value in values)


def _run(block, opt, dtype, x, emb, text, params, rope, adaln):
    if dtype == torch.float16 and text is not None and text.dtype == torch.float32:
        text = text.half()
    self_mod, cross_mod, mlp_mod = _modulations(block, emb, adaln)
    grid = x.shape[1:4]

    def normalized(value, norm, mod):
        shift, scale, _ = mod
        return _consume(*_Norm.apply(value, None, scale.flatten(0, 1), shift.flatten(0, 1),
                                     None, dtype, opt, norm.eps))

    def residual(value, mod, branch):
        return block._gated_residual_add(value, mod[2][:, :, None, None, :], branch)

    def attention(value, norm, mod, attn):
        # Flatten before _consume. Only this exact tensor can supply Q's codes.
        with normalized(value.flatten(1, 3), norm, mod) as y:
            branch = attn(y, params, y if attn.is_selfattn else text, rope_cos_sin=rope)
        del y
        return residual(value, mod, branch.unflatten(1, grid))

    x = attention(x, block.layer_norm_self_attn, self_mod, block.self_attn)
    x = attention(x, block.layer_norm_cross_attn, cross_mod, block.cross_attn)
    with normalized(x, block.layer_norm_mlp, mlp_mod) as y:
        h = block.mlp.layer1(y)
    del y
    with _consume(*_GELU.apply(h, opt)) as y:
        del h
        branch = block.mlp.layer2(y)
    del y
    return residual(x, mlp_mod, branch)


def _make_forward(block, opt):
    from networks.lora_modules.base import batch_cast_lora_weights

    original = block._forward
    projections = getattr(block, "_anima_cast_projections", (
        block.self_attn.qkv_proj, block.self_attn.output_proj, block.cross_attn.q_proj,
        block.cross_attn.kv_proj, block.cross_attn.output_proj, block.mlp.layer1, block.mlp.layer2,
    ))
    batch_cast = os.getenv("DRAGON_ANIMA_BATCH_CAST") != "0"

    def forward(x_B_T_H_W_D, emb_B_T_D, crossattn_emb, attn_params, rope_cos_sin=None,
                adaln_lora_B_T_3D=None, use_fp32=False):
        x = x_B_T_H_W_D
        if (use_fp32 or torch.compiler.is_compiling() or attn_params.debug_finite_checks
                or getattr(block._peak_probe, "record_block_ops", False)
                or block.mlp_checkpointing or block.mlp.layer1_checkpointing
                or (block.use_adaln_lora and adaln_lora_B_T_3D is None)):
            return original(x, emb_B_T_D, crossattn_emb, attn_params, rope_cos_sin, adaln_lora_B_T_3D, use_fp32)
        # FP32 residuals stay in the native gated add. Write the projection
        # dtype directly, avoiding a full FP32 AdaLN output and its cast edge.
        dtype = _projection_dtype(x)
        if block.fp32_residual and dtype == torch.float32:
            if emb_B_T_D.dtype in (torch.float16, torch.bfloat16):
                dtype = emb_B_T_D.dtype
            elif x.is_cuda:
                dtype = torch.bfloat16 if torch.cuda.get_device_capability(x.device)[0] >= 8 else torch.float16
            else:
                dtype = emb_B_T_D.dtype
        scope = batch_cast_lora_weights(projections, dtype) if batch_cast else nullcontext()
        with scope:
            return _run(block, opt, dtype, x, emb_B_T_D, crossattn_emb, attn_params, rope_cos_sin, adaln_lora_B_T_3D)

    return forward


def _unsupported(block, opt):
    from library.anima.block_batch_cast import _forward as batch_forward
    from library.anima.models import Attention, Block, GPT2FeedForward
    from networks.lora_modules.base import _has_lora_hooks as has_hooks

    if opt.square:
        return "32x32 scales reduce across rows"
    if type(block) is not Block or type(block.mlp) is not GPT2FeedForward:
        return "not a native Anima block"
    if block.mlp_checkpointing or block.mlp.layer1_checkpointing:
        return "separate MLP checkpoint"
    for attn in (block.self_attn, block.cross_attn):
        if (type(attn) is not Attention or "forward" in vars(attn) or "compute_qkv" in vars(attn)
                or attn._forward_pre_hooks or attn._backward_hooks or attn._backward_pre_hooks):
            return "custom attention or hooks that may replace its input"
    if ("forward" in vars(block) or "_forward_to_mlp" in vars(block)
            or getattr(block._forward, "__func__", None) not in (Block._forward, batch_forward)
            or any(name in vars(block.mlp) for name in ("forward", "_layer1_activation"))):
        return "custom block or MLP forward"
    norms = (block.layer_norm_self_attn, block.layer_norm_cross_attn, block.layer_norm_mlp)
    if any(type(n) is not nn.LayerNorm or n.elementwise_affine or n.normalized_shape != (block.x_dim,)
           or "forward" in vars(n) or has_hooks(n) for n in norms):
        return "custom LayerNorm or attached norm hooks"
    act = block.mlp.activation
    if (type(act) is not nn.GELU or act.approximate != "none" or "forward" in vars(act)
            or has_hooks(act) or has_hooks(block.mlp)):
        return "custom GELU or attached MLP hooks"
    for layer in (block.self_attn.qkv_proj, block.cross_attn.q_proj, block.mlp.layer1, block.mlp.layer2):
        if not hasattr(layer, "_ci8_w") or layer._forward_pre_hooks or layer._backward_hooks or layer._backward_pre_hooks:
            return "missing packed consumer or hooks that may replace its input"
    return None


def bind_anima_producers(model: nn.Module, opt: Options) -> tuple[int, int, tuple[str, ...]]:
    """Bind the four mutually dependent sites in each eligible native block."""
    blocks = model.blocks if hasattr(model, "blocks") else model.net.blocks
    fused, reasons = 0, []
    for i, block in enumerate(blocks):
        reason = _unsupported(block, opt)
        if reason:
            reasons.extend(f"block {i} {site}: {reason}" for site in _SITES)
            continue
        block._forward = _make_forward(block, opt)
        block._composable_int8_fused_enabled = True
        fused += len(_SITES)
    return fused, len(reasons), tuple(reasons)
