"""Memory-budgeted MOSS joint-block execution retaining only attention output and LSE.

During forward, pre-attention and post-attention activations are discarded like full
gradient checkpointing; only the block inputs plus the attention output ``O`` and FP32
``logsumexp`` are retained (~1.00 GiB across 42 layers at 4096 tokens, dim=3072, H=24).
During backward, ``post_attn`` (up to the last required activation) and QKV are recomputed once and
attention backward runs directly from the retained ``(O, LSE)`` — avoiding the
O(S^2) forward attention recomputation without retaining Q, K, V or FFN activations.
"""
from __future__ import annotations

import inspect
import os
import random
import weakref
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from types import CellType

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from library.models.moss_image.math import (
    _attention_heads,
    _Block,
    _modulate,
    _module_dtype,
    _residual,
    _situ,
    fused_situ_glu,
    norm_fusion_enabled,
    situ_fusion_enabled,
)


def _flash_backend():
    """Return ``(fwd, bwd)`` from ``flash_attn`` if available.

    Supports both ``flash_attn >= 2.7`` (``_wrapped_flash_attn_*``) and
    ``flash_attn 2.6.x`` on ROCm/DTK (``_flash_attn_*`` returning 8 values and
    taking a 2-tuple ``window_size``).
    """
    from flash_attn import flash_attn_interface as fai

    if hasattr(fai, "_wrapped_flash_attn_forward") and hasattr(fai, "_wrapped_flash_attn_backward"):
        return fai._wrapped_flash_attn_forward, fai._wrapped_flash_attn_backward

    raw_fwd = fai._flash_attn_forward
    raw_bwd = fai._flash_attn_backward

    def _fwd_compat(
        q, k, v, dropout_p, softmax_scale,
        causal=False, window_size_left=-1, window_size_right=-1,
        softcap=0.0, alibi_slopes=None, return_softmax=False,
    ):
        out, _q, _k, _v, _out_pad, softmax_lse, s_dmask, rng_state = raw_fwd(
            q, k, v, dropout_p, softmax_scale,
            causal, (window_size_left, window_size_right),
            softcap, alibi_slopes, return_softmax,
        )
        return out, softmax_lse, s_dmask, rng_state

    def _bwd_compat(
        dout, q, k, v, out, softmax_lse, dq, dk, dv,
        dropout_p, softmax_scale, causal=False,
        window_size_left=-1, window_size_right=-1,
        softcap=0.0, alibi_slopes=None, deterministic=False, rng_state=None,
    ):
        return raw_bwd(
            dout, q, k, v, out, softmax_lse, dq, dk, dv,
            dropout_p, softmax_scale, causal,
            (window_size_left, window_size_right),
            softcap, alibi_slopes, deterministic, rng_state=rng_state,
        )

    return _fwd_compat, _bwd_compat


def _qtip_base(module: nn.Module) -> nn.Module | None:
    """Resolve QTIP metadata without bypassing LoRA when calling the projection."""
    if getattr(module, "_is_qtip_jetfire_linear", False):
        return module
    try:
        owner = getattr(vars(module).get("forward"), "__self__", module)
        refs = getattr(owner, "org_module_ref", ())
        return refs[0] if refs and getattr(refs[0], "_is_qtip_jetfire_linear", False) else None
    except ReferenceError:
        return None


def _projection_dtype(block: _Block) -> torch.dtype:
    q = block.proj["q"]
    return _module_dtype(_qtip_base(q) or q)


def _project_qkv(
    block: _Block, y: torch.Tensor | tuple[torch.Tensor, ...], *, normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    projections = tuple(block.proj[name] for name in ("q", "k", "v"))
    if (
        isinstance(y, tuple)
        or getattr(block, "_jetfire_fused_enabled", False)
        or getattr(block, "_qtip_shared_disabled", False)
        or sum(_qtip_base(m) is not None for m in projections) < 2
    ):
        return block._qkv(y, normalize=normalize)
    try:
        from library.quantization.qtip_jetfire_shared import project_qtip_shared_input
    except ImportError as exc:
        if exc.name != "library.quantization.qtip_jetfire_shared":
            raise
        return block._qkv(y, normalize=normalize)

    # Keep BF16 consumers and LoRA in the original order. Normalize raw Q/K before RoPE.
    q, k, v = project_qtip_shared_input(projections, y)
    if normalize:
        q = block.q_norm(q.unflatten(-1, (block.heads, -1))).flatten(2)
        k = block.k_norm(k.unflatten(-1, (block.heads, -1))).flatten(2)
    return q, k, v


def _pre_attn(block, x, rope, modulation, tables, *, use_flash: bool):
    shift_a, scale_a, _, _, _, _ = modulation.unbind(1)
    dtype = _projection_dtype(block)
    fused = getattr(block, "_jetfire_fused_enabled", False)
    use_norm = norm_fusion_enabled()
    if fused and getattr(block, "_jetfire_qkv_ok", False):
        from library.quantization.jetfire_fused_wiring import moss_norm

        y = moss_norm(block, x, block.norm1, scale_a, shift_a, dtype, None, "qkv")
    else:
        y = _modulate(block.norm1, x, scale_a, shift_a, dtype, use_norm, None, None)
    q, k, v = _project_qkv(block, y, normalize=False)
    return _attention_heads(
        q, k, v, rope, block.heads, tables, use_flash=use_flash, qk_norms=(block.q_norm, block.k_norm),
    )


def _down_replay_options(block):
    """Only bypass an unmodified, resident Jetfire Linear with one bound LoRA."""
    from library.quantization import jetfire_fused_wiring as wiring
    from library.quantization.jetfire_wiring import _make_base_forward

    down = block.proj["ffn_down"]
    chain = getattr(down, "_jetfire_adapters", None)
    if (not getattr(block, "_jetfire_down_ok", False) or not getattr(block, "_jetfire_down_fp", False)
            or type(down) is not nn.Linear or not chain or len(chain) != 1
            or down.weight.requires_grad or (down.bias is not None and down.bias.requires_grad)
            or down._compiled_call_impl is not None or nn.modules.module._has_any_global_hook()
            or wiring._resolve_adapters(down) != chain or getattr(down, "_jetfire_rowwise", False)
            or wiring._has_hooks(chain[0].lora_down) or wiring._has_hooks(chain[0].lora_up)
            or getattr(getattr(down, wiring._SWAP_CODES, None), "_block_swap_placement_active", False)):
        return None
    # Like bind_jetfire_consumers, read the actual packing and backward options
    # from the installed closure. Never infer backward scales or SR from defaults.
    forward = getattr(down, "_jetfire_prequant_fused_lora_forward", None)
    if (not inspect.isfunction(forward) or forward.__code__ not in _make_base_forward.__code__.co_consts
            or forward.__name__ != "prequantized_lora"):
        return None
    return inspect.getclosurevars(forward).nonlocals


class _FrozenTailVJP(torch.autograd.Function):
    """Replay-only gradient edge for x2 + gate * Down. No consumer reads its value."""

    @staticmethod
    def forward(ctx, *inputs):
        from library.quantization.jetfire_triton import _prequantized_lora_setup_context

        *down_inputs, x2, gate, seed = inputs
        _prequantized_lora_setup_context(ctx, down_inputs, None)
        ctx.gate = gate
        ctx.x_dtype, ctx.out_dtype = x2.dtype, down_inputs[0].dtype
        # The incoming gradient already has the output metadata. Reuse its storage
        # only as a target for _grads, without allocating a projection or residual.
        return seed

    @staticmethod
    def backward(ctx, grad_output):
        from library.quantization.jetfire_triton import _lora_fused_autograd

        # _residual_bwd with a frozen sample gate: mul uses FP32 opmath for
        # half inputs and rounds once. Preserve eager promotion for mixed gates.
        branch_dtype = torch.promote_types(ctx.out_dtype, ctx.gate.dtype)
        dout = (grad_output.to(branch_dtype) * ctx.gate[:, None]).to(ctx.out_dtype)
        down_grads = _lora_fused_autograd(ctx, dout)
        # Seed x2 before norm2 contributes, and the carrier before LoRA down.
        return (*down_grads, grad_output.to(ctx.x_dtype), None, None)


def _can_split_ffn_dx(module, block, group):
    chain = getattr(module, "_jetfire_adapters", None)
    return (
        os.environ.get("DRAGON_FUSED_FFN_DX", "1") == "1"
        and not torch.compiler.is_compiling()
        and getattr(block, f"_jetfire_{group}_ok", False)
        and getattr(block, f"_jetfire_{group}_fp", False)
        and type(module) is nn.Linear
        and bool(chain)
        and len(chain) == 1
    )


def _replay_moss_ffn(block, x2, scale, shift, dtype, gate, options, seed):
    """Match moss_ffn up to Down, including LoRA preparation and both dropout draws."""
    from library.quantization import jetfire_fused_wiring as wiring

    up_gate = block.proj["ffn_up_gate"]
    split_mlp = (
        x2.is_cuda and x2.dtype in (torch.float16, torch.bfloat16)
        and not wiring._has_hooks(block.norm2) and _can_split_ffn_dx(up_gate, block, "mlp")
    )
    value = wiring.moss_norm(
        block, x2, block.norm2, scale, shift, dtype, None, "mlp", split_grad=split_mlp,
    )
    if split_mlp and isinstance(value, tuple) and isinstance(value[0], tuple):
        (v_base, v_extra), v_codes, v_scales = value
        combined = wiring._project_prequantized(
            up_gate, v_base, v_codes, v_scales, wiring._consumer_scale_format(up_gate),
            defer_down=False, fanout=iter((v_extra,)),
        )
    else:
        combined = wiring.project(up_gate, value)
    del value
    down = block.proj["ffn_down"]
    split_down = combined.is_cuda and combined.dtype in (torch.float16, torch.bfloat16) and _can_split_ffn_dx(down, block, "down")
    hidden = wiring.fused_situ_glu_quantize_block_int8_2d(
        combined, scale_format=block._jetfire_down_format, write_fp=block._jetfire_down_fp,
        split_grad=split_down,
    )
    if split_down and isinstance(hidden[0], tuple):
        (h_base, h_extra), h_codes, h_scales = hidden
        result = wiring._project_prequantized(
            down, h_base, h_codes, h_scales, wiring._consumer_scale_format(down),
            defer_down=True, fanout=iter((h_extra,)),
        )
    else:
        result = wiring._project_prequantized(down, *hidden, wiring._consumer_scale_format(down), defer_down=True)
    # A rejected epilogue already ran the ordinary projection. Never replay dropout twice.
    if not isinstance(result, tuple):
        return _residual(x2, result, gate, norm_fusion_enabled())
    carrier, codes, scales, fmt, lora_h, lora_w = result
    packed, bias = options["payload"](carrier)
    return _FrozenTailVJP.apply(
        carrier, codes, scales, packed.codes, packed.scales, bias, None, lora_h, lora_w,
        *packed.shape, fmt, packed.scale_format, options["mode"], options["backward_scale_format"],
        options["stochastic_rounding"], x2, gate, seed,
    )


def _post_attn(block, x, attn_flat, modulation, *, replay_grad=None):
    """Return the block output, or just its VJP target when replay_grad is supplied."""
    _, _, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
    dtype = _projection_dtype(block)
    fused = getattr(block, "_jetfire_fused_enabled", False)
    use_norm = norm_fusion_enabled()
    attn_out = block.proj["o"](attn_flat)
    if fused and (getattr(block, "_jetfire_mlp_ok", False) or getattr(block, "_jetfire_down_ok", False)):
        from library.quantization.jetfire_fused_wiring import moss_ffn

        x2 = _residual(x, attn_out, gate_a, use_norm)
        options = _down_replay_options(block) if replay_grad is not None and not gate_f.requires_grad else None
        if options is not None:
            return _replay_moss_ffn(block, x2, scale_f, shift_f, dtype, gate_f, options, replay_grad)
        ffn_out = moss_ffn(block, x2, scale_f, shift_f, dtype, None)
    else:
        x2, y = block._ffn_input(x, attn_out, gate_a, scale_f, shift_f, dtype, use_norm)
        if situ_fusion_enabled():
            ffn_in = fused_situ_glu(block.proj["ffn_up_gate"](y))
        else:
            hidden, gate = block.proj["ffn_up_gate"](y).chunk(2, -1)
            ffn_in = _situ(hidden, gate)
        ffn_out = block.proj["ffn_down"](ffn_in)
    return _residual(x2, ffn_out, gate_f, use_norm)


def _attn_fwd_with_lse(q, k, v, *, mode: str):
    """Run Flash or ATen SDPA forward returning ``(out_blhd, lse, extra, mode)``."""
    if mode == "flash":
        softmax_scale = q.shape[-1] ** -0.5
        fa_fwd, _ = _flash_backend()
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        out, lse, _, rng_state = fa_fwd(
            qc, kc, vc, 0.0, softmax_scale,
            causal=False, window_size_left=-1, window_size_right=-1,
            softcap=0.0, alibi_slopes=None, return_softmax=False,
        )
        return out, lse, rng_state, "flash"
    if mode == "efficient":
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        from .sm75_fa2_fwd import can_use_sm75_fa2_fwd, sm75_fa2_fwd
        if os.environ.get("DRAGON_SM75_FA2_BWD", "1") != "0" and can_use_sm75_fa2_fwd(qc, kc, vc):
            out, lse = sm75_fa2_fwd(qc, kc, vc)
            return out, lse, (None, None), "efficient"
        qh, kh, vh = qc.transpose(1, 2), kc.transpose(1, 2), vc.transpose(1, 2)
        out_h, lse, seed, offset = torch.ops.aten._scaled_dot_product_efficient_attention(
            qh, kh, vh, None, True, 0.0, False,
        )
        # CUTLASS may pad LSE along S. Backward needs the original buffer.
        return out_h.transpose(1, 2).contiguous(), lse, (seed, offset), "efficient"
    qh = q.transpose(1, 2).contiguous()
    kh = k.transpose(1, 2).contiguous()
    vh = v.transpose(1, 2).contiguous()
    out_h, lse, cum_q, cum_k, max_q, max_k, rng_state, unused, _ = (
        torch.ops.aten._scaled_dot_product_flash_attention(qh, kh, vh, 0.0, False)
    )
    return out_h.transpose(1, 2).contiguous(), lse, (cum_q, cum_k, max_q, max_k, rng_state, unused), "sdpa"


def _attn_bwd_with_lse(dout_blhd, q, k, v, out_blhd, lse, extra, mode: str):
    """Compute ``(dq, dk, dv)`` in [B, S, H, D] layout using retained ``(out, lse)``."""
    if mode == "flash":
        softmax_scale = q.shape[-1] ** -0.5
        _, fa_bwd = _flash_backend()
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        dout = dout_blhd.contiguous()
        dq, dk, dv = torch.empty_like(qc), torch.empty_like(kc), torch.empty_like(vc)
        fa_bwd(
            dout, qc, kc, vc, out_blhd, lse, dq, dk, dv,
            0.0, softmax_scale, False, -1, -1, 0.0, None, False, rng_state=extra,
        )
        return dq, dk, dv
    if mode == "efficient":
        seed, offset = extra
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        oc, dc = out_blhd.contiguous(), dout_blhd.contiguous()
        from .sm75_fa2_bwd import can_use_sm75_fa2_bwd, sm75_fa2_bwd
        if can_use_sm75_fa2_bwd(qc, kc, vc, oc, lse, dc):
            return sm75_fa2_bwd(dc, qc, kc, vc, oc, lse)
        if seed is None or offset is None:
            raise RuntimeError(
                "SM75 FA2 forward ran without Philox state; keep DRAGON_SM75_FA2_BWD=1 for backward "
                "or disable DRAGON_SM75_FA2_FWD=0 before forward."
            )
        # PyTorch 2.12 SM75 CUTLASS backward can access invalid memory if oh loses its BSHD strides.
        qh, kh, vh = qc.transpose(1, 2), kc.transpose(1, 2), vc.transpose(1, 2)
        oh, dh = oc.transpose(1, 2), dc.transpose(1, 2)
        dq_h, dk_h, dv_h, _ = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
            dh, qh, kh, vh, None, oh, lse, seed, offset, 0.0, [True, True, True, False], False,
        )
        return dq_h.transpose(1, 2), dk_h.transpose(1, 2), dv_h.transpose(1, 2)
    qh = q.transpose(1, 2).contiguous()
    kh = k.transpose(1, 2).contiguous()
    vh = v.transpose(1, 2).contiguous()
    oh = out_blhd.transpose(1, 2).contiguous()
    dh = dout_blhd.transpose(1, 2).contiguous()
    cum_q, cum_k, max_q, max_k, rng_state, unused = extra
    dq_h, dk_h, dv_h = torch.ops.aten._scaled_dot_product_flash_attention_backward(
        dh, qh, kh, vh, oh, lse, cum_q, cum_k, max_q, max_k, 0.0, False, rng_state, unused,
    )
    return dq_h.transpose(1, 2), dk_h.transpose(1, 2), dv_h.transpose(1, 2)


_ADAPTER_LINKS = (
    "forward",
    "org_forward",
    "_qtip_base_forward",
    "_jetfire_base_forward",
    "_jetfire_fused_lora_forward",
    "_jetfire_adapters",
)


def _iter_attached_trainable_params(mod: nn.Module) -> Iterator[nn.Parameter]:
    """Walk registered children and adapter chains, including patched child forwards."""
    pending: deque[object] = deque([mod])
    seen: set[int] = set()
    while pending:
        obj = pending.popleft()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        try:
            if isinstance(obj, weakref.ReferenceType):
                pending.append(obj())
            elif isinstance(obj, CellType):
                try:
                    pending.append(obj.cell_contents)
                except ValueError:  # Empty closure cell.
                    continue
            elif isinstance(obj, nn.Parameter):
                if obj.requires_grad:
                    yield obj
            elif isinstance(obj, nn.Module):
                pending.extend(obj.parameters(recurse=False))
                pending.extend(obj.children())
                pending.extend(vars(obj).get(name) for name in _ADAPTER_LINKS)
            elif isinstance(obj, (tuple, list)):
                pending.extend(obj)
            elif callable(obj):
                pending.append(getattr(obj, "__self__", None))
                pending.extend(getattr(obj, "__defaults__", None) or ())
                pending.extend((getattr(obj, "__kwdefaults__", None) or {}).values())
                pending.extend(getattr(obj, "__closure__", None) or ())
        except ReferenceError:  # A weak proxy expired.
            continue


def _split_params(block: _Block) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Assign each parameter one input slot, ordered by first use."""
    pre_modules = (block.norm1, block.proj["q"], block.proj["k"], block.proj["v"], block.q_norm, block.k_norm)
    post_modules = (block.norm2, block.proj["o"], block.proj["ffn_up_gate"], block.proj["ffn_down"])
    seen: set[int] = set()

    def collect(modules: tuple[nn.Module, ...]) -> list[nn.Parameter]:
        params = []
        for module in modules:
            for p in _iter_attached_trainable_params(module):
                if id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    return collect(pre_modules), collect(post_modules)


def _grads(
    outputs: tuple[torch.Tensor, ...],
    inputs: tuple[torch.Tensor, ...],
    grad_outputs: tuple[torch.Tensor | None, ...],
) -> tuple[torch.Tensor | None, ...]:
    """Differentiate only connected outputs and restore frozen input slots as None."""
    active = tuple(t for t in inputs if t.requires_grad)
    pairs = [
        (t, g.to(t.dtype))
        for t, g in zip(outputs, grad_outputs, strict=True)
        if t.requires_grad and g is not None
    ]
    if not active or not pairs:
        return (None,) * len(inputs)
    targets, grads = zip(*pairs)
    result = iter(torch.autograd.grad(targets, active, grad_outputs=grads, allow_unused=True))
    return tuple(next(result) if t.requires_grad else None for t in inputs)


def _rng_snapshot(device):
    # LoRA module dropout draws from Python, rank and activation dropout from torch.
    cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return torch.get_rng_state(), cuda, random.getstate()


def _advanced_rng(before, after):
    """Keep only generators that advanced during this part of the forward."""
    cpu, cuda, python = before
    return (
        None if torch.equal(cpu, after[0]) else cpu,
        None if cuda is None or torch.equal(cuda, after[1]) else cuda,
        None if python == after[2] else python,
    )


@contextmanager
def _replay_segment(device, autocast, rng):
    cpu, cuda, python = rng
    fork = nullcontext()
    if cpu is not None or cuda is not None:
        fork = torch.random.fork_rng(devices=[device] if cuda is not None else [])
    enabled, dtype = autocast
    # A cached cast from the no-grad forward must not detach a trainable weight.
    with fork, torch.enable_grad(), torch.autocast(device.type, enabled=enabled, dtype=dtype, cache_enabled=False):
        if cpu is not None:
            torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state(cuda, device)
        if python is None:
            yield
        else:
            current = random.getstate()
            try:
                random.setstate(python)
                yield
            finally:
                random.setstate(current)


class _RetainAttentionBlockFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block, tables, mode, num_pre, x, rope, modulation, *params):
        from networks.lora_modules.base import batch_cast_lora_weights

        use_flash = mode == "flash"
        ctx.autocast = (
            (torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
            if x.is_cuda else (torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu"))
        )
        cast_dtype = _projection_dtype(block)
        before = _rng_snapshot(x.device)
        with batch_cast_lora_weights(block.proj.values(), cast_dtype):
            q, k, v = _pre_attn(block, x, rope, modulation, tables, use_flash=use_flash)
            out_blhd, lse, extra, mode = _attn_fwd_with_lse(q, k, v, mode=mode)
            if out_blhd.dtype != q.dtype or lse.dtype != torch.float32:
                raise RuntimeError(
                    f"MOSS retain_attention expected output {q.dtype} and LSE torch.float32, "
                    f"got {out_blhd.dtype} and {lse.dtype}"
                )
            del q, k, v
            # Recompute in reverse order. Attention itself has dropout=0.
            after_attn = _rng_snapshot(x.device)
            ctx.pre_rng = _advanced_rng(before, after_attn)
            y = _post_attn(block, x, out_blhd.flatten(2), modulation)
            ctx.post_rng = _advanced_rng(after_attn, _rng_snapshot(x.device))
        ctx.block = block
        # Rebuild differentiable tables from the detached RoPE leaf during recomputation.
        ctx.tables = None if rope.requires_grad else tables
        ctx.use_flash = use_flash
        ctx.num_pre = num_pre
        ctx.num_params = len(params)
        ctx.param_ids = tuple(map(id, params))
        ctx.attn_mode = mode
        ctx.extra = extra
        ctx.save_for_backward(x, rope, modulation, out_blhd, lse)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        try:
            # Only the replayed forwards use AMP. Nested autograd.grad must not
            # downcast the backward matmuls under a caller's ambient autocast.
            with torch.autocast(grad_output.device.type, enabled=False):
                return _RetainAttentionBlockFn._backward(ctx, grad_output)
        finally:
            # Match the engine's saved-tensor lifetime, including repeated
            # first-order grad/backward calls with retain_graph=True.
            if not torch._C._autograd._get_current_graph_task_keep_graph():
                ctx.block = ctx.tables = ctx.extra = ctx.param_ids = None
                ctx.pre_rng = ctx.post_rng = None

    @staticmethod
    def _backward(ctx, grad_output):
        x, rope, modulation, out_blhd, lse = ctx.saved_tensors
        block = ctx.block
        pre, post = _split_params(block)
        params = (*pre, *post)
        if (
            len(params) != ctx.num_params
            or len(pre) != ctx.num_pre
            or tuple(map(id, params)) != ctx.param_ids
        ):
            raise RuntimeError(
                "MOSS retain_attention trainable parameter mismatch between forward and backward "
                f"(count {ctx.num_params} -> {len(params)}, pre {ctx.num_pre} -> {len(pre)}). "
                "Keep parameter identities, order and requires_grad unchanged."
            )
        need_x, need_rope, need_mod = ctx.needs_input_grad[4:7]
        x = x.detach().requires_grad_(need_x)
        rope = rope.detach().requires_grad_(need_rope)
        modulation = modulation.detach().requires_grad_(need_mod)
        need_pre = need_x or need_rope or need_mod or bool(pre)

        # Include pre slots here too: a tied parameter can contribute on both sides.
        from networks.lora_modules.base import batch_cast_lora_weights

        attn_flat = out_blhd.detach().flatten(2).requires_grad_(need_pre)
        with batch_cast_lora_weights(block.proj.values(), _projection_dtype(block)):
            with _replay_segment(x.device, ctx.autocast, ctx.post_rng):
                y = _post_attn(block, x, attn_flat, modulation, replay_grad=grad_output)
            d_attn_flat, dx, dmod, *pgrads = _grads((y,), (attn_flat, x, modulation, *params), (grad_output,))
            del y, attn_flat

            drope = None
            if d_attn_flat is not None:
                with _replay_segment(x.device, ctx.autocast, ctx.pre_rng):
                    qkv = _pre_attn(block, x, rope, modulation, ctx.tables, use_flash=ctx.use_flash)
                d_qkv = _attn_bwd_with_lse(
                    d_attn_flat.reshape_as(out_blhd).contiguous(),
                    *qkv,
                    out_blhd,
                    lse,
                    ctx.extra,
                    ctx.attn_mode,
                )
                # Seed the residual contribution first, as in eager autograd. Adding it
                # after RMSNorm's two x branches would change BF16 rounding.
                dx, drope, dmod, *pre_grads = _grads(
                    (x, modulation, *pre, *qkv),
                    (x, rope, modulation, *pre),
                    (dx, dmod, *pgrads[: ctx.num_pre], *d_qkv),
                )
                pgrads[: ctx.num_pre] = pre_grads
        return (None, None, None, None, dx, drope, dmod, *pgrads)


def run_retained_attention_block(block, x, rope, modulation, tables=None):
    """Run ``block`` retaining only ``(x, rope, modulation, attn_out, lse)`` for backward."""
    if not torch.is_grad_enabled():
        return block._forward(x, rope, modulation, tables)
    pre_params, post_params = _split_params(block)
    if not (pre_params or post_params or x.requires_grad or rope.requires_grad or modulation.requires_grad):
        return block._forward(x, rope, modulation, tables)
    mode = {"flash": "flash", "mem_efficient": "efficient"}.get(block.attn_mode, "sdpa")
    return _RetainAttentionBlockFn.apply(
        block, tables, mode, len(pre_params),
        x, rope, modulation, *pre_params, *post_params,
    )
