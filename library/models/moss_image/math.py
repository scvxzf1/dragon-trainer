# SPDX-License-Identifier: Apache-2.0
# Adapted from MOSS-Image-SFT/pipeline_moss_image.py, HF revision
# daf706d2e1c7a6369c17b6d1658671aee6db1ebe (Apache-2.0).
"""Official MOSS normalization, SiTU, RoPE, and transformer blocks."""
import os
import warnings
from contextlib import nullcontext

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from networks import attention_dispatch

from library.ops import (
    extract_lora_adapters,
    fused_qknorm_rope_cos_sin,
    fused_residual_gate,
    fused_residual_gate_norm_mod,
    fused_rmsnorm,
    pack_frozen_linears,
    pack_fusion_enabled,
    rope_fusion_enabled,
)
from library.runtime.device_backend import is_rocm_backend

from .triton_ops import (
    build_span_sample_ids,
    fast_rms_norm,
    fused_rms_norm_mod,
    fused_situ_glu,
    norm_fusion_enabled,
    situ_fusion_enabled,
)


def _module_dtype(module):
    return getattr(module, "compute_dtype", None) or module.weight.dtype


def _has_jetfire_projection(modules) -> bool:
    return any(
        hasattr(module, "_jetfire_base_forward") or hasattr(module, "forward_prequantized")
        for module in modules
    )


_RMS_EPS = 1e-6


class _RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        if x.is_cuda and norm_fusion_enabled():
            with torch.autocast("cuda", enabled=False):
                # Native fast_rms_norm casts W to X's dtype, including dW.
                # Triton keeps X/Y in low precision and reduces dW in FP32.
                if self.weight.dtype == torch.float32 and x.dtype in (torch.float16, torch.bfloat16):
                    return fused_rmsnorm(x, self.weight, _RMS_EPS)
                return fast_rms_norm(x, self.weight, _RMS_EPS)
        values = x.float()
        y = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + _RMS_EPS)
        if self.weight.dtype == torch.float32:
            return (y * self.weight).to(x.dtype)
        return y.to(x.dtype) * self.weight.to(x.dtype)


def _situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def _validate_skip_layers(layers, depth, name='skip_layers'):
    layers = () if layers is None else tuple(layers)
    if any(type(index) is not int or not 0 <= index < depth for index in layers):
        raise ValueError(f'{name} must contain integer block indices in [0, {depth}).')
    return frozenset(layers)


def time_sinusoid(times, freq_dim: int, device) -> torch.Tensor:
    """Training time path: float64 sinusoid, float32 into the MLP.

    Single authority for the production forward and the PP stages, so a PP
    stage cannot re-derive the precision chain (dit.py: fp64 phase, fp32
    embedding into ``time_embedding``).
    """
    times = torch.as_tensor(times, device=device, dtype=torch.float32).reshape(-1)
    half = freq_dim // 2
    freq = 10000 ** (-torch.arange(half, device=times.device, dtype=torch.float64) / half)
    phase = times.double()[:, None] * freq
    return torch.cat((phase.cos(), phase.sin()), -1).float()


def _rope_tables(rope):
    # MOSS uses split-half RoPE. Expand once for both Q/K and every layer
    # sharing the same sequence, including checkpoint recomputation.
    sin, cos = rope.chunk(2, -1)
    return torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)


def _rotate(x, rope, tables=None):
    cos, sin = _rope_tables(rope) if tables is None else tables
    a, b = x.chunk(2, -1)
    return x * cos.unsqueeze(-2) + torch.cat((-b, a), -1) * sin.unsqueeze(-2)


def _attention_heads(q, k, v, rope, heads, tables=None, *, use_flash=False, qk_norms=None):
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    if use_flash:
        if not (q.device == k.device == v.device == rope.device):
            raise ValueError('MOSS flash attention requires Q/K/V and RoPE on the same device.')
        # RoPE outputs are cast to V's dtype below, before either Flash entry point.
        _check_flash(shape[-1], v)
    q, k = q.reshape(shape), k.reshape(shape)
    if tables is None:
        tables = _rope_tables(rope)
    fuse_rope = rope_fusion_enabled() and not rope.requires_grad
    # Both eager and retained blocks pass raw projections and normalize here once.
    # Callers with already normalized Q/K omit qk_norms.
    q_weight = k_weight = None
    if qk_norms is not None:
        q_norm, k_norm = qk_norms
        if fuse_rope and _plain_norm(q_norm) and _plain_norm(k_norm):
            q_weight, k_weight = q_norm.weight, k_norm.weight
        else:
            q, k = q_norm(q), k_norm(k)
            if q.dtype != k.dtype:
                # A hook can promote just one side. Round both only after rotation.
                q, k = q.float(), k.float()
    if fuse_rope:
        q, k = fused_qknorm_rope_cos_sin(
            q, k, *tables, q_weight=q_weight, k_weight=k_weight,
            eps=_RMS_EPS, interleaved=False, layout="bshd",
        )
    else:
        q = _rotate(q, rope, tables)
        k = _rotate(k, rope, tables)
    return q.to(v.dtype), k.to(v.dtype), v.reshape(shape)


def _check_flash(head_dim, tensor=None):
    if attention_dispatch.flash_attn_varlen_func is None:
        raise RuntimeError('MOSS flash attention requires flash_attn_varlen_func.')
    if head_dim > 256:
        raise ValueError(f'MOSS flash attention requires head_dim <= 256, got {head_dim}.')
    if tensor is not None and (
        tensor.dtype not in (torch.bfloat16, torch.float16)
        or not tensor.is_cuda
        or not attention_dispatch.flash_attn_available_for_tensor(tensor)
    ):
        raise RuntimeError(
            f'MOSS flash attention requires supported CUDA bf16/fp16 tensors, got {tensor.device} {tensor.dtype}.'
        )


def _attention(q, k, v, rope, heads, tables=None, *, use_flash=False, attn_mode='torch', qk_norms=None):
    q, k, v = _attention_heads(q, k, v, rope, heads, tables, use_flash=use_flash, qk_norms=qk_norms)
    if use_flash:
        return attention_dispatch.dispatch_attention(
            q.contiguous(), k.contiguous(), v.contiguous(), attention_dispatch.AttentionParams(attn_mode='flash')
        )
    if attn_mode == 'mem_efficient':
        return attention_dispatch.dispatch_attention(
            q, k, v, attention_dispatch.AttentionParams(attn_mode='mem_efficient')
        )
    return attention_dispatch.dispatch_attention(q, k, v)


def _flash_seqlens(spans, total, device):
    offsets = [0]
    longest = 0
    for start, end in spans:
        if type(start) is not int or type(end) is not int or start != offsets[-1] or end <= start:
            raise ValueError('MOSS flash spans must be contiguous, non-empty integer ranges starting at zero.')
        offsets.append(end)
        longest = max(longest, end - start)
    if not longest or offsets[-1] != total:
        raise ValueError('MOSS flash spans must cover the entire packed sequence.')
    return torch.tensor(offsets, dtype=torch.int32, device=device), longest


def _attention_packed(q, k, v, rope, heads, spans, tables=None, *, use_flash=False, attn_mode='torch', qk_norms=None):
    # Keep BLHD until dispatch and concatenate its flattened outputs directly.
    # Each sample attends only to its own image and true-length text tokens.
    q, k, v = _attention_heads(q, k, v, rope, heads, tables, use_flash=use_flash, qk_norms=qk_norms)
    if use_flash:
        batch, total, _, head_dim = q.shape
        if batch != 1:
            raise ValueError('MOSS packed flash attention requires a single packed sequence.')
        cu, longest = _flash_seqlens(spans, total, q.device)
        out = attention_dispatch.flash_attn_varlen_func(
            q.squeeze(0).contiguous(), k.squeeze(0).contiguous(), v.squeeze(0).contiguous(),
            cu, cu, longest, longest, 0.0, softmax_scale=None,
        )
        return out.reshape(1, total, heads * head_dim)
    params = attention_dispatch.AttentionParams(attn_mode='mem_efficient') if attn_mode == 'mem_efficient' else None
    return torch.cat([
        attention_dispatch.dispatch_attention(q[:, start:end], k[:, start:end], v[:, start:end], params)
        for start, end in spans
    ], dim=1)


def _residual(x, out, gate, use_norm, spans=None, sample_ids=None):
    if use_norm and x.dtype == out.dtype == gate.dtype:
        return fused_residual_gate(x, out, gate, sample_ids=sample_ids)
    if spans is None:
        return x + out * gate[:, None]
    return x + torch.cat(
        [out[:, start:end] * gate[index : index + 1, None] for index, (start, end) in enumerate(spans)],
        dim=1,
    )


def _plain_norm(norm):
    return (type(norm) is _RMSNorm and "forward" not in vars(norm) and not norm._modules
            and not norm._forward_hooks and not norm._forward_pre_hooks
            and not norm._backward_hooks and not norm._backward_pre_hooks)


def _modulate(norm, x, scale, shift, dtype, use_norm, spans, sample_ids):
    if use_norm and _plain_norm(norm):
        return fused_rms_norm_mod(x, norm.weight, scale, shift, dtype, sample_ids=sample_ids)
    normalized = norm(x)
    if spans is None:
        return (normalized * (1 + scale[:, None]) + shift[:, None]).to(dtype)
    return torch.cat([
        normalized[:, start:end] * (1 + scale[index : index + 1, None]) + shift[index : index + 1, None]
        for index, (start, end) in enumerate(spans)
    ], dim=1).to(dtype)


class _TextBlock(nn.Module):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__()
        self.gradient_checkpointing = False
        self.attn_mode = 'torch'
        self.heads = heads
        self.norm1, self.norm2 = _RMSNorm(dim), _RMSNorm(dim)
        self.q_norm, self.k_norm = _RMSNorm(dim // heads), _RMSNorm(dim // heads)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate, self.ffn_up = nn.Linear(dim, ffn_dim), nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def forward(self, x, rope):
        if self.gradient_checkpointing and torch.is_grad_enabled():
            return checkpoint(self._forward, x, rope, use_reentrant=False)
        return self._forward(x, rope)

    def _forward(self, x, rope):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        x = x + self.proj(_attention(
            q, k, v, rope, self.heads, use_flash=self.attn_mode == 'flash',
            attn_mode=self.attn_mode, qk_norms=(self.q_norm, self.k_norm),
        ))
        y = self.norm2(x)
        ffn_pair = (self.ffn_up, self.ffn_gate)
        if _has_jetfire_projection(ffn_pair):
            from library.quantization.jetfire_fused_wiring import project_shared_input
            up, gate = project_shared_input(ffn_pair, y)
        else:
            up, gate = self.ffn_up(y), self.ffn_gate(y)
        return x + self.ffn_down(_situ(up, gate))


class _TextProjection(nn.Module):
    def __init__(self, text_dim, dim, ffn_dim, heads):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([_TextBlock(dim, ffn_dim, heads) for _ in range(2)])

    def forward(self, x, rope):
        x = self.proj(x.to(_module_dtype(self.proj)))
        for block in self.blocks:
            x = block(x, rope)
        return x


class _Block(nn.Module):
    def __init__(self, dim, ffn_dim, heads):
        super().__init__()
        self.gradient_checkpointing = False
        self.attn_mode = 'torch'
        self.heads = heads
        self.norm1, self.norm2 = _RMSNorm(dim), _RMSNorm(dim)
        self.q_norm, self.k_norm = _RMSNorm(dim // heads), _RMSNorm(dim // heads)
        self.proj = nn.ModuleDict({
            name: nn.Linear(dim, dim, bias=False) for name in ('q', 'k', 'v', 'o')
        })
        self.proj['ffn_up_gate'] = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.proj['ffn_down'] = nn.Linear(ffn_dim, dim, bias=False)
        self._qkv_cache = None
        self._allow_qkv_pack = True

    def _apply(self, fn, recurse=True):
        self._qkv_cache = None
        return super()._apply(fn, recurse=recurse)

    def _packed_qkv(self):
        """Share frozen packed storage with the original, state-dict-visible projections."""
        linears = tuple(self.proj[name] for name in ("q", "k", "v"))
        if any(type(layer) is not nn.Linear or layer.bias is not None or layer.weight.requires_grad
               or layer.weight.is_meta or hasattr(layer, "_jetfire_base_forward")
               for layer in linears):
            return None
        try:
            chains = tuple(extract_lora_adapters(layer) for layer in linears)
        except (TypeError, RuntimeError):
            return None
        pointers = tuple(layer.weight.data_ptr() for layer in linears)
        if self._qkv_cache is not None:
            cached_pointers, cached_chains, packed = self._qkv_cache
            if pointers == cached_pointers and chains == cached_chains:
                return packed
        with torch.inference_mode(False):
            packed = pack_frozen_linears(linears, freeze=False)
        for layer, part in zip(linears, packed.weight.detach().chunk(3)):
            layer.weight.data = part
        self._qkv_cache = tuple(layer.weight.data_ptr() for layer in linears), chains, packed
        return packed

    def forward(self, x, rope, modulation, spans=None, *, tables=None, sample_ids=None):
        if spans is not None:
            if isinstance(rope, tuple):
                return torch.cat(
                    [
                        (
                            checkpoint(
                                self._forward,
                                x[:, s:e],
                                r_i,
                                modulation[i : i + 1],
                                use_reentrant=False,
                            )
                            if self.gradient_checkpointing and torch.is_grad_enabled()
                            else self._forward(x[:, s:e], r_i, modulation[i : i + 1])
                        )
                        for i, ((s, e), r_i) in enumerate(zip(spans, rope))
                    ],
                    dim=1,
                )
            if self.gradient_checkpointing and torch.is_grad_enabled():
                return checkpoint(
                    self._forward_packed, x, rope, modulation, spans, tables, sample_ids, use_reentrant=False
                )
            return self._forward_packed(x, rope, modulation, spans, tables, sample_ids)
        if self.gradient_checkpointing and torch.is_grad_enabled():
            if (
                getattr(self, "retain_attention", False)
                and x.is_cuda
                and x.dtype in (torch.bfloat16, torch.float16)
            ):
                # Retaining LSE in torch mode forces ATen Flash outside sdpa_backend_context.
                if self.attn_mode != "flash" and is_rocm_backend():
                    raise RuntimeError(
                        "MOSS retain_attention on HIP requires attn_mode='flash'. "
                        "For torch SDPA use gradient_checkpointing=True with selective_checkpoint='off'."
                    )
                from .retain_attention import run_retained_attention_block

                return run_retained_attention_block(self, x, rope, modulation, tables)
            return checkpoint(self._forward, x, rope, modulation, tables, use_reentrant=False)
        return self._forward(x, rope, modulation, tables)

    def forward_packed(self, x, rope, modulation, spans):
        return self(x, rope, modulation, spans=spans)

    def _qkv(self, y, *, normalize=True):
        """Return normalized Q/K by default. Pass normalize=False to defer both norms to _attention_heads."""
        projections = (self.proj["q"], self.proj["k"], self.proj["v"])
        if isinstance(y, tuple) or _has_jetfire_projection(projections):
            from library.quantization.jetfire_fused_wiring import project_shared_input
            q, k, v = project_shared_input(projections, y)
        elif y.is_cuda and is_rocm_backend() and any(hasattr(layer, "_bw_i8_backend") for layer in projections):
            from library.quantization._jetfire_hip_ops import bw_qkv_prequant

            # BW has released the original weights, so even a partially packed
            # triplet must call the individual layers instead of _packed_qkv.
            share = all(hasattr(layer, "_bw_i8_backend") for layer in projections)
            with bw_qkv_prequant(y) if share else nullcontext():
                q, k, v = (layer(y) for layer in projections)
        else:
            packed = None
            if self._allow_qkv_pack and not getattr(self, "_jetfire_fused_enabled", False) and pack_fusion_enabled():
                packed = self._packed_qkv()
            q, k, v = packed(y) if packed is not None else (layer(y) for layer in projections)
        if normalize:
            q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
            k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        return q, k, v

    def _ffn_input(self, x, out, gate, scale, shift, dtype, use_norm, spans=None, sample_ids=None):
        jetfire_mlp_fused = (
            getattr(self, "_jetfire_fused_enabled", False)
            and getattr(self, "_jetfire_mlp_ok", True)
        )
        if (use_norm and x.dtype == out.dtype == gate.dtype and _plain_norm(self.norm2)
                and not jetfire_mlp_fused
                and not torch.compiler.is_compiling() and not torch.distributed.is_initialized()):
            return fused_residual_gate_norm_mod(
                x.contiguous(), out.contiguous(), gate.contiguous(),
                self.norm2.weight.contiguous(), scale.contiguous(), shift.contiguous(),
                is_rms=True, out_dtype=dtype, sample_ids=sample_ids, scale_offset=1.0,
            )
        x = _residual(x, out, gate, use_norm, spans, sample_ids)
        return x, _modulate(self.norm2, x, scale, shift, dtype, use_norm, spans, sample_ids)

    def _forward(self, x, rope, modulation, tables=None):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        dtype = _module_dtype(self.proj['q'])
        fused = getattr(self, "_jetfire_fused_enabled", False)
        use_norm = norm_fusion_enabled()
        bw_norm = (
            x.is_cuda and is_rocm_backend() and not fused
            and os.environ.get("DRAGON_BW_HIP_FUSE_NORM_QUANT", "0") == "1"
            and x.dtype == dtype == modulation.dtype == torch.bfloat16
            and not x.is_inference() and not torch.is_inference_mode_enabled()
            and not modulation.requires_grad and _plain_norm(self.norm1) and _plain_norm(self.norm2)
            and not self.norm1.weight.requires_grad and not self.norm2.weight.requires_grad
            and (hasattr(self.proj["q"], "_bw_i8_backend") or hasattr(self.proj["ffn_up_gate"], "_bw_i8_backend"))
        )
        quant = None
        if bw_norm:
            from library.ops.norm_mod import bw_frozen_norm_mod_quant
            from library.quantization._jetfire_hip_ops import shared_bw_prequant

            if all(hasattr(self.proj[name], "_bw_i8_backend") for name in ("q", "k", "v")):
                quant = bw_frozen_norm_mod_quant(x, self.norm1.weight, scale_a, shift_a)
        if quant is not None:
            _, y, q_y, s_y = quant
        elif fused and getattr(self, "_jetfire_qkv_ok", False):
            from library.quantization.jetfire_fused_wiring import moss_norm
            y = moss_norm(self, x, self.norm1, scale_a, shift_a, dtype, None, "qkv")
        else:
            y = _modulate(self.norm1, x, scale_a, shift_a, dtype, use_norm, None, None)
        if quant is not None:
            with shared_bw_prequant(y, q_y, s_y):
                q, k, v = self._qkv(y, normalize=False)
            del quant, q_y, s_y
        else:
            q, k, v = self._qkv(y, normalize=False)
        attn_out = self.proj['o'](_attention(
            q, k, v, rope, self.heads, tables, use_flash=self.attn_mode == 'flash',
            attn_mode=self.attn_mode, qk_norms=(self.q_norm, self.k_norm),
        ))
        if fused and (getattr(self, "_jetfire_mlp_ok", False) or getattr(self, "_jetfire_down_ok", False)):
            from library.quantization.jetfire_fused_wiring import moss_ffn
            x = _residual(x, attn_out, gate_a, use_norm)
            del y, q, k, v, attn_out
            ffn_out = moss_ffn(self, x, scale_f, shift_f, dtype, None)
        else:
            up_gate = self.proj['ffn_up_gate']
            quant = None
            if bw_norm and hasattr(up_gate, "_bw_i8_backend"):
                quant = bw_frozen_norm_mod_quant(
                    x, self.norm2.weight, scale_f, shift_f, out=attn_out, gate=gate_a,
                )
            if quant is not None:
                x, y, q_y, s_y = quant
                with shared_bw_prequant(y, q_y, s_y):
                    combined = up_gate(y)
                del quant, q_y, s_y
            else:
                x, y = self._ffn_input(x, attn_out, gate_a, scale_f, shift_f, dtype, use_norm)
                combined = up_gate(y)
            down = self.proj['ffn_down']
            use_situ = situ_fusion_enabled()
            quant = None
            if (
                use_situ and x.is_cuda and os.environ.get("DRAGON_BW_HIP_FUSE_SITU_QUANT", "0") == "1"
                and is_rocm_backend() and hasattr(down, "_bw_i8_backend")
                and combined.is_cuda and combined.dtype == torch.bfloat16
                and combined.is_contiguous() and not combined.is_neg()
                and not combined.is_inference() and not torch.is_inference_mode_enabled()
                # _bw_fwd_2d consumes rowwise codes only for M >= 17 and aligned K, N.
                and combined.ndim in (2, 3) and combined.shape[-1] > 0
                and combined.shape[-1] % 16 == 0 and down.out_features % 8 == 0
                and combined.numel() // combined.shape[-1] >= 17
            ):
                try:
                    from library.ops.bw_hip_situ_quant import bw_fused_situ_glu_quant
                    from library.quantization._jetfire_hip_ops import shared_bw_prequant

                    quant = bw_fused_situ_glu_quant(combined)
                except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
                    warnings.warn(f"BW SiTU quant unavailable, using fused SiTU-GLU: {exc}", RuntimeWarning)
            if quant is not None:
                ffn_in, q_y, s_y = quant
            elif use_situ:
                ffn_in = fused_situ_glu(combined)
            else:
                hidden, gate = combined.chunk(2, -1)
                ffn_in = _situ(hidden, gate)
            del combined
            if quant is not None:
                with shared_bw_prequant(ffn_in, q_y, s_y):
                    ffn_out = down(ffn_in)
                del quant, q_y, s_y
            else:
                ffn_out = down(ffn_in)
        return _residual(x, ffn_out, gate_f, use_norm)

    def _forward_packed(self, x, rope, modulation, spans, tables=None, sample_ids=None):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        dtype = _module_dtype(self.proj['q'])
        fused = getattr(self, "_jetfire_fused_enabled", False)
        use_norm = norm_fusion_enabled()
        if sample_ids is None and (use_norm or fused):
            sample_ids = build_span_sample_ids(spans, x.device)
        if fused and getattr(self, "_jetfire_qkv_ok", False):
            from library.quantization.jetfire_fused_wiring import moss_norm
            y = moss_norm(self, x, self.norm1, scale_a, shift_a, dtype, sample_ids, "qkv")
        else:
            y = _modulate(self.norm1, x, scale_a, shift_a, dtype, use_norm, spans, sample_ids)
        q, k, v = self._qkv(y, normalize=False)
        attn_out = _attention_packed(
            q, k, v, rope, self.heads, spans, tables, use_flash=self.attn_mode == 'flash',
            attn_mode=self.attn_mode, qk_norms=(self.q_norm, self.k_norm),
        )
        proj_o = self.proj['o'](attn_out)
        if fused and (getattr(self, "_jetfire_mlp_ok", False) or getattr(self, "_jetfire_down_ok", False)):
            from library.quantization.jetfire_fused_wiring import moss_ffn
            x = _residual(x, proj_o, gate_a, use_norm, spans, sample_ids)
            del y, q, k, v, attn_out, proj_o
            ffn_out = moss_ffn(self, x, scale_f, shift_f, dtype, sample_ids)
        else:
            x, y = self._ffn_input(x, proj_o, gate_a, scale_f, shift_f, dtype, use_norm, spans, sample_ids)
            if situ_fusion_enabled():
                ffn_in = fused_situ_glu(self.proj['ffn_up_gate'](y))
            else:
                hidden, gate = self.proj['ffn_up_gate'](y).chunk(2, -1)
                ffn_in = _situ(hidden, gate)
            ffn_out = self.proj['ffn_down'](ffn_in)
        return _residual(x, ffn_out, gate_f, use_norm, spans, sample_ids)


def run_moss_block_sequence(
    layers,
    samples: list[torch.Tensor],
    ropes: list[torch.Tensor],
    modulation: torch.Tensor,
    *,
    skip_layers=frozenset(),
    offloader=None,
    blocks_to_swap: int = 0,
) -> list[torch.Tensor]:
    """Run ``layers`` outer-most over ``samples`` (unlocks ``batch > 1`` swap & GPU GEMM fusion)."""
    batch = len(samples)
    if batch == 1:
        x = samples[0]
        rope = ropes[0]
        tables = _rope_tables(rope)
        for layer_index, layer in enumerate(layers):
            if blocks_to_swap:
                offloader.wait_for_block(layer_index)
            if layer_index not in skip_layers:
                x = layer(x, rope, modulation, tables=tables)
            if blocks_to_swap:
                offloader.submit_move_blocks(layers, layer_index)
        return [x]

    if samples[0].device.type != "cuda":
        # Pass a single top-level Tensor ``x_cat`` into ``layer(...)`` so PyTorch's
        # BackwardHook sees a grad-requiring Tensor arg (true post-backward firing)
        # while slicing ``x[:, s:e]`` inside ``forward`` for bitwise-exact CPU math.
        spans_cpu: list[tuple[int, int]] = []
        cursor = 0
        for sample in samples:
            next_cursor = cursor + int(sample.shape[1])
            spans_cpu.append((cursor, next_cursor))
            cursor = next_cursor
        span_tuple = tuple(spans_cpu)
        rope_tuple = tuple(ropes)
        x_cat = torch.cat(samples, dim=1)
        for layer_index, layer in enumerate(layers):
            if blocks_to_swap:
                offloader.wait_for_block(layer_index)
            if layer_index not in skip_layers:
                x_cat = layer(x_cat, rope_tuple, modulation, spans=span_tuple)
            if blocks_to_swap:
                offloader.submit_move_blocks(layers, layer_index)
        return [x_cat[:, start:end] for start, end in span_tuple]

    first_len = int(samples[0].shape[1])
    if all(int(sample.shape[1]) == first_len for sample in samples):
        x_batched = torch.cat(samples, dim=0)
        # The text-length cache normally shares one object. Distinct tensors
        # may have different positions or independent gradients, even at equal S.
        rope = ropes[0] if all(r is ropes[0] for r in ropes) else torch.cat(ropes, dim=0)
        tables = _rope_tables(rope)
        for layer_index, layer in enumerate(layers):
            if blocks_to_swap:
                offloader.wait_for_block(layer_index)
            if layer_index not in skip_layers:
                x_batched = layer(x_batched, rope, modulation, tables=tables)
            if blocks_to_swap:
                offloader.submit_move_blocks(layers, layer_index)
        return list(x_batched.split(1, dim=0))

    spans: list[tuple[int, int]] = []
    cursor = 0
    for sample in samples:
        next_cursor = cursor + int(sample.shape[1])
        spans.append((cursor, next_cursor))
        cursor = next_cursor
    span_tuple = tuple(spans)
    x_packed = torch.cat(samples, dim=1)
    rope_packed = torch.cat(ropes, dim=1)
    tables = _rope_tables(rope_packed)
    needs_ids = norm_fusion_enabled() or any(getattr(layer, "_jetfire_fused_enabled", False) for layer in layers)
    sample_ids = build_span_sample_ids(span_tuple, x_packed.device) if needs_ids else None
    for layer_index, layer in enumerate(layers):
        if blocks_to_swap:
            offloader.wait_for_block(layer_index)
        if layer_index not in skip_layers:
            x_packed = layer(
                x_packed, rope_packed, modulation, spans=span_tuple, tables=tables, sample_ids=sample_ids
            )
        if blocks_to_swap:
            offloader.submit_move_blocks(layers, layer_index)
    return [x_packed[:, start:end] for start, end in span_tuple]


class _RoPE(nn.Module):
    def __init__(self, head_dim, base):
        super().__init__()
        self.num_bands = head_dim // 8
        self.base = base
        self.register_buffer('bands', self._default_bands(torch.get_default_device()))

    def _default_bands(self, device):
        if torch.device(device).type == 'meta':
            return torch.empty(self.num_bands, device='meta', dtype=torch.float32)
        # Match training's CPU fp32 construction, including under meta init.
        exponent = torch.arange(self.num_bands, device='cpu', dtype=torch.float32) / self.num_bands
        return (1 / (self.base ** exponent)).to(device)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # .float() cannot recover frequencies already rounded by .to(bf16).
        self.bands = self._default_bands(self.bands.device)
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        # Frequencies are derived constants; retain the key for checkpoint compatibility.
        self.bands = self._default_bands(self.bands.device)

    def forward(self, height, width, text_length, device):
        # Diffusers/Accelerate can install tensors directly, bypassing load hooks.
        if self.bands.dtype != torch.float32:
            self.bands = self._default_bands(device)
        # Coordinates: (r, f, h, w); sequence order is image followed by text.
        h, w = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing='ij')
        image = torch.stack((torch.zeros_like(h), torch.full_like(h, text_length), h, w), -1).flatten(0, 1).float()
        image[:, 2] -= (height - 1) / 2
        image[:, 3] -= (width - 1) / 2
        text = torch.zeros(text_length, 4, device=device, dtype=torch.float32)
        text[:, 1] = torch.arange(text_length, device=device)
        phase = torch.cat((image, text), 0).unsqueeze(-1) * self.bands
        return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)
