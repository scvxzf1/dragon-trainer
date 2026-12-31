"""Per-head Q/K RMSNorm and rotary embeddings with a single FP32 compute path."""

from __future__ import annotations

import os
import subprocess
import warnings
import weakref

import torch

from library.runtime.device_backend import is_rocm_backend

from .fusion_config import _hip_wave64_enabled

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _load_coeff(table, strides, batch, seq, pair, valid):
        index = batch * strides[0] + seq * strides[1] + pair * strides[2]
        return tl.load(table + index, valid, 0).to(tl.float32)

    @triton.jit
    def _row_base(batch, head, seq, strides):
        return batch * strides[0] + head * strides[1] + seq * strides[2]

    @triton.jit
    def _rope_kernel(
        inputs, weight, coeffs, upstream, output, partials,
        xs, cs, gs, ys, rows, heads, length, eps, offset,
        DIM: tl.constexpr, ROT: tl.constexpr, ADJACENT: tl.constexpr, MATRIX: tl.constexpr, COMPACT: tl.constexpr,
        BACKWARD: tl.constexpr, HEAD_FAST: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_PAIRS: tl.constexpr,
    ):
        group = tl.program_id(0)
        row = group * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]
        pair = tl.arange(0, BLOCK_PAIRS)[None, :].to(tl.int64)
        valid = (row < rows) & (pair < DIM // 2)
        rotate = (row < rows) & (pair < ROT // 2)
        if ADJACENT:
            left, right = pair * 2, pair * 2 + 1
        else:
            left = tl.where(pair < ROT // 2, pair, pair * 2)
            right = tl.where(pair < ROT // 2, pair + ROT // 2, pair * 2 + 1)

        batch = (row // (heads * length)).to(tl.int64)
        if HEAD_FAST:
            head, seq = row % heads, row // heads % length
        else:
            head, seq = row // length % heads, row % length
        head, seq = head.to(tl.int64), seq.to(tl.int64)
        mat00 = _load_coeff(coeffs[0], cs[0], batch, seq, pair, rotate)
        mat01 = _load_coeff(coeffs[1], cs[1], batch, seq, pair, rotate)
        if COMPACT:
            # One cos/sin pair per complex value. Reuse the positive sine before negation.
            mat10, mat11 = mat01, mat00
        else:
            mat10 = _load_coeff(coeffs[2], cs[2], batch, seq, pair, rotate)
            mat11 = _load_coeff(coeffs[3], cs[3], batch, seq, pair, rotate)
        if not MATRIX:
            mat01 = -mat01
        if not BACKWARD or weight is not None:
            base = inputs + _row_base(batch, head, seq, xs)
            first = tl.load(base + left * xs[3], valid, 0).to(tl.float32)
            second = tl.load(base + right * xs[3], valid, 0).to(tl.float32)
        if weight is not None:
            square_sum = tl.sum(first * first + second * second, 1)[:, None]
            inv = tl.rsqrt(tl.where(row < rows, square_sum / DIM + eps, 1.0))
            first, second = first * inv, second * inv
            scale0 = tl.load(weight + left, left < DIM, 0).to(tl.float32) + offset
            scale1 = tl.load(weight + right, right < DIM, 0).to(tl.float32) + offset
            if not BACKWARD:
                first, second = first * scale0, second * scale1

        if BACKWARD:
            grad = upstream + _row_base(batch, head, seq, gs)
            grad0 = tl.load(grad + left * gs[3], valid, 0).to(tl.float32)
            grad1 = tl.load(grad + right * gs[3], valid, 0).to(tl.float32)
            result0 = tl.where(rotate, mat00 * grad0 + mat10 * grad1, grad0)
            result1 = tl.where(rotate, mat01 * grad0 + mat11 * grad1, grad1)
            if weight is not None:
                if partials is not None:
                    dest = partials + group * DIM
                    tl.store(dest + left, tl.sum(result0 * first, 0)[None, :], left < DIM)
                    tl.store(dest + right, tl.sum(result1 * second, 0)[None, :], right < DIM)
                result0, result1 = result0 * scale0, result1 * scale1
                dot = tl.sum(result0 * first + result1 * second, 1)[:, None] / DIM
                result0 = (result0 - first * dot) * inv
                result1 = (result1 - second * dot) * inv
        else:
            result0 = tl.where(rotate, mat00 * first + mat01 * second, first)
            result1 = tl.where(rotate, mat10 * first + mat11 * second, second)

        if output is not None:
            dest_out = output + _row_base(batch, head, seq, ys)
            tl.store(dest_out + left * ys[3], result0, valid)
            tl.store(dest_out + right * ys[3], result1, valid)

    @triton.jit
    def _paired_rope_kernel(
        q, k, DIM: tl.constexpr, ROT: tl.constexpr, BACKWARD: tl.constexpr,
        BLOCK_ROWS: tl.constexpr, BLOCK_PAIRS: tl.constexpr,
    ):
        # Equal-head BSHD split-half RoPE. Each program handles one side, with
        # independent strides for packed projections and upstream gradients.
        if tl.program_id(1) == 0:
            _rope_kernel(*q, DIM, ROT, False, False, False, BACKWARD, True, BLOCK_ROWS, BLOCK_PAIRS)
        else:
            _rope_kernel(*k, DIM, ROT, False, False, False, BACKWARD, True, BLOCK_ROWS, BLOCK_PAIRS)


_BHSD = (0, 1, 2, 3)
_BSHD = (0, 2, 1, 3)
_AXES = {"bhsd": _BHSD, "bshd": _BSHD, "blhd": _BSHD, "sbhd": (1, 2, 0, 3)}
_bw_table_check = None


def _bw_doubled_tables(cos, sin):
    """HIP reads only the first half. General per-channel tables must stay on Triton."""
    global _bw_table_check
    # MOSS shares one pair across all layers. Check equality only once for
    # that pair, without keeping either GPU tensor alive or trusting mutations.
    cached = _bw_table_check
    versioned = not cos.is_inference() and not sin.is_inference()
    if (versioned and cached is not None and cached[0]() is cos and cached[1]() is sin
            and cached[2] == cos._version and cached[3] == sin._version):
        return cached[4]
    if cos.is_cuda and torch.cuda.is_current_stream_capturing():
        return False
    doubled = all(torch.equal(*table.chunk(2, dim=-1)) for table in (cos, sin))
    if versioned:
        _bw_table_check = weakref.ref(cos), weakref.ref(sin), cos._version, sin._version, doubled
    return doubled


def _rope_launch_options(device: torch.device, block_rows: int, block_pairs: int) -> dict[str, int]:
    if not _hip_wave64_enabled(device):
        return {}
    # Aim for four pairs per lane, capping the larger weight-gradient tiles at 256 threads.
    return {"num_warps": max(1, min(4, block_rows * block_pairs // 256))}


def _launch(inputs, weight, coeffs, options, upstream=None, need_input=True, need_weight=False, *, partner=None):
    """Launch one side or two matching sides, each described by (x, weight, grad, need_x, need_w)."""
    eps, offset, adjacent, matrix, axes = options
    batch, heads, length, dim = (inputs.size(axis) for axis in axes)
    rows = batch * heads * length
    block_pairs = triton.next_power_of_2(dim // 2)
    reduce_weight = need_weight or (partner is not None and partner[-1])
    block_rows = max(1, min(32 if reduce_weight else 8, 2048 // block_pairs))
    groups = triton.cdiv(rows, block_rows)
    cs = tuple(table.stride() for table in coeffs)

    def strides(tensor):
        return tuple(tensor.stride(axis) for axis in axes) if tensor is not None else None

    def prepare(x, w, grad, need_x, need_w):
        fmt = torch.preserve_format if matrix else torch.contiguous_format
        output = torch.empty_like(x, memory_format=fmt) if need_x else None
        partials = torch.empty((groups, dim), device=x.device, dtype=torch.float32) if need_w else None
        args = (
            x, w, coeffs, grad, output, partials,
            strides(x), cs, strides(grad), strides(output),
            rows, heads, length, eps, offset,
        )
        return args, (output, partials, w)

    def result(output, partials, w):
        return output, partials.sum(0).to(w.dtype) if partials is not None else None

    args, buffers = prepare(inputs, weight, upstream, need_input, need_weight)
    rot = coeffs[0].size(-1) * 2
    with torch.cuda.device_of(inputs):
        if partner is not None:
            other, other_buffers = prepare(*partner)
            _paired_rope_kernel[(groups, 2)](args, other, dim, rot, upstream is not None, block_rows, block_pairs)
            return *result(*buffers), *result(*other_buffers)
        head_fast = inputs.stride(axes[1]) < inputs.stride(axes[2])
        _rope_kernel[(groups,)](
            *args, dim, rot, adjacent, matrix, len(coeffs) == 2, upstream is not None, head_fast,
            block_rows, block_pairs, **_rope_launch_options(inputs.device, block_rows, block_pairs),
        )
    return result(*buffers)


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, options, *coeffs):
        ctx.save_for_backward(inputs if weight is not None else None, weight, *coeffs)
        ctx.options = options
        return _launch(inputs, weight, coeffs, options)[0]

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return (None,) * len(ctx.needs_input_grad)
        inputs, weight, *coeffs = ctx.saved_tensors
        grad_input, grad_weight = _launch(
            upstream if inputs is None else inputs, weight, tuple(coeffs), ctx.options, upstream,
            *ctx.needs_input_grad[:2],
        )
        return grad_input, grad_weight, None, *(None for _ in coeffs)


class _PairedRotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, qw, k, kw, options, *coeffs):
        ctx.save_for_backward(q, qw, k, kw, *coeffs)
        ctx.options = options
        ctx.set_materialize_grads(False)
        out_q, _, out_k, _ = _launch(q, qw, coeffs, options, partner=(k, kw, None, True, False))
        if not any(ctx.needs_input_grad[:2]):
            ctx.mark_non_differentiable(out_q)
        elif not any(ctx.needs_input_grad[2:4]):
            ctx.mark_non_differentiable(out_k)
        return out_q, out_k

    @staticmethod
    def backward(ctx, dq, dk):
        q, qw, k, kw, *coeffs = ctx.saved_tensors
        needs = ctx.needs_input_grad
        # An unused output has no gradient, including for its norm weight.
        if dq is None and dk is None:
            return (None,) * len(needs)
        if dq is None:
            grads = None, None, *_launch(k, kw, tuple(coeffs), ctx.options, dk, *needs[2:4])
        elif dk is None:
            grads = *_launch(q, qw, tuple(coeffs), ctx.options, dq, *needs[:2]), None, None
        else:
            grads = _launch(q, qw, tuple(coeffs), ctx.options, dq, *needs[:2], partner=(k, kw, dk, *needs[2:4]))
        return *grads, None, None, None, None, None


def _split(values, adjacent):
    if adjacent:
        return values[..., ::2], values[..., 1::2]
    return values.chunk(2, dim=-1)


def _checked_weight(inputs, weight):
    if weight is not None:
        if weight.shape != (inputs.size(-1),) or weight.device != inputs.device or not weight.is_floating_point():
            raise ValueError("norm weights must be floating-point [D] on the input device")
        return weight.contiguous()
    return None


def _apply(inputs, weight, coeffs, eps, offset, adjacent, matrix, axes=_BHSD):
    weight = _checked_weight(inputs, weight)
    if inputs.is_cuda and inputs.numel():
        if triton is None:
            raise RuntimeError("CUDA QK RoPE requires Triton")
        return _Rotary.apply(inputs, weight, (eps, offset, adjacent, matrix, axes), *coeffs)

    values = inputs.permute(axes).float()
    if weight is not None:
        values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
        # Keep the broadcast multiplication and its weight reduction in FP32.
        scale = weight.float()
        values = values * (scale + offset if offset else scale)
    tables = tuple(table[:, None].float() for table in coeffs)
    if len(tables) == 2:
        mat00, mat01 = tables
        mat10, mat11 = mat01, mat00
    else:
        mat00, mat01, mat10, mat11 = tables
    rot_dim = mat00.size(-1) * 2
    first, second = _split(values[..., :rot_dim], adjacent)
    result0 = mat00 * first + (mat01 if matrix else -mat01) * second
    result1 = mat10 * first + mat11 * second
    if adjacent:
        result = torch.stack((result0, result1), -1).flatten(-2)
    else:
        result = torch.cat((result0, result1), -1)
    if rot_dim < values.size(-1):
        result = torch.cat((result, values[..., rot_dim:]), -1)
    restore = tuple(axes.index(axis) for axis in range(4))
    return result.to(inputs.dtype).permute(restore)


def _check_pair(query, key, axes=_BHSD):
    if query.ndim != 4 or key.ndim != 4 or any(query.size(axis) != key.size(axis) for axis in (axes[0], axes[2], 3)):
        raise ValueError("q and k must be rank four with matching batch, sequence and head dimension")
    if not query.size(-1) or query.size(-1) % 2:
        raise ValueError("head dimension must be positive and even")
    if query.device != key.device or query.dtype != key.dtype or not query.is_floating_point():
        raise ValueError("q and k must share a device and floating-point dtype")


def fused_qknorm_rope_2x2(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs: torch.Tensor,
    q_weight: torch.Tensor | None = None,
    k_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate [B, Hq/Hk, L, D] pairs by constant FP32 [B, L, D/2, 2, 2] matrices.

    Each supplied [D] weight enables whole-head RMSNorm with scale weight +
    weight_offset on that side. For Krea-2 pass qnorm.scale, knorm.scale,
    eps=qnorm.eps and weight_offset=1.0. Only the final output is rounded.
    """
    _check_pair(q, k)
    expected = (q.size(0), q.size(2), q.size(3) // 2, 2, 2)
    if freqs.shape != expected or freqs.dtype != torch.float32 or freqs.device != q.device:
        raise ValueError("freqs must be FP32 [B, L, D/2, 2, 2] on the input device")
    freqs = freqs.detach()
    coeffs = tuple(freqs[..., row, col] for row in range(2) for col in range(2))
    return (
        _apply(q, q_weight, coeffs, eps, weight_offset, True, True),
        _apply(k, k_weight, coeffs, eps, weight_offset, True, True),
    )


def _table(values, batch, length):
    values = values.detach()
    if values.ndim == 4:
        if values.shape[:3] == (length, 1, 1):
            values = values[:, 0, 0]
        elif values.size(2) == 1:
            values = values.squeeze(2)
        elif values.size(1) == 1:
            values = values.squeeze(1)
    if values.ndim == 2:
        values = values.unsqueeze(0)
    if values.ndim != 3 or values.size(0) not in (1, batch) or values.size(1) not in (1, length):
        raise ValueError("cos/sin must broadcast to [B, L, width]")
    return values.expand(batch, length, -1)


def fused_qknorm_rope_cos_sin(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_weight: torch.Tensor | None = None,
    k_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    interleaved: bool = False,
    layout: str = "bhsd",
    *,
    out_layout: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate a prefix of Q/K in bhsd, bshd (alias blhd) or sbhd layout, preserving dtype.

    Output follows the input layout unless bshd or bhsd is requested explicitly.
    Constant cos/sin tables accept [L, R], [B, L, R], [B, L, 1, R],
    [B, 1, L, R] or [L, 1, 1, R], with singleton batch allowed. Use [B, 1, R]
    for per-batch constants when B == L to avoid ambiguity with [L, 1, 1, R]. Split-half
    uses R channels (even, <= D), including when R == D/2. Duplicate each
    MOSS half-table with cat((table, table), -1) before calling. For adjacent
    pairs (interleaved=True), R == D/2 means one coefficient per complex pair
    over the whole head. Other widths give per-channel coefficients.
    Each optional weight enables FP32 RMSNorm over all D channels on its side.
    Equal-shaped, weighted split-half BSHD inputs share a CUDA launch. Trainable
    weights additionally reduce per-group FP32 gradients after the backward kernel.
    """
    layout = layout.lower()
    if out_layout not in (None, "bshd", "bhsd"):
        raise ValueError("out_layout must be bshd or bhsd")
    if layout not in _AXES:
        raise ValueError("expected rank-four q and k in bhsd, bshd, blhd or sbhd layout")
    axes = _AXES[layout]
    _check_pair(q, k, axes)
    if any(table.device != q.device or not table.is_floating_point() for table in (cos, sin)):
        raise ValueError("cos and sin must be floating-point tensors on the input device")
    tables = cos, sin
    cos, sin = (_table(table, q.size(axes[0]), q.size(axes[2])) for table in tables)
    width = cos.size(-1)
    compact = interleaved and width * 2 == q.size(-1)
    if width != sin.size(-1) or not 0 < width <= q.size(-1) or (not compact and width % 2):
        raise ValueError("cos/sin widths must match and describe an even rotation dimension <= D")
    # HIP consumes full split-half MOSS tables. A width of 64 here would
    # rotate only a prefix, unlike the compact format of the native kernel.
    if (q.is_cuda and q.dtype == k.dtype == torch.bfloat16 and is_rocm_backend()
            and os.environ.get("DRAGON_BW_HIP_FUSE_ROPE", "0") == "1"
            and layout in ("bshd", "blhd") and not interleaved and q.shape == k.shape
            and q.size(-1) == width == 128 and q.numel()
            and not any(w is not None and w.requires_grad for w in (q_weight, k_weight))
            and _bw_doubled_tables(*tables)):
        variant = os.environ.get("DRAGON_BW_HIP_ROPE_VARIANT", "v2")
        try:
            from .bw_hip_rope import bw_fused_qknorm_rope_cos_sin

            if variant not in ("v2", "v3"):
                raise ValueError(f"Unsupported BW RoPE variant {variant!r}")
            return bw_fused_qknorm_rope_cos_sin(
                q, k, cos, sin, q_weight, k_weight, eps=eps, layout="bshd",
                out_layout=out_layout or "bshd", variant=variant,
            )
        except (ImportError, OSError, RuntimeError, ValueError, AttributeError, subprocess.SubprocessError) as exc:
            warnings.warn(f"BW RoPE {variant} unavailable, falling back to Triton: {exc}", RuntimeWarning)
    if compact:
        coeffs = cos, sin
    else:
        cos0, cos1 = _split(cos, interleaved)
        sin0, sin1 = _split(sin, interleaved)
        coeffs = cos0, sin0, sin1, cos1
    if (q.is_cuda and not is_rocm_backend() and q.numel() and triton is not None
            and axes == _BSHD and not interleaved
            and q.shape == k.shape and q_weight is not None and k_weight is not None):
        options = eps, 0.0, False, False, axes
        result = _PairedRotary.apply(
            q, _checked_weight(q, q_weight), k, _checked_weight(k, k_weight), options, *coeffs,
        )
    else:
        result = (
            _apply(q, q_weight, coeffs, eps, 0.0, interleaved, False, axes),
            _apply(k, k_weight, coeffs, eps, 0.0, interleaved, False, axes),
        )
    if out_layout is not None and _AXES[out_layout] != axes:
        order = tuple(axes[i] for i in _AXES[out_layout])
        return result[0].permute(order).contiguous(), result[1].permute(order).contiguous()
    return result
