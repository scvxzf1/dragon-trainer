"""Krea-2 attention backends shared by training and inference."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from threading import Lock

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint as torch_checkpoint

_PP_SIMPLIFY = os.environ.get("KREA2_PP_SIMPLIFY", "0") == "1"

logger = logging.getLogger(__name__)

KREA2_ATTENTION_MODES = frozenset({"torch", "flash"})

#: 把 SDPA 的 q/k/v 转 fp16 计算，并展开 GQA 成 MHA 形状。
#:
#: sm70 上 bf16 没有任何可用的 SDPA 内核（FLASH/EFFICIENT/CUDNN 全部
#: "No available kernel"，只剩 MATH），而 MATH 的显存是 O(N²)：4864 tokens
#: 单层就要 10 GiB。fp16 同样不行——memory-efficient 内核在
#: ``q_heads != kv_heads``（GQA）时直接回退 MATH。把 kv 显式展开成与 q 同
#: head 数后，fp16 能走 EFFICIENT，4096 tokens 峰值从 7424 MiB 降到 224 MiB。
#:
#: 反向不能裸转 fp16：深层 attention 的上游梯度 dO 是 1e-8 量级（findings §2.1），
#: 直接 ``.to(fp16)`` 会掉进 subnormal 区。SDPA 反向对 dO 严格齐次线性
#: （``SDPA_bwd(Q,K,V, 2^s·dO) = 2^s·(dQ,dK,dV)``），所以用 frexp/ldexp 把 dO
#: 平移到 fp16 正规区再算、出结果后平移回来，数学上无损。
_ATTN_FP16_ENABLED = False

#: 严格模式：强制 EFFICIENT、失败时带完整张量诊断抛错，用于定位静默回退。
_ATTN_STRICT = os.environ.get("K2_ATTN_STRICT") == "1"

_WARNED_SDPA_FALLBACKS: set[str] = set()
_SDPA_WARNING_LOCK = Lock()


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _warn_sdpa_fallback_once(path: str, exc: RuntimeError) -> None:
    with _SDPA_WARNING_LOCK:
        if path in _WARNED_SDPA_FALLBACKS:
            return
        _WARNED_SDPA_FALLBACKS.add(path)
    logger.warning("Krea-2 SDPA fallback %s (%s: %s)", path, type(exc).__name__, str(exc))


def _attn_diag(q, k, v, mask, gqa, scale) -> str:
    """收集 SDPA 输入的全部判别性信息，用于定位为何回退 MATH。"""

    def one(name, x):
        if x is None:
            return f"{name}=None"
        return (
            f"{name}: shape={tuple(x.shape)} dtype={x.dtype} "
            f"contig={x.is_contiguous()} stride={x.stride()} "
            f"offset={x.storage_offset()} numel={x.numel()}"
        )

    parts = [one("q", q), one("k", k), one("v", v), one("mask", mask)]
    if mask is not None:
        try:
            parts.append(
                f"mask.sum={int(mask.sum())} any_all_true={bool(mask.all(dim=-1).any())}"
            )
        except Exception:
            logger.debug("attention mask diagnostics unavailable", exc_info=True)
    parts.append(f"gqa={gqa} scale={scale} autocast={torch.is_autocast_enabled()}")
    return "\n  ".join(parts)


def set_krea2_attn_fp16(
    enabled: bool,
    device: torch.device | int | str | None = None,
) -> None:
    """启用 Krea-2 attention 的 fp16 内层 + GQA 展开（sm<80 专用）。"""
    global _ATTN_FP16_ENABLED
    if enabled and torch.cuda.is_available():
        from library.runtime.device_backend import is_rocm_backend

        if is_rocm_backend():
            raise ValueError(
                "Krea-2 attention fp16 路径仅针对 NVIDIA sm<80 设计，不适用于 ROCm/HIP/DTK"
            )
        if device is not None:
            dev = torch.device(device) if not isinstance(device, torch.device) else device
            major = torch.cuda.get_device_capability(dev)[0] if dev.type == "cuda" else 0
        else:
            major = torch.cuda.get_device_capability()[0]
        if major >= 8:
            raise ValueError(
                f"Krea-2 attention fp16 路径只对 sm<80 有收益；当前 sm_{major}0 "
                "有原生 bf16 内核，走默认路径即可"
            )
    _ATTN_FP16_ENABLED = bool(enabled)


def is_krea2_attn_fp16_enabled() -> bool:
    return _ATTN_FP16_ENABLED


class _PreFp16SDPA(torch.autograd.Function):
    """q/k/v 转 fp16；反向把 dq/dk/dv 从缩放空间平移回 bf16。"""

    @staticmethod
    def forward(ctx, q, k, v, state):
        ctx.state = state
        ctx.dtype = q.dtype
        # sm70 的 memory-efficient 内核对非连续输入直接 "No available kernel"
        # 并静默回退 MATH（O(N²) 显存）。RMSNorm/rearrange 之后 v 常常是非连续的，
        # 单次 to(..., memory_format=contiguous_format) 同时完成转精度与连续化。
        return (
            q.to(dtype=torch.float16, memory_format=torch.contiguous_format),
            k.to(dtype=torch.float16, memory_format=torch.contiguous_format),
            v.to(dtype=torch.float16, memory_format=torch.contiguous_format),
        )

    @staticmethod
    def backward(ctx, dq16, dk16, dv16):
        shift = ctx.state.get("shift")
        if shift is None:  # 前向没产生梯度（推理/no_grad）：不做缩放
            return dq16.to(ctx.dtype), dk16.to(ctx.dtype), dv16.to(ctx.dtype), None
        from library.quantization._scaled_cast import scaled_cast

        neg = -shift
        return (
            scaled_cast(dq16, neg, ctx.dtype),
            scaled_cast(dk16, neg, ctx.dtype),
            scaled_cast(dv16, neg, ctx.dtype),
            None,
        )


class _PostFp16SDPA(torch.autograd.Function):
    """SDPA 的 fp16 输出转回 bf16；反向把 dO 平移到 fp16 正规区。"""

    @staticmethod
    def forward(ctx, out16, state, out_dtype):
        ctx.state = state
        return out16.to(out_dtype)

    @staticmethod
    def backward(ctx, grad_out):
        from library.quantization._scaled_cast import scaled_cast

        # dO 是深层 1e-8 量级的 bf16 梯度：裸转 fp16 会 subnormal/归零。
        # 取 amax 的二进制指数做 2 的整数次幂平移，尾数一位不丢。
        exp = torch.frexp(grad_out.abs().max())[1]
        shift = torch.clamp(-exp, min=-126, max=126)
        ctx.state["shift"] = shift
        return scaled_cast(grad_out, shift, torch.float16), None, None


def normalize_krea2_attention_mode(value: object) -> str:
    mode = str(value or "flash").strip().lower().replace("-", "_")
    if mode in {"sdpa", "cudnn", "cudnn_sdpa"}:
        return "torch"
    if mode not in KREA2_ATTENTION_MODES:
        raise ValueError(
            "Krea-2 attn_mode supports only 'torch' (cuDNN SDPA) and "
            f"'flash' (packed FlashAttention varlen); got {value!r}"
        )
    return mode


def validate_krea2_attention_mode(
    mode: object,
    *,
    dtype: torch.dtype | None,
    compile_enabled: bool = False,
    device: torch.device | int | str | None = None,
) -> str:
    """Validate a Krea-2 attention mode before loading the large DiT."""

    normalized = normalize_krea2_attention_mode(mode)
    if normalized == "flash":
        from networks import attention_dispatch

        if dtype not in {torch.float16, torch.bfloat16}:
            raise RuntimeError(
                "Krea-2 attn_mode='flash' requires fp16 or bf16 compute; "
                f"got {dtype}"
            )
        if (
            dtype == torch.bfloat16
            and attention_dispatch.flash_attn_v100_provider
        ):
            raise RuntimeError(
                "Krea-2 attn_mode='flash' is disabled for BF16 outer training "
                "on flash-attention-v100: the FP16 provider bridge can produce "
                "non-finite Q/K gradients on SM70; use attn_mode='torch' instead"
            )
        if not attention_dispatch.flash_attn_supports_outer_dtype(dtype, device=device):
            provider = (
                "flash-attention-v100 (FP16 kernel with BF16 outer bridge)"
                if attention_dispatch.flash_attn_v100_provider
                else "FlashAttention 2"
            )
            raise RuntimeError(
                f"Krea-2 attn_mode='flash' requires {provider} with {dtype} support"
            )
        if compile_enabled:
            # Boolean packing produces a symbolic packed-token length. This is
            # enabled only for a run that explicitly selected the Flash backend.
            torch._dynamo.config.capture_dynamic_output_shape_ops = True

    return normalized


def prepare_krea2_attention(
    model: object,
    mode: object,
    *,
    dtype: torch.dtype | None,
    compile_enabled: bool = False,
    device: torch.device | int | str | None = None,
) -> str:
    """Validate and install a Krea-2 attention mode before optional compile."""

    normalized = validate_krea2_attention_mode(
        mode,
        dtype=dtype,
        compile_enabled=compile_enabled,
        device=device,
    )

    setter = getattr(model, "set_attention_mode", None)
    if not callable(setter):
        raise TypeError("Krea-2 model does not expose set_attention_mode()")
    setter(normalized)
    return normalized


def run_krea2_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mask: Tensor | None = None,
    scale: float | None = None,
    gqa: bool = False,
    mode: str = "torch",
) -> Tensor:
    """Run Krea-2 self-attention with the model's padding-mask contract.

    This is an internal DiT dispatch, not a general masked-attention API.
    The boolean padding mask comes from ``dit._mask``: compact (B,L) validity
    for Flash, or a (B,1,L,L) outer product for SDPA and legacy callers. Causal or arbitrary
    four-dimensional masks are intentionally unsupported by the varlen path.
    """
    if mode == "flash":
        return _flash_varlen_attention(q, k, v, mask=mask, scale=scale)
    if mode != "torch":
        raise RuntimeError(f"unconfigured Krea-2 attention mode: {mode!r}")
    return _cudnn_attention(q, k, v, mask=mask, scale=scale, gqa=gqa)


def _cudnn_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mask: Tensor | None,
    scale: float | None,
    gqa: bool,
) -> Tensor:
    if _ATTN_FP16_ENABLED and q.dtype == torch.bfloat16:
        return _fp16_attention(q, k, v, mask=mask, scale=scale, gqa=gqa)
    from library.runtime.device_backend import is_rocm_backend

    if is_rocm_backend():
        # ROCm/DTK builds do not ship cuDNN attention even when cudnn_sdp_enabled()
        # reports True; go straight to the portable SDPA backend.
        _warn_sdpa_fallback_once(
            "HIP/DTK skip CUDNN_ATTENTION -> EFFICIENT/MATH",
            RuntimeError("cuDNN attention is unavailable on ROCm/HIP"),
        )
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, scale=scale, enable_gqa=gqa
            )
        return rearrange(output, "B H L D -> B L (H D)")
    try:
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, scale=scale, enable_gqa=gqa
            )
    except (RuntimeError, NotImplementedError) as exc:
        if _is_oom(exc):
            raise
        _warn_sdpa_fallback_once("cuDNN -> EFFICIENT/MATH", exc)
        # cuDNN attention is sm80+ only, so a Volta (sm70) run always lands here.
        # An *unconstrained* SDPA on that hardware picks MATH, which materialises
        # the full [H, L, L] score matrix -- at the 4032-token bucket that is
        # ~2.0 GiB per call and it is what made Krea-2 PP=2 OOM on 2x16 GB.
        # EFFICIENT is available there for fp16/fp32 (measured: seq=4608 peak
        # 0.28 GiB vs 3.39 GiB through MATH) but *not* for bf16, where torch
        # requires {Half, Float}.  Listing MATH as the fallback keeps bf16 -- the
        # NF4 compute path -- on exactly the old behaviour while fp16 gets the
        # memory-efficient kernel.
        # EFFICIENT does not implement enable_gqa on this hardware (measured:
        # GQA 48/12 raises "No available kernel", the same shapes expanded to
        # 48/48 go through).  Krea-2 is 48 heads / 12 kv heads, so expand the K/V
        # heads instead of falling all the way back to MATH -- the expansion is a
        # 12->48 repeat (tens of MiB) against the ~2 GiB MATH score matrix.
        # Query-group folding instead of K/V replication.  Krea-2 is 48 q heads /
        # 12 kv heads, and this hardware's EFFICIENT does not implement
        # enable_gqa.  Repeating K/V to 48 heads costs ~53 MB each in forward and
        # another ~106 MB of dK_exp/dV_exp in backward.  Because the mask is a
        # bidirectional padding mask (no causal structure), the four query heads
        # of a group all attend the same K/V, so folding them into the sequence
        # dim is bit-equivalent and 100% copy-free: q.view(B,12,4L,D).
        if gqa and q.shape[1] != k.shape[1]:
            groups = q.shape[1] // k.shape[1]
            b, hk, length, head_dim = k.shape
            # Softmax normalises per *query* row, so every query row still sees
            # the whole K/V: slicing the query sequence is bit-identical.  Doing
            # the fold in one shot materialises a (b, hk, groups*length,
            # head_dim) SDPA output (52 MiB at L=4352) plus
            # mask.repeat(1,1,groups,1) -> (1,1,17408,4352) bool (72 MiB), and
            # the 52 MiB request is what hit the fragmentation wall.
            def _sdpa_chunk(
                q_slice: Tensor, k_t: Tensor, v_t: Tensor, mask_slice: Tensor | None
            ) -> Tensor:
                # The kernel guard must live *inside* this function.  Under
                # torch_checkpoint the backward pass calls it from the autograd
                # engine, long after the enclosing ``with sdpa_kernel(...)``
                # scope has exited -- without the guard the recompute fell back
                # to an unsupported backend and raised
                # "No available kernel. Aborting execution." on sm70.
                chunk_len = int(q_slice.shape[2])
                q_part = q_slice.contiguous().reshape(
                    q_slice.shape[0],
                    k_t.shape[1],
                    groups * chunk_len,
                    head_dim,
                )
                mask_part = (
                    None
                    if mask_slice is None
                    else mask_slice.repeat(1, 1, groups, 1).contiguous()
                )
                with torch.autocast(device_type="cuda", enabled=False), sdpa_kernel(
                    [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
                ):
                    part = F.scaled_dot_product_attention(
                        q_part,
                        k_t,
                        v_t,
                        attn_mask=mask_part,
                        scale=scale,
                        enable_gqa=False,
                    )
                # Restore this chunk's own length -- never the full length.
                return part.reshape(
                    q_slice.shape[0], q.shape[1], chunk_len, head_dim
                )

            # torch_checkpoint is what makes the slicing actually pay off.  The
            # bool mask is not usable directly by the Cutlass efficient kernel:
            # SDPA's C++ preprocess_mask builds a same-shaped fp16 attn_bias and
            # save_for_backward()s it together with q/k/v/out/lse.  Without a
            # checkpoint every chunk's attn_bias stays in the graph --
            # 4352*4352*2 = 36.125 MiB per chunk (the allocator rounds it to the
            # 38.00 MiB request we saw), and 2176*4352*2 = 18.06 MiB with 8
            # chunks (the 20.00 MiB request).  That is also why 8 chunks pushed
            # the total *up*: more live graph nodes.  Wrapping each chunk lets
            # the transient q_part/mask_part/attn_bias be freed before the next
            # one starts.
            chunks = 1 if _PP_SIMPLIFY else (8 if length % 8 == 0 and length >= 4096 else 1)
            step = length // chunks
            use_checkpoint = (not _PP_SIMPLIFY) and torch.is_grad_enabled() and (
                q.requires_grad or k.requires_grad or v.requires_grad
            )
            folded_parts: list[Tensor] = []
            for index in range(chunks):
                lo, hi = index * step, (index + 1) * step
                q_slice = q[:, :, lo:hi, :]
                mask_slice = (
                    mask[..., lo:hi, :]
                    if mask is not None and mask.shape[-2] == length
                    else mask
                )
                if use_checkpoint:
                    part = torch_checkpoint(
                        _sdpa_chunk, q_slice, k, v, mask_slice, use_reentrant=False
                    )
                else:
                    part = _sdpa_chunk(q_slice, k, v, mask_slice)
                folded_parts.append(part)
                del q_slice, mask_slice, part
            # Each part is (B, H, chunk_len, D).  Rebuild the full (B, H, L, D)
            # into a preallocated buffer: torch.cat would hold every chunk *and*
            # the concatenated result at once, and the result alone is
            # 4352 * 6144 * 2 = 51 MiB -- the exact request that failed against
            # 137 MiB of expandable-segment holes.
            if len(folded_parts) == 1:
                output = folded_parts[0]
            else:
                output = torch.empty(
                    b,
                    q.shape[1],
                    length,
                    head_dim,
                    dtype=folded_parts[0].dtype,
                    device=folded_parts[0].device,
                )
                for index, part in enumerate(folded_parts):
                    output[:, :, index * step : (index + 1) * step, :] = part
            del folded_parts
            return rearrange(output, "B H L D -> B L (H D)")
        try:
            with sdpa_kernel(
                [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
            ):
                output = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, scale=scale, enable_gqa=gqa
                )
        except (RuntimeError, NotImplementedError) as fallback_exc:
            if _is_oom(fallback_exc):
                raise
            _warn_sdpa_fallback_once("EFFICIENT/MATH -> default SDPA", fallback_exc)
            output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, scale=scale, enable_gqa=gqa
            )
    return rearrange(output, "B H L D -> B L (H D)")


def _fp16_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mask: Tensor | None,
    scale: float | None,
    gqa: bool,
) -> Tensor:
    """fp16 内层 + GQA 展开 + 反向 frexp/ldexp 缩放。

    sm70 的 memory-efficient 内核对 GQA 直接回退 MATH（O(N²) 显存）。把 kv
    展开成与 q 同 head 数后形状变成 MHA，fp16 就能走 EFFICIENT：4096 tokens
    峰值 7424 MiB -> 224 MiB。展开多花 96 MiB，数学上与 GQA 等价（反向的
    ``repeat_interleave`` 会把梯度 sum 回原 kv head 数）。
    """
    if gqa and q.shape[1] != k.shape[1]:
        group = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        gqa = False
    state: dict = {}
    q16, k16, v16 = _PreFp16SDPA.apply(q, k, v, state)
    # 关键：训练在 torch.autocast(dtype=bfloat16) 里跑，而 sm70 没有 bf16 内核。
    # autocast 会把 SDPA 的调度上下文设成 bf16，EFFICIENT 对 fp16 输入直接
    # "No available kernel" 并静默回退 MATH（4864 tokens 单层 4.23 GiB）。
    # 这段内部计算是纯 fp16 的，必须在 autocast 外执行。
    if _ATTN_STRICT:
        try:
            with torch.autocast(
                device_type="cuda", enabled=False
            ), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                out16 = F.scaled_dot_product_attention(
                    q16, k16, v16, attn_mask=mask, scale=scale, enable_gqa=gqa
                )
        except Exception as exc:
            if _is_oom(exc):
                raise
            raise RuntimeError(
                "K2_ATTN_STRICT: EFFICIENT_ATTENTION unavailable for these inputs\n  "
                + _attn_diag(q16, k16, v16, mask, gqa, scale)
                + f"\n  original: {type(exc).__name__}: {exc}"
            ) from exc
    else:
        with torch.autocast(device_type="cuda", enabled=False), sdpa_kernel(
            [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]
        ):
            out16 = F.scaled_dot_product_attention(
                q16, k16, v16, attn_mask=mask, scale=scale, enable_gqa=gqa
            )
    # Cutlass EFFICIENT_ATTENTION natively emits (B, L, H, D).transpose(1, 2),
    # so transpose(1, 2).reshape(B, L, H*D) is zero-copy before _PostFp16SDPA.
    out16_blhd = out16.transpose(1, 2).reshape(out16.shape[0], out16.shape[2], -1)
    return _PostFp16SDPA.apply(out16_blhd, state, q.dtype)


@torch.compiler.disable(recursive=True)
def _flash_varlen_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mask: Tensor | None,
    scale: float | None,
) -> Tensor:
    """Run dynamic token packing outside compiled checkpointed blocks.

    Boolean masks yield a data-dependent number of indices via ``nonzero``.
    Keep packing and padded-output restoration eager across checkpoint recomputation.
    """
    from networks import attention_dispatch

    _validate_flash_qkv(q, k, v)
    sequence = q.shape[2]
    if not attention_dispatch.flash_attn_supports_outer_dtype(
        q.dtype, device=q.device
    ):
        raise RuntimeError(
            f"Krea-2 FlashAttention does not support Q/K/V dtype {q.dtype}"
        )
    q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
    if mask is not None and mask.ndim == 2:
        output = attention_dispatch._flash_varlen_with_masks(
            q, k, v, query_valid=mask, key_valid=mask,
            softmax_scale=scale, max_seqlen=sequence,
        )
    else:
        output = attention_dispatch.flash_varlen_with_bool_mask(
            q, k, v, mask=mask, softmax_scale=scale, max_seqlen=sequence,
        )
    return output.flatten(2)


def _validate_flash_qkv(q: Tensor, k: Tensor, v: Tensor) -> None:
    tensors = {"q": q, "k": k, "v": v}
    for name, tensor in tensors.items():
        if tensor.ndim != 4:
            raise ValueError(
                f"Krea-2 FlashAttention expects {name} in (B,H,L,D); "
                f"got shape={tuple(tensor.shape)}"
            )
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(
            "Krea-2 FlashAttention requires matching Q/K/V dtypes; "
            f"got q={q.dtype}, k={k.dtype}, v={v.dtype}"
        )
    if q.device != k.device or q.device != v.device:
        raise ValueError("Krea-2 FlashAttention requires Q/K/V on the same device")
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("Krea-2 FlashAttention requires matching Q/K/V batch sizes")
    if q.shape[2:] != k.shape[2:] or q.shape[2:] != v.shape[2:]:
        raise ValueError(
            "Krea-2 FlashAttention requires matching Q/K/V sequence and head dimensions"
        )
    if k.shape[1] != v.shape[1] or k.shape[1] == 0 or q.shape[1] % k.shape[1] != 0:
        raise ValueError(
            "Krea-2 FlashAttention GQA requires equal K/V heads and "
            "Q heads divisible by K/V heads"
        )


__all__ = [
    "KREA2_ATTENTION_MODES",
    "normalize_krea2_attention_mode",
    "prepare_krea2_attention",
    "validate_krea2_attention_mode",
]
