# Unified attention function supporting various implementations

import importlib
import warnings
from contextlib import nullcontext
from dataclasses import dataclass, field, replace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from library.runtime import device_backend
from networks._flash_packing import flash_packing

try:
    import flash_attn
    from flash_attn.flash_attn_interface import flash_attn_func, flash_attn_varlen_func
except ImportError:
    flash_attn = None
    flash_attn_varlen_func = None
    flash_attn_func = None

def _is_v100_flash_provider(module, func) -> bool:
    provider_module = getattr(func, "__module__", "")
    doc = getattr(module, "__doc__", None) or ""
    return provider_module.startswith("flash_attn_v100.") or "Tesla V100" in doc


flash_attn_v100_provider = _is_v100_flash_provider(flash_attn, flash_attn_func)
flash_attn_v100_compat_active = False
if flash_attn_v100_provider:
    try:
        from networks.flash_attn_v100_compat import (
            flash_attn_func,
            flash_attn_varlen_func,
        )

        flash_attn_v100_compat_active = True
    except (ImportError, AttributeError) as exc:
        warnings.warn(
            "flash-attention-v100 is installed, but anima_lora could not enable "
            f"its torch.compile compatibility layer: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )

# The V100 fork exposes the public FA2 facade but not all Tri Dao private
# wrappers. Keep those optional so their absence does not disable Flash.
_flash_interface = None
if flash_attn is not None:
    try:
        _flash_interface = importlib.import_module("flash_attn.flash_attn_interface")
    except ImportError:
        pass

flash_attn_hip_compat_active = False
if _flash_interface is not None and not flash_attn_v100_provider and device_backend.is_rocm_backend():
    from networks.flash_attn_hip_compat import wrap_flash_attn_func

    flash_attn_func = wrap_flash_attn_func(_flash_interface)
    flash_attn_hip_compat_active = (
        flash_attn_func is not _flash_interface.flash_attn_func
    )

_flash_attn_forward = getattr(_flash_interface, "_flash_attn_forward", None)
_wrapped_flash_attn_forward = getattr(
    _flash_interface, "_wrapped_flash_attn_forward", None
)
_wrapped_flash_attn_backward = getattr(
    _flash_interface, "_wrapped_flash_attn_backward", None
)

# Flash Attention 4 (flash-attention-sm120) is disabled; see docs/optimizations/fa4.md.
_flash_attn_4_func_raw = None
flash_attn_4_func = None
flash_attn_4_varlen_func = None

try:
    from sageattention import sageattn, sageattn_varlen
except ImportError:
    sageattn_varlen = None
    sageattn = None

try:
    import xformers.ops as xops
except ImportError:
    xops = None

try:
    from torch.nn.attention.flex_attention import create_block_mask
    from torch.nn.attention.flex_attention import flex_attention as _flex_attention

    # Do NOT pre-compile flex_attention here. When blocks are individually
    # compiled (compile_blocks / native-flatten mode), the outer torch.compile
    # already traces into _flex_attention and fuses it.
    # Pre-compiling causes nested compilation which exhausts dynamo's
    # recompile limit (grad_mode guard × mask variants) and falls back to
    # the slow unfused path.
    compiled_flex_attention = _flex_attention

except ImportError:
    compiled_flex_attention = None
    create_block_mask = None


def resolve_sm75_sdpa_mode(attn_mode: str, device: torch.device | None = None) -> str:
    """Opt-in hint for Turing. Only SDPA can check the actual QKV and mask."""
    if attn_mode not in ("torch", "sdpa") or (device is not None and device.type != "cuda"):
        return attn_mode
    try:
        if (
            not device_backend.is_rocm_backend()
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability(device) == (7, 5)
            and hasattr(SDPBackend, "EFFICIENT_ATTENTION")
            and torch.backends.cuda.mem_efficient_sdp_enabled()
        ):
            return "mem_efficient"
    except (AssertionError, RuntimeError, ValueError, AttributeError):
        # Unknown device or a build without this backend. Keep the caller's choice.
        pass
    return attn_mode


def sdpa_backend_context(attn_mode: str | None):
    """Scope an explicitly requested PyTorch SDPA backend to one call."""
    if attn_mode == "mem_efficient" and not hasattr(SDPBackend, "EFFICIENT_ATTENTION"):
        raise RuntimeError("attn_mode='mem_efficient' requires SDPBackend.EFFICIENT_ATTENTION")
    if attn_mode in ("torch", "sdpa", "mem_efficient") and device_backend.is_rocm_backend():
        # DTK may advertise Flash/cuDNN without compiled kernels. Exclude both
        # per call and keep MATH available when efficient SDPA cannot run.
        return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
    if attn_mode == "mem_efficient":
        return sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
    return nullcontext()


def flash_attn_device_supported(
    device: torch.device | int | str | None = None,
) -> bool:
    """Return whether the installed Flash build can run on the target/current GPU.

    An importable provider can still fail at kernel launch on an unsupported
    GPU. For the bundled V100 provider, only Volta (7, 0) (sm_70) is supported.
    With that provider, return False on Turing (sm_75) and Ampere+ (sm_80+) so
    callers can fall back to SDPA. The standard provider requires Ampere or newer.
    """
    if not torch.cuda.is_available():
        return False
    is_hip = device_backend.is_rocm_backend()
    try:
        if device is not None:
            dev = torch.device(device) if not isinstance(device, torch.device) else device
            if dev.type != "cuda":
                return False
            major, minor = torch.cuda.get_device_capability(dev)
        else:
            major, minor = torch.cuda.get_device_capability()
    except (RuntimeError, AssertionError, ValueError):
        return False
    if flash_attn_v100_provider:
        return (not is_hip) and (major, minor) == (7, 0)
    if is_hip:
        return True
    return major >= 8


def flash_attn_available_for_dtype(
    dtype: torch.dtype,
    device: torch.device | int | str | None = None,
) -> bool:
    """Return whether the imported Flash provider supports this dtype here."""
    if flash_attn_func is None or flash_attn_varlen_func is None:
        return False
    if device is None:
        supported = flash_attn_device_supported()
    else:
        try:
            supported = flash_attn_device_supported(device)
        except TypeError:
            supported = flash_attn_device_supported()
    if not supported:
        return False
    if dtype == torch.float16:
        return True
    return dtype == torch.bfloat16 and not flash_attn_v100_provider


_ORIG_FLASH_ATTN_AVAILABLE_FOR_DTYPE = flash_attn_available_for_dtype


def check_flash_attn_for_dtype(
    dtype: torch.dtype,
    device: torch.device | int | str | None = None,
) -> bool:
    """Monkeypatch-friendly dtype+device check for model-load preflight."""
    if flash_attn_available_for_dtype is not _ORIG_FLASH_ATTN_AVAILABLE_FOR_DTYPE:
        return flash_attn_available_for_dtype(dtype)
    return flash_attn_available_for_dtype(dtype, device=device)


def flash_attn_available_for_tensor(tensor: torch.Tensor) -> bool:
    """Check Flash availability against ``tensor.dtype`` and ``tensor.device``."""
    dev = tensor.device if tensor.device.type == "cuda" else None
    return check_flash_attn_for_dtype(tensor.dtype, device=dev)


def flash_attn_supports_outer_dtype(
    dtype: torch.dtype,
    device: torch.device | int | str | None = None,
) -> bool:
    """Check whether Flash can serve an outer model dtype.

    The V100 provider accepts FP16 at its kernel boundary only. Its callers
    may still run BF16 mixed-precision training because the shared dispatch
    casts Q/K/V to FP16 immediately before the kernel and restores the outer
    dtype on return. ``flash_attn_available_for_dtype`` intentionally keeps
    reporting the stricter kernel contract.
    """
    if flash_attn_v100_provider and dtype == torch.bfloat16:
        return check_flash_attn_for_dtype(torch.float16, device=device)
    return check_flash_attn_for_dtype(dtype, device=device)


def _flash_backward_scale(grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Move an outer BF16 gradient into FP16's useful exponent range."""
    max_abs = grad_output.detach().float().abs().amax()
    if not bool(torch.isfinite(max_abs)) or not bool(max_abs):
        scale = torch.ones((), device=grad_output.device, dtype=torch.float32)
        return grad_output.to(dtype=torch.float16), scale
    exponent = torch.frexp(max_abs)[1]
    shift = torch.clamp(-exponent, min=-126, max=126)
    scale = torch.ldexp(
        torch.ones((), device=grad_output.device, dtype=torch.float32), shift
    )
    return (grad_output.float() * scale).to(dtype=torch.float16), scale


_V100_BRIDGE_QK_SCALE = 8.0


def _v100_bridge_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | None]:
    """Keep V100 FP16 QK products small without changing attention logits."""
    factor = _V100_BRIDGE_QK_SCALE
    effective_scale = (
        (q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale)
        * factor
        * factor
    )
    return (
        q.to(torch.float16) / factor,
        k.to(torch.float16) / factor,
        v.to(torch.float16),
        effective_scale,
    )


class _V100Bf16DenseBridge(torch.autograd.Function):
    """Keep V100 Flash's FP16 kernel boundary behind a BF16 autograd API."""

    @staticmethod
    def forward(ctx, q, k, v, dropout_p, softmax_scale):
        ctx.save_for_backward(q, k, v)
        ctx.dropout_p = dropout_p
        ctx.softmax_scale = softmax_scale
        q16, k16, v16, effective_scale = _v100_bridge_qkv(
            q, k, v, softmax_scale
        )
        ctx.qk_scale = _V100_BRIDGE_QK_SCALE
        with torch.no_grad():
            output = flash_attn_func(
                q16,
                k16,
                v16,
                dropout_p,
                softmax_scale=effective_scale,
            )
        return output.to(torch.bfloat16)

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v = ctx.saved_tensors
        with torch.enable_grad():
            q16, k16, v16, effective_scale = _v100_bridge_qkv(
                q.detach(), k.detach(), v.detach(), ctx.softmax_scale
            )
            q16 = q16.requires_grad_(True)
            k16 = k16.requires_grad_(True)
            v16 = v16.requires_grad_(True)
            output = flash_attn_func(
                q16,
                k16,
                v16,
                ctx.dropout_p,
                softmax_scale=effective_scale,
            )
            scaled_grad, scale = _flash_backward_scale(grad_output)
            gradients = torch.autograd.grad(output, (q16, k16, v16), scaled_grad)
        q_grad, k_grad, v_grad = gradients
        factor = ctx.qk_scale
        return (
            q_grad.float().div(scale * factor).to(torch.bfloat16),
            k_grad.float().div(scale * factor).to(torch.bfloat16),
            v_grad.float().div(scale).to(torch.bfloat16),
            None,
            None,
        )


class _V100Bf16VarlenBridge(torch.autograd.Function):
    """Varlen counterpart of ``_V100Bf16DenseBridge``."""

    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale):
        ctx.save_for_backward(q, k, v, cu_q, cu_k)
        ctx.max_q = max_q
        ctx.max_k = max_k
        ctx.softmax_scale = softmax_scale
        q16, k16, v16, effective_scale = _v100_bridge_qkv(
            q, k, v, softmax_scale
        )
        ctx.qk_scale = _V100_BRIDGE_QK_SCALE
        with torch.no_grad():
            output = flash_attn_varlen_func(
                q16,
                k16,
                v16,
                cu_q,
                cu_k,
                max_q,
                max_k,
                softmax_scale=effective_scale,
            )
        return output.to(torch.bfloat16)

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, cu_q, cu_k = ctx.saved_tensors
        with torch.enable_grad():
            q16, k16, v16, effective_scale = _v100_bridge_qkv(
                q.detach(), k.detach(), v.detach(), ctx.softmax_scale
            )
            q16 = q16.requires_grad_(True)
            k16 = k16.requires_grad_(True)
            v16 = v16.requires_grad_(True)
            output = flash_attn_varlen_func(
                q16,
                k16,
                v16,
                cu_q,
                cu_k,
                ctx.max_q,
                ctx.max_k,
                softmax_scale=effective_scale,
            )
            scaled_grad, scale = _flash_backward_scale(grad_output)
            gradients = torch.autograd.grad(output, (q16, k16, v16), scaled_grad)
        q_grad, k_grad, v_grad = gradients
        factor = ctx.qk_scale
        return (
            q_grad.float().div(scale * factor).to(torch.bfloat16),
            k_grad.float().div(scale * factor).to(torch.bfloat16),
            v_grad.float().div(scale).to(torch.bfloat16),
            None,
            None,
            None,
            None,
            None,
        )


def flash_varlen_with_bool_mask(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    max_seqlen: int | None = None,
) -> torch.Tensor:
    """Run Flash varlen attention for padded BLHD tensors.

    Key padding keeps queries dense. Krea's legacy square outer product
    selects the same tokens on both sides. The output retains the padded
    query shape, with invalid queries and their gradients zeroed.
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("Flash varlen expects Q/K in (B,L,H,D)")
    batch, query_length = q.shape[:2]
    key_length = k.shape[1]
    query_valid = None
    if mask is None:
        valid = None
    elif not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise ValueError("Flash varlen requires a boolean key-valid mask")
    elif mask.ndim == 1 and batch == 1 and mask.shape[0] == key_length:
        valid = mask[None, :]
    elif mask.ndim == 2 and tuple(mask.shape) == (batch, key_length):
        valid = mask
    elif mask.ndim == 4 and tuple(mask.shape) == (batch, 1, 1, key_length):
        valid = mask[:, 0, 0]
    elif query_length == key_length and tuple(mask.shape) == (batch, 1, query_length, key_length):
        outer = mask[:, 0]
        valid = outer.diagonal(dim1=-2, dim2=-1)
        query_valid = valid
    else:
        raise ValueError(
            "Flash varlen supports boolean masks shaped (B,K), (B,1,1,K), "
            "or an outer-product (B,1,Q,K); "
            f"got shape={tuple(mask.shape)}"
        )

    return _flash_varlen_with_masks(
        q, k, v, query_valid=query_valid, key_valid=valid,
        softmax_scale=softmax_scale, max_seqlen=max_seqlen,
    )


def _flash_varlen_with_masks(q, k, v, *, query_valid, key_valid, softmax_scale, max_seqlen):
    tensors = {"q": q, "k": k, "v": v}
    for name, tensor in tensors.items():
        if tensor.ndim != 4:
            raise ValueError(
                f"Flash varlen expects {name} in (B,L,H,D); got shape={tuple(tensor.shape)}"
            )
    if q.device != k.device or q.device != v.device:
        raise ValueError("Flash varlen requires Q/K/V on the same device")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(
            "Flash varlen requires matching Q/K/V dtypes; "
            f"got q={q.dtype}, k={k.dtype}, v={v.dtype}"
        )
    if q.shape[0] != k.shape[0] or k.shape[0] != v.shape[0]:
        raise ValueError("Flash varlen requires matching Q/K/V batch sizes")
    if q.shape[-1] != k.shape[-1] or k.shape[-1] != v.shape[-1]:
        raise ValueError("Flash varlen requires matching Q/K/V head dimensions")
    if k.shape[1] != v.shape[1]:
        raise ValueError("Flash varlen requires matching K/V sequence lengths")
    if k.shape[2] != v.shape[2] or not k.shape[2] or not q.shape[2] or q.shape[2] % k.shape[2]:
        raise ValueError(
            "Flash varlen GQA requires equal non-empty K/V heads and positive Q heads divisible by K/V heads"
        )
    batch, query_length = q.shape[:2]
    key_length = k.shape[1]
    outer_dtype = q.dtype
    v100_outer_bf16 = flash_attn_v100_provider and outer_dtype == torch.bfloat16
    available = (
        flash_attn_available_for_dtype(torch.float16, device=q.device)
        if v100_outer_bf16
        else flash_attn_available_for_tensor(q)
    )
    if not available:
        raise RuntimeError(
            f"Flash varlen does not support Q/K/V dtype or device: "
            f"dtype={q.dtype}, device={q.device}"
        )
    if flash_attn_varlen_func is None:
        raise RuntimeError("FlashAttention varlen provider is unavailable")

    keys = flash_packing(k, key_valid)
    if query_valid is key_valid and query_length == key_length:
        queries = keys
    else:
        queries = flash_packing(q, query_valid)
    cu_q, cu_k = queries.cumulative, keys.cumulative
    max_query_length, max_key_length = queries.maximum, keys.maximum
    if max_seqlen is not None:
        if type(max_seqlen) is not int or max_seqlen < max_query_length or max_seqlen < max_key_length:
            raise ValueError(
                f"max_seqlen must be an int covering packed lengths; got {max_seqlen!r}"
            )
        max_query_length = max_key_length = max_seqlen
    q_packed = queries.pack(q)
    k_packed = keys.pack(k)
    v_packed = keys.pack(v)
    if v100_outer_bf16:
        output_packed = _V100Bf16VarlenBridge.apply(
            q_packed,
            k_packed,
            v_packed,
            cu_q,
            cu_k,
            max_query_length,
            max_key_length,
            softmax_scale,
        )
    else:
        output_packed = flash_attn_varlen_func(
            q_packed,
            k_packed,
            v_packed,
            cu_q,
            cu_k,
            max_query_length,
            max_key_length,
            softmax_scale=softmax_scale,
        )
    return queries.unpack(output_packed, batch, query_length)


_FLASH_HALF_DTYPES = (torch.float16, torch.bfloat16)
_SM75_FA2_MODES = ("torch", "sdpa", "mem_efficient", "flash")
_SM75_FA2_BY_DEVICE: dict[torch.device, bool] = {}


def _preferred_flash_dtype(*tensors: torch.Tensor) -> torch.dtype:
    """Pick fp16/bf16 for FlashAttention when inputs may be float32.

    Preference order:
    1. Any already-half Q/K/V dtype (keeps mixed stacks consistent)
    2. Active autocast GPU dtype when it is half
    3. bfloat16 (default mixed-precision training target)
    """
    if flash_attn_v100_provider:
        return torch.float16
    for tensor in tensors:
        if tensor is not None and tensor.dtype in _FLASH_HALF_DTYPES:
            return tensor.dtype
    if torch.is_autocast_enabled():
        # Prefer the public helper; fall back for older torch builds.
        get_dtype = getattr(torch, "get_autocast_dtype", None)
        if get_dtype is not None:
            try:
                autocast_dtype = get_dtype("cuda")
            except (TypeError, RuntimeError, ValueError):
                autocast_dtype = None
        else:
            get_gpu = getattr(torch, "get_autocast_gpu_dtype", None)
            autocast_dtype = get_gpu() if get_gpu is not None else None
        if autocast_dtype in _FLASH_HALF_DTYPES:
            return autocast_dtype
    return torch.bfloat16


def _cast_qkv_for_flash(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unconditionally cast Q/K/V to fp16/bf16 before FlashAttention.

    FlashAttention kernels reject float32. Under ``torch.compile`` + ConvRot
    ``scope=all`` the inductor graph can materialize Q/K/V as float32 even when
    training mixed_precision is bf16, and the weak Attention.forward guard
    (cast only when q.dtype != v.dtype *and* autocast is on) does not fire.
    Casting here is the safety net for that four-lock combo.
    """
    target = _preferred_flash_dtype(q, k, v)
    if q.dtype != target:
        q = q.to(dtype=target)
    if k.dtype != target:
        k = k.to(dtype=target)
    if v.dtype != target:
        v = v.to(dtype=target)
    return q, k, v


@dataclass
class AttentionParams:
    attn_mode: str | None = None
    img_len: int | None = None
    attention_mask: torch.Tensor | None = None
    seqlens: torch.Tensor | None = None
    cu_seqlens: torch.Tensor | None = None
    max_seqlen: int | None = None
    softmax_scale: float | None = (
        None  # custom softmax scale (default: 1/sqrt(head_dim))
    )
    crossattn_block_mask: object | None = (
        None  # pre-computed BlockMask for cross-attention (flex mode only)
    )
    selfattn_block_mask: object | None = (
        None  # pre-computed BlockMask for self-attention padding (flex mode, static-shape training)
    )
    uniform_seqlens: bool = (
        False  # caller guarantees all seqlens are equal (skips GPU sync check)
    )
    v100_flash_stability: str = "off"
    debug_finite_checks: bool = False
    _anima_self_attn: bool = field(default=False, kw_only=True, repr=False)

    @property
    def supports_fp32(self) -> bool:
        # flash4 is not supported yet, but keep it in the exclusion list for parity.
        return self.attn_mode not in ["flash", "flash4", "mem_efficient"]

    @property
    def requires_same_dtype(self) -> bool:
        return self.attn_mode in ["xformers"]

    def for_attention_kind(self, *, is_selfattn: bool) -> "AttentionParams":
        """Specialize shared parameters for one self/cross attention call."""
        if self.attn_mode == "flash" and self.v100_flash_stability == "hybrid":
            return self if is_selfattn else replace(self, attn_mode="torch", _anima_self_attn=False)
        # Equal lengths alone also match Anima cross-attention and MOSS packed spans.
        if self.attn_mode in _SM75_FA2_MODES and self._anima_self_attn != is_selfattn:
            return replace(self, _anima_self_attn=is_selfattn)
        return self

    @staticmethod
    def create_attention_params(
        attn_mode: str | None,
        softmax_scale: float | None = None,
        *,
        v100_flash_stability: str = "off",
        debug_finite_checks: bool = False,
    ) -> "AttentionParams":
        return AttentionParams(
            attn_mode,
            softmax_scale=softmax_scale,
            v100_flash_stability=v100_flash_stability,
            debug_finite_checks=debug_finite_checks,
        )

    @staticmethod
    def create_attention_params_from_mask(
        attn_mode: str | None,
        img_len: int | None,
        attention_mask: torch.Tensor | None,
    ) -> "AttentionParams":
        if attention_mask is None:
            # No attention mask provided: assume all tokens are valid
            return AttentionParams(attn_mode, None, None, None, None, None)
        else:
            # Note: attention_mask is only for text tokens, not including image tokens
            seqlens = attention_mask.sum(dim=1).to(torch.int32) + img_len  # [B]
            max_seqlen = attention_mask.shape[1] + img_len

            # Convert attention mask to cumulative sequence lengths for flash attention
            batch_size = attention_mask.shape[0]
            cu_seqlens = torch.zeros(
                [2 * batch_size + 1], dtype=torch.int32, device=attention_mask.device
            )
            offsets = (
                torch.arange(
                    batch_size, dtype=torch.int32, device=attention_mask.device
                )
                * max_seqlen
            )
            cu_seqlens[1::2] = offsets + seqlens  # end of valid tokens per batch
            cu_seqlens[2::2] = offsets + max_seqlen  # end of all tokens per batch

            # Expand attention mask to include image tokens
            attention_mask = torch.nn.functional.pad(
                attention_mask, (img_len, 0), value=1
            )  # [B, img_len + L]

            if attn_mode == "xformers":
                seqlens_list = seqlens.cpu().tolist()
                attention_mask = xops.fmha.attn_bias.BlockDiagonalMask.from_seqlens(
                    seqlens_list, seqlens_list, device=attention_mask.device
                )
            elif attn_mode in ("torch", "mem_efficient", "flex"):
                attention_mask = attention_mask[:, None, None, :].to(
                    torch.bool
                )  # [B, 1, 1, img_len + L]

            return AttentionParams(
                attn_mode,
                img_len,
                attention_mask,
                seqlens,
                cu_seqlens,
                max_seqlen,
            )


def _is_sm75_fa2_device(device: torch.device) -> bool:
    if flash_attn_v100_provider or device_backend.is_rocm_backend():
        return False
    # Avoid a second capability query per Flash layer. An unindexed device
    # follows the current CUDA device and cannot be cached.
    if device in _SM75_FA2_BY_DEVICE:
        return _SM75_FA2_BY_DEVICE[device]
    try:
        is_sm75 = torch.cuda.get_device_capability(device) == (7, 5)
    except (AssertionError, RuntimeError, ValueError):
        return False
    if device.index is not None:
        _SM75_FA2_BY_DEVICE[device] = is_sm75
    return is_sm75


def _mem_efficient_sdpa(q, k, v, mask, drop_rate, scale):
    # Keep the traceable public context local to SDPA. Never retry with MATH.
    try:
        with sdpa_backend_context("mem_efficient"):
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=drop_rate, scale=scale
            )
    except RuntimeError as exc:
        # Preserve the original type (including OutOfMemoryError) and traceback.
        if device_backend.is_rocm_backend():
            raise
        exc.add_note(
            "attn_mode='mem_efficient' requires EFFICIENT_ATTENTION "
            f"(device={q.device}, dtype={q.dtype}, head_dim={q.shape[-1]}, "
            f"attn_mask={mask is not None}). No MATH fallback."
        )
        raise


def dispatch_attention(  # guard-ok: keep existing backend layout handling together, SDPA diagnostics live above
    qkv_or_q: torch.Tensor | list,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    attn_params: AttentionParams | None = None,
    drop_rate: float = 0.0,
) -> torch.Tensor:
    """
    Compute scaled dot-product attention with variable sequence lengths.

    Handles batches with different sequence lengths by splitting and
    processing each sequence individually.

    Args:
        qkv_or_q: Query tensor [B, L, H, D]. or list of such tensors.
        k: Key tensor [B, L, H, D].
        v: Value tensor [B, L, H, D].
        attn_params: Attention parameters including mask and sequence lengths.
        drop_rate: Attention dropout rate.

    Returns:
        Attention output tensor [B, L, H*D].
    """
    if isinstance(qkv_or_q, list):
        q, k, v = qkv_or_q
        qkv_or_q.clear()
        del qkv_or_q
    else:
        q: torch.Tensor = qkv_or_q
        del qkv_or_q
        assert k is not None and v is not None, (
            "k and v must be provided if qkv_or_q is a tensor"
        )
    if attn_params is None:
        attn_params = AttentionParams.create_attention_params("torch")

    # Anima passes BSHD here. Probe before trimming, transposing or requiring external Flash.
    if (
        q.is_cuda and not torch.compiler.is_compiling() and attn_params._anima_self_attn
        and attn_params.attn_mode in _SM75_FA2_MODES
        and attn_params.seqlens is None and attn_params.cu_seqlens is None
        and q.dtype == torch.float16 and attn_params.attention_mask is None
        and isinstance(drop_rate, (float, int)) and drop_rate == 0
        and _is_sm75_fa2_device(q.device)
    ):
        from library.ops.sm75_fa2 import can_use_sm75_fa2_bshd, sm75_fa2_attention

        if can_use_sm75_fa2_bshd(
            q, k, v, attn_mask=attn_params.attention_mask, dropout_p=drop_rate, scale=attn_params.softmax_scale
        ):
            return sm75_fa2_attention(q, k, v).flatten(2)

    # Flex attention: early return using BlockMask for variable-length handling (compile-friendly)
    if attn_params.attn_mode == "flex":
        q = q.transpose(1, 2)  # [B, H, L, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scale = attn_params.softmax_scale
        B, H, Q_LEN, _ = q.shape
        KV_LEN = k.shape[2]

        block_mask = None
        if Q_LEN != KV_LEN and attn_params.crossattn_block_mask is not None:
            # Cross-attention with pre-computed BlockMask (skips padding in text tokens)
            block_mask = attn_params.crossattn_block_mask
        elif Q_LEN == KV_LEN and attn_params.selfattn_block_mask is not None:
            # Self-attention with pre-computed BlockMask (static-shape padding)
            block_mask = attn_params.selfattn_block_mask
        elif attn_params.seqlens is not None:
            # Variable-length: mask padding positions via BlockMask
            seqlens = attn_params.seqlens

            def mask_mod(b, h, q_idx, kv_idx):
                return kv_idx < seqlens[b]

            block_mask = create_block_mask(
                mask_mod, B, H, Q_LEN, KV_LEN, device=q.device
            )
        elif attn_params.attention_mask is not None and isinstance(
            attn_params.attention_mask, torch.Tensor
        ):
            bool_mask = attn_params.attention_mask.squeeze(1).squeeze(1)  # [B, L]

            def mask_mod(b, h, q_idx, kv_idx):
                return bool_mask[b, kv_idx]

            block_mask = create_block_mask(
                mask_mod, B, H, Q_LEN, KV_LEN, device=q.device
            )

        x = compiled_flex_attention(q, k, v, block_mask=block_mask, scale=scale)
        del q, k, v
        x = x.transpose(1, 2)  # [B, L, H, D]
        x = x.flatten(2)  # [B, L, H*D]
        return x

    # If attention mask is provided and all sequence lengths are the same, we can trim the sequence
    seqlen_trimmed = False
    if (
        attn_params.attention_mask is not None
        and attn_params.seqlens is not None
        and (attn_params.uniform_seqlens or torch.all(attn_params.seqlens == attn_params.seqlens[0]))
    ):
        seqlen = attn_params.seqlens[0].item()
        q = q[:, :seqlen]
        k = k[:, :seqlen]
        v = v[:, :seqlen]
        max_seqlen = attn_params.max_seqlen
        attn_params = AttentionParams.create_attention_params(
            attn_params.attn_mode,
            softmax_scale=attn_params.softmax_scale,
            v100_flash_stability=attn_params.v100_flash_stability,
            debug_finite_checks=attn_params.debug_finite_checks,
        )  # do not in-place modify
        attn_params.max_seqlen = max_seqlen  # keep max_seqlen for padding
        seqlen_trimmed = True

    # Determine tensor layout based on attention implementation
    if attn_params.attn_mode in ("torch", "mem_efficient") or (
        attn_params.attn_mode == "sageattn" and attn_params.cu_seqlens is None
    ):

        def transpose_fn(x):
            return x.transpose(
                1, 2
            )  # [B, H, L, D] for SDPA and sageattn with fixed length
    else:

        def transpose_fn(x):
            return x  # [B, L, H, D] for other implementations

    q = transpose_fn(q)
    k = transpose_fn(k)
    v = transpose_fn(v)

    scale = attn_params.softmax_scale  # None = default 1/sqrt(head_dim)

    if attn_params.attn_mode == "torch":
        with sdpa_backend_context(attn_params.attn_mode):
            x = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_params.attention_mask,
                dropout_p=drop_rate,
                scale=scale,
            )
        del q, k, v

    elif attn_params.attn_mode == "mem_efficient":
        x = _mem_efficient_sdpa(q, k, v, attn_params.attention_mask, drop_rate, scale)
        del q, k, v

    elif attn_params.attn_mode == "xformers":
        x = xops.memory_efficient_attention(
            q, k, v, attn_bias=attn_params.attention_mask, p=drop_rate, scale=scale
        )
        del q, k, v

    elif attn_params.attn_mode == "sageattn":
        if attn_params.cu_seqlens is None:  # all tokens are valid
            x = sageattn(q, k, v, sm_scale=scale)  # B, L, H, D. No dropout support
            del q, k, v
        else:
            # Reshape to [(bxs), a, d]
            batch_size, seqlen = q.shape[0], q.shape[1]
            q = q.view(q.shape[0] * q.shape[1], *q.shape[2:])  # [B*L, H, D]
            k = k.view(k.shape[0] * k.shape[1], *k.shape[2:])  # [B*L, H, D]
            v = v.view(v.shape[0] * v.shape[1], *v.shape[2:])  # [B*L, H, D]

            # Assume cu_seqlens_q == cu_seqlens_kv and max_seqlen_q == max_seqlen_kv. No dropout support
            x = sageattn_varlen(
                q,
                k,
                v,
                attn_params.cu_seqlens,
                attn_params.cu_seqlens,
                attn_params.max_seqlen,
                attn_params.max_seqlen,
                sm_scale=scale,
            )
            del q, k, v

            # Reshape x with shape [(bxs), a, d] to [b, s, a, d]
            x = x.view(batch_size, seqlen, x.shape[-2], x.shape[-1])  # B, L, H, D

    elif attn_params.attn_mode == "flash":
        # Hard half cast: FlashAttention rejects fp32. Required when compile
        # materializes Q/K/V as float32 (e.g. w8a16_convrot scope=all).
        outer_dtype = q.dtype
        v100_outer_bf16 = flash_attn_v100_provider and outer_dtype == torch.bfloat16
        if not v100_outer_bf16:
            q, k, v = _cast_qkv_for_flash(q, k, v)
        flash_fn = (
            flash_attn_varlen_func
            if attn_params.cu_seqlens is not None
            else flash_attn_func
        )
        if flash_fn is None:
            variant = "varlen" if attn_params.cu_seqlens is not None else "dense"
            raise RuntimeError(
                f"FlashAttention {variant} provider is unavailable; "
                "install a compatible FlashAttention backend or use attn_mode='torch'"
            )
        available = (
            flash_attn_available_for_dtype(torch.float16, device=q.device)
            if v100_outer_bf16
            else flash_attn_available_for_tensor(q)
        )
        if not available:
            raise RuntimeError(
                "FlashAttention provider does not support the current "
                f"dtype/device: dtype={q.dtype}, device={q.device}"
            )
        if attn_params.cu_seqlens is None:  # all tokens are valid
            if flash_attn_v100_provider and outer_dtype == torch.bfloat16:
                x = _V100Bf16DenseBridge.apply(q, k, v, drop_rate, scale)
            else:
                x = flash_attn_func(q, k, v, drop_rate, softmax_scale=scale)
            del q, k, v
        else:
            # Reshape to [(bxs), a, d]
            batch_size, seqlen = q.shape[0], q.shape[1]
            q = q.view(q.shape[0] * q.shape[1], *q.shape[2:])  # [B*L, H, D]
            k = k.view(k.shape[0] * k.shape[1], *k.shape[2:])  # [B*L, H, D]
            v = v.view(v.shape[0] * v.shape[1], *v.shape[2:])  # [B*L, H, D]

            # Assume cu_seqlens_q == cu_seqlens_kv and max_seqlen_q == max_seqlen_kv
            if flash_attn_v100_provider and outer_dtype == torch.bfloat16:
                x = _V100Bf16VarlenBridge.apply(
                    q,
                    k,
                    v,
                    attn_params.cu_seqlens,
                    attn_params.cu_seqlens,
                    attn_params.max_seqlen,
                    attn_params.max_seqlen,
                    scale,
                )
            else:
                x = flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    attn_params.cu_seqlens,
                    attn_params.cu_seqlens,
                    attn_params.max_seqlen,
                    attn_params.max_seqlen,
                    drop_rate,
                    softmax_scale=scale,
                )
            del q, k, v

            # Reshape x with shape [(bxs), a, d] to [b, s, a, d]
            x = x.view(batch_size, seqlen, x.shape[-2], x.shape[-1])  # B, L, H, D

    elif attn_params.attn_mode == "flash4":
        raise NotImplementedError(
            "attn_mode='flash4' is disabled in this build "
            "(see docs/optimizations/fa4.md). "
            "Use 'flash', 'torch', 'mem_efficient', 'flex', 'sageattn', or 'xformers'."
        )

    else:
        raise ValueError(f"Unsupported attention mode: {attn_params.attn_mode}")

    x = transpose_fn(x)  # [B, L, H, D]
    x = x.flatten(2)  # [B, L, H*D]

    if seqlen_trimmed:
        x = torch.nn.functional.pad(
            x, (0, 0, 0, attn_params.max_seqlen - x.shape[1]), value=0
        )  # pad back to max_seqlen

    return x


def attention_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mode: str,
    softmax_scale: float | None = None,
    drop_rate: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SDPA that returns ``(out, softmax_lse)``.

    Used by EasyControl's LSE-decomposed extended self-attention to combine
    target+cond attention legs without materializing the
    ``[B, H, S_q, S_t+S_c]`` attention matrix that the masked-SDPA path falls
    into when a per-key bias forces dispatch to the math kernel.

    Args:
        q, k, v: BLHD tensors. K_q and K_kv may differ.
        attn_mode: only ``"flash"`` (FA2) is supported. Other backends raise
            ``NotImplementedError``; callers should fall back to the masked
            path.
        softmax_scale: 1/sqrt(d) by default.
        drop_rate: attention dropout (typically 0).

    Returns:
        out: ``[B, S_q, H, D]``, same dtype as ``q``.
        lse: ``[B, H, S_q]`` log-sum-exp of scaled QK^T over keys, fp32.

    Caveat: FA2's standard ``FlashAttnFunc.backward`` does NOT propagate
    gradient through the returned ``lse`` (the upstream gradient on ``lse``
    is silently dropped — see flash_attn 2.x source). Callers that need
    correct gradients through ``lse`` must use a custom
    ``torch.autograd.Function`` that calls FA's lower-level ops directly —
    see ``networks/methods/easycontrol.py:_ExtendedSelfAttnLSEFunc``.
    """
    if attn_mode != "flash" or flash_attn_func is None:
        raise NotImplementedError(
            f"attention_with_lse currently requires attn_mode='flash' with "
            f"flash-attn installed (got attn_mode={attn_mode!r}, "
            f"flash_attn={'installed' if flash_attn is not None else 'missing'})."
        )
    outer_dtype = q.dtype
    q, k, v = _cast_qkv_for_flash(q, k, v)
    out, lse, _ = flash_attn_func(
        q, k, v, drop_rate, softmax_scale=softmax_scale, return_attn_probs=True
    )
    if flash_attn_v100_provider and outer_dtype == torch.bfloat16:
        out = out.to(dtype=outer_dtype)
    return out, lse
