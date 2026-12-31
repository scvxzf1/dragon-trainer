# Refs:
#   https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
#   https://github.com/cloneofsimo/lora/blob/master/lora_diffusion/lora.py

import contextlib
import random
from collections.abc import Iterable
from contextvars import ContextVar

import torch
from library.log import setup_logging

setup_logging()
import logging  # noqa: E402

logger = logging.getLogger(__name__)

_jetfire_triton_helpers = None


def _foreach_cast(tensors, dtype):
    result = tuple(torch.empty_like(t, dtype=dtype) for t in tensors)
    torch._foreach_copy_(result, tensors)
    return result


class _BatchCastWeightsFn(torch.autograd.Function):
    """One cast edge for a block. Only FP32 master Parameters enter this Function."""

    @staticmethod
    def forward(ctx, dtype, cached, *weights):
        ctx.set_materialize_grads(False)
        if cached is not None:
            # Reuse storage, never the graph (in particular after no-grad forward).
            values = tuple(value.detach() for value in cached)
            # A multi-output Function otherwise marks *all* outputs differentiable
            # when any input needs grad, even a temporarily frozen weight's slot.
            ctx.mark_non_differentiable(*(v for v, w in zip(values, weights, strict=True) if not w.requires_grad))
            return values
        return _foreach_cast(weights, dtype)

    @staticmethod
    def backward(ctx, *grads):
        # A skipped adapter or the other half of a split replay must get None.
        active = tuple(g for g in grads if g is not None)
        if torch.is_grad_enabled():
            # _foreach_copy_ itself has no derivative. Preserve create_graph=True.
            converted = iter(g.float() for g in active)
        else:
            converted = iter(_foreach_cast(active, torch.float32) if active else ())
        return None, None, *(next(converted) if g is not None else None for g in grads)


def _has_lora_hooks(module):
    return bool(module._forward_hooks or module._forward_pre_hooks
                or module._backward_hooks or module._backward_pre_hooks)


def _batch_cast_parameters(modules, dtype):
    from .lora import LoRAModule

    device = None
    weights = {}
    for module in modules:
        # MOSS projections have their forward bound by LoRAModule.apply_to().
        adapter = module if isinstance(module, BaseLoRAModule) else getattr(module.forward, "__self__", None)
        if (
            type(adapter) is not LoRAModule or not adapter.training or not adapter.enabled
            or adapter._fused or (adapter.fp32_compute and dtype == torch.float16)
            or _has_lora_hooks(adapter) or (module is not adapter and _has_lora_hooks(module))
        ):
            continue
        for linear in (adapter.lora_down, adapter.lora_up):
            if type(linear) is not torch.nn.Linear or _has_lora_hooks(linear):
                continue
            weight = linear.weight
            if (
                type(weight) is not torch.nn.Parameter or not weight.requires_grad
                or weight.dtype != torch.float32 or weight.device.type not in ("cpu", "cuda")
                or not weight.is_contiguous() or weight.is_inference()
                or weight._backward_hooks or weight._post_accumulate_grad_hooks
            ):
                continue
            if device is None:
                device = weight.device
            if weight.device == device:
                weights[id(weight)] = weight
    return tuple(weights.values())


class _LoRABatchCastScope:
    def __init__(self, weights, dtype):
        self.weights = weights
        self.dtype = dtype
        self.index = {id(w): (i, w._version) for i, w in enumerate(weights)}
        self.values = _BatchCastWeightsFn.apply(dtype, None, *weights)
        self.used = set()

    def cast(self, weight, work):
        entry = self.index.get(id(weight))
        if entry is None or work != self.dtype or not weight.requires_grad:
            return weight.to(work)
        i, version = entry
        value = self.values[i]
        if weight._version != version or weight.dtype != torch.float32 or weight.device != value.device:
            return weight.to(work)
        if not torch.is_grad_enabled():
            return value.detach() if value.requires_grad else value
        if not value.requires_grad or i in self.used:
            # Each differentiable use must widen its gradient *before* the
            # master accumulates it. Sharing an edge would sum in FP16/BF16.
            self.values = _BatchCastWeightsFn.apply(work, self.values, *self.weights)
            self.used.clear()
        self.used.add(i)
        return self.values[i]


_LORA_BATCH_CAST = ContextVar("lora_batch_cast", default=None)


@contextlib.contextmanager
def batch_cast_lora_weights(modules: Iterable[torch.nn.Module], dtype: torch.dtype):
    """Batch one block's classic LoRA adapters or their patched projections.

    Enter separately for independent blocks. A no-grad pass and its grad-enabled
    replay may also share one scope. The graph owns any tensors needed after exit.
    """
    weights = ()
    if dtype in (torch.float16, torch.bfloat16) and not torch.is_inference_mode_enabled():
        weights = _batch_cast_parameters(modules, dtype)
    scope = _LoRABatchCastScope(weights, dtype) if weights else None
    token = _LORA_BATCH_CAST.set(scope)
    try:
        yield
    finally:
        _LORA_BATCH_CAST.reset(token)
        if scope is not None:
            # A copied context may outlive this block.
            scope.index.clear()
            scope.weights = scope.values = ()


def _lora_weight(weight: torch.Tensor, work: torch.dtype) -> torch.Tensor:
    # Dynamo cannot trace ContextVar.get. Compiled blocks keep their native cast.
    if not torch.compiler.is_compiling() and (scope := _LORA_BATCH_CAST.get(None)) is not None:
        return scope.cast(weight, work)
    return weight.to(work)


def _get_jetfire_triton_helpers():
    """Lazily resolve Jetfire helpers without importing triton at module import time."""
    global _jetfire_triton_helpers
    if _jetfire_triton_helpers is not None:
        return _jetfire_triton_helpers

    from library.quantization._jetfire_cuda_ops import is_jetfire_cuda_loaded
    from library.quantization.jetfire_triton import _autocast_linear_input

    helpers = (is_jetfire_cuda_loaded, _autocast_linear_input)
    # A cold forward traced inside checkpoint cannot mutate module globals.
    if not torch.compiler.is_compiling():
        _jetfire_triton_helpers = helpers
    return helpers


def _is_direct_jetfire_base(org_module, org_forward) -> bool:
    if org_forward is getattr(org_module, "_jetfire_base_forward", None):
        return True
    if (
        getattr(org_module, "_is_qtip_jetfire_linear", False)
        and getattr(org_forward, "__self__", None) is org_module
        and getattr(org_forward, "__func__", None) is type(org_module).forward
    ):
        return True
    return (
        getattr(org_module, "_is_jetfire_triton_linear", False)
        and org_module.weight is None
        and getattr(org_forward, "__self__", None) is org_module
        and getattr(org_forward, "__func__", None) is type(org_module).forward
    )


def _absorb_channel_scale(
    weight: torch.Tensor, channel_scale: torch.Tensor, eps: float = 1e-12
) -> torch.Tensor:
    """SmoothQuant-style channel-scale absorption into a Linear's input columns.

    Mutates ``weight`` ([out, in]) so ``W[:, c] *= s_norm[c]`` and returns
    ``inv_scale = 1 / s_norm`` (caller applies ``x * inv_scale`` at forward).
    Output is unchanged; the point is to rebalance per-column gradient magnitudes
    so each column's ``∂L/∂W[:,c]`` no longer scales with ``|x[c]|^2``.
    See ``bench/channel_stats/channel_dominance_analysis.md``.
    """
    assert channel_scale.ndim == 1, (
        f"channel_scale must be 1D, got shape {tuple(channel_scale.shape)}"
    )
    assert channel_scale.shape[0] == weight.shape[1], (
        f"channel_scale length {channel_scale.shape[0]} does not match "
        f"weight in_features {weight.shape[1]}"
    )
    s = channel_scale.detach().to(dtype=torch.float32).clamp_min(eps)
    s = s / s.mean().clamp_min(eps)
    with torch.no_grad():
        weight.mul_(s.to(weight).unsqueeze(0))
    # inv_scale must live on the same device as the weight it rebalances: ``s``
    # is seeded from the calibration file (CPU), but the buffer has to track
    # ``weight`` so the forward multiply and the save-time bake never straddle
    # cuda/cpu. fp32 storage is intentional — only the device moves.
    return (1.0 / s).to(weight.device).contiguous()


def _is_conv2d_layout(module, x: torch.Tensor) -> bool:
    return x.ndim == 4 and isinstance(getattr(module, "lora_down", None), torch.nn.Conv2d)


def _chunked_down(module, x: torch.Tensor, work: torch.dtype):
    """``_down(_rebalance(x.to(work)))`` over sequence slices.

    The upcast itself is the allocation: for an attention projection
    ``x.to(fp32)`` is 4352 * 6144 * 4 = 102.00 MiB, the single request that
    OOM'd backward on a 16 GB card.  ``_down`` projects down to ``rank``
    dimensions, so only the fp32 *input* window is large, and it is per-token:
    slicing the sequence is exact.  The concatenated result keeps ``_down``'s
    own dtype/dim, so ``_gate``/dropout/``_up`` downstream are untouched.
    """

    # Splitting image height into sequence chunks breaks kernels across boundaries.
    if work != torch.float32 or x.ndim < 3 or _is_conv2d_layout(module, x):
        return module._down(module._rebalance(x.to(work)), work)
    seq = int(x.shape[-2])
    chunks = 8 if seq % 8 == 0 and seq >= 2048 else 1
    if chunks == 1:
        return module._down(module._rebalance(x.to(work)), work)
    step = seq // chunks
    return torch.cat(
        [
            module._down(
                module._rebalance(
                    x[..., index * step : (index + 1) * step, :].contiguous().to(work)
                ),
                work,
            )
            for index in range(chunks)
        ],
        dim=-2,
    )


def _chunked_up(module, lx: torch.Tensor, work: torch.dtype, out_dtype: torch.dtype):
    """Run ``module._up`` over sequence slices, casting each slice on the way out.

    ``work`` is fp32 on sm70 with fp16 mixed precision (Bootstrap auto-enables
    ``lora_fp32_compute`` there for stability), so the up projection materialises
    ``[B, L, out_features]`` in fp32: 4352 * 6144 * 4 = 102.00 MiB for one
    attention projection -- the exact allocation that OOM'd backward.  Casting
    per slice keeps every fp32 window at 102/chunks while the concatenated
    result is fp16, i.e. the same tensor the caller builds one statement later.
    64 * 6144 * 4 = 1.5 MiB is the same arithmetic for the MLP's first half.

    Numerically identical: ``_up`` is a per-token linear map, so slicing the
    sequence is exact and casting element-wise commutes with concatenation.
    """

    if work != torch.float32 or lx.ndim < 3 or _is_conv2d_layout(module, lx):
        return module._up(lx, work).to(out_dtype)
    seq = int(lx.shape[-2])
    chunks = 8 if seq % 8 == 0 and seq >= 2048 else 1
    if chunks == 1:
        return module._up(lx, work).to(out_dtype)
    step = seq // chunks
    # Pre-allocate and copy slices in place.  ``torch.cat`` would hold every
    # fp32 slice *and* the concatenated result at once, which is what kept the
    # peak at ~102 MiB even after chunking; filling a preallocated buffer means
    # only the finished fp16 output plus one fp32 slice are ever resident.
    out = None
    for index in range(chunks):
        piece = module._up(
            lx[..., index * step : (index + 1) * step, :].contiguous(), work
        ).to(out_dtype)
        if out is None:
            out = torch.empty(
                (*piece.shape[:-2], seq, piece.shape[-1]),
                dtype=out_dtype,
                device=piece.device,
            )
        out[..., index * step : (index + 1) * step, :] = piece
        del piece
    assert out is not None
    return out


class BaseLoRAModule(torch.nn.Module):
    """Shared scaffolding: alpha→scale, multiplier, dropouts, channel_scale,
    timestep masking, ``apply_to`` monkey-patching. Subclasses own ``forward``."""

    supports_conv2d: bool = False
    supports_packed_qkv: bool = False
    # Only the builder can opt into skipping the initial buffer. Direct
    # callers and T-LoRA always use the registered mask.
    _identity_timestep_mask: torch.Tensor | None = None

    def __init__(
        self,
        lora_name,
        org_module: torch.nn.Module,
        multiplier: float = 1.0,
        lora_dim: int = 4,
        alpha=1,
        dropout=None,
        rank_dropout=None,
        module_dropout=None,
    ):
        super().__init__()
        self.lora_name = lora_name

        if org_module.__class__.__name__ == "Conv2d" and not self.supports_conv2d:
            raise ValueError(f"{type(self).__name__} does not support Conv2d")

        self.lora_dim = lora_dim
        self.multiplier = multiplier
        self.org_module = org_module
        self.dropout = dropout
        self.rank_dropout = rank_dropout
        self.module_dropout = module_dropout
        self.fp32_compute = False

        if isinstance(alpha, torch.Tensor):
            alpha = alpha.detach().float().numpy()  # without casting, bf16 causes error
        alpha = lora_dim if alpha is None or alpha == 0 else alpha
        self.scale = alpha / lora_dim
        self.register_buffer("alpha", torch.tensor(alpha))

        self._has_channel_scale = False
        self.register_buffer(
            "_timestep_mask",
            torch.ones(1, lora_dim, dtype=torch.float32),
            persistent=False,
        )
        self.enabled = True

    @property
    def _timestep_mask_active(self) -> bool:
        mask = self._buffers["_timestep_mask"]
        # A shared mask rebound by set_timestep_mask is always active.
        if mask is not self._identity_timestep_mask:
            return True
        # Eager copy_ bumps host metadata without reading device values.
        # Dynamo cannot branch on a tensor version. Inference tensors lack one.
        return not torch.compiler.is_compiling() and (
            mask.is_inference() or mask._version != 0
        )

    @_timestep_mask_active.setter
    def _timestep_mask_active(self, active: bool) -> None:
        self._identity_timestep_mask = None if active else self._timestep_mask

    def _apply(self, fn, recurse=True):
        # Device/dtype moves can replace the buffer and reset its version.
        if self._identity_timestep_mask is None:
            return super()._apply(fn, recurse=recurse)
        active = self._timestep_mask_active
        result = super()._apply(fn, recurse=recurse)
        self._timestep_mask_active = active
        return result

    def _register_channel_scale(
        self,
        target_weight: torch.Tensor,
        channel_scale,
        *,
        linear_only: bool = True,
    ) -> None:
        if channel_scale is None:
            return
        if linear_only and target_weight.dim() != 2:
            raise ValueError(
                "channel_scale is only supported for Linear LoRA modules, "
                f"got weight with dim {target_weight.dim()}"
            )
        inv_scale = _absorb_channel_scale(target_weight, channel_scale)
        self.register_buffer("inv_scale", inv_scale, persistent=True)
        self._has_channel_scale = True

    def apply_to(self):
        self.org_forward = self.org_module.forward
        self.org_module.forward = self.forward
        del self.org_module

    def _skip_module(self) -> bool:
        return (
            self.module_dropout is not None
            and self.training
            and random.random() < self.module_dropout
        )

    def _rebalance(self, x: torch.Tensor) -> torch.Tensor:
        # inv_scale stays fp32 in storage (calibration precision); cast at
        # the multiply site so ``bf16 × fp32 → bf16`` instead of being
        # promoted back to fp32. The total fp32 buffer is in_features × 4 B
        # × N_modules — ~1 MiB on Anima, negligible vs activations.
        if not self._has_channel_scale:
            return x
        return x * self.inv_scale.to(device=x.device, dtype=x.dtype)

    def _rank_dropout_mask(self, x: torch.Tensor) -> torch.Tensor:
        # One draw per sample and rank, shared across all token/spatial axes.
        mask = torch.rand((x.size(0), self.lora_dim), device=x.device) > self.rank_dropout
        if _is_conv2d_layout(self, x):
            return mask[:, :, None, None]
        return mask.reshape(x.size(0), *((1,) * (x.ndim - 2)), self.lora_dim)

    def _apply_rank_dropout(self, lx: torch.Tensor, mask: torch.Tensor | None = None):
        if self.rank_dropout is None or not self.training or self.rank_dropout <= 0.0:
            return lx, self.scale
        if self.rank_dropout >= 1.0:
            return torch.zeros_like(lx), self.scale
        if mask is None:
            mask = self._rank_dropout_mask(lx)
        return lx * mask, self.scale * (1.0 / (1.0 - self.rank_dropout))

    def _rank_compute_dtype(
        self, org_forwarded: torch.Tensor, default_dtype: torch.dtype | None = None
    ) -> torch.dtype:
        base_dtype = default_dtype or org_forwarded.dtype
        if self.training and self.fp32_compute and org_forwarded.dtype == torch.float16:
            return torch.float32
        return base_dtype

    def _rank_autocast_context(self, x: torch.Tensor, work: torch.dtype):
        if work == torch.float32 and self.training and self.fp32_compute:
            return torch.autocast(device_type=x.device.type, enabled=False)
        return contextlib.nullcontext()

    def forward(self, x):
        if not self.enabled or getattr(self, "_fused", False):
            return self.org_forward(x)

        # Training with an fp32-master adapter keeps the base output and the
        # fp32 delta alive at the same time: 4352 * 6144 * 2 = 51 MiB each, and
        # the producer below only ever shrinks the *individual* windows.  Running
        # the whole adapter (base projection + delta) per sequence slice is the
        # only way to reduce the total: then just one slice's base and delta
        # coexist, and the preallocated output holds the finished fp16 result.
        seq = int(x.shape[-2]) if x.ndim >= 3 else 0
        chunks = 8 if self.training and seq % 8 == 0 and seq >= 2048 else 1
        if chunks == 1 or not self._uses_fp32_compute() or _is_conv2d_layout(self, x):
            org_ref = getattr(self, "org_module_ref", None)
            org_module = org_ref[0] if org_ref else None
            fused_fwd = getattr(org_module, "_jetfire_fused_lora_forward", None) if org_module is not None else None
            if (
                fused_fwd is not None
                and type(self).__name__ == "LoRAModule"
                and _is_direct_jetfire_base(org_module, self.org_forward)
            ):
                is_cuda_loaded, autocast_input = _get_jetfire_triton_helpers()
                if is_cuda_loaded(device=x.device):
                    x = autocast_input(x)
                    if self._can_fuse_direct_epilogue(x, org_module):
                        prepared = self._prepare_fused_epilogue_inputs(x)
                        if prepared is not None:
                            return fused_fwd(x, *prepared)
            return BaseLoRAModule.forward_with_base(self, x, self.org_forward(x))
        # Share module and rank dropout across all slices of this forward.
        skip = self._skip_module()
        rank_mask = None
        if not skip and self.rank_dropout is not None and 0.0 < self.rank_dropout < 1.0:
            rank_mask = self._rank_dropout_mask(x)
        step = seq // chunks
        out = None
        for index in range(chunks):
            lo, hi = index * step, (index + 1) * step
            piece = x[..., lo:hi, :]
            value = self.org_forward(piece)
            if not skip:
                value = self._forward_training(piece, value, rank_mask=rank_mask)
            if out is None:
                out = torch.empty(
                    (*value.shape[:-2], seq, value.shape[-1]),
                    dtype=value.dtype,
                    device=value.device,
                )
            out[..., lo:hi, :] = value
            del value, piece
        assert out is not None
        return out

    def _uses_fp32_compute(self) -> bool:
        return bool(self.training and self.fp32_compute)

    def _prepare_bottleneck(
        self, x: torch.Tensor, work: torch.dtype, *, rank_mask=None, for_fusion=False,
    ) -> tuple[torch.Tensor, float] | None:
        with self._rank_autocast_context(x, work):
            lx = _chunked_down(self, x, work)
            lx = self._gate(lx, work)
            # A failed fused preparation retries the ordinary adapter. Check
            # the actual gated shape before either dropout consumes RNG.
            if for_fusion and lx.shape != (*x.shape[:-1], self.lora_dim):
                return None
            if self.dropout is not None:
                lx = torch.nn.functional.dropout(lx, p=self.dropout)
            lx, scale = self._apply_rank_dropout(lx, rank_mask)
            return lx.to(work), self.multiplier * scale

    def _can_fuse_direct_epilogue(self, x: torch.Tensor, module) -> bool:
        if not self._can_fuse_epilogue_up(x):
            return False
        if x.dtype == torch.bfloat16:
            return True
        if getattr(module, "_is_qtip_jetfire_linear", False) or getattr(module, "_jetfire_rowwise", False):
            return False
        from library.quantization.jetfire_fused_wiring import _allows_fused_lora

        return _allows_fused_lora(module, x, None, None, self)

    def _can_fuse_epilogue_up(self, x: torch.Tensor, *, target_dtype: torch.dtype | None = None) -> bool:
        """Check adapter eligibility before the caller checks the native GEMM."""
        if target_dtype is None:
            target_dtype = x.dtype
        up_module = getattr(self, "lora_up", None)
        down_module = getattr(self, "lora_down", None)
        return (
            self.training
            and self.enabled
            # Keep the single module-dropout draw in _forward_with_base.
            and self.module_dropout is None
            and not getattr(self, "_fused", False)
            and not self._uses_fp32_compute()
            and x.is_cuda
            and x.ndim >= 2
            and x.dtype == target_dtype
            and target_dtype in (torch.bfloat16, torch.float16)
            and 1 <= getattr(self, "lora_dim", 0) <= 64
            and type(up_module) is torch.nn.Linear
            and getattr(up_module, "bias", None) is None
            and type(down_module) is torch.nn.Linear
            and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == target_dtype)
        )

    def _prepare_fused_epilogue_inputs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        work = x.dtype
        prepared = self._prepare_bottleneck(x, work, for_fusion=True)
        if prepared is None:
            return None
        lx, eff_scale = prepared
        with self._rank_autocast_context(x, work):
            scaled = lx if eff_scale == 1.0 else lx * eff_scale
            up_weight = self.lora_up.weight
            if up_weight.dtype != work:
                up_weight = _lora_weight(up_weight, work)
            return scaled, up_weight

    def forward_with_base(self, x: torch.Tensor, org_forwarded: torch.Tensor) -> torch.Tensor:
        """Apply this adapter to a base output computed by a shared projection."""
        return self._forward_with_base(x, org_forwarded)

    def _forward_with_base(self, x, org_forwarded, *, up_add=None):
        if not self.enabled or getattr(self, "_fused", False):
            return org_forwarded

        if not self.training:
            delta = self._eval_delta(x, org_forwarded)
            return org_forwarded + delta.to(org_forwarded.dtype)

        if self._skip_module():
            return org_forwarded
        return self._forward_training(x, org_forwarded, up_add=up_add)

    def _forward_training(self, x, org_forwarded, *, rank_mask=None, up_add=None):
        work = self._rank_compute_dtype(org_forwarded)
        up_module = getattr(self, "lora_up", None)
        can_scale_in_bottleneck = getattr(up_module, "bias", None) is None
        lx, eff_scale = self._prepare_bottleneck(x, work, rank_mask=rank_mask)
        with self._rank_autocast_context(x, work):
            if can_scale_in_bottleneck:
                # Scale inside the rank-r bottleneck before expanding to
                # [B, L, out_features]: avoids two full-output fp16 temporaries
                # and extra MulBackward0 graph state (~237 MiB saved per MLP).
                lx = lx * eff_scale
                if up_add is not None and lx.shape[:-1] == org_forwarded.shape[:-1]:
                    return up_add(org_forwarded, lx, _lora_weight(up_module.weight, work))
            lx = _chunked_up(self, lx, work, org_forwarded.dtype)
        # Cast to the base output's dtype *immediately*.  ``work`` is fp32 for a
        # fp32-master adapter, so ``lx`` is [B, L, out_features] fp32; the caller
        # casts right after anyway, but by then the allocation is already made --
        # measured as a 272 MiB single request (= 4352x16384x4) against 136 MiB
        # in fp16, which is what OOM'd a 16 GB card at the tail of the MLP.
        lx = lx.to(org_forwarded.dtype)
        if can_scale_in_bottleneck:
            return org_forwarded + lx
        return org_forwarded + (lx * eff_scale).to(org_forwarded.dtype)

    def compute_delta(
        self,
        x: torch.Tensor,
        out_dtype: torch.dtype | None = None,
        *,
        base_output: torch.Tensor | None = None,
        base_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the adapter-only contribution for a shared base projection.

        Packed projections use this protocol to compute one base GEMM and keep
        each adapter's own dropout, timestep, and variant-specific semantics.
        ``base_output``/``base_weight`` are optional inputs for variants whose
        delta depends on the base projection.
        """
        del x, out_dtype, base_output, base_weight
        raise NotImplementedError(
            f"{type(self).__name__} does not support shared-base delta computation"
        )

    def _gate(self, lx: torch.Tensor, work: torch.dtype) -> torch.Tensor:
        if not self._timestep_mask_active:
            return lx
        mask = self._timestep_mask
        if _is_conv2d_layout(self, lx):
            mask = mask.reshape(1, -1, 1, 1)
        return lx * mask

    def _down(self, x_lora: torch.Tensor, work: torch.dtype) -> torch.Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} uses the forward scaffold but does not "
            "implement _down"
        )

    def _up(self, lx: torch.Tensor, work: torch.dtype) -> torch.Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} uses the forward scaffold but does not "
            "implement _up"
        )

    def _eval_delta(self, x: torch.Tensor, org_forwarded: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} uses the forward scaffold but does not "
            "implement _eval_delta"
        )

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype
