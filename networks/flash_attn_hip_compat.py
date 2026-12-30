"""Dynamo-compatible dense FlashAttention 2 for the Hygon DTK extension.

Select the provider once, before tracing. Set DRAGON_HIP_FA2_CUSTOMOP=0
before importing attention_dispatch to keep the provider's original facade.
"""

import inspect
import os
import re
import threading
import warnings

import torch
import torch.nn.functional as F


_OP_NAMESPACE = "anima_lora"
_registered = None
_registration_lock = threading.Lock()
_DENSE_KEYS = frozenset(
    (
        "q",
        "k",
        "v",
        "dropout_p",
        "softmax_scale",
        "causal",
        "window_size",
        "softcap",
        "bhsd",
    )
)


# Pybind exposes anonymous arguments on some DTK builds. The option block
# starts at dropout_p and ends with the optional generator in both kernels.
_OPTIONS = ("float", "float", "bool", "int", "int", "float", "bool", "Generator")
_FWD_TYPES = ("Tensor",) * 5 + _OPTIONS + ("bool", "Tensor", "float")
_BWD_TYPES = ("Tensor",) * 10 + _OPTIONS + ("Tensor", "bool")


def _matches_signature(fn, name, types, positions):
    """Check DTK's positional ABI without probing a kernel or initializing a GPU."""
    if not callable(fn):
        return False
    try:
        params = tuple(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        # pybind11 commonly exposes only "fwd(arg0: torch.Tensor, ...)".
        doc = getattr(fn, "__doc__", None)
        if not isinstance(doc, str):
            return False
        match = re.match(rf"\s*{name}\(([^()]*)\)", doc)
        if not match:
            return False
        fields = match[1].split(",")
        if len(fields) != len(types):
            return False
        names = [field.partition(":")[0].strip() for field in fields]
        anonymous = names == [f"arg{i}" for i in range(len(types))]
        if anonymous or any(":" in field for field in fields):
            for field, kind in zip(fields, types):
                # Accept both float/int and typing.SupportsFloat/SupportsInt.
                annotation = field.partition(":")[2].partition("=")[0]
                if not re.search(rf"\b(?:Supports)?{kind}\b", annotation, re.I):
                    return False
        if anonymous:
            return True
    else:
        if len(params) != len(types) or any(
            p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params
        ):
            return False
        names = [p.name for p in params]
    return all(names[i] == key for i, key in positions.items())


def _supports_dtk(extension):
    # Validate both the ordinary FA2 arguments and the vendor-specific tail.
    # Anonymous pybind parameters have types but no semantic names.
    return _matches_signature(
        getattr(extension, "fwd", None),
        "fwd",
        _FWD_TYPES,
        {0: "q", 1: "k", 2: "v", 7: "causal", 13: "bhsd", 14: "s_aux"},
    ) and _matches_signature(
        getattr(extension, "bwd", None),
        "bwd",
        _BWD_TYPES,
        {
            0: "dout",
            1: "q",
            2: "k",
            3: "v",
            12: "causal",
            16: "deterministic",
            18: "rng_state",
            19: "bhsd",
        },
    )


def _last_dim_contiguous(x):
    return x if x.stride(-1) == 1 else x.contiguous()


def _define_forward(extension):
    @torch.library.custom_op(
        f"{_OP_NAMESPACE}::hip_flash_dense_fwd",
        mutates_args=(),
        tags=(torch.Tag.nondeterministic_seeded,),
    )
    def dense_fwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        dropout_p: float,
        scale: float,
        causal: bool,
        left: int,
        right: int,
        softcap: float,
        bhsd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # out aliases out_padded for aligned heads. Only the latter may escape
        # the custom op, and backward needs it at full width.
        _, _, _, _, out_padded, lse, _, rng_state, _ = extension.fwd(
            q,
            k,
            v,
            None,
            None,
            dropout_p,
            scale,
            causal,
            left,
            right,
            softcap,
            False,
            None,
            bhsd,
            None,
            0.0,
        )
        return out_padded, lse, rng_state

    @dense_fwd.register_fake
    def fake_fwd(q, k, v, dropout_p, scale, causal, left, right, softcap, bhsd):
        heads, length = (q.shape[1], q.shape[2]) if bhsd else (q.shape[2], q.shape[1])
        return (
            torch.empty_like(q),
            q.new_empty((q.shape[0], heads, length), dtype=torch.float32),
            q.new_empty((2,), dtype=torch.int64),
        )

    return dense_fwd


def _define_backward(extension):
    @torch.library.custom_op(
        f"{_OP_NAMESPACE}::hip_flash_dense_bwd",
        mutates_args=(),
        tags=(torch.Tag.nondeterministic_bitwise,),
    )
    def dense_bwd(
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out_padded: torch.Tensor,
        lse: torch.Tensor,
        rng_state: torch.Tensor,
        dropout_p: float,
        scale: float,
        causal: bool,
        left: int,
        right: int,
        softcap: float,
        bhsd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        dq, dk, dv, _ = extension.bwd(
            _last_dim_contiguous(dout),
            q,
            k,
            v,
            out_padded,
            lse,
            dq,
            dk,
            dv,
            None,
            dropout_p,
            scale,
            causal,
            left,
            right,
            softcap,
            False,
            None,
            rng_state,
            bhsd,
        )
        return dq, dk, dv

    @dense_bwd.register_fake
    def fake_bwd(dout, q, k, v, out_padded, lse, rng_state, *params):
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    return dense_bwd


def _define_ops(extension):
    dense_fwd = _define_forward(extension)
    dense_bwd = _define_backward(extension)

    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:3], *output)
        ctx.params = inputs[3:]
        ctx.mark_non_differentiable(output[1], output[2])
        ctx.set_materialize_grads(False)

    def backward(ctx, dout, _dlse, _drng):
        grads = dense_bwd(dout, *ctx.saved_tensors, *ctx.params)
        return grads + (None,) * len(ctx.params)

    dense_fwd.register_autograd(backward, setup_context=setup_context)
    return dense_fwd


def register_ops(extension):
    """Return the registered forward op, or None for an unsupported provider."""
    global _registered
    setting = os.getenv("DRAGON_HIP_FA2_CUSTOMOP")
    if setting == "0":
        return None
    if not _supports_dtk(extension):
        if extension is not None or setting == "1":
            warnings.warn(
                "Cannot verify DTK flash_attn_cuda signatures (fwd: 16 arguments, "
                "bwd: 20 arguments), using native FA2.",
                RuntimeWarning,
                stacklevel=2,
            )
        return None
    if not callable(getattr(torch.library, "custom_op", None)):
        return None
    with _registration_lock:
        if _registered is None:
            try:
                _registered = (extension, _define_ops(extension))
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                warnings.warn(
                    f"Could not register HIP FlashAttention custom ops, using native FA2: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return None
        # Never silently rebind a live graph to a different extension.
        return _registered[1] if _registered[0] is extension else None


def _dense(
    op,
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    *,
    bhsd=False,
):
    width = q.shape[-1]
    if softmax_scale is None:
        softmax_scale = width**-0.5
    # Keep padded Q/K/V in the autograd context without returning input aliases
    # from the op. Autograd also pads dout and crops the three input gradients.
    if width % 8:
        pad = (0, 8 - width % 8)
        q, k, v = F.pad(q, pad), F.pad(k, pad), F.pad(v, pad)
    out, _, _ = op(
        _last_dim_contiguous(q),
        _last_dim_contiguous(k),
        _last_dim_contiguous(v),
        dropout_p,
        softmax_scale,
        causal,
        window_size[0],
        window_size[1],
        softcap,
        bhsd,
    )
    return out[..., :width] if width % 8 else out


def wrap_flash_attn_func(interface):
    original = interface.flash_attn_func
    op = register_ops(getattr(interface, "flash_attn_cuda", None))
    if op is None:
        return original

    def flash_attn_func(*args, **kwargs):
        # Preserve the exact provider call for alibi_slopes, deterministic,
        # return_attn_probs, s_aux and any vendor-specific positional tail.
        if len(args) > 8 or any(key not in _DENSE_KEYS for key in kwargs):
            return original(*args, **kwargs)
        return _dense(op, *args, **kwargs)

    return flash_attn_func
