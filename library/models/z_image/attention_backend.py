"""Z-Image attention backend selection for Diffusers transformers."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from contextlib import AbstractContextManager
from enum import Enum

import torch

from library.runtime.device_backend import is_rocm_backend

Z_IMAGE_ATTENTION_MODES = frozenset({"torch", "flash"})


def normalize_z_image_attention_mode(value: object) -> str:
    mode = str(value or "flash").strip().lower().replace("-", "_")
    if mode in {"sdpa", "native"}:
        return "torch"
    if mode not in Z_IMAGE_ATTENTION_MODES:
        raise ValueError(
            "Z-Image attn_mode supports only 'torch' (native SDPA) and "
            f"'flash' (Diffusers FlashAttention varlen); got {value!r}"
        )
    return mode


def _load_diffusers_attention_api() -> tuple[
    type[Enum],
    Callable[[object], AbstractContextManager[None]],
    type[object],
]:
    try:
        from diffusers.models import AttentionBackendName, attention_backend
        from diffusers.models.transformers.transformer_z_image import (
            ZSingleStreamAttnProcessor,
        )
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "Z-Image attn_mode='flash' requires a Diffusers build with the "
            "flash_varlen attention backend"
        ) from exc
    return AttentionBackendName, attention_backend, ZSingleStreamAttnProcessor


def _dragon_flash_available(dtype: torch.dtype | None) -> bool:
    if dtype != torch.bfloat16 or not is_rocm_backend() or not torch.cuda.is_available():
        return False
    from networks import attention_dispatch

    return (
        attention_dispatch.flash_attn_func is not None
        and attention_dispatch.flash_attn_varlen_func is not None
        and attention_dispatch.flash_attn_available_for_dtype(dtype)
    )


def prepare_z_image_attention(
    model: object,
    mode: object,
    *,
    dtype: torch.dtype | None,
) -> str:
    """Install the requested backend without changing Diffusers global state.

    Flash uses the variable-length backend for padding masks. Equal-length
    inputs without a mask can use the dense kernel on the same processor.
    """

    normalized = normalize_z_image_attention_mode(mode)
    if normalized == "flash" and dtype != torch.bfloat16:
        raise RuntimeError(
            f"Z-Image attn_mode='flash' is validated only for bf16 compute; got {dtype}"
        )

    backend_names, backend_context, processor_type = _load_diffusers_attention_api()
    hip_native = normalized == "torch" and is_rocm_backend()
    use_dragon_flash = False
    if normalized == "flash":
        flash_backend = backend_names.FLASH_VARLEN
        try:
            # The public context performs Diffusers' dependency/kernel checks
            # and restores the previous global backend on exit.
            with backend_context(flash_backend):
                pass
        except (ImportError, RuntimeError, ValueError) as exc:
            if _dragon_flash_available(dtype):
                # Older Diffusers builds (e.g. 0.38.0 on DTK 26.04) look up
                # _wrapped_flash_attn_backward which flash_attn 2.6.x lacks.
                # Route directly through Dragon's HIP-compatible FA2 dispatch.
                use_dragon_flash = True
            else:
                raise RuntimeError(
                    "Z-Image attn_mode='flash' requires the Diffusers "
                    "flash_varlen backend and a compatible FlashAttention 2 provider"
                ) from exc

    configured = 0
    modules = getattr(model, "modules", None)
    if not callable(modules):
        raise TypeError("Z-Image transformer does not expose modules()")
    for module in modules():
        processor = getattr(module, "processor", None)
        if not isinstance(processor, processor_type):
            continue
        if normalized == "flash":
            if use_dragon_flash:
                processor._attention_backend = flash_backend
            else:
                setter = getattr(module, "set_attention_backend", None)
                if callable(setter):
                    setter(flash_backend.value)
                else:
                    processor._attention_backend = flash_backend
        elif hip_native:
            # Native SDPA needs a per-call guard even when fusion is disabled.
            from .eager_fusion import install_z_image_hip_sdpa

            install_z_image_hip_sdpa(module)
        else:
            processor._attention_backend = None
        configured += 1

    if configured == 0:
        raise RuntimeError(
            "Z-Image transformer has no ZSingleStreamAttnProcessor instances; "
            "cannot configure its attention backend"
        )
    if normalized == "flash" and (use_dragon_flash or hasattr(backend_names, "FLASH")):
        from .eager_fusion import install_z_image_flash_processors

        install_z_image_flash_processors(model, use_dragon_flash=use_dragon_flash)
    if "library.ops" in sys.modules or os.environ.get("DRAGON_DIT_TRITON_FUSION"):
        from library.ops import dit_triton_fusion_mode

        if dit_triton_fusion_mode() != "off":
            from .eager_fusion import install_z_image_eager_fusion

            install_z_image_eager_fusion(model)
    return normalized


__all__ = [
    "Z_IMAGE_ATTENTION_MODES",
    "normalize_z_image_attention_mode",
    "prepare_z_image_attention",
]
