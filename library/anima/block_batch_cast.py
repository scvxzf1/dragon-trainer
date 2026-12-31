"""Block-local casts for resident eager Anima training.

Integration point in library/training/bootstrap.py, immediately after
accelerator.unwrap_model(network).prepare_grad_etc(text_encoder, unet)::

    from library.anima.block_batch_cast import install_anima_block_batch_cast
    install_anima_block_batch_cast(accelerator.unwrap_model(unet))

At that point adapters are bound and placed, and PP has already branched off.
Set DRAGON_ANIMA_BATCH_CAST=0 before installation to keep the native casts.
"""

import os
from types import MethodType

import torch

from library.anima.models import Anima, Block
from networks.lora_modules.base import _batch_cast_parameters, batch_cast_lora_weights


_DEVICE_TYPE = "cuda"
_HALF_DTYPES = (torch.float16, torch.bfloat16)


def _eligible_projection(module: torch.nn.Module) -> bool:
    # apply_to binds the adapter's forward to the projection. Jetfire may have
    # released the dense weight to meta, so check placement on the masters.
    if "forward" not in vars(module):
        return False
    weight = getattr(module, "weight", None)
    dtype = weight.dtype if weight is not None else getattr(module, "compute_dtype", None)
    return dtype in _HALF_DTYPES and any(
        p.device.type == _DEVICE_TYPE for p in _batch_cast_parameters((module,), dtype)
    )


def _forward(self: Block, x_B_T_H_W_D: torch.Tensor, *args, **kwargs):
    # Block.forward checkpoints _forward itself. Each invocation needs a fresh
    # scope, including reentrant no-grad forward and early-stop SAC replay.
    if not torch.compiler.is_compiling() and x_B_T_H_W_D.device.type == _DEVICE_TYPE:
        # The residual stream can be FP32 even with half-precision projections.
        dtype = (
            torch.get_autocast_dtype(_DEVICE_TYPE)
            if torch.is_autocast_enabled(_DEVICE_TYPE) else x_B_T_H_W_D.dtype
        )
        if dtype in _HALF_DTYPES and not torch.is_inference_mode_enabled():
            with batch_cast_lora_weights(self._anima_cast_projections, dtype):
                return Block._forward(self, x_B_T_H_W_D, *args, **kwargs)
    return Block._forward(self, x_B_T_H_W_D, *args, **kwargs)


def install_anima_block_batch_cast(unet: torch.nn.Module) -> int:
    """Install once per eligible block and return the number newly wrapped."""
    if torch.compiler.is_compiling() or os.getenv("DRAGON_ANIMA_BATCH_CAST") == "0":
        return 0
    if not isinstance(unet, Anima) or unet.blocks_to_swap or unet.offloader is not None:
        return 0

    installed = 0
    for block in unet.blocks:
        # Preserve compiled/dynamic-seq callables and any existing custom inner.
        if type(block) is not Block or "_forward" in vars(block) or block._compiled_call_impl is not None:
            continue
        # can_defer_anima_down requires an unmodified _forward. FP32 residuals
        # already preclude that BF16-only checkpoint path.
        if getattr(block, "_jetfire_down_checkpoint", False) and not block.fp32_residual:
            continue
        projections = tuple(module for module in block.modules() if _eligible_projection(module))
        if projections:
            # Cache only the projection identities. The shared context rechecks
            # hooks, trainability, device and dtype on every forward/replay.
            block._anima_cast_projections = projections
            block._forward = MethodType(_forward, block)
            installed += 1
    return installed
