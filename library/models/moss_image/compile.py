"""Compile MOSS-Image inner block forwards after adapter patching."""

from __future__ import annotations

import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)


def compile_moss_blocks(
    model: nn.Module,
    *,
    backend: str = "inductor",
    mode: str | None = None,
    dynamic_seq: bool = True,
    scope: str = "resident",
) -> int:
    """Compile inner ``_forward`` / ``_forward_packed`` graphs for MOSS blocks.

    Keeps ``run_moss_block_sequence``, Python ``spans`` handling, gradient
    checkpointing, and block-swap scheduling strictly outside the compiled graph.
    Must be called after ``network.apply_to(...)`` and block-swap setup.
    """
    if backend == "cudagraphs" or mode not in (None, "", "default"):
        raise ValueError("MOSS-Image compile supports only non-CUDAGraph default mode")
    if scope not in ("resident", "all"):
        raise ValueError(f"unsupported MOSS-Image compile scope: {scope}")
    if getattr(model, "_moss_blocks_compiled", False):
        raise RuntimeError("MOSS-Image blocks are already compiled")

    layers = getattr(model, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        raise TypeError("MOSS-Image compile requires layers ModuleList")

    mixed_nf4 = getattr(model, "_mixed_nf4_family", None) == "moss_image"
    if mixed_nf4 and backend != "inductor":
        raise ValueError("MOSS-Image NF4 compile requires the inductor backend")
    compile_options = {"options": {"emulate_precision_casts": True}} if mixed_nf4 else {}
    # torch.compile rejects mode="default" together with custom options.
    compile_mode = None if compile_options else (mode or "default")

    blocks_to_swap = int(getattr(model, "blocks_to_swap", 0) or 0)
    count = len(layers)
    if blocks_to_swap > 0 and scope == "resident":
        count = max(0, count - blocks_to_swap)

    for block in layers[:count]:
        block._forward = torch.compile(
            block._forward,
            backend=backend,
            mode=compile_mode,
            dynamic=dynamic_seq,
            **compile_options,
        )
        block._forward_packed = torch.compile(
            block._forward_packed,
            backend=backend,
            mode=compile_mode,
            dynamic=dynamic_seq,
            **compile_options,
        )

    model._moss_blocks_compiled = True
    logger.info(
        "MOSS-Image compiled %s/%s block forwards (backend=%s, dynamic=%s, scope=%s)",
        count,
        len(layers),
        backend,
        dynamic_seq,
        scope,
    )
    return count
