"""Compile Qwen Image 2.1 blocks after LoRA has patched their Linear forwards."""

from __future__ import annotations

from collections.abc import Mapping
import logging

import torch
from torch import nn

from library.runtime.device_backend import is_rocm_backend


logger = logging.getLogger(__name__)


def _inductor_options(*, mixed_nf4: bool, experiment: bool) -> dict[str, bool]:
    hip = is_rocm_backend()
    if not (hip or mixed_nf4 or experiment):
        return {}

    from torch._inductor import config

    options = {}
    triton = getattr(config, "triton", None)
    if mixed_nf4 or experiment:
        # Fusion can remove eager BF16 rounding boundaries and amplify LoRA
        # gradient differences. Never silently drop this precision contract.
        if getattr(config, "emulate_precision_casts", None) is None:
            raise RuntimeError("Qwen NF4 compile requires Inductor emulate_precision_casts")
        options["emulate_precision_casts"] = True
    # Keep optional reduction schedules off on HIP wave64. DTK builds may
    # omit individual keys, and torch.compile rejects unknown options.
    if hip and getattr(triton, "mix_order_reduction", None) is not None:
        options["triton.mix_order_reduction"] = False
    if hip or experiment:
        if getattr(triton, "persistent_reductions", None) is not None:
            options["triton.persistent_reductions"] = False
        elif experiment:
            raise RuntimeError("Qwen NF4 compile experiment requires Inductor triton.persistent_reductions")
    return options


def compile_qwen_image_2_1_blocks(
    model: nn.Module,
    *,
    backend: str = "inductor",
    mode: str | None = None,
    dynamic_seq: bool = True,
    scope: str = "all",
    experiment_args=None,
    network=None,
) -> int:
    """Compile inner block forwards, leaving swap dispatch outside the graph."""
    if backend == "cudagraphs" or mode not in (None, "default"):
        raise ValueError("Qwen Image 2.1 compile supports only non-CUDAGraph default mode")
    if scope not in ("resident", "all"):
        raise ValueError(f"unsupported Qwen Image 2.1 compile scope: {scope}")
    mixed_nf4 = getattr(model, "_mixed_nf4_family", None) == "qwen_image_2_1"
    if mixed_nf4 and backend != "inductor":
        raise ValueError("Qwen Image 2.1 NF4 compile requires the inductor backend")
    if getattr(model, "_qwen_image_2_1_blocks_compiled", False):
        raise RuntimeError("Qwen Image 2.1 blocks are already compiled")

    experiment_values = (dict(experiment_args) if isinstance(experiment_args, Mapping)
                         else vars(experiment_args)) if experiment_args is not None else {}
    experiment = experiment_values.get("qwen_nf4_compile_experiment") is True
    if experiment and (backend != "inductor" or dynamic_seq or scope != "all"):
        raise ValueError("Qwen NF4 experiment requires static all-scope inductor compile")

    blocks = getattr(model, "transformer_blocks", None)
    if not isinstance(blocks, nn.ModuleList):
        raise TypeError("Qwen Image 2.1 compile requires transformer_blocks ModuleList")
    if experiment:
        from .nf4_compile_runtime import check_nf4_compile_backend, prepare_qwen_nf4_compile_experiment

        # A direct compile call can bypass the session. Report a missing NF4
        # backend before probing version-dependent Inductor options.
        check_nf4_compile_backend(experiment=True)
    elif mixed_nf4:
        from .nf4_compile_runtime import require_nf4_linear_type

        require_nf4_linear_type()
        # compile_segments has no way to pass the required precision options.
        if any(getattr(block, "_qwen_segmented_forward", None) is not None for block in blocks):
            raise ValueError("Qwen NF4 compile does not support segmented block forwards")
    options = _inductor_options(mixed_nf4=mixed_nf4, experiment=experiment) if backend == "inductor" else {}
    if experiment:
        prepare_qwen_nf4_compile_experiment(model, network, experiment_args)
    # torch.compile rejects even mode="default" together with custom options.
    compile_options = {"options": options} if options else {"mode": mode}
    adapter = getattr(model, "_qwen_image_2_1_block_swap_adapter", None)
    count = len(blocks)
    if adapter is not None and scope == "resident":
        count -= model.blocks_to_swap
    source = adapter.inner_forwards if adapter is not None else [block.forward for block in blocks]
    compiled = []
    for block, forward in zip(blocks[:count], source[:count]):
        segmented = getattr(block, "_qwen_segmented_forward", None)
        if segmented is not None:
            segmented.compile_segments(backend=backend, mode=mode, dynamic=dynamic_seq)
            compiled.append(forward)
        else:
            compiled.append(torch.compile(
                forward, backend=backend, dynamic=dynamic_seq, **compile_options,
            ))
    if adapter is not None:
        adapter.inner_forwards[:count] = compiled
    else:
        for block, forward in zip(blocks, compiled):
            block.forward = forward
    model._qwen_image_2_1_blocks_compiled = True
    logger.info(
        "Qwen Image 2.1 compiled %s/%s block forwards (backend=%s, dynamic=%s)",
        count,
        len(blocks),
        backend,
        dynamic_seq,
    )
    return count
