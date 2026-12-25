"""Compile tuning and LoKr checkpoint budgets for the runtime harness.

Look up nested helpers on the harness at each call site. Module iteration
and budget estimation can install overrides while compilation is in progress.
"""

from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger("library.runtime.harness")


def _apply_activation_memory_budget(
    budget: float, *, grad_ckpt: bool, logger: logging.Logger = log
) -> None:
    """Cap the AOT min-cut partitioner's saved-for-backward set.

    The 2026-06-10 custom-autograd removal silently grew that set: the old
    ``LoRADownProjectFn`` was an explicit autograd boundary (save bf16 x +
    weight, recompute casts in backward), and once the rank path became plain
    traceable ops the partitioner chose to save ~0.8 GB more intermediates per
    step — first-step OOM on 16 GB at 4200 tokens without grad-ckpt.
    ``budget < 1.0`` makes it recompute cheap intermediates instead; 0.85
    reproduces the pre-removal footprint at identical step time (1.02 vs
    1.01 s/it, bench 2026-06-10).

    Must be set BEFORE the block compile — partitioning happens at
    first-forward compile, and this is a plain module attr (no ContextVar
    revert, unlike dynamo's recompile_limit). Skipped under gradient
    checkpointing: the budget repartitions the joint graph, so checkpoint's
    recompute pass can select a different graph than forward →
    ``CheckpointError`` (saved-vs-recomputed metadata mismatch, torch
    #166926). Ckpt already minimizes saved activations, so the cap buys
    nothing there.
    """
    if budget < 1.0 and not grad_ckpt:
        import torch._functorch.config as _functorch_config

        _functorch_config.activation_memory_budget = budget
        logger.info(
            "torch.compile activation_memory_budget = %.3g "
            "(partitioner recomputes cheap intermediates in backward)",
            budget,
        )
    elif budget < 1.0:
        logger.info(
            "activation_memory_budget ignored: incompatible with "
            "gradient_checkpointing (and redundant under it)"
        )


def _apply_partitioner_tuning(
    *,
    recompute_views: bool,
    aggressive_recomputation: bool,
    grad_ckpt: bool,
    logger: logging.Logger = log,
) -> None:
    """Tune AOT partitioner save/recompute heuristics for compiled training."""
    if not (recompute_views or aggressive_recomputation):
        return
    if grad_ckpt:
        logger.info(
            "partitioner tuning (recompute_views=%s, aggressive_recomputation=%s) "
            "ignored: incompatible with gradient_checkpointing (and redundant "
            "under it)",
            recompute_views,
            aggressive_recomputation,
        )
        return
    import torch._functorch.config as _functorch_config

    if recompute_views:
        _functorch_config.recompute_views = True
    if aggressive_recomputation:
        _functorch_config.aggressive_recomputation = True
    logger.info(
        "partitioner tuning: recompute_views=%s aggressive_recomputation=%s",
        recompute_views,
        aggressive_recomputation,
    )


def _apply_cudagraph_skip_dynamic(
    mode: Optional[str], *, logger: logging.Logger = log
) -> None:
    """Opt-in: skip CUDAGraph capture for dynamic-shape graphs (env toggle).

    Under ``mode='reduce-overhead'`` inductor records a fresh CUDAGraph per
    distinct input size. Free-fit's native-shape bucketing populates many
    distinct seq lengths per tier, so inductor records one graph per size
    (the "observed N distinct sizes" warning) — each pinning its own static
    I/O buffers in the cudagraph pool, which fights the OOM the partitioner
    budget is already managing. Setting
    ``triton.cudagraph_skip_dynamic_graphs=True`` keeps CUDAGraphs only for
    fully-static graphs and runs the dynamic-seq blocks as ordinary inductor
    launches. Env-gated so it's a clean A/B against plain ``reduce-overhead``;
    a no-op unless cudagraphs are actually active (reduce-overhead /
    max-autotune).
    """
    from library.runtime.harness import os

    if os.environ.get("ANIMA_CUDAGRAPH_SKIP_DYNAMIC", "0") not in ("1", "true", "True"):
        return
    if mode not in ("reduce-overhead", "max-autotune"):
        logger.info(
            "ANIMA_CUDAGRAPH_SKIP_DYNAMIC set but mode=%r has no cudagraphs — no-op",
            mode,
        )
        return
    import torch._inductor.config as _inductor_config

    _inductor_config.triton.cudagraph_skip_dynamic_graphs = True
    logger.info(
        "cudagraph_skip_dynamic_graphs = True "
        "(dynamic-seq blocks run as inductor launches; cudagraphs only for static graphs)"
    )


def _lokr_compile_signature(module: object) -> Optional[tuple[object, ...]]:
    w1 = getattr(module, "lokr_w1", None)
    w2 = getattr(module, "lokr_w2", None)
    w2a = getattr(module, "lokr_w2_a", None)
    w2b = getattr(module, "lokr_w2_b", None)
    if w1 is None or (w2 is None and (w2a is None or w2b is None)):
        return None
    return (
        tuple(getattr(w1, "shape", ())),
        tuple(getattr(w2, "shape", ())),
        tuple(getattr(w2a, "shape", ())),
        tuple(getattr(w2b, "shape", ())),
        int(getattr(module, "factor", 0) or 0),
        int(getattr(module, "in_dim", 0) or 0),
        int(getattr(module, "out_dim", 0) or 0),
        int(getattr(module, "lokr_factor_group_size", 0) or 0),
    )


def _estimate_lokr_recompile_limit(
    network: object,
    *,
    n_token_families: Optional[int],
) -> Optional[tuple[int, int, int]]:
    modules_fn = getattr(network, "modules", None)
    if not callable(modules_fn):
        return None

    from library.runtime import harness

    module_count = 0
    signatures: set[tuple[object, ...]] = set()
    for module in modules_fn():
        signature = harness._lokr_compile_signature(module)
        if signature is None:
            continue
        module_count += 1
        signatures.add(signature)

    if module_count == 0:
        return None

    family_count = int(n_token_families or 2)
    base_limit = 2 * family_count + 8
    # LoKrModule.forward is one bytecode shared by many patched Linear modules.
    # Full checkpoint recompute needs those module/dtype specializations to
    # stay resident instead of selecting a sibling Kronecker graph.
    limit = max(base_limit, 64, 2 * module_count + 8 * len(signatures) + 32)
    return limit, module_count, len(signatures)


def _disable_dynamo_lru_cache(*, logger: logging.Logger) -> bool:
    """Disable Dynamo graph LRU ordering for checkpoint recompute stability."""
    from library.runtime import harness

    try:
        eval_frame = harness.torch._C._dynamo.eval_frame
        setter = getattr(eval_frame, "_set_lru_cache", None)
        if not callable(setter):
            logger.warning(
                "Dynamo LRU cache ordering workaround unavailable: "
                "torch._C._dynamo.eval_frame._set_lru_cache is missing"
            )
            return False
        setter(False)
        logger.warning(
            "LoKr + full gradient_checkpointing + torch_compile: disabled "
            "Dynamo LRU graph ordering for checkpoint recompute stability"
        )
        return True
    except Exception as e:  # noqa: BLE001 - private torch API guard
        logger.warning(
            "Dynamo LRU cache ordering workaround failed (%s); checkpoint "
            "recompute may still select a sibling LoKr graph",
            e,
        )
        return False


def _pin_lokr_checkpoint_compile_budget(
    network: object,
    *,
    n_token_families: Optional[int],
    grad_ckpt: bool,
    logger: logging.Logger,
) -> None:
    if not grad_ckpt:
        return
    from library.runtime import harness

    estimate = harness._estimate_lokr_recompile_limit(
        network,
        n_token_families=n_token_families,
    )
    if estimate is None:
        return
    limit, module_count, signature_count = estimate
    from library.runtime.dynamo import pin_dynamo_limit

    effective_recompile = pin_dynamo_limit("recompile_limit", limit)
    accumulated_limit = max(1024, 4 * limit)
    effective_accumulated = pin_dynamo_limit(
        "accumulated_recompile_limit", accumulated_limit
    )
    lru_disabled = harness._disable_dynamo_lru_cache(logger=logger)
    logger.warning(
        "LoKr + full gradient_checkpointing + torch_compile: pinned Dynamo "
        "recompile_limit=%s and accumulated_recompile_limit=%s for %s LoKr "
        "modules across %s compile signatures (lru_cache_disabled=%s)",
        effective_recompile,
        effective_accumulated,
        module_count,
        signature_count,
        lru_disabled,
    )
