"""Producer-protocol metric collection.

Every metric source — the LoRA network, the postfix network, each method
adapter — implements ``metrics(ctx) -> dict[str, float]``. The trainer
collects from a flat list of producers at log-step cadence; there is no
registry of free functions, no shared scratch dict, and no
``getattr(network, "_last_xxx", None)`` rummaging across module boundaries.

Adding a metric means editing the owner that already holds the underlying
state — same file as the loss / forward / scheduler that produces the value.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Protocol

import torch

logger = logging.getLogger(__name__)
_warned_producer_types: set[type] = set()


@dataclass
class MetricContext:
    """What every producer is handed.

    ``network`` is included so adapters can read network-level stashes that
    the loss code writes (the loss code has no adapter handle). Producers
    ignore fields they don't need.
    """

    args: object
    network: object


class MetricProducer(Protocol):
    """Anything that can emit log keys from ``metrics(ctx)``.

    Implementers: ``LoRANetwork``, ``PostfixNetwork``, ``MethodAdapter``
    subclasses. Returning an empty dict is fine and cheap — the trainer
    collects on every log step regardless of which methods are active.
    """

    def metrics(self, ctx: MetricContext) -> dict[str, float]: ...


def collect_metrics(
    producers: Iterable[MetricProducer], ctx: MetricContext
) -> dict[str, float]:
    """Run each producer under ``no_grad`` and merge results.

    Propagate out-of-memory and CUDA failures. For other failures, warn
    once per producer type and continue collecting from the rest.
    """
    out: dict[str, float] = {}
    with torch.no_grad():
        for producer in producers:
            fn = getattr(producer, "metrics", None)
            if fn is None:
                continue
            try:
                values = fn(ctx)
            except (MemoryError, torch.OutOfMemoryError):
                raise
            except Exception as exc:
                if isinstance(exc, RuntimeError):
                    message = str(exc).lower()
                    if "out of memory" in message or "cuda" in message:
                        raise
                producer_type = type(producer)
                if producer_type not in _warned_producer_types:
                    _warned_producer_types.add(producer_type)
                    logger.warning(
                        "Metric producer %s failed (%s: %s)",
                        producer_type.__name__, type(exc).__name__, exc,
                    )
                continue
            if values:
                out.update(values)
    return out
