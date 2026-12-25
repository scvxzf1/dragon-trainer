"""Append-only profiling helpers for runtime block swapping."""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)


class BlockSwapProfiler:
    """Append-only JSONL writer for block-swap transfer/wait observations."""

    def __init__(self, path: str):
        self.path = str(path)
        self._lock = threading.Lock()
        self._seq = 0
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)

    def write(self, event: dict[str, Any]) -> None:
        self.write_many([event])

    def write_many(self, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        try:
            with self._lock:
                with open(self.path, "a", encoding="utf-8") as f:
                    for event in events:
                        self._seq += 1
                        payload = {"seq": self._seq, **event}
                        try:
                            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
                        except (TypeError, ValueError) as exc:
                            logger.debug(
                                "Block swap profiler write failed for event %d (%s)",
                                self._seq, type(exc).__name__,
                            )
        except OSError as exc:
            logger.debug("Block swap profiler write failed (%s)", type(exc).__name__)


def _resolve_profiler(profile_jsonl: Optional[Union[str, BlockSwapProfiler]]):
    if isinstance(profile_jsonl, BlockSwapProfiler):
        return profile_jsonl
    if profile_jsonl is None:
        return None
    path = str(profile_jsonl).strip()
    if not path or path.lower() in {"off", "none", "false", "0"}:
        return None
    return BlockSwapProfiler(path)
