"""Experimental resident INT8 bases with unmodified floating-point adapters."""

from ._linear import BACKENDS
from .moss_hook import (
    ComposableSummary,
    apply_composable_int8_to_model,
    apply_composable_int8_to_moss,
    resolve_backend,
)

__all__ = [
    "BACKENDS",
    "ComposableSummary",
    "apply_composable_int8_to_model",
    "apply_composable_int8_to_moss",
    "resolve_backend",
]
