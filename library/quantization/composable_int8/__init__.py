"""Experimental resident MOSS INT8 bases with unmodified floating-point adapters."""

from ._linear import BACKENDS
from .moss_hook import ComposableSummary, apply_composable_int8_to_moss

__all__ = ["BACKENDS", "ComposableSummary", "apply_composable_int8_to_moss"]
