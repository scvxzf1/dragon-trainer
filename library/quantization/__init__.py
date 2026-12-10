"""Shared quantization API with lightweight manifest inspection."""
from importlib import import_module

from ._hybrid_spec import HiggsConfig, estimate_weight_bytes
from .constants import STATE_KEYS
from .hybrid_manifest import (
    build_hybrid_manifest,
    inspect_hybrid_manifest,
    save_hybrid_manifest,
    validate_hybrid_manifest,
)
from .policy import ALL_LINEAR_POLICY, ANIMA_SELECTIVE_POLICY, AQLORA_POLICY, POLICY

__all__ = [
    'ALL_LINEAR_POLICY',
    'ANIMA_SELECTIVE_POLICY',
    'AQLORA_POLICY',
    'MANIFEST_KEY',
    'POLICY',
    'STATE_KEYS',
    'BF16AutocastLinear4bit',
    'HiggsConfig',
    'HybridLayerScore',
    'HybridQuantPlan',
    'HybridWeightSource',
    'build_hybrid_manifest',
    'compare_hybrid_rd',
    'estimate_weight_bytes',
    'inspect_hybrid_manifest',
    'inspect_mixed_nf4',
    'is_attention_projection',
    'load_mixed_nf4_into',
    'plan_aqlora_mixed_nf4',
    'plan_hybrid_quantization',
    'quant_state',
    'restore_nf4_linear',
    'save_hybrid_manifest',
    'save_mixed_nf4',
    'save_mixed_nf4_state_dict',
    'score_nf4_reconstruction_errors',
    'validate_hybrid_manifest',
    'validate_mixed_nf4_payload',
]


def __getattr__(name):
    if name in {'MANIFEST_KEY', 'inspect_mixed_nf4', 'validate_mixed_nf4_payload'}:
        return getattr(import_module('.format', __name__), name)
    if name in {'HybridLayerScore', 'HybridQuantPlan', 'HybridWeightSource', 'plan_hybrid_quantization',
                'compare_hybrid_rd', 'is_attention_projection'}:
        return getattr(import_module('.hybrid_scorer', __name__), name)
    if name in {'load_mixed_nf4_into', 'save_mixed_nf4', 'save_mixed_nf4_state_dict'}:
        return getattr(import_module('.mixed_nf4', __name__), name)
    if name in {'plan_aqlora_mixed_nf4', 'score_nf4_reconstruction_errors'}:
        return getattr(import_module('.aqlora', __name__), name)
    if name in {'BF16AutocastLinear4bit', 'quant_state', 'restore_nf4_linear'}:
        return getattr(import_module('.nf4', __name__), name)
    raise AttributeError(name)
