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
    'BlockInt8Bytes',
    'BlockInt8Tensor',
    'ComposableSummary',
    'Fp8ApplySummary',
    'Fp8Linear',
    'HiggsConfig',
    'HybridLayerScore',
    'HybridQuantPlan',
    'HybridWeightSource',
    'JetfireApplySummary',
    'JetfireFusedNonlinearSummary',
    'JetfireLinearFunction',
    'JetfireReplaceSummary',
    'JetfireTritonLinear',
    'JetfireTritonLinearFunction',
    'PackedBlockInt8Matrix',
    'QtipAqloraSummary',
    'QTIP_AQLORA_POLICY',
    'QTIP_MANIFEST_KEY',
    'QtipConfig',
    'QtipReferenceLinear',
    'QtipTrellisTensor',
    'QtipTritonLinear',
    'apply_composable_int8_to_model',
    'apply_fp8_to_training_model',
    'apply_jetfire_to_training_model',
    'apply_jetfire_fused_nonlinear',
    'apply_qtip_aqlora_to_model',
    'block_int8_matmul',
    'build_hybrid_manifest',
    'compare_hybrid_rd',
    'dequantize_block_int8_2d',
    'decode_e8m0_scales_u8',
    'decode_qtip_states',
    'dequantize_qtip_trellis',
    'estimate_block_int8_bytes',
    'estimate_qtip_bytes',
    'estimate_weight_bytes',
    'fused_gelu_quantize_block_int8_2d',
    'fused_norm_mod_quantize_block_int8_2d',
    'fused_situ_glu_quantize_block_int8_2d',
    'fused_swiglu_quantize_block_int8_2d',
    'inspect_hybrid_manifest',
    'inspect_mixed_nf4',
    'inspect_qtip_checkpoint',
    'is_attention_projection',
    'jetfire_linear',
    'jetfire_triton_linear',
    'jetfire_triton_prequantized_linear',
    'load_mixed_nf4_into',
    'load_qtip_into',
    'pack_fp8_weight',
    'pack_reference_to_triton',
    'plan_aqlora_mixed_nf4',
    'plan_hybrid_quantization',
    'plan_qtip_aqlora_layers',
    'probe_fp8_hardware_support',
    'quantize_block_int8_2d',
    'quantize_qtip_trellis',
    'quant_state',
    'qtip_triton_linear',
    'replace_linear_with_jetfire_triton',
    'require_fp8_hardware_support',
    'restore_nf4_linear',
    'save_hybrid_manifest',
    'save_mixed_nf4',
    'save_mixed_nf4_state_dict',
    'save_qtip_checkpoint',
    'score_nf4_reconstruction_errors',
    'triton_block_int8_matmul',
    'triton_quantize_block_int8_2d',
    'unpack_triton_to_reference',
    'validate_hybrid_manifest',
    'validate_mixed_nf4_payload',
    'validate_qtip_payload',
]


def __getattr__(name):
    if name in {'ComposableSummary', 'apply_composable_int8_to_model'}:
        return getattr(import_module('.composable_int8', __name__), name)
    if name in {'Fp8ApplySummary', 'apply_fp8_to_training_model'}:
        return getattr(import_module('.fp8_wiring', __name__), name)
    if name in {'Fp8Linear', 'pack_fp8_weight', 'probe_fp8_hardware_support', 'require_fp8_hardware_support'}:
        return getattr(import_module('.fp8_linear', __name__), name)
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
    if name in {'BlockInt8Bytes', 'BlockInt8Tensor', 'block_int8_matmul', 'dequantize_block_int8_2d',
                'estimate_block_int8_bytes', 'quantize_block_int8_2d'}:
        return getattr(import_module('.jetfire_block_int8', __name__), name)
    if name in {'JetfireLinearFunction', 'jetfire_linear'}:
        return getattr(import_module('.jetfire_autograd', __name__), name)
    if name in {'JetfireReplaceSummary', 'replace_linear_with_jetfire_triton'}:
        return getattr(import_module('.jetfire_runtime', __name__), name)
    if name in {'JetfireApplySummary', 'apply_jetfire_to_training_model'}:
        return getattr(import_module('.jetfire_wiring', __name__), name)
    if name in {'JetfireFusedNonlinearSummary', 'apply_jetfire_fused_nonlinear'}:
        return getattr(import_module('.jetfire_fused_wiring', __name__), name)
    if name in {'fused_gelu_quantize_block_int8_2d', 'fused_swiglu_quantize_block_int8_2d',
                'fused_situ_glu_quantize_block_int8_2d', 'fused_norm_mod_quantize_block_int8_2d'}:
        return getattr(import_module('.jetfire_fused_nonlinear', __name__), name)
    if name in {'JetfireTritonLinear', 'JetfireTritonLinearFunction', 'PackedBlockInt8Matrix',
                'jetfire_triton_prequantized_linear',
                'decode_e8m0_scales_u8', 'jetfire_triton_linear', 'pack_reference_to_triton',
                'triton_block_int8_matmul', 'triton_quantize_block_int8_2d', 'unpack_triton_to_reference'}:
        return getattr(import_module('.jetfire_triton', __name__), name)
    if name == 'QtipReferenceLinear':
        return getattr(import_module('.qtip_linear', __name__), name)
    if name in {'QtipTritonLinear', 'qtip_triton_linear'}:
        return getattr(import_module('.qtip_triton', __name__), name)
    if name in {'QtipAqloraSummary', 'plan_qtip_aqlora_layers', 'apply_qtip_aqlora_to_model'}:
        return getattr(import_module('.qtip_aqlora', __name__), name)
    if name in {'QTIP_MANIFEST_KEY', 'QTIP_AQLORA_POLICY', 'inspect_qtip_checkpoint', 'validate_qtip_payload'}:
        return getattr(import_module('.qtip_format', __name__), name)
    if name in {'load_qtip_into', 'save_qtip_checkpoint'}:
        return getattr(import_module('.qtip_checkpoint', __name__), name)
    if name in {'QtipConfig', 'QtipTrellisTensor', 'decode_qtip_states', 'dequantize_qtip_trellis',
                'estimate_qtip_bytes', 'quantize_qtip_trellis'}:
        return getattr(import_module('.qtip_trellis', __name__), name)
    raise AttributeError(name)
