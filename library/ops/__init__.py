"""Shared Eager-First Triton fusion primitives for Dragon Trainer DiT families."""

from .activations import (
    fused_sigmoid_gate_mul,
    fused_situ_glu,
    fused_swiglu,
    fused_swiglu_packed,
)
from .fusion_config import (
    DIT_TRITON_FUSION_CHOICES,
    act_fusion_enabled,
    configure_dit_triton_fusion,
    dit_triton_fusion_includes_pack,
    dit_triton_fusion_mode,
    effective_moss_fusion_flags,
    norm_fusion_enabled,
    normalize_dit_triton_fusion,
    log_dit_triton_fusion_summary,
    pack_fusion_enabled,
    rope_fusion_enabled,
    set_dit_triton_fusion_mode,
)
from .norm_mod import (
    fused_layernorm_mod,
    fused_residual_gate,
    fused_residual_gate_norm_mod,
    fused_residual_gate_rmsnorm,
    fused_rmsnorm,
    fused_rmsnorm_mod,
)
from .packed_linear import (
    FrozenPackedLinear,
    extract_lora_adapters,
    pack_frozen_linears,
)
from .rope import fused_qknorm_rope_2x2, fused_qknorm_rope_cos_sin

__all__ = [
    "DIT_TRITON_FUSION_CHOICES",
    "FrozenPackedLinear",
    "act_fusion_enabled",
    "configure_dit_triton_fusion",
    "dit_triton_fusion_includes_pack",
    "dit_triton_fusion_mode",
    "effective_moss_fusion_flags",
    "extract_lora_adapters",
    "fused_layernorm_mod",
    "fused_qknorm_rope_2x2",
    "fused_qknorm_rope_cos_sin",
    "fused_residual_gate",
    "fused_residual_gate_norm_mod",
    "fused_residual_gate_rmsnorm",
    "fused_rmsnorm",
    "fused_rmsnorm_mod",
    "fused_sigmoid_gate_mul",
    "fused_situ_glu",
    "fused_swiglu",
    "fused_swiglu_packed",
    "norm_fusion_enabled",
    "normalize_dit_triton_fusion",
    "log_dit_triton_fusion_summary",
    "pack_frozen_linears",
    "pack_fusion_enabled",
    "rope_fusion_enabled",
    "set_dit_triton_fusion_mode",
]
