"""Pure declarative capability sub-specs for registered model families.

Keep this module strictly free of ``torch`` or model-weight imports so CLI,
config schema, and WebUI capability discovery can load it in sub-millisecond
startup paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class TopologyCapabilitySpec:
    """Block container layout, swap bounds, and main-MLP quantization targets."""

    block_container: str
    default_num_blocks: int
    known_num_blocks: frozenset[int]
    min_resident_blocks: int = 2
    supports_adaptive_swap_capacity: bool = False
    mixed_nf4_mlp_spec: tuple[str, tuple[str, ...]] | None = None
    supports_all_linear_nf4: bool = False
    aqlora_allowed_scopes: frozenset[str] = frozenset()
    aqlora_default_scope: str | None = None
    supports_energy_eq: bool = False
    has_vendored_channel_stats: bool = False
    energy_eq_requires_target_containers: bool = True
    supports_auto_swap_ram_preference: bool = False
    supports_dynamic_auto_swap: bool = False
    supports_selective_nf4_policy: bool = False

    @property
    def max_blocks_to_swap(self) -> int:
        return self.swap_limit_for(self.default_num_blocks)

    def swap_limit_for(self, block_count: int) -> int:
        return max(0, int(block_count) - self.min_resident_blocks)


@dataclass(frozen=True)
class AttentionCapabilitySpec:
    """Canonical attention backends and accepted config aliases per family."""

    canonical_modes: frozenset[str]
    mode_aliases: Mapping[str, str] = field(default_factory=dict)
    forbids_xformers_flag: bool = False

    @property
    def accepted_modes(self) -> frozenset[str]:
        return self.canonical_modes | frozenset(self.mode_aliases.keys())


@dataclass(frozen=True)
class CompileCapabilitySpec:
    """Per-family ``torch.compile`` support envelope."""

    supported: bool
    inductor_modes: frozenset[str] = frozenset({"default"})
    supports_dynamic_seq: bool = False
    supports_seq_bands: bool = False
    allows_cudagraphs: bool = False


@dataclass(frozen=True)
class QuantizationCapabilitySpec:
    """Runtime precision, base quantization, and checkpointing envelope."""

    runtime_base_compute: frozenset[str] = frozenset({"bf16"})
    mixed_precisions: frozenset[str] = frozenset({"bf16", "fp16", "no"})
    block_swap_transfer_dtypes: frozenset[str] = frozenset({"bf16", "fp8_e4m3", "int8"})
    selective_checkpoint_modes: frozenset[str] = frozenset({"off"})
    supports_checkpoint_offload: bool = False
    supports_v100_flash_stability: bool = False
    supports_qtip_runtime: bool = False
    qtip_export_source_kinds: tuple[str, ...] = ()
    supports_mixed_nf4_export: bool = False
    mixed_nf4_compile_risk: bool = False
    mixed_nf4_extra_mlp_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class VramPlannerCapabilitySpec:
    """Calibrated memory and speed estimates and planner-specific patch policies."""

    per_block_bf16_gib: float
    non_block_bf16_gib: float
    act_base_ckpt_on_gib: float
    act_extra_ckpt_off_gib: float
    default_attn_mode: str = "torch"
    eager_fusion_speedup: float = 1.0
    jetfire_speedup: float = 1.0
    swap_step_penalty: float = 0.045
    edit_act_overhead_gib: float = 0.0
    # MOSS uses its own Triton switch and always disables generic DiT fusion.
    planner_forces_eager_fusion_off: bool = False
    jetfire_prefers_unfused_nonlinear_on_eager: bool = False
    supports_sm7x_nf4_dir1: bool = False
    supports_runtime_nf4: bool = False
    supports_non_bf16_adaptive_fp16_fp32: bool = False


@dataclass(frozen=True)
class AdaptiveRuntimeCapabilitySpec:
    """Adaptive precision selection and native AMP guard requirements."""

    supported: bool = False
    auto_fp16_mode: str | None = None
    # Additional restrictions for FP16/FP32 islands in supported families only.
    fp16_attention_modes: frozenset[str] = frozenset()
    supports_native_fp16: bool = False
    native_guard_policy: str | None = None
    fp32_buffer_names: frozenset[str] = frozenset()
