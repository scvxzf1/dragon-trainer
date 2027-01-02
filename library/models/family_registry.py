"""Canonical model-family metadata and fail-closed dispatch helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, TypeVar

from library.config.normalize import FP8_BASE_RECIPES
from library.models.capability_specs import (
    AdaptiveRuntimeCapabilitySpec,
    AttentionCapabilitySpec,
    CompileCapabilitySpec,
    QuantizationCapabilitySpec,
    TopologyCapabilitySpec,
    VramPlannerCapabilitySpec,
)
from library.models.latent_space import (
    ANIMA_F8C16_P2,
    Z_IMAGE_F8C16_P2,
    QWEN_IMAGE_21_F16C64_P1,
    MOSS_IMAGE_F16C128_P1,
    LatentSpaceSpec,
)


T = TypeVar("T")
_SHARED_BASE_COMPUTE = frozenset({"bf16", "w8a8_jetfire", "composable_int8", *FP8_BASE_RECIPES})

#: Identifier of the only stage-local PP runtime that exists (PP v0).  A family
#: may only publish it once ``library/training/pp`` can really place, schedule and
#: checkpoint its stages; ``compat_matrix`` and ``library.training.pp.gate`` read
#: this same string, so the family switch and the compatibility gate cannot drift
#: apart.  ``None`` (the default) keeps a family fail-closed.
PIPELINE_PARALLEL_RUNTIME_BACKEND_1F1B = "torch_pipelining_1f1b"


class ModelFamilyHandlerError(RuntimeError):
    """Raised when a registered family lacks an operation handler."""


@dataclass(frozen=True)
class TextCacheSpec:
    suffix: str
    schema: str
    hidden_width: int | None = None
    quantization_variants: tuple[str, ...] = ()
    supports_pe_cache: bool = False
    supports_uncond_te: bool = False

    def metadata(self, family: str) -> dict[str, str]:
        return {
            "model_family": family,
            "cache_schema": self.schema,
        }


@dataclass(frozen=True)
class PipelineParallelFamilySpec:
    """Static topology contract for pipeline planning and WebUI discovery."""

    block_container: str
    default_num_blocks: int
    known_num_blocks: frozenset[int]
    supported_stages: frozenset[int]
    supported_schedules: frozenset[str]
    supported_splits: frozenset[str]
    stage_zero_block_offset: int = 0
    runtime_backend: str | None = None
    trainer_wired: bool = False
    supports_stage_block_swap: bool = False
    requires_batch_divisible_by_microbatches: bool = False
    checkpoint_format: str | None = None
    trainer_resume_format: str | None = None
    stage_class_path: str | None = None

    @property
    def runtime_available(self) -> bool:
        return self.runtime_backend is not None


_DEFAULT_TOPOLOGY = TopologyCapabilitySpec(
    block_container="blocks",
    default_num_blocks=28,
    known_num_blocks=frozenset({28}),
)
_DEFAULT_ATTENTION = AttentionCapabilitySpec(
    canonical_modes=frozenset({"torch", "sdpa"}),
)
_DEFAULT_COMPILE = CompileCapabilitySpec(supported=False)
_DEFAULT_QUANTIZATION = QuantizationCapabilitySpec()
_DEFAULT_ADAPTIVE_RUNTIME = AdaptiveRuntimeCapabilitySpec()


@dataclass(frozen=True)
class ModelFamilySpec:
    name: str
    display_name: str
    aliases: frozenset[str]
    latent_space: LatentSpaceSpec
    text_cache: TextCacheSpec
    supported_network_specs: frozenset[str] | None
    supports_method_adapters: bool
    plain_lora_only: bool
    supported_inference_modes: frozenset[str]
    supported_inference_samplers: frozenset[str]
    supported_attention_modes: frozenset[str]
    sdpa_aliases_to_torch: bool
    flash_runtime_dtypes: frozenset[str] | None
    image_test_flow_shift_default: float
    automatic_flow_shift: bool
    supports_anima_selective_lora: bool
    pipeline_parallel: PipelineParallelFamilySpec | None
    supported_tasks: frozenset[str] = frozenset({"t2i"})
    training_task_key: str | None = None
    supported_preview_tasks: frozenset[str] = frozenset({"t2i"})
    max_preview_references: int = 0
    supported_inference_option_groups: frozenset[str] = frozenset()
    inference_lora_policy: str = "existing"
    topology: TopologyCapabilitySpec = _DEFAULT_TOPOLOGY
    attention: AttentionCapabilitySpec = _DEFAULT_ATTENTION
    compile_spec: CompileCapabilitySpec = _DEFAULT_COMPILE
    quantization: QuantizationCapabilitySpec = _DEFAULT_QUANTIZATION
    vram_planner: VramPlannerCapabilitySpec | None = None
    adaptive_runtime: AdaptiveRuntimeCapabilitySpec = _DEFAULT_ADAPTIVE_RUNTIME
    plugin_module: str | None = None


MODEL_FAMILY_REGISTRY: dict[str, ModelFamilySpec] = {
    "anima": ModelFamilySpec(
        name="anima",
        plugin_module="library.anima.plugin",
        display_name="Anima",
        aliases=frozenset({"anima"}),
        latent_space=ANIMA_F8C16_P2,
        text_cache=TextCacheSpec(
            suffix="_anima_te.safetensors",
            schema="anima_te_v1",
            supports_pe_cache=True,
            supports_uncond_te=True,
        ),
        supported_network_specs=None,
        supports_method_adapters=True,
        plain_lora_only=False,
        supported_inference_modes=frozenset({"single", "batch", "interactive"}),
        supported_inference_samplers=frozenset({"euler", "er_sde", "lcm"}),
        supported_inference_option_groups=frozenset({"ip_adapter", "easycontrol"}),
        supported_attention_modes=frozenset(
            {"flash", "torch", "mem_efficient", "sageattn", "flex", "xformers", "sdpa"}
        ),
        sdpa_aliases_to_torch=False,
        flash_runtime_dtypes=None,
        image_test_flow_shift_default=1.0,
        automatic_flow_shift=False,
        supports_anima_selective_lora=True,
        topology=TopologyCapabilitySpec(
            block_container="blocks",
            default_num_blocks=28,
            known_num_blocks=frozenset({28, 40}),
            supports_adaptive_swap_capacity=True,
            mixed_nf4_mlp_spec=("mlp", ("layer1", "layer2")),
            aqlora_allowed_scopes=frozenset({"main-mlp"}),
            aqlora_default_scope="main-mlp",
            supports_energy_eq=True,
            has_vendored_channel_stats=True,
            energy_eq_requires_target_containers=False,
            supports_selective_nf4_policy=True,
        ),
        attention=AttentionCapabilitySpec(
            canonical_modes=frozenset(
                {"flash", "torch", "mem_efficient", "sageattn", "flex", "xformers", "sdpa"}
            ),
        ),
        compile_spec=CompileCapabilitySpec(
            supported=True,
            inductor_modes=frozenset(
                {"default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"}
            ),
            supports_dynamic_seq=True,
            supports_seq_bands=True,
            allows_cudagraphs=True,
        ),
        quantization=QuantizationCapabilitySpec(
            runtime_base_compute=_SHARED_BASE_COMPUTE | {"w8a16_convrot", "w8a8_convrot"},
            mixed_precisions=frozenset({"bf16", "fp16", "no"}),
            block_swap_transfer_dtypes=frozenset({"bf16", "fp8_e4m3", "int8"}),
            selective_checkpoint_modes=frozenset(
                {
                    "off",
                    "adapter_aware",
                    "split_attention",
                    "every_other",
                    "mlp_only",
                    "mlp_layer1_only",
                    "peak_blocks_adapter_aware",
                    "peak_blocks_mlp",
                    "peak_blocks_mlp_layer1",
                }
            ),
            supports_checkpoint_offload=True,
            supports_v100_flash_stability=True,
            supports_mixed_nf4_export=True,
        ),
        vram_planner=VramPlannerCapabilitySpec(
            per_block_bf16_gib=0.135,
            non_block_bf16_gib=0.35,
            act_base_ckpt_on_gib=2.55,
            act_extra_ckpt_off_gib=2.80,
            default_attn_mode="flash",
            eager_fusion_speedup=1.22,
            jetfire_speedup=1.08,
            swap_step_penalty=0.025,
            jetfire_prefers_unfused_nonlinear_on_eager=True,
        ),
        adaptive_runtime=AdaptiveRuntimeCapabilitySpec(
            supported=True,
            auto_fp16_mode="native_fp16",
            supports_native_fp16=True,
            native_guard_policy="anima_fp32_residual",
            fp32_buffer_names=frozenset({
                "pos_embedder.seq",
                "pos_embedder.dim_spatial_range",
                "pos_embedder.dim_temporal_range",
                "_mod_guidance_delta",
                "_mod_guidance_schedule",
                "_mod_guidance_final_w",
            }),
        ),
        pipeline_parallel=PipelineParallelFamilySpec(
            block_container="blocks",
            default_num_blocks=28,
            known_num_blocks=frozenset({28, 40}),
            supported_stages=frozenset({2}),
            supported_schedules=frozenset({"1f1b"}),
            supported_splits=frozenset({"balanced"}),
            # Stage-local 1F1B PP runtime (``library/training/pp``).
            runtime_backend=PIPELINE_PARALLEL_RUNTIME_BACKEND_1F1B,
            trainer_wired=True,
            requires_batch_divisible_by_microbatches=True,
            checkpoint_format="anima-pp-stage-checkpoint",
            trainer_resume_format="anima_pp_trainer_resume",
            stage_class_path="library.anima.pipeline_parallel:AnimaBlockStage",
        ),
    ),
    "krea2_raw": ModelFamilySpec(
        name="krea2_raw",
        plugin_module="library.models.krea2_raw.plugin",
        display_name="Krea-2",
        aliases=frozenset({"krea2", "krea2_raw"}),
        latent_space=ANIMA_F8C16_P2,
        text_cache=TextCacheSpec(
            suffix="_krea2_te.safetensors",
            schema="krea2_te_v1",
            hidden_width=2560,
        ),
        supported_network_specs=None,
        supports_method_adapters=False,
        plain_lora_only=False,
        supported_inference_modes=frozenset({"single", "batch"}),
        supported_inference_samplers=frozenset({"euler"}),
        supported_attention_modes=frozenset({"torch", "flash", "sdpa"}),
        sdpa_aliases_to_torch=True,
        flash_runtime_dtypes=frozenset({"fp16", "bf16"}),
        image_test_flow_shift_default=3.0,
        automatic_flow_shift=True,
        supports_anima_selective_lora=False,
        topology=TopologyCapabilitySpec(
            block_container="blocks",
            default_num_blocks=28,
            known_num_blocks=frozenset({28}),
            supports_adaptive_swap_capacity=True,
            mixed_nf4_mlp_spec=("mlp", ("gate", "up", "down")),
            aqlora_allowed_scopes=frozenset({"main-blocks", "all-linear", "main-mlp"}),
            aqlora_default_scope="main-blocks",
            supports_energy_eq=True,
            supports_auto_swap_ram_preference=True,
            supports_dynamic_auto_swap=True,
        ),
        attention=AttentionCapabilitySpec(
            canonical_modes=frozenset({"torch", "flash"}),
            mode_aliases={"sdpa": "torch", "cudnn": "torch", "cudnn_sdpa": "torch"},
            forbids_xformers_flag=False,
        ),
        compile_spec=CompileCapabilitySpec(
            supported=True,
            inductor_modes=frozenset({"default"}),
            supports_dynamic_seq=False,
            supports_seq_bands=False,
            allows_cudagraphs=False,
        ),
        quantization=QuantizationCapabilitySpec(
            runtime_base_compute=_SHARED_BASE_COMPUTE | {"nf4", "w8a16_convrot", "w8a8_convrot"},
            mixed_precisions=frozenset({"bf16", "fp16", "no"}),
            block_swap_transfer_dtypes=frozenset({"bf16", "fp8_e4m3", "int8"}),
            selective_checkpoint_modes=frozenset({"off", "every_other"}),
            supports_checkpoint_offload=False,
            supports_v100_flash_stability=False,
            supports_qtip_runtime=True,
            qtip_export_source_kinds=("file",),
            supports_mixed_nf4_export=True,
            mixed_nf4_compile_risk=True,
        ),
        vram_planner=VramPlannerCapabilitySpec(
            per_block_bf16_gib=0.840,
            non_block_bf16_gib=1.30,
            act_base_ckpt_on_gib=2.90,
            act_extra_ckpt_off_gib=5.50,
            default_attn_mode="flash",
            eager_fusion_speedup=1.25,
            jetfire_speedup=1.18,
            swap_step_penalty=0.055,
            supports_sm7x_nf4_dir1=True,
            supports_runtime_nf4=True,
        ),
        adaptive_runtime=AdaptiveRuntimeCapabilitySpec(
            supported=True,
            auto_fp16_mode="fp16_fp32",
            fp16_attention_modes=frozenset({"torch"}),
            supports_native_fp16=True,
            native_guard_policy="krea2_native_guards",
        ),
        pipeline_parallel=PipelineParallelFamilySpec(
            block_container="blocks",
            default_num_blocks=28,
            known_num_blocks=frozenset({28}),
            supported_stages=frozenset({2}),
            supported_schedules=frozenset({"1f1b"}),
            supported_splits=frozenset({"balanced"}),
            stage_zero_block_offset=-1,
            # The Krea-2 1F1B runtime lives in library/training/pp/krea2_runtime.py
            # and is verified end to end on 2xV100 (forward, backward, AdamW,
            # multi-step numerical alignment vs a single-card reference arm).
            runtime_backend=PIPELINE_PARALLEL_RUNTIME_BACKEND_1F1B,
            trainer_wired=True,
            supports_stage_block_swap=True,
            requires_batch_divisible_by_microbatches=True,
            checkpoint_format="krea2-pp-stage-checkpoint",
            trainer_resume_format="krea2_raw_pp_trainer_resume",
            stage_class_path="library.models.krea2_raw.pipeline_parallel:Krea2BlockStage",
        ),
    ),
    "z_image": ModelFamilySpec(
        name="z_image",
        plugin_module="library.models.z_image.plugin",
        display_name="Z-Image",
        aliases=frozenset({"zimage", "z_image"}),
        latent_space=Z_IMAGE_F8C16_P2,
        text_cache=TextCacheSpec(
            suffix="_z_image_te.safetensors",
            schema="z_image_te_v1",
            hidden_width=2560,
        ),
        supported_network_specs=None,
        supports_method_adapters=False,
        plain_lora_only=False,
        supported_inference_modes=frozenset({"single", "batch"}),
        supported_inference_samplers=frozenset({"euler"}),
        inference_lora_policy="plain_single",
        supported_attention_modes=frozenset({"torch", "flash", "sdpa"}),
        sdpa_aliases_to_torch=True,
        flash_runtime_dtypes=frozenset({"bf16"}),
        image_test_flow_shift_default=6.0,
        automatic_flow_shift=False,
        supports_anima_selective_lora=False,
        topology=TopologyCapabilitySpec(
            block_container="layers",
            default_num_blocks=30,
            known_num_blocks=frozenset({30}),
            supports_adaptive_swap_capacity=True,
            mixed_nf4_mlp_spec=("feed_forward", ("w1", "w2", "w3")),
            aqlora_allowed_scopes=frozenset({"main-blocks", "all-linear", "main-mlp"}),
            aqlora_default_scope="main-blocks",
            supports_energy_eq=True,
        ),
        attention=AttentionCapabilitySpec(
            canonical_modes=frozenset({"torch", "flash"}),
            mode_aliases={"sdpa": "torch", "native": "torch"},
            forbids_xformers_flag=True,
        ),
        compile_spec=CompileCapabilitySpec(supported=False),
        quantization=QuantizationCapabilitySpec(
            runtime_base_compute=_SHARED_BASE_COMPUTE,
            mixed_precisions=frozenset({"bf16", "fp16", "no"}),
            block_swap_transfer_dtypes=frozenset({"bf16", "fp8_e4m3", "int8"}),
            selective_checkpoint_modes=frozenset({"off"}),
            supports_checkpoint_offload=False,
            supports_v100_flash_stability=False,
            supports_qtip_runtime=True,
            qtip_export_source_kinds=("file", "dir"),
            supports_mixed_nf4_export=True,
        ),
        vram_planner=VramPlannerCapabilitySpec(
            per_block_bf16_gib=0.370,
            non_block_bf16_gib=0.70,
            act_base_ckpt_on_gib=2.60,
            act_extra_ckpt_off_gib=3.80,
            default_attn_mode="flash",
            eager_fusion_speedup=1.20,
            jetfire_speedup=1.10,
            swap_step_penalty=0.040,
            jetfire_prefers_unfused_nonlinear_on_eager=True,
            supports_non_bf16_adaptive_fp16_fp32=True,
        ),
        adaptive_runtime=AdaptiveRuntimeCapabilitySpec(
            supported=True,
            auto_fp16_mode="fp16_fp32",
            fp16_attention_modes=frozenset({"torch", "sdpa"}),
        ),
        pipeline_parallel=PipelineParallelFamilySpec(
            block_container="layers",
            default_num_blocks=30,
            known_num_blocks=frozenset({30}),
            supported_stages=frozenset({2}),
            supported_schedules=frozenset({"1f1b"}),
            supported_splits=frozenset({"balanced"}),
            stage_class_path="library.models.z_image.pipeline_parallel:ZImageBlockStage",
        ),
    ),
    "qwen_image_2_1": ModelFamilySpec(
        name="qwen_image_2_1",
        plugin_module="library.models.qwen_image_2_1.plugin",
        display_name="Qwen Image 2.1",
        aliases=frozenset({"qwen_image_2_1", "qwen_image_21", "qwen21"}),
        latent_space=QWEN_IMAGE_21_F16C64_P1,
        text_cache=TextCacheSpec(
            suffix="_qwen_image_2_1_te.safetensors",
            schema="qwen_image_2_1_te_v1",
            hidden_width=4096,
        ),
        supported_network_specs=frozenset({"lora", "lokr", "loha"}),
        supports_method_adapters=False,
        plain_lora_only=True,
        supported_tasks=frozenset({"t2i", "edit"}),
        training_task_key="qwen_image_2_1_task",
        supported_preview_tasks=frozenset({"t2i", "edit"}),
        max_preview_references=4,
        supported_inference_option_groups=frozenset({"qwen_reference"}),
        supported_inference_modes=frozenset({"single", "batch"}),
        supported_inference_samplers=frozenset({"euler"}),
        inference_lora_policy="plain_single",
        supported_attention_modes=frozenset({"torch", "sdpa", "flash"}),
        sdpa_aliases_to_torch=True,
        flash_runtime_dtypes=frozenset({"bf16"}),
        image_test_flow_shift_default=1.0,
        automatic_flow_shift=True,
        supports_anima_selective_lora=False,
        topology=TopologyCapabilitySpec(
            block_container="transformer_blocks",
            default_num_blocks=32,
            known_num_blocks=frozenset({32}),
            mixed_nf4_mlp_spec=("img_mlp", ("gate_layer", "proj", "out")),
            supports_all_linear_nf4=True,
            aqlora_allowed_scopes=frozenset({"main-blocks", "all-linear", "main-mlp"}),
            aqlora_default_scope="main-blocks",
            supports_energy_eq=True,
        ),
        attention=AttentionCapabilitySpec(
            canonical_modes=frozenset({"torch", "flash"}),
            mode_aliases={"sdpa": "torch", "native": "torch"},
            forbids_xformers_flag=True,
        ),
        compile_spec=CompileCapabilitySpec(
            supported=True,
            inductor_modes=frozenset({"default"}),
            supports_dynamic_seq=True,
            supports_seq_bands=False,
            allows_cudagraphs=False,
        ),
        quantization=QuantizationCapabilitySpec(
            runtime_base_compute=_SHARED_BASE_COMPUTE,
            mixed_precisions=frozenset({"bf16", "fp16", "no"}),
            block_swap_transfer_dtypes=frozenset({"bf16", "fp8_e4m3", "int8"}),
            selective_checkpoint_modes=frozenset({"off"}),
            supports_checkpoint_offload=False,
            supports_v100_flash_stability=False,
            supports_qtip_runtime=True,
            qtip_export_source_kinds=("file",),
            supports_mixed_nf4_export=True,
            mixed_nf4_compile_risk=True,
            mixed_nf4_extra_mlp_paths=("img_mlp.gate_up",),
        ),
        vram_planner=VramPlannerCapabilitySpec(
            per_block_bf16_gib=0.560,
            non_block_bf16_gib=1.30,
            act_base_ckpt_on_gib=3.10,
            act_extra_ckpt_off_gib=4.80,
            default_attn_mode="flash",
            eager_fusion_speedup=1.30,
            jetfire_speedup=1.15,
            swap_step_penalty=0.045,
            edit_act_overhead_gib=1.20,
        ),
        adaptive_runtime=_DEFAULT_ADAPTIVE_RUNTIME,
        pipeline_parallel=None,
    ),
    "moss_image": ModelFamilySpec(
        name="moss_image",
        plugin_module="library.models.moss_image.plugin",
        display_name="MOSS-Image",
        aliases=frozenset({"moss", "moss_image"}),
        latent_space=MOSS_IMAGE_F16C128_P1,
        text_cache=TextCacheSpec(
            suffix="_moss_image_te_nf4.safetensors",
            schema="moss_image_te_v2",
            hidden_width=4096,
            quantization_variants=("nf4", "bf16", "auto", "w4a8"),
        ),
        supported_network_specs=frozenset({"lora", "lokr", "loha"}),
        supports_method_adapters=False,
        plain_lora_only=True,
        supported_inference_modes=frozenset({"single", "batch"}),
        supported_inference_samplers=frozenset({"euler"}),
        inference_lora_policy="plain_single",
        supported_attention_modes=frozenset({"sdpa", "torch", "mem_efficient", "flash"}),
        sdpa_aliases_to_torch=True,
        flash_runtime_dtypes=frozenset({"bf16"}),
        image_test_flow_shift_default=5.0,
        automatic_flow_shift=False,
        supports_anima_selective_lora=False,
        topology=TopologyCapabilitySpec(
            block_container="layers",
            default_num_blocks=42,
            known_num_blocks=frozenset({42}),
            supports_adaptive_swap_capacity=True,
            supports_energy_eq=True,
            mixed_nf4_mlp_spec=("proj", ("ffn_up_gate", "ffn_down")),
            aqlora_allowed_scopes=frozenset({"main-blocks", "all-linear", "main-mlp"}),
            aqlora_default_scope="main-blocks",
        ),
        attention=AttentionCapabilitySpec(
            canonical_modes=frozenset({"torch", "mem_efficient", "flash"}),
            mode_aliases={"sdpa": "torch"},
            forbids_xformers_flag=True,
        ),
        compile_spec=CompileCapabilitySpec(
            supported=True,
            inductor_modes=frozenset({"default"}),
            supports_dynamic_seq=True,
            supports_seq_bands=False,
            allows_cudagraphs=False,
        ),
        quantization=QuantizationCapabilitySpec(
            runtime_base_compute=_SHARED_BASE_COMPUTE,
            mixed_precisions=frozenset({"bf16", "fp16", "no"}),
            block_swap_transfer_dtypes=frozenset({"bf16", "int8"}),
            selective_checkpoint_modes=frozenset({"off", "every_other", "retain_attention"}),
            supports_checkpoint_offload=False,
            supports_v100_flash_stability=False,
            supports_qtip_runtime=True,
            qtip_export_source_kinds=("dir",),
            supports_mixed_nf4_export=True,
        ),
        vram_planner=VramPlannerCapabilitySpec(
            per_block_bf16_gib=0.200,
            non_block_bf16_gib=0.80,
            act_base_ckpt_on_gib=2.60,
            act_extra_ckpt_off_gib=4.20,
            default_attn_mode="torch",
            eager_fusion_speedup=1.45,
            jetfire_speedup=1.16,
            swap_step_penalty=0.030,
            planner_forces_eager_fusion_off=True,
        ),
        adaptive_runtime=_DEFAULT_ADAPTIVE_RUNTIME,
        pipeline_parallel=PipelineParallelFamilySpec(
            block_container="layers",
            default_num_blocks=42,
            known_num_blocks=frozenset({42}),
            supported_stages=frozenset({2}),
            supported_schedules=frozenset({"1f1b"}),
            supported_splits=frozenset({"balanced"}),
            # MOSS-Image publishes the same stage-local PP v0 runtime backend as
            # Anima: ``library.training.pp`` dispatches the family-specific
            # stage components (moss_image.pipeline_parallel) behind this one
            # shared identifier, so the family switch and the compatibility
            # gate cannot drift apart.  No separate availability flag exists.
            runtime_backend=PIPELINE_PARALLEL_RUNTIME_BACKEND_1F1B,
            trainer_wired=True,
            requires_batch_divisible_by_microbatches=True,
            checkpoint_format="moss-image-pp-stage-checkpoint",
            trainer_resume_format="moss_image_pp_trainer_resume",
            stage_class_path="library.models.moss_image.pipeline_parallel:MossImageBlockStage",
        ),
    ),
}


def known_model_families() -> tuple[str, ...]:
    return tuple(MODEL_FAMILY_REGISTRY)


def normalize_registered_family(
    value,
    *,
    source: str = "model_family",
    allow_empty: bool = False,
    allow_aliases: bool = False,
) -> str:
    normalized = str(value or "").strip().lower()
    if not normalized and allow_empty:
        return ""
    if normalized in MODEL_FAMILY_REGISTRY:
        return normalized
    if allow_aliases:
        normalized = normalized.replace("-", "_")
        for spec in MODEL_FAMILY_REGISTRY.values():
            if normalized in spec.aliases:
                return spec.name
    allowed = ", ".join(known_model_families())
    raise ValueError(f"{source} must be one of: {allowed}; got {value!r}")


def get_model_family_spec(value, *, source: str = "model_family") -> ModelFamilySpec:
    family = normalize_registered_family(value, source=source)
    return MODEL_FAMILY_REGISTRY[family]


def _build_ui_constraints(spec: ModelFamilySpec) -> dict[str, object]:
    """Build declarative hard-constraint metadata for WebUI form availability."""
    return {
        "torch_compile": spec.compile_spec.supported,
        "compile_dynamic_seq": (
            spec.compile_spec.supported and spec.compile_spec.supports_dynamic_seq
        ),
        "compile_seq_bands": (
            spec.compile_spec.supported and spec.compile_spec.supports_seq_bands
        ),
        "compile_inductor_modes": (
            sorted(spec.compile_spec.inductor_modes)
            if spec.compile_spec.supported
            else []
        ),
        "allows_cudagraphs": spec.compile_spec.allows_cudagraphs,
        "runtime_base_compute": sorted(spec.quantization.runtime_base_compute),
        "mixed_precisions": sorted(spec.quantization.mixed_precisions),
        "block_swap_transfer_dtypes": sorted(
            spec.quantization.block_swap_transfer_dtypes
        ),
        "selective_checkpoint_modes": sorted(
            spec.quantization.selective_checkpoint_modes
        ),
        "supports_checkpoint_offload": spec.quantization.supports_checkpoint_offload,
        "supports_v100_flash_stability": (
            spec.quantization.supports_v100_flash_stability
        ),
        "supports_adaptive_swap_capacity": (
            spec.topology.supports_adaptive_swap_capacity
        ),
        "accepted_attention_modes": sorted(spec.attention.accepted_modes),
        "supports_stage_block_swap": bool(
            spec.pipeline_parallel and spec.pipeline_parallel.supports_stage_block_swap
        ),
        "supports_auto_swap_ram_preference": (
            spec.topology.supports_auto_swap_ram_preference
        ),
        "supports_dynamic_auto_swap": spec.topology.supports_dynamic_auto_swap,
        "supports_quantized_text_cache": bool(spec.text_cache.quantization_variants),
        "text_cache_quantization_variants": list(spec.text_cache.quantization_variants),
        "supports_edit_task": "edit" in spec.supported_tasks,
        "supported_preview_samplers": sorted(spec.supported_inference_samplers),
    }


def model_family_capability_catalog() -> tuple[dict[str, object], ...]:
    """Return the JSON-safe public capability catalog used by both WebUIs."""

    items: list[dict[str, object]] = []
    for spec in MODEL_FAMILY_REGISTRY.values():
        pipeline = spec.pipeline_parallel
        pipeline_payload: dict[str, object] | None = None
        if pipeline is not None:
            pipeline_payload = {
                "configurable": True,
                "runtime_available": pipeline.runtime_available,
                "runtime_backend": pipeline.runtime_backend,
                "trainer_wired": pipeline.trainer_wired,
                "supports_stage_block_swap": pipeline.supports_stage_block_swap,
                "requires_batch_divisible_by_microbatches": (
                    pipeline.requires_batch_divisible_by_microbatches
                ),
                "block_container": pipeline.block_container,
                "default_num_blocks": pipeline.default_num_blocks,
                "known_num_blocks": sorted(pipeline.known_num_blocks),
                "stages": sorted(pipeline.supported_stages),
                "schedules": sorted(pipeline.supported_schedules),
                "splits": sorted(pipeline.supported_splits),
            }
        items.append(
            {
                "name": spec.name,
                "display_name": spec.display_name,
                "aliases": sorted(spec.aliases),
                "latent_cache_suffix": spec.latent_space.cache_suffix,
                "pixel_alignment": spec.latent_space.pixel_alignment,
                "text_cache_suffix": spec.text_cache.suffix,
                "text_cache_schema": spec.text_cache.schema,
                "block_container": spec.topology.block_container,
                "default_num_blocks": spec.topology.default_num_blocks,
                "max_blocks_to_swap": spec.topology.max_blocks_to_swap,
                "supported_network_specs": (
                    sorted(spec.supported_network_specs)
                    if spec.supported_network_specs is not None
                    else None
                ),
                "supports_method_adapters": spec.supports_method_adapters,
                "plain_lora_only": spec.plain_lora_only,
                "supported_tasks": sorted(spec.supported_tasks),
                "training_task_key": spec.training_task_key,
                "supported_preview_tasks": sorted(spec.supported_preview_tasks),
                "max_preview_references": spec.max_preview_references,
                "supported_inference_modes": sorted(spec.supported_inference_modes),
                "supported_inference_samplers": sorted(spec.supported_inference_samplers),
                "supported_inference_option_groups": sorted(spec.supported_inference_option_groups),
                "inference_lora_policy": spec.inference_lora_policy,
                "image_test_flow_shift_default": spec.image_test_flow_shift_default,
                "automatic_flow_shift": spec.automatic_flow_shift,
                "flash_runtime_dtypes": (
                    sorted(spec.flash_runtime_dtypes)
                    if spec.flash_runtime_dtypes is not None
                    else None
                ),
                "supported_attention_modes": sorted(spec.supported_attention_modes),
                "supported_attention_aliases": dict(spec.attention.mode_aliases),
                "ui_constraints": _build_ui_constraints(spec),
                "pipeline_parallel": pipeline_payload,
            }
        )
    return tuple(items)


def dispatch_model_family(
    family,
    *,
    operation: str,
    handlers: Mapping[str, T],
) -> T:
    """Return a handler only when every registered family is covered."""

    canonical = normalize_registered_family(family, source=f"{operation} model_family")
    registered = set(MODEL_FAMILY_REGISTRY)
    provided = set(handlers)
    missing = sorted(registered - provided)
    unknown = sorted(provided - registered)
    if missing or unknown:
        details = []
        if missing:
            details.append("missing=" + ",".join(missing))
        if unknown:
            details.append("unknown=" + ",".join(unknown))
        raise ModelFamilyHandlerError(
            f"{operation} family handlers are incomplete ({'; '.join(details)})"
        )
    return handlers[canonical]


def get_family_plugin(family, *, capability=None):
    """Lazily load a family plugin without importing runtime implementations."""

    from library.models.family_plugins import get_family_plugin as _get_family_plugin

    return _get_family_plugin(family, capability=capability)


def validate_text_cache_metadata(
    metadata: Mapping[str, str] | None,
    *,
    family: str,
    path: str,
) -> None:
    """Accept legacy unstamped caches, but reject explicit mismatches."""

    spec = get_model_family_spec(family, source="text cache family")
    metadata = dict(metadata or {})
    cached_family = metadata.get("model_family")
    cached_schema = metadata.get("cache_schema")
    if cached_family is not None and cached_family != spec.name:
        raise ValueError(
            f"text cache family mismatch for {path}: {cached_family!r} != {spec.name!r}"
        )
    if cached_schema is not None and cached_schema != spec.text_cache.schema:
        raise ValueError(
            f"text cache schema mismatch for {path}: "
            f"{cached_schema!r} != {spec.text_cache.schema!r}"
        )
