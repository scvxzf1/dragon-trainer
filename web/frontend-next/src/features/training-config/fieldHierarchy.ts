import { normalizeBooleanConfigValue } from "./domain/config-field-types.js";
import { JETFIRE_FIELD_KEYS } from "./domain/config-field-availability.js";
import { isJetfireBaseCompute, modelFamilyCapability, modelFamilyOptionSupported } from "./domain/model-family.js";
import type { FieldAvailability } from "./fieldCatalog";
import {
  sameTrainingValue,
  type TrainingDraft,
  type TrainingFieldSpec,
} from "./trainingForm";

export type FieldHierarchyItem = {
  field: TrainingFieldSpec;
  children: TrainingFieldSpec[];
};

export type ClusterFieldPartition = {
  items: FieldHierarchyItem[];
  drawerFields: TrainingFieldSpec[];
  drawerOwnCount: number;
};

const PIPELINE_TOPOLOGY_KEYS = new Set([
  "pipeline_parallel",
  "pipeline_parallel_stages",
  "pipeline_parallel_microbatches",
  "pipeline_parallel_blocks_to_swap",
  "pipeline_parallel_schedule",
  "pipeline_parallel_split",
]);

const LOW_FREQ_ADVANCED_KEYS = new Set([
  "skip_cache_check",
  "reuse_dataset_cache_copy",
  "reuse_vae_latents",
  "reuse_text_encoder_cache",
  "cache_fingerprint_mode",
  "force_rebuild_preprocess_cache",
  "preprocess_precision_preference",
  "dataloader_pin_memory",
  "persistent_data_loader_workers",
  "vae_chunk_size",
  "vae_disable_cache",
  "lokr_use_einsum",
  "lokr_allow_legacy_dim",
  "lokr_factor_group_size",
  "lokr_project_chunk_bytes",
  "lokr_grouped_delta_backend",
  "lokr_grouped_delta_backward_backend",
  "router_targets",
  "network_router_lr_scale",
  "balance_loss_warmup_ratio",
  "sigma_feature_dim",
  "num_sigma_buckets",
  "sigma_bucket_boundaries",
  "specialize_experts_by_sigma_buckets",
  "per_bucket_balance_weight",
  "router_hidden_dim",
  "router_tau",
  "sample_ratio",
  "velocity_direction_loss_weight",
  "cpu_offload_checkpointing",
  "unsloth_offload_checkpointing",
  "activation_memory_budget",
  "checkpointing_epochs",
  "checkpointing_last_n_epochs",
  "logging_dir",
  "use_cmmd",
  "block_swap_profile_jsonl",
  "layer_start",
]);

const PARENT_BY_CHILD: Record<string, string> = {
  min_pixels: "drop_lowres_images",
  dim_from_weights: "network_weights",
  min_rank: "use_ortho",
  alpha_rank_scale: "use_ortho",
  channel_scaling_alpha: "use_ortho",
  reft_dim: "add_reft",
  reft_alpha: "add_reft",
  reft_layers: "add_reft",
  discrete_flow_shift: "timestep_sampling",
  huber_schedule: "loss_type",
  caption_tag_dropout_rate: "use_shuffled_caption_variants",
  min_snr_gamma: "weighting_scheme",
  p2_gamma: "weighting_scheme",
  p2_k: "weighting_scheme",
  sigmoid_scale: "timestep_sampling",
  sigmoid_bias: "timestep_sampling",
  diff_output_preservation_class: "diff_output_preservation_trigger",
  qwen_sample_blocks_to_swap: "qwen_sample_swap_mode",
  nf4_dir1: "base_compute",
  jetfire_mode: "base_compute",
  jetfire_scope: "base_compute",
  jetfire_backward_scale: "base_compute",
  jetfire_stochastic_rounding: "base_compute",
  jetfire_fused_nonlinear: "base_compute",
  qtip_jetfire_scale: "qtip_jetfire",
  qtip_jetfire_backward_scale: "qtip_jetfire",
  qtip_jetfire_stochastic_rounding: "qtip_jetfire",
  qtip_jetfire_shared_qkv: "qtip_jetfire",
  qtip_jetfire_cache_mib: "qtip_jetfire",
  krea2_attn_fp16: "attn_mode",
  auto_block_swap_mode: "auto_block_swap",
  auto_block_swap_interval: "auto_block_swap",
  auto_block_swap_vram_reserve_percent: "auto_block_swap",
  auto_block_swap_preference: "auto_block_swap",
  auto_block_swap_max_trials: "auto_block_swap",
  auto_block_swap_timeout: "auto_block_swap",
  auto_block_swap_swap_io_limit_mb: "auto_block_swap",
  block_swap_transfer_dtype: "blocks_to_swap",
  block_swap_restore_mode: "blocks_to_swap",
  disable_block_swap_for_eval: "blocks_to_swap",
  block_swap_int8_restore_mode: "block_swap_transfer_dtype",
  block_swap_int8_staging_ring: "block_swap_transfer_dtype",
  block_swap_int8_dual_stream: "block_swap_transfer_dtype",
  block_swap_int8_restore_chunk_rows: "block_swap_transfer_dtype",
  block_swap_disk_slab_dir: "blocks_to_swap",
  block_swap_disk_ring_size: "block_swap_disk_slab_dir",
  block_swap_disk_evict_page_cache: "block_swap_disk_slab_dir",
  selective_checkpoint_blocks: "selective_checkpoint",
  compile_block_scope: "torch_compile",
  compile_inductor_mode: "torch_compile",
  compile_dynamic_seq: "torch_compile",
  compile_seq_bands: "compile_dynamic_seq",
  adaptive_fp32_modules: "adaptive_precision",
  adaptive_loss_scale: "adaptive_precision",
  adaptive_oom_retry_max_attempts: "adaptive_oom_retry",
  adaptive_oom_retry_swap_increment: "adaptive_oom_retry",
  adaptive_oom_retry_max_swap: "adaptive_oom_retry",
  adaptive_oom_retry_timeout: "adaptive_oom_retry",
  memory_probe_max_steps: "memory_probe_jsonl",
  peak_probe_max_steps: "peak_probe_jsonl",
  peak_probe_level: "peak_probe_jsonl",
  gradient_flow_probe_every_n_steps: "gradient_flow_probe_jsonl",
  gradient_flow_probe_dense_steps: "gradient_flow_probe_jsonl",
};

const PREVIEW_DEPENDENT_KEYS = new Set([
  "sample_sampler",
  "sample_vae_decode",
  "qwen_sample_swap_mode",
  "qwen_sample_blocks_to_swap",
]);

function boolVal(key: string, draft: Record<string, unknown>, fallback = false) {
  return normalizeBooleanConfigValue(key, draft[key], fallback);
}

function strVal(value: unknown, fallback = "") {
  return String(value ?? fallback).trim().toLowerCase();
}

export function isScopeHiddenInApplicable(
  field: TrainingFieldSpec,
  draft: TrainingDraft,
  baseline: TrainingDraft,
): boolean {
  const { key, kind } = field;
  if (!sameTrainingValue(draft[key], baseline[key], kind)) return false;
  if (key === "precision_preference") return true;
  if (key === "use_custom_down_autograd" && !boolVal(key, draft)) return true;
  if (PIPELINE_TOPOLOGY_KEYS.has(key) && !boolVal("pipeline_parallel", draft)) return true;

  const family = String(draft.model_family || "anima");
  const capability = modelFamilyCapability(family);
  const ui = capability?.ui_constraints;
  if (key === "cache_llm_adapter_outputs") {
    // Only Anima consumes this cache. MOSS rejects an imported true value.
    return capability?.name !== "anima" && !(capability?.name === "moss_image" && boolVal(key, draft));
  }
  if (
    key === "v100_flash_stability"
    && ui?.supports_v100_flash_stability === false
    && strVal(draft[key], "off") === "off"
  ) return true;
  if (key === "compile_dynamic_seq" || key === "compile_seq_bands") {
    return ui?.[key] !== true && !boolVal(key, draft);
  }
  if ((key === "krea2_attn_fp16" || key === "nf4_dir1") && !boolVal(key, draft)) {
    return !modelFamilyOptionSupported("base_compute", family, "nf4");
  }
  if (JETFIRE_FIELD_KEYS.has(key) && isJetfireBaseCompute(draft.base_compute)
      && !modelFamilyOptionSupported("base_compute", family, "w8a8_jetfire")) {
    return true;
  }
  return false;
}

function isChildConditionActive(
  key: string,
  draft: TrainingDraft,
  availability: FieldAvailability,
): boolean {
  if (!availability.enabled) return false;
  const sampling = strVal(draft.timestep_sampling, "sigmoid");
  const weighting = strVal(draft.weighting_scheme, "none");
  const previewActive =
    Number(draft.sample_every_n_epochs || 0) > 0 ||
    Number(draft.sample_every_n_steps || 0) > 0 ||
    boolVal("sample_at_first", draft);

  if (PREVIEW_DEPENDENT_KEYS.has(key) && !previewActive) return false;
  if (key === "min_pixels") return boolVal("drop_lowres_images", draft);
  if (key === "dim_from_weights") return Boolean(strVal(draft.network_weights));
  if (key === "min_rank" || key === "alpha_rank_scale" || key === "channel_scaling_alpha") {
    return boolVal("use_ortho", draft) || boolVal("use_timestep_mask", draft);
  }
  if (key === "reft_dim" || key === "reft_alpha" || key === "reft_layers") {
    return boolVal("add_reft", draft);
  }
  if (key === "discrete_flow_shift") return sampling === "shift" || sampling === "flux_shift";
  if (key === "min_snr_gamma") return weighting === "min_snr";
  if (key === "p2_gamma" || key === "p2_k") return weighting === "p2";
  if (key === "sigmoid_scale" || key === "sigmoid_bias") {
    return sampling === "sigmoid" || sampling === "shift" || sampling === "flux_shift";
  }
  if (key === "diff_output_preservation_class") return Boolean(strVal(draft.diff_output_preservation_trigger));
  if (key === "nf4_dir1") return strVal(draft.base_compute, "bf16") === "nf4" || boolVal(key, draft);
  if (key === "krea2_attn_fp16") {
    const attn = strVal(draft.attn_mode, "flash");
    return attn === "torch" || attn === "sdpa" || boolVal(key, draft);
  }
  if (key === "adaptive_fp32_modules" || key === "adaptive_loss_scale") {
    return strVal(draft.adaptive_precision, "off") !== "off";
  }
  if (key.startsWith("adaptive_oom_retry_")) return boolVal("adaptive_oom_retry", draft);
  return true;
}

export function partitionClusterFields(
  fields: TrainingFieldSpec[],
  options: {
    draft: TrainingDraft;
    baseline: TrainingDraft;
    defaults?: TrainingDraft;
    ownKeys: Set<string>;
    getAvailability: (key: string) => FieldAvailability;
    flattenAll?: boolean;
  },
): ClusterFieldPartition {
  const { draft, baseline, defaults, ownKeys, getAvailability, flattenAll } = options;
  if (flattenAll) {
    return { items: fields.map((field) => ({ field, children: [] })), drawerFields: [], drawerOwnCount: 0 };
  }
  const byKey = new Map(fields.map((field) => [field.key, field]));
  const childBuckets = new Map<string, TrainingFieldSpec[]>();
  const drawerFields: TrainingFieldSpec[] = [];
  const consumed = new Set<string>();

  for (const field of fields) {
    const { key, kind } = field;
    const dirty = !sameTrainingValue(draft[key], baseline[key], kind);
    const overridden = defaults !== undefined && Object.hasOwn(defaults, key) && !sameTrainingValue(draft[key], defaults[key], kind);
    const availability = getAvailability(key);
    let parentKey = PARENT_BY_CHILD[key];
    if (key === "jetfire_dx_transpose_cache" || key === "jetfire_dx_transpose_cache_max_mib") {
      parentKey = isJetfireBaseCompute(draft.base_compute) ? "base_compute" : "qtip_jetfire";
    }
    if (parentKey === "use_ortho" && !boolVal("use_ortho", draft) && boolVal("use_timestep_mask", draft) && byKey.has("use_timestep_mask")) {
      parentKey = "use_timestep_mask";
    }

    if (parentKey && byKey.has(parentKey)) {
      if (isChildConditionActive(key, draft, availability) || dirty) {
        const targetParent = parentKey === "compile_dynamic_seq" && byKey.has("torch_compile") ? "torch_compile"
          : parentKey === "block_swap_transfer_dtype" && byKey.has("blocks_to_swap") ? "blocks_to_swap"
          : parentKey === "block_swap_disk_slab_dir" && byKey.has("blocks_to_swap") ? "blocks_to_swap"
          : parentKey;
        const list = childBuckets.get(targetParent) || [];
        list.push(field);
        childBuckets.set(targetParent, list);
      } else {
        drawerFields.push(field);
      }
      consumed.add(key);
      continue;
    }

    if (PREVIEW_DEPENDENT_KEYS.has(key) && !isChildConditionActive(key, draft, availability) && !dirty && !overridden) {
      drawerFields.push(field);
      consumed.add(key);
      continue;
    }

    if (LOW_FREQ_ADVANCED_KEYS.has(key) && !dirty && !overridden && !ownKeys.has(key)) {
      drawerFields.push(field);
      consumed.add(key);
    }
  }

  // A modified child still needs its parent when that parent would normally be folded away.
  const folded = drawerFields.filter((field) => !childBuckets.has(field.key));
  const items = fields
    .filter((field) => !consumed.has(field.key) || childBuckets.has(field.key))
    .map((field) => ({ field, children: childBuckets.get(field.key) || [] }));

  return {
    items,
    drawerFields: folded,
    drawerOwnCount: folded.filter((field) => ownKeys.has(field.key)).length,
  };
}
