import { useQuery } from "@tanstack/react-query";
import { apiRequest } from "./client";
import { configureModelFamilyCapabilities } from "../features/training-config/domain/model-family.js";

export const modelCapabilitiesQueryKey = ["model-capabilities"] as const;

export type ModelCapabilityUiConstraints = {
  torch_compile?: boolean;
  compile_dynamic_seq?: boolean;
  compile_seq_bands?: boolean;
  compile_inductor_modes?: string[];
  allows_cudagraphs?: boolean;
  runtime_base_compute?: string[];
  mixed_precisions?: string[];
  block_swap_transfer_dtypes?: string[];
  selective_checkpoint_modes?: string[];
  supports_checkpoint_offload?: boolean;
  supports_v100_flash_stability?: boolean;
  supports_adaptive_swap_capacity?: boolean;
  accepted_attention_modes?: string[];
  supports_stage_block_swap?: boolean;
  supports_auto_swap_ram_preference?: boolean;
  supports_dynamic_auto_swap?: boolean;
  supports_quantized_text_cache?: boolean;
  text_cache_quantization_variants?: string[];
  supports_edit_task?: boolean;
  supported_preview_samplers?: string[];
};

export type ModelCapabilityPipelineParallel = {
  configurable: boolean;
  runtime_available: boolean;
  runtime_backend: string | null;
  trainer_wired: boolean;
  supports_stage_block_swap: boolean;
  requires_batch_divisible_by_microbatches: boolean;
  block_container: string;
  default_num_blocks: number;
  known_num_blocks: number[];
  stages: number[];
  schedules: string[];
  splits: string[];
};

export type ModelCapability = {
  name: string;
  display_name: string;
  aliases: string[];
  latent_cache_suffix?: string;
  pixel_alignment?: number;
  text_cache_suffix?: string;
  text_cache_schema?: string;
  block_container?: string;
  default_num_blocks?: number;
  max_blocks_to_swap?: number;
  supported_tasks?: string[];
  training_task_key?: string | null;
  supported_network_specs?: string[] | null;
  supports_method_adapters?: boolean;
  plain_lora_only?: boolean;
  supported_preview_tasks?: string[];
  max_preview_references?: number;
  supported_inference_modes?: string[];
  supported_inference_samplers?: string[];
  supported_inference_option_groups?: string[];
  inference_lora_policy?: string;
  supported_attention_modes?: string[];
  supported_attention_aliases?: Record<string, string>;
  image_test_flow_shift_default?: number;
  automatic_flow_shift?: boolean;
  flash_runtime_dtypes?: string[] | null;
  ui_constraints?: ModelCapabilityUiConstraints;
  pipeline_parallel?: ModelCapabilityPipelineParallel | null;
};

export function fetchModelCapabilities(signal?: AbortSignal) {
  return apiRequest<{ items: ModelCapability[] }>("/api/config/model-families", { signal });
}

export function configureModelCapabilities(payload: { items: ModelCapability[] }) {
  if (payload.items.length) {
    configureModelFamilyCapabilities(payload);
  }
  return payload;
}

export function useModelCapabilities(enabled = true) {
  return useQuery({
    queryKey: modelCapabilitiesQueryKey,
    queryFn: ({ signal }) => fetchModelCapabilities(signal),
    select: configureModelCapabilities,
    retry: false,
    enabled,
  });
}

export function findModelCapability(items: ModelCapability[] | undefined, family: unknown) {
  const key = String(family || "anima").trim().toLowerCase().replaceAll("-", "_");
  return items?.find((item) => {
    const name = String(item.name || "").trim().toLowerCase().replaceAll("-", "_");
    const aliases = (item.aliases || []).map((alias) => String(alias).trim().toLowerCase().replaceAll("-", "_"));
    return name === key || aliases.includes(key);
  });
}

export function taskLabel(task: string) {
  return ({ t2i: "普通文生图", edit: "编辑训练", unknown: "尚未确认" } as Record<string, string>)[task] || task;
}

export function capabilityLabels(capability: ModelCapability | undefined): string[] {
  if (!capability?.supported_tasks) return ["能力未知"];
  const specs = (capability.supported_network_specs || []).map((spec) => spec.toLowerCase());
  const networkLabel = capability.supported_tasks.includes("t2i")
    && specs.includes("lora") && specs.includes("loha") && specs.includes("lokr")
    ? "LoRA / LoHa / LoKr（仅 T2I 实验）"
    : capability.plain_lora_only ? "仅支持 LoRA" : null;
  return [...capability.supported_tasks.map(taskLabel), ...(networkLabel ? [networkLabel] : [])];
}

export function editCapabilityIssue(capability: ModelCapability | undefined): string | null {
  if (!capability?.supported_tasks) return "模型能力信息不可用，请重新读取或更新后端";
  return capability.supported_tasks.includes("edit") ? null : `当前模型 ${capability.display_name} 不支持编辑数据集训练`;
}

export function previewCapabilityLabels(capability: ModelCapability | undefined): string[] {
  if (!capability?.supported_preview_tasks) return ["采样能力未知"];
  return capability.supported_preview_tasks.map((task) => ({ t2i: "文生图采样", edit: "编辑采样" } as Record<string, string>)[task] || task);
}
