import { apiRequest } from "../../api/client";
import type { TrainingDraft } from "./trainingForm";

type VramWorkload = {
  resolution: number;
  batch_size: number;
  lora_rank: number;
};

export type VramPlanRequest = VramWorkload & {
  model_family: string;
  task?: string;
  vram_gib?: number;
  sm?: [number, number] | string;
  num_blocks?: number;
  include_prequantized: boolean;
  include_experimental: boolean;
  top_k?: number;
  base_config?: Record<string, unknown>;
};

export type VramRecommendation = {
  id: string;
  label: string;
  tier: "recommended_fastest" | "balanced" | "low_vram_prequantized" | "best_effort_exceeds_budget";
  quant_mode: string;
  prequantized_format: string | null;
  fits_vram: boolean;
  estimated_peak_vram_gib: number;
  headroom_gib: number;
  estimated_relative_speed: number;
  breakdown: {
    resident_weights_gib: number;
    activations_and_state_gib: number;
    per_block_resident_gib: number;
    resident_blocks: number;
  };
  config_patch: TrainingDraft;
  notes: string[];
  compat: { ok: true; warnings: string[]; relaxed: string[] };
};

export type VramPlanResponse = {
  ok: true;
  model_family: string;
  display_name: string;
  num_blocks: number;
  max_swappable_blocks: number;
  hardware: {
    vram_gib: number;
    usable_vram_gib: number;
    reserve_gib: number;
    sm: [number, number];
    supports_bf16: boolean;
  };
  workload: VramWorkload & { task: string | null };
  recommendations: VramRecommendation[];
  rejected_count: number;
  rejected: { id: string; reason: string }[];
};

export function plannerWorkload(draft: TrainingDraft, mergedConfig: Record<string, unknown>) {
  const read = (key: string) => draft[key] === "" ? mergedConfig[key] : draft[key] ?? mergedConfig[key];
  const family = String(read("model_family") || "anima");
  const datasets = Array.isArray(mergedConfig.datasets) ? mergedConfig.datasets : [];
  const resolutions = datasets.map((dataset) => Number(dataset?.resolution)).filter(Number.isFinite);
  return {
    model_family: family,
    resolution: Number(read("resolution") ?? (resolutions.length ? Math.max(...resolutions) : 1024)),
    batch_size: Number(read("train_batch_size") ?? 1),
    lora_rank: Number(read("network_dim") ?? 16),
    ...(family === "qwen_image_2_1" ? { task: String(read("qwen_image_2_1_task") || "t2i") } : {}),
  };
}

export function planVram(request: VramPlanRequest) {
  return apiRequest<VramPlanResponse>("/api/config/vram-plan", {
    method: "POST",
    body: JSON.stringify(request),
  });
}
