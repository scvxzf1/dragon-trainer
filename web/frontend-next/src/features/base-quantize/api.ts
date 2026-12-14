import { apiRequest } from "../../api/client";
import { fetchGpus, type GpuInfo, type GpuInventory } from "../live-monitor/api";
import type { ModelConfigResponse } from "../settings/api";

export { fetchGpus, type GpuInfo, type GpuInventory };

export type QuantizeFormat = "qtip_1mad" | "mixed_nf4";

export type FamilyCapability = {
  source_kinds: string[];
  policies?: string[];
  default_aqlora_scope?: string;
};

export type QuantizePreset = {
  id: string;
  label: string;
  description: string;
  params: Record<string, unknown>;
  requires_hessian_dir?: boolean;
  supported_families?: string[];
};

export type BaseQuantFormatCatalog = {
  id: QuantizeFormat;
  label: string;
  description: string;
  supported_families: string[];
  family_capabilities: Record<string, FamilyCapability>;
  presets: QuantizePreset[];
  defaults: Record<string, unknown>;
  options: Record<string, unknown[]>;
};

export type BaseQuantCatalogResponse = {
  ok: boolean;
  formats: BaseQuantFormatCatalog[];
  families: { id: string; label: string }[];
  cpu_info?: { logical_cores: number };
  gpu_busy: boolean;
  gpu_busy_reason: string | null;
};

export type BaseQuantHistoryEntry = {
  id: string;
  action: "plan" | "convert" | "verify" | "collect_hessian";
  format: QuantizeFormat;
  family: string;
  source: string;
  output: string;
  status: string;
  verified?: boolean;
  finished_at_text?: string;
  summary?: Record<string, unknown> | null;
};

export type BaseQuantStatusResponse = {
  ok: boolean;
  status: "idle" | "running" | "completed" | "failed" | "stopped";
  running: boolean;
  action: "plan" | "convert" | "verify" | "collect_hessian" | null;
  format: QuantizeFormat | null;
  family: string | null;
  error: string | null;
  started_at_text: string;
  finished_at_text: string;
  elapsed_sec: number;
  logs: string[];
  last_request: Record<string, unknown>;
  plan_report: Record<string, unknown> | null;
  result: Record<string, unknown> | null;
  verify_result: Record<string, unknown> | null;
  history: BaseQuantHistoryEntry[];
};

export type CpuPriority = "normal" | "low";

export type QuantizeRequest = {
  format: string;
  family: string;
  source: string;
  params: Record<string, unknown>;
  gpu_index?: number | null;
  cpu_priority?: CpuPriority;
};

export type SuggestHessianRequest = {
  family: string;
  source: string;
  mode: "diag_h" | "block_ldlq";
  module_filter?: string;
};

export type SuggestHessianResponse = {
  ok: boolean;
  output_dir: string;
  dirname: string;
  source_bytes: number;
  estimated_bytes: number;
  free_bytes: number;
  enough_space: boolean;
  exists: boolean;
  existing_files: number;
};

export type CollectHessianRequest = {
  family: string;
  source: string;
  output_dir: string;
  gpu_index?: number | null;
  cpu_priority?: CpuPriority;
  params: {
    mode: "diag_h" | "block_ldlq";
    synthetic: boolean;
    cache_dir?: string;
    num_samples: number;
    timesteps: string;
    aqlora_scope: string;
    bits: number;
    L?: number | null;
    seq_len: number;
    seed: number;
    max_modules_per_pass: number;
    module_filter?: string;
    device: string;
    acc_device: string;
    stream_blocks: boolean;
    resume: boolean;
    threads?: number | null;
    interop_threads?: number | null;
  };
};

export type SuggestOutputResponse = {
  ok: boolean;
  output: string;
  filename: string;
  source_bytes: number;
  estimated_bytes: number;
  free_bytes: number;
  enough_space: boolean;
  exists: boolean;
};

export const baseQuantizeKeys = {
  catalog: ["base-quantize", "catalog"] as const,
  status: ["base-quantize", "status"] as const,
  models: ["base-quantize", "models"] as const,
  gpus: ["base-quantize", "gpus"] as const,
};

export const fetchBaseQuantCatalog = (signal?: AbortSignal) =>
  apiRequest<BaseQuantCatalogResponse>("/api/base-quantize/catalog", { signal });

export const fetchBaseQuantStatus = (signal?: AbortSignal) =>
  apiRequest<BaseQuantStatusResponse>("/api/base-quantize/status", { signal });

export const fetchQuantizeModelConfigs = (signal?: AbortSignal) =>
  apiRequest<ModelConfigResponse>("/api/settings/model-configs", { signal });

export const suggestQuantizeOutput = (payload: QuantizeRequest) =>
  apiRequest<SuggestOutputResponse>("/api/base-quantize/suggest-output", {
    method: "POST",
    body: JSON.stringify(payload),
  });

export const suggestHessianDir = (payload: SuggestHessianRequest) =>
  apiRequest<SuggestHessianResponse>("/api/base-quantize/suggest-hessian", {
    method: "POST",
    body: JSON.stringify(payload),
  });

export const collectHessian = (payload: CollectHessianRequest) =>
  apiRequest<BaseQuantStatusResponse>("/api/base-quantize/collect-hessian", {
    method: "POST",
    body: JSON.stringify(payload),
  });

export const planQuantization = (payload: QuantizeRequest) =>
  apiRequest<BaseQuantStatusResponse>("/api/base-quantize/plan", {
    method: "POST",
    body: JSON.stringify(payload),
  });

export const startQuantization = (
  payload: QuantizeRequest & { output: string; auto_verify: boolean },
) =>
  apiRequest<BaseQuantStatusResponse>("/api/base-quantize/start", {
    method: "POST",
    body: JSON.stringify(payload),
  });

export const verifyQuantization = (payload: {
  format: string;
  family: string;
  output: string;
  source: string | null;
}) =>
  apiRequest<BaseQuantStatusResponse>("/api/base-quantize/verify", {
    method: "POST",
    body: JSON.stringify(payload),
  });

export const stopQuantization = () =>
  apiRequest<BaseQuantStatusResponse>("/api/base-quantize/stop", {
    method: "POST",
  });
