import { FALLBACK_MODEL_FAMILIES } from "../training-config/domain/model-family.js";
import type { CleanupBlockedItem } from "./dataManagementTypes";

export const CACHE_FAMILIES: Record<string, string> = Object.fromEntries(
  FALLBACK_MODEL_FAMILIES.map((item) => [item.name, item.display_name]),
);
export const CACHE_STATUSES = {
  valid_active: "当前族有效",
  schema_drifted: "格式或参数不匹配",
  foreign_family: "其他模型族",
  orphan_no_image: "缺少源图",
};
export type CacheFamily = string;
export type CacheStatus = keyof typeof CACHE_STATUSES;
export type CleanupCategory = Exclude<CacheStatus, "valid_active">;

export type CacheAuditRequest = {
  root_id: string;
  path: string;
  model_family: CacheFamily;
  image_root_id?: string;
  image_path?: string;
  moss_te_quantization?: "nf4" | "bf16" | "auto" | "w4a8";
  moss_max_token_length?: number;
};

export type CachePreviewRequest = CacheAuditRequest & { categories: CleanupCategory[] };

export type CacheItem = {
  path: string;
  status: CacheStatus;
  family: CacheFamily;
  kind: "latents" | "te" | "pe";
  reason: string;
  size_bytes: number;
};

type CacheScopeResult = {
  ok: true;
  root_id: string;
  path: string;
  cache_dir: string;
  active_family: CacheFamily;
  reclaimable_bytes: number;
  items: CacheItem[];
};

type CacheBucket = { count: number; bytes: number };

export type CacheAuditResult = CacheScopeResult & {
  image_dir: string | null;
  total_cache_files: number;
  total_cache_bytes: number;
  reclaimable_count: number;
  by_status: Record<CacheStatus, CacheBucket>;
  by_family: Partial<Record<CacheFamily, CacheBucket>>;
  truncated: boolean;
};

export type CacheCleanupPlan = CacheScopeResult & {
  categories: CleanupCategory[];
  plan_revision: string;
  delete_count: number;
  expected_items: string[];
  blocked: CleanupBlockedItem[];
};

export type CacheCleanupResult = {
  ok: true;
  root_id: string;
  path: string;
  plan_revision: string;
  deleted_count: number;
  freed_bytes: number;
  deleted_paths: string[];
};
