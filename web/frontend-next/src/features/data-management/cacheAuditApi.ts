import { apiRequest } from "../../api/client";
import type {
  CacheAuditRequest, CacheAuditResult, CacheCleanupPlan, CacheCleanupResult, CachePreviewRequest,
} from "./cacheAuditTypes";

const ROOT = "/api/data-management";

export function auditCache(request: CacheAuditRequest) {
  return apiRequest<CacheAuditResult>(`${ROOT}/cache-audit`, {
    method: "POST",
    body: JSON.stringify(request),
  });
}

export function previewCacheCleanup(request: CachePreviewRequest) {
  return apiRequest<CacheCleanupPlan>(`${ROOT}/cache-cleanup/preview`, {
    method: "POST",
    body: JSON.stringify(request),
  });
}

export function cleanupCache({ request, plan }: { request: CachePreviewRequest; plan: CacheCleanupPlan }) {
  return apiRequest<CacheCleanupResult>(`${ROOT}/cache-cleanup`, {
    method: "POST",
    body: JSON.stringify({
      ...request,
      confirmed: true,
      plan_revision: plan.plan_revision,
      expected_items: plan.expected_items,
    }),
  });
}
