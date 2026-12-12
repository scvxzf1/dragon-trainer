import { apiRequest } from "../../api/client";

export type GlobalSettings = Record<string, unknown> & {
  ok?: boolean;
  message?: string;
  requires_reload?: boolean;
  ui_shortcuts?: Record<string, string>;
  revision?: string;
  defaults?: Record<string, unknown>;
  path_overrides?: Record<string, string>;
  effective_paths?: Record<string, string>;
};
export type ModelConfigItem = {
  id: string;
  name: string;
  model_family: string;
  pretrained_model_name_or_path: string;
  qwen3: string;
  vae: string;
  complete?: boolean;
  training_tasks?: string[];
  capability_labels?: string[];
};
export type ModelConfigResponse = {
  ok?: boolean;
  items: ModelConfigItem[];
  default_id: string;
  revision: string;
  groups?: { id: string; label: string; item_ids: string[] }[];
};

export type ModelPathStatus = {
  path: string;
  kind: "empty" | "file" | "directory" | "missing";
  size_bytes?: number;
};

export type SettingsDirectoryEntry = {
  name: string;
  path: string;
  kind: "directory";
};

export type SettingsDirectoryPage = {
  ok?: boolean;
  roots: { name: string; path: string }[];
  directory: string;
  parent: string | null;
  entries: SettingsDirectoryEntry[];
  offset: number;
  next_offset: number | null;
  total: number;
  truncated: boolean;
};

export const settingsKeys = {
  global: ["settings", "global"] as const,
  models: ["settings", "models"] as const,
};

const HIDE_SCROLLBARS_STORAGE_KEY = "dragon-next-ui-v1-hide-scrollbars";

export function readCachedHideScrollbars(): boolean | undefined {
  try {
    const raw = window.localStorage.getItem(HIDE_SCROLLBARS_STORAGE_KEY);
    if (raw === "true") return true;
    if (raw === "false") return false;
  } catch {
    // Ignore storage restriction errors in private browsing.
  }
  return undefined;
}

export function writeCachedHideScrollbars(value: boolean) {
  try {
    window.localStorage.setItem(HIDE_SCROLLBARS_STORAGE_KEY, String(value));
  } catch {
    // Ignore storage restriction errors in private browsing.
  }
}

export const fetchGlobalSettings = async (signal?: AbortSignal) => {
  const data = await apiRequest<GlobalSettings>("/api/settings/global", { signal });
  if (typeof data.dragon_hide_scrollbars === "boolean") {
    writeCachedHideScrollbars(data.dragon_hide_scrollbars);
    return data;
  }
  const cached = readCachedHideScrollbars();
  return cached === undefined ? data : { ...data, dragon_hide_scrollbars: cached };
};
export const saveGlobalSettings = async (payload: Record<string, unknown>) => {
  const submittedHide =
    typeof payload.dragon_hide_scrollbars === "boolean"
      ? payload.dragon_hide_scrollbars
      : undefined;
  if (submittedHide !== undefined) {
    writeCachedHideScrollbars(submittedHide);
  }
  const data = await apiRequest<GlobalSettings>("/api/settings/global", {
    method: "PUT",
    body: JSON.stringify(payload),
  });
  if (typeof data.dragon_hide_scrollbars === "boolean") {
    writeCachedHideScrollbars(data.dragon_hide_scrollbars);
    return data;
  }
  const fallback = submittedHide ?? readCachedHideScrollbars();
  return fallback === undefined ? data : { ...data, dragon_hide_scrollbars: fallback };
};
export const fetchModelConfigs = (signal?: AbortSignal) =>
  apiRequest<ModelConfigResponse>("/api/settings/model-configs", { signal });
export const saveModelConfigs = (payload: ModelConfigResponse) =>
  apiRequest<ModelConfigResponse>("/api/settings/model-configs", {
    method: "PUT",
    body: JSON.stringify(payload),
  });

export const fetchModelPathStatus = (path: string, signal?: AbortSignal) =>
  apiRequest<ModelPathStatus>(
    `/api/settings/model-path-status?path=${encodeURIComponent(path)}`,
    { signal },
  );

export const fetchSettingsDirectories = (
  directory?: string,
  offset = 0,
  signal?: AbortSignal,
) => {
  const params = new URLSearchParams({ offset: String(offset), limit: "100" });
  if (directory) params.set("directory", directory);
  return apiRequest<SettingsDirectoryPage>(
    `/api/settings/directories?${params.toString()}`,
    { signal },
  );
};
