import type { ModelConfigItem, ModelConfigResponse } from "./api";

export const MODEL_PATHS = [
  ["pretrained_model_name_or_path", "DiT 模型"],
  ["qwen3", "Qwen3 文本编码器"],
  ["vae", "VAE"],
] as const;

export type ModelPathKey = (typeof MODEL_PATHS)[number][0];

export type ModelConfigValidationIssue = {
  itemId: string;
  itemName: string;
  fieldKey: "name" | ModelPathKey;
  fieldLabel: string;
  message: string;
};

export function findMissingModelPaths(item: ModelConfigItem) {
  return MODEL_PATHS.filter(([key]) => !String(item[key] || "").trim());
}

export function isModelItemIncomplete(item: ModelConfigItem): boolean {
  return !String(item.name || "").trim() || findMissingModelPaths(item).length > 0;
}

export function validateModelLibrary(
  data: ModelConfigResponse,
): ModelConfigValidationIssue | null {
  const seenNames = new Map<string, string>();
  for (const entry of data.items) {
    const name = String(entry.name || "").trim();
    if (!name) {
      return {
        itemId: entry.id,
        itemName: "未命名配置",
        fieldKey: "name",
        fieldLabel: "名称",
        message: "存在未填写名称的模型配置，请补全后再保存",
      };
    }
    const normalizedName = name.toLowerCase();
    if (seenNames.has(normalizedName)) {
      return {
        itemId: entry.id,
        itemName: name,
        fieldKey: "name",
        fieldLabel: "名称",
        message: `模型配置名称“${name}”重复，请修改后再保存`,
      };
    }
    seenNames.set(normalizedName, entry.id);
    const missing = findMissingModelPaths(entry);
    if (missing.length > 0) {
      const [fieldKey, fieldLabel] = missing[0];
      return {
        itemId: entry.id,
        itemName: name,
        fieldKey,
        fieldLabel,
        message: `模型配置“${name}”缺少${fieldLabel}，请补全后再保存`,
      };
    }
  }
  return null;
}

export function modelGroups(data: ModelConfigResponse) {
  return data.groups?.length
    ? data.groups
    : [
        {
          id: "ungrouped",
          label: "未分组",
          item_ids: data.items.map((item) => item.id),
        },
      ];
}
export function addModel(
  data: ModelConfigResponse,
  groupId?: string,
): ModelConfigResponse {
  const groups = modelGroups(data);
  const item: ModelConfigItem = {
    id: `model-${crypto.randomUUID().slice(0, 12)}`,
    name: `模型配置 ${data.items.length + 1}`,
    model_family: "anima",
    pretrained_model_name_or_path: "",
    qwen3: "",
    vae: "",
  };
  return {
    ...data,
    items: [...data.items, item],
    groups: groups.map((group) =>
      group.id === (groupId || groups[0].id)
        ? { ...group, item_ids: [...group.item_ids, item.id] }
        : group,
    ),
  };
}
export function deleteModel(
  data: ModelConfigResponse,
  id: string,
): ModelConfigResponse {
  if (data.default_id === id || data.items.length <= 1) return data;
  return {
    ...data,
    items: data.items.filter((item) => item.id !== id),
    groups: modelGroups(data).map((group) => ({
      ...group,
      item_ids: group.item_ids.filter((itemId) => itemId !== id),
    })),
  };
}
export function moveModel(
  data: ModelConfigResponse,
  id: string,
  target: string,
) {
  if (
    !modelGroups(data).some((group) => group.id === target) ||
    !data.items.some((item) => item.id === id)
  )
    return data;
  return {
    ...data,
    groups: modelGroups(data).map((group) => ({
      ...group,
      item_ids: [
        ...group.item_ids.filter((itemId) => itemId !== id),
        ...(group.id === target ? [id] : []),
      ],
    })),
  };
}
export function reorderModel(
  data: ModelConfigResponse,
  id: string,
  direction: number,
) {
  return {
    ...data,
    groups: modelGroups(data).map((group) => {
      const index = group.item_ids.indexOf(id);
      const next = index + direction;
      if (index < 0 || next < 0 || next >= group.item_ids.length) return group;
      const item_ids = [...group.item_ids];
      [item_ids[index], item_ids[next]] = [item_ids[next], item_ids[index]];
      return { ...group, item_ids };
    }),
  };
}
