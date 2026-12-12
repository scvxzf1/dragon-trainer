import type { HistoryTaskSummary } from "./api";

export const COLLECTION_SEPARATOR = "/";
export const DIRECT_COLLECTION_PREFIX = "direct:";
export const MAX_COLLECTION_LENGTH = 48;

export type CollectionPathParts = {
  parent: string;
  child: string;
};

export type ParsedCollectionFilter = {
  mode: "all" | "uncategorized" | "parent" | "direct" | "child";
  parent: string;
  child: string;
};

export type SubCollectionNode = {
  name: string;
  fullPath: string;
  count: number;
};

export type ParentCollectionNode = {
  name: string;
  totalCount: number;
  directCount: number;
  children: SubCollectionNode[];
};

export function sanitizeCollectionSegment(raw: string): string {
  return raw
    .replace(/[/\\]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function splitCollectionPath(raw: string | undefined | null): CollectionPathParts {
  const cleaned = String(raw || "")
    .replace(/\\/g, "/")
    .trim()
    .replace(/^\/+|\/+$/g, "");
  if (!cleaned) return { parent: "", child: "" };
  const slash = cleaned.indexOf(COLLECTION_SEPARATOR);
  if (slash < 0) return { parent: cleaned, child: "" };
  const parent = cleaned.slice(0, slash).trim();
  const child = sanitizeCollectionSegment(cleaned.slice(slash + 1));
  return { parent, child };
}

export function joinCollectionPath(parent: string, child?: string): string {
  const p = sanitizeCollectionSegment(parent);
  if (!p) return "";
  const c = sanitizeCollectionSegment(child || "");
  return c ? `${p}${COLLECTION_SEPARATOR}${c}` : p;
}

export function parseCollectionFilter(filterValue: string): ParsedCollectionFilter {
  if (filterValue === "all") return { mode: "all", parent: "", child: "" };
  if (!filterValue) return { mode: "uncategorized", parent: "", child: "" };
  if (filterValue.startsWith(DIRECT_COLLECTION_PREFIX)) {
    const parent = sanitizeCollectionSegment(filterValue.slice(DIRECT_COLLECTION_PREFIX.length));
    return parent
      ? { mode: "direct", parent, child: "" }
      : { mode: "uncategorized", parent: "", child: "" };
  }
  const { parent, child } = splitCollectionPath(filterValue);
  if (!parent) return { mode: "uncategorized", parent: "", child: "" };
  return child
    ? { mode: "child", parent, child }
    : { mode: "parent", parent, child: "" };
}

export function matchesCollectionFilter(
  taskGroup: string | undefined | null,
  filterValue: string,
): boolean {
  const parsed = parseCollectionFilter(filterValue);
  const group = String(taskGroup || "");
  if (parsed.mode === "all") return true;
  if (parsed.mode === "uncategorized") return !group;
  const { parent, child } = splitCollectionPath(group);
  if (parsed.mode === "parent") return parent === parsed.parent;
  if (parsed.mode === "direct") return parent === parsed.parent && !child;
  return parent === parsed.parent && child === parsed.child;
}

export function isAggregateCollectionFilter(filterValue: string): boolean {
  const { mode } = parseCollectionFilter(filterValue);
  return mode === "all" || mode === "parent";
}

export function formatCollectionFilterLabel(filterValue: string): string {
  const parsed = parseCollectionFilter(filterValue);
  if (parsed.mode === "all") return "";
  if (parsed.mode === "uncategorized") return "未分类";
  if (parsed.mode === "direct") return `${parsed.parent} / 仅直属`;
  if (parsed.mode === "child") return `${parsed.parent} / ${parsed.child}`;
  return parsed.parent;
}

export function formatCollectionBadge(
  taskGroup: string | undefined | null,
  activeFilter = "all",
  hasSubCollections = false,
): string {
  const { parent, child } = splitCollectionPath(taskGroup);
  if (!parent) return "未分类";
  const parsed = parseCollectionFilter(activeFilter);
  if (parsed.parent && parsed.parent === parent) {
    if (child) return child;
    return hasSubCollections ? "直属" : parent;
  }
  return child ? `${parent} / ${child}` : parent;
}

export function buildCollectionTree(
  allNames: string[],
  tasks: HistoryTaskSummary[],
): ParentCollectionNode[] {
  const byParent = new Map<string, { childrenOrder: string[] }>();
  const ensureParent = (name: string) => {
    let entry = byParent.get(name);
    if (!entry) {
      entry = { childrenOrder: [] };
      byParent.set(name, entry);
    }
    return entry;
  };
  for (const raw of allNames) {
    const { parent, child } = splitCollectionPath(raw);
    if (!parent) continue;
    const entry = ensureParent(parent);
    if (child && !entry.childrenOrder.includes(child)) {
      entry.childrenOrder.push(child);
    }
  }
  const directCounts = new Map<string, number>();
  const childCounts = new Map<string, number>();
  for (const task of tasks) {
    const { parent, child } = splitCollectionPath(task.group);
    if (!parent) continue;
    const entry = ensureParent(parent);
    if (child) {
      if (!entry.childrenOrder.includes(child)) entry.childrenOrder.push(child);
      const fullPath = joinCollectionPath(parent, child);
      childCounts.set(fullPath, (childCounts.get(fullPath) ?? 0) + 1);
    } else {
      directCounts.set(parent, (directCounts.get(parent) ?? 0) + 1);
    }
  }
  return [...byParent.entries()].map(([name, entry]) => {
    const directCount = directCounts.get(name) ?? 0;
    const children = entry.childrenOrder.map((childName) => {
      const fullPath = joinCollectionPath(name, childName);
      return {
        name: childName,
        fullPath,
        count: childCounts.get(fullPath) ?? 0,
      };
    });
    const totalCount =
      directCount + children.reduce((sum, item) => sum + item.count, 0);
    return { name, totalCount, directCount, children };
  });
}

export function remapCollectionPath(
  rawGroup: string,
  target: string,
  nextTarget: string | null,
  level: "parent" | "child",
): string | null {
  const { parent, child } = splitCollectionPath(rawGroup);
  if (!parent) return null;
  if (level === "parent") {
    if (parent !== target) return null;
    if (!nextTarget) return "";
    return joinCollectionPath(nextTarget, child);
  }
  const full = joinCollectionPath(parent, child);
  if (full !== target) return null;
  return nextTarget ?? parent;
}

export function updateCollectionSettingsForMutation(
  collectionOrder: string[],
  configGroupOrder: Record<string, string[]>,
  target: string,
  nextTarget: string | null,
  level: "parent" | "child",
): { collection_order: string[]; config_group_order: Record<string, string[]> } {
  const nextOrder: string[] = [];
  const pushUnique = (value: string) => {
    if (value && !nextOrder.includes(value)) nextOrder.push(value);
  };
  for (const entry of collectionOrder) {
    const remapped = remapCollectionPath(entry, target, nextTarget, level);
    if (remapped === null) pushUnique(entry);
    else if (remapped) pushUnique(remapped);
  }
  if (nextTarget) pushUnique(nextTarget);
  if (level === "child" && !nextTarget) {
    const { parent } = splitCollectionPath(target);
    if (parent) pushUnique(parent);
  }

  const nextConfigOrder: Record<string, string[]> = {};
  for (const [key, list] of Object.entries(configGroupOrder)) {
    const remapped = remapCollectionPath(key, target, nextTarget, level);
    const destKey = remapped === null ? key : remapped;
    if (!destKey) continue;
    const merged = nextConfigOrder[destKey] ?? [];
    for (const item of list) {
      if (!merged.includes(item)) merged.push(item);
    }
    nextConfigOrder[destKey] = merged;
  }
  return { collection_order: nextOrder, config_group_order: nextConfigOrder };
}
