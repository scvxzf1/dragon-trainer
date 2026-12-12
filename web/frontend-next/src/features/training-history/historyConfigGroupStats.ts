import type { HistoryCollections, HistoryTaskSummary } from "./api";
import { historyConfigKey, historyConfigLabel, historyConfigOrder } from "./historyOrder";
import {
  isAggregateCollectionFilter,
  matchesCollectionFilter,
  parseCollectionFilter,
} from "./historyCollectionHierarchy";

export type ConfigGroupSortMode = "custom" | "recent" | "count" | "errors" | "name";
type ConfigGroupStatusTone = "running" | "error" | "interrupted" | "idle" | "neutral";
export type ConfigGroupSummary = {
  key: string; collection: string; collections: string[]; label: string; modelFamily: string;
  visibleCount: number; loadedCount: number; trainingCount: number; preprocessCount: number;
  errorCount: number; runningCount: number; idleCount: number; interruptedCount: number;
  archivedCount: number; unarchivedCount: number; latestStartedAt: number; statusTone: ConfigGroupStatusTone;
  visibleIds: string[]; loadedIds: string[]; trainingIds: string[]; errorIds: string[]; archivedIds: string[]; unarchivedIds: string[];
};

const isError = (task: HistoryTaskSummary) => ["error", "failed"].includes(task.state || "");
const isInterrupted = (task: HistoryTaskSummary) => ["interrupted", "stopped"].includes(task.state || "");
const isRunning = (task: HistoryTaskSummary) => ["queued", "starting", "running", "training", "compiling", "caching", "saving"].includes(task.state || "");
const timestamp = (task: HistoryTaskSummary) => {
  const n = Number(task.started_at ?? 0);
  return Number.isFinite(n) ? (n > 1e12 ? n : n * 1000) : 0;
};

export function buildConfigGroupSummaries(allTasks: HistoryTaskSummary[], filteredTasks: HistoryTaskSummary[], collection: string, settings?: HistoryCollections): ConfigGroupSummary[] {
  const includes = (task: HistoryTaskSummary) => matchesCollectionFilter(task.group, collection);
  const loaded = allTasks.filter(includes), visible = filteredTasks.filter(includes);
  const byKey = new Map<string, ConfigGroupSummary>();
  const latestFamilyAt = new Map<string, number>();
  for (const task of loaded) {
    const key = historyConfigKey(task);
    let group = byKey.get(key);
    if (!group) {
      group = { key, collection: task.group || "", collections: [], label: historyConfigLabel(task), modelFamily: "", visibleCount: 0, loadedCount: 0, trainingCount: 0, preprocessCount: 0, errorCount: 0, runningCount: 0, idleCount: 0, interruptedCount: 0, archivedCount: 0, unarchivedCount: 0, latestStartedAt: 0, statusTone: "neutral", visibleIds: [], loadedIds: [], trainingIds: [], errorIds: [], archivedIds: [], unarchivedIds: [] };
      byKey.set(key, group);
    }
    const taskTime = timestamp(task);
    group.loadedCount++; if (task.id) group.loadedIds.push(task.id);
    if (!group.collections.includes(task.group || "")) group.collections.push(task.group || "");
    group.latestStartedAt = Math.max(group.latestStartedAt, taskTime);
    const family = String(task.model_family || "").trim();
    if (family && (!group.modelFamily || taskTime >= (latestFamilyAt.get(key) ?? -1))) {
      group.modelFamily = family;
      latestFamilyAt.set(key, taskTime);
    }
    if (task.job === "training") { group.trainingCount++; if (task.id) group.trainingIds.push(task.id); }
    if (task.job === "preprocess") group.preprocessCount++;
    if (isError(task)) { group.errorCount++; if (task.id) group.errorIds.push(task.id); }
    else if (isRunning(task)) group.runningCount++;
    else if (isInterrupted(task)) group.interruptedCount++;
    else if (task.state === "idle") group.idleCount++;
    if (task.archived) { group.archivedCount++; if (task.id) group.archivedIds.push(task.id); }
    else { group.unarchivedCount++; if (task.id) group.unarchivedIds.push(task.id); }
  }
  const visibleIds = new Map<string, string[]>();
  for (const task of visible) {
    const key = historyConfigKey(task), ids = visibleIds.get(key) ?? [];
    if (task.id) ids.push(task.id);
    visibleIds.set(key, ids);
  }
  const starts = new Map(loaded.map(t => [t.id, timestamp(t)]));
  for (const [key, group] of byKey) {
    group.trainingIds.sort((a, b) => (starts.get(b) ?? 0) - (starts.get(a) ?? 0));
    group.visibleIds = visibleIds.get(key) ?? [];
    group.visibleCount = group.visibleIds.length;
    group.statusTone = group.runningCount ? "running" : group.errorCount ? "error" : group.interruptedCount ? "interrupted" : group.idleCount ? "idle" : "neutral";
  }
  const parsed = parseCollectionFilter(collection);
  if (!isAggregateCollectionFilter(collection)) {
    const exactCollection = parsed.mode === "direct" ? parsed.parent : collection;
    const order = historyConfigOrder(loaded, exactCollection, settings ?? { collection_order: [], config_group_order: {} });
    return [...byKey.values()].sort((a, b) => order.indexOf(a.key) - order.indexOf(b.key));
  }
  const collectionOrder = settings?.collection_order ?? [];
  const ranks = new Map<string, number>();
  let rank = 0;
  for (const c of [...collectionOrder, ...new Set(loaded.map(task => task.group || ""))]) {
    if (!matchesCollectionFilter(c, collection)) continue;
    for (const key of settings?.config_group_order[c] ?? []) if (!ranks.has(key)) ranks.set(key, rank++);
  }
  return [...byKey.values()].sort((a, b) => (ranks.get(a.key) ?? rank + 1) - (ranks.get(b.key) ?? rank + 1) || a.label.localeCompare(b.label));
}

export function sortConfigGroupSummaries(items: ConfigGroupSummary[], mode: ConfigGroupSortMode) {
  const out = [...items];
  if (mode === "recent") out.sort((a, b) => b.latestStartedAt - a.latestStartedAt || a.label.localeCompare(b.label));
  if (mode === "count") out.sort((a, b) => b.visibleCount - a.visibleCount || a.label.localeCompare(b.label));
  if (mode === "errors") out.sort((a, b) => b.errorCount - a.errorCount || b.latestStartedAt - a.latestStartedAt);
  if (mode === "name") out.sort((a, b) => a.label.localeCompare(b.label));
  return out;
}

export function mergeConfigGroupSummaries(groups: ConfigGroupSummary[], tasks: HistoryTaskSummary[]): ConfigGroupSummary {
  if (groups.length === 1) return groups[0];
  const ids = (field: 'loadedIds' | 'visibleIds' | 'trainingIds' | 'errorIds' | 'archivedIds' | 'unarchivedIds' | 'collections') =>
    [...new Set(groups.flatMap(group => group[field]))];
  const total = (field: 'preprocessCount' | 'runningCount' | 'idleCount' | 'interruptedCount') =>
    groups.reduce((sum, group) => sum + group[field], 0);
  const starts = new Map(tasks.map(task => [task.id, timestamp(task)]));
  const loadedIds = ids('loadedIds'), visibleIds = ids('visibleIds'), errorIds = ids('errorIds');
  const archivedIds = ids('archivedIds'), unarchivedIds = ids('unarchivedIds');
  const trainingIds = ids('trainingIds').sort((a,b) => (starts.get(b) ?? 0) - (starts.get(a) ?? 0));
  const runningCount = total('runningCount'), idleCount = total('idleCount'), interruptedCount = total('interruptedCount');
  const families = [...new Set(groups.map(group => group.modelFamily).filter(Boolean))];
  return { key: JSON.stringify(groups.map(group => group.key)), collection: '', collections: ids('collections'), label: `已选 ${groups.length} 个配置组`,
    modelFamily: families.length === 1 ? families[0] : '',
    loadedIds, visibleIds, errorIds, archivedIds, unarchivedIds, trainingIds, runningCount, idleCount, interruptedCount,
    loadedCount: loadedIds.length, visibleCount: visibleIds.length, errorCount: errorIds.length, archivedCount: archivedIds.length,
    unarchivedCount: unarchivedIds.length, trainingCount: trainingIds.length, preprocessCount: total('preprocessCount'),
    latestStartedAt: groups.reduce((latest, group) => Math.max(latest, group.latestStartedAt), 0),
    statusTone: runningCount ? 'running' : errorIds.length ? 'error' : interruptedCount ? 'interrupted' : idleCount ? 'idle' : 'neutral' };
}
