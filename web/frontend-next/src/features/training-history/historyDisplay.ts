import type { HistoryTaskSummary } from "./api";
import { historyConfigKey, historyConfigLabel } from "./historyOrder";
import { modelFamilyCapability, normalizeModelFamily } from "../training-config/domain/model-family.js";

export function formatHistoryConfigDisplay(raw: string) {
  const path = raw.replace(/^(source|legacy|task):/, "").replaceAll("\\", "/");
  const separator = path.lastIndexOf("/");
  return { full: raw, name: path.slice(separator + 1) || path, dir: separator > 0 ? path.slice(0, separator) : undefined };
}
export const historyStateFilterLabel = (state: string) => ({ idle: "完成", running: "运行中", error: "异常", interrupted: "已中断" })[state] ?? state;
export const historyArchivedFilterLabel = (value: string) => ({ active: "未归档", archived: "已归档", all: "全部" })[value] ?? value;

function legacyModelFamilyShortLabel(displayName: string): string {
  if (displayName === "Qwen Image 2.1") return "Qwen 2.1";
  if (displayName === "MOSS-Image") return "MOSS";
  return displayName;
}

export function formatModelFamilyBadge(family: string | undefined | null): string {
  const key = normalizeModelFamily(family);
  if (!key) return "";
  const capability = modelFamilyCapability(key);
  const displayName = String(capability?.display_name || "").trim();
  return displayName ? legacyModelFamilyShortLabel(displayName) : key;
}

export function formatCompactHistoryTime(value: unknown): string {
  if (value == null || value === "") return "";
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return String(value);
  const date = new Date(numeric > 1e12 ? numeric : numeric * 1000);
  if (Number.isNaN(date.getTime())) return "";
  const now = new Date();
  const sameYear = date.getFullYear() === now.getFullYear();
  return new Intl.DateTimeFormat("zh-CN", {
    ...(sameYear ? {} : { year: "2-digit" }),
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(date);
}

export function formatHistoryDayGroup(timestampMs: number): { key: string; label: string } | null {
  if (!timestampMs || !Number.isFinite(timestampMs)) return null;
  const date = new Date(timestampMs);
  if (Number.isNaN(date.getTime())) return null;
  const pad = (n: number) => String(n).padStart(2, "0");
  const key = `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
  const now = new Date();
  const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const dateStart = new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
  const dayDiff = Math.round((todayStart - dateStart) / 86_400_000);
  if (dayDiff === 0) return { key, label: `今天 · ${key}` };
  if (dayDiff === 1) return { key, label: `昨天 · ${key}` };
  return { key, label: key };
}
export function formatConfigGroupFilterValue(key: string, tasks: HistoryTaskSummary[]) {
  const task = tasks.find(item => historyConfigKey(item) === key);
  return formatHistoryConfigDisplay(task ? historyConfigLabel(task) : key).name;
}


export function splitConfigPrefixByNeighbors(names: string[]) {
  return names.map((name, index) => {
    const others = [names[index - 1], names[index + 1]].filter((value): value is string => Boolean(value));
    let prefix = "";
    for (const other of others) {
      let i = 0;
      while (i < name.length && i < other.length && name[i].toLowerCase() === other[i].toLowerCase()) i++;
      const boundary = Math.max(name.lastIndexOf("-", i - 1), name.lastIndexOf("_", i - 1), name.lastIndexOf("/", i - 1), name.lastIndexOf(".", i - 1), name.lastIndexOf(" ", i - 1));
      const candidate = boundary >= 0 ? name.slice(0, boundary + 1) : "";
      if (candidate.length > prefix.length) prefix = candidate;
    }
    const suffix = name.slice(prefix.length);
    return prefix.length >= 8 && (prefix.match(/[-_/. ]/g)?.length ?? 0) >= 2 && suffix ? { prefix, suffix } : { prefix: "", suffix: name };
  });
}
