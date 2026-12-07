import type { HistoryTaskSummary } from "./api";
import { historyConfigKey, historyConfigLabel } from "./historyOrder";

export function formatHistoryConfigDisplay(raw: string) {
  const path = raw.replace(/^(source|legacy|task):/, "").replaceAll("\\", "/");
  const separator = path.lastIndexOf("/");
  return { full: raw, name: path.slice(separator + 1) || path, dir: separator > 0 ? path.slice(0, separator) : undefined };
}
export const historyStateFilterLabel = (state: string) => ({ idle: "完成", running: "运行中", error: "异常", interrupted: "已中断" })[state] ?? state;
export const historyArchivedFilterLabel = (value: string) => ({ active: "未归档", archived: "已归档", all: "全部" })[value] ?? value;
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
