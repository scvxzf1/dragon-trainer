import { create } from "zustand";

type Selection = { taskId: string; file: string; name: string };

export const useCompareSelection = create<{
  first?: Selection;
  select: (first?: Selection) => void;
}>(set => ({ select: first => set({ first }) }));

export function isRelativeWeight(file: string) {
  return Boolean(file.trim()) && !/^(?:[/\\]|[a-z]+:|~[/\\])/i.test(file.trim()) && !file.split(/[/\\]/).includes("..");
}

export function analysisLink(first: Selection, second?: Selection) {
  const params = (side: string, item: Selection) =>
    `task_${side}=${encodeURIComponent(item.taskId)}&file_${side}=${encodeURIComponent(item.file)}`;
  return `/weight-analysis?${params("a", first)}${second ? `&${params("b", second)}` : ""}`;
}
