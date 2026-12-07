import type { HistoryTaskSummary } from "./api";
import type { historyStacks } from "./historyOrder";

export function renderedHistoryIds(tasks: HistoryTaskSummary[], stacks: ReturnType<typeof historyStacks>, stacked: boolean, page: number, stackPages: Record<string, number>, defaultOpen = false) {
  const rendered = stacked
    ? stacks.slice(page * 10, (page + 1) * 10).flatMap((stack) => {
      const groupPage = stackPages[stack.id] ?? (defaultOpen ? 0 : -1);
      if (groupPage < 0) return [];
      const offset = Math.min(groupPage, Math.max(0, Math.ceil(stack.tasks.length / 10) - 1)) * 10;
      return stack.tasks.slice(offset, offset + 10);
    })
    : tasks.slice(page * 100, (page + 1) * 100);
  return new Set(rendered.flatMap((task) => task.id ? [task.id] : []));
}
