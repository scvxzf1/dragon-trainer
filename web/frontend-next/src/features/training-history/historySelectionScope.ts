import type { HistoryTaskSummary } from "./api";
import type { historyStacks } from "./historyOrder";

export function historyPageSizes(stacked: boolean, stackCount: number) {
  return { pageSize: stacked ? 10 : 100, stackPageSize: stackCount === 1 ? 25 : 10 };
}

export function renderedHistoryIds(tasks: HistoryTaskSummary[], stacks: ReturnType<typeof historyStacks>, stacked: boolean, page: number, stackPages: Record<string, number>, defaultOpen = false) {
  const { pageSize, stackPageSize } = historyPageSizes(stacked, stacks.length);
  const rendered = stacked
    ? stacks.slice(page * pageSize, (page + 1) * pageSize).flatMap((stack) => {
      const groupPage = stackPages[stack.id] ?? (defaultOpen ? 0 : -1);
      if (groupPage < 0) return [];
      const lastPage = Math.max(0, Math.ceil(stack.tasks.length / stackPageSize) - 1);
      const offset = Math.min(groupPage, lastPage) * stackPageSize;
      return stack.tasks.slice(offset, offset + stackPageSize);
    })
    : tasks.slice(page * pageSize, (page + 1) * pageSize);
  return new Set(rendered.flatMap((task) => task.id ? [task.id] : []));
}
