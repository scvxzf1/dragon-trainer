import type { InfiniteData, QueryClient } from '@tanstack/react-query';
import { historyKeys, type HistoryTaskSummary } from './api';

type Page = { tasks?: HistoryTaskSummary[]; total?: number };
export type HistoryBatchResult = { ok?: boolean; message?: string; tasks?: HistoryTaskSummary[]; deleted_task_ids?: string[] };

export function patchHistoryListCache(client: QueryClient, result: HistoryBatchResult) {
  const updated = new Map(result.tasks?.filter(task => task.id).map(task => [task.id!, task]));
  const deleted = new Set(result.deleted_task_ids);
  if (!updated.size && !deleted.size) return;
  client.setQueriesData<InfiniteData<Page>>({ queryKey: historyKeys.list }, old => {
    if (!Array.isArray(old?.pages)) return old;
    const removed = new Set<string>();
    let changed = false;
    const pages = old.pages.map(page => {
      if (!page.tasks?.some(task => task.id && (updated.has(task.id) || deleted.has(task.id)))) return page;
      changed = true;
      return { ...page, tasks: page.tasks.flatMap(task => {
        if (task.id && deleted.has(task.id)) { removed.add(task.id); return []; }
        return [updated.get(task.id ?? '') ?? task];
      }) };
    });
    if (!changed) return old;
    return { ...old, pages: removed.size ? pages.map(page => page.total === undefined ? page :
      { ...page, total: Math.max(0, page.total - removed.size) }) : pages };
  });
}
