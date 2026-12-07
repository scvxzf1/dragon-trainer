import { QueryClient } from '@tanstack/react-query';
import { expect, it } from 'vitest';
import { historyKeys } from './api';
import { patchHistoryListCache } from './historyCache';

it('patches loaded tasks across pages and adjusts the global count once per deletion', () => {
  const client = new QueryClient();
  const key = [...historyKeys.list, 200, ''];
  const original = { pages: ['a','b','c'].map(id => ({ tasks: [{ id }], total: 6 })), pageParams: [0,1,2] };
  client.setQueryData(key, original);
  patchHistoryListCache(client, { ok: true });
  expect(client.getQueryData(key)).toBe(original);
  patchHistoryListCache(client, { tasks: [{ id: 'a', group: 'moved' }], deleted_task_ids: ['b', 'b', 'unloaded'] });
  expect(client.getQueryData(key)).toEqual({ ...original, pages: [
    { tasks: [{ id: 'a', group: 'moved' }], total: 5 }, { tasks: [], total: 5 }, { tasks: [{ id: 'c' }], total: 5 },
  ] });
});
