import type { ContextMenuEntry } from '../../components/ContextMenu';
import type { HistoryTaskSummary } from './api';
import { mergeConfigGroupSummaries, type ConfigGroupSummary } from './historyConfigGroupStats';
import { formatHistoryConfigDisplay } from './historyDisplay';

type GroupAction = 'timeline' | 'compare' | 'select' | 'set_group' | 'archive' | 'unarchive' | 'cleanErrors' | 'delete' | 'runtime';
export type GroupHandler = (action: GroupAction, ids: string[], label: string) => void;
export function buildConfigGroupMenuItems(target: ConfigGroupSummary | ConfigGroupSummary[], run: GroupHandler, busy: boolean, tasks: HistoryTaskSummary[] = []): ContextMenuEntry[] {
  const group = Array.isArray(target) ? mergeConfigGroupSummaries(target, tasks) : target;
  const scope = Array.isArray(target) && target.length > 1 ? '所选分组' : '本组';
  const name = formatHistoryConfigDisplay(group.label).name;
  const item = (id: GroupAction, label: string, ids: string[], min = 1, danger = false): ContextMenuEntry => ({
    type: 'item', id, label, hint: String(ids.length), danger, disabled: busy || ids.length < min,
    onSelect: () => run(id, ids, name),
  });
  return [
    { type: 'header', id: 'scope', label: `${name} · 已加载 ${group.loadedCount} 条` },
    item('select', `选择${scope}当前匹配记录`, group.visibleIds),
    item('timeline', '合并训练时间线', group.trainingIds, 2),
    item('compare', '对比最近训练', group.trainingIds.slice(0, 4), 2),
    { type: 'separator', id: 'manage' },
    item('set_group', `移动${scope}到集合`, group.loadedIds),
    item('archive', `归档${scope}已加载记录`, group.unarchivedIds),
    item('unarchive', `取消${scope}记录归档`, group.archivedIds),
    { type: 'separator', id: 'remove' },
    item('cleanErrors', `清理${scope}异常记录`, group.errorIds, 1, true),
    item('delete', `仅删除${scope}已加载记录`, group.loadedIds, 1, true),
    item('runtime', '预览删除记录及运行目录', group.loadedIds, 1, true),
  ];
}
