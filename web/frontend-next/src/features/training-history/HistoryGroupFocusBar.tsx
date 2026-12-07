import type { MouseEvent } from 'react';
import type { GroupHandler } from './buildConfigGroupMenuItems';
import type { ConfigGroupSummary } from './historyConfigGroupStats';
import { formatHistoryConfigDisplay } from './historyDisplay';
import type { HistoryTaskSummary } from './api';

export type GroupView = 'all' | 'training' | 'preprocess' | 'error';
export function matchesGroupView(task: HistoryTaskSummary, view: GroupView) {
  return view === 'all' || (view === 'error' ? ['error', 'failed'].includes(task.state || '') : task.job === view);
}
export function HistoryGroupFocusBar({ group, tasks, view, setView, busy, run, onMenu, groupKeys, onClearMulti }: {
  group: ConfigGroupSummary; tasks: HistoryTaskSummary[]; view: GroupView; setView: (view: GroupView) => void;
  busy: boolean; run: GroupHandler; groupKeys: string[]; onClearMulti: () => void; onMenu: (keys: string[], event: MouseEvent) => void;
}) {
  const label = formatHistoryConfigDisplay(group.label).name;
  return <section className="history-group-focus-bar" aria-label="组内查看与管理">
    {groupKeys.length > 1 && <div><strong className="history-group-focus-badge">{label}</strong><button type="button" onClick={onClearMulti}>退出多选</button></div>}
    <div role="group" aria-label="组内筛选">{(Object.entries({ all: '全部', training: '仅训练', preprocess: '仅预处理', error: '仅异常' }) as [GroupView,string][]).map(([key, text]) => {
      const count = tasks.filter(task => matchesGroupView(task, key)).length;
      return (count || view === key || key === 'all') ? <button type="button" key={key} aria-pressed={view === key} onClick={() => setView(key)}>{text} ({count})</button> : null;
    })}</div>
    <div><button type="button" disabled={busy || group.trainingIds.length < 2} title="本组已加载训练记录" onClick={() => run('timeline', group.trainingIds, label)}>合并时间线</button>
      <button type="button" disabled={busy || group.trainingIds.length < 2} title="对比最近最多四条已加载训练记录" onClick={() => run('compare', group.trainingIds.slice(0,4), label)}>对比训练</button>
      <button type="button" aria-haspopup="menu" onClick={e => onMenu(groupKeys, e)}>{groupKeys.length > 1 ? "批量管理" : "整组管理"}</button></div>
  </section>;
}
