import { Check } from 'lucide-react';
import { useLibraryMultiSelect } from '../../components/useLibraryMultiSelect';
import { useMemo, useState, type MouseEvent } from "react";
import { formatHistoryConfigDisplay, formatModelFamilyBadge, splitConfigPrefixByNeighbors } from "./historyDisplay";
import { HistoryDragItem } from "./HistoryDrag";
import { sortConfigGroupSummaries, type ConfigGroupSortMode, type ConfigGroupSummary } from "./historyConfigGroupStats";
import { isAggregateCollectionFilter } from "./historyCollectionHierarchy";

const sortNames = { custom: "自定义顺序", recent: "最近运行", count: "记录最多", errors: "异常优先", name: "文件名" };
const tones = { running: "有运行中任务", idle: "完成", interrupted: "有中断记录", error: "有异常记录", neutral: "暂无状态" };
const sortKey = "dragon-next.history-config-sort";
export function HistoryConfigGroups({ groups, collection, selected, onSelect, onMenu, multiSelected, onMultiSelectChange, menuOpen }: {
  groups: ConfigGroupSummary[]; collection: string; selected: string; onSelect: (key: string) => void;
  multiSelected: string[]; onMultiSelectChange: (keys: string[]) => void; menuOpen: boolean;
  onMenu: (keys: string[], event: MouseEvent) => void;
}) {
  const [search, setSearch] = useState("");
  const [showEmpty, setShowEmpty] = useState(false);
  const [sort, setSort] = useState<ConfigGroupSortMode>(() => {
    try { const stored = localStorage.getItem(sortKey); if (stored && Object.hasOwn(sortNames, stored)) return stored as ConfigGroupSortMode; } catch { /* optional preference */ }
    return "custom";
  });
  const ordered = useMemo(() => sortConfigGroupSummaries(groups, sort), [groups, sort]);
  const query = search.trim().toLowerCase();
  const matching = ordered.filter(group => {
    if (!query) return true;
    const familyLabel = formatModelFamilyBadge(group.modelFamily).toLowerCase();
    return group.label.toLowerCase().includes(query)
      || group.modelFamily.toLowerCase().includes(query)
      || familyLabel.includes(query);
  });
  const emptyCount = matching.filter(group => !group.visibleCount && group.key !== selected).length;
  const displayed = matching.filter(group => showEmpty || group.visibleCount || group.key === selected);
  const names = splitConfigPrefixByNeighbors(displayed.map(group => formatHistoryConfigDisplay(group.label).name));
  const selection = useLibraryMultiSelect({ clearShortcutId: "history.clear_selection", allFilePaths: groups.map(g => g.key), visibleFilePaths: displayed.map(g => g.key),
    selectedPaths: multiSelected, onSelectedPathsChange: onMultiSelectChange, selectedPath: selected,
    selectionMode: 'point-and-range', onSelect, menuOpen });
  const active = selection.isMultiSelectActive;
  const count = groups.reduce((sum, group) => sum + (selection.multiSelectedSet.has(group.key) ? group.visibleCount : 0), 0);
  return <div className="history-config-groups" data-multi-select-active={active || undefined} data-modifier-selecting={selection.modifierPressed || undefined}>
    <header><h3>配置分组</h3><small>{displayed.length}</small><select aria-label="配置分组排序" value={sort} onChange={e => {
      const value = e.target.value as ConfigGroupSortMode; setSort(value); try { localStorage.setItem(sortKey, value); } catch { /* session only */ }
    }}>{Object.entries(sortNames).map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select></header>
    {groups.length > 1 && <input type="search" aria-label="筛选配置分组" placeholder="筛选配置名或路径…" value={search} onChange={e => setSearch(e.target.value)} />}
    <button className="object-row" type="button" data-selected={!active && !selected} onClick={() => { selection.clearSelection(); onSelect(""); }}>全部配置<small aria-hidden="true">{groups.reduce((n,g) => n + g.visibleCount, 0)}</small></button>
    {active && <div className="history-config-multi-bar">
      <span role="status">已选 {multiSelected.length} 组 · {count} 条</span>
      <button type="button" title="全选可见分组" onClick={selection.selectAllVisible}>全选</button>
      <button type="button" title="反选可见分组" onClick={selection.invertVisible}>反选</button>
      <button type="button" aria-haspopup="menu" onClick={e => onMenu(multiSelected, e)}>操作</button>
      <button type="button" aria-label="清空多选" onClick={selection.clearSelection}>×</button>
    </div>}
    <div className="history-config-group-list" onMouseLeave={() => selection.setHoveredPath(null)}>
      {!displayed.length && <p className="muted">没有匹配的配置分组</p>}
      {displayed.map((group, i) => {
        const display = formatHistoryConfigDisplay(group.label);
        const { prefix, suffix } = names[i];
        const familyLabel = formatModelFamilyBadge(group.modelFamily);
        const count = `当前筛选 ${group.visibleCount} 条 / 已加载共 ${group.loadedCount} 条`;
        const checked = selection.multiSelectedSet.has(group.key);
        const focused = !active && selected === group.key;
        return <HistoryDragItem key={group.key} id={`config-nav:${JSON.stringify([collection, group.key])}`} rowActivator
          rowProps={{ 'data-selected': focused, 'data-multi-selected': checked, 'data-empty': !group.visibleCount,
            'data-range-preview': selection.hoveredRangeSet.has(group.key), 'data-anchor': selection.effectiveAnchor === group.key,
            onMouseEnter: () => selection.setHoveredPath(group.key), onContextMenu: e => onMenu(selection.resolveContextTargets(group.key, e), e) }}
          leading={<button type="button" role="checkbox" aria-checked={checked} aria-label={`勾选配置分组 ${display.name}`} className="history-config-check"
            title={`${tones[group.statusTone]} · 点击勾选，Shift 连选，Ctrl / ⌘ 点选`} onPointerDown={e => e.stopPropagation()} onMouseDown={selection.handleItemMouseDown}
            onClick={e => selection.toggleCheckbox(group.key, e)}>
            <i className="history-config-status-dot" data-status={group.statusTone} aria-hidden="true" />
            <i className="history-config-check-box" aria-hidden="true">{checked && <Check size={12} strokeWidth={3} />}</i>
          </button>}
          data={{ kind: "config", collection: group.collection, key: group.key, region: sort === "custom" && !isAggregateCollectionFilter(collection) ? "nav" : `move:${group.key}`, label: display.name, taskIds: group.loadedIds }}>
          <button type="button" className="object-row" data-empty={!group.visibleCount} data-selected={focused || checked} aria-label={display.name}
            aria-description={`${familyLabel ? `${familyLabel}，` : ""}${tones[group.statusTone]}，${count}`} onMouseDown={selection.handleItemMouseDown} onClick={e => selection.handleItemClick(group.key, e)}>
            <span className="history-config-info" title={display.full}>
              <span className="history-config-name">{prefix && <em>{prefix}</em>}<strong>{suffix}</strong></span>
              {familyLabel && <span className="history-config-family" data-family={group.modelFamily} aria-hidden="true" title={`基座模型：${familyLabel}`}>{familyLabel}</span>}
            </span>
            {group.errorCount > 0 && <i className="history-config-error-count" aria-hidden="true" title={`${group.errorCount} 条异常`}>{group.errorCount}</i>}
            <small aria-hidden="true" title={count}>{group.visibleCount}</small>
          </button>
        </HistoryDragItem>;
      })}
    </div>
    {emptyCount > 0 && <button type="button" className="history-config-zero-toggle" onClick={() => setShowEmpty(!showEmpty)}>{showEmpty ? "隐藏无匹配分组" : `显示 ${emptyCount} 个无匹配分组`}</button>}
  </div>;
}
