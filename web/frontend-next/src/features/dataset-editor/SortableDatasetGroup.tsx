import { useDroppable } from '@dnd-kit/core';
import { SortableContext, useSortable, verticalListSortingStrategy } from '@dnd-kit/sortable';
import { CSS } from '@dnd-kit/utilities';
import { ArrowDown, ArrowUp, Check, ChevronDown, ChevronRight, GripVertical } from 'lucide-react';
import { useId, useMemo, type MouseEvent, type PointerEvent as ReactPointerEvent, type ReactNode } from 'react';

import {
  datasetMoveTargets,
  insertPath,
  isDatasetMoveTarget,
  isMovableDatasetPreset,
  isSortableDatasetGroup,
  isSortableDatasetPreset,
  movePath,
} from './datasetOrdering';
import type { DatasetLibraryGroup, DatasetPresetSummary } from './types';
import { DatasetCover } from './DatasetCover';
import { DatasetActionDisclosure } from './DatasetActionDisclosure';
import { DatasetGroupExport } from './DatasetGroupExport';
import type { DatasetDrop } from './datasetDrag';

import { isMultiSelectModifier } from '../../components/useLibraryMultiSelect';

export type DatasetLibraryInteraction = {
  selected: ReadonlySet<string>;
  targetPaths?: ReadonlySet<string>;
  targetGroup?: string;
  click: (path: string, event: MouseEvent<HTMLButtonElement>) => void;
  openPreset: (path: string, event: MouseEvent) => void;
  openGroup: (id: string, event: MouseEvent) => void;
};

type Props = {
  group: DatasetLibraryGroup;
  groups: DatasetLibraryGroup[];
  interaction?: DatasetLibraryInteraction;
  selectedFile: string;
  searchActive: boolean;
  detailedManagement: boolean;
  ordering: boolean;
  sortableGroupIndex: number;
  sortableGroupCount: number;
  presetDragging: boolean;
  collapsed: boolean;
  temporaryExpanded: boolean;
  collapseDisabled: boolean;
  onToggle: () => void;
  dropTarget: DatasetDrop | null;
  onSelect: (file: string) => void;
  onGroupAction: (action: 'rename' | 'delete', group: DatasetLibraryGroup) => void;
  onPlaceGroup: (groupId: string, index: number) => void;
  onPlacePreset: (file: string, groupId: string, order: string[]) => void;
};

export function groupDragId(groupId: string) {
  return `group:${groupId}`;
}

export function presetDragId(path: string) {
  return `preset:${path}`;
}

export function groupDropId(groupId: string) {
  return `group-drop:${groupId}`;
}

export function datasetPresetName(preset: DatasetPresetSummary) {
  return preset.label || preset.filename || preset.path.split('/').pop() || preset.path;
}

function presetRelativeDir(path: string) {
  const normalized = path.replace(/\\/g, '/').replace(/^\.\//, '');
  const trimmed = normalized.startsWith('configs/datasets/')
    ? normalized.slice('configs/datasets/'.length)
    : normalized;
  const slash = trimmed.lastIndexOf('/');
  return slash > 0 ? `${trimmed.slice(0, slash)}/` : '';
}

function presetMetaLabel(preset: DatasetPresetSummary) {
  const parts = [
    `${preset.summary?.dataset_count ?? 0}组`,
    `×${preset.summary?.repeat_total ?? 0}`,
  ];
  if (preset.summary?.resolution) parts.push(`${preset.summary.resolution}px`);
  return parts.join(' · ');
}

function presetTooltip(name: string, preset: DatasetPresetSummary) {
  const lines = [name, preset.path];
  const stats = [
    `${preset.summary?.dataset_count ?? 0} 组子集`,
    `总重复 ${preset.summary?.repeat_total ?? 0}`,
    preset.summary?.resolution ? `${preset.summary.resolution}px` : '',
  ].filter(Boolean);
  lines.push(stats.join(' · '));
  const dir = preset.summary?.source_dir || preset.summary?.image_dir;
  if (dir) lines.push(`目录：${dir}`);
  return lines.join('\n');
}

export function SortableDatasetGroup({
  group,
  groups,
  interaction,
  selectedFile,
  searchActive,
  detailedManagement,
  ordering,
  sortableGroupIndex,
  sortableGroupCount,
  presetDragging,
  collapsed,
  temporaryExpanded,
  collapseDisabled,
  onToggle,
  dropTarget,
  onSelect,
  onGroupAction,
  onPlaceGroup,
  onPlacePreset,
}: Props) {
  const contentId = useId();
  const { paths, sortableIds, rows } = useMemo(() => {
    const paths = group.files.map(preset => preset.path);
    return {
      paths,
      sortableIds: paths.map(presetDragId),
      rows: group.files.map((preset, index) => ({ preset, index })),
    };
  }, [group.files]);
  const targets = useMemo(() => {
    const destinations = detailedManagement ? datasetMoveTargets(groups, group.id) : [];
    return {
      byId: new Map(destinations.map(target => [target.id, target])),
      options: destinations.map(target => <option key={target.id} value={target.id}>{target.label}</option>),
    };
  }, [detailedManagement, groups, group.id]);
  // Temporary expansion must control the actual content visibility, not just
  // the data attribute used for styling and diagnostics.
  const effectiveCollapsed = collapsed && !temporaryExpanded;
  const sortable = isSortableDatasetGroup(group, searchActive);
  const groupSort = useSortable({
    id: groupDragId(group.id),
    data: { type: 'group', groupId: group.id },
    disabled: !sortable || ordering,
  });
  const drop = useDroppable({
    id: groupDropId(group.id),
    data: { type: 'group-drop', groupId: group.id },
    disabled: !isDatasetMoveTarget(group) || ordering || collapsed,
  });
  const style = {
    transform: CSS.Transform.toString(groupSort.transform),
    transition: groupSort.transition,
  };
  const sortDisabledReason = searchActive
    ? '搜索时不能调整分组顺序'
    : '该分组不能排序';

  return (
    <section
      ref={groupSort.setNodeRef}
      style={style}
      className="dataset-group"
      data-temporary-flyout={temporaryExpanded}
      data-group-id={group.id}
      data-collapsed={collapsed}
      data-temporary-expanded={temporaryExpanded}
      data-dragging={groupSort.isDragging}
    >
      <header ref={effectiveCollapsed ? drop.setNodeRef : undefined}
        data-context-target={interaction?.targetGroup === group.id || undefined}
        onContextMenu={interaction && (event => interaction.openGroup(group.id, event))}>
        <button type="button" className="dataset-group-collapse" onClick={onToggle}
          disabled={collapseDisabled} aria-expanded={!effectiveCollapsed} aria-controls={contentId}
          aria-label={`${collapsed ? '展开' : '折叠'}分组 ${group.label}`}
          title={searchActive ? '搜索时显示匹配预设' : `${collapsed ? '展开' : '折叠'}分组`}>
          {effectiveCollapsed ? <ChevronRight size={15} aria-hidden="true" /> : <ChevronDown size={15} aria-hidden="true" />}
        </button>
        <div className="dataset-group-heading">
          <h3 title={group.label}>{group.label}</h3>
          <span className="dataset-group-count">{group.files.length} 个预设</span>
        </div>
        <DatasetActionDisclosure label={`管理分组 ${group.label}`} expanded={detailedManagement} compact>
        <div className="dataset-group-actions">
          <DatasetGroupExport groupId={group.id} label={group.label} empty={group.files.length === 0} />
          {group.locked || group.group_locked ? <span className="badge">锁定</span> : null}
          <button
            ref={groupSort.setActivatorNodeRef}
            type="button"
            className="dataset-sort-button dataset-drag-handle"
            aria-label={`拖动排序分组 ${group.label}`}
            title={sortable ? '拖动或用键盘排序分组' : sortDisabledReason}
            disabled={!sortable || ordering}
            {...groupSort.attributes}
            {...groupSort.listeners}
          >
            <GripVertical size={15} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="dataset-sort-button"
            aria-label={`上移分组 ${group.label}`}
            title="上移分组"
            disabled={!sortable || sortableGroupIndex <= 0 || ordering}
            onClick={() => onPlaceGroup(group.id, sortableGroupIndex - 1)}
          >
            <ArrowUp size={15} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="dataset-sort-button"
            aria-label={`下移分组 ${group.label}`}
            title="下移分组"
            disabled={!sortable || sortableGroupIndex < 0 || sortableGroupIndex >= sortableGroupCount - 1 || ordering}
            onClick={() => onPlaceGroup(group.id, sortableGroupIndex + 1)}
          >
            <ArrowDown size={15} aria-hidden="true" />
          </button>
          {group.renamable ? (
            <button type="button" aria-label={`重命名分组 ${group.label}`} onClick={() => onGroupAction('rename', group)}>
              改名
            </button>
          ) : null}
          {group.deletable ? (
            <button type="button" className="danger-command" aria-label={`删除分组 ${group.label}`} onClick={() => onGroupAction('delete', group)}>
              删除
            </button>
          ) : null}
        </div>
        </DatasetActionDisclosure>
      </header>
      <SortableContext items={sortableIds} strategy={verticalListSortingStrategy}>
        <div id={contentId} className="dataset-preset-list" hidden={effectiveCollapsed}>
          {!effectiveCollapsed && rows.map(({ preset, index }) => (
            <SortablePresetRow
              key={preset.path}
              group={group}
              targets={targets}
              paths={paths}
              interaction={interaction}
              preset={preset}
              sortableId={sortableIds[index]}
              index={index}
              selected={preset.path === selectedFile}
              searchActive={searchActive}
              detailedManagement={detailedManagement}
              ordering={ordering}
              presetDragging={presetDragging}
              dropPosition={dropTarget?.groupId === group.id && dropTarget.file === preset.path ? dropTarget.position : undefined}
              onSelect={onSelect}
              onPlacePreset={onPlacePreset}
            />
          ))}
          {detailedManagement || presetDragging ? (
            <div
              ref={effectiveCollapsed ? undefined : drop.setNodeRef}
              className="dataset-group-dropzone"
              data-over={dropTarget?.groupId === group.id && !dropTarget.file}
              data-visible={presetDragging || group.files.length === 0}
            >
              {group.files.length === 0 ? '空分组，可将预设移到此处' : '拖到此组末尾'}
            </div>
          ) : group.files.length === 0 ? <p className="dataset-empty">暂无预设</p> : null}
        </div>
      </SortableContext>
    </section>
  );
}

type PresetRowProps = {
  interaction?: DatasetLibraryInteraction;
  group: DatasetLibraryGroup;
  targets: { byId: ReadonlyMap<string, DatasetLibraryGroup>; options: ReactNode };
  paths: string[];
  preset: DatasetPresetSummary;
  sortableId: string;
  index: number;
  selected: boolean;
  searchActive: boolean;
  detailedManagement: boolean;
  ordering: boolean;
  presetDragging: boolean;
  dropPosition?: 'before' | 'after';
  onSelect: (file: string) => void;
  onPlacePreset: (file: string, groupId: string, order: string[]) => void;
};

function SortablePresetRow({
  interaction,
  group,
  targets,
  paths,
  preset,
  sortableId,
  index,
  selected,
  searchActive,
  detailedManagement,
  ordering,
  presetDragging,
  dropPosition,
  onSelect,
  onPlacePreset,
}: PresetRowProps) {
  const sortable = isSortableDatasetPreset(group, preset, searchActive);
  const movable = isMovableDatasetPreset(group, preset);
  const sort = useSortable({
    id: sortableId,
    data: { type: 'preset', groupId: group.id, file: preset.path },
    disabled: !sortable || ordering || Boolean(interaction?.selected.size),
  });
  const name = datasetPresetName(preset);
  const subDir = presetRelativeDir(preset.path);
  const style = {
    transform: presetDragging ? undefined : CSS.Transform.toString(sort.transform),
    transition: sort.transition,
  };
  const sortDisabledReason = searchActive
    ? '搜索时不能调整预设顺序'
    : '该预设不能排序';
  const coverPointerDown = sortable && !ordering && !interaction?.selected.size && sort.listeners?.onPointerDown
    ? (event: ReactPointerEvent<HTMLSpanElement>) => {
      if (event.button === 0 && !isMultiSelectModifier(event)) sort.listeners?.onPointerDown?.(event);
    }
    : undefined;

  return (
    <div ref={sort.setNodeRef} style={style} className="dataset-preset-row" data-dragging={sort.isDragging} data-drop-position={dropPosition} data-file={preset.path}
      onContextMenu={interaction && (event => interaction.openPreset(preset.path, event))}>
      <button
        type="button"
        className="dataset-preset"
        title={presetTooltip(name, preset)}
        data-selected={selected}
        data-multi-selected={interaction?.selected.has(preset.path) || undefined}
        data-context-target={interaction?.targetPaths?.has(preset.path) || undefined}
        aria-pressed={interaction?.selected.size ? interaction.selected.has(preset.path) : selected}
        onMouseDown={event => { if (isMultiSelectModifier(event)) event.preventDefault(); }}
        onClick={event => interaction ? interaction.click(preset.path, event) : onSelect(preset.path)}
      >
        <DatasetCover file={preset.path} onPointerDown={coverPointerDown} />
        <span className="dataset-preset-body">
          <span className="dataset-preset-title">
            <strong>{name}</strong>
            {interaction?.selected.has(preset.path) && <Check className="dataset-preset-multi-badge" size={14} aria-hidden="true" />}
          </span>
          <span className="dataset-preset-meta">
            <span className="dataset-preset-summary">{presetMetaLabel(preset)}</span>
            {preset.readonly ? <span className="badge">只读</span> : null}
            {subDir ? <span className="dataset-preset-dir">{subDir}</span> : null}
          </span>
          {detailedManagement ? <span className="dataset-preset-path">{preset.path}</span> : null}
        </span>
      </button>
      {detailedManagement && movable ? (
        <div className="dataset-preset-order-controls" aria-label={`${name} 排序与分组`}>
          <button
            ref={sort.setActivatorNodeRef}
            type="button"
            className="dataset-sort-button dataset-drag-handle"
            aria-label={`拖动排序预设 ${name}`}
            title={sortable ? '拖动或用键盘排序预设' : sortDisabledReason}
            disabled={!sortable || ordering}
            {...sort.attributes}
            {...sort.listeners}
          >
            <GripVertical size={15} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="dataset-sort-button"
            aria-label={`上移预设 ${name}`}
            title="上移预设"
            disabled={!sortable || index <= 0 || ordering}
            onClick={() => onPlacePreset(preset.path, group.id, movePath(paths, preset.path, index - 1))}
          >
            <ArrowUp size={15} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="dataset-sort-button"
            aria-label={`下移预设 ${name}`}
            title="下移预设"
            disabled={!sortable || index >= paths.length - 1 || ordering}
            onClick={() => onPlacePreset(preset.path, group.id, movePath(paths, preset.path, index + 1))}
          >
            <ArrowDown size={15} aria-hidden="true" />
          </button>
          <select
            className="dataset-move-select"
            aria-label={`移动 ${name} 到分组`}
            value=""
            disabled={!targets.byId.size || ordering}
            onChange={(event) => {
              const target = targets.byId.get(event.target.value);
              if (target) {
                onPlacePreset(preset.path, target.id, insertPath(target.files.map((item) => item.path), preset.path));
              }
            }}
          >
            <option value="">移动到…</option>
            {targets.options}
          </select>
        </div>
      ) : null}
    </div>
  );
}
