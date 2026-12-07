import { ArrowDown, ArrowUp, Copy, Download, FolderInput, FolderPlus, Pencil, Trash2, X } from 'lucide-react';
import type { ContextMenuActionEntry, ContextMenuEntry } from '../../components/ContextMenu';
import { isDatasetMoveTarget, isMovableDatasetPreset, isSortableDatasetGroup } from './datasetOrdering';
import { datasetPresetName } from './SortableDatasetGroup';
import type { DatasetLibraryGroup } from './types';

type DatasetLibraryMenuTarget = { kind: 'preset'; paths: string[] } | { kind: 'group'; groupId: string };
export type DatasetMenuState = { x: number; y: number; target: DatasetLibraryMenuTarget };
export type LibraryCommand =
  | { type: 'rename' | 'copy' | 'export'; path: string }
  | { type: 'create'; paths: string[] }
  | { type: 'delete'; paths: string[] }
  | { type: 'move'; paths: string[]; group: DatasetLibraryGroup }
  | { type: 'reorder'; paths: string[]; group: DatasetLibraryGroup; direction: 'up' | 'down' }
  | { type: 'export-group' | 'rename-group' | 'delete-group'; group: DatasetLibraryGroup }
  | { type: 'reorder-group'; group: DatasetLibraryGroup; index: number };

export function buildDatasetContextMenuItems(target: DatasetLibraryMenuTarget, groups: DatasetLibraryGroup[],
  busy: boolean, search: boolean, run: (action: LibraryCommand) => void, clear: () => void): ContextMenuEntry[] {
  const item = (label: string, icon: ContextMenuActionEntry['icon'], command: LibraryCommand, disabled = false): ContextMenuActionEntry => ({
    type: 'item', id: command.type + label, label, icon, disabled: busy || disabled,
    danger: command.type === 'delete' || command.type === 'delete-group', onSelect: () => run(command),
  });
  const header = (label: string): ContextMenuEntry => ({ type: 'header', id: 'title', label });
  if (target.kind === 'group') {
    const group = groups.find(group => group.id === target.groupId);
    if (!group) return [];
    const sortable = groups.filter(group => isSortableDatasetGroup(group, search));
    const index = sortable.indexOf(group);
    const entries: ContextMenuEntry[] = [header(`${group.label}（${group.files.length} 个预设）`),
      item('导出分组 (.zip)', <Download />, { type: 'export-group', group }, !group.files.length),
      item('上移分组', <ArrowUp />, { type: 'reorder-group', group, index: index - 1 }, index <= 0),
      item('下移分组', <ArrowDown />, { type: 'reorder-group', group, index: index + 1 }, index < 0 || index >= sortable.length - 1),
      item('新建分组…', <FolderPlus />, { type: 'create', paths: [] })];
    if (group.renamable) entries.push(item('重命名分组…', <Pencil />, { type: 'rename-group', group }));
    if (group.deletable) entries.push(item('删除分组…', <Trash2 />, { type: 'delete-group', group }));
    return entries;
  }
  const rows = groups.flatMap(group => group.files.filter(file => target.paths.includes(file.path)).map(file => ({ group, file })));
  if (!rows.length) return [];
  const writable = rows.filter(({group, file}) => !file.readonly && !file.locked && !group.locked && !group.group_locked && !group.user_group_locked && !group.system_locked);
  const movable = writable.filter(({ group, file }) => isMovableDatasetPreset(group, file));
  const paths = movable.map(row => row.file.path);
  const single = rows.length === 1;
  const readonly = rows.length - writable.length;
  const entries: ContextMenuEntry[] = [header((single ? datasetPresetName(rows[0].file) : `已选择 ${rows.length} 个预设`) + (readonly ? `（${readonly} 个只读）` : ''))];
  if (single) {
    const path = rows[0].file.path;
    if (writable.length) entries.push(item('重命名…', <Pencil />, { type: 'rename', path }));
    entries.push(item('复制预设…', <Copy />, { type: 'copy', path }), item('导出 TOML', <Download />, { type: 'export', path }));
  }
  if (paths.length) {
    const source = movable[0].group;
    const shared = movable.every(row => row.group.id === source.id);
    const destinations: ContextMenuEntry[] = groups.filter(isDatasetMoveTarget).map(group => ({
      ...item(group.label, undefined, { type: 'move', paths, group }, shared && source.id === group.id),
      id: group.id, checked: shared && source.id === group.id,
    }));
    destinations.push(item('新建分组…', <FolderPlus />, { type: 'create', paths }));
    entries.push({ type: 'submenu', id: 'move', label: single ? '移动到分组' : `移动到分组（${paths.length} 项）`, icon: <FolderInput />, disabled: busy, items: destinations });
    for (const direction of ['up', 'down'] as const) {
      const up = direction === 'up';
      const edge = up ? source.files[0] : source.files.at(-1);
      entries.push(item((single ? '' : '所选') + (up ? '上移' : '下移') + (single ? '预设' : ''), up ? <ArrowUp /> : <ArrowDown />,
        { type: 'reorder', paths, group: source, direction }, search || !shared || paths.includes(edge!.path)));
    }
  }
  if (!single) entries.push({ type: 'item', id: 'clear', label: '取消多选', icon: <X />, onSelect: clear });
  if (writable.length) entries.push({ type: 'separator', id: 'delete-separator' },
    item(single ? '删除预设…' : `删除所选预设（${writable.length} 项）…`, <Trash2 />, { type: 'delete', paths: writable.map(row => row.file.path) }));
  return entries;
}
