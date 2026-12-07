import { useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { ContextMenu } from '../../components/ContextMenu';
import { CommandDialog } from '../../components/CommandDialog';
import { InlineConfirmDialog } from '../../components/InlineConfirmDialog';
import { createDatasetGroup, datasetKeys, fetchDatasetPreset, placeDatasetGroup } from './api';
import { datasetPresetPathFromName, datasetPresetStem } from './datasetForm';
import { buildDatasetContextMenuItems, type DatasetMenuState, type LibraryCommand } from './buildDatasetContextMenuItems';
import { deleteDatasetPresets, duplicateDatasetPresetFile, formatDatasetBatchFailure, moveDatasetPresetsToGroup, renameDatasetPresetFile, reorderDatasetPresetsInGroup } from './datasetLibraryOperations';
import { downloadDatasetGroup } from './DatasetGroupExport';
import { downloadTextFile } from './downloadTextFile';
import type { DatasetLibraryGroup, DatasetLibraryResponse } from './types';

export const datasetMenuMutationKey = [...datasetKeys.all, 'library-command'];
type Props = {
  menu: DatasetMenuState | null; groups: DatasetLibraryGroup[]; selectedFile: string;
  disabled: boolean; searchActive: boolean; onClose: () => void; clearSelection: () => void;
  onGroupAction: (action: 'rename' | 'delete', group: DatasetLibraryGroup) => void;
  selectFile: (path: string) => void; notify: (message: string) => void;
};

export function DatasetLibraryContextMenu({ menu, groups, selectedFile, disabled, searchActive,
  onClose, clearSelection, onGroupAction, selectFile, notify }: Props) {
  const qc = useQueryClient();
  const [dialog, setDialog] = useState<LibraryCommand | null>(null);
  const [name, setName] = useState('');
  const input = useRef<HTMLInputElement>(null);
  const action = useMutation({
    mutationKey: datasetMenuMutationKey, retry: false,
    mutationFn: async (command: LibraryCommand) => {
      const result = { message: '', removed: [] as string[], next: undefined as string | undefined };
      switch (command.type) {
        case 'rename': case 'copy': {
          const rename = command.type === 'rename';
          const saved = await (rename ? renameDatasetPresetFile : duplicateDatasetPresetFile)(command.path, name.trim());
          if (rename) result.removed.push(command.path);
          if (!rename || selectedFile === command.path) result.next = saved.file;
          result.message = saved.message;
          break;
        }
        case 'export': {
          const preset = await fetchDatasetPreset(command.path);
          downloadTextFile(command.path.split('/').pop()!, preset.content || '');
          break;
        }
        case 'export-group': await downloadDatasetGroup(command.group.id); break;
        case 'reorder-group': await placeDatasetGroup(command.group.id, command.index); break;
        case 'create': case 'move': {
          const group = command.type === 'create' ? (await createDatasetGroup(name.trim())).group : command.group;
          result.message = command.paths.length
            ? formatDatasetBatchFailure('移动', await moveDatasetPresetsToGroup(command.paths, group)) : '已创建分组';
          break;
        }
        case 'reorder': result.message = formatDatasetBatchFailure('调整', await reorderDatasetPresetsInGroup(command.paths, command.group, command.direction)); break;
        case 'delete': {
          const deleted = await deleteDatasetPresets(command.paths);
          result.message = formatDatasetBatchFailure('删除', deleted);
          result.removed = deleted.succeeded;
          break;
        }
      }
      return result;
    },
    onSuccess: async (result, command) => {
      if (command.type !== 'export' && command.type !== 'export-group') {
        await qc.invalidateQueries({ queryKey: datasetKeys.library() });
        if (result.next !== undefined) selectFile(result.next);
        else if (result.removed.includes(selectedFile)) {
          const library = qc.getQueryData<DatasetLibraryResponse>(datasetKeys.library());
          selectFile(library?.presets.find(file => !result.removed.includes(file.path))?.path || '');
        }
        for (const path of result.removed) qc.removeQueries({ queryKey: datasetKeys.preset(path), exact: true });
        if (command.type !== 'reorder') clearSelection();
      }
      notify(result.message);
      setDialog(null);
    },
    onError: async error => {
      notify(error.message);
      setDialog(null);
      await qc.invalidateQueries({ queryKey: datasetKeys.library() });
    },
  });
  const busy = disabled || action.isPending;
  function run(command: LibraryCommand) {
    if (busy) return;
    if (command.type === 'rename-group' || command.type === 'delete-group') {
      onGroupAction(command.type === 'rename-group' ? 'rename' : 'delete', command.group);
    } else if (['rename', 'copy', 'delete', 'create'].includes(command.type)) {
      setName('path' in command ? datasetPresetStem(command.path) + (command.type === 'copy' ? '_copy' : '') : '');
      setDialog(command);
    } else action.mutate(command);
  }
  const items = menu ? buildDatasetContextMenuItems(menu.target, groups, busy, searchActive, run, clearSelection) : [];
  const invalidName = !name.trim() || (dialog?.type !== 'create' && (/[\\/]/.test(name) || groups.some(g => g.files.some(f => f.path === datasetPresetPathFromName(name)))));
  return <>
    <ContextMenu open={Boolean(menu && items.length)} items={items} x={menu?.x ?? 0} y={menu?.y ?? 0} ariaLabel="预设库快捷菜单" onClose={onClose} />
    {dialog && createPortal(dialog.type === 'delete'
      ? <InlineConfirmDialog title="删除数据集预设" message={`确认删除以下 ${dialog.paths.length} 个预设？\n${dialog.paths.join('\n')}`} danger confirmLabel="确认删除"
          busy={action.isPending} confirmDisabled={busy} onCancel={() => setDialog(null)} onConfirm={() => action.mutate(dialog)} />
      : <CommandDialog title={dialog.type === 'rename' ? '重命名预设' : dialog.type === 'copy' ? '复制预设' : '新建分组'}
          initialFocusRef={input} busy={action.isPending} onClose={() => setDialog(null)}>
          <form onSubmit={event => { event.preventDefault(); if (!invalidName && !busy) action.mutate(dialog); }}>
            <label>{dialog.type === 'create' ? '分组名称' : '预设名称'}<input ref={input} value={name} required disabled={busy} onChange={e => setName(e.target.value)} /></label>
            <footer className="toolbar"><button type="button" disabled={action.isPending} onClick={() => setDialog(null)}>取消</button><button type="submit" disabled={invalidName || busy}>确认</button></footer>
          </form>
        </CommandDialog>, document.body)}
  </>;
}
