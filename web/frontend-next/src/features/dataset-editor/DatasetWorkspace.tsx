import { zodResolver } from '@hookform/resolvers/zod';
import { SettingSwitch } from '../../components/SettingSwitch';
import { useIsMutating, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { useForm } from 'react-hook-form';
import { useLocation, useNavigate, useSearchParams } from 'react-router-dom';

import { z } from 'zod';
import { FolderPlus, RefreshCw, Search, Upload, X } from 'lucide-react';

import { useTrainingContext } from '../../app/useTrainingContext';
import { ApiError } from '../../api/client';

import {
  createDatasetGroup,
  datasetKeys,
  datasetLibraryQuery,
  deleteDatasetGroup,
  fetchDatasetPreset,
  importDatasetPreset,
  renameDatasetGroup,
} from './api';
import { fetchMergedTrainingConfig } from '../../api/trainingContext';
import { SplitPaneResizer, useSplitPaneWidth } from '../../components/SplitPaneResizer';
import { DatasetLibraryContextMenu, datasetMenuMutationKey } from './DatasetLibraryContextMenu';
import type { DatasetMenuState } from './buildDatasetContextMenuItems';
import type { DatasetLibraryInteraction } from './SortableDatasetGroup';
import { useLibraryMultiSelect } from '../../components/useLibraryMultiSelect';
import { DatasetGroupDialog } from './DatasetGroupDialog';
import { DatasetDiscardDialog } from './DatasetDiscardDialog';
import { DatasetGroupList, datasetPresetName } from './DatasetGroupList';
import { DatasetImportDialog } from './DatasetImportDialog';
import { DatasetPresetEditor } from './DatasetPresetEditor';
import { DatasetTopBar } from './DatasetTopBar';
import { datasetPresetStem } from './datasetForm';
import { downloadTextFile } from './downloadTextFile';
import type { DatasetLibraryGroup, DatasetPresetSummary } from './types';
import { useDatasetPresetEditor } from './useDatasetPresetEditor';
import { useDatasetLibraryOrdering } from './useDatasetLibraryOrdering';
import './DatasetWorkspace.css';
import './DatasetWorkspaceLayout.css';
import './DatasetForge.css';

const groupSchema = z.object({
  label: z.string().trim().min(1, '请输入分组名称').max(80, '分组名称不能超过 80 个字符'),
});

type GroupFormValues = z.infer<typeof groupSchema>;

type GroupDialogState = {
  action: 'rename' | 'delete';
  group: DatasetLibraryGroup;
};

type ImportDraft = {
  sourceName: string;
  name: string;
  content: string;
};

type DatasetWorkspaceReturn = {
  dataset: string;
  search: string;
  libraryScrollTop: number;
  detailScrollTop: number;
};

export const DATASET_DETAILED_MANAGEMENT_KEY = 'dragon-next:dataset-presets:detailed-management:v1';

function readDetailedManagement() {
  try { return localStorage.getItem(DATASET_DETAILED_MANAGEMENT_KEY) === 'true'; }
  catch { return false; }
}

function presetSearchText(preset: DatasetPresetSummary) {
  return `${datasetPresetName(preset)} ${preset.path}`.toLocaleLowerCase();
}

function filterGroups(groups: DatasetLibraryGroup[], search: string) {
  const term = search.trim().toLocaleLowerCase();
  if (!term) return groups;

  return groups
    .map((group) => ({
      ...group,
      files: group.label.toLocaleLowerCase().includes(term)
        ? group.files
        : group.files.filter((preset) => presetSearchText(preset).includes(term)),
    }))
    .filter((group) => group.files.length > 0 || group.label.toLocaleLowerCase().includes(term));
}

export const DATASET_LIBRARY_SIDE_SIZE_KEY = 'dragon-next.dataset-library-side-percent';

export function DatasetWorkspace() {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const location = useLocation();
  const [searchParams] = useSearchParams();
  const workspaceRef = useRef<HTMLDivElement>(null);
  const width = useSplitPaneWidth(workspaceRef, {
    storageKey: DATASET_LIBRARY_SIDE_SIZE_KEY, cssVar: '--dataset-library-side-size', min: 14, max: 48,
  });
  const [menu, setMenu] = useState<DatasetMenuState | null>(null);
  const menuBusy = useIsMutating({ mutationKey: datasetMenuMutationKey }) > 0;
  const libraryScrollRef = useRef<HTMLElement>(null);
  const detailScrollRef = useRef<HTMLElement>(null);
  const restoredReturn = useMemo(
    () => getWorkspaceReturn(location.state, new URLSearchParams(location.search).get('dataset') || ''),
    [location.state, location.search],
  );
  const returnRestored = useRef(false);
  const [loadMergedTrainingConfig, setLoadMergedTrainingConfig] = useState(false);
  const context = useTrainingContext({ loadMergedConfig: loadMergedTrainingConfig, retryMergedConfig: false });
  const trainingContext = {
    ...context,
    ensureMergedConfig: () => {
      setLoadMergedTrainingConfig(true);
      if (loadMergedTrainingConfig) void context.refetchMergedConfig();
    },
    selectConfigFile: (path: string) => {
      setLoadMergedTrainingConfig(true);
      context.selectConfigFile(path);
    },
    selectPreset: (preset: string) => {
      setLoadMergedTrainingConfig(true);
      context.selectPreset(preset);
    },
  };
  const library = useQuery(datasetLibraryQuery);
  const [libraryExpanded, setLibraryExpanded] = useState(() => {
    try {
      const saved = localStorage.getItem('dragon-next.dataset-library-expanded');
      return saved === null ? true : saved !== 'false';
    } catch {
      return true;
    }
  });
  const toggleLibrary = () => {
    const next = !libraryExpanded;
    setLibraryExpanded(next);
    try {
      localStorage.setItem('dragon-next.dataset-library-expanded', String(next));
    } catch { /* Keep toggle usable without storage. */ }
  };
  const [search, setSearch] = useState(() => restoredReturn?.search || '');
  const [detailedManagement, setDetailedManagement] = useState(readDetailedManagement);
  const [notice, setNotice] = useState('');
  const [creatingGroup, setCreatingGroup] = useState(false);
  const [groupDialog, setGroupDialog] = useState<GroupDialogState | null>(null);
  const [importDraft, setImportDraft] = useState<ImportDraft | null>(null);
  const importInputRef = useRef<HTMLInputElement>(null);
  const editor = useDatasetPresetEditor(library.data?.presets ?? [], searchParams.get('dataset') || '');
  const ordering = useDatasetLibraryOrdering(setNotice);
  const visibleGroups = useMemo(
    () => filterGroups(library.data?.groups ?? [], search),
    [library.data?.groups, search],
  );
  const paths = useMemo(() => library.data?.groups.flatMap(g => g.files.map(f => f.path)) ?? [], [library.data]);
  const visiblePaths = useMemo(() => visibleGroups.flatMap(g => g.files.map(f => f.path)), [visibleGroups]);
  const selection = useLibraryMultiSelect({ allFilePaths: paths, visibleFilePaths: visiblePaths,
    selectedPath: editor.selectedFile, menuOpen: Boolean(menu), onSelect: editor.selectFile });
  const interaction: DatasetLibraryInteraction = {
    selected: selection.multiSelectedSet, click: selection.handleItemClick,
    targetPaths: menu?.target.kind === 'preset' ? new Set(menu.target.paths) : undefined,
    targetGroup: menu?.target.kind === 'group' ? menu.target.groupId : undefined,
    openPreset(path, event) {
      event.preventDefault(); event.stopPropagation();
      setMenu({ x: event.clientX, y: event.clientY, target: { kind: 'preset', paths: selection.resolveContextTargets(path, event.shiftKey) } });
    },
    openGroup(groupId, event) {
      event.preventDefault(); event.stopPropagation();
      setMenu({ x: event.clientX, y: event.clientY, target: { kind: 'group', groupId } });
    },
  };
  const groupForm = useForm<GroupFormValues>({
    resolver: zodResolver(groupSchema),
    defaultValues: { label: '' },
  });
  const createGroup = useMutation({
    mutationFn: ({ label }: GroupFormValues) => createDatasetGroup(label),
    onSuccess: async (result) => {
      groupForm.reset();
      setCreatingGroup(false);
      setNotice(result.message || '分组已创建');
      await queryClient.invalidateQueries({ queryKey: datasetKeys.library() });
    },
  });
  const renameGroup = useMutation({
    mutationFn: ({ groupId, label }: { groupId: string; label: string }) => (
      renameDatasetGroup(groupId, label)
    ),
    onSuccess: async (result) => {
      setGroupDialog(null);
      setNotice(result.message || '分组已重命名');
      await queryClient.invalidateQueries({ queryKey: datasetKeys.library() });
    },
  });
  const deleteGroup = useMutation({
    mutationFn: (groupId: string) => deleteDatasetGroup(groupId),
    onSuccess: async (result) => {
      setGroupDialog(null);
      setNotice(result.message || '分组已删除，TOML 预设已保留');
      await queryClient.invalidateQueries({ queryKey: datasetKeys.library() });
    },
  });
  const importPreset = useMutation({
    mutationFn: ({ name, content }: ImportDraft) => importDatasetPreset(name, content, false),
    onSuccess: async (result) => {
      setImportDraft(null);
      setNotice(result.message || '数据集预设已导入');
      await queryClient.invalidateQueries({ queryKey: datasetKeys.library() });
      editor.selectFile(result.file, true);
    },
  });
  const exportPreset = useMutation({
    mutationFn: (file: string) => fetchDatasetPreset(file),
    onSuccess: (result) => {
      const filename = result.file.split('/').pop() || 'dataset.toml';
      downloadTextFile(filename, result.content || '');
      editor.notify(`已导出 ${filename}`);
    },
  });

  useLayoutEffect(() => {
    if (!restoredReturn || returnRestored.current || !library.data || editor.hydratedFile !== editor.selectedFile) return;
    const frame = requestAnimationFrame(() => {
      if (libraryScrollRef.current) libraryScrollRef.current.scrollTop = restoredReturn.libraryScrollTop;
      if (detailScrollRef.current) detailScrollRef.current.scrollTop = restoredReturn.detailScrollTop;
      returnRestored.current = true;
      const nextState = { ...asRecord(location.state) };
      delete nextState.datasetWorkspaceReturn;
      void navigate(`${location.pathname}${location.search}`, { replace: true, state: nextState });
    });
    return () => cancelAnimationFrame(frame);
  }, [editor.hydratedFile, editor.selectedFile, library.data, location.pathname, location.search, location.state, navigate, restoredReturn]);

  async function openWorkbench(index: number) {
    if (!editor.selectedFile || editor.hasUnsavedChanges) return;
    const returnParams = new URLSearchParams(location.search);
    returnParams.set('dataset', editor.selectedFile);
    const returnTo = `${location.pathname}?${returnParams}`;
    const snapshot: DatasetWorkspaceReturn = {
      dataset: editor.selectedFile,
      search,
      libraryScrollTop: libraryScrollRef.current?.scrollTop || 0,
      detailScrollTop: detailScrollRef.current?.scrollTop || 0,
    };
    const nextState = { ...asRecord(location.state), datasetWorkspaceReturn: snapshot };
    let merged = trainingContext.mergedConfig;
    if (!merged && trainingContext.selectedFile) {
      try {
        merged = await fetchMergedTrainingConfig(
          trainingContext.selectedFile,
          trainingContext.selectedPreset,
        );
      } catch {
        merged = undefined;
      }
    }
    // Configs that omit model_family run as anima (the backend/UI default).
    // An unavailable merged config stays empty so the mask page fails closed.
    const modelFamily = merged ? String(merged.model_family || 'anima').trim() : '';
    const query = new URLSearchParams({ dataset: editor.selectedFile, subset: String(index) });
    if (modelFamily) query.set('model_family', modelFamily);
    await navigate(returnTo, { replace: true, state: nextState });
    await navigate(`/datasets/workspace/preview?${query}`, { state: { returnTo } });
  }

  const submitGroup = groupForm.handleSubmit((values) => {
    setNotice('');
    createGroup.mutate(values);
  });

  async function chooseImportFile() {
    if (!(await editor.confirmDiscard('导入预设'))) return;
    importPreset.reset();
    importInputRef.current?.click();
  }

  function openGroupDialog(action: 'rename' | 'delete', group: DatasetLibraryGroup) {
    renameGroup.reset();
    deleteGroup.reset();
    setGroupDialog({ action, group });
  }

  function closeGroupDialog() {
    renameGroup.reset();
    deleteGroup.reset();
    setGroupDialog(null);
  }

  async function loadImportFile(file: File | undefined) {
    if (!file) return;
    const content = await file.text();
    setImportDraft({ sourceName: file.name, name: datasetPresetStem(file.name), content });
  }

  return (
    <div className="app-shell">

      <main className="dataset-page">
        <DatasetTopBar
          presetCount={library.data?.presets.length ?? 0}
          groupCount={library.data?.groups.length ?? 0}
          subsetCount={
            library.data?.presets.reduce(
              (total, preset) => total + (preset.summary?.dataset_count ?? 0),
              0,
            ) ?? 0
          }
          libraryExpanded={libraryExpanded}
          onToggleLibrary={toggleLibrary}
          context={trainingContext}
        />

        {library.isError ? (
          <section className="error-panel" role="alert">
            <h2>无法读取数据集预设</h2>
            <p>{library.error.message}</p>
            <button type="button" onClick={() => library.refetch()}>重试</button>
          </section>
        ) : (
          <div ref={workspaceRef} style={width.workspaceStyle} inert={menuBusy} className="dataset-workspace" data-library-collapsed={!libraryExpanded || undefined} aria-busy={library.isPending}>
            <aside ref={libraryScrollRef} hidden={!libraryExpanded} data-guide="dataset-library" data-shift-selecting={selection.shiftPressed || undefined} className="dataset-library" aria-label="数据集预设库">
              <div className="dataset-library-head">
                <div className="dataset-library-title-bar">
                  <h2>预设库</h2>
                  <div className="dataset-library-head-buttons">
                    <button
                      type="button"
                      className="dataset-head-btn"
                      aria-label="新建分组"
                      aria-expanded={creatingGroup}
                      aria-controls="dataset-new-group-form"
                      title="新建分组"
                      onClick={() => {
                        setCreatingGroup((open) => !open);
                        createGroup.reset();
                      }}
                    >
                      <FolderPlus size={13} aria-hidden="true" />
                      <span>新建分组</span>
                    </button>
                    <button type="button" className="dataset-head-btn" aria-label="导入" title="从 TOML 导入预设" onClick={chooseImportFile}>
                      <Upload size={13} aria-hidden="true" />
                      <span>导入</span>
                    </button>
                    <button
                      type="button"
                      className="dataset-head-icon-btn"
                      aria-label={library.isFetching ? '刷新中' : '刷新'}
                      title="刷新预设库"
                      onClick={() => {
                        void library.refetch();
                        void queryClient.invalidateQueries({ queryKey: [...datasetKeys.all, 'cover'] });
                      }}
                      disabled={library.isFetching}
                    >
                      <RefreshCw size={13} aria-hidden="true" />
                    </button>
                    <input
                      ref={importInputRef}
                      className="dataset-hidden-input"
                      type="file"
                      accept=".toml,.txt,text/plain"
                      aria-label="选择要导入的预设"
                      onChange={(event) => {
                        const file = event.target.files?.[0];
                        event.target.value = '';
                        void loadImportFile(file);
                      }}
                    />
                  </div>
                </div>

                <div className="dataset-library-filter-bar">
                  <div className="dataset-search-box">
                    <Search size={13} aria-hidden="true" />
                    <input
                      type="search"
                      aria-label="搜索预设"
                      value={search}
                      onChange={(event) => { selection.clearSelection(); setSearch(event.target.value); }}
                      placeholder="搜索名称或路径…"
                    />
                    {search && (
                      <button
                        type="button"
                        className="dataset-search-clear"
                        aria-label="清空预设搜索"
                        onClick={() => { selection.clearSelection(); setSearch(''); }}
                      >
                        <X size={13} aria-hidden="true" />
                      </button>
                    )}
                  </div>
                  <label className="dataset-management-toggle">
                    <SettingSwitch
                      aria-label="详细管理"
                      checked={detailedManagement}
                      onCheckedChange={(enabled) => {
                        setDetailedManagement(enabled);
                        try { localStorage.setItem(DATASET_DETAILED_MANAGEMENT_KEY, String(enabled)); }
                        catch { /* Keep the setting for this session. */ }
                      }}
                    />
                    <span>详细管理</span>
                  </label>
                </div>
              </div>

              <form id="dataset-new-group-form" className="dataset-group-form" hidden={!creatingGroup} onSubmit={submitGroup}>
                <label>
                  <span>新分组</span>
                  <input {...groupForm.register('label')} aria-label="新分组" autoFocus={creatingGroup} placeholder="例如：角色训练" />
                </label>
                <button type="submit" disabled={createGroup.isPending}>创建</button>
                {groupForm.formState.errors.label ? (
                  <p role="alert">{groupForm.formState.errors.label.message}</p>
                ) : null}
                {createGroup.isError ? <p role="alert">{createGroup.error.message}</p> : null}
              </form>

              {notice ? <p className="dataset-notice" role="status">{notice}</p> : null}

              {selection.isMultiSelectActive && <div className="dataset-library-selection-bar">
                <span role="status">已选 {selection.multiSelectedPaths.length} 项</span>
                <button type="button" onClick={event => {
                  const rect = event.currentTarget.getBoundingClientRect();
                  setMenu({ x: rect.left, y: rect.bottom, target: { kind: 'preset', paths: selection.multiSelectedPaths } });
                }}>管理</button>
                <button type="button" onClick={selection.selectAllVisible}>全选</button>
                <button type="button" onClick={selection.clearSelection}>清空</button>
              </div>}
              <DatasetGroupList
                interaction={interaction}
                groups={visibleGroups}
                pending={library.isPending}
                selectedFile={editor.selectedFile}
                searchActive={Boolean(search.trim())}
                detailedManagement={detailedManagement}
                ordering={ordering.isPending}
                orderingError={ordering.error?.message}
                onSelect={editor.selectFile}
                onGroupAction={openGroupDialog}
                onPlaceGroup={(groupId, index) => ordering.mutate({ type: 'group', groupId, index })}
                onPlacePreset={(file, groupId, order) => ordering.mutate({
                  type: 'preset',
                  file,
                  groupId,
                  order,
                })}
              />
            </aside>

            {libraryExpanded && <SplitPaneResizer controls={width} paneSelector=".dataset-library" className="dataset-library-resizer" ariaLabel="调整预设库宽度" />}
            <section ref={detailScrollRef} className="dataset-detail" aria-live="polite">
              <DatasetPresetEditor
                editor={editor}
                exporting={exportPreset.isPending}
                exportError={exportPreset.error?.message}
                trainingContext={trainingContext}
                onExport={(file) => exportPreset.mutate(file)}
                onOpenWorkbench={(index) => void openWorkbench(index)}
                onEnsureMergedConfig={trainingContext.ensureMergedConfig}
              />
            </section>
          </div>
        )}
      </main>

      <DatasetLibraryContextMenu menu={menu} groups={library.data?.groups ?? []} selectedFile={editor.selectedFile}
        disabled={editor.command.isPending || editor.hasUnsavedChanges || ordering.isPending || library.isPending}
        searchActive={Boolean(search.trim())} onClose={() => setMenu(null)} clearSelection={selection.clearSelection}
        onGroupAction={openGroupDialog} selectFile={path => void editor.selectFile(path, true)} notify={setNotice} />
      {editor.discardDialog && <DatasetDiscardDialog {...editor.discardDialog} />}
      {groupDialog ? (
        <DatasetGroupDialog
          action={groupDialog.action}
          group={groupDialog.group}
          busy={renameGroup.isPending || deleteGroup.isPending}
          error={renameGroup.error?.message || deleteGroup.error?.message}
          onCancel={closeGroupDialog}
          onRename={(label) => renameGroup.mutate({ groupId: groupDialog.group.id, label })}
          onDelete={() => deleteGroup.mutate(groupDialog.group.id)}
        />
      ) : null}

      {importDraft ? (
        <DatasetImportDialog
          sourceName={importDraft.sourceName}
          initialName={importDraft.name}
          busy={importPreset.isPending}
          error={importPreset.error?.message}
          resultUnknown={importPreset.error instanceof ApiError && importPreset.error.status === 0}
          onCancel={() => {
            importPreset.reset();
            setImportDraft(null);
          }}
          onReconcile={() => {
            importPreset.reset();
            setImportDraft(null);
            void library.refetch();
          }}
          onConfirm={(name) => importPreset.mutate({ ...importDraft, name })}
        />
      ) : null}
    </div>
  );
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' ? value as Record<string, unknown> : {};
}

function getWorkspaceReturn(state: unknown, dataset: string): DatasetWorkspaceReturn | null {
  const value = asRecord(state).datasetWorkspaceReturn;
  if (!value || typeof value !== 'object') return null;
  const snapshot = value as Partial<DatasetWorkspaceReturn>;
  if (snapshot.dataset !== dataset || typeof snapshot.search !== 'string') return null;
  return {
    dataset,
    search: snapshot.search,
    libraryScrollTop: Number.isFinite(snapshot.libraryScrollTop) ? Number(snapshot.libraryScrollTop) : 0,
    detailScrollTop: Number.isFinite(snapshot.detailScrollTop) ? Number(snapshot.detailScrollTop) : 0,
  };
}
