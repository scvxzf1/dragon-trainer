import { zodResolver } from '@hookform/resolvers/zod';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { useForm } from 'react-hook-form';
import { ApiError } from '../../api/client';

import {
  datasetKeys,
  datasetPresetQuery,
  deleteDatasetPreset,
  saveDatasetPreset,
  saveDatasetPresetAs,
} from './api';
import {
  datasetFormFromPreset,
  datasetFormSchema,
  datasetPresetPathFromName,
  datasetPresetStem,
  datasetWritePayload,
  emptyDatasetForm,
  type DatasetFormValues,
} from './datasetForm';
import type {
  DatasetPresetMutationResponse,
  DatasetPresetResponse,
  DatasetPresetSummary,
} from './types';
import { useDatasetDiscardGuard } from './useDatasetDiscardGuard';

type Command =
  | { type: 'save'; file: string; overwrite: boolean; values: DatasetFormValues; revision?: string }
  | { type: 'save-as'; name: string; values: DatasetFormValues }
  | { type: 'copy'; name: string; values: DatasetFormValues }
  | { type: 'rename'; name: string; oldFile: string; values: DatasetFormValues }
  | { type: 'delete'; file: string };

type CommandResult = {
  type: Command['type'];
  message: string;
  file?: string;
  deletedFile?: string;
  preset?: DatasetPresetMutationResponse;
};

class RenamePartialError extends Error {
  constructor(
    readonly preset: DatasetPresetMutationResponse,
    readonly oldFile: string,
    cause: unknown,
  ) {
    super(`新预设已保存，但旧预设删除失败：${errorMessage(cause)}`);
    this.name = 'RenamePartialError';
  }
}

export function useDatasetPresetEditor(presets: DatasetPresetSummary[], initialFile = '') {
  const queryClient = useQueryClient();
  const [selectedFile, setSelectedFile] = useState('');
  const [draftFile, setDraftFile] = useState('');
  const [baseline, setBaseline] = useState<DatasetPresetResponse | null>(null);
  const [reloading, setReloading] = useState(false);
  const [notice, setNotice] = useState('');
  const form = useForm<DatasetFormValues>({
    resolver: zodResolver(datasetFormSchema),
    defaultValues: emptyDatasetForm(),
    mode: 'onBlur',
  });
  const selectedPreset = useQuery({
    ...datasetPresetQuery(selectedFile),
    enabled: Boolean(selectedFile),
  });
  const dirty = form.formState.isDirty;
  const hasUnsavedChanges = Boolean(draftFile) || dirty;
  const currentFile = draftFile || selectedFile;
  const emptyLibrary = !presets.length && queryClient.getQueryState(datasetKeys.library())?.status !== 'pending';
  const hydratedFile = draftFile || baseline?.file || '';
  const remote = selectedPreset.data;
  const remoteChanged = Boolean(dirty && baseline && remote && baseline.file === remote.file
    && (baseline.revision !== remote.revision || (!baseline.revision && baseline.content !== remote.content)));
  const readonly = Boolean(selectedPreset.data?.readonly) && !draftFile;
  const presetPaths = useMemo(() => new Set(presets.map((preset) => preset.path)), [presets]);

  const { reset } = form;
  const hydrate = useCallback((preset: DatasetPresetResponse | null) => {
    setBaseline(preset);
    reset(preset ? datasetFormFromPreset(preset) : emptyDatasetForm());
  }, [reset]);

  useEffect(() => {
    if (!remote || remote.file !== selectedFile || draftFile || dirty || reloading || baseline === remote) return;
    hydrate(remote);
  }, [baseline, dirty, draftFile, hydrate, reloading, remote, selectedFile]);

  async function acceptSavedPreset(result: DatasetPresetMutationResponse) {
    const key = datasetKeys.preset(result.file);
    await queryClient.cancelQueries({ queryKey: key });
    const preset = mutationResponseToPreset(result);
    const cached = queryClient.setQueryData<DatasetPresetResponse>(key, preset);
    setDraftFile('');
    setSelectedFile(result.file);
    hydrate(cached ?? preset);
  }

  const command = useMutation({
    mutationFn: executeCommand,
    onSuccess: async (result) => {
      if (result.type === 'delete') {
        if (result.deletedFile) {
          queryClient.removeQueries({ queryKey: datasetKeys.preset(result.deletedFile) });
        }
        setDraftFile('');
        setSelectedFile('');
        hydrate(null);
      } else if (result.preset && result.file) {
        await acceptSavedPreset(result.preset);
        if (result.deletedFile) {
          queryClient.removeQueries({ queryKey: datasetKeys.preset(result.deletedFile) });
        }
      }
      setNotice(result.message);
      if (result.file) {
        await queryClient.invalidateQueries({ queryKey: [...datasetKeys.all, 'cover', result.file] });
      }
      await queryClient.invalidateQueries({ queryKey: datasetKeys.library() });
    },
    onError: async (error) => {
      if (error instanceof RenamePartialError) {
        await acceptSavedPreset(error.preset);
        await queryClient.invalidateQueries({ queryKey: datasetKeys.library() });
      }
    },
  });
  const busy = command.isPending || reloading;
  const saveConflict = (command.error instanceof ApiError && command.error.status === 409)
    || (remoteChanged && !baseline?.revision);
  const resetCommand = command.reset;

  useEffect(() => {
    if (hasUnsavedChanges || busy) return;
    if (!presets.length && selectedFile) {
      setSelectedFile('');
      hydrate(null);
      resetCommand();
    } else if (presets.length && !selectedFile) {
      setSelectedFile(presets.find((preset) => preset.path === initialFile)?.path || presets[0].path);
    }
  }, [busy, hasUnsavedChanges, hydrate, initialFile, presets, resetCommand, selectedFile]);

  const { confirmDiscard, discardDialog } = useDatasetDiscardGuard(hasUnsavedChanges, busy);

  async function selectFile(file: string, force = false) {
    if (busy) return false;
    if (file === selectedFile && !draftFile) return true;
    if (!force && !(await confirmDiscard('切换预设'))) return false;
    resetCommand();
    setDraftFile('');
    setSelectedFile(file);
    setNotice('');
    hydrate(null);
    return true;
  }

  async function startNew(name: string, confirmed = false) {
    if (busy || (!confirmed && !(await confirmDiscard('新建预设')))) return false;
    const file = datasetPresetPathFromName(name);
    if (presetPaths.has(file)) {
      setNotice('数据集预设已存在，请换一个名称或使用复制/重命名');
      return false;
    }
    resetCommand();
    setSelectedFile('');
    setDraftFile(file);
    setNotice('新预设尚未保存');
    hydrate(null);
    return true;
  }

  async function save() {
    if (!currentFile || readonly || busy || saveConflict || !hasUnsavedChanges || !(await form.trigger())) return false;
    command.mutate({
      type: 'save',
      file: currentFile,
      overwrite: !draftFile,
      values: form.getValues(),
      revision: baseline?.revision,
    });
    return true;
  }

  async function saveAs(name: string, type: 'save-as' | 'copy' = 'save-as') {
    if (busy || !(await form.trigger())) return false;
    const target = datasetPresetPathFromName(name);
    if (presetPaths.has(target)) {
      setNotice('目标预设已存在，请换一个名称');
      return false;
    }
    command.mutate({ type, name, values: form.getValues() });
    return true;
  }

  async function rename(name: string) {
    if (!selectedFile || readonly || busy || remoteChanged || !(await form.trigger())) return false;
    const target = datasetPresetPathFromName(name);
    if (target === selectedFile) return false;
    if (presetPaths.has(target)) {
      setNotice('目标预设已存在，请换一个名称');
      return false;
    }
    command.mutate({ type: 'rename', name, oldFile: selectedFile, values: form.getValues() });
    return true;
  }

  function remove() {
    if (!selectedFile || readonly || busy || remoteChanged) return false;
    command.mutate({ type: 'delete', file: selectedFile });
    return true;
  }

  async function reload() {
    if (!selectedFile || !(await confirmDiscard('重新加载'))) return false;
    setReloading(true);
    try {
      const result = await selectedPreset.refetch();
      if (!result.isSuccess || result.data.file !== selectedFile) return false;
      hydrate(result.data);
      resetCommand();
      setNotice('');
      return true;
    } finally {
      setReloading(false);
    }
  }

  return {
    form,
    selectedPreset,
    selectedFile,
    currentFile,
    emptyLibrary,
    draftFile,
    hydratedFile,
    readonly,
    hasUnsavedChanges,
    notice,
    busy,
    remoteChanged,
    command,
    saveConflict,
    selectFile,
    startNew,
    save,
    saveAs,
    rename,
    remove,
    reload,
    confirmDiscard,
    discardDialog,
    notify: setNotice,
    suggestedName: datasetPresetStem(currentFile || 'dataset'),
  };
}

export type DatasetPresetEditorController = ReturnType<typeof useDatasetPresetEditor>;

async function executeCommand(command: Command): Promise<CommandResult> {
  if (command.type === 'save') {
    const preset = await saveDatasetPreset(
      command.file,
      datasetWritePayload(command.values),
      command.overwrite,
      command.revision,
    );
    return { type: command.type, preset, file: preset.file, message: preset.message };
  }
  if (command.type === 'save-as' || command.type === 'copy') {
    const preset = await saveDatasetPresetAs(command.name, datasetWritePayload(command.values));
    return {
      type: command.type,
      preset,
      file: preset.file,
      message: command.type === 'copy' ? '已复制数据集预设' : preset.message,
    };
  }
  if (command.type === 'rename') {
    const preset = await saveDatasetPresetAs(command.name, datasetWritePayload(command.values));
    try {
      await deleteDatasetPreset(command.oldFile);
    } catch (error) {
      throw new RenamePartialError(preset, command.oldFile, error);
    }
    return {
      type: command.type,
      preset,
      file: preset.file,
      deletedFile: command.oldFile,
      message: '已重命名数据集预设',
    };
  }
  const deleted = await deleteDatasetPreset(command.file);
  return {
    type: command.type,
    deletedFile: command.file,
    message: deleted.message || '数据集预设已删除，图片和缓存目录未受影响',
  };
}

function mutationResponseToPreset(result: DatasetPresetMutationResponse): DatasetPresetResponse {
  return {
    ...result,
    name: datasetPresetStem(result.file),
    readonly: false,
  };
}

function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : String(error);
}
