import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';

import { trainingContextKeys } from '../../api/trainingContext';
import { trainingConfigKeys } from '../training-config/api';
import type { TrainingContextController } from '../../app/useTrainingContext';

import { applyDatasetPreset } from './api';
import { DatasetApplyDialog } from './DatasetApplyDialog';
import { DatasetDeleteDialog } from './DatasetDeleteDialog';
import { DatasetDefaultsEditor } from './DatasetDefaultsEditor';
import { DatasetSubsetList } from './DatasetSubsetList';
import { DatasetSummary, useDatasetImageCounts } from './DatasetSummary';
import { datasetPresetStem } from './datasetForm';
import { DatasetNameDialog, type DatasetNameAction } from './DatasetNameDialog';
import { editCapabilityIssue, findModelCapability, useModelCapabilities } from '../../api/modelCapabilities';
import { editDatasetIssue } from './editDataset';
import { StageScheduleEditor } from './StageScheduleEditor';
import type { DatasetPresetEditorController } from './useDatasetPresetEditor';

type Props = {
  editor: DatasetPresetEditorController;
  exporting: boolean;
  exportError?: string;
  trainingContext: TrainingContextController;
  onExport: (file: string) => void;
  onOpenWorkbench: (index: number) => void;
  onEnsureMergedConfig: () => void;
};

export function DatasetPresetEditor({
  editor,
  exporting,
  exportError,
  trainingContext,
  onExport,
  onOpenWorkbench,
  onEnsureMergedConfig,
}: Props) {
  const queryClient = useQueryClient();
  const [nameAction, setNameAction] = useState<DatasetNameAction | null>(null);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [applyOpen, setApplyOpen] = useState(false);
  const watchedRows = editor.form.watch('datasets');
  const watchedStageEnabled = editor.form.watch('stage_schedule_enabled');
  const qwenEditEnabled = watchedRows.some((row) => row.edit_role !== 'normal');
  const busy = editor.busy;
  const persisted = Boolean(editor.selectedFile);
  const canEdit = Boolean(editor.currentFile) && !editor.readonly;
  const canOpenWorkbench = persisted && !editor.hasUnsavedChanges;
  const { imageCounts, onImageCount } = useDatasetImageCounts();
  const targetTrainingFile = trainingContext.selectedFile;
  const capabilities = useModelCapabilities(applyOpen && qwenEditEnabled);
  const capability = findModelCapability(capabilities.data?.items, trainingContext.mergedConfig?.model_family);
  const qwenEditConfigIssue = (qwenEditEnabled
    ? trainingContext.mergedConfigPending ? '正在读取训练配置'
      : trainingContext.mergedConfigError?.message || (!trainingContext.mergedConfig ? '训练配置尚未读取完成'
      : capabilities.isFetching ? '正在读取模型能力' : capabilities.error?.message || editCapabilityIssue(capability)
    )
    : null);
  const qwenEditDatasetIssue = editDatasetIssue(qwenEditEnabled, watchedRows);
  const canApply = persisted
    && !editor.hasUnsavedChanges
    && Boolean(targetTrainingFile)
    && !targetTrainingFile?.locked
    && !qwenEditDatasetIssue
    && !editor.form.formState.errors.datasets
    && !busy;
  const applyPreset = useMutation({
    mutationFn: () => applyDatasetPreset(editor.selectedFile, targetTrainingFile!.path),
    onSuccess: async (result) => {
      setApplyOpen(false);
      editor.notify(result.message || '已应用到当前训练配置');
      await queryClient.invalidateQueries({
        queryKey: trainingContextKeys.merged(targetTrainingFile!.path, trainingContext.selectedPreset),
      });
      await queryClient.invalidateQueries({
        queryKey: trainingConfigKeys.raw(targetTrainingFile!.path),
      });
    },
  });

  async function openNameDialog(action: DatasetNameAction) {
    if (action === 'new' && !(await editor.confirmDiscard('新建预设'))) return;
    setNameAction(action);
  }

  async function confirmName(name: string) {
    let accepted = false;
    if (nameAction === 'new') accepted = await editor.startNew(name, true);
    if (nameAction === 'save-as') accepted = await editor.saveAs(name);
    if (nameAction === 'copy') accepted = await editor.saveAs(name, 'copy');
    if (nameAction === 'rename') accepted = await editor.rename(name);
    if (accepted) setNameAction(null);
  }

  const needsDetails = editor.selectedFile && editor.hydratedFile !== editor.selectedFile;
  if (needsDetails && editor.selectedPreset.isError) {
    return (
      <div className="error-panel" role="alert">
        <h2>无法读取数据集详情</h2>
        <p>{editor.selectedPreset.error.message}</p>
        <button type="button" onClick={() => editor.selectedPreset.refetch()}>重试</button>
      </div>
    );
  }

  if (!editor.currentFile && editor.emptyLibrary) {
    return (
      <div className="dataset-editor-empty">
        <h2>暂无可用的数据集预设</h2>
        <button type="button" className="primary-command" onClick={() => openNameDialog('new')}>
          新建预设
        </button>
        {nameAction ? (
          <DatasetNameDialog
            action={nameAction}
            initialValue="dataset"
            onCancel={() => setNameAction(null)}
            onConfirm={confirmName}
          />
        ) : null}
      </div>
    );
  }

  if (!editor.currentFile || needsDetails) return <p className="dataset-empty">正在读取数据集详情</p>;

  return (
    <form className="dataset-editor-form" onSubmit={editor.form.handleSubmit(() => editor.save())}>
      <div className="dataset-sticky-chrome">
        <header className="dataset-detail-header">
          <div className="dataset-detail-title-row">
            <h2>{datasetPresetStem(editor.currentFile)}.toml</h2>
            <p>{editor.currentFile}</p>
          </div>
          <div className="dataset-detail-status">
            <span className="badge" data-tone={editor.readonly ? 'warning' : 'success'}>
              {editor.readonly ? '只读' : editor.draftFile ? '未保存' : '可编辑'}
            </span>
            <span className="badge" data-tone={editor.hasUnsavedChanges ? 'warning' : undefined}>
              {editor.hasUnsavedChanges ? '有未保存修改' : '已同步'}
            </span>
            {watchedStageEnabled && (
              <span className="badge" data-tone="accent">阶段调度已启用</span>
            )}
          </div>
        </header>

        <div className="dataset-command-bar" data-guide="dataset-commands" aria-label="预设操作">
          <div className="dataset-primary-actions">
            <button type="submit" className="primary-command" disabled={!canEdit || busy || editor.saveConflict || !editor.hasUnsavedChanges}>保存</button>
            <button type="button" className="secondary-command" onClick={() => openNameDialog('new')} disabled={busy}>新建</button>
            <button type="button" className="secondary-command" onClick={() => openNameDialog('save-as')} disabled={busy}>另存</button>
          </div>
          <div className="dataset-secondary-actions" aria-label="更多预设操作">
            <button type="button" className="secondary-command" onClick={() => openNameDialog('copy')} disabled={busy}>复制</button>
            <button
              type="button"
              className="secondary-command"
              onClick={() => onExport(editor.selectedFile)}
              disabled={!persisted || busy || exporting}
            >
              {exporting ? '导出中' : '导出'}
            </button>
            <button type="button" className="secondary-command" onClick={() => openNameDialog('rename')} disabled={!persisted || editor.readonly || busy || editor.remoteChanged}>
              重命名
            </button>
            <button type="button" className="secondary-command" onClick={() => editor.reload()} disabled={!persisted || busy}>重新读取</button>
            <button type="button" className="secondary-command dataset-delete-inline" onClick={() => setDeleteOpen(true)} disabled={!persisted || editor.readonly || busy || editor.remoteChanged}>
              删除
            </button>
          </div>
          <button
            type="button"
            className="apply-command primary-command"
            onClick={() => {
              applyPreset.reset();
              onEnsureMergedConfig();
              setApplyOpen(true);
            }}
            disabled={!canApply}
            title={applyDisabledReason({
              persisted,
              dirty: editor.hasUnsavedChanges,
              hasTrainingFile: Boolean(targetTrainingFile),
              trainingFileLocked: Boolean(targetTrainingFile?.locked),
              datasetIssue: qwenEditDatasetIssue,
            })}
          >
            应用到当前训练配置
          </button>
        </div>
      </div>

      {editor.notice ? <p className="dataset-notice" role="status">{editor.notice}</p> : null}
      {editor.remoteChanged && (
        <p className="dataset-command-error" role="alert">远端预设已变化，已保留当前草稿。请先另存草稿，或核对后重新读取。</p>
      )}
      {editor.selectedPreset.isError && (
        <p className="dataset-command-error" role="alert">刷新预设失败：{editor.selectedPreset.error.message}</p>
      )}
      {editor.command.isError ? <p className="dataset-command-error" role="alert">{editor.command.error.message}{editor.saveConflict ? '；请核对后使用“重新读取”' : ''}</p> : null}
      {exportError ? <p className="dataset-command-error" role="alert">{exportError}</p> : null}

      <DatasetSummary rows={watchedRows} counts={imageCounts}
        resolution={editor.form.watch('defaults.resolution')} batchSize={editor.form.watch('defaults.batch_size')} />

      <DatasetDefaultsEditor form={editor.form} disabled={editor.readonly || busy} />
      <DatasetSubsetList
        presetKey={editor.currentFile}
        form={editor.form}
        disabled={editor.readonly || busy}
        workbenchDisabled={!canOpenWorkbench || busy}
        onOpenWorkbench={onOpenWorkbench}
        onImageCount={onImageCount}
      />
      <StageScheduleEditor form={editor.form} disabled={editor.readonly || busy} />

      {nameAction ? (
        <DatasetNameDialog
          action={nameAction}
          initialValue={nameAction === 'copy' ? `${editor.suggestedName}_copy` : editor.suggestedName}
          onCancel={() => setNameAction(null)}
          onConfirm={confirmName}
        />
      ) : null}

      {applyOpen && targetTrainingFile ? (
        <DatasetApplyDialog
          datasetFile={editor.selectedFile}
          trainFile={targetTrainingFile}
          taskMode={qwenEditEnabled ? 'edit' : 't2i'}
          compatibilityIssue={qwenEditConfigIssue}
          busy={applyPreset.isPending}
          error={applyPreset.error?.message}
          onCancel={() => {
            if (!applyPreset.isPending) setApplyOpen(false);
          }}
          onConfirm={() => applyPreset.mutate()}
        />
      ) : null}

      {deleteOpen ? (
        <DatasetDeleteDialog
          file={editor.currentFile}
          onCancel={() => setDeleteOpen(false)}
          onConfirm={() => {
            setDeleteOpen(false);
            editor.remove();
          }}
        />
      ) : null}

    </form>
  );
}

function applyDisabledReason({
  persisted,
  dirty,
  hasTrainingFile,
  trainingFileLocked,
  datasetIssue,
}: {
  persisted: boolean;
  dirty: boolean;
  hasTrainingFile: boolean;
  trainingFileLocked: boolean;
  datasetIssue: string | null;
}) {
  if (!persisted) return '请先保存数据集预设';
  if (dirty) return '请先保存当前数据集修改';
  if (!hasTrainingFile) return '没有可用的训练配置';
  if (trainingFileLocked) return '当前训练配置为只读，请先选择可编辑配置';
  if (datasetIssue) return datasetIssue;
  return '将已保存的数据集预设应用到当前训练配置';
}
