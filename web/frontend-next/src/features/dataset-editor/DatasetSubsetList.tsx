import {
  closestCenter,
  DndContext,
  KeyboardSensor,
  PointerSensor,
  useSensor,
  useSensors,
  type DragEndEvent,
} from '@dnd-kit/core';
import { SortableContext, sortableKeyboardCoordinates, verticalListSortingStrategy } from '@dnd-kit/sortable';
import { useEffect, useState } from 'react';
import { useFieldArray, useWatch, type Control, type UseFormReturn } from 'react-hook-form';

import { InlineConfirmDialog } from '../../components/InlineConfirmDialog';
import {
  applyGlobalAdvancedRulesToForm,
  detectAdvancedRulesUniformity,
  extractGlobalAdvancedRules,
  pickSubsetSettings,
  type AdvancedRulesMode,
} from './datasetAdvancedRules';
import { DatasetGlobalAdvancedPanel } from './DatasetGlobalAdvancedPanel';
import { emptyDatasetRow, type DatasetFormValues } from './datasetForm';
import { SortableDatasetSubset } from './SortableDatasetSubset';
import { remapStageSubsets } from './stageSchedule';

const ADVANCED_MODE_STORAGE_KEY = 'dragon-next.dataset-advanced-mode';

function readPreferredAdvancedMode(): AdvancedRulesMode {
  try {
    return window.localStorage.getItem(ADVANCED_MODE_STORAGE_KEY) === 'global' ? 'global' : 'per_subset';
  } catch {
    return 'per_subset';
  }
}

function savePreferredAdvancedMode(mode: AdvancedRulesMode) {
  try {
    window.localStorage.setItem(ADVANCED_MODE_STORAGE_KEY, mode);
  } catch {
    /* optional preference */
  }
}

function SubsetModeDiffBadge({ control }: { control: Control<DatasetFormValues> }) {
  const rows = useWatch({ control, name: 'datasets' }) || [];
  const defaults = useWatch({ control, name: 'defaults' });
  const check = detectAdvancedRulesUniformity(rows, defaults);
  if (check.uniform) return null;
  return (
    <small className="dataset-mode-diff-pill" title={check.diffReasons.join(' · ')}>
      含子集差异
    </small>
  );
}

export function DatasetSubsetList({
  presetKey,
  form,
  disabled,
  workbenchDisabled,
  onOpenWorkbench,
  onImageCount,
}: {
  presetKey?: string;
  form: UseFormReturn<DatasetFormValues>;
  disabled: boolean;
  workbenchDisabled: boolean;
  onOpenWorkbench?: (index: number) => void;
  onImageCount?: (source: string, count: number | null) => void;
}) {
  const rows = useFieldArray({ control: form.control, name: 'datasets' });
  const fieldIds = rows.fields.map(field => field.id);
  const [blockedId, setBlockedId] = useState('');
  const blockedIndex = fieldIds.indexOf(blockedId);
  const blockedStages = form.watch('stage_schedule').filter(stage => stage.subset_index === blockedIndex);
  const watchedRows = form.watch('datasets');
  const editEnabled = watchedRows.some((row) => row.edit_role !== 'normal');
  const sensors = useSensors(
    useSensor(PointerSensor, { activationConstraint: { distance: 4 } }),
    useSensor(KeyboardSensor, { coordinateGetter: sortableKeyboardCoordinates }),
  );
  const [selectedId, setSelectedId] = useState(rows.fields[0]?.id || '');
  const [collapsedIds, setCollapsedIds] = useState<Set<string>>(() => new Set());
  const [confirmUnifyReasons, setConfirmUnifyReasons] = useState<string[] | null>(null);
  const [advancedMode, setAdvancedMode] = useState<AdvancedRulesMode>(() => {
    const preferred = readPreferredAdvancedMode();
    if (preferred === 'global') {
      const check = detectAdvancedRulesUniformity(form.getValues('datasets'), form.getValues('defaults'));
      return check.uniform ? 'global' : 'per_subset';
    }
    return 'per_subset';
  });

  useEffect(() => {
    if (!presetKey) return;
    setCollapsedIds(new Set());
    setConfirmUnifyReasons(null);
    const preferred = readPreferredAdvancedMode();
    if (preferred === 'global') {
      const check = detectAdvancedRulesUniformity(form.getValues('datasets'), form.getValues('defaults'));
      setAdvancedMode(check.uniform ? 'global' : 'per_subset');
    } else {
      setAdvancedMode('per_subset');
    }
  }, [presetKey, form]);

  useEffect(() => {
    if (!rows.fields.some((field) => field.id === selectedId)) {
      setSelectedId(rows.fields[0]?.id || '');
    }
  }, [rows.fields, selectedId]);

  function switchAdvancedMode(nextMode: AdvancedRulesMode) {
    if (nextMode === advancedMode) return;
    if (nextMode === 'per_subset') {
      setAdvancedMode('per_subset');
      savePreferredAdvancedMode('per_subset');
      return;
    }
    const check = detectAdvancedRulesUniformity(form.getValues('datasets'), form.getValues('defaults'));
    if (!check.uniform) {
      setConfirmUnifyReasons(check.diffReasons);
      return;
    }
    setAdvancedMode('global');
    savePreferredAdvancedMode('global');
  }

  function confirmUnifyGlobal() {
    const rules = extractGlobalAdvancedRules(form.getValues('datasets'));
    applyGlobalAdvancedRulesToForm(form, rules, { syncDefaults: true });
    setConfirmUnifyReasons(null);
    setAdvancedMode('global');
    savePreferredAdvancedMode('global');
  }

  function appendSubset() {
    const base = emptyDatasetRow(form.getValues('defaults'));
    if (advancedMode === 'global') {
      const rules = extractGlobalAdvancedRules(form.getValues('datasets'));
      rows.append({
        ...base,
        mask_mode: rules.mask_mode,
        mask_dir: rules.mask_mode === 'external' ? rules.mask_dir : '',
        nl_tag_mix: { ...rules.nl_tag_mix },
        trigger_clone: { ...rules.trigger_clone },
      });
      return;
    }
    rows.append(base);
  }

  function resetSubsetSettings(index: number) {
    const defaults = form.getValues('defaults');
    const current = form.getValues(`datasets.${index}.settings`);
    form.setValue(`datasets.${index}.settings`, { ...current, ...pickSubsetSettings(defaults) }, {
      shouldDirty: true,
      shouldValidate: true,
    });
  }

  function changeSubsetOrder(from: number, to: number | null) {
    if (disabled || !rows.fields[from] || (to !== null && !rows.fields[to])) return;
    const stages = remapStageSubsets(form.getValues('stage_schedule'), from, to);
    if (!stages) {
      setBlockedId(rows.fields[from].id);
      return;
    }
    setBlockedId('');
    if (to === null) rows.remove(from);
    else rows.move(from, to);
    if (stages.length) {
      form.setValue('stage_schedule', stages, { shouldDirty: true, shouldValidate: true });
    }
  }

  function handleDragEnd(event: DragEndEvent) {
    if (!event.over || event.active.id === event.over.id) return;
    const oldIndex = rows.fields.findIndex((field) => field.id === event.active.id);
    const newIndex = rows.fields.findIndex((field) => field.id === event.over?.id);
    changeSubsetOrder(oldIndex, newIndex);
  }

  function copyExperimentalRules(sourceId: string, targetIds: string[]) {
    const sourceIndex = rows.fields.findIndex((field) => field.id === sourceId);
    if (sourceIndex < 0) return;
    const source = form.getValues(`datasets.${sourceIndex}`);
    targetIds.forEach((targetId) => {
      const targetIndex = rows.fields.findIndex((field) => field.id === targetId);
      if (targetIndex < 0) return;
      form.setValue(`datasets.${targetIndex}.nl_tag_mix`, { ...source.nl_tag_mix }, {
        shouldDirty: true,
        shouldValidate: true,
      });
      form.setValue(`datasets.${targetIndex}.trigger_clone`, { ...source.trigger_clone }, {
        shouldDirty: true,
        shouldValidate: true,
      });
    });
  }

  function addEditPair() {
    const hadDatasetErrors = Boolean(form.formState.errors.datasets);
    const revalidate = () => {
      if (hadDatasetErrors) queueMicrotask(() => void form.trigger('datasets'));
    };
    const current = form.getValues('datasets');
    const incompleteIndex = current.findIndex((row) => row.edit_role !== 'normal'
      && (!row.edit_pair_id || !current.some((other) => other.edit_pair_id === row.edit_pair_id && other.edit_role !== row.edit_role)));
    const incomplete = current[incompleteIndex];
    if (incomplete) {
      const used = new Set(current.map((row) => row.edit_pair_id));
      let number = 1;
      while (used.has(String(number))) number += 1;
      const pairId = incomplete.edit_pair_id || String(number);
      if (!incomplete.edit_pair_id) form.setValue(`datasets.${incompleteIndex}.edit_pair_id`, pairId, { shouldDirty: true, shouldValidate: true });
      rows.append({ ...emptyDatasetRow(form.getValues('defaults')),
        edit_role: incomplete.edit_role === 'before' ? 'after' : 'before',
        edit_pair_id: pairId });
      revalidate();
      return;
    }
    const used = new Set(current.map((row) => row.edit_pair_id));
    let number = 1;
    while (used.has(String(number))) number += 1;
    const pairId = String(number);
    const defaults = form.getValues('defaults');
    if (rows.fields.length === 1 && form.getValues('datasets.0.edit_role') === 'normal') {
      rows.replace([
        { ...emptyDatasetRow(defaults), edit_role: 'before', edit_pair_id: pairId },
        { ...current[0], is_reg: false, edit_role: 'after', edit_pair_id: pairId },
      ]);
      revalidate();
      return;
    }
    rows.append([
      { ...emptyDatasetRow(defaults), edit_role: 'before', edit_pair_id: pairId },
      { ...emptyDatasetRow(defaults), edit_role: 'after', edit_pair_id: pairId },
    ]);
    revalidate();
  }

  const allCollapsed = rows.fields.length > 1 && rows.fields.every((field) => collapsedIds.has(field.id));
  function toggleCollapseAll() {
    if (allCollapsed) {
      setCollapsedIds(new Set());
    } else {
      setCollapsedIds(new Set(rows.fields.map((field) => field.id)));
    }
  }

  return (
    <section className="dataset-subsets">
      <header>
        <div className="dataset-subsets-title">
          <h3>数据子集</h3>
          <span>{rows.fields.length} 项</span>
          {advancedMode === 'per_subset' && <SubsetModeDiffBadge control={form.control} />}
        </div>
        <div className="dataset-subset-commands">
          <div className="dataset-advanced-mode-switch" role="group" aria-label="高级规则编辑方式">
            <span className="dataset-mode-label">高级规则</span>
            <button
              type="button"
              aria-pressed={advancedMode === 'per_subset'}
              disabled={disabled}
              onClick={() => switchAdvancedMode('per_subset')}
            >
              逐子集
            </button>
            <button
              type="button"
              aria-pressed={advancedMode === 'global'}
              disabled={disabled}
              onClick={() => switchAdvancedMode('global')}
            >
              全局统一
            </button>
          </div>
          {rows.fields.length > 1 && (
            <button type="button" className="dataset-collapse-all-btn" onClick={toggleCollapseAll}>
              {allCollapsed ? '全部展开' : '全部收起'}
            </button>
          )}
          <button
            type="button"
            onClick={appendSubset}
            disabled={disabled || editEnabled}
          >
            添加子集
          </button>
          <button type="button" onClick={addEditPair} disabled={disabled || (watchedRows.length > 1 && watchedRows.some((row) => row.edit_role === 'normal'))}>
            添加编辑配对
          </button>
        </div>
      </header>

      {advancedMode === 'global' && <DatasetGlobalAdvancedPanel form={form} disabled={disabled} />}

      {editEnabled && rows.fields.some((_field, index) => form.watch(`datasets.${index}.is_reg`)) ? (
        <p className="dataset-command-error" role="alert">编辑 LoRA 首版不支持正则数据，请先移除正则子集。</p>
      ) : null}
      {typeof form.formState.errors.datasets?.message === 'string' ? (
        <p className="dataset-command-error" role="alert">{form.formState.errors.datasets.message}</p>
      ) : null}
      {blockedIndex >= 0 && blockedStages.length > 0 && (
        <p className="dataset-command-error" role="alert">
          无法删除子集 {blockedIndex + 1}，阶段“{blockedStages.map(stage => stage.name).join('、')}”仍引用它。请先在“配置阶段”中更改绑定。
        </p>
      )}
      <DndContext sensors={sensors} collisionDetection={closestCenter} onDragEnd={handleDragEnd}>
        <SortableContext items={fieldIds} strategy={verticalListSortingStrategy}>
          <div className="dataset-row-list">
            {rows.fields.map((field, index) => (
              <SortableDatasetSubset
                key={field.id}
                form={form}
                fieldId={field.id}
                fieldIds={fieldIds}
                index={index}
                rowCount={rows.fields.length}
                selected={field.id === selectedId}
                collapsed={rows.fields.length > 1 && collapsedIds.has(field.id)}
                advancedMode={advancedMode}
                disabled={disabled}
                workbenchDisabled={workbenchDisabled}
                onSelect={() => setSelectedId(field.id)}
                onToggleCollapse={() => setCollapsedIds((current) => {
                  const next = new Set(current);
                  if (next.has(field.id)) next.delete(field.id);
                  else next.add(field.id);
                  return next;
                })}
                onSwitchPerSubset={() => switchAdvancedMode('per_subset')}
                onResetSettings={() => resetSubsetSettings(index)}
                onImageCount={onImageCount}
                onOpenWorkbench={onOpenWorkbench ? () => onOpenWorkbench(index) : undefined}
                onMove={(nextIndex) => changeSubsetOrder(index, nextIndex)}
                onRemove={() => changeSubsetOrder(index, null)}
                onCopyExperimental={copyExperimentalRules}
              />
            ))}
          </div>
        </SortableContext>
      </DndContext>

      {confirmUnifyReasons && (
        <InlineConfirmDialog
          title="切换为全局统一高级规则"
          message={`检测到当前子集存在差异（${confirmUnifyReasons.join('、')}）。切换为“全局统一”将以首个适用子集的蒙版与实验规则覆盖同步到全部子集，并将所有子集参数重置为继承上方默认训练参数（仍需手动保存）。确定继续吗？`}
          confirmLabel="同步并切换为全局"
          onCancel={() => setConfirmUnifyReasons(null)}
          onConfirm={confirmUnifyGlobal}
        />
      )}
    </section>
  );
}
