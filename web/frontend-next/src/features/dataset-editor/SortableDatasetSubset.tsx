import { formatShortcutText, matchesShortcutEvent, useShortcutBinding } from "../../app/shortcuts";
import { useSortable } from '@dnd-kit/sortable';
import { CSS } from '@dnd-kit/utilities';
import { ArrowDown, ArrowUp, ChevronDown, ChevronRight, GripVertical, Images, RotateCcw, Trash2 } from 'lucide-react';
import { type KeyboardEvent } from 'react';
import { useWatch, type Control, type FieldPath, type UseFormReturn } from 'react-hook-form';

import { SettingSwitch } from '../../components/SettingSwitch';
import {
  buildAdvancedRuleBadges,
  hasSubsetSettingsOverride,
  type AdvancedRulesMode,
} from './datasetAdvancedRules';
import type { DatasetFormValues } from './datasetForm';
import { DatasetExperimentalSection } from './DatasetExperimentalSection';
import { DatasetFieldLabel } from './DatasetFieldLabel';
import { DatasetMaskFields } from './DatasetMaskFields';
import { DatasetSettingsFields } from './DatasetSettingsFields';
import { DatasetSourcePathField } from './DatasetSourcePathField';

type Props = {
  form: UseFormReturn<DatasetFormValues>;
  fieldId: string;
  fieldIds: string[];
  index: number;
  rowCount: number;
  selected: boolean;
  collapsed?: boolean;
  advancedMode?: AdvancedRulesMode;
  disabled: boolean;
  workbenchDisabled: boolean;
  onSelect: () => void;
  onToggleCollapse?: () => void;
  onSwitchPerSubset?: () => void;
  onResetSettings?: () => void;
  onImageCount?: (source: string, count: number | null) => void;
  onOpenWorkbench?: () => void;
  onMove: (index: number) => void;
  onRemove: () => void;
  onCopyExperimental: (sourceId: string, targetIds: string[]) => void;
};

function AdvancedSummaryBadges({
  control,
  index,
  includeOverrides = true,
  emptyLabel = '蒙版 · 子集覆写 · 实验规则',
}: {
  control: Control<DatasetFormValues>;
  index: number;
  includeOverrides?: boolean;
  emptyLabel?: string;
}) {
  const row = useWatch({ control, name: `datasets.${index}` });
  const defaults = useWatch({ control, name: 'defaults' });
  const badges = buildAdvancedRuleBadges(row, defaults, { includeOverrides });
  return (
    <span className="dataset-advanced-badges">
      {badges.length > 0
        ? badges.map((badge) => <em key={badge}>{badge}</em>)
        : <small>{emptyLabel}</small>}
    </span>
  );
}

function SubsetCollapsedSummary({
  control,
  index,
}: {
  control: Control<DatasetFormValues>;
  index: number;
}) {
  const sourceDir = useWatch({ control, name: `datasets.${index}.source_dir` }) || '';
  const repeats = useWatch({ control, name: `datasets.${index}.num_repeats` });
  const tail = sourceDir.replaceAll('\\', '/').split('/').filter(Boolean).pop() || sourceDir || '未设置目录';
  return (
    <span className="dataset-subset-collapsed-summary" title={sourceDir}>
      <code>{tail}</code>
      {typeof repeats === 'number' && Number.isFinite(repeats) && <em>×{repeats}</em>}
    </span>
  );
}

function ResetOverridesButton({
  control,
  index,
  disabled,
  onReset,
}: {
  control: Control<DatasetFormValues>;
  index: number;
  disabled: boolean;
  onReset: () => void;
}) {
  const settings = useWatch({ control, name: `datasets.${index}.settings` });
  const defaults = useWatch({ control, name: 'defaults' });
  const hasOverride = hasSubsetSettingsOverride(settings, defaults);
  return (
    <button
      type="button"
      className="dataset-reset-overrides-btn"
      disabled={disabled || !hasOverride}
      onClick={onReset}
    >
      <RotateCcw size={12} aria-hidden="true" />
      重置为默认参数
    </button>
  );
}

export function SortableDatasetSubset({
  form,
  fieldId,
  fieldIds,
  index,
  rowCount,
  selected,
  collapsed = false,
  advancedMode = 'per_subset',
  disabled,
  workbenchDisabled,
  onSelect,
  onToggleCollapse,
  onSwitchPerSubset,
  onResetSettings,
  onImageCount,
  onOpenWorkbench,
  onMove,
  onRemove,
  onCopyExperimental,
}: Props) {
  const sortable = useSortable({ id: fieldId, disabled: disabled || rowCount <= 1 });
  const style = {
    transform: CSS.Transform.toString(sortable.transform),
    transition: sortable.transition,
  };
  const path = (key: string) => `datasets.${index}.${key}` as FieldPath<DatasetFormValues>;
  const editRole = useWatch({ control: form.control, name: `datasets.${index}.edit_role` }) || 'normal';
  const isReg = Boolean(useWatch({ control: form.control, name: `datasets.${index}.is_reg` }));
  const recursive = Boolean(useWatch({ control: form.control, name: `datasets.${index}.recursive` }));

  function revalidatePairs() {
    if (form.formState.errors.datasets) queueMicrotask(() => void form.trigger('datasets'));
  }

  const moveUp = useShortcutBinding('dataset_viewer.subset_move_up');
  const moveDown = useShortcutBinding('dataset_viewer.subset_move_down');
  function handleSortKey(event: KeyboardEvent<HTMLButtonElement>) {
    if (matchesShortcutEvent(event.nativeEvent, moveUp) && index > 0) {
      event.preventDefault();
      onMove(index - 1);
      return;
    }
    if (matchesShortcutEvent(event.nativeEvent, moveDown) && index < rowCount - 1) {
      event.preventDefault();
      onMove(index + 1);
      return;
    }
    sortable.listeners?.onKeyDown?.(event);
  }

  return (
    <fieldset
      ref={sortable.setNodeRef}
      style={style}
      className="dataset-row-editor"
      aria-label={`子集 ${index + 1}`}
      data-selected={selected}
      data-collapsed={collapsed || undefined}
      data-dragging={sortable.isDragging}
      onFocusCapture={onSelect}
    >
      <legend className="sr-only">子集 {index + 1}</legend>

      <div className="dataset-row-heading">
        <div className="dataset-row-tools">
          <div className="dataset-row-order-controls">
            {rowCount > 1 && onToggleCollapse && (
              <button
                type="button"
                className="dataset-sort-button"
                aria-label={collapsed ? `展开子集 ${index + 1}` : `收起子集 ${index + 1}`}
                aria-expanded={!collapsed}
                onClick={onToggleCollapse}
              >
                {collapsed ? <ChevronRight size={14} aria-hidden="true" /> : <ChevronDown size={14} aria-hidden="true" />}
              </button>
            )}
            <button
              ref={sortable.setActivatorNodeRef}
              type="button"
              className="dataset-sort-button dataset-drag-handle"
              aria-label={`拖动排序子集 ${index + 1}`}
              title={rowCount <= 1 ? '至少两个子集时可排序' : `拖动或使用 ${formatShortcutText(moveUp)} / ${formatShortcutText(moveDown)} 排序`}
              disabled={disabled || rowCount <= 1}
              {...sortable.attributes}
              {...sortable.listeners}
              onKeyDown={handleSortKey}
            >
              <GripVertical size={14} aria-hidden="true" />
            </button>
            <button type="button" className="dataset-sort-button" aria-label={`上移子集 ${index + 1}`} disabled={disabled || index <= 0} onClick={() => onMove(index - 1)}>
              <ArrowUp size={14} aria-hidden="true" />
            </button>
            <button type="button" className="dataset-sort-button" aria-label={`下移子集 ${index + 1}`} disabled={disabled || index >= rowCount - 1} onClick={() => onMove(index + 1)}>
              <ArrowDown size={14} aria-hidden="true" />
            </button>
          </div>

          <strong className="dataset-subset-badge">子集 {index + 1}</strong>
          {(editRole !== 'normal' || isReg) && (
            <span className="dataset-subset-role-tag" aria-hidden="true">
              {editRole === 'before' ? '编辑前' : editRole === 'after' ? '编辑后' : '正则'}
            </span>
          )}
          {collapsed && <SubsetCollapsedSummary control={form.control} index={index} />}
        </div>

        <div className="dataset-row-header-actions">
          {onOpenWorkbench && (
            <button
              type="button"
              className="dataset-workbench-button"
              data-guide={index === 0 ? "dataset-images" : undefined}
              aria-label={`打开子集 ${index + 1} 图片工作台`}
              title={workbenchDisabled ? '请先保存当前预设，并确保没有未保存修改' : '进入图片预览、手动蒙版与打标工作台'}
              disabled={workbenchDisabled}
              onClick={onOpenWorkbench}
            >
              <Images aria-hidden="true" size={14} />
              <span>图片工作台</span>
            </button>
          )}
          <button type="button" className="danger-command dataset-remove-subset" onClick={onRemove} disabled={disabled || rowCount <= 1}>
            <Trash2 size={13} aria-hidden="true" />
            <span>删除子集</span>
          </button>
        </div>
      </div>

      <div className="dataset-row-body" hidden={collapsed}>
        <DatasetSourcePathField
          form={form}
          path={path('source_dir')}
          helpField="source_dir"
          onImageCount={onImageCount}
          disabled={disabled}
          label={editRole === 'before' ? '编辑前图片目录' : editRole === 'after' ? '目标图原始目录（编辑后）' : '原始图片目录'}
        />

        <div className="dataset-row-basics">
          <div className="dataset-setting-field">
            <DatasetFieldLabel htmlFor={path('edit_role')} field="edit_role" label="子集角色" />
            <select
              id={path('edit_role')}
              disabled={disabled}
              {...form.register(path('edit_role'), {
                onChange: () => {
                  form.setValue(`datasets.${index}.is_reg`, false, { shouldDirty: true, shouldValidate: true });
                  revalidatePairs();
                },
              })}
            >
              <option value="normal">普通数据集</option>
              <option value="before">编辑前</option>
              <option value="after">编辑后</option>
            </select>
          </div>
          {editRole !== 'normal' && (
            <div className="dataset-setting-field">
              <DatasetFieldLabel htmlFor={path('edit_pair_id')} field="edit_pair_id" label="配对编号或名称" />
              <input id={path('edit_pair_id')} disabled={disabled} {...form.register(path('edit_pair_id'), { onChange: revalidatePairs })} placeholder="例如：1" />
              <FieldError form={form} path={path('edit_pair_id')} />
            </div>
          )}
          {editRole !== 'before' && (
            <>
              <div className="dataset-setting-field">
                <DatasetFieldLabel htmlFor={path('num_repeats')} field="num_repeats" label="重复次数" />
                <input id={path('num_repeats')} disabled={disabled} type="number" min="1" {...form.register(path('num_repeats'), { valueAsNumber: true })} />
                <FieldError form={form} path={path('num_repeats')} />
              </div>
              <div className="dataset-setting-field">
                <DatasetFieldLabel htmlFor={path('path_pattern')} field="path_pattern" label="路径筛选" />
                <input id={path('path_pattern')} disabled={disabled} {...form.register(path('path_pattern'))} placeholder="*" />
                <FieldError form={form} path={path('path_pattern')} />
              </div>
            </>
          )}
        </div>

        {editRole !== 'before' && (
          <>
            <div className="dataset-row-toggles">
              {editRole === 'normal' && (
                <div className="dataset-setting-field dataset-checkbox-field">
                  <SettingSwitch
                    id={path('is_reg')}
                    aria-label="正则数据"
                    disabled={disabled}
                    checked={isReg}
                    onCheckedChange={(checked) => form.setValue(path('is_reg'), checked, { shouldDirty: true, shouldValidate: true })}
                  />
                  <DatasetFieldLabel htmlFor={path('is_reg')} field="is_reg" label="正则数据" />
                </div>
              )}
              <div className="dataset-setting-field dataset-checkbox-field">
                <SettingSwitch
                  id={path('recursive')}
                  aria-label="递归扫描子目录"
                  disabled={disabled}
                  checked={recursive}
                  onCheckedChange={(checked) => form.setValue(path('recursive'), checked, { shouldDirty: true, shouldValidate: true })}
                />
                <DatasetFieldLabel htmlFor={path('recursive')} field="recursive" label="递归扫描子目录" />
              </div>
            </div>

            <div className="dataset-row-derived dataset-wide-field">
              <div className="dataset-setting-field">
                <DatasetFieldLabel htmlFor={path('image_dir')} field="image_dir" label={editRole === 'after' ? '目标图训练目录（编辑后）' : '处理图片目录'} />
                <input id={path('image_dir')} disabled={disabled} {...form.register(path('image_dir'))} />
              </div>
              <div className="dataset-setting-field">
                <DatasetFieldLabel htmlFor={path('cache_dir')} field="cache_dir" label="缓存目录" />
                <input id={path('cache_dir')} disabled={disabled} {...form.register(path('cache_dir'))} />
              </div>
            </div>

            {advancedMode === 'global' ? (
              <div className="dataset-row-global-follow dataset-wide-field">
                <div className="dataset-row-global-follow-main">
                  <strong>遵循全局高级规则</strong>
                  <AdvancedSummaryBadges
                    control={form.control}
                    index={index}
                    includeOverrides={false}
                    emptyLabel="继承默认参数 · 无额外规则"
                  />
                </div>
                {onSwitchPerSubset && (
                  <button
                    type="button"
                    className="dataset-switch-per-subset-btn"
                    disabled={disabled}
                    onClick={onSwitchPerSubset}
                  >
                    改为逐子集编辑
                  </button>
                )}
              </div>
            ) : (
              <details className="dataset-row-advanced dataset-wide-field">
                <summary>
                  <span className="dataset-advanced-title">高级规则</span>
                  <AdvancedSummaryBadges control={form.control} index={index} />
                </summary>
                <div className="dataset-row-advanced-body">
                  <DatasetMaskFields form={form} index={index} disabled={disabled} />
                  <div className="dataset-subset-overrides">
                    <header className="dataset-overrides-header">
                      <div>
                        <h4>子集参数覆写</h4>
                        <span>仅作用于当前子集，默认继承上方全局训练参数</span>
                      </div>
                      {onResetSettings && (
                        <ResetOverridesButton
                          control={form.control}
                          index={index}
                          disabled={disabled}
                          onReset={onResetSettings}
                        />
                      )}
                    </header>
                    <DatasetSettingsFields form={form} prefix={`datasets.${index}.settings`} disabled={disabled} />
                  </div>
                  <DatasetExperimentalSection
                    form={form}
                    index={index}
                    fieldId={fieldId}
                    fieldIds={fieldIds}
                    disabled={disabled}
                    onCopyExperimental={onCopyExperimental}
                  />
                </div>
              </details>
            )}
          </>
        )}
      </div>
    </fieldset>
  );
}

function FieldError({ form, path }: { form: UseFormReturn<DatasetFormValues>; path: FieldPath<DatasetFormValues> }) {
  const error = form.getFieldState(path, form.formState).error;
  return typeof error?.message === 'string' ? <small role="alert">{error.message}</small> : null;
}
