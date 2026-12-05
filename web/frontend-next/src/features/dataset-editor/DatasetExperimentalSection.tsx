import { useEffect, useState } from 'react';
import { useWatch, type FieldPath, type UseFormReturn } from 'react-hook-form';

import { SettingSwitch } from '../../components/SettingSwitch';
import type { DatasetFormValues } from './datasetForm';
import { DatasetFieldLabel } from './DatasetFieldLabel';

type Props = {
  form: UseFormReturn<DatasetFormValues>;
  index: number;
  fieldId: string;
  fieldIds: string[];
  disabled: boolean;
  onCopyExperimental: (sourceId: string, targetIds: string[]) => void;
};

export function DatasetExperimentalSection({
  form,
  index,
  fieldId,
  fieldIds,
  disabled,
  onCopyExperimental,
}: Props) {
  const path = (key: string) => `datasets.${index}.${key}` as FieldPath<DatasetFormValues>;
  const nlEnabled = Boolean(useWatch({ control: form.control, name: path('nl_tag_mix.enabled') }));
  const triggerEnabled = Boolean(useWatch({ control: form.control, name: path('trigger_clone.enabled') }));

  return (
    <>
      <section className="dataset-experimental-settings">
        <h4>实验规则</h4>
        <div className="dataset-experimental-cards">
          <div className="dataset-rule-card" data-active={nlEnabled || undefined}>
            <header className="dataset-rule-card-head">
              <DatasetFieldLabel htmlFor={path('nl_tag_mix.enabled')} field="nl_tag_mix_enabled" label="NL/Tag 标签混合" />
              <SettingSwitch
                id={path('nl_tag_mix.enabled')}
                aria-label="NL/Tag 标签混合"
                disabled={disabled}
                checked={nlEnabled}
                onCheckedChange={(checked) => form.setValue(path('nl_tag_mix.enabled'), checked, { shouldDirty: true, shouldValidate: true })}
              />
            </header>
            <div className="dataset-rule-card-body">
              <div className="dataset-setting-field">
                <DatasetFieldLabel htmlFor={path('nl_tag_mix.tag_ratio')} field="tag_ratio" label="Tag 占比" />
                <input
                  id={path('nl_tag_mix.tag_ratio')}
                  disabled={disabled}
                  type="number"
                  min="0"
                  max="1"
                  step="0.05"
                  {...form.register(path('nl_tag_mix.tag_ratio'), { valueAsNumber: true })}
                />
                <FieldError form={form} path={path('nl_tag_mix.tag_ratio')} />
              </div>
            </div>
          </div>

          <div className="dataset-rule-card" data-active={triggerEnabled || undefined}>
            <header className="dataset-rule-card-head">
              <DatasetFieldLabel htmlFor={path('trigger_clone.enabled')} field="trigger_clone_enabled" label="触发词图像复制" />
              <SettingSwitch
                id={path('trigger_clone.enabled')}
                aria-label="触发词图像复制"
                disabled={disabled}
                checked={triggerEnabled}
                onCheckedChange={(checked) => form.setValue(path('trigger_clone.enabled'), checked, { shouldDirty: true, shouldValidate: true })}
              />
            </header>
            <div className="dataset-rule-card-body dataset-rule-card-grid-2">
              <div className="dataset-setting-field">
                <DatasetFieldLabel htmlFor={path('trigger_clone.prompt')} field="trigger_clone_prompt" label="触发词" />
                <input
                  id={path('trigger_clone.prompt')}
                  {...form.register(path('trigger_clone.prompt'))}
                  placeholder="my_character_token"
                  disabled={disabled || !triggerEnabled}
                />
                <FieldError form={form} path={path('trigger_clone.prompt')} />
              </div>
              <div className="dataset-setting-field">
                <DatasetFieldLabel htmlFor={path('trigger_clone.num_repeats')} field="trigger_clone_num_repeats" label="复制循环次数" />
                <input
                  id={path('trigger_clone.num_repeats')}
                  type="number"
                  min="1"
                  {...form.register(path('trigger_clone.num_repeats'), { valueAsNumber: true })}
                  disabled={disabled || !triggerEnabled}
                />
                <FieldError form={form} path={path('trigger_clone.num_repeats')} />
              </div>
            </div>
          </div>
        </div>
      </section>

      <ExperimentalScope
        fieldId={fieldId}
        fieldIds={fieldIds}
        disabled={disabled}
        onApply={(targets) => onCopyExperimental(fieldId, targets)}
      />
    </>
  );
}

function ExperimentalScope({
  fieldId,
  fieldIds,
  disabled,
  onApply,
}: {
  fieldId: string;
  fieldIds: string[];
  disabled: boolean;
  onApply: (targets: string[]) => void;
}) {
  const candidates = fieldIds.filter((id) => id !== fieldId);
  const [selected, setSelected] = useState<string[]>([]);

  useEffect(() => {
    setSelected((current) => current.filter((id) => candidates.includes(id)));
  }, [fieldIds.join('|')]);

  if (!candidates.length) return null;
  return (
    <section className="dataset-experimental-scope">
      <h4>实验规则生效范围</h4>
      <div>
        {candidates.map((id) => {
          const targetIndex = fieldIds.indexOf(id);
          return (
            <label className="dataset-checkbox-field" key={id}>
              <SettingSwitch
                aria-label={`子集 ${targetIndex + 1}`}
                disabled={disabled}
                checked={selected.includes(id)}
                onCheckedChange={(checked) => setSelected((current) => (
                  checked ? [...current, id] : current.filter((item) => item !== id)
                ))}
              />
              <span>子集 {targetIndex + 1}</span>
            </label>
          );
        })}
        <button type="button" disabled={disabled || !selected.length} onClick={() => onApply(selected)}>
          应用到所选子集
        </button>
      </div>
    </section>
  );
}

function FieldError({ form, path }: { form: UseFormReturn<DatasetFormValues>; path: FieldPath<DatasetFormValues> }) {
  const error = form.getFieldState(path, form.formState).error;
  return typeof error?.message === 'string' ? <small role="alert">{error.message}</small> : null;
}
