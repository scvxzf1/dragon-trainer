import type { UseFormReturn } from 'react-hook-form';

import type { DatasetFormValues, DatasetSettingsValues } from './datasetForm';
import type { DatasetMaskMode } from './datasetMask';

export type AdvancedRulesMode = 'per_subset' | 'global';

export type GlobalAdvancedRules = {
  mask_mode: DatasetMaskMode;
  mask_dir: string;
  nl_tag_mix: DatasetFormValues['datasets'][number]['nl_tag_mix'];
  trigger_clone: DatasetFormValues['datasets'][number]['trigger_clone'];
};

export const MASK_BADGE_LABELS: Record<string, string> = {
  external: '外部蒙版',
  embedded: 'Alpha 蒙版',
  auto: '自动蒙版',
};

export const DATASET_SETTINGS_KEYS = [
  'resolution',
  'batch_size',
  'prior_loss_weight',
  'enable_bucket',
  'min_bucket_reso',
  'max_bucket_reso',
  'bucket_reso_steps',
  'bucket_no_upscale',
  'validation_split',
  'validation_split_num',
  'validation_seed',
  'caption_extension',
  'keep_tokens',
  'keep_tokens_separator',
  'prefer_json_caption',
  'caption_source_mode',
] as const;

export type DatasetSettingKey = typeof DATASET_SETTINGS_KEYS[number];

export function isConfigurableSubset(
  row: Pick<DatasetFormValues['datasets'][number], 'edit_role'> | undefined,
): boolean {
  return Boolean(row) && row?.edit_role !== 'before';
}

export function pickSubsetSettings(source: DatasetSettingsValues): DatasetSettingsValues {
  const next: Record<string, unknown> = {};
  for (const key of DATASET_SETTINGS_KEYS) {
    next[key] = source[key];
  }
  return next as DatasetSettingsValues;
}

export function hasSubsetSettingsOverride(
  settings: DatasetSettingsValues | undefined,
  defaults: DatasetSettingsValues | undefined,
): boolean {
  if (!settings || !defaults) return false;
  return DATASET_SETTINGS_KEYS.some((key) => settings[key] !== defaults[key]);
}

function sameMaskRules(
  a: DatasetFormValues['datasets'][number],
  b: DatasetFormValues['datasets'][number],
): boolean {
  if (a.mask_mode !== b.mask_mode) return false;
  if (a.mask_mode !== 'external') return true;
  return (a.mask_dir || '').trim() === (b.mask_dir || '').trim();
}

function sameExperimentalRules(
  a: DatasetFormValues['datasets'][number],
  b: DatasetFormValues['datasets'][number],
): boolean {
  const nlSame = Boolean(a.nl_tag_mix?.enabled) === Boolean(b.nl_tag_mix?.enabled)
    && (!a.nl_tag_mix?.enabled || a.nl_tag_mix?.tag_ratio === b.nl_tag_mix?.tag_ratio);
  const triggerSame = Boolean(a.trigger_clone?.enabled) === Boolean(b.trigger_clone?.enabled)
    && (
      !a.trigger_clone?.enabled
      || (
        (a.trigger_clone?.prompt || '').trim() === (b.trigger_clone?.prompt || '').trim()
        && a.trigger_clone?.num_repeats === b.trigger_clone?.num_repeats
      )
    );
  return nlSame && triggerSame;
}

export function detectAdvancedRulesUniformity(
  rows: DatasetFormValues['datasets'],
  defaults: DatasetFormValues['defaults'],
): { uniform: boolean; hasOverrides: boolean; diffReasons: string[] } {
  const configurable = rows.filter(isConfigurableSubset);
  const hasOverrides = configurable.some((row) => hasSubsetSettingsOverride(row.settings, defaults));
  const diffReasons: string[] = [];
  if (hasOverrides) diffReasons.push('存在子集参数覆写');
  if (configurable.length > 1) {
    const first = configurable[0];
    if (configurable.slice(1).some((row) => !sameMaskRules(first, row))) {
      diffReasons.push('各子集蒙版配置不同');
    }
    if (configurable.slice(1).some((row) => !sameExperimentalRules(first, row))) {
      diffReasons.push('各子集实验规则不同');
    }
  }
  return {
    uniform: diffReasons.length === 0,
    hasOverrides,
    diffReasons,
  };
}

export function extractGlobalAdvancedRules(
  rows: DatasetFormValues['datasets'],
): GlobalAdvancedRules {
  const first = rows.find(isConfigurableSubset);
  if (!first) {
    return {
      mask_mode: 'auto',
      mask_dir: '',
      nl_tag_mix: { enabled: false, tag_ratio: 0.7 },
      trigger_clone: { enabled: false, prompt: '', num_repeats: 1 },
    };
  }
  return {
    mask_mode: first.mask_mode,
    mask_dir: first.mask_dir || '',
    nl_tag_mix: { ...first.nl_tag_mix },
    trigger_clone: { ...first.trigger_clone },
  };
}

export function buildAdvancedRuleBadges(
  row: Pick<DatasetFormValues['datasets'][number], 'mask_mode' | 'nl_tag_mix' | 'trigger_clone' | 'settings'> | undefined,
  defaults: DatasetFormValues['defaults'] | undefined,
  options: { includeOverrides?: boolean } = {},
): string[] {
  if (!row) return [];
  const badges: string[] = [];
  if (row.mask_mode && row.mask_mode !== 'none') {
    badges.push(MASK_BADGE_LABELS[row.mask_mode] || '蒙版已开启');
  }
  if (row.nl_tag_mix?.enabled) {
    badges.push(`NL/Tag ${row.nl_tag_mix.tag_ratio}`);
  }
  if (row.trigger_clone?.enabled) {
    badges.push(row.trigger_clone.prompt?.trim() ? `触发词: ${row.trigger_clone.prompt.trim()}` : '触发词克隆');
  }
  if (options.includeOverrides !== false && hasSubsetSettingsOverride(row.settings, defaults)) {
    badges.push('子集参数覆写');
  }
  return badges;
}

export function applyGlobalAdvancedRulesToForm(
  form: UseFormReturn<DatasetFormValues>,
  rules: GlobalAdvancedRules,
  options: { syncDefaults?: boolean; markDirty?: boolean } = {},
) {
  const rows = form.getValues('datasets');
  const defaults = form.getValues('defaults');
  const shouldDirty = options.markDirty !== false;
  const setOpts = { shouldDirty, shouldValidate: true } as const;
  rows.forEach((row, index) => {
    if (!isConfigurableSubset(row)) return;
    form.setValue(`datasets.${index}.mask_mode`, rules.mask_mode, setOpts);
    form.setValue(`datasets.${index}.mask_dir`, rules.mask_mode === 'external' ? rules.mask_dir : '', setOpts);
    form.setValue(`datasets.${index}.nl_tag_mix`, { ...rules.nl_tag_mix }, setOpts);
    form.setValue(`datasets.${index}.trigger_clone`, { ...rules.trigger_clone }, setOpts);
    if (options.syncDefaults) {
      const current = form.getValues(`datasets.${index}.settings`);
      form.setValue(`datasets.${index}.settings`, { ...current, ...pickSubsetSettings(defaults) }, setOpts);
    }
  });
}

export function syncDefaultsToFollowingSubsets(
  form: UseFormReturn<DatasetFormValues>,
  previousDefaults: DatasetSettingsValues,
  nextDefaults: DatasetSettingsValues,
  forceAll = false,
): DatasetSettingsValues {
  const rows = form.getValues('datasets');
  const nextTracked: Record<string, unknown> = { ...previousDefaults };
  const changedKeys = DATASET_SETTINGS_KEYS.filter((key) => {
    const nextVal = nextDefaults[key];
    if (typeof nextVal === 'number' && !Number.isFinite(nextVal)) return false;
    nextTracked[key] = nextVal;
    return !Object.is(previousDefaults[key], nextVal);
  });
  if (!changedKeys.length) return nextTracked as DatasetSettingsValues;
  rows.forEach((row, index) => {
    if (!isConfigurableSubset(row)) return;
    changedKeys.forEach((key) => {
      if (forceAll || Object.is(row.settings[key], previousDefaults[key])) {
        form.setValue(`datasets.${index}.settings.${key}`, nextDefaults[key], {
          shouldDirty: true,
          shouldValidate: false,
        });
      }
    });
  });
  return nextTracked as DatasetSettingsValues;
}
