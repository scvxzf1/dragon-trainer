import { describe, expect, it } from 'vitest';

import {
  buildAdvancedRuleBadges,
  detectAdvancedRulesUniformity,
  extractGlobalAdvancedRules,
  hasSubsetSettingsOverride,
} from './datasetAdvancedRules';
import { emptyDatasetForm, emptyDatasetRow } from './datasetForm';

describe('datasetAdvancedRules', () => {
  it('treats uniform subsets matching defaults as global-ready', () => {
    const form = emptyDatasetForm();
    form.datasets.push(emptyDatasetRow(form.defaults));
    expect(detectAdvancedRulesUniformity(form.datasets, form.defaults)).toEqual({
      uniform: true,
      hasOverrides: false,
      diffReasons: [],
    });
  });

  it('detects settings override, mask mismatch, and experimental mismatch across subsets', () => {
    const form = emptyDatasetForm();
    const second = emptyDatasetRow(form.defaults);
    second.settings.resolution = 512;
    second.mask_mode = 'external';
    second.mask_dir = 'masks/b';
    second.nl_tag_mix.enabled = true;
    form.datasets.push(second);

    const result = detectAdvancedRulesUniformity(form.datasets, form.defaults);
    expect(result.uniform).toBe(false);
    expect(result.hasOverrides).toBe(true);
    expect(result.diffReasons).toEqual([
      '存在子集参数覆写',
      '各子集蒙版配置不同',
      '各子集实验规则不同',
    ]);
    expect(hasSubsetSettingsOverride(second.settings, form.defaults)).toBe(true);
  });

  it('ignores edit_role=before rows when extracting and checking rules', () => {
    const form = emptyDatasetForm();
    form.datasets = [
      { ...emptyDatasetRow(form.defaults), edit_role: 'before', mask_mode: 'none' },
      { ...emptyDatasetRow(form.defaults), edit_role: 'after', mask_mode: 'embedded' },
    ];
    expect(detectAdvancedRulesUniformity(form.datasets, form.defaults).uniform).toBe(true);
    expect(extractGlobalAdvancedRules(form.datasets).mask_mode).toBe('embedded');
  });

  it('formats concise advanced rule badges', () => {
    const form = emptyDatasetForm();
    form.datasets[0].mask_mode = 'external';
    form.datasets[0].nl_tag_mix = { enabled: true, tag_ratio: 0.6 };
    form.datasets[0].trigger_clone = { enabled: true, prompt: 'hero', num_repeats: 2 };
    expect(buildAdvancedRuleBadges(form.datasets[0], form.defaults)).toEqual([
      '外部蒙版',
      'NL/Tag 0.6',
      '触发词: hero',
    ]);
  });
});
