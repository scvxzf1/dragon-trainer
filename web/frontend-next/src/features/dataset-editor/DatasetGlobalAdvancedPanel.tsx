import { useState } from 'react';
import { ChevronDown, ChevronRight, RotateCcw } from 'lucide-react';
import { useWatch, type UseFormReturn } from 'react-hook-form';

import { SettingSwitch } from '../../components/SettingSwitch';
import {
  applyGlobalAdvancedRulesToForm,
  buildAdvancedRuleBadges,
  detectAdvancedRulesUniformity,
  extractGlobalAdvancedRules,
  isConfigurableSubset,
  type GlobalAdvancedRules,
} from './datasetAdvancedRules';
import type { DatasetFormValues } from './datasetForm';
import type { DatasetMaskMode } from './datasetMask';
import { DatasetFieldLabel } from './DatasetFieldLabel';

type Props = {
  form: UseFormReturn<DatasetFormValues>;
  disabled: boolean;
};

export function DatasetGlobalAdvancedPanel({ form, disabled }: Props) {
  const [open, setOpen] = useState(true);
  const rows = useWatch({ control: form.control, name: 'datasets' }) || [];
  const defaults = useWatch({ control: form.control, name: 'defaults' });
  const configurableCount = rows.filter(isConfigurableSubset).length;
  const rules = extractGlobalAdvancedRules(rows);
  const { hasOverrides } = detectAdvancedRulesUniformity(rows, defaults);
  const badges = buildAdvancedRuleBadges(
    { ...rules, settings: defaults },
    defaults,
    { includeOverrides: false },
  );

  function updateRules(patch: Partial<GlobalAdvancedRules>, syncDefaults = false) {
    const next: GlobalAdvancedRules = {
      mask_mode: patch.mask_mode ?? rules.mask_mode,
      mask_dir: patch.mask_dir ?? rules.mask_dir,
      nl_tag_mix: patch.nl_tag_mix ?? rules.nl_tag_mix,
      trigger_clone: patch.trigger_clone ?? rules.trigger_clone,
    };
    applyGlobalAdvancedRulesToForm(form, next, { syncDefaults });
  }

  const maskDirMissing = rules.mask_mode === 'external' && !rules.mask_dir.trim();
  const triggerPromptMissing = rules.trigger_clone.enabled && !rules.trigger_clone.prompt.trim();

  return (
    <section
      className="dataset-global-advanced"
      aria-label="全局高级规则"
      data-collapsed={!open || undefined}
    >
      <div className="dataset-global-advanced-head">
        <button
          type="button"
          className="dataset-defaults-toggle"
          aria-expanded={open}
          onClick={() => setOpen((prev) => !prev)}
        >
          {open ? <ChevronDown size={15} aria-hidden="true" /> : <ChevronRight size={15} aria-hidden="true" />}
          <strong>全局高级规则</strong>
          <span className="dataset-global-scope-pill">同步全部 {configurableCount} 个子集</span>
        </button>
        <span className="dataset-advanced-badges">
          {badges.length > 0
            ? badges.map((badge) => <em key={badge}>{badge}</em>)
            : <small>当前无额外规则</small>}
        </span>
      </div>

      {open && (
        <div className="dataset-global-advanced-body">
          <div className="dataset-global-advanced-grid">
            <section className="dataset-settings-group dataset-mask-settings">
              <h4>蒙版（全局）</h4>
              <div className="dataset-global-mask-fields">
                <div className="dataset-setting-field">
                  <DatasetFieldLabel htmlFor="global-mask-mode" field="mask_mode" label="蒙版模式" />
                  <select
                    id="global-mask-mode"
                    disabled={disabled}
                    value={rules.mask_mode}
                    onChange={(event) => updateRules({ mask_mode: event.target.value as DatasetMaskMode })}
                  >
                    <option value="none">不使用蒙版</option>
                    <option value="external">外部蒙版目录</option>
                    <option value="embedded">图像 Alpha</option>
                    <option value="auto">兼容自动发现</option>
                  </select>
                </div>
                <div className="dataset-setting-field">
                  <DatasetFieldLabel htmlFor="global-mask-dir" field="mask_dir" label="外部蒙版目录" />
                  <input
                    id="global-mask-dir"
                    disabled={disabled || rules.mask_mode !== 'external'}
                    value={rules.mask_dir}
                    placeholder="post_image_dataset/masks"
                    aria-invalid={maskDirMissing || undefined}
                    onChange={(event) => updateRules({ mask_dir: event.target.value })}
                  />
                  {maskDirMissing && <small role="alert">使用外部蒙版时必须填写蒙版目录</small>}
                </div>
              </div>
            </section>

            <section className="dataset-settings-group dataset-global-experimental">
              <h4>实验规则（全局）</h4>
              <div className="dataset-experimental-cards">
                <div className="dataset-rule-card" data-active={rules.nl_tag_mix.enabled || undefined}>
                  <header className="dataset-rule-card-head">
                    <DatasetFieldLabel htmlFor="global-nl-tag-enabled" field="nl_tag_mix_enabled" label="NL/Tag 标签混合" />
                    <SettingSwitch
                      id="global-nl-tag-enabled"
                      aria-label="全局 NL/Tag 标签混合"
                      disabled={disabled}
                      checked={Boolean(rules.nl_tag_mix.enabled)}
                      onCheckedChange={(checked) => updateRules({
                        nl_tag_mix: { ...rules.nl_tag_mix, enabled: checked },
                      })}
                    />
                  </header>
                  <div className="dataset-rule-card-body">
                    <div className="dataset-setting-field">
                      <DatasetFieldLabel htmlFor="global-nl-tag-ratio" field="tag_ratio" label="Tag 占比" />
                      <input
                        id="global-nl-tag-ratio"
                        type="number"
                        min="0"
                        max="1"
                        step="0.05"
                        disabled={disabled}
                        value={rules.nl_tag_mix.tag_ratio}
                        onChange={(event) => {
                          const value = Number(event.target.value);
                          if (Number.isFinite(value)) {
                            updateRules({ nl_tag_mix: { ...rules.nl_tag_mix, tag_ratio: value } });
                          }
                        }}
                      />
                    </div>
                  </div>
                </div>

                <div className="dataset-rule-card" data-active={rules.trigger_clone.enabled || undefined}>
                  <header className="dataset-rule-card-head">
                    <DatasetFieldLabel htmlFor="global-trigger-enabled" field="trigger_clone_enabled" label="触发词图像复制" />
                    <SettingSwitch
                      id="global-trigger-enabled"
                      aria-label="全局触发词图像复制"
                      disabled={disabled}
                      checked={Boolean(rules.trigger_clone.enabled)}
                      onCheckedChange={(checked) => updateRules({
                        trigger_clone: { ...rules.trigger_clone, enabled: checked },
                      })}
                    />
                  </header>
                  <div className="dataset-rule-card-body dataset-rule-card-grid-2">
                    <div className="dataset-setting-field">
                      <DatasetFieldLabel htmlFor="global-trigger-prompt" field="trigger_clone_prompt" label="触发词" />
                      <input
                        id="global-trigger-prompt"
                        disabled={disabled || !rules.trigger_clone.enabled}
                        value={rules.trigger_clone.prompt}
                        placeholder="my_character_token"
                        aria-invalid={triggerPromptMissing || undefined}
                        onChange={(event) => updateRules({
                          trigger_clone: { ...rules.trigger_clone, prompt: event.target.value },
                        })}
                      />
                      {triggerPromptMissing && <small role="alert">启用触发词复制后必须填写触发词</small>}
                    </div>
                    <div className="dataset-setting-field">
                      <DatasetFieldLabel htmlFor="global-trigger-repeats" field="trigger_clone_num_repeats" label="复制循环次数" />
                      <input
                        id="global-trigger-repeats"
                        type="number"
                        min="1"
                        disabled={disabled || !rules.trigger_clone.enabled}
                        value={rules.trigger_clone.num_repeats}
                        onChange={(event) => {
                          const value = Number(event.target.value);
                          if (Number.isFinite(value) && value >= 1) {
                            updateRules({ trigger_clone: { ...rules.trigger_clone, num_repeats: Math.floor(value) } });
                          }
                        }}
                      />
                    </div>
                  </div>
                </div>
              </div>
            </section>
          </div>

          <div className="dataset-global-inherit-bar">
            <span>
              {hasOverrides
                ? '部分子集仍有独立参数覆写，点击右侧可统一回归上方默认训练参数。'
                : '所有子集的参数均自动继承上方「默认训练参数」，修改默认参数将同步生效。'}
            </span>
            {hasOverrides && (
              <button
                type="button"
                className="dataset-reset-overrides-btn"
                disabled={disabled}
                onClick={() => updateRules({}, true)}
              >
                <RotateCcw size={13} aria-hidden="true" />
                全部重置为默认参数
              </button>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
