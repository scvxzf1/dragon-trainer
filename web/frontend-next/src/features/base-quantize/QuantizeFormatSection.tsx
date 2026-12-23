import { Info } from "lucide-react";
import type { BaseQuantFormatCatalog, QuantizeFormat } from "./api";
import { BaseQuantFieldHelp, QuantizeField } from "./BaseQuantFieldHelp";
import type { BaseQuantHelpKey } from "./baseQuantHelp";
import { ADVANCED_PARAM_LABELS, isPresetActive } from "./quantizeHelpers";

type Props = {
  format: QuantizeFormat;
  formats: BaseQuantFormatCatalog[];
  spec: BaseQuantFormatCatalog;
  scopes: unknown[];
  family: string;
  params: Record<string, unknown>;
  onFormat: (format: QuantizeFormat) => void;
  onPatch: (patch: Record<string, unknown>) => void;
};

const L_OPTIONS = ["auto", ...Array.from({ length: 11 }, (_, index) => index + 2)];
const QTIP_ADVANCED_KEYS = [
  "aqlora_scope",
  "aqlora_metric",
  "aqlora_budget_mode",
  "alpha_attn",
  "score_quant_format",
  "seq_len",
  "seed",
  "scale_refit_iters",
  "hessian_damp",
  "cache_dir",
] as const;

const OPTION_KEYS: Record<string, string> = {
  aqlora_scope: "aqlora_scopes",
  aqlora_metric: "aqlora_metrics",
  aqlora_budget_mode: "aqlora_budget_modes",
  score_quant_format: "score_quant_formats",
};

function describeFormatDecision(format: QuantizeFormat, params: Record<string, unknown>) {
  if (format === "qtip_1mad") {
    const bits = Number(params.bits ?? 4);
    const mode = String(params.encoder_mode || "base");
    const calibration = mode === "diag_h" || mode === "block_ldlq"
      ? "请在步骤 3 指定与源模型和编码模式匹配的 Hessian 目录。"
      : "可先预估分层，核对保留层和有效位宽。";
    return {
      tone: bits === 2 ? "warning" : "info",
      title: `QTIP · ${bits}-bit · ${mode}`,
      body: calibration,
    };
  }
  if (params.policy === "aqlora") {
    return {
      tone: "info",
      title: "Mixed NF4 · AQLoRA",
      body: "按所选指标计算量化误差。保留比例的含义取决于预算口径，可先预估分层查看实际保留清单。",
    };
  }
  if (params.policy === "all-linear") {
    return {
      tone: "warning",
      title: "Mixed NF4 · All-Linear",
      body: "量化全部受支持的线性层，包括注意力投影。",
    };
  }
  return {
    tone: "info",
    title: "Mixed NF4 · Main-MLP",
    body: "仅量化主干 MLP 线性层，注意力层保留 BF16。",
  };
}

export function QuantizeFormatSection({
  format, formats, spec, family, scopes, params, onFormat, onPatch,
}: Props) {
  const capabilities = spec?.family_capabilities[family];
  const policies = capabilities?.policies ?? [];
  const presets = (spec?.presets || []).filter(
    (preset) => !preset.supported_families || preset.supported_families.includes(family),
  );
  const renderField = (key: string, label: string, options?: unknown[]) => {
    const fieldId = `bq-${key}`;
    return (
      <QuantizeField id={fieldId} label={label} helpKey={key as BaseQuantHelpKey} key={key}>
        {options ? (
          <select
            id={fieldId}
            value={key === "L" && params[key] == null ? "auto" : String(params[key] ?? "")}
            onChange={(event) => onPatch({ [key]: event.target.value })}
          >
            {options.map((option) => (
              <option key={String(option)} value={String(option)}>
                {String(option)}
              </option>
            ))}
          </select>
        ) : (
          <input
            id={fieldId}
            value={String(params[key] ?? "")}
            onChange={(event) => onPatch({ [key]: event.target.value })}
          />
        )}
      </QuantizeField>
    );
  };

  const mixedPolicy = String(params.policy || "main-mlp");
  const advancedKeys =
    format === "qtip_1mad"
      ? QTIP_ADVANCED_KEYS
      : mixedPolicy === "aqlora"
        ? (["aqlora_scope", "aqlora_metric", "aqlora_budget_mode"] as const)
        : ([] as const);
  const decision = describeFormatDecision(format, params);

  return (
    <section className="bq-group bq-step" aria-label="步骤二：选择量化格式与预设">
      <div className="tool-step-head">
        <div className="tool-step-title-group">
          <span className="tool-step-index" aria-hidden="true">2</span>
          <div className="tool-step-copy">
            <h3>选择量化格式与预设</h3>
            <p>先定格式与快捷预设，再按需微调位宽、编码模式或 AQLoRA 敏感层保留比例</p>
          </div>
        </div>
        <span className="tool-pill" data-tone="info">
          {spec?.label || format}
        </span>
      </div>

      <div className="bq-form-grid">
        <QuantizeField
          id="bq-format"
          label="量化格式"
          helpKey="format"
          className="tool-field tool-field-wide"
        >
          <select
            id="bq-format"
            value={format}
            onChange={(event) => onFormat(event.target.value as QuantizeFormat)}
          >
            {formats.map((item) => (
              <option key={item.id} value={item.id}>
                {item.label}
              </option>
            ))}
          </select>
        </QuantizeField>
      </div>

      {presets.length > 0 && (
        <div className="bq-presets-wrap">
          <div className="bq-field-label">
            <span className="bq-section-label">快捷预设</span>
            <BaseQuantFieldHelp field="presets" label="快捷预设" />
          </div>
          <div className="bq-presets" aria-label="量化预设">
            {presets.map((preset) => (
              <button
                type="button"
                key={preset.id}
                title={preset.description}
                aria-pressed={isPresetActive(preset.params, params)}
                onClick={() => onPatch(preset.params)}
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="tool-callout" data-tone={decision.tone}>
        <span className="tool-callout-title">
          <Info size={14} aria-hidden="true" />
          {decision.title}
        </span>
        <p className="tool-callout-body">{decision.body}</p>
      </div>

      <div className="bq-form-grid">
        {format === "qtip_1mad" ? (
          <>
            {renderField("bits", "位宽", spec?.options.bits || [4, 3, 2])}
            {renderField("L", "分层 L", L_OPTIONS)}
            {renderField(
              "encoder_mode",
              "编码模式",
              spec?.options.encoder_modes || ["base", "scale_refit", "diag_h", "block_ldlq"],
            )}
            {renderField("keep_bf16_ratio", "保留 BF16 比例")}
          </>
        ) : (
          <>
            {renderField("policy", "量化策略", policies)}
            {mixedPolicy === "aqlora" && renderField("keep_bf16_ratio", "保留 BF16 比例")}
          </>
        )}
      </div>

      <details className="bq-advanced">
        <summary>高级参数</summary>
        {advancedKeys.length > 0 ? (
          <div className="bq-form-grid">
            {advancedKeys.map((key) =>
              renderField(
                key,
                ADVANCED_PARAM_LABELS[key] || key,
                key === "aqlora_scope" ? scopes : spec?.options[OPTION_KEYS[key]],
              ),
            )}
          </div>
        ) : (
          <p className="bq-resource-note">
            当前策略暂无额外高级参数；CPU 线程与算子间线程可在下方「CPU 量化资源」调节。
          </p>
        )}
      </details>
    </section>
  );
}
