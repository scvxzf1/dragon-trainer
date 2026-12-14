import { useEffect, useMemo, useState } from "react";
import type { BaseQuantFormatCatalog, QuantizeFormat, SuggestOutputResponse } from "./api";
import {
  ADVANCED_PARAM_LABELS,
  ALLOWED_PARAM_KEYS,
  coerceParams,
  describeSourceKinds,
  formatBytes,
  isPresetActive,
} from "./quantizeHelpers";

export type QuantizeDraft = {
  format: QuantizeFormat;
  family: string;
  source: string;
  output: string;
  auto_verify: boolean;
  params: Record<string, unknown>;
};

type SavedModelItem = {
  id: string;
  name: string;
  model_family: string;
  pretrained_model_name_or_path: string;
};

type Props = {
  formats: BaseQuantFormatCatalog[];
  families: { id: string; label: string }[];
  configs: SavedModelItem[];
  gpuBusy: boolean;
  busyReason: string | null;
  running: boolean;
  busy: boolean;
  stopPending: boolean;
  suggestPending: boolean;
  suggestion: SuggestOutputResponse | null;
  onClearSuggestion: () => void;
  onSuggest: (draft: QuantizeDraft) => void;
  onPlan: (draft: QuantizeDraft) => void;
  onStart: (draft: QuantizeDraft) => void;
  onVerify: (draft: QuantizeDraft) => void;
  onStop: () => void;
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

export function QuantizeForm({
  formats,
  families,
  configs,
  gpuBusy,
  busyReason,
  running,
  busy,
  stopPending,
  suggestPending,
  suggestion,
  onClearSuggestion,
  onSuggest,
  onPlan,
  onStart,
  onVerify,
  onStop,
}: Props) {
  const [format, setFormat] = useState<QuantizeFormat>(formats[0]?.id || "qtip_1mad");
  const spec = formats.find((item) => item.id === format) || formats[0];
  const availableFamilies = families.filter((item) =>
    spec?.supported_families.includes(item.id),
  );
  const [family, setFamily] = useState(availableFamilies[0]?.id || "");
  const [source, setSource] = useState("");
  const [output, setOutput] = useState("");
  const [autoVerify, setAutoVerify] = useState(true);
  const [params, setParams] = useState<Record<string, unknown>>({});

  const capabilities = spec?.family_capabilities[family];
  const policies = useMemo(() => capabilities?.policies ?? [], [capabilities]);
  const presets = (spec?.presets || []).filter(
    (preset) => !preset.supported_families || preset.supported_families.includes(family),
  );
  const draft = useMemo<QuantizeDraft>(
    () => ({
      format,
      family,
      source: source.trim(),
      output: output.trim(),
      auto_verify: autoVerify,
      params: coerceParams(format, params),
    }),
    [format, family, source, output, autoVerify, params],
  );

  useEffect(() => {
    if (!availableFamilies.some((item) => item.id === family)) {
      setFamily(availableFamilies[0]?.id || "");
    }
  }, [availableFamilies, family]);

  useEffect(() => {
    const defaults = spec?.defaults || {};
    setParams((current) => {
      const allowed = ALLOWED_PARAM_KEYS[format];
      const kept: Record<string, unknown> = {};
      for (const [key, value] of Object.entries(current)) {
        if (allowed.has(key)) kept[key] = value;
      }
      const next: Record<string, unknown> = { ...defaults, ...kept };
      if (format === "mixed_nf4" && policies.length && !policies.includes(String(next.policy ?? ""))) {
        next.policy = policies[0];
      }
      const same =
        Object.keys(current).length === Object.keys(next).length &&
        Object.keys(next).every((key) => Object.is(current[key], next[key]));
      return same ? current : next;
    });
  }, [format, spec, policies]);

  useEffect(() => {
    if (suggestion?.output) setOutput(suggestion.output);
  }, [suggestion]);

  const updateParam = (key: string, value: unknown) => {
    setParams((current) => ({ ...current, [key]: value }));
  };

  const applySavedModel = (configId: string) => {
    const config = configs.find((item) => item.id === configId);
    if (!config) return;
    if (!spec?.supported_families.includes(config.model_family)) {
      const matched = formats.find((item) => item.supported_families.includes(config.model_family));
      if (matched) setFormat(matched.id);
    }
    setFamily(config.model_family);
    setSource(config.pretrained_model_name_or_path);
    onClearSuggestion();
  };

  const renderField = (key: string, label: string, options?: unknown[]) => (
    <label className="tool-field" key={key}>
      {label}
      {options ? (
        <select
          value={key === "L" && params[key] == null ? "auto" : String(params[key] ?? "")}
          onChange={(event) => updateParam(key, event.target.value)}
        >
          {options.map((option) => (
            <option key={String(option)} value={String(option)}>
              {String(option)}
            </option>
          ))}
        </select>
      ) : (
        <input
          value={String(params[key] ?? "")}
          onChange={(event) => updateParam(key, event.target.value)}
        />
      )}
    </label>
  );

  const encoderMode = String(params.encoder_mode || "base");
  const needsHessian =
    format === "qtip_1mad" && (encoderMode === "diag_h" || encoderMode === "block_ldlq");
  const mixedPolicy = String(params.policy || "main-mlp");
  const advancedKeys =
    format === "qtip_1mad"
      ? QTIP_ADVANCED_KEYS
      : mixedPolicy === "aqlora"
        ? (["aqlora_scope", "aqlora_metric", "aqlora_budget_mode", "threads"] as const)
        : (["threads"] as const);
  const usingGpu = params.score_device === "cuda" || params.quantize_device === "cuda";

  return (
    <form
      className="tool-section"
      data-tour="base-quantize-form"
      onSubmit={(event) => {
        event.preventDefault();
        if (!busy) onStart(draft);
      }}
    >
      <h2>量化配置</h2>
      <div className="bq-form-grid">
        <label className="tool-field tool-field-wide">
          已保存模型快速填入
          <select value="" onChange={(event) => applySavedModel(event.target.value)}>
            <option value="">选择模型配置</option>
            {configs
              .filter((item) => item.pretrained_model_name_or_path)
              .map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name} · {item.model_family}
                </option>
              ))}
          </select>
        </label>

        <label className="tool-field">
          量化格式
          <select
            value={format}
            onChange={(event) => {
              setFormat(event.target.value as QuantizeFormat);
              onClearSuggestion();
            }}
          >
            {formats.map((item) => (
              <option key={item.id} value={item.id}>
                {item.label}
              </option>
            ))}
          </select>
        </label>

        <label className="tool-field">
          模型族
          <select
            value={family}
            onChange={(event) => {
              setFamily(event.target.value);
              onClearSuggestion();
            }}
            required
          >
            {availableFamilies.map((item) => (
              <option key={item.id} value={item.id}>
                {item.label}
              </option>
            ))}
          </select>
        </label>

        <label className="tool-field tool-field-wide">
          DiT 源路径
          <input
            value={source}
            onChange={(event) => {
              setSource(event.target.value);
              onClearSuggestion();
            }}
            required
          />
        </label>
      </div>

      <p className="bq-hint">{describeSourceKinds(capabilities?.source_kinds)}</p>

      {presets.length > 0 && (
        <div className="bq-presets" aria-label="量化预设">
          {presets.map((preset) => (
            <button
              type="button"
              key={preset.id}
              title={preset.description}
              aria-pressed={isPresetActive(preset.params, params)}
              onClick={() => setParams((current) => ({ ...current, ...preset.params }))}
            >
              {preset.label}
            </button>
          ))}
        </div>
      )}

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
            {needsHessian && (
              <label className="tool-field bq-required">
                Hessian 目录（必填）
                <input
                  value={String(params.hessian_dir || "")}
                  onChange={(event) => updateParam("hessian_dir", event.target.value)}
                  required
                />
              </label>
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
        <div className="bq-form-grid">
          {advancedKeys.map((key) =>
            renderField(key, ADVANCED_PARAM_LABELS[key] || key, spec?.options[OPTION_KEYS[key]]),
          )}
        </div>
      </details>

      <h3>设备与输出</h3>
      <div className="bq-form-grid">
        {renderField("score_device", "评分设备", spec?.options.devices || ["cpu", "cuda"])}
        {renderField("quantize_device", "量化设备", spec?.options.devices || ["cpu", "cuda"])}
        <label className="tool-field tool-field-wide">
          输出路径
          <span className="bq-output">
            <input
              value={output}
              onChange={(event) => setOutput(event.target.value)}
              required
            />
            <button
              type="button"
              disabled={!source.trim() || busy || suggestPending}
              onClick={() => onSuggest(draft)}
            >
              自动建议路径
            </button>
          </span>
        </label>
      </div>

      {gpuBusy && usingGpu && (
        <p className="bq-warning" role="alert">
          GPU 正忙：{busyReason || "其他任务正在使用 GPU"}
        </p>
      )}

      {suggestion && (
        <p className="tool-muted">
          预计 {formatBytes(suggestion.estimated_bytes)} / 可用 {formatBytes(suggestion.free_bytes)}
          {suggestion.enough_space ? " · 空间充足" : " · 空间不足"}
          {suggestion.exists && <strong className="bq-overwrite">目标已存在</strong>}
        </p>
      )}

      <label className="bq-check">
        <input
          type="checkbox"
          checked={autoVerify}
          onChange={(event) => setAutoVerify(event.target.checked)}
        />
        转换完成后自动校验
      </label>

      <div className="tool-row bq-actions">
        <button type="button" disabled={!source.trim() || busy} onClick={() => onPlan(draft)}>
          预估分层 (Plan)
        </button>
        <button
          type="submit"
          disabled={!source.trim() || !output.trim() || busy || (needsHessian && !String(params.hessian_dir || "").trim())}
        >
          开始量化
        </button>
        <button type="button" disabled={!output.trim() || busy} onClick={() => onVerify(draft)}>
          仅校验输出 (Verify)
        </button>
        {running && (
          <button type="button" disabled={stopPending} onClick={onStop}>
            停止任务
          </button>
        )}
      </div>
    </form>
  );
}
