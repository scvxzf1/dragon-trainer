import { useEffect, useMemo, useState } from "react";
import type {
  BaseQuantFormatCatalog,
  CollectHessianRequest,
  CpuPriority,
  QuantizeFormat,
  SuggestHessianResponse,
  SuggestOutputResponse,
} from "./api";
import { BaseQuantFieldHelp, QuantizeField } from "./BaseQuantFieldHelp";
import type { BaseQuantHelpKey } from "./baseQuantHelp";
import { QuantizeDeviceSection } from "./QuantizeDeviceSection";
import { QuantizeHessianPanel } from "./QuantizeHessianPanel";
import {
  ADVANCED_PARAM_LABELS,
  ALLOWED_PARAM_KEYS,
  coerceParams,
  describeSourceKinds,
  isPresetActive,
  type QuantizeGpuDevice,
} from "./quantizeHelpers";

export type QuantizeDraft = {
  format: QuantizeFormat;
  family: string;
  source: string;
  output: string;
  auto_verify: boolean;
  gpu_index: number | null;
  cpu_priority: CpuPriority;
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
  gpus: QuantizeGpuDevice[];
  gpuLoading: boolean;
  gpuError: string | null;
  gpuStale: boolean;
  selectedGpuIndex: number | null;
  onSelectGpu: (index: number) => void;
  onRefreshGpus: () => void;
  logicalCores: number;
  gpuBusy: boolean;
  busyReason: string | null;
  running: boolean;
  busy: boolean;
  stopPending: boolean;
  suggestPending: boolean;
  suggestion: SuggestOutputResponse | null;
  hessianSuggestPending: boolean;
  hessianSuggestion: SuggestHessianResponse | null;
  onClearSuggestion: () => void;
  onSuggest: (draft: QuantizeDraft) => void;
  onSuggestHessian: (payload: { family: string; source: string; mode: "diag_h" | "block_ldlq"; module_filter?: string }) => void;
  onCollectHessian: (payload: CollectHessianRequest) => void;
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

export function QuantizeForm(props: Props) {
  const {
    formats, families, configs, gpus, gpuLoading, gpuError, gpuStale,
    selectedGpuIndex, onSelectGpu, onRefreshGpus, logicalCores, gpuBusy, busyReason,
    running, busy, stopPending, suggestPending, suggestion,
    hessianSuggestPending, hessianSuggestion,
    onClearSuggestion, onSuggest, onSuggestHessian, onCollectHessian, onPlan, onStart, onVerify, onStop,
  } = props;

  const [format, setFormat] = useState<QuantizeFormat>(formats[0]?.id || "qtip_1mad");
  const spec = formats.find((item) => item.id === format) || formats[0];
  const availableFamilies = families.filter((item) => spec?.supported_families.includes(item.id));
  const [family, setFamily] = useState(availableFamilies[0]?.id || "");
  const [source, setSource] = useState("");
  const [output, setOutput] = useState("");
  const [autoVerify, setAutoVerify] = useState(true);
  const [cpuPriority, setCpuPriority] = useState<CpuPriority>("normal");
  const [params, setParams] = useState<Record<string, unknown>>({});

  const capabilities = spec?.family_capabilities[family];
  const policies = useMemo(() => capabilities?.policies ?? [], [capabilities]);
  const presets = (spec?.presets || []).filter(
    (preset) => !preset.supported_families || preset.supported_families.includes(family),
  );
  const usingGpu = params.score_device === "cuda" || params.quantize_device === "cuda";
  const draft = useMemo<QuantizeDraft>(
    () => ({
      format,
      family,
      source: source.trim(),
      output: output.trim(),
      auto_verify: autoVerify,
      gpu_index: usingGpu ? selectedGpuIndex : null,
      cpu_priority: cpuPriority,
      params: coerceParams(format, params),
    }),
    [format, family, source, output, autoVerify, usingGpu, selectedGpuIndex, cpuPriority, params],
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

  const renderField = (key: string, label: string, options?: unknown[]) => {
    const fieldId = `bq-${key}`;
    return (
      <QuantizeField id={fieldId} label={label} helpKey={key as BaseQuantHelpKey} key={key}>
        {options ? (
          <select
            id={fieldId}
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
            id={fieldId}
            value={String(params[key] ?? "")}
            onChange={(event) => updateParam(key, event.target.value)}
          />
        )}
      </QuantizeField>
    );
  };

  const encoderMode = String(params.encoder_mode || "base");
  const needsHessian =
    format === "qtip_1mad" && (encoderMode === "diag_h" || encoderMode === "block_ldlq");
  const mixedPolicy = String(params.policy || "main-mlp");
  const advancedKeys =
    format === "qtip_1mad"
      ? QTIP_ADVANCED_KEYS
      : mixedPolicy === "aqlora"
        ? (["aqlora_scope", "aqlora_metric", "aqlora_budget_mode"] as const)
        : ([] as const);

  return (
    <form
      className="bq-card bq-form-card"
      data-tour="base-quantize-form"
      onSubmit={(event) => {
        event.preventDefault();
        if (!busy) onStart(draft);
      }}
    >
      <div className="bq-card-head">
        <h2>量化配置</h2>
        <span className="bq-card-badge">{spec?.label || format}</span>
      </div>

      <div className="bq-card-body">
        <section className="bq-group">
          <div className="bq-form-grid">
            <QuantizeField id="bq-saved-model" label="已保存模型快速填入" helpKey="saved_model" className="tool-field tool-field-wide">
              <select id="bq-saved-model" value="" onChange={(event) => applySavedModel(event.target.value)}>
                <option value="">选择模型配置</option>
                {configs
                  .filter((item) => item.pretrained_model_name_or_path)
                  .map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name} · {item.model_family}
                    </option>
                  ))}
              </select>
            </QuantizeField>

            <QuantizeField id="bq-format" label="量化格式" helpKey="format">
              <select
                id="bq-format"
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
            </QuantizeField>

            <QuantizeField id="bq-family" label="模型族" helpKey="family">
              <select
                id="bq-family"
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
            </QuantizeField>

            <QuantizeField id="bq-source" label="DiT 源路径" helpKey="source" className="tool-field tool-field-wide">
              <input
                id="bq-source"
                value={source}
                onChange={(event) => {
                  setSource(event.target.value);
                  onClearSuggestion();
                }}
                required
              />
            </QuantizeField>
          </div>
          <p className="bq-hint">{describeSourceKinds(capabilities?.source_kinds)}</p>
        </section>

        <section className="bq-group">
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
                    onClick={() => setParams((current) => ({ ...current, ...preset.params }))}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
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
                {renderField("keep_bf16_ratio", "保留 BF16 比例")}
                {needsHessian && (
                  <QuantizeHessianPanel
                    family={family}
                    source={source}
                    encoderMode={encoderMode as "diag_h" | "block_ldlq"}
                    params={params}
                    updateParam={updateParam}
                    hasGpu={gpus.length > 0}
                    selectedGpuIndex={selectedGpuIndex}
                    cpuPriority={cpuPriority}
                    busy={busy}
                    suggestPending={hessianSuggestPending}
                    suggestion={hessianSuggestion}
                    onSuggestDir={onSuggestHessian}
                    onCollect={onCollectHessian}
                  />
                )}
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
                  renderField(key, ADVANCED_PARAM_LABELS[key] || key, spec?.options[OPTION_KEYS[key]]),
                )}
              </div>
            ) : (
              <p className="bq-resource-note">
                当前策略暂无额外高级参数；CPU 线程与算子间线程可在下方「CPU 量化资源」调节。
              </p>
            )}
          </details>
        </section>

        <QuantizeDeviceSection
          devices={spec?.options.devices || ["cpu", "cuda"]}
          params={params}
          updateParam={updateParam}
          gpus={gpus}
          gpuLoading={gpuLoading}
          gpuError={gpuError}
          gpuStale={gpuStale}
          selectedGpuIndex={selectedGpuIndex}
          onSelectGpu={onSelectGpu}
          onRefreshGpus={onRefreshGpus}
          gpuBusy={gpuBusy}
          busyReason={busyReason}
          logicalCores={logicalCores}
          cpuPriority={cpuPriority}
          onChangeCpuPriority={setCpuPriority}
          output={output}
          onChangeOutput={setOutput}
          autoVerify={autoVerify}
          onChangeAutoVerify={setAutoVerify}
          sourceEmpty={!source.trim()}
          outputEmpty={!output.trim()}
          hessianMissing={needsHessian && !String(params.hessian_dir || "").trim()}
          running={running}
          busy={busy}
          stopPending={stopPending}
          suggestPending={suggestPending}
          suggestion={suggestion}
          onSuggest={() => onSuggest(draft)}
          onPlan={() => onPlan(draft)}
          onVerify={() => onVerify(draft)}
          onStop={onStop}
        />
      </div>
    </form>
  );
}
