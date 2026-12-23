import { useEffect, useMemo, useState } from "react";
import type {
  BaseQuantFormatCatalog,
  CollectHessianRequest,
  CpuPriority,
  QuantizeFormat,
  SuggestHessianResponse,
  SuggestOutputResponse,
} from "./api";
import { QuantizeField } from "./BaseQuantFieldHelp";
import { QuantizeFormatSection } from "./QuantizeFormatSection";
import { QuantizeDeviceSection } from "./QuantizeDeviceSection";
import { QuantizeHessianPanel } from "./QuantizeHessianPanel";
import { QuantizeOutputSection } from "./QuantizeOutputSection";
import {
  ALLOWED_PARAM_KEYS,
  coerceParams,
  describeSourceKinds,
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
  onClearSuggestion: (target?: "output" | "hessian") => void;
  onSuggest: (draft: QuantizeDraft) => void;
  onSuggestHessian: (payload: { family: string; source: string; mode: "diag_h" | "block_ldlq"; module_filter?: string }) => void;
  onCollectHessian: (payload: CollectHessianRequest) => void;
  onPlan: (draft: QuantizeDraft) => void;
  onStart: (draft: QuantizeDraft) => void;
  onVerify: (draft: QuantizeDraft) => void;
  onStop: () => void;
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
  const defaultScope = capabilities?.default_aqlora_scope;
  const scopes = useMemo(() => {
    // The catalog lists scopes for the whole format. Anima only supports the MLP subset.
    if (family === "anima") return [defaultScope || "main-mlp"];
    return spec?.options.aqlora_scopes ?? [];
  }, [family, defaultScope, spec]);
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
      if (scopes.length && !scopes.includes(next.aqlora_scope)) {
        next.aqlora_scope = defaultScope ?? scopes[0];
      }
      const same =
        Object.keys(current).length === Object.keys(next).length &&
        Object.keys(next).every((key) => Object.is(current[key], next[key]));
      return same ? current : next;
    });
  }, [format, spec, policies, defaultScope, scopes]);

  useEffect(() => {
    if (suggestion?.output) setOutput(suggestion.output);
  }, [suggestion]);

  const updateParam = (key: string, value: unknown) => {
    setParams((current) => ({ ...current, [key]: value }));
    if (key === "hessian_dir" && value !== hessianSuggestion?.output_dir) onClearSuggestion("hessian");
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

  const encoderMode = String(params.encoder_mode || "base");
  const needsHessian =
    format === "qtip_1mad" && (encoderMode === "diag_h" || encoderMode === "block_ldlq");
  const hessianStatusNote =
    format === "qtip_1mad"
      ? `当前编码模式为 ${encoderMode}，无需 Hessian 校准；切到 diag_h 或 block_ldlq 时将在此展开校准目录与在线采集。`
      : undefined;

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
        <section className="bq-group bq-step" aria-label="步骤一：选择模型族与源权重">
          <div className="tool-step-head">
            <div className="tool-step-title-group">
              <span className="tool-step-index" aria-hidden="true">1</span>
              <div className="tool-step-copy">
                <h3>选择模型族与源权重</h3>
                <p>从已保存模型配置一键回填，或直接指定未量化的原始 BF16 / FP32 DiT 权重</p>
              </div>
            </div>
            <span className="tool-pill" data-tone={source.trim() ? "success" : undefined}>
              {source.trim() ? "源权重已填" : "待选源权重"}
            </span>
          </div>

          <div className="bq-form-grid">
            <QuantizeField
              id="bq-saved-model"
              label="已保存模型快速填入"
              helpKey="saved_model"
              className="tool-field tool-field-wide"
            >
              <select id="bq-saved-model" value="" onChange={(event) => applySavedModel(event.target.value)}>
                <option value="">选择模型配置</option>
                {configs
                  .filter((item) => item.pretrained_model_name_or_path &&
                    formats.some((entry) => entry.supported_families.includes(item.model_family)))
                  .map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name} · {item.model_family}
                    </option>
                  ))}
              </select>
            </QuantizeField>

            <QuantizeField
              id="bq-family"
              label="模型族"
              helpKey="family"
              hint="仅列出当前量化格式支持的架构族；如需 Anima 请在步骤 ② 切 Mixed NF4。"
            >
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

            <QuantizeField
              id="bq-source"
              label="DiT 源路径"
              helpKey="source"
              className="tool-field tool-field-wide"
            >
              <input
                id="bq-source"
                value={source}
                placeholder="输入原始 BF16 / FP32 模型路径"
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

        <QuantizeFormatSection
          format={format}
          formats={formats}
          spec={spec}
          family={family}
          params={params}
          scopes={scopes}
          onFormat={(value) => {
            setFormat(value);
            onClearSuggestion();
          }}
          onPatch={(patch) => {
            setParams((current) => ({ ...current, ...patch }));
            onClearSuggestion();
          }}
        />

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
          busy={busy}
          needsHessian={needsHessian}
          hessianStatusNote={hessianStatusNote}
          hessianSlot={
            needsHessian ? (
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
            ) : null
          }
        />

        <QuantizeOutputSection
          output={output}
          onChangeOutput={(value) => {
            setOutput(value);
            onClearSuggestion("output");
          }}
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
