import { useEffect, useMemo, useState } from "react";
import type { BaseQuantFormatCatalog, QuantizeFormat, SuggestOutputResponse } from "./api";

export type QuantizeDraft = { format: QuantizeFormat; family: string; source: string; output: string; auto_verify: boolean; params: Record<string, unknown> };
type Props = { formats: BaseQuantFormatCatalog[]; families: { id: string; label: string }[]; configs: { id: string; name: string; model_family: string; pretrained_model_name_or_path: string }[]; gpuBusy: boolean; busyReason: string | null; running: boolean; suggestion: SuggestOutputResponse | null; onSuggest: (draft: QuantizeDraft) => void; onPlan: (draft: QuantizeDraft) => void; onStart: (draft: QuantizeDraft) => void; onVerify: (draft: QuantizeDraft) => void; onStop: () => void };
const qtipChips = [["4-bit 平衡", "balanced"], ["3-bit 显存", "low_vram"], ["3-bit Scale Refit", "scale_refit"], ["2-bit Diag-H", "diag_h"], ["2-bit Block-LDLQ", "block_ldlq"]] as const;
const mixedChips = [["Main-MLP", "main-mlp"], ["AQLoRA", "aqlora"], ["All-Linear", "all-linear"]] as const;
const integerParams = new Set(["bits", "L", "seq_len", "seed", "scale_refit_iters", "threads"]);
const floatParams = new Set(["keep_bf16_ratio", "alpha_attn", "hessian_damp"]);
const allowedParamKeys: Record<QuantizeFormat, Set<string>> = {
  qtip_1mad: new Set(["bits", "L", "seq_len", "seed", "encoder_mode", "scale_refit_iters", "hessian_damp", "hessian_dir", "cache_dir", "score_quant_format", "alpha_attn", "aqlora_scope", "aqlora_metric", "aqlora_budget_mode", "keep_bf16_ratio", "score_device", "quantize_device"]),
  mixed_nf4: new Set(["policy", "threads", "keep_bf16_ratio", "aqlora_scope", "aqlora_metric", "aqlora_budget_mode", "score_device", "quantize_device"]),
};

export function QuantizeForm({ formats, families, configs, gpuBusy, busyReason, running, suggestion, onSuggest, onPlan, onStart, onVerify, onStop }: Props) {
  const [format, setFormat] = useState<QuantizeFormat>(formats[0]?.id || "qtip_1mad");
  const spec = formats.find((item) => item.id === format) || formats[0];
  const availableFamilies = families.filter((item) => spec?.supported_families.includes(item.id));
  const [family, setFamily] = useState(availableFamilies[0]?.id || "");
  const [source, setSource] = useState(""); const [output, setOutput] = useState(""); const [autoVerify, setAutoVerify] = useState(true);
  const [params, setParams] = useState<Record<string, unknown>>({});
  const capabilities = spec?.family_capabilities[family];
  const policies = useMemo(() => capabilities?.policies ?? [], [capabilities]);
  const presets = (spec?.presets || []).filter((preset) => !preset.supported_families || preset.supported_families.includes(family));
  const draft = useMemo(() => ({ format, family, source: source.trim(), output: output.trim(), auto_verify: autoVerify, params: coerceParams(format, params) }), [format, family, source, output, autoVerify, params]);
  useEffect(() => { if (!availableFamilies.some((item) => item.id === family)) setFamily(availableFamilies[0]?.id || ""); }, [availableFamilies, family]);
  useEffect(() => {
    const defaults = spec?.defaults || {};
    setParams((current) => {
      const allowed = allowedParamKeys[format];
      const kept: Record<string, unknown> = {};
      for (const [key, value] of Object.entries(current)) {
        if (allowed.has(key)) kept[key] = value;
      }
      const next: Record<string, unknown> = { ...defaults, ...kept };
      if (format === "mixed_nf4" && policies.length && !policies.includes(String(next.policy ?? ""))) {
        next.policy = policies[0];
      }
      const sameKeys = Object.keys(current).length === Object.keys(next).length && Object.keys(next).every((key) => Object.is(current[key], next[key]));
      return sameKeys ? current : next;
    });
  }, [format, spec, policies]);
  useEffect(() => { if (suggestion?.output) setOutput(suggestion.output); }, [suggestion]);
  const update = (key: string, value: unknown) => setParams((current) => ({ ...current, [key]: value }));
  const presetParams: Record<string, Record<string, unknown>> = { balanced: { bits: 4, encoder_mode: "base" }, low_vram: { bits: 3, encoder_mode: "base" }, scale_refit: { bits: 3, encoder_mode: "scale_refit" }, diag_h: { bits: 2, encoder_mode: "diag_h" }, block_ldlq: { bits: 2, encoder_mode: "block_ldlq" } };
  const choosePreset = (presetId: string) => { const preset = presets.find(({ id, params: values }) => id === presetId || values.encoder_mode === presetId || values.policy === presetId); if (preset) setParams((current) => ({ ...current, ...preset.params })); else if (format === "mixed_nf4") update("policy", ({ main_mlp: "main-mlp", all_linear: "all-linear" } as Record<string, string>)[presetId] || presetId); else setParams((current) => ({ ...current, ...(presetParams[presetId] || { encoder_mode: presetId }) })); };
  const chips = presets.length ? presets.map((preset) => [preset.label, preset.id] as const) : format === "qtip_1mad" ? qtipChips : mixedChips;
  const mode = String(params.encoder_mode || "base");
  function field(key: string, label: string, options?: unknown[]) { return <label className="tool-field" key={key}>{label}{options ? <select value={String(params[key] ?? "")} onChange={(event) => update(key, event.target.value)}>{options.map((option) => <option key={String(option)} value={String(option)}>{String(option)}</option>)}</select> : <input value={String(params[key] ?? "")} onChange={(event) => update(key, event.target.value)} />}</label>; }
  return <form className="tool-section" data-tour="base-quantize-form" onSubmit={(event) => { event.preventDefault(); if (!running) onStart(draft); }}>
    <h2>量化配置</h2><div className="bq-form-grid">
      <label className="tool-field tool-field-wide">已保存模型快速填入<select value="" onChange={(event) => { const config = configs.find((item) => item.id === event.target.value); if (config) { if (!spec?.supported_families.includes(config.model_family)) { const supportedFormat = formats.find((item) => item.supported_families.includes(config.model_family)); if (supportedFormat) setFormat(supportedFormat.id); } setFamily(config.model_family); setSource(config.pretrained_model_name_or_path); } }}><option value="">选择模型配置</option>{configs.filter((item) => item.pretrained_model_name_or_path).map((item) => <option key={item.id} value={item.id}>{item.name} · {item.model_family}</option>)}</select></label>
      <label className="tool-field">量化格式<select value={format} onChange={(event) => setFormat(event.target.value as QuantizeFormat)}>{formats.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}</select></label>
      <label className="tool-field">模型族<select value={family} onChange={(event) => setFamily(event.target.value)} required>{availableFamilies.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}</select></label>
      <label className="tool-field tool-field-wide">DiT 源路径<input value={source} onChange={(event) => setSource(event.target.value)} required /></label>
    </div>
    <div className="bq-presets" aria-label="量化预设">{chips.map(([label, id]) => { const valid = format !== "mixed_nf4" || presets.length > 0 || policies.includes(id) || (id === "main_mlp" && policies.includes("main-mlp")) || (id === "all_linear" && policies.includes("all-linear")); return <button type="button" key={id} disabled={!valid} aria-pressed={String(params.encoder_mode || params.policy) === id} onClick={() => choosePreset(id)}>{label}</button>; })}</div>
    <div className="bq-form-grid">
      {format === "qtip_1mad" ? <>{field("bits", "位宽", [4, 3, 2])}{field("L", "分层 L", ["auto", ...Array.from({ length: 11 }, (_, index) => index + 2)])}{field("encoder_mode", "编码模式", ["base", "scale_refit", "diag_h", "block_ldlq"])}{(mode === "diag_h" || mode === "block_ldlq") && <label className="tool-field bq-required">Hessian 目录（必填）<input value={String(params.hessian_dir || "")} onChange={(event) => update("hessian_dir", event.target.value)} required /></label>}{field("keep_bf16_ratio", "保留 BF16 比例")}</> : <>{field("policy", "量化策略", policies)}{String(params.policy) === "aqlora" && field("keep_bf16_ratio", "保留 BF16 比例")}</>}
    </div>
    <details className="bq-advanced"><summary>高级参数</summary><div className="bq-form-grid">{(format === "qtip_1mad" ? ["aqlora_scope", "aqlora_metric", "aqlora_budget_mode", "alpha_attn", "score_quant_format", "seq_len", "seed", "scale_refit_iters", "hessian_damp", "cache_dir"] : ["aqlora_scope", "aqlora_metric", "aqlora_budget_mode", "threads"]).map((key) => { const optionKey: Record<string, string> = { aqlora_scope: "aqlora_scopes", aqlora_metric: "aqlora_metrics", aqlora_budget_mode: "aqlora_budget_modes", score_quant_format: "score_quant_formats" }; return field(key, key.replaceAll("_", " "), spec?.options[optionKey[key]]); })}</div></details>
    <h3>设备与输出</h3><div className="bq-form-grid">{field("score_device", "评分设备", ["cpu", "cuda"])}{field("quantize_device", "量化设备", ["cpu", "cuda"])}<label className="tool-field tool-field-wide">输出路径<span className="bq-output"><input value={output} onChange={(event) => setOutput(event.target.value)} required /><button type="button" disabled={!source || running} onClick={() => onSuggest(draft)}>自动建议路径</button></span></label></div>
    {gpuBusy && (params.score_device === "cuda" || params.quantize_device === "cuda") && <p className="bq-warning" role="alert">GPU 正忙：{busyReason || "其他任务正在使用 GPU"}</p>}
    {suggestion && <p className="tool-muted">预计 {formatBytes(suggestion.estimated_bytes)} / 可用 {formatBytes(suggestion.free_bytes)} {suggestion.enough_space ? "· 空间充足" : "· 空间不足"} {suggestion.exists && <strong className="bq-overwrite">目标已存在</strong>}</p>}
    <label className="bq-check"><input type="checkbox" checked={autoVerify} onChange={(event) => setAutoVerify(event.target.checked)} />转换完成后自动校验</label>
    <div className="tool-row bq-actions"><button type="button" disabled={!source || running} onClick={() => onPlan(draft)}>预估分层 (Plan)</button><button type="submit" disabled={!source || !output || running || (format === "qtip_1mad" && (mode === "diag_h" || mode === "block_ldlq") && !params.hessian_dir)}>开始量化</button><button type="button" disabled={!output || running} onClick={() => onVerify(draft)}>仅校验输出 (Verify)</button>{running && <button type="button" onClick={onStop}>停止任务</button>}</div>
  </form>;
}
function coerceParams(format: QuantizeFormat, params: Record<string, unknown>) {
  const allowed = allowedParamKeys[format];
  const result: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(params)) {
    if (!allowed.has(key)) continue;
    if ((key === "hessian_dir" || key === "cache_dir" || key === "aqlora_scope") && (value == null || String(value).trim() === "")) continue;
    if (key === "L" && (value == null || value === "" || value === "auto")) { result[key] = null; continue; }
    if (integerParams.has(key)) { if (value !== "" && value != null) result[key] = Number.parseInt(String(value), 10); continue; }
    if (floatParams.has(key)) { if (value !== "" && value != null) result[key] = Number.parseFloat(String(value)); continue; }
    result[key] = value;
  }
  return result;
}
function formatBytes(value: number) {
  const units = ["B", "KiB", "MiB", "GiB"];
  let amount = Number(value || 0); let unit = 0;
  while (amount >= 1024 && unit < units.length - 1) { amount /= 1024; unit += 1; }
  return `${Number(amount.toFixed(2))} ${units[unit]}`;
}
