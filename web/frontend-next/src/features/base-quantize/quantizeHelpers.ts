import type { QuantizeFormat } from "./api";

export const ALLOWED_PARAM_KEYS: Record<QuantizeFormat, Set<string>> = {
  qtip_1mad: new Set([
    "bits", "L", "seq_len", "seed", "encoder_mode", "scale_refit_iters",
    "hessian_damp", "hessian_dir", "cache_dir", "score_quant_format",
    "alpha_attn", "aqlora_scope", "aqlora_metric", "aqlora_budget_mode",
    "keep_bf16_ratio", "score_device", "quantize_device",
  ]),
  mixed_nf4: new Set([
    "policy", "threads", "keep_bf16_ratio", "aqlora_scope",
    "aqlora_metric", "aqlora_budget_mode", "score_device", "quantize_device",
  ]),
};

export const ADVANCED_PARAM_LABELS: Record<string, string> = {
  aqlora_scope: "AQLoRA 候选范围",
  aqlora_metric: "AQLoRA 评分指标",
  aqlora_budget_mode: "AQLoRA 预算口径",
  alpha_attn: "Attention 权重系数 (alpha_attn)",
  score_quant_format: "评分代理格式",
  seq_len: "校准序列长度 (seq_len)",
  seed: "随机种子",
  scale_refit_iters: "Scale Refit 迭代次数",
  hessian_damp: "Hessian 阻尼系数",
  cache_dir: "量化缓存目录（可选）",
  threads: "CPU 线程数（可选）",
};

const INTEGER_PARAMS = new Set(["bits", "L", "seq_len", "seed", "scale_refit_iters", "threads"]);
const FLOAT_PARAMS = new Set(["keep_bf16_ratio", "alpha_attn", "hessian_damp"]);
const OPTIONAL_TEXT_PARAMS = new Set(["hessian_dir", "cache_dir", "aqlora_scope"]);

export function describeSourceKinds(kinds?: string[]): string {
  const hasFile = Boolean(kinds?.includes("file"));
  const hasDir = Boolean(kinds?.includes("dir"));
  if (hasFile && hasDir) return "支持单个 BF16 .safetensors 文件或 Diffusers 模型目录";
  if (hasDir) return "支持 Diffusers 模型目录（含 transformer/*.safetensors）";
  if (hasFile) return "支持单个 BF16 .safetensors 文件";
  return "输入待量化底模路径";
}

export function coerceParams(
  format: QuantizeFormat,
  params: Record<string, unknown>,
): Record<string, unknown> {
  const allowed = ALLOWED_PARAM_KEYS[format];
  const isMixedNonAqlora = format === "mixed_nf4" && String(params.policy || "main-mlp") !== "aqlora";
  const aqloraOnlyKeys = new Set(["aqlora_scope", "aqlora_metric", "aqlora_budget_mode", "keep_bf16_ratio"]);
  const result: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(params)) {
    if (!allowed.has(key)) continue;
    if (isMixedNonAqlora && aqloraOnlyKeys.has(key)) continue;
    if (OPTIONAL_TEXT_PARAMS.has(key) && (value == null || String(value).trim() === "")) {
      continue;
    }
    if (key === "L" && (value == null || value === "" || value === "auto")) {
      result.L = null;
      continue;
    }
    if (INTEGER_PARAMS.has(key)) {
      if (value !== "" && value != null) {
        const parsed = Number.parseInt(String(value), 10);
        if (!Number.isNaN(parsed)) result[key] = parsed;
      }
      continue;
    }
    if (FLOAT_PARAMS.has(key)) {
      if (value !== "" && value != null) {
        const parsed = Number.parseFloat(String(value));
        if (!Number.isNaN(parsed)) result[key] = parsed;
      }
      continue;
    }
    result[key] = value;
  }
  return result;
}

export function isPresetActive(
  presetParams: Record<string, unknown>,
  currentParams: Record<string, unknown>,
): boolean {
  const entries = Object.entries(presetParams);
  if (entries.length === 0) return false;
  const bits = Number(currentParams.bits ?? 4);
  return entries.every(([key, expected]) => {
    let actual = currentParams[key];
    if (key === "L" && (actual == null || actual === "" || actual === "auto")) {
      actual = bits === 4 ? 10 : 8;
    }
    if (typeof expected === "number") {
      return actual != null && actual !== "" && Number(actual) === expected;
    }
    return String(actual ?? "") === String(expected ?? "");
  });
}

export function formatBytes(value: number): string {
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let amount = Number(value || 0);
  let unit = 0;
  while (amount >= 1024 && unit < units.length - 1) {
    amount /= 1024;
    unit += 1;
  }
  return `${Number(amount.toFixed(2))} ${units[unit]}`;
}

export function formatDuration(seconds: number): string {
  const safe = Math.max(0, Math.floor(seconds));
  const minutes = Math.floor(safe / 60);
  const secs = String(safe % 60).padStart(2, "0");
  return `${minutes}:${secs}`;
}

export type SummaryMetrics = {
  quantizedCount: number | null;
  keptCount: number | null;
  keepRatio: number | null;
  keptModules: string[];
  effectiveBpw: number | null;
  sizeBytes: number | null;
  configLabel: string;
};

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function firstNumber(...values: unknown[]): number | null {
  for (const item of values) {
    if (typeof item === "number" && Number.isFinite(item)) return item;
  }
  return null;
}

function firstStringList(...values: unknown[]): string[] {
  for (const item of values) {
    if (Array.isArray(item)) return item.map(String);
  }
  return [];
}

export function extractSummaryMetrics(
  summary: Record<string, unknown> | null | undefined,
): SummaryMetrics | null {
  if (!summary) return null;
  const aqlora = asRecord(summary.aqlora);
  const qtipConfig = asRecord(summary.qtip_config);
  const hasKeptArray =
    Array.isArray(summary.kept_bf16_modules) ||
    Array.isArray(aqlora?.kept_bf16_modules) ||
    Array.isArray(summary.kept_modules);
  const keptModules = firstStringList(
    summary.kept_bf16_modules,
    aqlora?.kept_bf16_modules,
    summary.kept_modules,
  );
  const quantizedModules = firstStringList(summary.quantized_modules);
  const quantizedCount =
    firstNumber(
      summary.quantized_count,
      summary.quantized_weights,
      aqlora?.quantized_count,
    ) ?? (Array.isArray(summary.quantized_modules) ? quantizedModules.length : null);
  const keptCount =
    firstNumber(
      summary.kept_bf16_count,
      summary.kept_bf16_weights,
      summary.kept_candidate_count,
      aqlora?.kept_bf16_count,
    ) ?? (hasKeptArray ? keptModules.length : null);
  const keepRatio = firstNumber(summary.keep_bf16_ratio, aqlora?.keep_bf16_ratio);
  const effectiveBpw = firstNumber(summary.effective_bpw);
  const sizeBytes = firstNumber(
    summary.bytes,
    summary.estimated_bytes,
    summary.estimated_total_bytes,
  );
  let configLabel = "—";
  if (typeof qtipConfig?.bits === "number") {
    const bits = qtipConfig.bits;
    const level = qtipConfig.L;
    const mode = typeof summary.encoder_mode === "string" ? summary.encoder_mode : "";
    configLabel = `${bits}-bit${level != null ? ` · L=${level}` : ""}${mode ? ` · ${mode}` : ""}`;
  } else {
    for (const candidate of [
      summary.policy,
      summary.encoder_mode,
      summary.quant_format,
      summary.format,
    ]) {
      if (typeof candidate === "string" && candidate.trim()) {
        configLabel = candidate;
        break;
      }
    }
  }
  return {
    quantizedCount,
    keptCount,
    keepRatio,
    keptModules,
    effectiveBpw,
    sizeBytes,
    configLabel,
  };
}
