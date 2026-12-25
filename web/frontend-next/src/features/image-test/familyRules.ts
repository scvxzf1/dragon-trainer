import { findModelCapability, type ModelCapability } from "../../api/modelCapabilities";
import type { MergedTrainingConfig } from "../../api/trainingContext";
import { IMAGE_TEST_RUNTIME_DTYPES, type ImageTestDraft } from "./storage";

type FamilyDefaults = {
  samplers: readonly string[];
  attentionModes: readonly string[];
  defaultAttentionMode: string;
  automaticFlowShift: boolean;
  supportsReferenceEdit: boolean;
  maxReferences: number;
  supportsLora: boolean;
  requiresBf16: boolean;
  supportedTextEncoderDtypes: readonly string[];
  textEncoderQuantization: { label: string; options: readonly string[] } | null;
  flashRuntimeDtypes: readonly string[] | null;
};

export type ImageTestFamilyRules = FamilyDefaults & {
  normalizedFamily: string;
  status: "ready" | "loading" | "unknown_family";
  error?: string;
};

const GENERIC_DEFAULTS: FamilyDefaults = {
  samplers: [],
  attentionModes: [],
  defaultAttentionMode: "",
  automaticFlowShift: false,
  supportsReferenceEdit: false,
  maxReferences: 0,
  supportsLora: false,
  requiresBf16: false,
  supportedTextEncoderDtypes: ["same", "bf16", "fp16", "fp32"],
  textEncoderQuantization: null,
  flashRuntimeDtypes: null,
};

// W4A8 is detected from the weights. The request accepts only these manual choices.
const MANUAL_TE_QUANTIZATIONS = ["nf4", "bf16", "auto"] as const;

// Only preferences and legacy constraints that the inference catalog may omit.
const FAMILY_PREFERENCES: Record<string, Partial<FamilyDefaults>> = {
  anima: { defaultAttentionMode: "flash" },
  krea2_raw: { defaultAttentionMode: "torch", automaticFlowShift: true },
  z_image: { defaultAttentionMode: "flash" },
  qwen_image_2_1: {
    defaultAttentionMode: "torch", automaticFlowShift: true, maxReferences: 4, requiresBf16: true,
  },
  moss_image: {
    defaultAttentionMode: "torch", requiresBf16: true, supportedTextEncoderDtypes: ["same", "bf16"],
    textEncoderQuantization: { label: "MOSS 文本编码器量化", options: MANUAL_TE_QUANTIZATIONS },
  },
};

export function normalizeFamilyName(family: unknown) {
  return String(family ?? "").trim().toLowerCase().replaceAll("-", "_");
}

export function resolveImageTestFamilyRules(family: unknown, items?: ModelCapability[]): ImageTestFamilyRules {
  const key = normalizeFamilyName(family);
  if (items === undefined) return { ...GENERIC_DEFAULTS, normalizedFamily: key, status: "loading" };
  const capability = key ? findModelCapability(items, key) : undefined;
  if (!capability) {
    return {
      ...GENERIC_DEFAULTS, normalizedFamily: key, status: "unknown_family",
      error: `模型族“${key || "（空值）"}”未知或后端能力信息中缺少该条目，无法启动生图测试。`,
    };
  }
  const normalizedFamily = normalizeFamilyName(capability.name);
  const defaults = { ...GENERIC_DEFAULTS, ...FAMILY_PREFERENCES[normalizedFamily] };
  const ui = capability.ui_constraints;
  const legacyQuantization = defaults.textEncoderQuantization;
  const supportsQuantization = ui?.supports_quantized_text_cache ?? Boolean(legacyQuantization);
  const variants = ui?.text_cache_quantization_variants ?? legacyQuantization?.options;
  const supportedAttention = capability.supported_attention_modes;
  const attentionModes = Array.isArray(supportedAttention)
    ? [...new Set(supportedAttention)]
    : [];
  const samplers = capability.supported_inference_samplers;
  const editGroups = capability.supported_inference_option_groups === undefined
    ? capability.supported_preview_tasks : capability.supported_inference_option_groups;
  const supportsReferenceEdit = Array.isArray(editGroups) && editGroups.includes("edit");
  const inferenceLoraPolicy = capability.inference_lora_policy;
  const supportsLora = typeof inferenceLoraPolicy === "string"
    && !["", "none", "disabled", "unsupported"].includes(inferenceLoraPolicy.trim().toLowerCase());
  const inferenceModes = capability.supported_inference_modes;
  const inferenceError = !Array.isArray(inferenceModes) || !inferenceModes.includes("single")
    ? `${capability.display_name || normalizedFamily} 尚未接入 Web 生图测试。`
    : undefined;
  return {
    ...defaults, normalizedFamily, status: "ready", attentionModes,
    samplers: Array.isArray(samplers) ? samplers : [],
    defaultAttentionMode: attentionModes.includes(defaults.defaultAttentionMode)
      ? defaults.defaultAttentionMode : attentionModes[0] || "",
    automaticFlowShift: capability.automatic_flow_shift ?? defaults.automaticFlowShift,
    supportsReferenceEdit,
    maxReferences: supportsReferenceEdit ? capability.max_preview_references ?? defaults.maxReferences : 0,
    supportsLora,
    textEncoderQuantization: supportsQuantization === true ? {
      label: legacyQuantization?.label ?? "文本编码器量化",
      options: MANUAL_TE_QUANTIZATIONS.filter((value) => Array.isArray(variants) && variants.includes(value)),
    } : null,
    flashRuntimeDtypes: capability.flash_runtime_dtypes ?? null,
    error: inferenceError,
  };
}

type FamilyOptions = Pick<ImageTestDraft, "sampler" | "attn_mode" | "runtime_dtype">;

function resolveFamilyOptions(options: FamilyOptions): FamilyOptions {
  return {
    sampler: options.sampler,
    attn_mode: options.attn_mode,
    runtime_dtype: options.runtime_dtype,
  };
}

export function resolveImageTestOptions(draft: ImageTestDraft, rules: ImageTestFamilyRules) {
  return {
    ...resolveFamilyOptions(draft),
    text_encoder_dtype: draft.text_encoder_dtype,
    ...(rules.textEncoderQuantization ? { moss_te_quantization: draft.moss_te_quantization } : {}),
  };
}

export function validateImageTestDraft(draft: ImageTestDraft, rules: ImageTestFamilyRules): string[] {
  if (rules.status !== "ready") return rules.error ? [rules.error] : [];
  if (rules.error) return [rules.error];
  const errors: string[] = [];
  const check = (label: string, value: string, allowed: readonly string[]) => {
    if (!allowed.includes(value)) errors.push(`${label}值“${value}”不受当前模型族支持；允许值：${allowed.length ? allowed.join("、") : "无"}。`);
  };
  check("采样器", draft.sampler, rules.samplers);
  check("注意力后端", draft.attn_mode, rules.attentionModes);
  check("推理精度", draft.runtime_dtype, rules.requiresBf16 ? ["bf16"] : IMAGE_TEST_RUNTIME_DTYPES);
  if (draft.attn_mode === "flash" && rules.flashRuntimeDtypes !== null) {
    check("FlashAttention 推理精度", draft.runtime_dtype, rules.flashRuntimeDtypes);
  }
  check("文本编码器精度", draft.text_encoder_dtype, rules.supportedTextEncoderDtypes);
  if (rules.textEncoderQuantization) {
    check(rules.textEncoderQuantization.label, draft.moss_te_quantization, rules.textEncoderQuantization.options);
  }
  return errors;
}

export function resolveImageTestQwenTask(value: string) {
  return value === "edit" ? "edit" : "t2i";
}

export function resolveImageTestConfigDefaults(config: MergedTrainingConfig, rules: ImageTestFamilyRules) {
  const resolution = Number(config.resolution) > 0 ? String(config.resolution) : "1024";
  const precision = String(config.precision_preference ?? "bf16");
  const defaultSampler = rules.samplers.includes("euler") ? "euler" : rules.samplers[0];
  return {
    width: resolution, height: resolution,
    infer_steps: String(config.sample_steps ?? config.infer_steps ?? 28),
    guidance_scale: String(config.guidance_scale ?? config.cfg_scale ?? 4),
    ...resolveFamilyOptions({
      sampler: String(config.sample_sampler ?? defaultSampler ?? ""),
      attn_mode: String(config.attn_mode ?? rules.defaultAttentionMode),
      runtime_dtype: precision,
    }),
    text_encoder_dtype: String(config.text_encoder_dtype ?? "same"),
    qwen_image_2_1_task: resolveImageTestQwenTask(String(config.qwen_image_2_1_task ?? "t2i").toLowerCase()),
    moss_te_quantization: String(config.moss_te_quantization ?? rules.textEncoderQuantization?.options[0] ?? "nf4"),
  };
}

export function buildImageTestStartPayload(
  draft: ImageTestDraft, config: MergedTrainingConfig, _family: string, rules: ImageTestFamilyRules,
) {
  const { qwen_image_2_1_task, reference_images, moss_te_quantization, ...fields } = draft;
  const task = resolveImageTestQwenTask(qwen_image_2_1_task);
  const configuredFlowShift = rules.automaticFlowShift ? "" : String(config.flow_shift ?? "");
  return {
    ...fields,
    ...resolveImageTestOptions(draft, rules),
    flow_shift: configuredFlowShift.trim() ? configuredFlowShift : "",
    weight_path: rules.supportsLora ? draft.weight_path : "",
    ...(rules.supportsReferenceEdit ? { qwen_image_2_1_task: task, ...(task === "edit" ? { reference_images } : {}) } : {}),
    config,
  };
}
