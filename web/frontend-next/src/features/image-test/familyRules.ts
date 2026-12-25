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
  flashRuntimeDtypes: readonly string[] | null;
};

export type ImageTestFamilyRules = FamilyDefaults & {
  normalizedFamily: string;
  status: "ready" | "loading" | "unknown_family";
  error?: string;
};

const WEBUI_ATTENTION_MODES = ["flash", "torch", "sdpa", "sageattn", "flex", "xformers"];
const ANIMA_DEFAULTS: FamilyDefaults = {
  samplers: ["euler", "er_sde", "lcm"],
  attentionModes: WEBUI_ATTENTION_MODES,
  defaultAttentionMode: "flash",
  automaticFlowShift: false,
  supportsReferenceEdit: false,
  maxReferences: 0,
  supportsLora: true,
  requiresBf16: false,
  supportedTextEncoderDtypes: ["same", "bf16", "fp16", "fp32"],
  flashRuntimeDtypes: null,
};

const EULER_DEFAULTS = { ...ANIMA_DEFAULTS, samplers: ["euler"] };
const FAMILY_DEFAULTS: Record<string, FamilyDefaults> = {
  anima: ANIMA_DEFAULTS,
  krea2_raw: {
    ...EULER_DEFAULTS, attentionModes: ["flash", "torch"], defaultAttentionMode: "torch", automaticFlowShift: true,
  },
  z_image: {
    ...EULER_DEFAULTS, attentionModes: ["flash", "torch", "sdpa"],
  },
  qwen_image_2_1: {
    ...EULER_DEFAULTS, attentionModes: ["flash", "torch", "sdpa"], defaultAttentionMode: "torch",
    automaticFlowShift: true, supportsReferenceEdit: true, maxReferences: 4, requiresBf16: true,
  },
  moss_image: {
    ...EULER_DEFAULTS, attentionModes: ["torch", "sdpa"], defaultAttentionMode: "torch",
    supportsLora: true, requiresBf16: true, supportedTextEncoderDtypes: ["same", "bf16"],
  },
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
  flashRuntimeDtypes: null,
};

export function normalizeFamilyName(family: unknown) {
  const name = String(family ?? "").trim().toLowerCase().replaceAll("-", "_");
  switch (name) {
    case "krea2": return "krea2_raw";
    case "zimage": return "z_image";
    case "qwen21":
    case "qwen_image_21": return "qwen_image_2_1";
    case "moss": return "moss_image";
    default: return name;
  }
}

export function resolveImageTestFamilyRules(family: unknown, items?: ModelCapability[]): ImageTestFamilyRules {
  const capability = normalizeFamilyName(family) ? findModelCapability(items, family) : undefined;
  const normalizedFamily = normalizeFamilyName(capability?.name ?? family);
  const fallback = FAMILY_DEFAULTS[normalizedFamily];
  const status = items === undefined ? "loading" : capability ? "ready" : "unknown_family";
  const defaults = fallback ?? GENERIC_DEFAULTS;
  const error = status === "unknown_family"
    ? `模型族“${normalizedFamily || "（空值）"}”未知或后端能力信息中缺少该条目，无法启动生图测试。`
    : undefined;
  if (status !== "ready") {
    return {
      ...(status === "unknown_family" ? GENERIC_DEFAULTS : defaults),
      normalizedFamily,
      status,
      error,
    };
  }
  const readyDefaults = defaults;
  const supportedAttention = capability!.supported_attention_modes;
  const attentionModes = Array.isArray(supportedAttention)
    ? [...new Set(supportedAttention)]
    : [];
  const samplers = capability!.supported_inference_samplers;
  const supportedPreviewTasks = capability!.supported_preview_tasks;
  const supportsReferenceEdit = Array.isArray(supportedPreviewTasks)
    ? supportedPreviewTasks.includes("edit")
    : false;
  const inferenceLoraPolicy = capability!.inference_lora_policy;
  const supportsLora = typeof inferenceLoraPolicy === "string"
    && !["", "none", "disabled", "unsupported"].includes(inferenceLoraPolicy.trim().toLowerCase());
  const flashRuntimeDtypes = Object.hasOwn(capability!, "flash_runtime_dtypes")
    ? capability!.flash_runtime_dtypes ?? null
    : readyDefaults.flashRuntimeDtypes;
  const inferenceModes = capability!.supported_inference_modes;
  const inferenceError = Array.isArray(inferenceModes) && !inferenceModes.includes("single")
    ? `${capability!.display_name || normalizedFamily} 尚未接入 Web 生图测试。`
    : undefined;
  return {
    ...readyDefaults, normalizedFamily, status: "ready", attentionModes,
    samplers: Array.isArray(samplers) ? samplers : readyDefaults.samplers,
    defaultAttentionMode: attentionModes.includes(readyDefaults.defaultAttentionMode)
      ? readyDefaults.defaultAttentionMode : attentionModes[0] || "",
    automaticFlowShift: capability!.automatic_flow_shift ?? readyDefaults.automaticFlowShift,
    supportsReferenceEdit,
    maxReferences: supportsReferenceEdit ? capability!.max_preview_references ?? readyDefaults.maxReferences : 0,
    supportsLora,
    flashRuntimeDtypes,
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
    ...(rules.normalizedFamily === "moss_image" ? { moss_te_quantization: draft.moss_te_quantization } : {}),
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
  if (rules.normalizedFamily === "moss_image") check("MOSS 文本编码器量化", draft.moss_te_quantization, ["nf4", "bf16", "auto"]);
  return errors;
}

export function resolveImageTestQwenTask(value: string) {
  return value === "edit" ? "edit" : "t2i";
}

export function resolveImageTestConfigDefaults(config: MergedTrainingConfig, rules: ImageTestFamilyRules) {
  const resolution = Number(config.resolution) > 0 ? String(config.resolution) : "1024";
  const precision = String(config.precision_preference ?? "bf16");
  return {
    width: resolution, height: resolution,
    infer_steps: String(config.sample_steps ?? config.infer_steps ?? 28),
    guidance_scale: String(config.guidance_scale ?? config.cfg_scale ?? 4),
    ...resolveFamilyOptions({
      sampler: String(config.sample_sampler ?? "euler"),
      attn_mode: String(config.attn_mode ?? rules.defaultAttentionMode),
      runtime_dtype: precision,
    }),
    text_encoder_dtype: String(config.text_encoder_dtype ?? "same"),
    qwen_image_2_1_task: resolveImageTestQwenTask(String(config.qwen_image_2_1_task ?? "t2i").toLowerCase()),
    moss_te_quantization: String(config.moss_te_quantization ?? "nf4"),
  };
}

export function buildImageTestStartPayload(
  draft: ImageTestDraft, config: MergedTrainingConfig, family: string, rules: ImageTestFamilyRules,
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
    ...(family === "moss_image" ? { moss_te_quantization } : {}),
    config,
  };
}
