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
};

type ImageTestFamilyRules = FamilyDefaults & { normalizedFamily: string };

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

function normalizeFamilyName(family: unknown) {
  const name = String(family || "anima").trim().toLowerCase().replaceAll("-", "_");
  switch (name) {
    case "krea2": return "krea2_raw";
    case "zimage": return "z_image";
    case "qwen21":
    case "qwen_image_21": return "qwen_image_2_1";
    case "moss": return "moss_image";
    default: return name || "anima";
  }
}

export function resolveImageTestFamilyRules(family: unknown, items?: ModelCapability[]): ImageTestFamilyRules {
  const capability = findModelCapability(items, family);
  const normalizedFamily = normalizeFamilyName(capability?.name || family);
  const fallback = Object.hasOwn(FAMILY_DEFAULTS, normalizedFamily)
    ? FAMILY_DEFAULTS[normalizedFamily] : ANIMA_DEFAULTS;
  const supportedAttention = capability?.supported_attention_modes;
  const knownAttention = supportedAttention
    ? [...new Set([...fallback.attentionModes, ...WEBUI_ATTENTION_MODES])].filter((mode) => supportedAttention.includes(mode))
    : fallback.attentionModes;
  const attentionModes = knownAttention.length ? knownAttention : fallback.attentionModes;
  const samplers = capability?.supported_inference_samplers;
  return {
    ...fallback, normalizedFamily, attentionModes,
    samplers: samplers?.length ? samplers : fallback.samplers,
    defaultAttentionMode: attentionModes.includes(fallback.defaultAttentionMode) ? fallback.defaultAttentionMode : attentionModes[0],
    automaticFlowShift: capability?.automatic_flow_shift ?? fallback.automaticFlowShift,
    maxReferences: fallback.supportsReferenceEdit ? capability?.max_preview_references ?? fallback.maxReferences : 0,
  };
}

type FamilyOptions = Pick<ImageTestDraft, "sampler" | "attn_mode" | "runtime_dtype">;

function resolveFamilyOptions(options: FamilyOptions, rules: ImageTestFamilyRules): FamilyOptions {
  return {
    sampler: rules.samplers.includes(options.sampler) ? options.sampler : rules.samplers[0],
    attn_mode: rules.attentionModes.includes(options.attn_mode) ? options.attn_mode : rules.defaultAttentionMode,
    runtime_dtype: rules.requiresBf16 ? "bf16" : options.runtime_dtype,
  };
}

export function resolveImageTestOptions(draft: ImageTestDraft, rules: ImageTestFamilyRules) {
  return {
    ...resolveFamilyOptions(draft, rules),
    text_encoder_dtype: rules.supportedTextEncoderDtypes.includes(draft.text_encoder_dtype) ? draft.text_encoder_dtype : "same",
  };
}

export function resolveImageTestQwenTask(value: string) {
  return value === "edit" ? "edit" : "t2i";
}

export function resolveImageTestConfigDefaults(config: MergedTrainingConfig, rules: ImageTestFamilyRules) {
  const resolution = Number(config.resolution) > 0 ? String(config.resolution) : "1024";
  const precision = String(config.precision_preference || "bf16").toLowerCase();
  return {
    width: resolution, height: resolution,
    infer_steps: String(config.sample_steps ?? config.infer_steps ?? 28),
    guidance_scale: String(config.guidance_scale ?? config.cfg_scale ?? 4),
    ...resolveFamilyOptions({
      sampler: String(config.sample_sampler || "euler").toLowerCase(),
      attn_mode: String(config.attn_mode || rules.defaultAttentionMode).toLowerCase(),
      runtime_dtype: IMAGE_TEST_RUNTIME_DTYPES.some((dtype) => dtype === precision) ? precision : "bf16",
    }, rules),
    qwen_image_2_1_task: resolveImageTestQwenTask(String(config.qwen_image_2_1_task ?? "t2i").toLowerCase()),
    moss_te_quantization: (["bf16", "auto"].includes(String(config.moss_te_quantization ?? "nf4").toLowerCase()) ? String(config.moss_te_quantization).toLowerCase() : "nf4"),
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
