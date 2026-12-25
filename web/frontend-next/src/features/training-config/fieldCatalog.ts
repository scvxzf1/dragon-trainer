import {
  FIELD_LABEL_ZH,
  FIELD_OPTIONS,
  FIELD_OPTION_LABELS,
} from "./domain/labels-options.js";
import {
  CONFIG_FORM_MERGED_FIELDS,
  DEPRECATED_CONFIG_FORM_FIELDS,
  RETIRED_CONFIG_FORM_FIELDS,
} from "./domain/defaults.js";
import { configFieldInputKind, normalizeBooleanConfigValue } from "./domain/config-field-types.js";
import { CONFIG_FIELD_CATALOG } from "./domain/config-field-catalog.js";
import { configFieldDisclosure } from "./domain/config-field-disclosure-rules.js";
import { displayConfigValue } from "./domain/config-values.js";
import {
  configFieldAvailability,
  resolveConfigAdapterKind,
} from "./domain/config-field-availability.js";
import {
  modelFamilyCapability,
  modelFamilyCapabilities,
  modelFamilyFromValues,
  modelFamilyOptionSupported,
  normalizeModelFamily,
} from "./domain/model-family.js";
import {
  configureModelCapabilities,
  fetchModelCapabilities,
  modelCapabilitiesQueryKey,
  type ModelCapability,
} from "../../api/modelCapabilities";
import { isScopeHiddenInApplicable } from "./fieldHierarchy";
import {
  sameTrainingValue,
  TRAINING_FIELDS,
  type TrainingDraft,
  type TrainingFieldSpec,
} from "./trainingForm";

export type FieldAvailability = {
  visible: boolean;
  enabled: boolean;
  reason: string;
  code: string | null;
};

export { modelCapabilitiesQueryKey };

const HIDDEN_AVAILABILITY_CODES = new Set([
  "method-context",
  "method-scope",
  "spd-method",
  "chimera-method",
  "ip-adapter-method",
  "adapter-family",
  "lokr-adapter",
  "vera-adapter",
  "dora-adapter",
]);

const LORA_FAMILY_METHODS = new Set([
  "lora",
  "glora",
  "loha",
  "lokr",
  "ortholora",
  "tlora",
  "hydralora",
  "reft",
  "chimera",
]);

const STANDALONE_METHODS = new Set(["ip_adapter", "easycontrol", "soft_tokens", "spd"]);
const LORA_EXTENSION_ENTRY_KEYS = new Set([
  "use_moe_style",
  "use_ortho",
  "use_timestep_mask",
  "add_reft",
  "use_chimera_hydra",
]);
const EXPLICIT_TRAINING_FIELD_KEYS = new Set(TRAINING_FIELDS.map((field) => field.key));

function isChoiceEnabled(value: unknown): boolean {
  if (value === true || value === 1) return true;
  return !["", "0", "false", "none", "off", "disabled"].includes(String(value ?? "").trim().toLowerCase());
}

/**
 * Resolve the active training algorithm from draft values first, falling back to
 * known method names so arbitrary imported filenames (e.g. `8-17-测试.toml`)
 * never masquerade as unknown methods and hide LoRA/LoKr/LoHa controls.
 */
export function resolveEffectiveTrainingMethod(
  values: Record<string, unknown>,
  fileMethod?: string,
): string {
  const networkModule = String(values.network_module ?? "").trim().toLowerCase();
  if (networkModule === "networks.methods.ip_adapter") return "ip_adapter";
  if (networkModule === "networks.methods.easycontrol") return "easycontrol";
  if (networkModule === "networks.methods.soft_tokens") return "soft_tokens";

  const rawMethod = String(fileMethod || "lora").trim().toLowerCase();
  if (!networkModule && STANDALONE_METHODS.has(rawMethod)) return rawMethod;
  if (rawMethod === "spd" && networkModule !== "networks.lora_anima") return "spd";

  if (normalizeBooleanConfigValue("use_chimera_hydra", values.use_chimera_hydra)) return "chimera";
  if (isChoiceEnabled(values.use_moe_style)) return "hydralora";
  if (normalizeBooleanConfigValue("add_reft", values.add_reft)) return "reft";
  if (normalizeBooleanConfigValue("use_timestep_mask", values.use_timestep_mask)) return "tlora";
  if (normalizeBooleanConfigValue("use_ortho", values.use_ortho)) return "ortholora";

  if (LORA_FAMILY_METHODS.has(rawMethod)) return rawMethod;
  if (rawMethod.startsWith("hydralora")) return "hydralora";
  if (rawMethod.startsWith("tlora")) return "tlora";
  if (rawMethod.startsWith("ortholora")) return "ortholora";
  if (rawMethod.includes("chimera")) return "chimera";
  return "lora";
}

// Reuse metadata only; none of the legacy DOM runtime is mounted in React.
export function fieldsForConfig(
  config: Record<string, unknown>,
): TrainingFieldSpec[] {
  const fields = new Map(TRAINING_FIELDS.map((field) => [field.key, field]));
  for (const key of new Set([
    ...Object.keys(CONFIG_FIELD_CATALOG),
    ...Object.keys(config),
  ])) {
    if (fields.has(key)) continue;
    if (key === "general" || key === "datasets" || key.includes(".")) continue;
    const value = displayConfigValue(key, config);
    const options = FIELD_OPTIONS[key];
    const kind = configFieldInputKind(key, value, options);
    fields.set(key, {
      key,
      label: FIELD_LABEL_ZH[key] || key,
      group: CONFIG_FIELD_CATALOG[key]?.stage || "training",
      kind,
      options: options?.map(String),
      min: key === "caption_tag_dropout_rate" ? 0 : undefined,
      max: key === "caption_tag_dropout_rate" ? 1 : undefined,
      step: key === "caption_tag_dropout_rate" ? 0.01 : kind === "number" ? "any" : undefined,
    });
  }
  return [...fields.values()].map((field) => {
    if (CONFIG_FIELD_CATALOG[field.key]?.cluster === "preprocess") field = { ...field, group: "input" };
    const options = FIELD_OPTIONS[field.key];
    const optionLabels = field.optionLabels || FIELD_OPTION_LABELS[field.key];
    const withLabels = optionLabels ? { ...field, optionLabels } : field;
    return withLabels.kind === "select" &&
      options?.every((value) => typeof value === "string")
      ? { ...withLabels, options: options as string[] }
      : withLabels;
  });
}

export async function fetchFieldCapabilities(signal?: AbortSignal) {
  const payload = await fetchModelCapabilities(signal);
  configureModelCapabilities(payload);
  return payload;
}

export function fieldAvailability(
  key: string,
  values: Record<string, unknown>,
  method: string,
): FieldAvailability {
  const normalizedFamily = normalizeModelFamily(modelFamilyFromValues(values));
  const familyCapability: Partial<ModelCapability> | null = modelFamilyCapability(normalizedFamily);
  const taskOwner = modelFamilyCapabilities().find((capability) => capability.training_task_key === key)
    || (key === "qwen_image_2_1_task"
      ? modelFamilyCapabilities().find((capability) => capability.name === "qwen_image_2_1")
      : undefined);
  // An explicit null means this family has no task selector. Older catalogs omit the key.
  const taskKey = familyCapability?.training_task_key;
  const ownsLegacyTask = taskOwner?.name === normalizedFamily && taskKey === undefined;
  if (
    ownsLegacyTask
    && !modelFamilyOptionSupported(key, normalizedFamily, String(values[key] ?? "t2i"), { values })
  ) {
    return {
      visible: true,
      enabled: true,
      reason: "当前 Qwen 任务不受支持，请选择已声明的训练任务。",
      code: "qwen-task-unsupported",
    };
  }
  if (
    taskOwner
    && taskKey !== key
    && !ownsLegacyTask
  ) {
    return {
      visible: false,
      enabled: false,
      reason: "Qwen 任务仅适用于 qwen_image_2_1；先选择该模型族。",
      code: "qwen-task-family",
    };
  }
  const effectiveMethod = resolveEffectiveTrainingMethod(values, method);
  const adapter = resolveConfigAdapterKind(values);
  const context = {
    values,
    method: effectiveMethod,
    adapter,
    modelFamily: normalizedFamily || "（空）",
    baseCompute: values.base_compute || "bf16",
    maxTrainEpochsConfigured: Number(values.max_train_epochs) > 0,
    dimFromWeights: normalizeBooleanConfigValue("dim_from_weights", values.dim_from_weights),
    networkWeights: String(values.network_weights || ""),
  };

  if (familyCapability && LORA_FAMILY_METHODS.has(effectiveMethod)) {
    if (
      key === "dora_wd" &&
      effectiveMethod === "lora" &&
      adapter === "lora" &&
      modelFamilyOptionSupported("dora_wd", normalizedFamily, "true", { values })
    ) {
      return { visible: true, enabled: true, reason: "", code: null };
    }
    if (LORA_EXTENSION_ENTRY_KEYS.has(key)) {
      const supported =
        key === "use_chimera_hydra"
          ? familyCapability.supports_method_adapters === true
          : familyCapability.plain_lora_only !== true;
      if (supported) {
        return { visible: true, enabled: true, reason: "", code: null };
      }
    }
  }

  const result = configFieldAvailability(key, context) as {
    visible?: boolean;
    enabled?: boolean;
    reason?: string;
    code?: string | null;
  };
  const disclosure = CONFIG_FIELD_CATALOG[key] || !EXPLICIT_TRAINING_FIELD_KEYS.has(key)
    ? configFieldDisclosure(key, context)
    : { visible: true, reason: "", code: null };
  const hidden = disclosure.visible === false;
  const code = hidden ? disclosure.code : result.code || null;
  const visible = !hidden && (result.visible ?? !HIDDEN_AVAILABILITY_CODES.has(code || ""));
  return {
    visible,
    enabled: visible && result.enabled !== false,
    reason: hidden ? disclosure.reason : result.reason || "",
    code,
  };
}

export function availableFieldOptions(
  field: TrainingFieldSpec,
  family: string,
  values?: Record<string, unknown>,
) {
  return field.options?.filter((option) =>
    modelFamilyOptionSupported(field.key, family, option, { values }),
  );
}

export function filterTrainingFields(
  fields: TrainingFieldSpec[],
  draft: TrainingDraft,
  baseline: TrainingDraft,
  search: string,
  view: string,
  method: string,
) {
  const query = search.trim().toLowerCase();
  return fields.filter((field) => {
    const changed = !sameTrainingValue(
      draft[field.key],
      baseline[field.key],
      field.kind,
    );
    const availability = fieldAvailability(field.key, draft, method);
    const matches = !query || `${field.label} ${field.key}`.toLowerCase().includes(query);
    if (!matches) return false;
    // Family-owned fields stay out of the audit view when the active family does not own them.
    if (!availability.visible && /(?:^|-)family$/.test(availability.code || "")) {
      return false;
    }
    if (availability.code === "auto-block-swap-disabled") return false;
    if (view === "all") return true;
    if (view === "changed") return changed;
    if (
      !changed &&
      (CONFIG_FORM_MERGED_FIELDS.has(field.key) ||
        DEPRECATED_CONFIG_FORM_FIELDS.has(field.key) ||
        RETIRED_CONFIG_FORM_FIELDS.has(field.key))
    ) {
      return false;
    }
    if (!query && isScopeHiddenInApplicable(field, draft, baseline)) return false;
    return availability.visible;
  });
}
