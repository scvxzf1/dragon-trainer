import { parse } from "smol-toml";
import {
  displayConfigValue,
  inferMossComputeProfile,
  isMossFamilyName,
  MOSS_COMPUTE_PROFILES,
  prepareConfigPatch,
} from "./domain/config-values.js";
import { configFieldAvailability } from "./domain/config-field-availability.js";
import { normalizeBooleanConfigValue } from "./domain/config-field-types.js";
import { FORM_UI_DEFAULTS } from "./domain/defaults.js";
import { normalizeModelFamily } from "./domain/model-family.js";
import {
  TRAINING_FIELDS,
  type TrainingDraft,
  type TrainingFieldKind,
  type TrainingFieldSpec,
} from "./trainingFields";

export { TRAINING_FIELDS, type TrainingDraft, type TrainingFieldKind, type TrainingFieldSpec };

function jetfireFusionAvailable({ model_family: modelFamily, base_compute: baseCompute }: TrainingDraft) {
  return Boolean(modelFamily) && configFieldAvailability("jetfire_fused_nonlinear", {
    modelFamily, baseCompute,
  }).enabled;
}

export function jetfireFusionDefault(draft: TrainingDraft) {
  if (!jetfireFusionAvailable(draft)) return false;
  if (!["anima", "z_image"].includes(normalizeModelFamily(draft.model_family)) ||
      normalizeBooleanConfigValue("torch_compile", draft.torch_compile, false)) return true;
  // Dense inputs let Anima combine gate + AdaLN. Z-Image was faster with DiT auto alone on SM86.
  const mode = String(draft.dit_triton_fusion ?? "off").trim().toLowerCase();
  return !["auto", "all", "on", "true", "1"].includes(mode) &&
    !mode.split(",").some((token) => token.trim() === "norm");
}

const MOSS_PROFILE_CHILD_KEYS = [
  "base_compute",
  "qtip_jetfire",
  "qtip_jetfire_scale",
  "qtip_jetfire_backward_scale",
  "qtip_jetfire_stochastic_rounding",
  "qtip_jetfire_shared_qkv",
  "jetfire_mode",
  "jetfire_scope",
  "jetfire_backward_scale",
  "jetfire_stochastic_rounding",
  "jetfire_fused_nonlinear",
  "moss_triton_fusion",
  "gradient_checkpointing",
  "selective_checkpoint",
];

// Only link edits to the parent controls. Hydration and preset undo restore exact values.
export function linkedTrainingPatch(draft: TrainingDraft, patch: TrainingDraft, baseline?: TrainingDraft): TrainingDraft {
  const family = String((patch.model_family ?? draft.model_family) || "");
  if ("moss_compute_profile" in patch && isMossFamilyName(family)) {
    const profile = String(patch.moss_compute_profile ?? "custom").trim().toLowerCase();
    const preset = (MOSS_COMPUTE_PROFILES as Record<string, TrainingDraft>)[profile];
    if (preset) return { ...patch, moss_compute_profile: profile, ...preset };
    return patch;
  }
  let result = patch;
  if (!("jetfire_fused_nonlinear" in patch) && ("base_compute" in patch || "model_family" in patch)) {
    const next = { ...draft, ...patch };
    const eligible = jetfireFusionAvailable(next);
    if (eligible !== jetfireFusionAvailable(draft)) {
      const restored = baseline && next.model_family === baseline.model_family && next.base_compute === baseline.base_compute;
      if (restored || !eligible || jetfireFusionDefault(next)) {
        const fusion = restored ? baseline.jetfire_fused_nonlinear ?? false : eligible;
        if (fusion !== draft.jetfire_fused_nonlinear) {
          result = { ...patch, jetfire_fused_nonlinear: fusion };
        }
      }
    }
  }
  if (
    isMossFamilyName(draft.model_family) &&
    isMossFamilyName(family) &&
    MOSS_PROFILE_CHILD_KEYS.some((key) => key in result) &&
    !("moss_compute_profile" in result)
  ) {
    const inferred = inferMossComputeProfile({ ...draft, ...result });
    if (inferred !== String(draft.moss_compute_profile ?? "custom").trim().toLowerCase()) {
      result = { ...result, moss_compute_profile: inferred };
    }
  }
  return result;
}

export function sameTrainingValue(
  a: TrainingDraft[string],
  b: TrainingDraft[string],
  kind?: TrainingFieldKind,
) {
  if (Object.is(a, b) && (a === undefined || a === null || a === "")) return true;
  if (kind === "json") {
    try {
      return (
        JSON.stringify(JSON.parse(String(a))) ===
        JSON.stringify(JSON.parse(String(b)))
      );
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      console.warn(`[training-form] JSON 比较失败，按已修改处理：${message}`);
      return false;
    }
  }
  if (Object.is(a, b)) return true;
  if (kind === "number" && a !== "" && b !== "") return Number(a) === Number(b);
  return false;
}

export function draftFromMerged(
  config: Record<string, unknown>,
  fields = TRAINING_FIELDS,
): TrainingDraft {
  const draft = Object.fromEntries(
    fields.map((field) => [
      field.key,
      formValue(field, displayConfigValue(field.key, config)),
    ]),
  ) as TrainingDraft;
  if (
    (config.pipeline_parallel === true || config.pipeline_parallel === "true") &&
    (config.seed === undefined || config.seed === null)
  ) {
    // PP identity must be explicit; do not render the non-PP UI default 42.
    draft.seed = "";
  }
  // Resume is not a form control, but hotstart must be able to clear a saved resume.
  if (typeof config.resume === "string") draft.resume = config.resume;
  return draft;
}

const FAMILY_SCOPED_DEFAULT_KEYS = new Set([
  "caption_tag_dropout_rate",
  "moss_compute_profile",
  "base_compute",
  "jetfire_mode",
  "jetfire_scope",
  "jetfire_backward_scale",
  "jetfire_stochastic_rounding",
  "jetfire_fused_nonlinear",
  "moss_triton_fusion",
]);

export function restoreKnownFormDefaults(
  draft: TrainingDraft,
  fields: TrainingFieldSpec[],
  editableKeys: ReadonlySet<string>,
): TrainingDraft {
  const defaults = FORM_UI_DEFAULTS as Record<string, unknown>;
  const changes = Object.fromEntries(
    fields
      .filter((field) => editableKeys.has(field.key) && Object.hasOwn(defaults, field.key))
      .map((field) => {
        const value = FAMILY_SCOPED_DEFAULT_KEYS.has(field.key)
          ? displayConfigValue(field.key, {
              model_family: draft.model_family,
              pipeline_parallel: draft.pipeline_parallel,
            })
          : defaults[field.key];
        return [
          field.key,
          field.kind === "json" ? JSON.stringify(value, null, 2) : value,
        ];
      }),
  ) as TrainingDraft;
  return { ...draft, ...changes };
}

export function trainingPatchValues(
  draft: TrainingDraft,
  baseline: TrainingDraft,
  fields = TRAINING_FIELDS,
  original: Record<string, unknown> = {},
) {
  const kinds = new Map(fields.map((field) => [field.key, field.kind]));
  const changes = Object.fromEntries(
    Object.entries(draft)
      .filter(
        ([key, value]) =>
          !sameTrainingValue(value, baseline[key], kinds.get(key)),
      )
      .map(([key, value]) => [
        key,
        kinds.get(key) === "json" ? JSON.parse(String(value)) : value,
      ]),
  );
  if (draft.pipeline_parallel === true || draft.pipeline_parallel === "true") {
    const seed = draft.seed;
    if (
      typeof seed !== "number" ||
      !Number.isInteger(seed) ||
      seed < 0 ||
      seed > 0xFFFFFFFF
    ) {
      throw new Error("流水线并行需要 0..2**32-1 的显式整数 seed");
    }
    // The UI default (42) equals the hydration baseline, so a diff-only patch
    // would drop it; PP identity requires the seed to be explicit on disk.
    changes.seed = seed;
  }
  // Start from explicitly edited raw arguments when both editors change the same payload.
  return prepareConfigPatch(changes, {
    ...original,
    ...(changes.network_args ? { network_args: changes.network_args } : {}),
  });
}


export type RawConfigOwnKeysStatus = "empty" | "parsed" | "parse-error";

export type RawConfigOwnKeysResult = {
  keys: Set<string>;
  status: RawConfigOwnKeysStatus;
  errorMessage?: string;
};

export function inspectRawConfigOwnKeys(content: string): RawConfigOwnKeysResult {
  if (!content.trim()) return { keys: new Set(), status: "empty" };
  try {
    return {
      keys: new Set(
        Object.entries(parse(content))
          .filter(
            ([, value]) => typeof value !== "object" || Array.isArray(value),
          )
          .map(([key]) => key),
      ),
      status: "parsed",
    };
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    console.warn(`[training-form] TOML 解析失败，显式字段归属不可用：${message}`);
    return { keys: new Set(), status: "parse-error", errorMessage: message };
  }
}

export function rawConfigOwnKeys(content: string) {
  return inspectRawConfigOwnKeys(content).keys;
}

export function importedTrainingPath(name: string) {
  const stem = name
    .trim()
    .replace(/\.toml$/i, "")
    .replace(/[^\w\u3400-\u9fff.-]+/g, "_")
    .replace(/^[._-]+|[._-]+$/g, "");
  return stem ? `configs/imported/${stem}.toml` : "";
}

function formValue(
  field: TrainingFieldSpec,
  value: unknown,
): string | number | boolean {
  const resolved = value === undefined || value === null ||
    (value === "" && field.defaultValue !== undefined)
    ? field.defaultValue
    : value;
  if (field.kind === "json") return JSON.stringify(resolved ?? [], null, 2);
  if (field.kind === "boolean") return normalizeBooleanConfigValue(field.key, resolved);
  if (field.kind === "number")
    return resolved === undefined || resolved === null || resolved === ""
      ? ""
      : Number(resolved);
  if (resolved === undefined || resolved === null) return "";
  return String(resolved);
}
