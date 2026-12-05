import type { TrainingFieldSpec } from "./trainingForm";

export type TrainingFieldLayout = {
  span: "single" | "wide";
  width: "compact" | "wide";
};
export type TrainingGridColumns = 12;

/** Short-value text fields stay compact instead of occupying a wide row track. */
const COMPACT_TEXT_KEYS = new Set([
  "caption_extension",
  "path_pattern",
  "preprocess_vae_cache_batch_size",
  "preprocess_text_cache_batch_size",
  "diff_output_preservation_trigger",
  "diff_output_preservation_class",
]);

/** Long path/expression text and JSON fields take double span; short fields stay single. */
export function getTrainingFieldLayout(
  field: Pick<TrainingFieldSpec, "key" | "kind">,
  _groupTotalCount: number,
): TrainingFieldLayout {
  if (COMPACT_TEXT_KEYS.has(field.key)) {
    return { span: "single", width: "compact" };
  }
  return field.kind === "text" || field.kind === "json"
    ? { span: "wide", width: "wide" }
    : { span: "single", width: "compact" };
}

export function getTrainingGridColumns(
  _fields: Array<Pick<TrainingFieldSpec, "key" | "kind">>,
): TrainingGridColumns {
  return 12;
}
