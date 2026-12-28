import { describe, expect, it } from "vitest";

import { fieldAvailability, fieldsForConfig } from "../fieldCatalog";
import { FORM_UI_DEFAULTS } from "./defaults.js";
// @ts-expect-error Legacy domain JS modules do not yet ship TypeScript declarations.
import { configFieldCatalogEntry } from "./config-field-catalog.js";
import { FIELD_HELP_ADAPTERS_ZH } from "./help/adapters.js";
import { FIELD_HELP_SUMMARY_ZH } from "./field-help-summary.js";
// @ts-expect-error Legacy domain JS modules do not yet ship TypeScript declarations.
import { FIELD_LABEL_ZH, FIELD_OPTIONS, FIELD_OPTION_LABELS } from "./labels-options.js";

const KEY = "lora_target_preset";
const OPTIONS = ["attn_mlp", "attn", "all"];
const MODEL_FAMILIES = ["anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image"];

describe(KEY, () => {
  it("registers the default, complete options, and structured help", () => {
    expect(FORM_UI_DEFAULTS[KEY]).toBe("attn_mlp");
    expect(FIELD_OPTIONS[KEY]).toEqual(OPTIONS);
    expect(Object.keys(FIELD_OPTION_LABELS[KEY])).toEqual(OPTIONS);
    expect(FIELD_LABEL_ZH[KEY]).toBe("LoRA 注入范围预设");
    expect(configFieldCatalogEntry(KEY)).toMatchObject({ stage: "method", cluster: "capacity" });
    expect(FIELD_HELP_ADAPTERS_ZH[KEY]).toMatchObject({
      summary: expect.any(String),
      options: expect.arrayContaining(OPTIONS.map((value) => expect.objectContaining({ value }))),
      notes: expect.any(Array),
      relatedKeys: expect.arrayContaining(["network_dim", "network_alpha", "model_family"]),
    });
    expect(FIELD_HELP_SUMMARY_ZH[KEY]).toContain("五个模型族");
  });

  it("is visible and enabled for every model family, including all and train_adaln", () => {
    const field = fieldsForConfig({}).find((candidate) => candidate.key === KEY);
    expect(field).toMatchObject({ kind: "select", options: OPTIONS, group: "method" });
    for (const model_family of MODEL_FAMILIES) {
      for (const lora_target_preset of ["attn_mlp", "all"]) {
        expect(fieldAvailability(KEY, { model_family, lora_target_preset, train_adaln: true }, "lora"), model_family)
          .toMatchObject({ visible: true, enabled: true });
      }
    }
  });
});
