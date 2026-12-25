import { describe, expect, it } from "vitest";

import { FIELD_OPTION_LABELS, FIELD_OPTIONS } from "../training-config/domain/labels-options.js";
import * as labelCatalogModule from "../training-config/domain/labels-options.js";
import {
  configureModelFamilyCapabilities,
  FALLBACK_MODEL_FAMILIES,
} from "../training-config/domain/model-family.js";
import { TRAINING_FIELDS } from "../training-config/trainingFields";
import { formatModelFamilyBadge } from "./historyDisplay";

const labelCatalog = labelCatalogModule as unknown as {
  modelFamilyOptionsForCatalog: (catalog: Array<{ name: string }>) => string[];
  modelFamilyOptionLabelsForCatalog: (catalog: Array<{ name: string; display_name?: string }>) => Record<string, string>;
};

describe("model-family display catalog", () => {
  it("preserves the five existing labels and history badges byte-for-byte", () => {
    expect(FIELD_OPTIONS.model_family).toEqual([
      "moss_image",
      "anima",
      "krea2_raw",
      "z_image",
      "qwen_image_2_1",
    ]);
    expect(FIELD_OPTION_LABELS.model_family).toEqual({
      moss_image: "MOSS-Image",
      anima: "Anima",
      krea2_raw: "Krea-2 Raw",
      z_image: "Z-Image",
      qwen_image_2_1: "Qwen-Image 2.1",
    });
    const familyField = TRAINING_FIELDS.find((field) => field.key === "model_family");
    expect(familyField?.options).toEqual(FIELD_OPTIONS.model_family);
    expect(familyField?.optionLabels).toEqual(FIELD_OPTION_LABELS.model_family);
    expect(["anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image"].map(formatModelFamilyBadge))
      .toEqual(["Anima", "Krea-2", "Z-Image", "Qwen 2.1", "MOSS"]);
    expect(["krea2", "zimage", "qwen21", "moss"].map(formatModelFamilyBadge))
      .toEqual(["Krea-2", "Z-Image", "Qwen 2.1", "MOSS"]);
    expect(["", "   ", null, undefined].map(formatModelFamilyBadge)).toEqual(["", "", "", ""]);
    expect(formatModelFamilyBadge("future-family")).toBe("future_family");
    expect(formatModelFamilyBadge("future-family")).not.toBe("Anima");
  });

  it("uses a registered sixth family and keeps unknown families fail-closed", () => {
    const sixth = { name: "sixth_image", display_name: "Sixth Image", aliases: ["sixth_alias"] };
    try {
      const registered = configureModelFamilyCapabilities([...FALLBACK_MODEL_FAMILIES, sixth]) as Array<{
        name: string;
        display_name?: string;
      }>;
      expect(FIELD_OPTIONS.model_family).toContain("sixth_image");
      expect(FIELD_OPTION_LABELS.model_family.sixth_image).toBe("Sixth Image");
      expect(TRAINING_FIELDS.find((field) => field.key === "model_family")?.options)
        .toContain("sixth_image");
      expect(labelCatalog.modelFamilyOptionsForCatalog(registered)).toContain("sixth_image");
      expect(labelCatalog.modelFamilyOptionLabelsForCatalog(registered).sixth_image).toBe("Sixth Image");
      expect(formatModelFamilyBadge(" SIXTH-ALIAS ")).toBe("Sixth Image");
      expect(formatModelFamilyBadge("future_family")).toBe("future_family");
      expect(formatModelFamilyBadge("future_family")).not.toBe("Anima");
    } finally {
      configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
    }
  });
});
