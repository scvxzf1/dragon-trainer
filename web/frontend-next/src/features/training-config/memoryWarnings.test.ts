import { expect, it } from "vitest";
import {
  configureModelFamilyCapabilities,
  FALLBACK_MODEL_FAMILIES,
} from "./domain/model-family.js";
import { memoryWarningDetails } from "./memoryWarnings";
import type { TrainingDraft } from "./trainingForm";

function hasWarning(draft: TrainingDraft, key: string) {
  return memoryWarningDetails(draft).some((item) => item.key === key);
}

it.each([
  ["moss", 0, true],
  ["qwen21", 1, true],
  ["qwen21", 0, false],
  ["krea2", 1, false],
  ["zimage", 1, false],
  ["", 1, false],
  ["   ", 1, false],
  ["future_family", 1, false],
] as const)("applies checkpoint warnings only to registered family contracts %j", (model_family, blocks_to_swap, expected) => {
  expect(hasWarning({ model_family, blocks_to_swap, gradient_checkpointing: false }, "gradient_checkpointing"))
    .toBe(expected);
});

it.each(["krea2", "krea2_raw"] as const)("allows NF4 for the registered %s family", (model_family) => {
  expect(hasWarning({ model_family, base_compute: "nf4" }, "base_compute")).toBe(false);
});

it.each(["anima", "qwen21", "moss", "", "   ", "future_family"] as const)(
  "fails NF4 closed for %j without a declared runtime support list",
  (model_family) => {
    expect(hasWarning({ model_family, base_compute: "nf4" }, "base_compute")).toBe(true);
  },
);

it("restores the default catalog after a sixth-family registration", () => {
  const sixth = {
    name: "sixth_image",
    display_name: "Sixth Image",
    aliases: ["sixth_alias"],
    ui_constraints: { runtime_base_compute: ["bf16", "nf4"] },
  };
  try {
    configureModelFamilyCapabilities([...FALLBACK_MODEL_FAMILIES, sixth]);
    expect(hasWarning({ model_family: "sixth_alias", base_compute: "nf4" }, "base_compute")).toBe(false);
  } finally {
    configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
  }
  expect(hasWarning({ model_family: "sixth_alias", base_compute: "nf4" }, "base_compute")).toBe(true);
});
