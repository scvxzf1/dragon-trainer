import { expect, it } from "vitest";
import { configFieldAvailability } from "./domain/config-field-availability.js";
import { displayConfigValue, MOSS_COMPUTE_PROFILES } from "./domain/config-values.js";
import { fieldsForConfig } from "./fieldCatalog";
import { linkedTrainingPatch, restoreKnownFormDefaults } from "./trainingForm";

it("expands moss_compute_profile across all three arms and tracks manual edits", () => {
  const base = {
    model_family: "moss_image",
    pipeline_parallel: false,
    moss_compute_profile: "jetfire_fused_sr",
    ...MOSS_COMPUTE_PROFILES.jetfire_fused_sr,
  };

  const armB = { ...base, ...linkedTrainingPatch(base, { moss_compute_profile: "jetfire_pure" }) };
  expect(armB).toMatchObject({ moss_compute_profile: "jetfire_pure", ...MOSS_COMPUTE_PROFILES.jetfire_pure });

  const armA = { ...armB, ...linkedTrainingPatch(armB, { moss_compute_profile: "bf16" }) };
  expect(armA).toMatchObject({ moss_compute_profile: "bf16", ...MOSS_COMPUTE_PROFILES.bf16 });

  const backToC = { ...armA, ...linkedTrainingPatch(armA, { moss_compute_profile: "jetfire_fused_sr" }) };
  expect(backToC).toMatchObject({ moss_compute_profile: "jetfire_fused_sr", ...MOSS_COMPUTE_PROFILES.jetfire_fused_sr });

  const tweaked = { ...backToC, ...linkedTrainingPatch(backToC, { jetfire_stochastic_rounding: false }) };
  expect(tweaked.moss_compute_profile).toBe("custom");

  const toPure = {
    ...tweaked,
    ...linkedTrainingPatch(tweaked, { jetfire_fused_nonlinear: false, moss_triton_fusion: "off" }),
  };
  expect(toPure.moss_compute_profile).toBe("jetfire_pure");
});

it("scopes moss_compute_profile visibility and restores Arm C defaults on MOSS only", () => {
  expect(configFieldAvailability("moss_compute_profile", { modelFamily: "moss_image" }).enabled).toBe(true);
  expect(configFieldAvailability("moss_compute_profile", { modelFamily: "anima" }).visible).toBe(false);
  expect(configFieldAvailability("moss_compute_profile", {
    modelFamily: "moss_image",
    values: { pipeline_parallel: true },
  }).enabled).toBe(false);

  expect(displayConfigValue("moss_compute_profile", { model_family: "moss_image" })).toBe("jetfire_fused_sr");
  expect(displayConfigValue("moss_compute_profile", { model_family: "moss_image", pipeline_parallel: true })).toBe("custom");
  expect(displayConfigValue("moss_compute_profile", { model_family: "anima" })).toBe("custom");

  const editable = new Set([
    "moss_compute_profile",
    "base_compute",
    "jetfire_stochastic_rounding",
    "jetfire_fused_nonlinear",
    "moss_triton_fusion",
  ]);
  const restoredMoss = restoreKnownFormDefaults(
    { model_family: "moss_image", moss_compute_profile: "bf16", base_compute: "bf16" },
    fieldsForConfig({ model_family: "moss_image" }),
    editable,
  );
  expect(restoredMoss).toMatchObject({
    moss_compute_profile: "jetfire_fused_sr",
    base_compute: "w8a8_jetfire",
    jetfire_stochastic_rounding: true,
    jetfire_fused_nonlinear: true,
    moss_triton_fusion: "all",
  });
});
