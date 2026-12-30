import { expect, it } from "vitest";
import { configFieldAvailability } from "./domain/config-field-availability.js";
import { displayConfigValue, inferMossComputeProfile, MOSS_COMPUTE_PROFILES } from "./domain/config-values.js";
import { fieldsForConfig } from "./fieldCatalog";
import { linkedTrainingPatch, restoreKnownFormDefaults } from "./trainingForm";

it("offers QTIP-4b in the field catalog and keeps 8-bit Jetfire as the MOSS default", () => {
  const moss = { model_family: "moss_image" };
  const field = fieldsForConfig(moss).find(({ key }) => key === "moss_compute_profile");
  expect(field?.options).toContain("qtip_4b_jetfire");
  expect(field?.optionLabels?.qtip_4b_jetfire).toBe("QTIP-4b + Block INT8（低显存推荐 · 需 4-bit 权重）");
  expect(displayConfigValue("moss_compute_profile", moss)).toBe("jetfire_fused_sr");
  expect(displayConfigValue("base_compute", moss)).toBe("w8a8_jetfire");
});

it("expands the exact QTIP-4b patch and recognizes only the complete preset", () => {
  const base = { model_family: "moss_image", ...MOSS_COMPUTE_PROFILES.jetfire_fused_sr };
  const patch = linkedTrainingPatch(base, { moss_compute_profile: "qtip_4b_jetfire" });
  expect(patch).toStrictEqual({
    moss_compute_profile: "qtip_4b_jetfire",
    base_compute: "bf16",
    qtip_jetfire: true,
    qtip_jetfire_scale: "e8m0",
    qtip_jetfire_backward_scale: "fp32",
    qtip_jetfire_stochastic_rounding: true,
    qtip_jetfire_shared_qkv: true,
    moss_triton_fusion: "all",
    gradient_checkpointing: false,
    selective_checkpoint: "retain_attention",
  });
  const draft = { ...base, ...patch };
  expect(inferMossComputeProfile(draft)).toBe("qtip_4b_jetfire");
  expect(inferMossComputeProfile({ ...draft, qtip_jetfire: false })).toBe("custom");
  expect(inferMossComputeProfile({ ...draft, gradient_checkpointing: undefined })).toBe("custom");
  expect(inferMossComputeProfile({ ...draft, qtip_jetfire_shared_qkv: false })).toBe("custom");
  expect(inferMossComputeProfile({ ...draft, selective_checkpoint: "off" })).toBe("custom");
  expect(linkedTrainingPatch(draft, { moss_triton_fusion: "off" }).moss_compute_profile).toBe("custom");
  expect(linkedTrainingPatch(draft, { moss_compute_profile: "custom" })).toEqual({ moss_compute_profile: "custom" });
});

it.each(["jetfire_fused_sr", "jetfire_pure", "bf16"])("disables QTIP when switching back to %s", (profile) => {
  const draft = { model_family: "moss_image", ...MOSS_COMPUTE_PROFILES.qtip_4b_jetfire };
  const patch = linkedTrainingPatch(draft, { moss_compute_profile: profile });
  expect(patch.qtip_jetfire).toBe(false);
  expect(inferMossComputeProfile({ ...draft, ...patch })).toBe(profile);
});

it("expands the original three MOSS profiles and tracks manual edits", () => {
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
