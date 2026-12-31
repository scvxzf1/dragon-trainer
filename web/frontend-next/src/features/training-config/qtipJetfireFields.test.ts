import { expect, it } from "vitest";
import { configFieldAvailability } from "./domain/config-field-availability.js";
import { FIELD_HELP_ZH } from "./domain/field-help.js";
import { configureModelFamilyCapabilities, FALLBACK_MODEL_FAMILIES } from "./domain/model-family.js";
import { fieldAvailability, fieldsForConfig, filterTrainingFields } from "./fieldCatalog";
import { TRAINING_FIELDS } from "./trainingFields";
import { partitionClusterFields } from "./fieldHierarchy";
import { groupResourceFields } from "./resourceGroups";
import { draftFromMerged, restoreKnownFormDefaults, trainingPatchValues } from "./trainingForm";

const families = ["moss_image", "krea2_raw", "z_image", "qwen_image_2_1"];
const defaults = {
  qtip_jetfire: false,
  qtip_jetfire_scale: "e8m0",
  qtip_jetfire_backward_scale: "fp32",
  qtip_jetfire_stochastic_rounding: false,
  qtip_jetfire_shared_qkv: true,
  qtip_jetfire_cache_mib: 0,
};
const children = Object.keys(defaults).filter((key) => key !== "qtip_jetfire");
const dxDefaults = { jetfire_dx_transpose_cache: true, jetfire_dx_transpose_cache_max_mib: 384 };
const dxKeys = Object.keys(dxDefaults);

it("registers the six standalone QTIP resource controls with localized options and help", () => {
  const fields = TRAINING_FIELDS.filter(({ key }) => key.startsWith("qtip_jetfire"));
  expect(fields).toMatchObject([
    { key: "qtip_jetfire", kind: "boolean", label: "QTIP + Block INT8" },
    { key: "qtip_jetfire_scale", kind: "select", label: "QTIP 前向尺度", options: ["e8m0", "fp32", "e8m0_k128"] },
    { key: "qtip_jetfire_backward_scale", kind: "select", label: "QTIP 反向尺度", options: ["fp32", "e8m0"] },
    { key: "qtip_jetfire_stochastic_rounding", kind: "boolean", label: "QTIP 反向随机舍入 (SR)" },
    { key: "qtip_jetfire_shared_qkv", kind: "boolean", label: "QTIP 共享 QKV 输入旋转" },
    { key: "qtip_jetfire_cache_mib", kind: "number", label: "QTIP 解包缓存预算 (MiB)", min: 0, step: 64 },
  ]);
  const catalog = fieldsForConfig({});
  for (const { key, group, options } of fields) {
    expect(group, key).toBe("resources");
    expect(FIELD_HELP_ZH[key].summary, key).toBeTruthy();
    const labels = catalog.find((field) => field.key === key)?.optionLabels;
    for (const option of options ?? []) expect(labels?.[option], key).toMatch(/[\u4e00-\u9fff]/);
  }
});

it("hydrates CLI defaults without changing the default MOSS profile or emitting a patch", () => {
  const config = { model_family: "moss_image" };
  const fields = fieldsForConfig(config);
  const draft = draftFromMerged(config, fields);
  expect(draft).toMatchObject({ ...defaults, ...dxDefaults, moss_compute_profile: "jetfire_fused_sr", base_compute: "w8a8_jetfire" });
  expect(trainingPatchValues(draft, draft, fields)).toEqual({});
});

it.each(["anima", "unknown_family"])("locks QTIP on %s but allows disabling imported conflicts", (model_family) => {
  const values = { model_family, base_compute: "bf16" };
  expect(fieldAvailability("qtip_jetfire", values, "lora")).toMatchObject({
    visible: true, enabled: false, reason: expect.stringContaining("不支持 QTIP"),
  });
  const imported = { ...values, qtip_jetfire: true };
  expect(fieldAvailability("qtip_jetfire", imported, "lora")).toMatchObject({ visible: true, enabled: true });
  for (const key of [...children, ...dxKeys]) expect(fieldAvailability(key, imported, "lora").enabled, key).toBe(false);
});

it("prefers explicit QTIP capabilities and locks undeclared new families", () => {
  try {
    configureModelFamilyCapabilities([
      { name: "moss_image", ui_constraints: { supports_qtip_runtime: false } },
      { name: "new_family", ui_constraints: { supports_qtip_runtime: true } },
      { name: "undeclared_family", ui_constraints: {} },
    ]);
    const enabled = (modelFamily: string) =>
      configFieldAvailability("qtip_jetfire", { modelFamily, baseCompute: "bf16" }).enabled;
    expect(enabled("moss_image")).toBe(false);
    expect(enabled("new_family")).toBe(true);
    expect(enabled("undeclared_family")).toBe(false);
  } finally {
    configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
  }
});

it.each(families)("requires BF16 to enable QTIP on %s and keeps conflicts editable", (model_family) => {
  const values = { model_family, base_compute: "bf16", qtip_jetfire: false };
  expect(fieldAvailability("qtip_jetfire", values, "lora")).toMatchObject({ visible: true, enabled: true });
  for (const base_compute of ["w8a8_jetfire", "nf4"]) {
    const conflict = { ...values, base_compute };
    expect(fieldAvailability("qtip_jetfire", conflict, "lora")).toMatchObject({
      enabled: false, reason: expect.stringContaining('base_compute="bf16"'),
    });
    expect(fieldAvailability("qtip_jetfire", { ...conflict, qtip_jetfire: true }, "lora"))
      .toMatchObject({ visible: true, enabled: true, reason: expect.stringContaining("bf16") });
  }
});

it.each(families)("shows the QTIP and shared dX controls independently of the saved Jetfire mode on %s", (model_family) => {
  const values = { model_family, base_compute: "bf16", jetfire_mode: "forward_int8_backward_bf16" };
  for (const key of [...children, ...dxKeys]) {
    for (const qtip_jetfire of [false, "false", true, "true"]) {
      const active = qtip_jetfire === true || qtip_jetfire === "true";
      expect(fieldAvailability(key, { ...values, qtip_jetfire }, "lora"), key)
        .toMatchObject({ visible: active, enabled: active });
    }
  }
});

it("groups both caches under QTIP and round-trips explicit opt-outs separately from unpacking", () => {
  const config = { model_family: "krea2_raw", base_compute: "bf16", qtip_jetfire: true, qtip_jetfire_cache_mib: 128 };
  const fields = fieldsForConfig(config);
  const baseline = draftFromMerged(config, fields);
  const visible = filterTrainingFields(fields, baseline, baseline, "", "applicable", "lora");
  const compute = groupResourceFields(visible).find(({ id }) => id === "compute")!;
  const { items } = partitionClusterFields(compute.fields, {
    draft: baseline, baseline, ownKeys: new Set(), getAvailability: (key) => fieldAvailability(key, baseline, "lora"),
  });
  expect(items.find(({ field }) => field.key === "qtip_jetfire")?.children.map(({ key }) => key))
    .toEqual([...children, ...dxKeys]);
  const edits = { jetfire_dx_transpose_cache: false, jetfire_dx_transpose_cache_max_mib: 0 };
  const patch = trainingPatchValues({ ...baseline, ...edits }, baseline, fields, config);
  expect(patch).toEqual(edits);
  const reloaded = draftFromMerged({ ...config, ...patch, qtip_jetfire: false }, fields);
  expect(reloaded).toMatchObject({ ...edits, qtip_jetfire_cache_mib: 128 });
  expect(trainingPatchValues({ ...reloaded, base_compute: "block_int8" }, reloaded, fields))
    .toEqual({ base_compute: "w8a8_jetfire" });
  expect(restoreKnownFormDefaults(reloaded, fields, new Set(dxKeys))).toMatchObject(dxDefaults);
});

it("preserves hidden imported settings and saves only the user's edits", () => {
  const config = { model_family: "z_image", base_compute: "bf16", qtip_jetfire_shared_qkv: false, qtip_jetfire_cache_mib: 128 };
  const fields = fieldsForConfig(config);
  const baseline = draftFromMerged(config, fields);
  const draft = { ...baseline, qtip_jetfire: true };
  const visible = (values: typeof baseline) => filterTrainingFields(fields, values, baseline, "qtip_jetfire", "applicable", "lora")
    .map(({ key }) => key);
  expect(visible(baseline)).toEqual(["qtip_jetfire"]);
  expect(visible(draft)).toEqual(["qtip_jetfire", ...children]);
  expect(draft).toMatchObject({ qtip_jetfire_shared_qkv: false, qtip_jetfire_cache_mib: 128 });
  expect(trainingPatchValues({ ...draft, qtip_jetfire_cache_mib: 192 }, baseline, fields, config))
    .toEqual({ qtip_jetfire: true, qtip_jetfire_cache_mib: 192 });
});
