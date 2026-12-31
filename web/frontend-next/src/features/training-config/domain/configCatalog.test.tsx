import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";

import { fieldAvailability, fieldsForConfig } from "../fieldCatalog";
import { TrainingFieldEditor } from "../TrainingFieldEditor";
import { configFieldAvailability } from "../domain/config-field-availability.js";
import { configFieldDisclosure } from "../domain/config-field-disclosure-rules.js";
import { normalizeBooleanConfigValue } from "../domain/config-field-types.js";
import { draftFromMerged, trainingPatchValues } from "../trainingForm";
import { FIELD_HELP_SUMMARY_ZH } from "./field-help-summary.js";
// @ts-expect-error Legacy domain JS modules do not yet ship TypeScript declarations.
import { FIELD_OPTIONS } from "./labels-options.js";
// @ts-expect-error Legacy domain JS modules do not yet ship TypeScript declarations.
import { collectConfigDraftChanges, displayConfigValue, prepareConfigPatch } from "./config-values.js";
import { NETWORK_ARG_FIELD_MAP } from "./defaults.js";
// @ts-expect-error Legacy domain JS modules do not yet ship TypeScript declarations.
import { FORM_UI_PERSIST_DEFAULT_FIELDS, NETWORK_ARG_FIELD_SPECS } from "./defaults.js";

afterEach(cleanup);

it("uses declared true defaults only for missing booleans in sparse configs", () => {
  const keys = [
    "gradient_checkpointing", "reuse_dataset_cache_copy", "reuse_vae_latents",
    "reuse_text_encoder_cache", "use_vae_cache", "use_text_cache", "drop_lowres_images",
    "content_router_layer_norm", "freq_router_layer_norm", "enable_bucket",
    "network_train_unet_only", "dataloader_pin_memory", "persistent_data_loader_workers",
    "vae_disable_cache", "torch_compile",
  ];
  for (const key of keys) {
    expect(displayConfigValue(key, {}), key).toBe(true);
    expect(normalizeBooleanConfigValue(key, undefined, false), key).toBe(false);
    for (const value of ["", false, "false", 0]) {
      expect(displayConfigValue(key, { [key]: value }), key).toBe(false);
    }
  }
  const fields = fieldsForConfig({});
  const baseline = draftFromMerged({}, fields);
  expect(baseline).toMatchObject({ torch_compile: true, gradient_checkpointing: true });
  expect(trainingPatchValues(baseline, baseline, fields)).toEqual({});
  expect(trainingPatchValues({ ...baseline, torch_compile: false }, baseline, fields))
    .toEqual({ torch_compile: false });
});

it("gates shared Triton fusion for pipeline parallelism and compilation", () => {
  for (const [context, code] of [
    [{ values: { dit_triton_fusion: "off", pipeline_parallel: true } }, "dit-triton-fusion-pipeline-parallel"],
    [{ values: { dit_triton_fusion: "off", torch_compile: true } }, "dit-triton-fusion-torch-compile"],
  ] as const) {
    expect(configFieldAvailability("dit_triton_fusion", context)).toMatchObject({
      enabled: false, code,
    });
  }
  expect(configFieldAvailability("dit_triton_fusion", {
    values: { dit_triton_fusion: "auto", pipeline_parallel: true, torch_compile: true },
  })).toMatchObject({ enabled: true, code: null });
});

it.each(["rope", "auto", "all", "norm,rope"])("keeps MOSS fusion editable with dit_triton_fusion=%s", (dit) => {
  for (const moss of ["off", "all", "norm", "situ"]) {
    const context = {
      modelFamily: "moss_image",
      values: { dit_triton_fusion: dit, moss_triton_fusion: moss },
    };
    for (const key of ["moss_triton_fusion", "dit_triton_fusion"]) {
      expect(configFieldAvailability(key, context)).toMatchObject({ enabled: true, code: null });
    }
  }
});

const jetfireSelectFields = [
  ["jetfire_mode", ["bidirectional_int8", "forward_int8_backward_bf16"]],
  ["jetfire_scope", ["main_blocks", "mlp", "all"]],
  ["jetfire_backward_scale", ["fp32", "e8m0"]],
] as const;
const jetfireFieldKeys = [
  ...jetfireSelectFields.map(([key]) => key),
  "jetfire_stochastic_rounding",
  "jetfire_fused_nonlinear",
];
const jetfireBackwardFields = new Set(["jetfire_backward_scale", "jetfire_stochastic_rounding"]);
const jetfireAlwaysModeFields = ["jetfire_mode", "jetfire_scope", "jetfire_fused_nonlinear"];

it.each(jetfireSelectFields)("registers %s as a Jetfire child select with CLI-aligned defaults", (key, options) => {
  const field = fieldsForConfig({}).find((candidate) => candidate.key === key);
  expect(field).toMatchObject({ kind: "select", group: "resources", options });
  expect(Object.keys(field?.optionLabels ?? {})).toEqual(options);
  expect(displayConfigValue(key, {})).toBe(options[0]);
  expect(FIELD_HELP_SUMMARY_ZH[key]).toBeTruthy();
});

it("registers Jetfire fused nonlinear as a boolean switch gated by supported families", () => {
  const key = "jetfire_fused_nonlinear";
  const field = fieldsForConfig({}).find((candidate) => candidate.key === key);
  expect(field).toMatchObject({
    kind: "boolean", group: "resources", label: "Jetfire 融合非线性 (Norm/激活→INT8)",
  });
  expect(displayConfigValue(key, {})).toBe(false);
  expect(prepareConfigPatch({ [key]: true }, {})).toEqual({ [key]: true });
  expect(prepareConfigPatch({ [key]: false }, { [key]: true })).toEqual({ [key]: false });
  expect(FIELD_HELP_SUMMARY_ZH[key]).toContain("32×32 Block-INT8");

  for (const modelFamily of ["anima", "moss_image", "krea2_raw", "z_image", "qwen_image_2_1"]) {
    const values = { model_family: modelFamily, base_compute: "w8a8_jetfire" };
    expect(fieldAvailability(key, values, "lora")).toMatchObject({ visible: true, enabled: true });
  }
});

it("registers Jetfire stochastic rounding as a boolean switch that defaults off", () => {
  const key = "jetfire_stochastic_rounding";
  const field = fieldsForConfig({}).find((candidate) => candidate.key === key);
  expect(field).toMatchObject({
    kind: "boolean", group: "resources", label: "Jetfire 反向随机舍入 (Philox SR)",
  });
  expect(displayConfigValue(key, {})).toBe(false);
  expect(prepareConfigPatch({ [key]: true }, {})).toEqual({ [key]: true });
  expect(prepareConfigPatch({ [key]: false }, { [key]: true })).toEqual({ [key]: false });
  expect(FIELD_HELP_SUMMARY_ZH[key]).toContain("无状态 Philox");
});

it.each([
  ["bf16", false],
  ["nf4", false],
  ["w8a8_convrot", false],
  ["w8a8_jetfire", true],
  ["jetfire", true],
  ["blockint8", true],
  ["block_int8", true],
] as const)("gates Jetfire disclosure and availability for %s", (baseCompute, active) => {
  const values = { model_family: "krea2_raw", base_compute: baseCompute };
  const context = { values, modelFamily: values.model_family, baseCompute, method: "lora" };

  for (const key of jetfireFieldKeys) {
    expect(configFieldDisclosure(key, context)).toMatchObject({
      visible: active,
      controlledBy: jetfireBackwardFields.has(key) ? ["base_compute", "jetfire_mode"] : ["base_compute"],
      reason: active ? "" : expect.stringContaining("Block INT8"),
    });
    expect(configFieldAvailability(key, context)).toMatchObject({
      enabled: active,
      reason: active ? "" : expect.stringContaining("Block INT8"),
    });
    expect(fieldAvailability(key, values, "lora")).toMatchObject({ visible: active, enabled: active });
  }
  expect(fieldAvailability("base_compute", values, "lora")).toEqual({
    visible: true, enabled: true, reason: "", code: null,
  });
});

it.each(["w8a8_jetfire", "jetfire"])("hides INT8 backward controls in BF16 backward mode for %s", (baseCompute) => {
  const values = {
    model_family: "krea2_raw", base_compute: baseCompute, jetfire_mode: "forward_int8_backward_bf16",
  };
  const context = { values, modelFamily: values.model_family, method: "lora" };
  const inactive = { code: "jetfire-backward-mode", reason: expect.stringContaining("bidirectional_int8") };

  for (const key of jetfireBackwardFields) {
    expect(configFieldDisclosure(key, context)).toMatchObject({ ...inactive, visible: false });
    expect(configFieldAvailability(key, context)).toMatchObject({ ...inactive, enabled: false });
    expect(fieldAvailability(key, values, "lora")).toMatchObject({ ...inactive, visible: false, enabled: false });
  }
  for (const key of jetfireAlwaysModeFields) {
    expect(fieldAvailability(key, values, "lora")).toMatchObject({ visible: true, enabled: true });
  }
});

it("exposes caption tag dropout as a 0–1 probability control", () => {
  const field = fieldsForConfig({}).find((item) => item.key === "caption_tag_dropout_rate");
  expect(field).toMatchObject({
    kind: "number",
    min: 0,
    max: 1,
    step: 0.01,
    label: "普通标签丢弃率",
  });
  expect(FIELD_HELP_SUMMARY_ZH.caption_tag_dropout_rate).toContain("0.1 = 10%");
});

it("keeps LoKr backend defaults, choices, and network args round-trippable", () => {
  const backendFields = [
    ["lokr_grouped_delta_backend", "triton"],
    ["lokr_grouped_delta_backward_backend", "triton_grad_w1_w2_grad_x"],
  ] as const;

  for (const [key, value] of backendFields) {
    expect(NETWORK_ARG_FIELD_MAP.get(key)?.default).toBe(value);
    expect(displayConfigValue(key, {})).toBe(value);
    expect(FIELD_HELP_SUMMARY_ZH[key]).toBeTruthy();
  }
  expect(FIELD_OPTIONS.lokr_grouped_delta_backend).toEqual(["eager", "triton"]);
  expect(FIELD_OPTIONS.lokr_grouped_delta_backward_backend).toEqual([
    "eager",
    "triton_grad_x",
    "triton_grad_w2_partial",
    "triton_grad_w2_grad_x",
    "triton_grad_w1_w2_grad_x",
  ]);

  const original = {
    network_args: [
      "lokr_factor_group_size=8",
      "lokr_grouped_delta_backend=eager",
      "unrelated_flag=keep",
    ],
  };
  expect(displayConfigValue("lokr_grouped_delta_backend", original)).toBe("eager");
  expect(
    prepareConfigPatch(
      { lokr_grouped_delta_backend: "triton", lokr_grouped_delta_backward_backend: "triton_grad_x" },
      original,
    ),
  ).toEqual({
    network_args: [
      "lokr_factor_group_size=8",
      "lokr_grouped_delta_backend=triton",
      "unrelated_flag=keep",
      "lokr_grouped_delta_backward_backend=triton_grad_x",
    ],
  });
});

it("gates LoKr and ConvRot fields by adapter and base compute", () => {
  expect(
    fieldAvailability(
      "lokr_grouped_delta_backend",
      { model_family: "anima", lora_adapter_kind: "lora", base_compute: "bf16" },
      "lora",
    ).enabled,
  ).toBe(false);
  expect(
    fieldAvailability(
      "lokr_grouped_delta_backend",
      { model_family: "anima", lora_adapter_kind: "lokr", base_compute: "bf16" },
      "lora",
    ).enabled,
  ).toBe(true);
  expect(
    fieldAvailability(
      "convrot_group_size",
      { model_family: "anima", base_compute: "bf16" },
      "lora",
  ).code,
  ).toBe("feature-disabled");
  expect(
    fieldAvailability(
      "convrot_group_size",
      { model_family: "anima", base_compute: "w8a16_convrot" },
      "lora",
    ).enabled,
  ).toBe(true);
});

it("restores only declared defaults and collects field-level draft changes", () => {
  expect(displayConfigValue("train_batch_size", {})).toBe(1);
  expect(displayConfigValue("lokr_grouped_delta_backend", {})).toBe("triton");
  expect(displayConfigValue("unregistered_extension", {})).toBe("");

  const baseline = { network_dim: 16, network_alpha: 16, custom_extension: "keep" };
  expect(
    collectConfigDraftChanges({
      scopeKeys: ["network_dim", "network_alpha"],
      baselineValues: baseline,
      draftValues: {
        network_dim: 32,
        network_alpha: 16,
        custom_extension: "changed-outside-scope",
      },
    }),
  ).toEqual({ network_dim: 32 });
});

it("derives and persists the precision preference through training precision fields", () => {
  expect(displayConfigValue("precision_preference", {})).toBe("bf16");
  expect(displayConfigValue("precision_preference", { mixed_precision: "fp16" })).toBe("fp16");
  expect(displayConfigValue("precision_preference", { full_fp16: true })).toBe("fp16");
  expect(displayConfigValue("precision_preference", { mixed_precision: "no" })).toBe("fp32");
  expect(FORM_UI_PERSIST_DEFAULT_FIELDS.has("precision_preference")).toBe(true);

  expect(
    collectConfigDraftChanges({
      scopeKeys: ["precision_preference"],
      baselineValues: { mixed_precision: "fp16" },
      draftValues: { precision_preference: "fp16" },
    }),
  ).toEqual({});
  expect(
    collectConfigDraftChanges({
      scopeKeys: ["precision_preference"],
      baselineValues: { mixed_precision: "fp16" },
      draftValues: { precision_preference: "fp32" },
    }),
  ).toEqual({ precision_preference: "fp32" });
  expect(
    prepareConfigPatch(
      { precision_preference: "fp32" },
      { full_fp16: true, full_bf16: true },
    ),
  ).toEqual({ mixed_precision: "no", full_fp16: false, full_bf16: false });
});

it("keeps Soft Tokens advanced defaults and choices in the config catalog", () => {
  const softTokenSpecs = NETWORK_ARG_FIELD_SPECS.filter(
    (spec: { family: string; key: string; default: unknown }) =>
      spec.family === "soft_tokens",
  );
  const specDefaults = Object.fromEntries(
    softTokenSpecs.map((spec: { key: string; default: unknown }) => [spec.key, spec.default]),
  );
  expect(specDefaults).toMatchObject({
    contrastive_objective: "infonce",
    contrastive_negative_mode: "shuffled",
    contrastive_every_n: 1,
    n_layers: 10,
    n_t_buckets: 100,
    splice_position: "end_of_sequence",
    softrank_softness: 0.1,
    softrank_method: "neuralsort",
    dual_bank: false,
  });
  for (const spec of softTokenSpecs as { key: string; default: unknown }[]) {
    expect(displayConfigValue(spec.key, {})).toBe(spec.default);
  }
  expect(FIELD_OPTIONS.contrastive_objective).toEqual(["infonce", "softrank"]);
  expect(FIELD_OPTIONS.softrank_method).toEqual(["neuralsort", "softsort"]);
  expect(FIELD_OPTIONS.dual_bank).toEqual([false, true]);
  const visibleKeys = new Set(
    fieldsForConfig({ model_family: "anima", method: "soft_tokens" }).map(
      (field) => field.key,
    ),
  );
  for (const key of ["softrank_softness", "softrank_method", "dual_bank"]) {
    expect(visibleKeys.has(key)).toBe(true);
  }
  expect(
    softTokenSpecs.some((spec: { key: string }) =>
      spec.key.toLowerCase().includes("agsm"),
    ),
  ).toBe(false);
  expect(Object.keys(FIELD_OPTIONS).some((key) => key.toLowerCase().includes("agsm"))).toBe(false);
});

it("renders the current field help summary in the Next editor", () => {
  const field = fieldsForConfig({ model_family: "anima", network_dim: 16 }).find(
    (candidate) => candidate.key === "network_dim",
  )!;
  render(
    <TrainingFieldEditor
      fields={[field]}
      draft={{ model_family: "anima", network_dim: 16 }}
      ownKeys={new Set(["network_dim"])}
      disabled={false}
      onChange={() => undefined}
      method="lora"
    />,
  );
  expect(screen.getByText(FIELD_HELP_SUMMARY_ZH.network_dim)).toBeInTheDocument();
});
