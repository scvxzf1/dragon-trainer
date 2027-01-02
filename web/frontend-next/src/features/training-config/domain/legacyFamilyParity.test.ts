import { describe, expect, it } from "vitest";
import { availableFieldOptions, fieldAvailability, fieldsForConfig } from "../fieldCatalog";
import { memoryPresets } from "../memoryOptimization";
import { configFieldAvailability } from "../domain/config-field-availability.js";
import { configFieldDisclosure } from "../domain/config-field-disclosure-rules.js";
import { FIELD_HELP_ZH } from "./field-help.js";
import { FIELD_OPTION_LABELS, FIELD_OPTIONS } from "../domain/labels-options.js";
import {
  configureModelFamilyCapabilities, FALLBACK_MODEL_FAMILIES, modelFamilyCacheConstraints,
  modelFamilyFromValues, modelFamilyOptionSupported,
} from "../domain/model-family.js";
import { draftFromMerged, trainingPatchValues } from "../trainingForm";

const field = (key: string) => {
  const spec = fieldsForConfig({}).find((candidate) => candidate.key === key);
  if (!spec) throw new Error(`Missing training field: ${key}`);
  return spec;
};

describe("training guard parity", () => {
  it("defaults only a missing family and fails closed for explicit empty or unknown values", () => {
    expect(modelFamilyFromValues({})).toBe("anima");
    expect(modelFamilyFromValues({ model_family: "" })).toBe("");
    expect(modelFamilyFromValues({ model_family: "future_family" })).toBe("future_family");
    expect(configFieldAvailability("attn_mode", {}).enabled).toBe(true);
    for (const modelFamily of ["", null, false, 0]) {
      const context = { modelFamily, values: { model_family: "anima" } };
      expect(configFieldAvailability("attn_mode", context)).toMatchObject({ enabled: false, code: "model-family-unknown" });
      expect(configFieldDisclosure("vocab_pack_path", context).visible).toBe(false);
    }
    for (const model_family of ["", "   ", "future_family"]) {
      expect(configFieldAvailability("attn_mode", { values: { model_family } }), model_family)
        .toMatchObject({ enabled: false, code: "model-family-unknown" });
      expect(fieldAvailability("attn_mode", { model_family }, "lora"), model_family)
        .toMatchObject({ enabled: false, code: "model-family-unknown" });
      expect(availableFieldOptions(field("attn_mode"), model_family), model_family).toEqual([]);
    }
  });

  it("allows the full checkpoint preset to fill a missing single-choice mode", () => {
    const draft = { model_family: "z_image", cpu_offload_checkpointing: false, unsloth_offload_checkpointing: false };
    const preset = memoryPresets(draft, "lora").find(({ id }) => id === "full-checkpoint");
    expect(preset).toMatchObject({ reason: undefined, applied: { selective_checkpoint: "off" } });
  });

  it("derives cache controls from the registered capability and disables unknown families", () => {
    expect(modelFamilyCacheConstraints("moss_image")).toMatchObject({
      supportsTextCacheQuantization: true,
      textCacheQuantizationVariants: ["nf4", "bf16", "auto", "w4a8"],
      supportsTextCacheTokenLimit: true,
    });
    expect(modelFamilyCacheConstraints("future_family")).toEqual({
      supportsTextCacheQuantization: false,
      textCacheQuantizationVariants: [],
      supportsTextCacheTokenLimit: false,
    });
  });

  it("locks MOSS checkpointing only while swapping and lets users correct imported conflicts", () => {
    const checkpoint = (blocks_to_swap: number | string, gradient_checkpointing: boolean) =>
      fieldAvailability("gradient_checkpointing", { model_family: "moss_image", blocks_to_swap, gradient_checkpointing }, "lora");
    expect(checkpoint(0, true).enabled).toBe(true);
    expect(checkpoint("0", false).enabled).toBe(true);
    expect(checkpoint("4", true)).toMatchObject({ enabled: false, code: "moss-fixed-contract" });
    expect(checkpoint(4, false).enabled).toBe(true);
  });

  it("offers only Euler for restricted training previews and preserves Anima samplers", () => {
    const sampler = field("sample_sampler");
    for (const family of ["krea2_raw", "z_image", "qwen_image_2_1", "moss_image"]) {
      expect(availableFieldOptions(sampler, family), family).toEqual(["euler"]);
    }
    expect(availableFieldOptions(sampler, "anima")).toEqual(["euler", "er_sde", "lcm"]);
  });
});

describe("catalog-driven training fields", () => {
  it("refreshes model-family options and labels after an online sixth-family registration", () => {
    const sixth = { name: "sixth_image", display_name: "Sixth Image", aliases: ["sixth_alias"] };
    const defaultOptions = [...FIELD_OPTIONS.model_family];
    const defaultLabels = { ...FIELD_OPTION_LABELS.model_family };
    try {
      configureModelFamilyCapabilities([...FALLBACK_MODEL_FAMILIES, sixth]);
      expect(FIELD_OPTIONS.model_family).toEqual([
        "moss_image", "anima", "krea2_raw", "z_image", "qwen_image_2_1", "sixth_image",
      ]);
      expect(Object.keys(FIELD_OPTIONS.model_family)).toEqual(["0", "1", "2", "3", "4", "5"]);
      expect(JSON.parse(JSON.stringify(FIELD_OPTIONS.model_family))).toEqual(FIELD_OPTIONS.model_family);
      const labels = FIELD_OPTION_LABELS.model_family;
      expect(Object.keys(labels)).toEqual([
        "moss_image", "anima", "krea2_raw", "z_image", "qwen_image_2_1", "sixth_image",
      ]);
      expect({ ...labels }).toEqual(expect.objectContaining({ sixth_image: "Sixth Image" }));
      expect(JSON.parse(JSON.stringify(labels))).toEqual(expect.objectContaining({ sixth_image: "Sixth Image" }));
      expect(field("model_family").options).toContain("sixth_image");
      expect(FIELD_OPTION_LABELS.model_family.krea2).toBe("Krea-2 Raw");
      expect(FIELD_OPTION_LABELS.model_family.zimage).toBe("Z-Image");
      expect(FIELD_OPTION_LABELS.model_family.qwen21).toBe("Qwen-Image 2.1");
      expect(FIELD_OPTION_LABELS.model_family.moss).toBe("MOSS-Image");
      for (const value of ["", "   ", "unknown_family"]) {
        expect(FIELD_OPTION_LABELS.model_family[value]).toBeUndefined();
      }
    } finally {
      configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
      expect(FIELD_OPTIONS.model_family).toEqual(defaultOptions);
      expect({ ...FIELD_OPTION_LABELS.model_family }).toEqual(defaultLabels);
      expect(JSON.stringify(FIELD_OPTION_LABELS.model_family)).not.toContain("sixth_image");
    }
  });

  it("enables the sixth family's declared controls without inheriting Anima or Qwen settings", () => {
    const sixth = {
      name: "sixth_image", display_name: "Sixth Image", aliases: ["sixth_alias"], training_task_key: "sixth_task",
      supported_tasks: ["t2i", "edit"],
      ui_constraints: {
        supports_edit_task: true, supports_quantized_text_cache: true, runtime_base_compute: ["bf16", "nf4"],
        text_cache_quantization_variants: ["nf4", "bf16", "auto"],
        supports_auto_swap_ram_preference: true, supports_dynamic_auto_swap: true,
        supported_preview_samplers: ["lcm"],
      },
    };
    try {
      configureModelFamilyCapabilities([...FALLBACK_MODEL_FAMILIES, sixth]);
      const family = " SIXTH-ALIAS ";
      const values = { model_family: family, auto_block_swap: true, sixth_task: "edit", qwen_image_2_1_task: "edit" };
      expect(configFieldAvailability("sixth_task", { values })).toMatchObject({ enabled: true, code: null });
      expect(configFieldAvailability("sixth_task", { values: { ...values, sixth_task: "unknown" } }))
        .toMatchObject({ enabled: true, code: "family-task-unsupported", reason: expect.stringContaining("Sixth Image") });
      expect(fieldAvailability("moss_te_quantization", values, "lora")).toMatchObject({ visible: true, enabled: true });
      expect(fieldAvailability("pipeline_parallel", { ...values, base_compute: "nf4" }, "lora"))
        .toMatchObject({ enabled: false, code: "nf4-pipeline-parallel", reason: expect.stringContaining("Sixth Image") });
      expect(fieldAvailability("moss_triton_fusion", { ...values, base_compute: "fp8" }, "lora").visible).toBe(false);
      expect(fieldAvailability("moss_triton_fusion", { ...values, base_compute: "fp8", moss_triton_fusion: "all" }, "lora"))
        .toMatchObject({ visible: true, enabled: true, code: "fp8-moss-triton-fusion" });
      expect(fieldAvailability("auto_block_swap_mode", values, "lora").enabled).toBe(true);
      expect(availableFieldOptions(field("auto_block_swap_preference"), family)).toContain("ram");
      expect(availableFieldOptions(field("sample_sampler"), family)).toEqual(["lcm"]);
      for (const key of ["moss_triton_fusion", "max_token_length", "qwen_image_2_1_task",
        "vocab_pack_path", "qwen_nf4_compile_experiment", "qwen_text_encoder_cache_policy",
        "qwen_sample_swap_mode", "qwen_sample_blocks_to_swap"]) {
        expect(fieldAvailability(key, values, "lora").visible, key).toBe(false);
      }
      expect(configFieldDisclosure("vocab_pack_path", { values }).visible).toBe(false);
      for (const key of ["moss_te_quantization", "moss_triton_fusion", "max_token_length", "qwen_image_2_1_task"]) {
        expect(fieldAvailability(key, { model_family: "unknown" }, "lora"), key)
          .toMatchObject({ visible: false, enabled: false });
      }
    } finally {
      configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
    }
  });

  it.each([
    ["v100_flash_stability", "safe", "family-v100-flash-stability-unsupported"],
    ["selective_checkpoint", "every_other", "family-selective-checkpoint-mode"],
  ])("keeps %s in sync with catalog options while allowing imported conflicts", (key, conflict, code) => {
    const family = { name: "sixth_image", display_name: "Sixth Image", aliases: ["sixth_alias"] };
    const values = { model_family: "sixth-alias", [key]: "off" };
    try {
      configureModelFamilyCapabilities([{ ...family, ui_constraints: {
        supports_v100_flash_stability: false, selective_checkpoint_modes: ["off"],
      } }]);
      expect(availableFieldOptions(field(key), values.model_family)).toEqual(["off"]);
      expect(fieldAvailability(key, values, "lora")).toMatchObject({
        enabled: false, code, reason: expect.stringContaining(family.display_name),
      });
      for (const value of [conflict, null, undefined, "", false, 0]) {
        expect(fieldAvailability(key, { ...values, [key]: value }, "lora"), String(value))
          .toMatchObject({ enabled: true, code: null });
      }
      configureModelFamilyCapabilities([{ ...family, ui_constraints: {
        supports_v100_flash_stability: true, selective_checkpoint_modes: ["off", "every_other"],
      } }]);
      expect(fieldAvailability(key, values, "lora").enabled).toBe(true);
    } finally {
      configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
    }
  });

  it("respects both expanded and restricted MOSS and Krea-2 catalogs", () => {
    try {
      const moss = { model_family: "moss_image", torch_compile: false, auto_block_swap: false, selective_checkpoint: "off" };
      const krea = { model_family: "krea2_raw", torch_compile: true, compile_inductor_mode: "default", v100_flash_stability: "off" };
      const keys = ["torch_compile", "auto_block_swap", "selective_checkpoint"];
      for (const key of keys) expect(fieldAvailability(key, moss, "lora").enabled, key).toBe(true);
      expect(availableFieldOptions(field("selective_checkpoint"), moss.model_family)).toEqual(["off", "every_other", "retain_attention"]);
      configureModelFamilyCapabilities([
        { name: moss.model_family, ui_constraints: {
          torch_compile: false, supports_adaptive_swap_capacity: false, selective_checkpoint_modes: ["off"],
        } },
        { name: krea.model_family, ui_constraints: {
          compile_inductor_modes: ["default", "reduce-overhead"], supports_v100_flash_stability: true,
        } },
      ]);
      const conflicts = { ...moss, torch_compile: true, auto_block_swap: true, selective_checkpoint: "every_other" };
      for (const key of keys) {
        expect(fieldAvailability(key, moss, "lora"), key).toMatchObject({ enabled: false, code: "moss-fixed-contract" });
        expect(fieldAvailability(key, conflicts, "lora").enabled, key).toBe(true);
      }
      expect(availableFieldOptions(field("selective_checkpoint"), moss.model_family)).toEqual(["off"]);
      for (const key of ["compile_inductor_mode", "v100_flash_stability"]) {
        expect(fieldAvailability(key, krea, "lora").enabled, key).toBe(true);
      }
    } finally {
      configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
    }
  });

  it("unlocks MOSS training controls without relaxing its cache, encoder or compile requirements", () => {
    const moss = {
      model_family: "moss_image",
      use_vae_cache: true,
      use_text_cache: true,
      network_train_unet_only: true,
      weighted_captions: false,
      cache_llm_adapter_outputs: false,
      torch_compile: true,
      compile_seq_bands: false,
    };
    for (const key of ["use_vae_cache", "use_text_cache", "network_train_unet_only", "weighted_captions",
      "cache_llm_adapter_outputs", "compile_seq_bands"] as const) {
      // weighted_captions is audit-only in the form. Check the underlying family lock as well.
      expect(fieldAvailability(key, moss, "lora").enabled, key).toBe(false);
      const result = configFieldAvailability(key, { values: moss });
      expect(result, key).toMatchObject({ enabled: false, code: "moss-fixed-contract" });
      expect(result.reason, key).not.toContain("首版");
      expect(configFieldAvailability(key, { values: { ...moss, [key]: !moss[key] } }).enabled, key).toBe(true);
    }
    for (const values of [
      { masked_loss: false, caption_dropout_rate: 0, discrete_flow_shift: 1, auto_block_swap: false, selective_checkpoint: "off" },
      { masked_loss: true, caption_dropout_rate: 0.1, discrete_flow_shift: 3, timestep_sampling: "shift", auto_block_swap: true },
      { selective_checkpoint: "every_other", gradient_checkpointing: false, blocks_to_swap: 0 },
      { selective_checkpoint: "retain_attention", gradient_checkpointing: false, blocks_to_swap: 0 },
    ]) {
      for (const key of Object.keys(values)) {
        expect(fieldAvailability(key, { ...moss, ...values }, "lora"), key)
          .toEqual({ visible: true, enabled: true, code: null, reason: "" });
      }
    }
    expect(fieldAvailability("auto_block_swap_mode", { ...moss, auto_block_swap: true }, "lora"))
      .toMatchObject({ enabled: false, code: "dynamic-swap-family" });
  });

  it.each(["off", "every_other", "retain_attention"])("keeps explicit MOSS blocks empty in %s and permits clearing imports", (selective_checkpoint) => {
    const key = "selective_checkpoint_blocks";
    const values = { model_family: "moss", selective_checkpoint };
    expect(fieldAvailability(key, values, "lora")).toMatchObject({
      enabled: false, code: "moss-fixed-contract", reason: expect.stringContaining("留空"),
    });
    expect(fieldAvailability(key, { ...values, [key]: "0,2" }, "lora"))
      .toMatchObject({ enabled: true, reason: expect.stringContaining("留空") });
  });

  it.each([
    ["loss_type", ["l2", "huber", "smooth_l1"], ["l1", "pseudo_huber"], "l2"],
    ["timestep_sampling", ["uniform", "shift", "logit_normal", "clean_end"], ["sigma", "sigmoid", "flux_shift"], "uniform"],
    ["weighting_scheme", ["none", "sigma_sqrt", "cosmap", "min_snr", "p2"], ["uniform", "logit_normal", "mode"], "none"],
  ] as const)("filters MOSS %s choices in ordinary training and PP v0", (key, allowed, rejected, ppValue) => {
    const family = "moss_image";
    const pp = { pipeline_parallel: "true" };
    for (const option of allowed) {
      expect(modelFamilyOptionSupported(key, family, option), option).toBe(true);
      expect(modelFamilyOptionSupported(key, "moss", option, { pipelineParallel: true }), option)
        .toBe(option === ppValue);
    }
    for (const option of rejected) {
      expect(modelFamilyOptionSupported(key, family, option), option).toBe(false);
    }
    expect(availableFieldOptions(field(key), family, { pipeline_parallel: false })?.sort()).toEqual([...allowed].sort());
    expect(availableFieldOptions(field(key), family, pp)).toEqual([ppValue]);
  });

  it("locks compatible MOSS PP v0 values and explains how to repair imported conflicts", () => {
    const values = { model_family: "moss_image", pipeline_parallel: "true" };
    for (const [key, required, conflict] of [
      ["masked_loss", false, true], ["caption_dropout_rate", "0", 0.05], ["discrete_flow_shift", "1", 3],
      ["discrete_flow_shift", 1, true], ["caption_dropout_rate", 0, false],
      ["timestep_sampling", "uniform", "clean_end"], ["loss_type", "l2", "huber"], ["weighting_scheme", "none", "p2"],
      ["auto_block_swap", false, true], ["selective_checkpoint", "off", "every_other"],
      ["blocks_to_swap", 0, 4], ["torch_compile", false, true],
    ] as const) {
      const locked = fieldAvailability(key, { ...values, [key]: required }, "lora");
      expect(locked, key).toMatchObject({ enabled: false, code: "moss-pipeline-parallel" });
      expect(locked.reason, key).toContain("PP v0");
      expect(locked.reason, key).toContain(`${key}=${required}`);
      const imported = Object.freeze({ ...values, [key]: conflict });
      expect(fieldAvailability(key, imported, "lora"), key).toMatchObject({
        enabled: true, code: locked.code, reason: expect.stringContaining(locked.reason),
      });
    }
    expect(configFieldAvailability("masked_loss", { modelFamily: "moss", pipelineParallel: true }).enabled).toBe(false);
  });

  it("keeps a stale MOSS shift correctable when the sampling mode changes", () => {
    const values = { model_family: "moss_image", timestep_sampling: "logit_normal", discrete_flow_shift: 3 };
    expect(fieldAvailability("discrete_flow_shift", { ...values, discrete_flow_shift: true }, "lora"))
      .toMatchObject({ enabled: true, code: "moss-flow-shift" });
    for (const key of ["discrete_flow_shift", "timestep_sampling"]) {
      expect(fieldAvailability(key, values, "lora")).toMatchObject({
        enabled: true, code: "moss-flow-shift", reason: expect.stringContaining("timestep_sampling=shift"),
      });
      expect(fieldAvailability(key, { ...values, discrete_flow_shift: 1 }, "lora").code).toBeNull();
    }
  });

  it("persists MOSS loss and sampling edits without changing unrelated draft fields", () => {
    const source = {
      model_family: "moss_image", masked_loss: false, caption_dropout_rate: 0, timestep_sampling: "uniform",
      discrete_flow_shift: 1, weighting_scheme: "none", loss_type: "l2",
    };
    const fields = fieldsForConfig(source);
    const baseline = draftFromMerged(source, fields);
    const edits = {
      masked_loss: true, caption_dropout_rate: 0.1, timestep_sampling: "shift",
      discrete_flow_shift: 2, weighting_scheme: "min_snr", loss_type: "huber",
    };
    expect(trainingPatchValues({ ...baseline, ...edits }, baseline, fields, source)).toEqual(edits);
  });

  it.each([
    ["anima", true, true], ["krea2_raw", true, true], ["z_image", true, false], ["qwen_image_2_1", false, false],
  ] as const)("preserves %s controls outside the MOSS contract", (model_family, autoSwap, selective) => {
    const values = { model_family, auto_block_swap: false, selective_checkpoint: "off" };
    expect(fieldAvailability("auto_block_swap", values, "lora").enabled).toBe(autoSwap);
    expect(fieldAvailability("selective_checkpoint", values, "lora").enabled).toBe(selective);
    expect(availableFieldOptions(field("timestep_sampling"), model_family))
      .toEqual(["sigma", "uniform", "sigmoid", "shift", "flux_shift"]);
    for (const key of ["masked_loss", "caption_dropout_rate", "discrete_flow_shift", "timestep_sampling"]) {
      expect(fieldAvailability(key, { ...values, pipeline_parallel: true }, "lora"), key)
        .toMatchObject({ enabled: true, code: null });
    }
    if (selective) {
      const mode = model_family === "anima" ? "peak_blocks_mlp" : "every_other";
      expect(fieldAvailability("selective_checkpoint_blocks", { model_family, selective_checkpoint: mode }, "lora").enabled)
        .toBe(true);
    }
  });

  it("documents MOSS cache, sampling, checkpoint and PP requirements without obsolete locks", () => {
    const constraints = (key: string) => (FIELD_HELP_ZH[key].constraints ?? []).flatMap((entry) =>
      typeof entry === "string" || !entry.families?.includes("moss_image") ? [] : [entry.text]).join(" ");
    expect(constraints("caption_dropout_rate")).toMatch(/--write_uncond_cache.*--moss_uncond_cache_path/);
    expect(constraints("timestep_sampling")).toMatch(/uniform.*shift.*logit_normal.*clean_end/);
    expect(field("timestep_sampling").optionLabels).toMatchObject({
      logit_normal: expect.stringContaining("正态"), clean_end: expect.stringContaining("低噪声"),
    });
    expect(constraints("discrete_flow_shift")).toContain("timestep_sampling=shift");
    expect(constraints("selective_checkpoint")).toMatch(/every_other.*11%.*18\.7 GiB.*32 GiB/);
    expect(constraints("auto_block_swap")).toContain("startup");
    expect(constraints("pipeline_parallel")).toMatch(/PP v0.*uniform.*shift=1.*l2.*none/);
    for (const key of ["masked_loss", "caption_dropout_rate", "discrete_flow_shift", "timestep_sampling",
      "loss_type", "weighting_scheme", "selective_checkpoint", "auto_block_swap"]) {
      expect(constraints(key), key).toContain("PP v0");
      expect(constraints(key), key).not.toMatch(/首版|目前不支持 masked_loss|固定使用 uniform|要求保持 uniform|当前只支持 l2/);
      expect(constraints(key), key).not.toMatch(/MOSS.*仅支持 none；|均仅支持 off|暂不支持 AUTO|所有子集均保持 0/);
    }
  });

  it("uses declared compile flags before legacy reasons and keeps imported conflicts editable", () => {
    const sixth = {
      name: "sixth_image", display_name: "Sixth Image", aliases: ["sixth_alias"],
      ui_constraints: { compile_dynamic_seq: false, compile_seq_bands: false },
    };
    try {
      configureModelFamilyCapabilities([...FALLBACK_MODEL_FAMILIES, sixth]);
      for (const [model_family, code, reason] of [
        ["krea2", "krea2-compile-dynamic-seq", "Krea-2 使用固定 token-family 编译图，不支持动态序列编译。"],
        ["z_image", "family-compile-dynamic-seq-unsupported", "Z-Image 不支持动态序列编译。"],
        ["SIXTH-ALIAS", "family-compile-dynamic-seq-unsupported", "Sixth Image 不支持动态序列编译。"],
        ["unknown", "model-family-unknown", "模型族 unknown 未声明 compile_dynamic_seq 能力，请使用 false。"],
      ]) {
        const values = { model_family, torch_compile: false };
        expect(fieldAvailability("compile_dynamic_seq", values, "lora"), model_family)
          .toMatchObject({ enabled: false, code, reason });
        for (const key of ["compile_dynamic_seq", "compile_seq_bands"]) {
          expect(fieldAvailability(key, { ...values, [key]: "true" }, "lora"), model_family)
            .toEqual({ visible: true, enabled: true, code: null, reason: "" });
        }
      }
      expect(fieldAvailability("compile_dynamic_seq", { model_family: "moss", torch_compile: false }, "lora"))
        .toMatchObject({ enabled: false, code: "torch-compile-disabled" });
      expect(fieldAvailability("compile_dynamic_seq", { model_family: "moss", torch_compile: true }, "lora").enabled).toBe(true);
      expect(fieldAvailability("compile_seq_bands", { model_family: "moss", torch_compile: true, compile_dynamic_seq: true }, "lora").enabled).toBe(false);
      const ui_constraints = { compile_dynamic_seq: true, compile_seq_bands: true };
      for (const model_family of ["krea2_raw", "moss_image", "sixth_image"]) {
        configureModelFamilyCapabilities([{ name: model_family, ui_constraints }]);
        const values = { model_family, torch_compile: true, compile_dynamic_seq: false };
        expect(fieldAvailability("compile_dynamic_seq", values, "lora").enabled).toBe(true);
        expect(fieldAvailability("compile_seq_bands", values, "lora").code).toBe("compile-dynamic-seq-disabled");
        expect(fieldAvailability("compile_seq_bands", { ...values, compile_dynamic_seq: true }, "lora").enabled).toBe(true);
      }
    } finally {
      configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
    }
  });

  it("requires registered owners and honors explicit Edit limits while keeping imported conflicts correctable", () => {
    const values = { qwen_image_2_1_task: "edit" };
    const experiment = "qwen_nf4_compile_experiment";
    const qwen = { name: "qwen_image_2_1", aliases: ["qwen21"], supported_tasks: ["t2i", "edit"] };
    expect(configFieldDisclosure("vocab_pack_path", { modelFamily: "anima" }).visible).toBe(true);
    expect(configFieldDisclosure(experiment, { modelFamily: "qwen21", values }).visible).toBe(true);
    try {
      configureModelFamilyCapabilities([{ ...qwen, ui_constraints: { supports_edit_task: false } }]);
      const context = { modelFamily: "qwen21", values };
      expect(configFieldDisclosure(experiment, context)).toMatchObject({ visible: false, code: "qwen-nf4-compile-scope" });
      expect(configFieldDisclosure(experiment, { ...context, values: { ...values, [experiment]: true } }).visible).toBe(true);
      expect(configFieldDisclosure("qwen_sample_swap_mode", context).visible).toBe(true);
      expect(configFieldDisclosure("vocab_pack_path", { modelFamily: "anima" }).visible).toBe(false);
      configureModelFamilyCapabilities([qwen]);
      expect(configFieldDisclosure(experiment, context).visible).toBe(true);
      configureModelFamilyCapabilities([{ ...qwen, supported_tasks: ["t2i"] }]);
      expect(configFieldDisclosure(experiment, context).visible).toBe(false);
      configureModelFamilyCapabilities([{ name: "anima" }]);
      const unregistered = { modelFamily: qwen.name, values };
      expect(configFieldAvailability("qwen_image_2_1_task", unregistered))
        .toMatchObject({ enabled: false, code: "model-family-unknown" });
      expect(configFieldDisclosure(experiment, unregistered).visible).toBe(false);
      expect(configFieldDisclosure("qwen_text_encoder_cache_policy", unregistered).visible).toBe(false);
      for (const key of ["moss_triton_fusion", "max_token_length"]) {
        expect(fieldAvailability(key, { model_family: "moss_image" }, "lora"), key)
          .toMatchObject({ visible: false, enabled: false });
      }
      for (const modelFamily of ["", undefined, "unknown"]) {
        expect(configFieldDisclosure("vocab_pack_path", { modelFamily }).visible).toBe(false);
      }
    } finally {
      configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
    }
  });
});

describe("incomplete family contracts", () => {
  it("offers only conservative defaults for unknown families and missing UI constraints", () => {
    try {
      configureModelFamilyCapabilities([{ name: "krea2_raw" }, { name: "anima", ui_constraints: {} }]);
      for (const model_family of ["future_family", "krea2_raw", "anima"]) {
        const values = { model_family };
        for (const [key, fallback, invalid] of [
          ["base_compute", "bf16", "nf4"], ["selective_checkpoint", "off", "mlp_only"],
        ]) {
          expect(availableFieldOptions(field(key), model_family)).toEqual([fallback]);
          expect(fieldAvailability(key, values, "lora").enabled).toBe(false);
          expect(fieldAvailability(key, { ...values, [key]: invalid }, "lora")).toMatchObject({
            enabled: true, reason: expect.stringContaining(fallback),
          });
        }
        expect(fieldAvailability("selective_checkpoint", { ...values, selective_checkpoint: false }, "lora").enabled)
          .toBe(true);
        expect(fieldAvailability("convrot_scope", { ...values, base_compute: "w8a8_convrot" }, "lora").enabled)
          .toBe(false);
        expect(fieldAvailability("nf4_dir1", { ...values, base_compute: "nf4" }, "lora").enabled).toBe(false);
        expect(fieldAvailability("selective_checkpoint_blocks", { ...values, selective_checkpoint: "mlp_only" }, "lora").enabled)
          .toBe(false);
      }
    } finally {
      configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
    }
  });

  it("only offers declared variants for Qwen T2I and keeps the task selector correctable", () => {
    const family = "qwen_image_2_1";
    const adapter = field("lora_adapter_kind");
    expect(availableFieldOptions(adapter, family)).toEqual(["lora", "loha", "lokr"]);
    expect(fieldAvailability("qwen_image_2_1_task", {
      model_family: family, qwen_image_2_1_task: "future_task",
    }, "lora")).toMatchObject({ enabled: true, code: "qwen-task-unsupported" });
    const editValues = { model_family: family, qwen_image_2_1_task: "edit" };
    expect(availableFieldOptions(adapter, family, editValues)).toEqual(["lora", "loha", "lokr"]);
    expect(availableFieldOptions(field("qwen_image_2_1_task"), family, editValues)).toEqual(["t2i", "edit"]);
    expect(modelFamilyOptionSupported("use_lokr", family, "true", { values: editValues })).toBe(true);
    for (const qwen_image_2_1_task of ["future_task", ""]) {
      const values = { model_family: family, qwen_image_2_1_task };
      expect(availableFieldOptions(adapter, family, values)).toEqual(["lora"]);
      expect(availableFieldOptions(field("qwen_image_2_1_task"), family, values)).toEqual(["t2i", "edit"]);
      expect(modelFamilyOptionSupported("use_lokr", family, "true", { values })).toBe(false);
    }
    try {
      configureModelFamilyCapabilities([{ name: family }]);
      expect(availableFieldOptions(adapter, family)).toEqual(["lora"]);
      expect(modelFamilyOptionSupported("use_loha", family, "true")).toBe(false);
      const values = { model_family: family, qwen_image_2_1_task: "future_task" };
      expect(fieldAvailability("qwen_image_2_1_task", values, "lora")).toMatchObject({
        enabled: true, code: "qwen-task-unsupported", reason: "当前 Qwen 任务不受支持，请选择已声明的训练任务。",
      });
      configureModelFamilyCapabilities([{ name: family, training_task_key: null }]);
      expect(fieldAvailability("qwen_image_2_1_task", values, "lora"))
        .toMatchObject({ visible: false, enabled: false, code: "qwen-task-family" });
    } finally {
      configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
    }
  });
});

describe("Krea-2 NF4 and pipeline parallelism", () => {
  it.each([true, "true"])("gates either direction and keeps imported conflicts editable (PP=%s)", (pipeline_parallel) => {
    const nf4 = { model_family: "krea2", base_compute: "nf4" };
    const pp = { model_family: "krea2", base_compute: "bf16", pipeline_parallel };
    expect(fieldAvailability("pipeline_parallel", nf4, "lora")).toMatchObject({
      enabled: false, reason: expect.stringContaining("NF4"),
    });
    expect(modelFamilyOptionSupported("pipeline_parallel", "krea2", "true", { values: nf4 })).toBe(false);
    expect(modelFamilyOptionSupported("pipeline_parallel", "krea2", "false", { values: nf4 })).toBe(true);
    expect(availableFieldOptions(field("base_compute"), "krea2", pp)).not.toContain("nf4");
    expect(availableFieldOptions(field("base_compute"), "krea2", { ...pp, pipeline_parallel: "false" }))
      .toContain("nf4");
    expect(fieldAvailability("pipeline_parallel", { ...pp, pipeline_parallel: false }, "lora").enabled).toBe(true);
    const imported = Object.freeze({ ...nf4, pipeline_parallel });
    for (const key of ["pipeline_parallel", "base_compute"]) {
      expect(fieldAvailability(key, imported, "lora")).toMatchObject({
        visible: true, enabled: true, reason: expect.stringMatching(/NF4.*流水线并行/),
      });
    }
    expect(availableFieldOptions(field("base_compute"), "krea2", imported)).toContain("bf16");
  });
});

describe("Jetfire family constraints", () => {
  it.each(["anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image"])("offers the canonical Jetfire option for %s", (family) => {
    const baseCompute = field("base_compute");
    expect(availableFieldOptions(baseCompute, family)).toContain("w8a8_jetfire");
    expect(availableFieldOptions(baseCompute, family)).not.toContain("jetfire");
    expect(baseCompute.optionLabels?.w8a8_jetfire).toMatch(/Block INT8.*Jetfire.*CUDA.*Triton/);
  });

  it.each(["blockint8", "block_int8", "jetfire"])("maps %s to the canonical Block INT8 option", (alias) => {
    const baseline = draftFromMerged({});
    const imported = draftFromMerged({ base_compute: alias });
    expect(baseline.base_compute).toBe("bf16");
    expect(imported.base_compute).toBe("w8a8_jetfire");
    expect(trainingPatchValues(imported, baseline)).toEqual({ base_compute: "w8a8_jetfire" });
  });

  it.each(["z_image", "qwen_image_2_1", "moss_image"])("offers %s only the shared compute paths", (family) => {
    expect(availableFieldOptions(field("base_compute"), family)).toEqual(["bf16", "w8a8_jetfire", "composable_int8", "w8a8_fp8", "w8a8_mxfp8"]);
  });

  it("does not offer Jetfire without a registered model-family capability", () => {
    expect(availableFieldOptions(field("base_compute"), "future_family")).not.toContain("w8a8_jetfire");
    expect(fieldAvailability("jetfire_mode", { model_family: "future_family", base_compute: "w8a8_jetfire" }, "lora"))
      .toMatchObject({ enabled: false, code: "jetfire-model-family" });
  });
});

describe("FP8 frozen-base training", () => {
  const recipes = ["w8a8_fp8", "w8a8_mxfp8"];

  it.each(["anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image"])("offers both labeled recipes on %s", (family) => {
    const compute = field("base_compute");
    const choices = availableFieldOptions(compute, family);
    expect(choices).toEqual(expect.arrayContaining(recipes));
    expect(choices).not.toContain("fp8");
    expect(choices).not.toContain("mxfp8");
    expect(compute.optionLabels?.w8a8_fp8).toContain("RowWise");
    expect(compute.optionLabels?.w8a8_mxfp8).toContain("Blackwell");
  });

  it.each(recipes)("saves %s by canonical name and requires explicit family support", (base_compute) => {
    expect(availableFieldOptions(field("base_compute"), "future_family")).not.toContain(base_compute);
    const baseline = draftFromMerged({ base_compute: "bf16", torch_compile: true });
    const changes = { base_compute, torch_compile: false };
    expect(trainingPatchValues({ ...baseline, ...changes }, baseline)).toEqual(changes);
  });

  it.each([...recipes, "fp8", "mxfp8"])("locks valid %s values and allows correcting imported conflicts", (base_compute) => {
    const values = { model_family: "moss_image", base_compute, blocks_to_swap: 2 };
    const cases = [
      ["mixed_precision", "bf16", "fp16"], ["mixed_precision", "bf16", "no"],
      ["precision_preference", "bf16", "fp32"],
      ["torch_compile", false, true], ["pipeline_parallel", false, "true"],
      ["dit_triton_fusion", "off", "auto"], ["moss_triton_fusion", "off", "all"],
      ["block_swap_transfer_dtype", "bf16", "int8"], ["block_swap_transfer_dtype", "bf16", "fp8_e4m3"],
      ["nf4_dir1", false, true],
    ] as const;
    for (const [key, valid, invalid] of cases) {
      const conflict = Object.freeze({ ...values, [key]: invalid });
      expect(fieldAvailability(key, conflict, "lora"), key).toMatchObject({ enabled: true, reason: expect.stringContaining("FP8") });
      expect(fieldAvailability(key, { ...values, [key]: valid }, "lora"), key).toMatchObject({
        enabled: false, code: `fp8-${key.replaceAll("_", "-")}`, reason: expect.stringContaining("FP8"),
      });
      if (typeof valid === "string") expect(availableFieldOptions(field(key), "moss_image", conflict)).toEqual([valid]);
    }
    expect(fieldAvailability("base_compute", values, "lora").enabled).toBe(true);
    const imported = { ...values, full_fp16: true, train_base: true, nf4_prequantized_path: "nf4.safetensors" };
    expect(fieldAvailability("base_compute", imported, "lora")).toMatchObject({
      enabled: true, code: "fp8-config-conflict", reason: expect.stringMatching(/full_fp16.*train_base.*nf4_prequantized_path/),
    });
    expect(fieldAvailability("full_fp16", imported, "lora").code).toBe("audit-only");
    const network_args = JSON.stringify(["use_dora=true", "train_base=1", "unfrozen=false"]);
    expect(fieldAvailability("base_compute", { ...values, network_args }, "lora").reason)
      .toContain("network_args.use_dora、network_args.train_base");
  });

  it.each(recipes)("keeps %s swap restrictions conditional and leaves BF16 unchanged", (base_compute) => {
    const values = { model_family: "anima", base_compute, blocks_to_swap: 0 };
    expect(fieldAvailability("block_swap_transfer_dtype", values, "lora").code).toBe("block-swap-disabled");
    expect(availableFieldOptions(field("block_swap_transfer_dtype"), "anima", values)).toContain("int8");
    expect(fieldAvailability("moss_triton_fusion", values, "lora").visible).toBe(false);
    expect(fieldAvailability("dora_wd", values, "lora").enabled).toBe(false);
    expect(fieldAvailability("dora_wd", { ...values, dora_wd: true }, "lora").enabled).toBe(true);
    expect(fieldAvailability("torch_compile", { ...values, base_compute: "bf16" }, "lora").enabled).toBe(true);
  });
});

describe("legacy Krea-2 field constraints", () => {
  it("keeps the Krea-2 attention and selective-checkpoint choices", () => {
    expect(availableFieldOptions(field("attn_mode"), "krea2_raw")).toEqual([
      "torch",
      "flash",
      "sdpa",
    ]);
    expect(availableFieldOptions(field("selective_checkpoint"), "krea2")).toEqual([
      "off",
      "every_other",
    ]);
  });

  it("filters Krea-2 compile and V100 diagnostic options without affecting other families", () => {
    expect(availableFieldOptions(field("compile_inductor_mode"), "krea2_raw")).toEqual([
      "default",
    ]);
    expect(availableFieldOptions(field("v100_flash_stability"), "krea2_raw")).toEqual([
      "off",
    ]);
    expect(availableFieldOptions(field("compile_inductor_mode"), "anima")).toEqual(
      field("compile_inductor_mode").options,
    );
    expect(availableFieldOptions(field("selective_checkpoint"), "z_image")).toEqual(["off"]);
    expect(availableFieldOptions(field("base_compute"), "anima")).not.toContain("nf4");
    expect(availableFieldOptions(field("base_compute"), "krea2_raw")).toContain("nf4");
    expect(fieldAvailability("dora_wd", { model_family: "anima", use_moe_style: "shared_A" }, "hydralora").visible).toBe(false);
    expect(fieldAvailability("dora_wd", { model_family: "z_image" }, "lora").visible).toBe(true);
    expect(modelFamilyOptionSupported("dora_wd", "qwen_image_2_1", "true")).toBe(false);
  });

  it("keeps unsupported Krea-2 values editable until corrected without mutating the draft", () => {
    const values = {
      model_family: "krea2_raw",
      torch_compile: true,
      compile_dynamic_seq: true,
      compile_seq_bands: true,
      compile_inductor_mode: "reduce-overhead",
      selective_checkpoint: "mlp_only",
      v100_flash_stability: "safe",
    };
    const original = structuredClone(values);

    for (const key of ["compile_dynamic_seq", "compile_seq_bands", "compile_inductor_mode", "selective_checkpoint", "v100_flash_stability"]) {
      expect(fieldAvailability(key, values, "lora").enabled, key).toBe(true);
    }
    expect(availableFieldOptions(field("compile_inductor_mode"), "krea2_raw")).toEqual(["default"]);
    expect(availableFieldOptions(field("v100_flash_stability"), "krea2_raw")).toEqual(["off"]);
    expect(availableFieldOptions(field("selective_checkpoint"), "krea2_raw")).toEqual(["off", "every_other"]);

    const correctedValues = {
      ...values,
      compile_dynamic_seq: false,
      compile_seq_bands: false,
      compile_inductor_mode: "default",
      selective_checkpoint: "every_other",
      v100_flash_stability: "off",
    };
    for (const [key, code] of [
      ["compile_dynamic_seq", "krea2-compile-dynamic-seq"],
      ["compile_seq_bands", "krea2-compile-seq-bands"],
      ["compile_inductor_mode", "krea2-compile-inductor-mode"],
      ["v100_flash_stability", "krea2-v100-flash-stability"],
    ]) {
      expect(fieldAvailability(key, correctedValues, "lora")).toMatchObject({ enabled: false, code });
    }
    expect(fieldAvailability("selective_checkpoint", correctedValues, "lora").enabled).toBe(true);
    expect(values).toEqual(original);
    expect(availableFieldOptions(field("selective_checkpoint"), "krea2_raw")).not.toContain("mlp_only");
  });

  it("keeps corrective Krea-2 compile choices available when torch.compile is off", () => {
    const values = {
      model_family: "krea2_raw",
      torch_compile: false,
      compile_dynamic_seq: true,
      compile_seq_bands: true,
      compile_inductor_mode: "reduce-overhead",
    };
    expect(fieldAvailability("compile_dynamic_seq", values, "lora").enabled).toBe(true);
    expect(fieldAvailability("compile_seq_bands", values, "lora").enabled).toBe(true);
    expect(fieldAvailability("compile_inductor_mode", values, "lora").enabled).toBe(true);
  });

  it("keeps unknown-family attention fail-closed without imposing Krea-2 rules elsewhere", () => {
    expect(fieldAvailability("attn_mode", { model_family: "future_family" }, "lora")).toMatchObject({
      enabled: false,
      code: "model-family-unknown",
    });
    expect(fieldAvailability("compile_dynamic_seq", { model_family: "anima" }, "lora").enabled).toBe(true);
    expect(fieldAvailability("compile_inductor_mode", { model_family: "z_image" }, "lora").enabled).toBe(true);
  });
});
