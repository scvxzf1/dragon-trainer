import { describe, expect, it, vi } from "vitest";
import { parse as parseToml } from "smol-toml";
// @ts-expect-error Vitest runs under Node; the frontend app tsconfig omits Node types.
import { readFileSync } from "node:fs";

import {
  draftFromMerged,
  importedTrainingPath,
  inspectRawConfigOwnKeys,
  linkedTrainingPatch,
  rawConfigOwnKeys,
  TRAINING_FIELDS,
  trainingPatchValues,
  sameTrainingValue,
  restoreKnownFormDefaults,
  type TrainingDraft,
} from "./trainingForm";
import {
  availableFieldOptions,
  fieldAvailability,
  fieldsForConfig,
  filterTrainingFields,
} from "./fieldCatalog";
import {
  isScopeHiddenInApplicable,
  partitionClusterFields,
} from "./fieldHierarchy";
import { displayConfigValue } from "./domain/config-values.js";
import {
  CONFIG_FIELD_CATALOG,
  configFieldCatalogEntry,
} from "./domain/config-field-catalog.js";
import { FIELD_LABEL_ZH } from "./domain/labels-options.js";

function readConfig(relativePath: string) {
  return parseToml(
    readFileSync(new URL(relativePath, import.meta.url), "utf8"),
  ) as Record<string, unknown>;
}

function fieldManifest(config: Record<string, unknown>) {
  return new Map(
    fieldsForConfig(config).map((field) => {
      const owner = configFieldCatalogEntry(field.key);
      return [
        field.key,
        {
          kind: field.kind,
          group: field.group,
          owner: `${owner.location}/${owner.stage}/${owner.cluster}`,
        },
      ] as const;
    }),
  );
}

function diffFieldManifests(
  left: Map<string, unknown>,
  right: Map<string, unknown>,
) {
  const keys = new Set([...left.keys(), ...right.keys()]);
  return [...keys]
    .sort()
    .flatMap((key) => {
      const before = left.get(key);
      const after = right.get(key);
      if (before === undefined || after === undefined) return [];
      return JSON.stringify(before) === JSON.stringify(after)
        ? []
        : [{ key, before, after }];
    });
}

describe("training config form domain", () => {
  it("defaults MOSS tag dropout to zero without hiding an explicit value", () => {
    const key = "caption_tag_dropout_rate";
    const draft = { model_family: "moss_image", [key]: 0.2 };
    expect(displayConfigValue(key, draft)).toBe(0.2);
    expect(displayConfigValue(key, { model_family: "moss" })).toBe(0);
    expect(displayConfigValue(key, { model_family: "anima" })).toBe(0.1);
    const fields = fieldsForConfig(draft).filter((field) => field.key === key);
    expect(restoreKnownFormDefaults(draft, fields, new Set([key]))[key]).toBe(0);
  });

  it("constrains AUTO block swap VRAM reserve to the supported percentage range", () => {
    expect(
      TRAINING_FIELDS.find(
        (field) => field.key === "auto_block_swap_vram_reserve_percent",
      ),
    ).toMatchObject({
      kind: "number",
      group: "resources",
      min: 0,
      max: 90,
      step: 0.1,
    });
  });

  it("labels AUTO block swap preferences and retains family-specific option filtering", () => {
    const field = TRAINING_FIELDS.find(
      (candidate) => candidate.key === "auto_block_swap_preference",
    );
    expect(field).toMatchObject({
      kind: "select",
      options: ["balanced", "vram", "ram"],
      optionLabels: {
        balanced: "均衡",
        vram: "优先节省显存",
        ram: "优先节省内存",
      },
    });
    expect(availableFieldOptions(field!, "anima")).toEqual([
      "balanced",
      "vram",
    ]);
    expect(availableFieldOptions(field!, "z_image")).toEqual([
      "balanced",
      "vram",
    ]);
    expect(availableFieldOptions(field!, "krea2_raw")).toEqual([
      "balanced",
      "vram",
      "ram",
    ]);
  });

  it("opens Anima LoRA in BF16 and saves Block INT8 only when selected", () => {
    const template = readConfig("../../../../../configs/gui-methods/lora.toml");
    const baseline = draftFromMerged(template);
    expect(baseline.base_compute).toBe("bf16");
    expect(trainingPatchValues({ ...baseline, base_compute: "blockint8" }, baseline)).toEqual({
      base_compute: "w8a8_jetfire",
    });
  });

  it.each(["anima", "moss_image", "krea2_raw", "z_image", "qwen_image_2_1"])("links Jetfire fusion to the compute path for %s", (model_family) => {
    const source = { model_family, base_compute: "bf16", jetfire_mode: "forward_int8_backward_bf16" };
    const fields = fieldsForConfig(source);
    const baseline = draftFromMerged(source, fields);
    const selected = { ...baseline, ...linkedTrainingPatch(baseline, { base_compute: "block_int8" }, baseline) };
    expect(trainingPatchValues(selected, baseline, fields, source)).toEqual({
      base_compute: "w8a8_jetfire", jetfire_fused_nonlinear: true,
    });
    const reverted = { ...selected, ...linkedTrainingPatch(selected, { base_compute: "bf16" }, baseline) };
    expect(trainingPatchValues(reverted, baseline, fields, source)).toEqual({});
  });

  describe.each(["anima", "z_image"])("%s eager Jetfire fusion", (model_family) => {
    const draft = { model_family, base_compute: "bf16", torch_compile: false, jetfire_fused_nonlinear: false };

    it.each(["auto", "all", "norm", "RoPE, Norm", "on", true, 1])(
      "keeps fusion opt-in for DiT %s and restores a saved opt-in",
      (dit_triton_fusion) => {
        const patch = { base_compute: "block_int8", dit_triton_fusion };
        expect(linkedTrainingPatch(draft, patch)).toEqual(patch);
        const manual = { ...patch, jetfire_fused_nonlinear: true };
        expect(linkedTrainingPatch(draft, manual)).toEqual(manual);
        const saved = { ...draft, ...manual };
        expect(linkedTrainingPatch(draft, patch, saved)).toEqual(manual);
        expect(linkedTrainingPatch(saved, { base_compute: "bf16" })).toHaveProperty("jetfire_fused_nonlinear", false);
        expect(linkedTrainingPatch(saved, { dit_triton_fusion: "rope" })).toEqual({ dit_triton_fusion: "rope" });
      },
    );

    it.each(["off", "rope", "pack", "act,rope"])("defaults on with DiT %s", (dit_triton_fusion) => {
      const source = { ...draft, dit_triton_fusion };
      const patch = { base_compute: "jetfire" };
      expect(linkedTrainingPatch(source, patch)).toHaveProperty("jetfire_fused_nonlinear", true);
      const manual = { ...patch, jetfire_fused_nonlinear: false };
      expect(linkedTrainingPatch(source, manual)).toEqual(manual);
    });
  });

  it.each(["unknown", ""])("keeps Jetfire linear for %s until a supported family is picked", (model_family) => {
    const source = { model_family, base_compute: "bf16", jetfire_fused_nonlinear: false };
    const patch = linkedTrainingPatch(source, { base_compute: "w8a8_jetfire" });
    expect(patch).not.toHaveProperty("jetfire_fused_nonlinear");
    const picker = { model_family: "krea2_raw", pretrained_model_name_or_path: "krea.safetensors" };
    expect(linkedTrainingPatch({ ...source, ...patch }, picker)).toEqual({ ...picker, jetfire_fused_nonlinear: true });
  });

  it.each(["anima", "z_image"])("respects a saved %s Jetfire opt-out on load, model edits and undo", (family) => {
    const source = { model_family: family, base_compute: "jetfire", dit_triton_fusion: "off", jetfire_fused_nonlinear: false };
    const baseline = draftFromMerged(source, fieldsForConfig(source));
    expect(baseline.jetfire_fused_nonlinear).toBe(false);
    for (const model_family of ["moss_image", "z_image", "qwen_image_2_1"]) {
      expect(linkedTrainingPatch(baseline, { model_family })).toEqual({ model_family });
    }
    const away = { ...baseline, base_compute: "bf16" };
    expect({ ...away, ...linkedTrainingPatch(away, { base_compute: baseline.base_compute }, baseline) }).toEqual(baseline);
  });

  it("restores only known defaults for supplied editable fields and keeps unrelated draft keys", () => {
    const draft = {
      max_train_steps: 1600,
      adaptive_fp32_modules: '["custom"]',
      output_name: "keep me",
      unknown_extension: "untouched",
    };
    const restored = restoreKnownFormDefaults(
      draft,
      [
        { key: "max_train_steps", kind: "number", label: "steps", group: "training" },
        { key: "adaptive_fp32_modules", kind: "json", label: "modules", group: "resources" },
        { key: "unknown_extension", kind: "text", label: "extension", group: "training" },
      ],
      new Set(["max_train_steps", "adaptive_fp32_modules", "unknown_extension"]),
    );
    expect(restored).toEqual({
      ...draft,
      max_train_steps: 0,
      adaptive_fp32_modules: "[]",
    });
    expect(
      restoreKnownFormDefaults(draft, [
        { key: "max_train_steps", kind: "number", label: "steps", group: "training" },
      ], new Set()),
    ).toEqual(draft);
  });

  it("keeps automatic OOM swap budget at zero and out of unrelated config patches", () => {
    const field = TRAINING_FIELDS.find(
      (candidate) => candidate.key === "adaptive_oom_retry_max_swap",
    );
    expect(field).toMatchObject({
      kind: "number",
      group: "resources",
      min: 0,
      label: "OOM 交换块预算（0=自动）",
    });
    expect(FIELD_LABEL_ZH.adaptive_oom_retry_max_swap).toBe(
      "OOM 交换块预算（0=自动）",
    );

    const fields = fieldsForConfig({});
    expect(draftFromMerged({}, fields).adaptive_oom_retry_max_swap).toBe(0);

    const source = {
      adaptive_oom_retry_max_swap: 0,
      output_name: "before",
    };
    const sourceFields = fieldsForConfig(source);
    const baseline = draftFromMerged(source, sourceFields);
    expect(baseline.adaptive_oom_retry_max_swap).toBe(0);
    expect(
      trainingPatchValues(
        { ...baseline, output_name: "after" },
        baseline,
        sourceFields,
        source,
      ),
    ).toEqual({ output_name: "after" });
  });

  it("ignores equivalent numeric and JSON formatting changes", () => {
    expect(sameTrainingValue("1.0", 1, "number")).toBe(true);
    expect(sameTrainingValue("", 0, "number")).toBe(false);
    expect(sameTrainingValue('[ "keep" ]', '["keep"]', "json")).toBe(true);
    expect(
      trainingPatchValues(
        { network_args: '[ "keep" ]' },
        { network_args: '["keep"]' },
        [{ key: "network_args", kind: "json", label: "Args", group: "method" }],
      ),
    ).toEqual({});
  });

  it("reports malformed JSON and keeps it dirty even when both values match", () => {
    const warning = vi.spyOn(console, "warn").mockImplementation(() => {});
    try {
      expect(sameTrainingValue("", "", "json")).toBe(true);
      expect(warning).not.toHaveBeenCalled();
      expect(sameTrainingValue("[", "[", "json")).toBe(false);
      expect(sameTrainingValue("[", "[]", "json")).toBe(false);
      expect(warning).toHaveBeenCalledWith(
        expect.stringContaining("JSON 比较失败"),
      );
    } finally {
      warning.mockRestore();
    }
  });
  it("uses catalog defaults without writing unedited keys", () => {
    const baseline = draftFromMerged({
      output_name: "run",
      gradient_checkpointing: true,
    });
    expect(baseline.max_train_steps).toBe(
      displayConfigValue("max_train_steps", {}),
    );
    expect(baseline.network_dim).toBe(displayConfigValue("network_dim", {}));

    expect(
      trainingPatchValues({ ...baseline, output_name: "edited" }, baseline),
    ).toEqual({
      output_name: "edited",
    });
  });

  it("materializes an explicit integer seed when pipeline parallelism is enabled", () => {
    const baseline = draftFromMerged({});
    const draft = {
      ...draftFromMerged({}),
      pipeline_parallel: true,
      seed: 42,
    };
    expect(trainingPatchValues(draft, baseline)).toMatchObject({
      pipeline_parallel: true,
      seed: 42,
    });
    expect(() => trainingPatchValues({ ...draft, seed: "" }, baseline))
      .toThrow("显式整数 seed");
    expect(() => trainingPatchValues({ ...draft, seed: -1 }, baseline))
      .toThrow("显式整数 seed");
    expect(() => trainingPatchValues({ ...draft, seed: 2 ** 32 }, baseline))
      .toThrow("显式整数 seed");
  });

  it("does not add a seed to non-PP patches", () => {
    const baseline = draftFromMerged({});
    expect(trainingPatchValues(baseline, baseline)).not.toHaveProperty("seed");
  });

  it("hydrates an unset PP seed as empty and blocks saving until it is explicit", () => {
    const config = { pipeline_parallel: true };
    const draft: Record<string, string | number | boolean> = {
      ...draftFromMerged(config),
      pipeline_parallel: true,
    };
    expect(draft.seed).toBe("");
    expect(() => trainingPatchValues(draft, draft))
      .toThrow("显式整数 seed");
    expect(trainingPatchValues({ ...draft, seed: 42 }, draft, undefined, config))
      .toMatchObject({ seed: 42 });
  });

  it("keeps the normal default seed for non-PP configs", () => {
    expect(draftFromMerged({}).seed).toBe(42);
  });

  it("hydrates boolean fields as booleans and keeps a false weight-dimension switch inactive", () => {
    const source = {
      model_family: "anima",
      dim_from_weights: false,
      network_weights: "adapter.safetensors",
      network_dim: 16,
      cache_latents: true,
      weighted_captions: false,
      use_custom_down_autograd: false,
    };
    const fields = fieldsForConfig(source);
    for (const key of ["dim_from_weights", "cache_latents", "weighted_captions", "use_custom_down_autograd"]) {
      expect(fields.find((field) => field.key === key)?.kind).toBe("boolean");
    }
    expect(fieldsForConfig({}).find((field) => field.key === "dim_from_weights")?.kind).toBe("boolean");
    expect(fieldsForConfig({}).find((field) => field.key === "use_custom_down_autograd")?.kind).toBe("boolean");

    const baseline = draftFromMerged(source, fields);
    expect(baseline.dim_from_weights).toBe(false);
    expect(baseline.cache_latents).toBe(true);
    expect(baseline.weighted_captions).toBe(false);
    expect(fieldAvailability("network_dim", baseline, "lora").enabled).toBe(true);
    expect(fieldAvailability("network_dim", { ...baseline, dim_from_weights: "false" }, "lora").enabled).toBe(true);
    expect(fieldAvailability("network_dim", { ...baseline, dim_from_weights: true }, "lora").enabled).toBe(false);
    expect(trainingPatchValues(baseline, baseline, fields, source)).toEqual({});
    expect(draftFromMerged({ dim_from_weights: "false" }, fields).dim_from_weights).toBe(false);
  });

  it("keeps boolean controls boolean from interaction through config patching", () => {
    const source = {
      model_family: "anima",
      use_ortho: false,
      route_per_layer: false,
      reuse_vae_latents: true,
      use_moe_style: "false",
    };
    const fields = fieldsForConfig(source);
    const baseline = draftFromMerged(source, fields);
    expect(baseline.use_ortho).toBe(false);
    expect(baseline.route_per_layer).toBe(false);
    expect(fields.find((field) => field.key === "use_ortho")?.kind).toBe("boolean");
    expect(fields.find((field) => field.key === "use_moe_style")?.kind).not.toBe("boolean");

    expect(
      trainingPatchValues(
        { ...baseline, use_ortho: true, reuse_vae_latents: false },
        baseline,
        fields,
        source,
      ),
    ).toEqual({ use_ortho: true, reuse_vae_latents: false });
    expect(trainingPatchValues(baseline, baseline, fields, source)).toEqual({});
  });

  it("covers the live catalog once and retains unknown network arguments", () => {
    const original = {
      network_args: ["custom_extension=keep", "resampler_heads=8"],
    };
    const fields = fieldsForConfig(original);
    const keys = fields.map((field) => field.key);
    expect(new Set(keys).size).toBe(keys.length);
    for (const key of Object.keys(CONFIG_FIELD_CATALOG))
      expect(keys).toContain(key);
    const baseline = draftFromMerged(original, fields);
    expect(
      trainingPatchValues(
        { ...baseline, resampler_heads: 16 },
        baseline,
        fields,
        original,
      ),
    ).toEqual({
      network_args: ["custom_extension=keep", "resampler_heads=16"],
    });
    expect(trainingPatchValues(baseline, baseline, fields, original)).toEqual(
      {},
    );
  });

  it("keeps key, type, group, and owner stable across representative TOML manifests", () => {
    const profiles = [
      ["anima", "../../../../../configs/methods/lora.toml"],
      ["krea2", "../../../../../configs/methods/krea2_lora.toml"],
      ["z_image", "../../../../../configs/methods/z_image_lora.toml"],
      ["qwen", "../../../../../configs/methods/qwen_image_2_1_lora.toml"],
    ] as const;
    const manifests = profiles.map(([name, path]) => [
      name,
      fieldManifest(readConfig(path)),
    ] as const);
    const reference = manifests[0];
    const differences = manifests.slice(1).flatMap(([name, manifest]) =>
      diffFieldManifests(reference[1], manifest).map((difference) => ({
        profile: name,
        ...difference,
      })),
    );

    expect(differences, JSON.stringify(differences, null, 2)).toEqual([]);
    expect(configFieldCatalogEntry("__future_runtime_field__")).toMatchObject({
      location: "audit_only",
      stage: "resources",
      cluster: "unclassified",
    });
    expect(CONFIG_FIELD_CATALOG["__future_runtime_field__"]).toBeUndefined();
    expect(
      fieldsForConfig({ __future_runtime_field__: 7 }).find(
        (field) => field.key === "__future_runtime_field__",
      ),
    ).toMatchObject({ kind: "number", group: "training" });
  });

  it("preserves raw argument edits when also changing a mapped control", () => {
    const original = { network_args: ["unknown=old"] };
    const fields = fieldsForConfig(original);
    const baseline = draftFromMerged(original, fields);
    const patch = trainingPatchValues(
      { ...baseline, network_args: '["unknown=new"]', resampler_heads: 16 },
      baseline,
      fields,
      original,
    );
    expect(patch).toEqual({
      network_args: ["unknown=new", "resampler_heads=16"],
    });
  });

  it("tracks only top-level TOML ownership and normalizes imported save-as paths", () => {
    expect([
      ...rawConfigOwnKeys(
        [
          'output_name = "run"',
          "max_train_steps = 100",
          "[variant]",
          'family = "lora"',
        ].join("\n"),
      ),
    ]).toEqual(["output_name", "max_train_steps"]);
    expect(importedTrainingPath("dragon copy.toml")).toBe(
      "configs/imported/dragon_copy.toml",
    );
    expect(importedTrainingPath("../escape")).toBe(
      "configs/imported/escape.toml",
    );
  });

  it("distinguishes empty TOML from parse errors without claiming failed fields are absent", () => {
    expect(inspectRawConfigOwnKeys(" \n")).toEqual({
      keys: new Set(),
      status: "empty",
    });
    expect(inspectRawConfigOwnKeys('output_name = "run"')).toMatchObject({
      status: "parsed",
      keys: new Set(["output_name"]),
    });

    const warning = vi.spyOn(console, "warn").mockImplementation(() => {});
    try {
      const failed = inspectRawConfigOwnKeys('output_name = "');
      expect(failed.status).toBe("parse-error");
      expect(failed.keys).toEqual(new Set());
      expect(failed.errorMessage).toEqual(expect.any(String));
      expect(warning).toHaveBeenCalledWith(
        expect.stringContaining("TOML 解析失败"),
      );
    } finally {
      warning.mockRestore();
    }
  });

  it("keeps resolvable conflicts visible while disabling their controls", () => {
    const availability = fieldAvailability(
      "max_train_steps",
      { model_family: "krea2_raw", max_train_epochs: 43 },
      "lora",
    );
    expect(availability).toMatchObject({
      visible: true,
      enabled: false,
      code: "epochs-override-steps",
    });
    expect(availability.reason).toContain("max_train_epochs");
  });

  it("preserves manual and AUTO swap values while patching only the toggled mode", () => {
    expect(draftFromMerged({}, fieldsForConfig({})).auto_block_swap).toBe(false);
    const source = {
      model_family: "krea2_raw",
      auto_block_swap: false,
      auto_block_swap_mode: "dynamic",
      auto_block_swap_interval: 8,
      blocks_to_swap: 20,
    };
    const fields = fieldsForConfig(source);
    const manual = draftFromMerged(source, fields);
    const automatic: TrainingDraft = { ...manual, auto_block_swap: true };

    expect(fieldAvailability("auto_block_swap_mode", manual, "lora")).toMatchObject({
      enabled: false,
      code: "auto-block-swap-disabled",
    });
    expect(fieldAvailability("blocks_to_swap", automatic, "lora")).toMatchObject({
      visible: true,
      enabled: false,
      code: "auto-block-swap-enabled",
    });
    expect(fieldAvailability("block_swap_restore_mode", {
      model_family: "krea2_raw",
      auto_block_swap: true,
      blocks_to_swap: 0,
    }, "lora")).toMatchObject({ visible: true, enabled: true });
    expect(automatic.blocks_to_swap).toBe(20);
    expect(trainingPatchValues(automatic, manual, fields, source)).toEqual({
      auto_block_swap: true,
    });

    const autoSource = { ...source, auto_block_swap: true, blocks_to_swap: 17 };
    const autoDraft = draftFromMerged(autoSource, fieldsForConfig(autoSource));
    const returnedToManual: TrainingDraft = {
      ...autoDraft,
      auto_block_swap: false,
    };
    expect(returnedToManual.blocks_to_swap).toBe(17);
    expect(fieldAvailability("blocks_to_swap", returnedToManual, "lora")).toMatchObject({
      visible: true,
      enabled: true,
    });
    expect(
      trainingPatchValues(
        returnedToManual,
        autoDraft,
        fieldsForConfig(autoSource),
        autoSource,
      ),
    ).toEqual({ auto_block_swap: false });
  });

  it("preserves compile child values and patches only explicit parent changes", () => {
    const source = {
      model_family: "anima",
      torch_compile: false,
      compile_block_scope: "resident",
      compile_dynamic_seq: false,
      compile_seq_bands: true,
    };
    const fields = fieldsForConfig(source);
    const baseline = draftFromMerged(source, fields);
    const compileEnabled: TrainingDraft = { ...baseline, torch_compile: true };

    expect(fieldAvailability("compile_block_scope", baseline, "lora")).toMatchObject({
      visible: true,
      enabled: false,
      code: "torch-compile-disabled",
    });
    expect(
      fieldAvailability("compile_seq_bands", compileEnabled, "lora"),
    ).toMatchObject({ enabled: false, code: "compile-dynamic-seq-disabled" });
    expect(compileEnabled.compile_block_scope).toBe("resident");
    expect(compileEnabled.compile_seq_bands).toBe(true);
    expect(trainingPatchValues(compileEnabled, baseline, fields, source)).toEqual({
      torch_compile: true,
    });
  });

  it("hides unrelated method branches from the applicable view but keeps them auditable", () => {
    const availability = fieldAvailability(
      "lora_adapter_kind",
      { model_family: "anima" },
      "ip_adapter",
    );
    expect(availability).toMatchObject({
      visible: false,
      enabled: false,
      code: "method-context",
    });
    expect(availability.reason).toContain("IP-Adapter");
  });

  it("does not let search bypass the applicable view", () => {
    const fields = fieldsForConfig({
      model_family: "anima",
      lora_adapter_kind: "lora",
    });
    const draft = {
      model_family: "anima",
      lora_adapter_kind: "lora",
    } as TrainingDraft;
    const baseline = { ...draft };
    const applicable = filterTrainingFields(
      fields,
      draft,
      baseline,
      "lora_adapter_kind",
      "applicable",
      "ip_adapter",
    );
    expect(applicable.map((field) => field.key)).not.toContain("lora_adapter_kind");

    const audit = filterTrainingFields(
      fields,
      draft,
      baseline,
      "lora_adapter_kind",
      "all",
      "ip_adapter",
    );
    expect(audit.map((field) => field.key)).toContain("lora_adapter_kind");
  });

  it("keeps hidden branches and unknown keys in audit without making them editable", () => {
    const source = {
      model_family: "anima",
      use_ip_adapter: false,
      pe_lora_enabled: false,
      resampler_heads: 8,
      pe_lora_rank: 4,
      __future_runtime_field__: 7,
    };
    expect(fieldAvailability("use_ip_adapter", source, "ip_adapter")).toMatchObject({
      visible: true, enabled: true,
    });
    expect(fieldAvailability("resampler_heads", source, "ip_adapter")).toMatchObject({
      visible: false, enabled: false, code: "feature-disabled",
    });
    expect(fieldAvailability("pe_lora_rank", source, "ip_adapter")).toMatchObject({
      visible: false, enabled: false, code: "feature-disabled",
    });
    expect(fieldAvailability("__future_runtime_field__", source, "ip_adapter")).toMatchObject({
      visible: false, enabled: false, code: "audit-only",
    });
    expect(fieldAvailability("dit_path", source, "lora")).toMatchObject({
      visible: false, enabled: false,
    });
    expect(fieldAvailability("dit_path", source, "spd")).toMatchObject({
      visible: true, enabled: true,
    });
    expect(fieldAvailability("resampler_heads", { ...source, use_ip_adapter: true }, "ip_adapter")).toMatchObject({
      visible: true, enabled: true,
    });
    expect(fieldAvailability("pe_lora_rank", { ...source, use_ip_adapter: true }, "ip_adapter")).toMatchObject({
      visible: false, enabled: false, code: "feature-disabled",
    });

    const fields = fieldsForConfig(source);
    const baseline = draftFromMerged(source, fields);
    expect(filterTrainingFields(fields, baseline, baseline, "__future_runtime_field__", "applicable", "ip_adapter"))
      .toEqual([]);
    expect(filterTrainingFields(fields, baseline, baseline, "__future_runtime_field__", "all", "ip_adapter"))
      .toHaveLength(1);
    expect(filterTrainingFields(fields, { ...baseline, __future_runtime_field__: 8 }, baseline, "__future_runtime_field__", "changed", "ip_adapter"))
      .toHaveLength(1);
    expect(fieldAvailability("adaptive_precision", source, "ip_adapter")).toMatchObject({
      visible: true, enabled: true,
    });
  });

  it("owns the Qwen task selector and defaults old configs to t2i", () => {
    const qwenFields = fieldsForConfig({ model_family: "qwen_image_2_1" });
    expect(qwenFields.find((field) => field.key === "qwen_image_2_1_task")).toMatchObject({
      kind: "select",
      options: ["t2i", "edit"],
    });
    expect(draftFromMerged({ model_family: "qwen_image_2_1" }, qwenFields).qwen_image_2_1_task)
      .toBe("t2i");
    expect(fieldAvailability("qwen_image_2_1_task", { model_family: "qwen_image_2_1" }, "lora"))
      .toMatchObject({ visible: true, enabled: true });
    expect(fieldAvailability("qwen_image_2_1_task", { model_family: "anima" }, "lora"))
      .toMatchObject({ visible: false, enabled: false, code: "qwen-task-family" });
  });

  it("defaults and scopes the Qwen text encoder cache policy", () => {
    const fields = fieldsForConfig({ model_family: "qwen_image_2_1" });
    expect(fields.find((field) => field.key === "qwen_text_encoder_cache_policy")).toMatchObject({
      kind: "select",
      options: ["auto", "cpu_offload", "gpu", "cpu"],
      defaultValue: "auto",
    });
    expect(draftFromMerged({ model_family: "qwen_image_2_1" }, fields).qwen_text_encoder_cache_policy)
      .toBe("auto");
    expect(fieldAvailability("qwen_text_encoder_cache_policy", { model_family: "qwen_image_2_1", qwen_image_2_1_task: "edit" }, "lora"))
      .toMatchObject({ visible: true, enabled: true });
    expect(fieldAvailability("qwen_text_encoder_cache_policy", { model_family: "anima" }, "lora"))
      .toMatchObject({ visible: false, enabled: false, code: "qwen-cache-family" });
  });

  it("keeps debug_finite_checks, layer_start, qwen compile_dynamic_seq, and sigmoid hierarchy accurate", () => {
    expect(fieldAvailability("debug_finite_checks", { model_family: "anima", torch_compile: false }, "lora"))
      .toMatchObject({ visible: true, enabled: true });

    expect(fieldAvailability("layer_start", { model_family: "anima", use_ortho: false, use_timestep_mask: false }, "lora"))
      .toMatchObject({ visible: true, enabled: true });

    const qwenField = fieldsForConfig({ model_family: "qwen_image_2_1", compile_dynamic_seq: false })
      .find((field) => field.key === "compile_dynamic_seq")!;
    const krea2Field = fieldsForConfig({ model_family: "krea2_raw", compile_dynamic_seq: false })
      .find((field) => field.key === "compile_dynamic_seq")!;
    expect(isScopeHiddenInApplicable(qwenField, { model_family: "qwen_image_2_1", compile_dynamic_seq: false }, { model_family: "qwen_image_2_1", compile_dynamic_seq: false }))
      .toBe(false);
    expect(isScopeHiddenInApplicable(krea2Field, { model_family: "krea2_raw", compile_dynamic_seq: false }, { model_family: "krea2_raw", compile_dynamic_seq: false }))
      .toBe(true);

    const scheduleFields = fieldsForConfig({
      timestep_sampling: "sigmoid",
      weighting_scheme: "none",
      sigmoid_scale: 1.0,
      sigmoid_bias: 0.0,
    }).filter((field) => ["timestep_sampling", "weighting_scheme", "sigmoid_scale", "sigmoid_bias"].includes(field.key));
    const draft = { timestep_sampling: "sigmoid", weighting_scheme: "none", sigmoid_scale: 1.0, sigmoid_bias: 0.0 };
    const partition = partitionClusterFields(scheduleFields, {
      draft,
      baseline: draft,
      ownKeys: new Set(),
      getAvailability: (key) => fieldAvailability(key, draft, "lora"),
    });
    const tsItem = partition.items.find((item) => item.field.key === "timestep_sampling")!;
    expect(tsItem.children.map((child) => child.key)).toEqual(["sigmoid_scale", "sigmoid_bias"]);
  });

  it("gates block_swap_disk_slab controls on swap count, slab restore mode, bf16 transfer, and slab dir", () => {
    expect(
      fieldAvailability("block_swap_disk_slab_dir", {
        model_family: "krea2_raw",
        blocks_to_swap: 0,
        block_swap_restore_mode: "slab",
        block_swap_transfer_dtype: "bf16",
      }, "lora"),
    ).toMatchObject({ visible: true, enabled: false, code: "block-swap-disabled" });

    expect(
      fieldAvailability("block_swap_disk_slab_dir", {
        model_family: "krea2_raw",
        blocks_to_swap: 12,
        block_swap_restore_mode: "foreach",
        block_swap_transfer_dtype: "bf16",
      }, "lora"),
    ).toMatchObject({ visible: true, enabled: false, code: "block-swap-disk-restore-mode" });

    expect(
      fieldAvailability("block_swap_disk_slab_dir", {
        model_family: "krea2_raw",
        blocks_to_swap: 12,
        block_swap_restore_mode: "slab",
        block_swap_transfer_dtype: "int8",
      }, "lora"),
    ).toMatchObject({ visible: true, enabled: false, code: "block-swap-disk-transfer-dtype" });

    expect(
      fieldAvailability("block_swap_disk_slab_dir", {
        model_family: "krea2_raw",
        blocks_to_swap: 12,
        block_swap_restore_mode: "slab",
        block_swap_transfer_dtype: "bf16",
        block_swap_disk_slab_dir: "",
      }, "lora"),
    ).toMatchObject({ visible: true, enabled: true });

    expect(
      fieldAvailability("block_swap_disk_ring_size", {
        model_family: "krea2_raw",
        blocks_to_swap: 12,
        block_swap_restore_mode: "slab",
        block_swap_transfer_dtype: "bf16",
        block_swap_disk_slab_dir: "",
      }, "lora"),
    ).toMatchObject({ visible: true, enabled: false, code: "block-swap-disk-disabled" });

    expect(
      fieldAvailability("block_swap_disk_evict_page_cache", {
        model_family: "krea2_raw",
        blocks_to_swap: 12,
        block_swap_restore_mode: "slab",
        block_swap_transfer_dtype: "bf16",
        block_swap_disk_slab_dir: "/mnt/nvme/slabs",
      }, "lora"),
    ).toMatchObject({ visible: true, enabled: true });
  });
});
