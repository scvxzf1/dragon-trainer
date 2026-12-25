import { expect, it } from "vitest";
import {
  configureModelFamilyCapabilities,
  FALLBACK_MODEL_FAMILIES,
} from "./domain/model-family.js";
import { fieldsForConfig, filterTrainingFields } from "./fieldCatalog";
import {
  isMemoryField,
  memoryFieldSearch,
  memoryGroups,
  memoryGroupSummary,
  memoryPipelineNodes,
  memoryPresets,
  memoryRelationHints,
  memoryWarningDetails,
  memoryWarnings,
  restorePreset,
} from "./memoryOptimization";
import { draftFromMerged, trainingPatchValues, type TrainingDraft } from "./trainingForm";

it.each(["anima", "moss_image", "krea2_raw", "qwen_image_2_1", "z_image"])(
  "builds a bounded manual swap preset for %s and respects fixed switches",
  (model_family) => {
    const source = { model_family, blocks_to_swap: 0, selective_checkpoint: "off", gradient_checkpointing: true };
    const draft = draftFromMerged(source, fieldsForConfig(source));
    const preset = memoryPresets(draft, "lora", 5)[1];
    expect(preset.reason).toBeUndefined();
    expect(preset.applied.blocks_to_swap).toBe(5);
    expect(preset.applied).not.toHaveProperty("gradient_checkpointing");
    expect(preset.diffs.some((item) => item.key === "blocks_to_swap" && item.to === "5 块")).toBe(true);
    expect(memoryPresets({ ...draft, pipeline_parallel: true }, "lora")[1].reason).toBeTruthy();
    expect(memoryPresets(draft, "lora", 0)[1].reason).toBeTruthy();
  },
);

it("switches AUTO off before checking manual swap and preserves later edits on undo", () => {
  const before: TrainingDraft = { model_family: "anima", auto_block_swap: true, gradient_checkpointing: false };
  const { label, applied, reason } = memoryPresets(before, "lora")[1];
  expect(reason).toBeUndefined();
  expect(applied).toMatchObject({ auto_block_swap: false, blocks_to_swap: 8 });
  const undo = { label, applied, before, baseline: before };
  expect(restorePreset({ ...before, ...applied }, undo)).toEqual(before);
  const manual = { blocks_to_swap: 4, train_batch_size: 2 };
  expect(restorePreset({ ...before, ...applied, ...manual }, undo)).toEqual({ ...before, ...manual });
});

it("offers Jetfire and offline-quant presets with accurate family-specific diffs", () => {
  const animaDraft = draftFromMerged(
    { model_family: "anima", base_compute: "bf16", mixed_precision: "bf16", gradient_checkpointing: true },
    fieldsForConfig({ model_family: "anima" }),
  );
  const jetfireAnima = memoryPresets(animaDraft, "lora").find((item) => item.id === "jetfire-int8")!;
  expect(jetfireAnima.reason).toBeUndefined();
  expect(jetfireAnima.applied).toMatchObject({ base_compute: "w8a8_jetfire", jetfire_fused_nonlinear: true });

  const fused = { ...animaDraft, ...jetfireAnima.applied };
  const offline = memoryPresets(fused, "lora").find((item) => item.id === "offline-quant-safe")!;
  expect(offline.reason).toBeUndefined();
  expect(offline.applied).toMatchObject({ base_compute: "bf16", jetfire_fused_nonlinear: false });
  expect(restorePreset({ ...fused, ...offline.applied }, {
    label: offline.label, before: fused, baseline: animaDraft, applied: offline.applied,
  })).toEqual(fused);

  const auto = { ...animaDraft, auto_block_swap: true, jetfire_mode: "forward_int8_backward_bf16" };
  const switched = memoryPresets(auto, "lora").find((item) => item.id === "jetfire-int8")!;
  expect(switched.reason).toBeUndefined();
  expect(switched.applied).toMatchObject({ auto_block_swap: false, jetfire_mode: "bidirectional_int8" });
  expect(memoryWarnings({ ...auto, ...switched.applied })).toEqual([]);
});

it.each([
  ["anima", "auto", false, false], ["anima", "auto", true, true],
  ["z_image", "auto", false, false], ["z_image", "off", false, true],
  ["krea2_raw", "auto", false, true], ["moss_image", "auto", false, true], ["qwen_image_2_1", "auto", false, true],
] as const)("aligns Jetfire preset and hint on %s with DiT %s (compile=%s)", (model_family, dit_triton_fusion, torch_compile, recommend) => {
  const source = { model_family, torch_compile, dit_triton_fusion, base_compute: "bf16" };
  const draft = draftFromMerged(source, fieldsForConfig(source));
  const preset = memoryPresets(draft, "lora").find((item) => item.id === "jetfire-int8")!;
  expect(preset.reason).toBeUndefined();
  expect(preset.applied.jetfire_fused_nonlinear).toBe(recommend ? true : undefined);
  const hints = memoryRelationHints({ ...draft, base_compute: "jetfire" });
  expect(hints.compute.some((hint) => hint.targetKey === "jetfire_fused_nonlinear")).toBe(recommend);
});

it("preserves a saved Z-Image opt-in and later manual edits across preset undo", () => {
  const source = {
    model_family: "z_image", base_compute: "w8a8_jetfire", torch_compile: false, dit_triton_fusion: "auto",
    jetfire_fused_nonlinear: true, jetfire_mode: "forward_int8_backward_bf16",
  };
  const baseline = draftFromMerged(source, fieldsForConfig(source));
  expect(baseline.jetfire_fused_nonlinear).toBe(true);
  const preset = memoryPresets(baseline, "lora").find((item) => item.id === "jetfire-int8")!;
  expect(preset.values).not.toHaveProperty("jetfire_fused_nonlinear");
  expect(preset.applied.jetfire_mode).toBe("bidirectional_int8");
  const edited = { ...baseline, ...preset.applied, jetfire_fused_nonlinear: false };
  expect(restorePreset(edited, { ...preset, before: baseline, baseline })).toEqual({
    ...baseline, jetfire_fused_nonlinear: false,
  });
});

it.each(["jetfire-int8", "offline-quant-safe"])("resets incompatible imported Qwen options for %s", (id) => {
  const source = {
    model_family: "qwen_image_2_1",
    base_compute: "bf16",
    mixed_precision: "bf16",
    gradient_checkpointing: true,
    blocks_to_swap: 0,
    block_swap_transfer_dtype: "int8",
    qwen_fused_projections: "all",
    qwen_saved_projection_blocks: 3,
    qwen_projection_budget_mib: 256,
    qwen_segmented_training: true,
    adaptive_fp32_modules: ["norm"],
    torch_compile: true,
  };
  const fields = fieldsForConfig(source);
  const draft = draftFromMerged(source, fields);
  expect(memoryGroupSummary("qwen", draft)).toContain("ALL");
  const preset = memoryPresets(draft, "lora").find((item) => item.id === id)!;
  expect(preset.reason).toBeUndefined();
  const patch = trainingPatchValues({ ...draft, ...preset.applied }, draft, fields, source);
  expect(patch).toMatchObject({
    block_swap_transfer_dtype: "bf16",
    qwen_fused_projections: "off",
    qwen_saved_projection_blocks: 0,
    qwen_projection_budget_mib: 0,
    qwen_segmented_training: false,
  });
  if (id === "offline-quant-safe") {
    expect(preset.values).not.toHaveProperty("jetfire_fused_nonlinear");
    expect(patch).not.toHaveProperty("jetfire_fused_nonlinear");
    expect(patch).toMatchObject({ torch_compile: false, adaptive_fp32_modules: [] });
  } else {
    expect(preset.values.jetfire_fused_nonlinear).toBe(true);
    expect(patch).toMatchObject({ base_compute: "w8a8_jetfire", jetfire_fused_nonlinear: true });
  }
});

it("keeps the offline preset usable for sparse Qwen configs without adding audit fields", () => {
  const source = { model_family: "qwen_image_2_1", mixed_precision: "fp16", full_fp16: true };
  const fields = fieldsForConfig(source);
  const draft = draftFromMerged(source, fields);
  const preset = memoryPresets(draft, "lora").find((item) => item.id === "offline-quant-safe")!;
  expect(preset.reason).toBeUndefined();
  expect(preset.applied).toMatchObject({ mixed_precision: "bf16", full_fp16: false });
  expect(Object.keys(preset.applied).filter((key) => key.startsWith("qwen_"))).toEqual([]);
});

it.each(["jetfire-int8", "offline-quant-safe"])("persists BF16 after manual precision and adaptive edits for %s", (id) => {
  const source = {
    model_family: "anima", mixed_precision: "fp16", base_compute: "bf16", gradient_checkpointing: true,
    adaptive_precision: "fp16_fp32", adaptive_oom_retry: true, adaptive_oom_retry_resume: true,
  };
  const fields = fieldsForConfig(source);
  const baseline = draftFromMerged(source, fields);
  const draft = { ...baseline, precision_preference: "fp32" };
  const preset = memoryPresets(draft, "lora").find((item) => item.id === id)!;
  expect(preset.reason).toBeUndefined();
  const next = { ...draft, ...preset.applied };
  expect(next.precision_preference).toBe("bf16");
  expect(trainingPatchValues(next, baseline, fields, source)).toMatchObject({
    mixed_precision: "bf16", adaptive_precision: "off", adaptive_oom_retry: false, adaptive_oom_retry_resume: false,
  });
  expect(restorePreset(next, { ...preset, before: draft, baseline })).toEqual(draft);
});

it.each([
  { use_lokr: true }, { dora_wd: true }, { network_args: ["use_ortho=true"] }, { network_args: ["use_lokr=True"] },
])("explains the offline preset's plain LoRA requirement for %j", (flags) => {
  const source = { model_family: "krea2_raw", ...flags };
  const draft = draftFromMerged(source, fieldsForConfig(source));
  expect(memoryPresets(draft, "lora").find((item) => item.id === "offline-quant-safe")?.reason).toContain("普通 LoRA");
});

it("groups each filtered parameter once with core vs extended tiers", () => {
  const fields = fieldsForConfig({}).filter(isMemoryField);
  const groups = memoryGroups(fields);
  const keys = groups.flatMap((group) => group.fields.map(({ key }) => key));
  expect(new Set(keys).size).toBe(fields.length);
  expect(keys).toEqual(expect.arrayContaining(["base_compute", "preprocess_memory_profile", "sample_vae_decode", "use_vae_cache"]));
  expect(keys).not.toContain("sample_prompts");
  expect(groups.filter((g) => g.tier === "core").map((g) => g.id)).toEqual([
    "compute",
    "activation",
    "residency",
    "compile",
    "batch",
  ]);
  const found = filterTrainingFields(fields, {}, {}, memoryFieldSearch("3-bit"), "all", "lora");
  expect(memoryGroups(found)[0].fields.map(({ key }) => key)).toEqual(["base_compute"]);
});

it("flags compression conflicts with one-click fixes and builds linked pipeline nodes", () => {
  const draft: TrainingDraft = {
    model_family: "anima",
    base_compute: "blockint8",
    block_swap_transfer_dtype: "int8",
    blocks_to_swap: 0,
    gradient_checkpointing: true,
  };
  expect(memoryWarnings({ ...draft, auto_block_swap: true, block_swap_transfer_dtype: "bf16" })[0][0]).toBe("auto_block_swap");
  expect(memoryWarnings(draft)[0][0]).toBe("block_swap_transfer_dtype");
  expect(memoryWarnings({ ...draft, block_swap_transfer_dtype: "bf16", auto_block_swap: "false" })).toEqual([]);
  expect(memoryWarnings({ blocks_to_swap: 1, cpu_offload_checkpointing: true, gradient_checkpointing: true })[0][0]).toBe("blocks_to_swap");

  const details = memoryWarningDetails(draft);
  expect(details[0].fix?.patch).toEqual({ block_swap_transfer_dtype: "bf16" });

  const nodes = memoryPipelineNodes(draft, details);
  expect(nodes.find((node) => node.id === "residency")?.status).toBe("warning");
  expect(nodes.find((node) => node.id === "activation")?.value).toBe("完整重算");

  const hints = memoryRelationHints({ ...draft, block_swap_transfer_dtype: "bf16", blocks_to_swap: 8 });
  expect(hints.compute?.some((hint) => hint.targetKey === "block_swap_transfer_dtype")).toBe(true);
  expect(hints.residency?.some((hint) => hint.targetKey === "cpu_offload_checkpointing")).toBe(true);
});

it("uses a registered sixth family's declared memory capabilities", () => {
  const sixth = {
    name: "sixth_image",
    display_name: "Sixth Image",
    aliases: ["sixth_alias"],
    max_blocks_to_swap: 32,
    supported_tasks: ["t2i"],
    ui_constraints: {
      torch_compile: true,
      compile_dynamic_seq: false,
      compile_seq_bands: false,
      runtime_base_compute: ["bf16", "nf4", "w8a8_jetfire"],
    },
  };
  try {
    configureModelFamilyCapabilities([...FALLBACK_MODEL_FAMILIES, sixth]);
    const draft: TrainingDraft = {
      model_family: "sixth_alias",
      base_compute: "nf4",
      torch_compile: true,
      blocks_to_swap: 1,
      gradient_checkpointing: true,
    };
    const swapPreset = memoryPresets(draft, "lora").find((item) => item.id === "checkpoint-swap")!;
    expect(swapPreset.applied.blocks_to_swap).toBe(20);
    expect(memoryWarningDetails(draft).some((item) => item.key === "base_compute")).toBe(false);
    expect(memoryRelationHints(draft).compile?.[0]).toMatchObject({
      targetKey: "compile_block_scope",
      text: "Sixth Image 叠加块交换与编译时仅常驻块走编译图，建议保持 compile_block_scope=resident。",
    });
  } finally {
    configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
  }
});

it("fails closed for an unknown family without inheriting Anima, Qwen, or Krea rules", () => {
  const draft: TrainingDraft = {
    model_family: "future_family",
    base_compute: "nf4",
    torch_compile: true,
    blocks_to_swap: 1,
    gradient_checkpointing: true,
    qwen_fused_projections: "all",
  };
  const warnings = memoryWarningDetails(draft);
  expect(warnings.some((item) => item.key === "base_compute")).toBe(true);
  expect(warnings.some((item) => item.key === "gradient_checkpointing")).toBe(false);
  expect(memoryPresets(draft, "lora")[1].applied.blocks_to_swap).toBe(8);
  expect(memoryPresets(draft, "lora").find((item) => item.id === "offline-quant-safe")?.applied)
    .not.toHaveProperty("qwen_fused_projections");
  const nodes = memoryPipelineNodes(draft, warnings);
  expect(nodes.find((node) => node.id === "compile")).toMatchObject({
    value: "能力未知",
    status: "warning",
  });
  expect(nodes.find((node) => node.id === "compile")?.detail).not.toContain("Anima");
  expect(memoryRelationHints(draft).compile).toBeUndefined();
});

it.each([
  ["krea2", 8],
  ["zimage", 8],
  ["qwen21", 20],
  ["moss", 20],
] as const)("resolves the %s alias before selecting swap advice", (model_family, expectedBlocks) => {
  const preset = memoryPresets({ model_family, gradient_checkpointing: true }, "lora")[1];
  expect(preset.applied.blocks_to_swap).toBe(expectedBlocks);
});

it.each(["", "   "] as const)("treats explicit empty family %j as unknown across memory presentation", (model_family) => {
  const draft: TrainingDraft = {
    model_family,
    base_compute: "nf4",
    torch_compile: true,
    blocks_to_swap: 1,
    gradient_checkpointing: false,
  };
  const warnings = memoryWarningDetails(draft);
  const compile = memoryPipelineNodes(draft, warnings).find((node) => node.id === "compile");
  const offline = memoryPresets(draft, "lora").find((item) => item.id === "offline-quant-safe");
  expect(compile).toMatchObject({ value: "能力未知", status: "warning" });
  expect(compile?.detail).not.toContain("Anima");
  expect(memoryRelationHints(draft).compile).toBeUndefined();
  expect(offline?.badge).toBe("QTIP / 混合 NF4");
});

it.each([
  [29, 8],
  [30, 20],
] as const)("keeps the max_blocks_to_swap recommendation boundary at %s", (max_blocks_to_swap, expectedBlocks) => {
  const family = `capacity_${max_blocks_to_swap}`;
  try {
    configureModelFamilyCapabilities([
      ...FALLBACK_MODEL_FAMILIES,
      { name: family, display_name: family, max_blocks_to_swap },
    ]);
    expect(memoryPresets({ model_family: family, gradient_checkpointing: true }, "lora")[1].applied.blocks_to_swap)
      .toBe(expectedBlocks);
    expect(memoryPresets({ model_family: family, gradient_checkpointing: true }, "lora", 5)[1].applied.blocks_to_swap)
      .toBe(5);
  } finally {
    configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);
  }
});
